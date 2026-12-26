//! Long reads of what is in memory already. To have the system copy it takes longer than to look at its pages and copy
//! from there, because the system reads the memory of the tensor before it writes to it.

use std::fs::File;
use std::ops::Range;
use std::os::unix::fs::MetadataExt;
use std::sync::{Arc, OnceLock};

use bolide_base::direct::{seems_cached, shows_quickly};
use bolide_base::{Source, pool, stores};
use bolide_map::Map;

use super::Job;
use crate::columns::Want;
use crate::error::Result;
use crate::patch::{Grid, Row};
use crate::request::Request;

/// So many bytes are shown at a time. All that a process sees counts as its memory for as long as it does. And threads
/// wait for each other when they begin and end to look at something, so it is not worth it for much less.
const LEAST: usize = 2 << 20;
const MOST: usize = 8 << 20;
/// Anything shorter stays in the caches of the processor when the system copies it, which helps whoever uses the tensor
/// next. A sum behind the read takes longer with the way here up to about 10 MB if the last cache has 54, and up to
/// about 50 MB if it has 300. Several threads hold each other up here. So each needs so much.
const SHORT: usize = 10 << 20;
const PART_OF_CACHE: usize = 5;
const SHORT_FOR_EACH: usize = 16 << 20;
/// Pieces for each thread, so that all of them end at nearly the same time.
const FOR_EACH: usize = 4;

/// Reads a box of data without filters that begins at `base`, if its bytes can go right into the tensor. The answer is
/// false if this is not the quickest way, and then nothing has happened.
pub fn flat(job: &Job<'_>, source: &dyn Source, disk: &Arc<File>, base: u64, request: &Request) -> Result<bool> {
    let size = job.size();
    let Some(row) = Grid::new(request, job.elements.shape).patch(0, |_, _| ()).only_row() else { return Ok(false) };
    let [want] = job.wants else { return Ok(false) };
    let least = SHORT.max(last_cache() / PART_OF_CACHE);
    let least = if job.threads > 1 { least.max(job.threads.saturating_mul(SHORT_FOR_EACH)) } else { least };
    if row.count * size < least || !want.is_in_place(size) || !stores::pays(job.out(0, &row)) {
        return Ok(false);
    }
    let place = |row: &Row| {
        let start = base + (row.from * size) as u64;
        start..start + (row.count * size) as u64
    };
    let all = place(&row);
    if seems_cached(disk, std::slice::from_ref(&all)) != Some(true) {
        return Ok(false);
    }
    // One thread alone is always quicker with this. Several wait for each other on older systems.
    if job.threads > 1 && !disk.metadata().is_ok_and(|about| shows_quickly(disk, about.dev(), &all)) {
        return Ok(false);
    }
    let count = (row.count / (job.threads * FOR_EACH)).clamp(LEAST / size, MOST / size);
    pool::try_run(row.count.div_ceil(count), job.threads, |number| {
        let done = number * count;
        let row = Row { from: row.from + done, to: row.to + done, count: count.min(row.count - done), ..row };
        let (out, place) = (job.out(0, &row), place(&row));
        if !copy(disk, &place, out, want) {
            // This tells what is wrong with the file, if anything is.
            source.read_at(out, place.start)?;
            want.finish(out);
        }
        Ok(())
    })?;
    Ok(true)
}

/// The bytes of the largest cache that a processor has, or 0 if the system does not tell.
fn last_cache() -> usize {
    static SIZE: OnceLock<usize> = OnceLock::new();
    *SIZE.get_or_init(|| {
        let size = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/cache/index3/size").ok();
        size.and_then(|size| size.trim().strip_suffix('K')?.parse().ok()).map_or(0, |size: usize| size << 10)
    })
}

/// The answer is false if the system does not show this part of the file, or not all of it.
fn copy(disk: &Arc<File>, place: &Range<u64>, out: &mut [u8], want: &Want) -> bool {
    // SAFETY: the bytes are only copied. All of them are numbers of a tensor, which may be any.
    #[allow(unsafe_code)]
    let Ok(map) = (unsafe { Map::new(disk.clone(), place.clone()) }) else { return false };
    let mut rest = map.bytes();
    if want.plain().is_some() {
        stores::copy(rest, out);
    } else {
        stores::fill(out, |out| {
            let (now, later) = rest.split_at(out.len());
            out.copy_from_slice(now);
            want.finish(out);
            rest = later;
        });
    }
    map.is_whole()
}
