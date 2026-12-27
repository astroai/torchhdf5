//! Long reads of what is in memory already. To have the system copy it takes longer than to look at its pages and copy
//! from there, because the system reads the memory of the tensor before it writes to it.

use std::fs::File;
use std::ops::Range;
use std::os::unix::fs::MetadataExt;
use std::sync::Arc;

use bolide_base::direct::{seems_cached, shows_quickly};
use bolide_base::{Source, pool, stores};
use bolide_map::Map;

use super::Job;
use crate::columns::Want;
use crate::error::Result;
use crate::patch::{Grid, Patch, Row};
use crate::request::Request;

/// So many bytes are shown at a time. All that a process sees counts as its memory for as long as it does. And threads
/// wait for each other when they begin and end to look at something, so it is not worth it for much less.
const LEAST: usize = 2 << 20;
const MOST: usize = 8 << 20;
/// Anything shorter stays in the caches of the processor when the system copies it, which helps whoever uses the tensor
/// next. [`stores::pays`] knows about larger caches. Several threads hold each other up here. So each needs so much.
const SHORT: usize = 10 << 20;
const SHORT_FOR_EACH: usize = 16 << 20;
/// A map of fewer bytes is not worth it for [`rows`]. With shorter rows, the copies take longer than what the system does,
/// and longer ones can go right into the tensor.
const LEAST_ROWS: usize = 256 << 10;
const ROWS: Range<usize> = 2 << 10..super::LONG;
/// Pieces for each thread, so that all of them end at nearly the same time.
const FOR_EACH: usize = 4;

/// Reads a box of data without filters that begins at `base`, if its bytes can go right into the tensor. The answer is
/// false if this is not the quickest way, and then nothing has happened.
pub fn flat(job: &Job<'_>, source: &dyn Source, disk: &Arc<File>, base: u64, request: &Request) -> Result<bool> {
    let size = job.size();
    let Some(row) = Grid::new(request, job.elements.shape).patch(0, |_, _| ()).only_row() else { return Ok(false) };
    let [want] = job.wants else { return Ok(false) };
    let least = if job.threads > 1 { job.threads.saturating_mul(SHORT_FOR_EACH) } else { SHORT };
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
    // An element of an array type can be larger than all of this.
    let count = (row.count / (job.threads * FOR_EACH)).clamp(LEAST / size, MOST / size).max(1);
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

/// The answer is false if the system does not show this part of the file, or not all of it.
fn copy(disk: &Arc<File>, place: &Range<u64>, out: &mut [u8], want: &Want) -> bool {
    // SAFETY: the bytes are only copied. All of them are numbers of a tensor, which may be any.
    #[allow(unsafe_code)]
    let Ok(map) = (unsafe { Map::new(disk.clone(), place.clone()) }) else { return false };
    want.bring(map.bytes(), out);
    map.is_whole()
}

/// Whether [`rows`] can be the quickest way for a call. Several threads would wait for each other.
pub fn pays(threads: usize, wants: &[Want], requests: &[&Request]) -> bool {
    let count = requests.iter().map(|request| request.count()).fold(0, usize::saturating_add);
    threads == 1 && matches!(wants, [want] if count.saturating_mul(want.size) >= SHORT)
}

/// Copies the rows of a box of a file without filters that begins at `base`, if they are long and half of this part of the
/// file is wanted. Then the system has less work to show its pages than to copy all of them. If the answer is false,
/// somebody has to read them.
pub fn rows(job: &Job<'_>, source: &dyn Source, disk: &Arc<File>, base: u64, patch: &Patch<'_>) -> bool {
    let ([want], size) = (job.wants, job.size()) else { return false };
    let (count, last) = patch.extent();
    let len = (last + 1 - patch.from) * size;
    if !want.is_in_place(size) || len < LEAST_ROWS || count * size < len / 2 || !ROWS.contains(&(patch.run() * size)) {
        return false;
    }
    let start = base + (patch.from * size) as u64;
    let place = start..start + len as u64;
    // What is in memory already needs no map, and what is on the disk comes sooner with large reads.
    if source.view(place.clone()).is_some() || seems_cached(disk, std::slice::from_ref(&place)) != Some(true) {
        return false;
    }
    // SAFETY: the bytes are only copied. All of them are numbers of a tensor, which may be any.
    #[allow(unsafe_code)]
    let Ok(map) = (unsafe { Map::new(disk.clone(), place) }) else { return false };
    map.show(0..len);
    let bytes = map.bytes();
    let done = patch.rows(&mut |row| {
        let from = (row.from - patch.from) * size;
        want.bring(&bytes[from..from + row.count * size], job.out(0, &row));
        Ok(())
    });
    done.is_ok() && map.is_whole()
}
