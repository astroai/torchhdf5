//! Long reads of what is in memory already. To have the system copy it takes longer than to look at its pages and copy
//! from there, because the system reads the memory of the tensor before it writes to it.

use std::fs::File;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use bolide_base::direct::{seems_cached, shows_quickly};
use bolide_base::lock::Once;
use bolide_base::{Source, Version, pool, stores};
use bolide_map::Map;

use super::{GAP, Job};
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
/// The same for a box with gaps, if there is a map already.
const LEAST_GAPS: usize = 32 << 10;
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
    if job.threads > 1 && !Version::now(disk).is_ok_and(|now| shows_quickly(disk, now.device, &all)) {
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

/// All of a file where the system shows it, for those who read small pieces with gaps between them again and again. To show
/// a page takes nearly as long as to copy it, but the next time it is there. So this begins with the third call.
#[derive(Default)]
pub struct Whole {
    calls: AtomicU32,
    map: Once<Option<Map>>,
}

const FIRST_CALLS: u32 = 2;

impl Whole {
    /// Whether this call finds a [`map`](Self::map).
    fn begin(&self, disk: &Arc<File>) -> bool {
        if self.calls.fetch_add(1, Relaxed) < FIRST_CALLS {
            return false;
        }
        let show = || {
            let size = disk.metadata().ok()?.len();
            // SAFETY: the bytes are copied, or become other numbers, see `gaps`.
            #[allow(unsafe_code)]
            unsafe { Map::new(disk.clone(), 0..size) }.ok()
        };
        self.map.get_or_init(show).as_ref().map(Map::prepare);
        self.map().is_some()
    }

    fn map(&self) -> Option<&Map> {
        // Once a page was gone, it is never shown again.
        self.map.get()?.as_ref().filter(|map| !map.is_lost())
    }
}

/// Where the system shows a part of a file.
pub enum Shown<'a> {
    Whole(&'a Map, Range<usize>),
    Part(Map),
}

impl Shown<'_> {
    pub fn bytes(&self) -> &[u8] {
        match self {
            Shown::Whole(map, part) => &map.bytes()[part.clone()],
            Shown::Part(map) => map.bytes(),
        }
    }

    /// Whether they were right. Ask this after the last look at them.
    pub fn is_right(&self) -> bool {
        match self {
            Shown::Whole(map, _) => map.is_whole(),
            Shown::Part(map) => map.is_whole(),
        }
    }
}

/// Where the system shows a box of a file without filters that begins at `base`. The answer is None if it is better to
/// read it. For a box with gaps, a read copies much that nobody wants, and the rest once more.
pub fn gaps<'a>(job: &Job<'a>, source: &dyn Source, base: u64, patch: &Patch<'_>) -> Option<Shown<'a>> {
    let (disk, whole) = job.shown?;
    let size = job.size();
    let (count, last) = patch.extent();
    let len = (last + 1 - patch.from) * size;
    // Long rows go right into the tensor, and those that are far from each other are read alone. A list can name a row more
    // than once.
    let rows = count / patch.run().max(1);
    if len < LEAST_GAPS || patch.run() * size >= super::LONG || len.saturating_sub(count * size) / rows > GAP as usize {
        return None;
    }
    let start = base + (patch.from * size) as u64;
    let place = start..start + len as u64;
    let has_begun = *job.shows_whole.get_or_init(|| whole.begin(disk));
    let whole = whole.map().filter(|map| has_begun && place.end <= map.bytes().len() as u64);
    // Several threads would wait for each other at the begin and at the end of each part.
    if whole.is_none() && (job.threads > 1 || len < LEAST_ROWS) {
        return None;
    }
    // What is in memory already needs no map, and what is on the disk comes sooner with large reads.
    if source.view(place.clone()).is_some() || seems_cached(disk, std::slice::from_ref(&place)) != Some(true) {
        return None;
    }
    if let Some(map) = whole {
        return Some(Shown::Whole(map, start as usize..start as usize + len));
    }
    // SAFETY: the bytes are copied, or become other numbers. All of them are numbers of a tensor, which may be any.
    #[allow(unsafe_code)]
    let map = unsafe { Map::new(disk.clone(), place) }.ok()?;
    map.show(0..len);
    Some(Shown::Part(map))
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
