//! Long reads that go past the page cache, where [`bolide_base::direct`] says that this is quicker.

use std::fs::File;
use std::ops::Range;

use bolide_base::Source;
use bolide_base::direct::{Direct, LEAST, Loaded};

use super::gzip::{self, Plan};
use super::{Chunked, GAP, Job, Task, with_desk};
use crate::error::Result;
use crate::patch::Grid;
use crate::request::Request;
use crate::store::Store;

/// Chunks come together until they have so many bytes.
const GROUP: u64 = 2 << 20;

/// Reads a box of data without filters that begins at `base`, if its bytes can go right into the tensor. The answer is
/// false if they should come through the page cache.
pub fn flat(job: &Job<'_>, disk: &File, base: u64, request: &Request) -> Result<bool> {
    let (shape, size) = (job.elements.shape, job.size() as u64);
    let grid = Grid::new(request, shape);
    let Some(row) = grid.patch(0, |_, _| ()).only_row() else { return Ok(false) };
    let [want] = job.wants else { return Ok(false) };
    if (row.count as u64) < LEAST / size || !want.is_in_place(job.size()) {
        return Ok(false);
    }
    let start = base + row.from as u64 * size;
    let direct = Direct::new(base..base + shape.iter().product::<u64>() * size);
    let range = start..start + row.count as u64 * size;
    // `way_into` would also say how to read through the page cache. It tries several ways for that, and `Job::piece`
    // knows a good one from the start.
    let Some(way) = direct.way(disk, std::slice::from_ref(&range)) else { return Ok(false) };
    way.read_into(start, job.out(0, &row), job.threads, |part| want.finish(part))?;
    Ok(true)
}

/// Reads and decodes chunks, `at_once` of them together at most, which have so many bytes in the file. The answer is
/// false if they should come through the page cache.
pub fn chunked(
    decoder: &Chunked<'_>,
    disk: &File,
    store: &Store,
    tasks: &[Task],
    gzip: Option<&Plan<'_>>,
    (at_once, threads): (usize, usize),
    bytes: u64,
) -> Result<bool> {
    if bytes < LEAST {
        return Ok(false);
    }
    let ranges = |numbers: Range<usize>| {
        let mut ranges: Vec<Range<u64>> = vec![];
        for task in &tasks[numbers] {
            decoder.places(store, task, &mut |range| match ranges.last_mut() {
                Some(last) if (last.start..=last.end + GAP).contains(&range.start) => {
                    last.end = last.end.max(range.end)
                }
                _ => ranges.push(range),
            });
        }
        ranges
    };
    let all = ranges(0..tasks.len());
    let (Some(first), Some(last)) = (all.first(), all.last()) else { return Ok(false) };
    // Rows of chunks without filters can be in any order, which only this way does not like.
    if !all.is_sorted_by(|a, b| a.end <= b.start) {
        return Ok(false);
    }
    let direct = Direct::new(first.start..last.end);
    let Some(way) = direct.way(disk, &all) else { return Ok(false) };
    let few = (GROUP * tasks.len() as u64).div_ceil(bytes) as usize;
    let at_once = if gzip.is_some() { few.next_multiple_of(3) } else { few }.min(at_once);
    let starts = (0..tasks.len()).step_by(at_once);
    let jobs = starts.map(|start| start..(start + at_once).min(tasks.len()));
    let jobs = jobs.map(|numbers| (numbers.clone(), ranges(numbers))).collect();
    way.read_each(jobs, threads, |numbers, parts| {
        let source = Here { source: store.source(), parts };
        with_desk(|desk| match gzip {
            Some(plan) => gzip::near(decoder, plan, (store, &source), tasks, numbers, &|_| (), desk),
            None => decoder.near((store, &source), tasks, numbers, &|_| (), desk),
        })
    })?;
    Ok(true)
}

/// A source with some parts of it in memory, in the order of the file.
struct Here<'a> {
    source: &'a dyn Source,
    parts: Vec<Loaded>,
}

impl Source for Here<'_> {
    fn size(&self) -> u64 {
        self.source.size()
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        match self.view(at..at + out.len() as u64) {
            Some(bytes) => out.copy_from_slice(bytes),
            // For example a chunk that was decoded already, and has made room for others meanwhile.
            None => self.source.read_at(out, at)?,
        }
        Ok(())
    }

    fn view(&self, range: Range<u64>) -> Option<&[u8]> {
        let i = self.parts.partition_point(|part| part.range().start <= range.start).checked_sub(1)?;
        let start = self.parts[i].range().start;
        self.parts[i].bytes().get((range.start - start) as usize..(range.end - start) as usize)
    }
}
