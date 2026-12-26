//! Chunks with gzip, of which one thread unpacks several at the same time.
//!
//! A decoder of gzip mostly waits for the last symbol before it can find the next one, so a processor does the work
//! for one stream while it would only wait with the others. That is not faster for every kind of data.

use std::ops::Range;

use bolide_base::Source;
use bolide_base::slow::Soon;
use torchhdf5_codecs::Buffer;
use torchhdf5_codecs::streams::{AT_ONCE, Job, Jobs, SPARE, Trouble, Wrapper};

use super::{Chunked, Desk, GAP, Have, Task};
use crate::error::{Error, Result};
use crate::filters::Gzip;
use crate::store::Store;

/// Chunks are read together until they have so many bytes, which still fit into a cache.
const GROUP: u64 = 1 << 20;
/// Each thread keeps [`AT_ONCE`] chunks in memory, so they must not be larger than this.
const MOST: u64 = 4 << 20;

/// Whether to unpack several chunks at once on each thread. All `count` chunks together become so many bytes from
/// `packed` bytes.
pub fn is_worth_it(gzip: &Gzip, count: usize, threads: usize, bytes: u64, packed: u64) -> bool {
    if cfg!(fuzzing) {
        return count > 1;
    }
    // With few chunks, some threads would have nothing to do while others have several.
    let enough = if threads == 1 { AT_ONCE } else { 2 * AT_ONCE * threads };
    // These limits come from 28 sets of chunks of real files on two processors. The decoder for one stream is ahead
    // for long matches, which are most of what packs very well, and of texts and numbers that were not shuffled. It is
    // also ahead for bytes that nothing makes smaller, which it only copies.
    let most = if gzip.is_shuffled() { 25 } else { 4 };
    count >= enough && bytes / count as u64 <= MOST && packed < bytes && packed > bytes / most
}

/// Does what [`Chunked::near`] does.
pub fn near(
    decoder: &Chunked<'_>,
    gzip: &Gzip,
    store: &Store,
    tasks: &[Task],
    mut numbers: Range<usize>,
    soon: &Soon<'_>,
    desk: &mut Desk,
) -> Result<()> {
    let source = store.source();
    let bytes = gzip.unpacked_size(decoder.bytes as usize);
    let (mut buffer, mut rooms) = (std::mem::take(&mut desk.ahead), std::mem::take(&mut desk.rooms));
    let mut unpacker = std::mem::take(&mut desk.unpacker);
    let mut group: Vec<(&Task, Range<u64>)> = vec![];
    while !numbers.is_empty() {
        group.clear();
        let mut len = 0;
        // Several streams end at about the same time, so there should be as many of them again.
        while (len < GROUP || !group.len().is_multiple_of(AT_ONCE))
            && let Some(i) = numbers.next()
        {
            let task = &tasks[i];
            if let Some(known) = decoder.known(task) {
                decoder.task(store, source, task, Have::Numbers(&known), desk)?;
                continue;
            }
            soon.ask(i);
            match task.place {
                // The others are something special, or damaged.
                Some(place) if place.mask == 0 && place.len <= 2 * decoder.bytes => {
                    decoder.pipeline.fits(place.len, 0, decoder.bytes)?;
                    let start = store.position(place.address, place.len)?;
                    group.push((task, start..start + place.len));
                    len += place.len;
                }
                _ => decoder.task(store, source, task, Have::Nothing, desk)?,
            }
        }
        let views: Option<Vec<&[u8]>> = group.iter().map(|(_, place)| source.view(place.clone())).collect();
        let packed = match views {
            Some(views) => views,
            None => read(source, &group, &mut buffer)?,
        };
        let mut free = vec![];
        for room in &mut rooms {
            free.push(room.sized(bytes + SPARE)?);
        }
        let waiting = group.iter().map(|(task, _)| *task).zip(packed);
        let mut streams = Streams { decoder, gzip, store, waiting, free, desk, result: Ok(()) };
        unpacker.unpack_each(Wrapper::Zlib, &mut streams);
        streams.result?;
    }
    (desk.ahead, desk.rooms, desk.unpacker) = (buffer, rooms, unpacker);
    Ok(())
}

/// Reads chunks, which are in the order of the file. Those next to each other come with one read.
fn read<'b>(source: &dyn Source, group: &[(&Task, Range<u64>)], buffer: &'b mut Buffer) -> Result<Vec<&'b [u8]>> {
    let mut runs: Vec<Range<u64>> = vec![];
    // For each chunk, where it is among the bytes of all runs.
    let (mut places, mut before) = (vec![], 0);
    for (_, place) in group {
        match runs.last_mut() {
            Some(run) if (run.start..=run.end + GAP).contains(&place.start) => run.end = run.end.max(place.end),
            _ => {
                before += runs.last().map_or(0, |run| run.end - run.start);
                runs.push(place.clone());
            }
        }
        let start = (before + place.start - runs[runs.len() - 1].start) as usize;
        places.push(start..start + (place.end - place.start) as usize);
    }
    let all = before + runs.last().map_or(0, |run| run.end - run.start);
    let mut rest = buffer.sized(all as usize)?;
    for run in runs {
        let (out, others) = rest.split_at_mut((run.end - run.start) as usize);
        source.read_at(out, run.start)?;
        rest = others;
    }
    let bytes = buffer.bytes();
    Ok(places.into_iter().map(|place| &bytes[place]).collect())
}

/// Hands out streams of chunks, and does the rest for those that are unpacked.
struct Streams<'a, 'd, I> {
    decoder: &'a Chunked<'a>,
    gzip: &'a Gzip,
    store: &'a Store,
    waiting: I,
    /// Memory for chunks that cannot go right into the tensor.
    free: Vec<&'a mut [u8]>,
    desk: &'d mut Desk,
    result: Result<()>,
}

/// A chunk that is unpacked.
struct Label<'a> {
    task: &'a Task,
    /// Whether it goes right into the tensor.
    is_direct: bool,
}

impl<'a, I: Iterator<Item = (&'a Task, &'a [u8])>> Jobs<'a> for Streams<'a, '_, I> {
    type Label = Label<'a>;

    fn next(&mut self) -> Option<Job<'a, Label<'a>>> {
        if self.result.is_err() {
            return None;
        }
        let (task, packed) = self.waiting.next()?;
        let packed = self.gzip.stream(packed).map_err(|error| self.result = Err(error)).ok()?;
        let direct = if self.gzip.is_all() { self.decoder.direct(task) } else { None };
        let is_direct = direct.is_some();
        let out = direct.or_else(|| self.free.pop()).expect("no more streams are out than there are rooms");
        Some(Job { packed, out, label: Label { task, is_direct } })
    }

    fn done(&mut self, job: Job<'a, Label<'a>>, result: std::result::Result<(usize, usize), Trouble>) {
        let Self { decoder, gzip, store, desk, .. } = self;
        let Job { out, label: Label { task, is_direct }, .. } = job;
        let bytes = gzip.unpacked_size(decoder.bytes as usize);
        let done: Result<(), Error> = match result {
            Ok((_, len)) if len == bytes => {
                if is_direct {
                    decoder.job.wants[0].finish(out);
                    Ok(())
                } else {
                    decoder.task(store, store.source(), task, Have::Unpacked(&out[..bytes], gzip), desk)
                }
            }
            // The decoder for one stream has the last word, and knows what is wrong.
            _ => decoder.task(store, store.source(), task, Have::Nothing, desk),
        };
        if !is_direct {
            self.free.push(out);
        }
        if self.result.is_ok() {
            self.result = done;
        }
    }
}
