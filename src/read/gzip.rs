//! Chunks with gzip, for which there are three ways to unpack them.
//!
//! A decoder of gzip mostly waits for the last symbol before it can find the next one, so a processor does the work
//! for one stream while it would only wait with the others. That is not faster for every kind of data.

use std::ops::Range;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use bolide_base::Source;
use bolide_base::lock::Lock;
use torchhdf5_codecs::Buffer;
use torchhdf5_codecs::streams::{AT_ONCE, Job, Jobs, SPARE, Trouble, Wrapper};

use super::{Chunked, Desk, GAP, Have, Task};
use crate::error::{Error, Result};
use crate::filters::{Gzip, Room};
use crate::store::Store;

/// Chunks are read together until they have so many bytes, which still fit into a cache.
const GROUP: u64 = 1 << 20;
/// Each thread keeps [`AT_ONCE`] chunks in memory, so they must not be larger than this.
const MOST: u64 = 4 << 20;

/// How to unpack a stream.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Way {
    /// The library libdeflate.
    Library,
    /// Our own decoder, one stream after the other.
    Single,
    /// Our own decoder, [`AT_ONCE`] streams at the same time.
    Together,
}

const WAYS: [Way; 3] = [Way::Library, Way::Single, Way::Together];
/// A call does one round of a race for so many chunks at most, so that those who lose do not cost more than what the winner
/// saves.
const FOR_A_ROUND: usize = 64;

/// Which way is the quickest for the chunks of a dataset.
///
/// Among 28 sets of chunks from real files, each way was up to 1.5 times as fast as the others for some, and for a third of
/// them another way won on another processor. The sizes of the chunks do not tell which. So some of the chunks race.
#[derive(Default)]
pub struct Race {
    winner: OnceLock<Way>,
    round: Lock<Round>,
}

#[derive(Default)]
struct Round {
    next: usize,
    times: [Option<Duration>; WAYS.len()],
    wins: [u8; WAYS.len()],
}

impl Race {
    /// The number of the way that comes next.
    fn next(&self) -> usize {
        let mut round = self.round.lock();
        round.next += 1;
        round.next % WAYS.len()
    }

    /// Note how long a way took for [`AT_ONCE`] chunks. Whoever wins two rounds has won, because a thread can lose one when
    /// the system stops it.
    fn note(&self, way: usize, took: Duration) {
        let mut round = self.round.lock();
        round.times[way].get_or_insert(took);
        if round.times.iter().all(Option::is_some) {
            let times = std::mem::take(&mut round.times);
            let best = (0..WAYS.len()).min_by_key(|&way| times[way]).unwrap_or(0);
            round.wins[best] += 1;
            if round.wins[best] == 2 {
                self.winner.set(WAYS[best]).ok();
            }
        }
    }
}

/// What is known about the chunks of a call.
pub struct Plan<'a> {
    gzip: Gzip,
    race: &'a Race,
    /// So many times, [`AT_ONCE`] chunks of this call may still be part of a race.
    races: AtomicUsize,
    /// The most likely way.
    guess: Way,
}

impl<'a> Plan<'a> {
    /// None if every thread should do one chunk after the other with the library. All `count` chunks together become
    /// so many bytes from `packed` bytes.
    pub fn new(
        gzip: Gzip,
        race: &'a Race,
        (count, threads): (usize, usize),
        (bytes, packed): (u64, u64),
    ) -> Option<Self> {
        // With few chunks, some threads would have nothing to do while others have several.
        let enough = if cfg!(fuzzing) || threads == 1 { AT_ONCE } else { 2 * AT_ONCE * threads };
        // Bytes that nothing makes smaller are only copied.
        if count < enough || bytes / count as u64 > MOST || packed >= bytes && !cfg!(fuzzing) {
            return None;
        }
        // Long matches are most of what packs very well, and the library is ahead for them.
        let guess = match (bytes / packed.max(1), gzip.is_shuffled()) {
            (0..4, _) | (4..9, true) => Way::Together,
            (9..25, true) => Way::Single,
            _ => Way::Library,
        };
        let races = if race.winner.get().is_none() { count / FOR_A_ROUND * WAYS.len() } else { 0 };
        Some(Plan { gzip, race, races: AtomicUsize::new(races), guess })
    }

    /// Whether the next chunks are for a race.
    fn may_race(&self) -> bool {
        // The newest Rust calls it `try_update`, which older ones do not know.
        #[allow(deprecated)]
        self.races.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |races| races.checked_sub(1)).is_ok()
    }
}

/// Does what [`Chunked::near`] does.
pub fn near(
    decoder: &Chunked<'_>,
    plan: &Plan<'_>,
    (store, source): (&Store, &dyn Source),
    tasks: &[Task],
    mut numbers: Range<usize>,
    soon: &dyn Fn(usize),
    desk: &mut Desk,
) -> Result<()> {
    let gzip = &plan.gzip;
    let bytes = gzip.unpacked_size(decoder.bytes as usize);
    let (mut buffer, mut rooms) = (std::mem::take(&mut desk.ahead), std::mem::take(&mut desk.rooms));
    let mut unpacker = std::mem::take(&mut desk.unpacker);
    let mut group: Vec<(&Task, Range<u64>)> = vec![];
    while !numbers.is_empty() {
        group.clear();
        let winner = plan.race.winner.get().copied();
        let is_race = winner.is_none() && numbers.len() >= AT_ONCE && plan.may_race();
        let mut len = 0;
        // Several streams end at about the same time, so there should be as many of them again.
        while (len < GROUP || !group.len().is_multiple_of(AT_ONCE))
            && !(is_race && group.len() == AT_ONCE)
            && let Some(i) = numbers.next()
        {
            let task = &tasks[i];
            if let Some(known) = decoder.known(task) {
                decoder.task(store, source, task, Have::Numbers(&known), desk)?;
                continue;
            }
            soon(i);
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
        let mut streams = Streams { decoder, gzip, store, source, waiting, free, desk, result: Ok(()) };
        let mut run = |way| match way {
            Way::Together => unpacker.unpack_each(Wrapper::Zlib, &mut streams),
            Way::Single => streams.each(|job, _| unpacker.unpack(job.packed, Wrapper::Zlib, job.out).ok()),
            Way::Library => streams.each(|job, room| Some((job.packed.len(), room.zlib(job.packed, job.out).ok()?))),
        };
        if is_race && group.len() == AT_ONCE {
            let (way, start) = (plan.race.next(), Instant::now());
            run(WAYS[way]);
            plan.race.note(way, start.elapsed());
        } else {
            run(winner.unwrap_or(if cfg!(fuzzing) { WAYS[group.len() % WAYS.len()] } else { plan.guess }));
        }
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
    source: &'a dyn Source,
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

impl<'a, I: Iterator<Item = (&'a Task, &'a [u8])>> Streams<'a, '_, I> {
    /// Unpacks one after the other.
    fn each(&mut self, mut unpack: impl FnMut(&mut Job<'a, Label<'a>>, &mut Room) -> Option<(usize, usize)>) {
        while let Some(mut job) = self.next() {
            let result = unpack(&mut job, &mut self.desk.room);
            self.done(job, result.ok_or(Trouble::Invalid));
        }
    }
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
        let Self { decoder, gzip, store, source, desk, .. } = self;
        let Job { out, label: Label { task, is_direct }, .. } = job;
        let bytes = gzip.unpacked_size(decoder.bytes as usize);
        let done: Result<(), Error> = match result {
            Ok((_, len)) if len == bytes => {
                if is_direct {
                    decoder.job.wants[0].finish(out);
                    Ok(())
                } else {
                    decoder.task(store, *source, task, Have::Unpacked(&out[..bytes], gzip), desk)
                }
            }
            // The decoder for one stream has the last word, and knows what is wrong.
            _ => decoder.task(store, *source, task, Have::Nothing, desk),
        };
        if !is_direct {
            self.free.push(out);
        }
        if self.result.is_ok() {
            self.result = done;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn whoever_wins_two_rounds_has_won() {
        let race = Race::default();
        let round = |times: [u64; 3]| {
            for _ in 0..3 {
                let way = race.next();
                race.note(way, Duration::from_micros(times[way]));
            }
            race.winner.get().copied()
        };
        // The system has stopped a thread in the first round.
        assert_eq!(round([20, 900, 30]), None);
        assert_eq!(round([20, 10, 30]), None);
        assert_eq!(round([20, 10, 30]), Some(Way::Single));
        // Threads that were still busy change nothing.
        assert_eq!(round([5, 10, 30]), Some(Way::Single));
        assert_eq!(round([5, 10, 30]), Some(Way::Single));
    }
}
