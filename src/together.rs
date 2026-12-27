//! Many datasets of a file at the same time, whose numbers lie there as they are, such as the weights of a model. Threads
//! share the bytes of all of them, so it does not matter how large each one is.

use std::ops::Range;
use std::os::unix::fs::MetadataExt;
use std::sync::Arc;

use bolide_base::direct::{Direct, seems_cached, shows_quickly};
use bolide_base::{pool, stores};
use bolide_map::Map;

use crate::columns::Want;
use crate::error::Result;
use crate::store::Store;

/// A thread takes so many bytes at a time.
const LEAST: usize = 512 << 10;
const MOST: usize = 8 << 20;
/// Pieces for each thread, so that all of them end at nearly the same time.
const FOR_EACH: usize = 4;
/// From so many bytes on, it is quicker to look at them where the system has them than to have it copy them.
const SHOWN: usize = 10 << 20;
/// Fewer bytes than this go through the caches of the processor, which begins sooner.
const FEW: usize = 4 << 10;
/// Parts with more bytes between them than this are not shown at once.
const GAP: u64 = 256 << 10;
/// A thread asks a disk for so many bytes at a time.
const FROM_DISK: usize = 64 << 20;
/// Datasets from this size on are long enough to be read alone.
const LONG: u64 = 16 << 20;
/// If the parts that a disk can read at once have fewer bytes on average, it should rather hear of all of them early.
const SCATTERED: u64 = 1 << 20;

/// The numbers of a dataset in one place of the file, and where they go.
pub struct Plain<'a> {
    pub start: u64,
    pub out: &'a mut [u8],
    pub want: &'a Want,
}

impl Plain<'_> {
    fn end(&self) -> u64 {
        self.start + self.out.len() as u64
    }
}

/// Where the bytes are at the moment, as far as anybody can tell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    Memory,
    /// On a disk of this machine, which is quickest if it gets few long questions. Linux reads ahead as far as a question
    /// goes, and keeps what comes in larger pages then.
    Disk,
}

/// How [`load`] should read these places of a file. None if it is better to read each of them alone.
pub fn way(store: &Store, places: &[Range<u64>]) -> Option<Way> {
    let disk = store.disk().filter(|_| store.is_near())?;
    if seems_cached(disk, places)? {
        return Some(Way::Memory);
    }
    if cfg!(not(target_os = "linux")) || store.is_waiting() {
        return None;
    }
    let mut runs: Vec<Range<u64>> = vec![];
    let mut places = places.to_vec();
    places.sort_unstable_by_key(|place| place.start);
    for place in places {
        match runs.last_mut() {
            Some(last) if place.start <= last.end.saturating_add(GAP) => last.end = last.end.max(place.end),
            _ => runs.push(place),
        }
    }
    let whole = runs.first()?.start..runs.last()?.end;
    let is_dense = runs.iter().map(|run| run.end - run.start).sum::<u64>() >= runs.len() as u64 * SCATTERED;
    // What would not stay in memory should go past the page cache.
    let stays = || Direct::new(whole).way(disk, &runs).is_none_or(|way| way.stays());
    (is_dense && stays()).then_some(Way::Disk)
}

/// Whether a dataset with so many bytes should be one of those that come together.
pub fn is_one_of_many(way: Way, bytes: u64) -> bool {
    way == Way::Memory || bytes < LONG
}

/// Reads all of them, for somebody who [looks](Store::look) at the file.
pub fn load(store: &Store, way: Way, parts: &mut [Plain<'_>], threads: usize) -> Result<()> {
    parts.sort_by_key(|part| part.start);
    let count = parts.len();
    let all: usize = parts.iter().map(|part| part.out.len()).sum();
    let most = match way {
        Way::Memory => (all / (threads * FOR_EACH)).clamp(LEAST, MOST),
        Way::Disk => FROM_DISK,
    };
    let sample = &mut parts[count / 2];
    let is_worth_it = way == Way::Memory && all >= SHOWN && stores::pays_for_each(sample.out, all / sample.out.len());
    let place = sample.start..sample.end();
    let disk = store.disk();
    let is_shown = is_worth_it
        && disk.is_some_and(|disk| {
            // One thread alone is always quicker like this. Several wait for each other on older systems.
            threads == 1 || disk.metadata().is_ok_and(|about| shows_quickly(disk, about.dev(), &place))
        });
    pool::run_each(cut(parts, most), threads, |mut job: Vec<Piece<'_>>| {
        if disk.is_some_and(|disk| is_shown && shown(disk, &mut job) || long::read(disk, &mut job)) {
            return Ok(());
        }
        job.iter_mut().try_for_each(|piece| {
            store.source().read_at(piece.out, piece.start)?;
            piece.want.finish(piece.out);
            Ok(())
        })
    })
}

struct Piece<'a> {
    start: u64,
    out: &'a mut [u8],
    want: &'a Want,
}

/// Jobs of up to so many bytes, each for one part of the file.
fn cut<'a>(parts: &'a mut [Plain<'_>], most: usize) -> Vec<Vec<Piece<'a>>> {
    let (mut jobs, mut job, mut room, mut last) = (vec![], vec![], most, 0);
    for Plain { start, out, want } in parts {
        let step = most / want.size.max(1) * want.size.max(1);
        let (mut start, mut out) = (*start, &mut **out);
        if start > last + GAP {
            jobs.extend((!job.is_empty()).then(|| std::mem::take(&mut job)));
            room = most;
        }
        while !out.is_empty() {
            // What does not fit into this job begins the next one, and only what is longer than a job is cut.
            if out.len().min(step) > room {
                jobs.extend((!job.is_empty()).then(|| std::mem::take(&mut job)));
                room = most;
            }
            let (now, later) = out.split_at_mut(out.len().min(step).max(1));
            let len = now.len();
            job.push(Piece { start, out: now, want });
            (start, out, room) = (start + len as u64, later, room.saturating_sub(len));
        }
        last = start;
    }
    jobs.extend((!job.is_empty()).then_some(job));
    jobs
}

/// Copies from where the system has the file. The answer is false if it does not show all of these bytes.
fn shown(disk: &Arc<std::fs::File>, job: &mut [Piece<'_>]) -> bool {
    let (Some(first), Some(last)) = (job.first(), job.last()) else { return true };
    let place = first.start..last.start + last.out.len() as u64;
    // SAFETY: the bytes are only copied. All of them are numbers of a tensor, which may be any.
    #[allow(unsafe_code)]
    let Ok(map) = (unsafe { Map::new(disk.clone(), place.clone()) }) else { return false };
    for piece in job {
        let bytes = &map.bytes()[(piece.start - place.start) as usize..][..piece.out.len()];
        if bytes.len() < FEW {
            piece.out.copy_from_slice(bytes);
            piece.want.finish(piece.out);
        } else {
            piece.want.bring(bytes, piece.out);
        }
    }
    map.is_whole()
}

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
mod long {
    use std::fs::File;
    use std::io;
    use std::os::fd::AsRawFd;

    use super::{GAP, Piece};

    /// Linux takes no more places in memory than this at once.
    const MOST_PLACES: usize = 1024;

    /// Reads the pieces of a job with as few questions as possible. The answer is false if that did not work. Then
    /// somebody has to read them again, who can say what is wrong.
    pub fn read(disk: &File, job: &mut [Piece<'_>]) -> bool {
        // What lies between the pieces is read as well, and nobody looks at it.
        let mut hole = vec![0_u8; GAP as usize];
        let mut places: Vec<libc::iovec> = vec![];
        let (mut start, mut end) = (0, 0);
        for piece in job.iter_mut() {
            let between = piece.start.checked_sub(end).filter(|&bytes| !places.is_empty() && bytes <= GAP);
            // Two datasets can be the same place, so that the next piece begins before the end of the last one.
            if between.is_none() || places.len() + 2 > MOST_PLACES {
                if !fill(disk, &mut places, start) {
                    return false;
                }
                start = piece.start;
            } else if let Some(bytes @ 1..) = between {
                places.push(libc::iovec { iov_base: hole.as_mut_ptr().cast(), iov_len: bytes as usize });
            }
            places.push(libc::iovec { iov_base: piece.out.as_mut_ptr().cast(), iov_len: piece.out.len() });
            end = piece.start + piece.out.len() as u64;
        }
        if !fill(disk, &mut places, start) {
            return false;
        }
        job.iter_mut().for_each(|piece| piece.want.finish(piece.out));
        true
    }

    /// Fills these places with what the file has from `at` on, one after the other, and forgets them.
    fn fill(disk: &File, places: &mut Vec<libc::iovec>, mut at: u64) -> bool {
        let mut rest = &mut places[..];
        while let Some(first) = rest.first_mut() {
            if first.iov_len == 0 {
                rest = &mut rest[1..];
                continue;
            }
            let Ok(from) = libc::off_t::try_from(at) else { return false };
            // SAFETY: `read` alone has these places while this runs, and each is as long as it says. All of them are bytes
            // of numbers, or of the hole, which may be any.
            let read = unsafe { libc::preadv(disk.as_raw_fd(), rest.as_ptr(), rest.len() as libc::c_int, from) };
            let Ok(mut read) = usize::try_from(read) else {
                if io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return false;
            };
            if read == 0 {
                return false;
            }
            at += read as u64;
            for place in rest.iter_mut() {
                let here = read.min(place.iov_len);
                // SAFETY: this is still inside of the place, or its end.
                place.iov_base = unsafe { place.iov_base.byte_add(here) };
                place.iov_len -= here;
                read -= here;
                if read == 0 {
                    break;
                }
            }
        }
        places.clear();
        true
    }
}

/// Other systems read ahead in another way.
#[cfg(not(target_os = "linux"))]
mod long {
    pub fn read(_: &std::fs::File, _: &mut [super::Piece<'_>]) -> bool {
        false
    }
}
