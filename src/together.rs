//! Many datasets of a file at the same time, whose numbers are in memory already and lie there as they are, such as the
//! weights of a model. Threads share the bytes of all of them, so it does not matter how large each one is.

use std::cell::RefCell;
use std::ops::Range;
use std::os::unix::fs::MetadataExt;
use std::sync::Arc;

use bolide_base::direct::{seems_cached, shows_quickly};
use bolide_base::{pool, steady, stores};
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

/// Whether these places of a file can be read with [`load`]: they are in memory, as far as anybody can tell.
pub fn are_here(store: &Store, places: &[Range<u64>]) -> bool {
    store.is_near() && store.disk().is_some_and(|disk| seems_cached(disk, places) == Some(true))
}

/// Reads all of them.
pub fn load(store: &Store, parts: &mut [Plain<'_>], threads: usize) -> Result<()> {
    parts.sort_by_key(|part| part.start);
    let count = parts.len();
    let all: usize = parts.iter().map(|part| part.out.len()).sum();
    let most = (all / (threads * FOR_EACH)).clamp(LEAST, MOST);
    let parts = RefCell::new(parts);
    let work = || {
        let parts = &mut **parts.borrow_mut();
        let sample = &mut parts[count / 2];
        let is_worth_it = all >= SHOWN && stores::pays_for_each(sample.out, all / sample.out.len());
        let disk = store.disk().filter(|disk| {
            if !is_worth_it {
                return false;
            }
            let place = sample.start..sample.end();
            // One thread alone is always quicker like this. Several wait for each other on older systems.
            threads == 1 || disk.metadata().is_ok_and(|about| shows_quickly(disk, about.dev(), &place))
        });
        pool::run_each(cut(parts, most), threads, |mut job: Vec<Piece<'_>>| {
            if let Some(disk) = disk
                && shown(disk, &mut job)
            {
                return Ok(());
            }
            job.iter_mut().try_for_each(|piece| {
                store.source().read_at(piece.out, piece.start)?;
                piece.want.finish(piece.out);
                Ok(())
            })
        })
    };
    store.read_whole(work, || steady::print(&parts.borrow().iter().map(|part| &*part.out).collect::<Vec<_>>()))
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
