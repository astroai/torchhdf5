//! The first looks at a file that is far away.
//!
//! A server takes a while for every question, and hardly longer for many at the same time. But the structures of a file
//! lead from one to the next, and code that reads them waits for one after the other, also where they have nothing to do
//! with each other: the nodes of a tree that lie next to each other, or the places of links and their names.
//!
//! So work on such a file begins with glances, see [`Store::look`](crate::store::Store::look). A glance is the same work
//! with only what is here already. What is missing is noted, and is an error for whoever wanted it. Code that has other
//! things to look at [goes on](go_on) with them. Then everything that is missing comes with one round of questions, and
//! the next glance gets further. The one that misses nothing has the answer.

use std::cell::RefCell;
use std::ops::Range;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::near::{Parts, part_of};

thread_local! {
    static GLANCE: RefCell<Option<Glance>> = const { RefCell::new(None) };
}

struct Glance {
    /// Which store it looks at.
    store: usize,
    kind: Kind,
    missing: Missing,
}

pub enum Kind {
    /// The thread has nothing else to look at.
    Alone,
    /// The same thread looks at other things as well before it waits.
    Beside,
    /// The same, and numbers can come together with those of the others as well. These have come already.
    Gathering(Vec<Arc<Parts>>),
}

/// What has to come before the next glance.
#[derive(Default)]
pub struct Missing {
    blocks: Vec<u64>,
    /// Blocks that will be needed too, as far as somebody can guess.
    wanted: Vec<u64>,
    /// Places of numbers.
    pub ranges: Vec<Range<u64>>,
    /// These are only the first ones of many, which nobody keeps until all have come.
    pub is_long: bool,
}

impl Missing {
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty() && self.ranges.is_empty()
    }

    /// The blocks, those first that are surely needed.
    pub fn take_blocks(&mut self) -> Vec<u64> {
        let mut blocks = std::mem::take(&mut self.blocks);
        blocks.append(&mut self.wanted);
        blocks
    }
}

/// No glance goes on once so many blocks are missing.
const MOST: usize = 64;
/// Whoever wants more bytes than this of numbers asks for them alone, because they come in several parts.
const LONG: u64 = 64 << 20;

/// A glance of this thread, for as long as this exists.
struct Within(Option<Glance>);

impl Drop for Within {
    fn drop(&mut self) {
        GLANCE.set(self.0.take());
    }
}

/// Calls `work` for a glance at a store. The second part of the answer is what has to come first. If that is nothing, the
/// first part counts.
pub fn at<T>(store: usize, kind: Kind, work: impl FnOnce() -> T) -> (T, Missing) {
    let _within = Within(GLANCE.replace(Some(Glance { store, kind, missing: Missing::default() })));
    let made = work();
    (made, GLANCE.take().map_or_else(Missing::default, |glance| glance.missing))
}

fn with<T>(store: usize, work: impl FnOnce(&mut Glance) -> T) -> Option<T> {
    GLANCE.with_borrow_mut(|glance| glance.as_mut().filter(|glance| glance.store == store).map(work))
}

/// Whether this thread only glances at a store.
pub fn is_at(store: usize) -> bool {
    with(store, |_| ()).is_some()
}

/// Whether this thread does so, and has other things to glance at before it waits.
pub fn has_others(store: usize) -> bool {
    with(store, |glance| !matches!(glance.kind, Kind::Alone)) == Some(true)
}

/// Notes that these blocks are missing, which is an error if this is a glance.
pub fn miss(store: usize, blocks: &[u64]) -> Result<()> {
    match with(store, |glance| glance.missing.blocks.extend_from_slice(blocks)) {
        Some(()) => waits(),
        None => Ok(()),
    }
}

/// Notes that these blocks will be needed too. The answer is whether this is a glance.
pub fn expect(store: usize, blocks: &[u64]) -> bool {
    with(store, |glance| glance.missing.wanted.extend_from_slice(blocks)).is_some()
}

/// Bytes that have come for this glance.
pub fn part(store: usize, range: &Range<u64>) -> Option<Vec<u8>> {
    let find = |parts: &Arc<Parts>| part_of(parts, range.clone()).map(<[u8]>::to_vec);
    with(store, |glance| if let Kind::Gathering(here) = &glance.kind { here.iter().find_map(find) } else { None })?
}

/// Notes that these numbers are missing, if they can come together with those of others.
pub fn miss_numbers(store: usize, ranges: impl Iterator<Item = Range<u64>>) -> Result<()> {
    let note = |glance: &mut Glance| {
        let ranges: Vec<_> = ranges.collect();
        let bytes = ranges.iter().map(|range| range.end - range.start).fold(0, u64::saturating_add);
        let can_come = matches!(glance.kind, Kind::Gathering(_)) && bytes <= LONG;
        if can_come {
            glance.missing.ranges.extend(ranges);
        }
        can_come
    };
    if with(store, note) == Some(true) { waits() } else { Ok(()) }
}

/// Notes that somebody needs numbers in so many parts that they come alone.
pub fn note_long(store: usize) {
    with(store, |glance| glance.missing.is_long = true);
}

/// Ends a glance, because something has to come now that is not kept. Nobody should ask for it twice. If something was
/// missing before, there will be another glance, and this one is over with an error.
pub fn end(store: usize) -> Result<()> {
    if with(store, |glance| !glance.missing.is_empty()) == Some(true) {
        return waits();
    }
    if is_at(store) {
        GLANCE.set(None);
    }
    Ok(())
}

/// The error for whoever cannot go on before something has come. Nobody else sees it.
pub fn waits<T>() -> Result<T> {
    Err(Error::Internal("a structure has not come yet".into()))
}

/// Whether something is missing in this glance, and how many blocks.
fn missing() -> (bool, usize) {
    let count = |glance: &Glance| (!glance.missing.is_empty(), glance.missing.blocks.len());
    GLANCE.with_borrow(|glance| glance.as_ref().map_or((false, 0), count))
}

/// For somebody who has other things to look at: None if this one has to wait. At the end, [`all`] has to say whether
/// everything was there.
pub fn go_on<T>(made: Result<T>) -> Result<Option<T>> {
    match made {
        Ok(made) => Ok(Some(made)),
        // Any error can come from what is missing.
        Err(_) if matches!(missing(), (true, ..MOST)) => Ok(None),
        Err(error) => Err(error),
    }
}

/// An error if something was missing in this glance.
pub fn all() -> Result<()> {
    if missing().0 { waits() } else { Ok(()) }
}
