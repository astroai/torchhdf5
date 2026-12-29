//! Whoever needs several structures of a file needs all of them from the same version of it. A list of names from before a
//! change and the place of one of them from after it would be a wrong answer, although nothing is damaged.
//!
//! So everything that is asked about a file is a look at it, see [`Store::look`](crate::store::Store::look): if another
//! program writes to the file meanwhile, all of it happens again. A look within another one at the same file is a part of
//! it. Threads that help to answer have to [`share`] the look.

use std::cell::{Cell, RefCell};
use std::ops::Range;
use std::sync::Arc;

use bolide_base::lock::Lock;
use bolide_base::steady;

use crate::error::Result;
use crate::store::{Blocks, Head, Structures};

thread_local! {
    /// At what this thread looks.
    static LOOK: RefCell<Option<Arc<Look>>> = const { RefCell::new(None) };
    /// See [`listen`].
    static HEARD: Cell<Heard> = const { Cell::new(Heard::Nobody) };
}

#[derive(Clone, Copy)]
enum Heard {
    /// Nobody wants to know it.
    Nobody,
    All(u64),
    Unknown,
}

/// How a look goes on.
#[derive(Clone)]
pub enum Eye {
    /// The first time, with the number of changes that somebody has seen before. After another one, this look is for
    /// nothing.
    First(u64),
    /// Nobody else can change the file meanwhile.
    Alone,
    /// Later, for a file that changes.
    Again(Arc<Again>),
}

pub struct Look {
    /// The addresses of the [stores](crate::store::Store) at which it looks, in order. They only say which ones these are.
    stores: Vec<(usize, Eye)>,
    /// This is a part of a look at other files.
    outer: Option<Arc<Look>>,
}

/// What a look has read that happens again, because the file changes all the time. The next one reads everything itself,
/// or all but the structures with checksums, see [`Again::after`].
#[derive(Default)]
pub struct Again {
    pub head: Lock<Head>,
    pub blocks: Lock<Blocks>,
    structures: Lock<Structures>,
    /// The look that has read the structures with checksums, if this is not the first one.
    first: Option<Arc<Again>>,
    /// Another program writes to the file at the same time, so each structure has to be read later than the one that leads
    /// to it. Then there are no blocks, which could be older.
    latest: Option<Lock<Latest>>,
}

/// The part of a file that was read last.
#[derive(Default)]
pub struct Latest {
    /// How many reads have begun, and which one of them this is.
    begun: u64,
    number: u64,
    start: u64,
    bytes: Arc<[u8]>,
}

impl Again {
    /// A look at a file to which another program writes at the same time.
    pub fn along() -> Arc<Self> {
        Arc::new(Self { latest: Some(Lock::default()), ..Self::default() })
    }

    /// Another look with the structures that this one has found, which reads all else anew.
    pub fn after(first: &Arc<Self>) -> Arc<Self> {
        Arc::new(Self {
            head: Lock::new(*first.head.lock()),
            first: Some(first.clone()),
            latest: first.latest.as_ref().map(|_| Lock::default()),
            ..Self::default()
        })
    }

    /// If this look has no blocks: the bytes of this range and of what comes behind them, up to `most`, which `read` brings
    /// with a single read. That does not happen again as long as nobody has read anything else.
    pub fn latest(
        &self,
        range: Range<u64>,
        most: u64,
        read: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Option<Result<(Arc<[u8]>, usize)>> {
        let mut latest = self.latest.as_ref()?.lock();
        let end = latest.start + latest.bytes.len() as u64;
        if latest.start <= range.start && range.end <= end {
            return Some(Ok((latest.bytes.clone(), (range.start - latest.start) as usize)));
        }
        latest.begun += 1;
        let number = latest.begun;
        drop(latest);
        let mut bytes: Arc<[u8]> = std::iter::repeat_n(0, (range.end - range.start).max(most) as usize).collect();
        if let Err(error) = read(Arc::get_mut(&mut bytes).expect("nobody else has them yet")) {
            return Some(Err(error));
        }
        let mut latest = self.latest.as_ref()?.lock();
        // What another thread has begun to read later stays.
        if number > latest.number {
            (latest.number, latest.start, latest.bytes) = (number, range.start, bytes.clone());
        }
        Some(Ok((bytes, 0)))
    }

    /// Forgets the part of the file that was read last, because somebody reads something else now.
    pub fn go_on(&self) {
        if let Some(latest) = &self.latest {
            let mut latest = latest.lock();
            latest.begun += 1;
            (latest.number, latest.start, latest.bytes) = (latest.begun, 0, Arc::default());
        }
    }

    /// Whether this look has everything from the file.
    pub fn is_first(&self) -> bool {
        self.first.is_none()
    }

    /// The structures that `are_checked` or not.
    pub fn structures(&self, are_checked: bool) -> &Lock<Structures> {
        &self.first.as_deref().filter(|_| are_checked).unwrap_or(self).structures
    }
}

impl Look {
    /// A look at these stores, which begins with [`Within::new`].
    pub fn new(stores: Vec<(usize, Eye)>) -> Arc<Self> {
        Arc::new(Self { stores, outer: LOOK.with_borrow(Clone::clone) })
    }

    fn at(&self, store: usize) -> Option<&Eye> {
        match self.stores.binary_search_by_key(&store, |known| known.0) {
            Ok(i) => Some(&self.stores[i].1),
            Err(_) => self.outer.as_ref()?.at(store),
        }
    }
}

/// The look of this thread at a store, if there is one.
pub fn at(store: usize) -> Option<Eye> {
    LOOK.with_borrow(|look| look.as_ref()?.at(store).cloned())
}

/// This thread has another look for as long as this exists.
pub struct Within(Option<Arc<Look>>);

impl Within {
    pub fn new(look: Option<Arc<Look>>) -> Self {
        Self(LOOK.replace(look))
    }
}

impl Drop for Within {
    fn drop(&mut self) {
        LOOK.set(self.0.take());
    }
}

/// Work for other threads that is a part of what this one looks at.
pub fn share<A, T>(work: impl Fn(A) -> T + Sync) -> impl Fn(A) -> T + Sync {
    let look = LOOK.with_borrow(Clone::clone);
    move |part| {
        let _within = Within::new(look.clone());
        work(part)
    }
}

/// Calls `work`, which can look at files several times, and says with a number what all these looks have found. Two different
/// answers hardly ever share it. None if nobody can say.
#[cfg_attr(not(feature = "python"), expect(dead_code, reason = "only Python looks in several steps"))]
pub fn listen<T>(work: impl FnOnce() -> T) -> (T, Option<u64>) {
    let before = HEARD.replace(Heard::All(0));
    let made = work();
    match HEARD.replace(before) {
        Heard::All(print) => (made, Some(print)),
        _ => (made, None),
    }
}

/// Looks at something within another look, and says what it is if somebody [listens](listen).
pub fn hear<T>(work: impl FnOnce() -> Result<T>, print: impl Fn(&T) -> u64) -> Result<T> {
    let before = HEARD.replace(Heard::Nobody);
    let made = work();
    HEARD.set(match before {
        Heard::All(all) => {
            let one = made.as_ref().map(print).map_err(|error| steady::print(error.text()));
            Heard::All(steady::print(&(all, one)))
        }
        other => other,
    });
    made
}

/// Somebody has found something that is not in memory.
pub fn hear_nothing() {
    if let Heard::All(_) = HEARD.get() {
        HEARD.set(Heard::Unknown);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_comes_from_before_the_last_read() {
        let (again, reads) = (Again::along(), Cell::new(0));
        let ask = |range: Range<u64>| {
            let read = |out: &mut [u8]| {
                out.fill(reads.replace(reads.get() + 1));
                Ok(())
            };
            let (bytes, from) = again.latest(range.clone(), 100, read).unwrap().unwrap();
            assert!(bytes.len() >= from + (range.end - range.start) as usize);
            bytes[from]
        };
        assert_eq!([ask(500..510), ask(520..600), ask(500..501)], [0, 0, 0]);
        // One byte more needs all of it again, and then the part before is gone.
        assert_eq!([ask(520..601), ask(519..530), ask(519..530), ask(600..601)], [1, 2, 2, 2]);
        assert_eq!([ask(0..1000), ask(900..1000), ask(0..10)], [3, 3, 3]);
        again.go_on();
        assert_eq!([ask(0..10), ask(0..10)], [4, 4]);
        // Somebody who began earlier and is done later keeps nothing.
        let slow = again.latest(200..210, 100, |_| {
            assert_eq!(ask(700..710), 5);
            Ok(())
        });
        assert!(slow.is_some_and(|found| found.is_ok()) && ask(700..710) == 5);
        assert!(Again::default().latest(0..1, 1, |_| Ok(())).is_none());
        assert!(again.latest(0..1, 1, |_| Err(crate::Error::File("no".into()))).unwrap().is_err());
    }

    #[test]
    fn another_look_keeps_only_what_is_checked() {
        let first = Again::along();
        let next = Again::after(&first);
        assert!(first.is_first() && !next.is_first());
        let is_kept = |are_checked| std::ptr::eq(first.structures(are_checked), next.structures(are_checked));
        assert!(is_kept(true) && !is_kept(false));
    }
}
