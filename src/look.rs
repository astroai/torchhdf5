//! Whoever needs several structures of a file needs all of them from the same version of it. A list of names from before a
//! change and the place of one of them from after it would be a wrong answer, although nothing is damaged.
//!
//! So everything that is asked about a file is a look at it, see [`Store::look`](crate::store::Store::look): if another
//! program writes to the file meanwhile, all of it happens again. A look within another one at the same file is a part of
//! it. Threads that help to answer have to [`share`] the look.

use std::cell::{Cell, RefCell};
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

/// What a look has read that happens again, because the file changes all the time. The next one reads everything itself.
#[derive(Default)]
pub struct Again {
    pub head: Lock<Head>,
    pub blocks: Lock<Blocks>,
    pub structures: Lock<Structures>,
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
