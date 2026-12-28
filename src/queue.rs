//! Several large datasets of a file that is far away, one after the other. Each comes in many parts. When all parts of one
//! are on their way, there is room for the first ones of the next, so nobody waits for those later.

use std::cell::RefCell;
use std::collections::VecDeque;
use std::ops::Range;

use crate::glance;
use crate::hash::Map;
use crate::near::Part;
use crate::store::Seen;

thread_local! {
    static QUEUE: RefCell<Option<Queue>> = const { RefCell::new(None) };
}

struct Queue {
    /// The file that has all of them.
    store: usize,
    /// The first parts of each, with its number, in the order in which they will be read.
    waiting: VecDeque<(usize, Range<u64>)>,
    /// Those that are on their way, by where they begin.
    asked: Map<u64, (usize, Range<u64>, Part)>,
}

/// The queue of this thread, for as long as this exists.
pub struct Within(Option<Queue>);

impl Within {
    pub fn new(store: usize) -> Self {
        Self(QUEUE.replace(Some(Queue { store, waiting: VecDeque::new(), asked: Map::default() })))
    }
}

impl Drop for Within {
    fn drop(&mut self) {
        QUEUE.set(self.0.take());
    }
}

fn with<T>(store: usize, work: impl FnOnce(&mut Queue) -> T) -> Option<T> {
    QUEUE.with_borrow_mut(|queue| queue.as_mut().filter(|queue| queue.store == store).map(work))
}

/// Dataset number `number` will need these first.
pub fn add(store: usize, number: usize, ranges: Vec<Range<u64>>) {
    with(store, |queue| queue.waiting.extend(ranges.into_iter().map(|range| (number, range))));
}

/// Calls `work`, which reads this dataset. It gets those of its parts that are on their way already, and asks for the
/// others itself.
pub fn read<T>(store: usize, number: usize, work: impl FnOnce() -> T) -> T {
    with(store, |queue| queue.waiting.retain(|waiting| waiting.0 != number));
    let made = work();
    let left: Option<Vec<_>> = with(store, |queue| queue.asked.extract_if(|_, asked| asked.0 == number).collect());
    drop(left);
    made
}

/// A part that is on its way.
pub fn take(store: usize, range: &Range<u64>) -> Option<Part> {
    with(
        store,
        |queue| {
            if queue.asked.get(&range.start)?.1 == *range { queue.asked.remove(&range.start) } else { None }
        },
    )?
    .map(|asked| asked.2)
}

/// Asks for the next ones, if so many bytes may be on their way for them.
pub fn ask_more(file: &Seen, most: u64) {
    if glance::is_at(file.name()) {
        // Somebody only looks what is here.
        return;
    }
    let next = with(file.name(), |queue| {
        let mut bytes: u64 = queue.asked.values().map(|(_, range, _)| range.end - range.start).sum();
        let mut next = vec![];
        while bytes < most
            && let Some(waiting) = queue.waiting.pop_front()
        {
            bytes += waiting.1.end - waiting.1.start;
            next.push(waiting);
        }
        next
    });
    let Some(next) = next.filter(|next| !next.is_empty()) else { return };
    // If this fails, so does whoever needs them, and says why.
    let ranges: Vec<_> = next.iter().map(|waiting| waiting.1.clone()).collect();
    let Ok(parts) = file.ask(&ranges) else { return };
    let parts = next.into_iter().zip(parts).map(|((number, range), part)| (range.start, (number, range, part)));
    with(file.name(), |queue| queue.asked.extend(parts));
}
