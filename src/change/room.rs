//! Which parts of a file are free.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

/// Structures up to this size lie together, and none of them crosses the border of a page of memory. The system writes a
/// page as a whole or not at all if it ends a program in the middle.
pub const PAGE: u64 = 4096;
/// Pieces for small structures have about so many bytes.
const SMALL: (u64, u64) = (2 << 10, 64 << 10);
/// So many free pieces that are long enough are looked at, because of where they begin.
const TRIES: usize = 16;

/// Free parts of a file that somebody changes. All places are addresses.
#[derive(Default)]
pub struct Rooms {
    /// Where the file ends.
    pub end: u64,
    /// From here on, all bytes are zeros, because nobody has written any.
    pub clean: u64,
    by_start: BTreeMap<u64, u64>,
    by_len: BTreeSet<(u64, u64)>,
    /// Parts that will be free when the file no longer refers to them.
    left: Vec<Range<u64>>,
    /// The piece for the next small structures.
    small: Range<u64>,
    /// How long the next one is.
    next: u64,
    /// What comes in front of address 0. Pages count from there.
    base: u64,
    /// After how many bytes another file begins, if there are several.
    part: Option<u64>,
    /// Others may still read what is free now.
    is_read: bool,
}

impl Rooms {
    pub fn new(end: u64, base: u64, part: Option<u64>) -> Self {
        Self { end, clean: end, next: SMALL.0, base, part, ..Self::default() }
    }

    /// Room for so many bytes at a multiple of `unit`.
    pub fn take(&mut self, bytes: u64, unit: u64) -> u64 {
        if bytes == 0 {
            return self.end;
        }
        if let Some(start) = self.take_free(bytes, unit) {
            return start;
        }
        if bytes >= SMALL.1 / 4 || unit > 64 {
            return self.take_end(bytes, unit);
        }
        if let Some(start) = self.fit(&self.small, bytes, unit) {
            self.cut(start, bytes);
            return start;
        }
        let rest = std::mem::take(&mut self.small);
        self.free(rest);
        // There can be a border in it, or one of both kinds.
        let more = if self.part.is_some() { 2 * PAGE } else { PAGE };
        let len = self.next.max(bytes.next_multiple_of(PAGE) + more);
        self.next = (2 * self.next).min(SMALL.1);
        let start = self.take_end(len, 8);
        self.small = start..start + len;
        let start = self.fit(&self.small, bytes, unit).expect("a new piece has room for the borders");
        self.cut(start, bytes);
        start
    }

    /// Takes a part of the piece for small structures.
    fn cut(&mut self, start: u64, bytes: u64) {
        let piece = std::mem::take(&mut self.small);
        self.free(piece.start..start);
        self.small = start + bytes..piece.end;
    }

    /// What is left of the last piece for small structures.
    pub fn rest(&self) -> Range<u64> {
        self.small.clone()
    }

    fn take_free(&mut self, bytes: u64, unit: u64) -> Option<u64> {
        let near = self.by_len.range((bytes, 0)..).take(TRIES);
        let mut fits = near.filter_map(|&(len, at)| Some((at..at + len, self.fit(&(at..at + len), bytes, unit)?)));
        let (piece, start) = fits.next()?;
        self.by_start.remove(&piece.start);
        self.by_len.remove(&(piece.end - piece.start, piece.start));
        self.free(piece.start..start);
        self.free(start + bytes..piece.end);
        Some(start)
    }

    fn take_end(&mut self, bytes: u64, unit: u64) -> u64 {
        let start = self.end.next_multiple_of(unit);
        let gap = self.end..start;
        self.end = start + bytes;
        self.free(gap);
        self.clean = self.clean.max(self.end);
        start
    }

    /// Says that nobody needs these bytes.
    pub fn free(&mut self, mut piece: Range<u64>) {
        if piece.is_empty() {
            return;
        }
        if let Some((&start, &end)) = self.by_start.range(..piece.start).next_back()
            && end == piece.start
        {
            self.forget(start, end);
            piece.start = start;
        }
        if let Some(&end) = self.by_start.get(&piece.end) {
            self.forget(piece.end, end);
            piece.end = end;
        }
        self.by_start.insert(piece.start, piece.end);
        self.by_len.insert((piece.end - piece.start, piece.start));
    }

    fn forget(&mut self, start: u64, end: u64) {
        self.by_start.remove(&start);
        self.by_len.remove(&(end - start, start));
    }

    /// Says that nobody needs these bytes after the next step.
    pub fn leave(&mut self, piece: Range<u64>) {
        self.left.push(piece);
    }

    /// How many parts will be free after the next step.
    pub fn count_left(&self) -> usize {
        self.left.len()
    }

    /// Forgets the last parts of which somebody has said so, because there was no step.
    pub fn keep_left(&mut self, count: usize) {
        self.left.truncate(count);
    }

    /// The next step is done. The answer is what is free since then.
    pub fn done(&mut self) -> Vec<Range<u64>> {
        let left = std::mem::take(&mut self.left);
        if self.is_read {
            return vec![];
        }
        left.iter().for_each(|piece| self.free(piece.clone()));
        left
    }

    /// From now on, what the file no longer refers to stays as it is.
    pub fn stop_using_again(&mut self) {
        self.is_read = true;
        self.by_start.clear();
        self.by_len.clear();
    }

    /// Nobody reads the file any more.
    pub fn use_again(&mut self) {
        self.is_read = false;
    }

    pub fn is_read(&self) -> bool {
        self.is_read
    }

    /// Where so many bytes can begin in a free piece.
    fn fit(&self, piece: &Range<u64>, bytes: u64, unit: u64) -> Option<u64> {
        let mut start = piece.start.next_multiple_of(unit);
        // Behind the border of a page, there can be one of a part of the file.
        while bytes <= PAGE && unit > 1 && start + bytes <= piece.end {
            let at = self.base + start;
            let borders = [Some(PAGE), self.part].into_iter().flatten().map(|size| at.next_multiple_of(size));
            let Some(border) = borders.filter(|&border| at < border && border < at + bytes).min() else { break };
            start = (border - self.base).next_multiple_of(unit);
        }
        (start + bytes <= piece.end).then_some(start)
    }

    /// Gives back what is free at the end of the file.
    pub fn trim(&mut self) {
        let rest = std::mem::take(&mut self.small);
        self.free(rest);
        self.next = SMALL.0;
        if let Some((&start, &end)) = self.by_start.iter().next_back()
            && end == self.end
        {
            self.forget(start, end);
            self.end = start;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A few hundred pieces come and go. No two of them may share a byte, and nothing may get lost.
    #[test]
    fn pieces_come_and_go() {
        pieces_with(None);
        pieces_with(Some((1 << 15) - 1));
    }

    fn pieces_with(part: Option<u64>) {
        let mut rooms = Rooms::new(1000, 512, part);
        let mut used: Vec<Range<u64>> = vec![];
        let mut random = 7u64;
        let mut next = |most: u64| {
            random = random.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            (random >> 33) % most
        };
        for _ in 0..5000 {
            if next(5) < 3 || used.is_empty() {
                let (bytes, unit) = ([40, 5000, 100_000][next(3) as usize], [1, 8, 4096][next(3) as usize]);
                let bytes = 1 + next(bytes);
                let start = rooms.take(bytes, unit);
                assert_eq!(start % unit, 0);
                assert!(start >= 1000 && start + bytes <= rooms.end);
                assert!(used.iter().all(|other| start + bytes <= other.start || other.end <= start));
                let end = start + bytes - 1;
                for size in [Some(PAGE), part].into_iter().flatten() {
                    assert!(bytes > PAGE || unit != 8 || (512 + start) / size == (512 + end) / size);
                }
                used.push(start..start + bytes);
            } else {
                let piece = used.swap_remove(next(used.len() as u64) as usize);
                rooms.leave(piece);
                rooms.done();
            }
        }
        let free = |rooms: &Rooms| rooms.by_len.iter().map(|piece| piece.0).sum::<u64>();
        rooms.trim();
        let all: u64 = used.iter().map(|piece| piece.end - piece.start).sum();
        assert_eq!(free(&rooms) + all, rooms.end - 1000);
        used.into_iter().for_each(|piece| rooms.free(piece));
        rooms.trim();
        assert_eq!((rooms.end, free(&rooms)), (1000, 0));
    }
}
