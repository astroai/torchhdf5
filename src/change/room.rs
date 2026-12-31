//! Which parts of a file are free.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;

/// Structures up to this size lie together, and none of them crosses the border of a page of memory. The system writes a
/// page as a whole or not at all if it ends a program in the middle.
pub const PAGE: u64 = 4096;
/// Pieces for small structures have about so many bytes.
const SMALL: (u64, u64) = (2 << 10, 64 << 10);
/// So many free pieces that are long enough are looked at, because of where they begin.
const TRIES: usize = 16;

/// What somebody needs room for. A file in pages has them on different pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Use {
    /// What says where everything is and what it means.
    Structure,
    /// The elements of datasets, packed or not.
    Numbers,
}

/// Where new things go in a file that changes. That is not in the file, so each program decides it.
#[derive(Clone, Copy, Debug)]
pub struct Rule {
    /// What has so many bytes or more begins at a multiple of `unit`, such as a stripe of a parallel file system. A file in
    /// pages has its own rule.
    pub long: u64,
    pub unit: u64,
    /// Structures come together in pieces of so many bytes, and the first of them is the beginning of a new file. Then a
    /// program needs only one request for all of them.
    pub block: Option<u64>,
}

impl Default for Rule {
    fn default() -> Self {
        Self { long: 1, unit: 1, block: None }
    }
}

/// Free pieces, each with its start and its end.
#[derive(Default)]
struct Pool {
    by_start: BTreeMap<u64, u64>,
    by_len: BTreeSet<(u64, u64)>,
}

impl Pool {
    fn put(&mut self, piece: &Range<u64>) {
        if !piece.is_empty() {
            self.by_start.insert(piece.start, piece.end);
            self.by_len.insert((piece.end - piece.start, piece.start));
        }
    }

    fn remove(&mut self, piece: &Range<u64>) {
        self.by_start.remove(&piece.start);
        self.by_len.remove(&(piece.end - piece.start, piece.start));
    }

    /// Adds a piece, together with its neighbours as far as they are within these limits. The answer is all of it.
    fn join(&mut self, mut piece: Range<u64>, limits: &Range<u64>) -> Range<u64> {
        if piece.is_empty() {
            return piece;
        }
        if let Some((&start, &end)) = self.by_start.range(limits.start..piece.start).next_back()
            && end == piece.start
        {
            self.remove(&(start..end));
            piece.start = start;
        }
        if piece.end < limits.end
            && let Some(&end) = self.by_start.get(&piece.end)
        {
            self.remove(&(piece.end..end));
            piece.end = end;
        }
        self.put(&piece);
        piece
    }

    /// Takes a piece in which so many bytes fit out of it. `fit` says where they can begin.
    fn take(&mut self, bytes: u64, fit: impl Fn(&Range<u64>) -> Option<u64>) -> Option<(Range<u64>, u64)> {
        let near = self.by_len.range((bytes, 0)..).take(TRIES);
        let mut fits = near.filter_map(|&(len, at)| Some((at..at + len, fit(&(at..at + len))?)));
        let found = fits.next()?;
        self.remove(&found.0);
        Some(found)
    }

    /// Takes the last piece, if it ends there.
    fn take_last(&mut self, end: u64) -> Option<u64> {
        let (&start, _) = self.by_start.iter().next_back().filter(|(_, last)| **last == end)?;
        self.remove(&(start..end));
        Some(start)
    }

    fn pieces(&self) -> impl Iterator<Item = Range<u64>> {
        self.by_start.iter().map(|(&start, &end)| start..end)
    }
}

/// Free parts of pages, for a file in which each page has either structures or numbers. What is longer than a page has
/// pages of its own. Programs that keep whole pages in memory then need only a few of them to find everything.
struct Pages {
    size: u64,
    /// What is on them. Nobody knows that of pages from before, which most likely have numbers.
    kinds: HashMap<u64, Page>,
    structures: Pool,
    numbers: Pool,
}

/// What a page has.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Structures,
    /// The end of a structure that is longer than a page. The HDF5 library reads such a one in another way than others, and
    /// puts nothing else there.
    End,
}

impl Pages {
    fn of(&mut self, what: Use) -> &mut Pool {
        if what == Use::Structure { &mut self.structures } else { &mut self.numbers }
    }

    /// Forgets what these whole pages had.
    fn clear(&mut self, whole: &Range<u64>) {
        for page in whole.start / self.size..whole.end / self.size {
            self.kinds.remove(&page);
        }
    }
}

const EVERYTHING: Range<u64> = 0..u64::MAX;

/// Free parts of a file that somebody changes. All places are addresses.
#[derive(Default)]
pub struct Rooms {
    /// Where the file ends.
    pub end: u64,
    /// From here on, all bytes are zeros, because nobody has written any.
    clean: u64,
    /// What is free, except for parts of the pages that structures or numbers share.
    free: Pool,
    pages: Option<Pages>,
    /// Parts that will be free when the file no longer refers to them.
    left: Vec<Range<u64>>,
    /// The piece for the next small structures.
    small: Range<u64>,
    /// How long the next one is.
    next: u64,
    rule: Rule,
    /// What comes in front of address 0. Pages of memory count from there.
    base: u64,
    /// After how many bytes another file begins, if there are several.
    part: Option<u64>,
    /// Others may still read what is free now.
    is_read: bool,
    /// Numbers have a file of their own, with its own room. Its places are this much smaller than their addresses.
    numbers: Option<(u64, Box<Rooms>)>,
}

impl Rooms {
    /// `page` is how many bytes the pages of the file have, if structures and numbers are apart in it.
    pub fn new(end: u64, base: u64, part: Option<u64>, page: Option<u64>, rule: Rule) -> Self {
        let mut rooms = Self { end, clean: end, next: SMALL.0, rule, base, part, ..Self::default() };
        if let Some(size) = page {
            // The HDF5 library makes no file in which pages do not count from its start too.
            rooms.base = if base.is_multiple_of(size) { base } else { 0 };
            // A new file has its first structures there.
            let kinds = if end < size { HashMap::from([(0, Page::Structures)]) } else { HashMap::new() };
            rooms.pages = Some(Pages { size, kinds, structures: Pool::default(), numbers: Pool::default() });
            // The HDF5 library puts new pages where the file ends, and counts on it that this is where a page ends.
            let whole = end.next_multiple_of(size);
            (rooms.end, rooms.clean) = (whole, whole);
            rooms.free(end..whole);
        } else if let Some(block) = rule.block.filter(|_| end < PAGE) {
            rooms.small = end..block.max(end);
            rooms.end = rooms.small.end;
        }
        rooms
    }

    /// Puts numbers elsewhere, where they already have so many bytes, from this address on.
    pub fn split(&mut self, start: u64, len: u64) {
        let rule = Rule { block: None, ..self.rule };
        self.numbers = Some((start, Box::new(Self::new(len, 0, None, None, rule))));
    }

    /// Where the numbers end in their file, if they have one.
    pub fn end_of_numbers(&self) -> Option<u64> {
        self.numbers.as_ref().map(|(_, rooms)| rooms.end)
    }

    /// Whether all of these bytes are in front of the end.
    pub fn is_within(&self, at: u64, bytes: u64) -> bool {
        match &self.numbers {
            Some((start, rooms)) if at >= *start => rooms.is_within(at - start, bytes),
            _ => at.checked_add(bytes).is_some_and(|end| end <= self.end),
        }
    }

    /// From where on all bytes are zeros, because nobody has written any. New things of this kind go to the same file.
    pub fn clean_from(&self, what: Use) -> u64 {
        match &self.numbers {
            Some((start, rooms)) if what == Use::Numbers => start + rooms.clean,
            _ => self.clean,
        }
    }

    /// Says that the file where these are has the bytes up to the end, and no more.
    pub fn cut(&mut self, what: Use) {
        match &mut self.numbers {
            Some((_, rooms)) if what == Use::Numbers => rooms.clean = rooms.end,
            _ => self.clean = self.end,
        }
    }

    /// Room for so many bytes at a multiple of `unit`.
    pub fn take(&mut self, bytes: u64, unit: u64, what: Use) -> u64 {
        if what == Use::Numbers
            && let Some((start, rooms)) = &mut self.numbers
        {
            return *start + rooms.take(bytes, unit, what);
        }
        if bytes == 0 {
            return self.end;
        }
        if let Some(size) = self.pages.as_ref().map(|pages| pages.size) {
            return if bytes < size {
                self.take_part(bytes, unit, what, size)
            } else {
                self.take_pages(bytes, unit, what, size)
            };
        }
        let unit = if bytes < self.rule.long { unit } else { common(unit, self.rule.unit) };
        // Structures first go to the others, if they have a large piece.
        let is_apart = self.rule.block.is_some();
        if is_apart
            && what == Use::Structure
            && let Some(start) = self.take_small(bytes, unit)
        {
            return start;
        }
        if let Some(start) = self.take_free(bytes, unit) {
            return start;
        }
        if bytes >= SMALL.1 / 4 || unit > 64 || is_apart && what == Use::Numbers {
            return self.take_end(bytes, unit);
        }
        if let Some(start) = self.take_small(bytes, unit) {
            return start;
        }
        self.give_rest();
        // There can be a border in it, or one of both kinds.
        let more = if self.part.is_some() { 2 * PAGE } else { PAGE };
        let len = self.rule.block.unwrap_or(self.next).max(bytes.next_multiple_of(PAGE) + more);
        self.next = (2 * self.next).min(SMALL.1);
        let start = self.take_end(len, 8);
        self.small = start..start + len;
        self.take_small(bytes, unit).expect("a new piece has room for the borders")
    }

    /// Where a file can end that has so many bytes or more.
    pub fn whole(&self, end: u64) -> u64 {
        self.pages.as_ref().map_or(end, |pages| end.next_multiple_of(pages.size))
    }

    /// Takes a part of the piece for small structures.
    fn take_small(&mut self, bytes: u64, unit: u64) -> Option<u64> {
        let start = self.fit(&self.small, bytes, unit)?;
        let piece = std::mem::take(&mut self.small);
        self.free(piece.start..start);
        self.small = start + bytes..piece.end;
        Some(start)
    }

    /// Says that no more structures come to the last piece for them.
    pub fn give_rest(&mut self) {
        if let Some((_, rooms)) = &mut self.numbers {
            rooms.give_rest();
        }
        let rest = std::mem::take(&mut self.small);
        self.free(rest);
    }

    /// What is left of the last piece for small structures.
    pub fn rest(&self) -> Range<u64> {
        self.small.clone()
    }

    fn take_free(&mut self, bytes: u64, unit: u64) -> Option<u64> {
        let (base, part) = (self.base, self.part);
        let (piece, start) = self.free.take(bytes, |piece| fit(piece, bytes, unit, base, part))?;
        self.free(piece.start..start);
        self.free(start + bytes..piece.end);
        Some(start)
    }

    fn take_end(&mut self, bytes: u64, unit: u64) -> u64 {
        let start = (self.base + self.end).next_multiple_of(unit) - self.base;
        let gap = self.end..start;
        self.end = start + bytes;
        self.free(gap);
        self.clean = self.clean.max(self.end);
        start
    }

    /// Takes a part of a page.
    fn take_part(&mut self, bytes: u64, unit: u64, what: Use, size: u64) -> u64 {
        let (base, part) = (self.base, self.part);
        let within = |piece: &Range<u64>| fit(piece, bytes, unit, base, part);
        // The pages of the file can lie so that a border of one kind is always in the middle.
        let on_a_new_page = |piece: &Range<u64>| {
            let start = (base + piece.start).next_multiple_of(unit) - base;
            within(piece).or_else(|| Some(start).filter(|start| start + bytes <= piece.end))
        };
        let pages = self.pages.as_mut().expect("the file has pages");
        let mut found = pages.of(what).take(bytes, within);
        // Pages without a place for it at a multiple of `unit`.
        let mut others = vec![];
        while found.is_none() {
            let page = self.take_pages(size, 1, what, size);
            if what == Use::Structure {
                self.pages.as_mut().expect("the file has pages").kinds.insert(page / size, Page::Structures);
            }
            let page = page..page + size;
            match on_a_new_page(&page) {
                Some(start) => found = Some((page, start)),
                None => others.push(page),
            }
        }
        let (piece, start) = found.expect("the loop has found one");
        let pages = self.pages.as_mut().expect("the file has pages");
        pages.of(what).put(&(piece.start..start));
        pages.of(what).put(&(start + bytes..piece.end));
        others.into_iter().for_each(|page| self.free(page));
        start
    }

    /// Takes whole pages.
    fn take_pages(&mut self, bytes: u64, unit: u64, what: Use, size: u64) -> u64 {
        let base = self.base;
        let is_right = |at: &u64| (base + at).is_multiple_of(unit);
        let first = |from: u64| (from.div_ceil(size)..).map(|page| page * size).find(is_right);
        let all = bytes.next_multiple_of(size);
        let start = match self.free.take(all, |piece| first(piece.start).filter(|start| start + all <= piece.end)) {
            Some((piece, start)) => {
                self.free.put(&(piece.start..start));
                self.free.put(&(start + all..piece.end));
                start
            }
            None => {
                let start = first(self.end).expect("some page begins there");
                self.free.join(self.end..start, &EVERYTHING);
                self.end = start + all;
                self.clean = self.clean.max(self.end);
                start
            }
        };
        let pages = self.pages.as_mut().expect("the file has pages");
        pages.clear(&(start..start + all));
        if what == Use::Structure && all > bytes {
            pages.kinds.insert((start + all) / size - 1, Page::End);
        }
        self.free(start + bytes..start + all);
        start
    }

    /// Says that nobody needs these bytes.
    pub fn free(&mut self, piece: Range<u64>) {
        if piece.is_empty() {
            return;
        }
        if let Some((start, rooms)) = &mut self.numbers
            && piece.start >= *start
        {
            return rooms.free(piece.start - *start..piece.end - *start);
        }
        let Some(pages) = &mut self.pages else {
            self.free.join(piece, &EVERYTHING);
            return;
        };
        // Whole pages are for everybody. What is left at both ends belongs to its page.
        let (first, last) = (piece.start.next_multiple_of(pages.size), piece.end - piece.end % pages.size);
        let whole = first..last.max(first);
        let ends = if first > last { [piece, 0..0] } else { [piece.start..first, last..piece.end] };
        let mut all = vec![whole];
        for end in ends.into_iter().filter(|end| !end.is_empty()) {
            let number = end.start / pages.size;
            let page = number * pages.size..(number + 1) * pages.size;
            let pool = match pages.kinds.get(&number) {
                Some(Page::End) => {
                    all.push(end);
                    continue;
                }
                Some(Page::Structures) => &mut pages.structures,
                None => &mut pages.numbers,
            };
            if pool.join(end, &page) == page {
                pool.remove(&page);
                all.push(page);
            }
        }
        for piece in all.into_iter().filter(|piece| !piece.is_empty()) {
            self.free.join(piece, &EVERYTHING);
        }
    }

    /// Says what is on the pages of this piece. No use is that of whole pages, and of what is behind something long.
    pub fn mark(&mut self, piece: &Range<u64>, what: Option<Use>) {
        if let Some(pages) = &mut self.pages {
            let ends = [piece.start / pages.size, (piece.end - 1) / pages.size];
            match what {
                Some(Use::Numbers) => {}
                Some(Use::Structure) if piece.end - piece.start < pages.size => {
                    pages.kinds.extend(ends.map(|page| (page, Page::Structures)));
                }
                _ => pages.kinds.extend(ends.map(|page| (page, Page::End))),
            }
        }
    }

    pub fn has_pages(&self) -> bool {
        self.pages.is_some()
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
        self.free = Pool::default();
        if let Some((_, rooms)) = &mut self.numbers {
            rooms.stop_using_again();
        }
        if let Some(pages) = &mut self.pages {
            (pages.structures, pages.numbers) = Default::default();
        }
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
        fit(piece, bytes, unit, self.base, self.part)
    }

    /// Gives back what is free at the end of the file. A file in pages keeps the last one as a whole.
    pub fn trim(&mut self) {
        if let Some((_, rooms)) = &mut self.numbers {
            rooms.trim();
        }
        // The next structures come to the others if they have a large piece in the middle.
        if self.rule.block.is_none() || self.small.end == self.end {
            self.give_rest();
        }
        self.next = SMALL.0;
        if let Some(start) = self.free.take_last(self.end) {
            self.end = self.whole(start);
            self.free.put(&(start..self.end));
        }
    }

    /// All that is free, and what it was used for, if it is a part of a page.
    pub fn all(&self) -> Vec<(Range<u64>, Option<Use>)> {
        let of = |pool: &Pool, what: Option<Use>| pool.pieces().map(|piece| (piece, what)).collect::<Vec<_>>();
        let mut all = of(&self.free, None);
        if let Some(pages) = &self.pages {
            all.extend(of(&pages.structures, Some(Use::Structure)));
            all.extend(of(&pages.numbers, Some(Use::Numbers)));
        }
        if let Some((start, rooms)) = &self.numbers {
            let rest = [(rooms.rest(), None)].into_iter().filter(|(piece, _)| !piece.is_empty());
            let theirs = rooms.all().into_iter().chain(rest);
            all.extend(theirs.map(|(piece, what)| (piece.start + start..piece.end + start, what)));
        }
        all
    }
}

/// The least multiple of both.
fn common(one: u64, other: u64) -> u64 {
    let (mut a, mut b) = (one, other.max(1));
    while b > 0 {
        (a, b) = (b, a % b);
    }
    one / a * other.max(1)
}

/// Where so many bytes can begin in a free piece.
fn fit(piece: &Range<u64>, bytes: u64, unit: u64, base: u64, part: Option<u64>) -> Option<u64> {
    let next = |at: u64| at.next_multiple_of(unit) - base;
    let mut start = next(base + piece.start);
    // Behind the border of a page, there can be one of a part of the file.
    while bytes <= PAGE && unit > 1 && start + bytes <= piece.end {
        let at = base + start;
        let borders = [Some(PAGE), part].into_iter().flatten().map(|size| at.next_multiple_of(size));
        let Some(border) = borders.filter(|&border| at < border && border < at + bytes).min() else { break };
        start = next(border);
    }
    (start + bytes <= piece.end).then_some(start)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_in_a_file_of_their_own() {
        const FAR: u64 = u64::MAX / 2;
        let mut rooms = Rooms::new(1000, 0, None, None, Rule::default());
        rooms.split(FAR, 100);
        assert_eq!((rooms.clean_from(Use::Numbers), rooms.clean_from(Use::Structure)), (FAR + 100, 1000));
        let one = rooms.take(20_000, 8, Use::Numbers);
        let other = rooms.take(50_000, 4096, Use::Numbers);
        let structure = rooms.take(50, 8, Use::Structure);
        assert_eq!((one, other), (FAR + 104, FAR + 20_480));
        assert!(1000 <= structure && structure < rooms.end && rooms.end < 100_000);
        assert_eq!(rooms.end_of_numbers(), Some(70_480));
        rooms.leave(other..other + 50_000);
        rooms.leave(structure..structure + 50);
        rooms.done();
        rooms.trim();
        assert_eq!((rooms.end, rooms.end_of_numbers()), (1000, Some(20_104)));
        assert_eq!(rooms.all(), vec![(FAR + 100..FAR + 104, None)]);
        rooms.cut(Use::Numbers);
        assert_eq!(rooms.clean_from(Use::Numbers), FAR + 20_104);
    }

    /// Thousands of pieces come and go. No two of them may share a byte, and nothing may get lost.
    #[test]
    fn pieces_come_and_go() {
        let usual = Rule::default();
        pieces_with(None, None, usual);
        pieces_with(Some((1 << 15) - 1), None, usual);
        for page in [128, 512, 1000, 4096, 1 << 16] {
            pieces_with(None, Some(page), usual);
        }
        pieces_with(Some((1 << 15) - 1), Some(4096), usual);
        pieces_with(None, None, Rule { long: 2000, unit: 3 << 10, block: None });
        pieces_with(None, None, Rule { long: 1, unit: 1, block: Some(1 << 20) });
        pieces_with(Some((1 << 15) - 1), None, Rule { long: 100, unit: 5000, block: Some(10_000) });
    }

    fn pieces_with(part: Option<u64>, page: Option<u64>, rule: Rule) {
        let start_of_all = page.map_or(1000, |page| 1000u64.next_multiple_of(page));
        let mut rooms = Rooms::new(1000, 512, part, page, rule);
        let mut used: Vec<(Range<u64>, Use)> = vec![];
        let mut random = 7u64;
        let mut next = |most: u64| {
            random = random.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(0x1405_7B7E_F767_814F);
            (random >> 33) % most
        };
        let free = |rooms: &Rooms| rooms.all().iter().map(|(piece, _)| piece.end - piece.start).sum::<u64>();
        for step in 0..5000 {
            if next(5) < 3 || used.is_empty() {
                let (bytes, unit) = ([40, 5000, 100_000][next(3) as usize], [1, 8, 4096][next(3) as usize]);
                let (bytes, what) = (1 + next(bytes), [Use::Structure, Use::Numbers][next(2) as usize]);
                let start = rooms.take(bytes, unit, what);
                assert_eq!((rooms.base + start) % unit, 0);
                assert!(page.is_some() || bytes < rule.long || (512 + start).is_multiple_of(rule.unit));
                assert!(start >= 1000 && start + bytes <= rooms.end);
                assert!(used.iter().all(|(other, _)| start + bytes <= other.start || other.end <= start));
                let end = start + bytes - 1;
                let is_free = page.is_some() || bytes >= rule.long && rule.unit > 1;
                for size in [Some(PAGE), part].into_iter().flatten() {
                    assert!(is_free || bytes > PAGE || unit != 8 || (512 + start) / size == (512 + end) / size);
                }
                if let Some(page) = page {
                    assert_eq!(rooms.end % page, 0);
                    // What is no longer than a page is in one, and what is longer begins with one.
                    assert!(if bytes < page { start / page == end / page } else { start.is_multiple_of(page) });
                    let others = used.iter().filter(|(other, use_of_other)| {
                        let is_same = *use_of_other == what
                            && (what == Use::Numbers || bytes.max(other.end - other.start) < page);
                        !is_same && other.start / page <= end / page && start / page <= (other.end - 1) / page
                    });
                    assert_eq!(others.count(), 0, "a page has something else too");
                }
                used.push((start..start + bytes, what));
            } else {
                let (piece, _) = used.swap_remove(next(used.len() as u64) as usize);
                rooms.leave(piece);
                rooms.done();
            }
            if step % 500 == 0 {
                let rest = rooms.rest();
                let all: u64 = used.iter().map(|(piece, _)| piece.end - piece.start).sum();
                assert_eq!(free(&rooms) + rest.end - rest.start + all, rooms.end - 1000);
            }
        }
        rooms.give_rest();
        rooms.trim();
        let all: u64 = used.iter().map(|(piece, _)| piece.end - piece.start).sum();
        assert_eq!(free(&rooms) + all, rooms.end - 1000);
        used.into_iter().for_each(|(piece, _)| rooms.free(piece));
        rooms.trim();
        assert_eq!((rooms.end, free(&rooms)), (start_of_all, start_of_all - 1000));
    }
}
