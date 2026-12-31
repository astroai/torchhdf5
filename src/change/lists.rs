//! The lists of free parts that a file can have, so that the next program that changes it uses them too.
//!
//! They are true only while nobody changes the file. So before the first change, the file says that it has none, and new
//! ones come to its end when it is closed. A program that ends in the middle leaves a file without them, in which nothing
//! is wrong: some bytes are just never used again.

use std::ops::{Range, RangeInclusive};

use super::room::{Rooms, Use};
use crate::btree2::bytes_for;
use crate::cursor::Cursor;
use crate::error::{Result, argument, damaged, unsupported};
use crate::object::{Header, kind};
use crate::store::Store;
use crate::write::pen::{NOWHERE, Pen};

/// There can be one for each kind of structure, for the numbers and for heaps, and the same again for what is longer than a
/// page.
const LISTS: usize = 12;
/// Which of them we write, as the HDF5 library does for a file on a disk.
const OF_STRUCTURES: usize = 0;
const OF_NUMBERS: usize = 2;
const OF_PAGES: usize = 6;
/// The one for heaps with lists of different lengths, which are like numbers.
const OF_HEAPS: usize = 3;
/// Pieces from here on are for numbers, if the file has no pages.
const LONG: u64 = 4096;
/// Bytes of the head of a list.
const HEAD: u64 = 82;

/// How a file uses its room, as a message for the whole file says.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Habit {
    pub strategy: Strategy,
    /// Whether it has lists of its free parts when nobody changes it.
    pub has_lists: bool,
    /// Pieces with fewer bytes are in no list.
    pub least: u64,
    /// How many bytes a page has.
    pub page: u64,
    /// Structures may not be so near to the end of a page.
    margin: u16,
    lists: [u64; LISTS],
}

/// What the HDF5 library does with new things and with free room.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Strategy {
    /// It uses free room, and puts small things together.
    #[default]
    Free = 0,
    /// The same, with structures and numbers on pages of their own.
    Pages = 1,
    /// It only puts small things together.
    Together = 2,
    /// It puts everything at the end.
    End = 3,
}

impl Strategy {
    pub const ALL: [Self; 4] = [Self::Free, Self::Pages, Self::Together, Self::End];
}

impl Default for Habit {
    fn default() -> Self {
        Self { strategy: Strategy::Free, has_lists: false, least: 1, page: 4096, margin: 0, lists: [NOWHERE; LISTS] }
    }
}

impl Habit {
    /// How many bytes a page can have. Some files have shorter ones, from tests of the HDF5 library.
    const PAGE: RangeInclusive<u64> = 512..=1 << 30;

    /// What the header behind the superblock says, if it says anything.
    pub fn of(header: &Header) -> Result<Option<Self>> {
        // A program that did not know this message has changed the file since, so it is not true any more.
        const WAS_UNKNOWN: u8 = 0x20;
        let message = header.find(kind::FREE_ROOM).filter(|message| message.flags & WAS_UNKNOWN == 0);
        message.map(|message| Self::parse(message.data())).transpose()
    }

    fn parse(message: &[u8]) -> Result<Self> {
        let mut cursor = Cursor::new(message);
        let mut habit = Self::default();
        let known = |code: u8| match Strategy::ALL.get(usize::from(code)) {
            Some(strategy) => Ok(*strategy),
            None => damaged("the file uses its room in an unknown way"),
        };
        let count = match cursor.u8()? {
            // Only test versions of HDF5 1.10 have written it.
            0 => {
                let code = cursor.u8()?;
                habit.has_lists = code == 1;
                // It had no pages then, and no number for them.
                habit.strategy = known(if code < 3 { code.checked_sub(1).map_or(u8::MAX, |_| 0) } else { code - 1 })?;
                habit.least = cursor.u64()?;
                LISTS / 2
            }
            1 => {
                (habit.strategy, habit.has_lists) = (known(cursor.u8()?)?, cursor.u8()? != 0);
                (habit.least, habit.page, habit.margin) = (cursor.u64()?, cursor.u64()?, cursor.u16()?);
                // Where the file ended before it had its lists. Nobody needs that any more.
                cursor.skip(8)?;
                LISTS
            }
            version => return unsupported(format!("version {version} of how a file uses its room is not known yet")),
        };
        if habit.page == 0 || habit.page > *Self::PAGE.end() {
            return damaged("the pages of the file have an impossible size");
        }
        if habit.has_lists {
            habit.lists[..count].iter_mut().try_for_each(|list| cursor.u64().map(|address| *list = address))?;
        }
        Ok(habit)
    }

    /// The message about it, for a file that ends there.
    pub fn message(&self, end: u64) -> Vec<u8> {
        let head = Pen(vec![1, self.strategy as u8, self.has_lists.into()]);
        let pen = head.u64(self.least).u64(self.page).u16(self.margin).u64(end);
        if self.has_lists { pen.all(&self.lists) } else { pen }.0
    }

    /// How many bytes the pages have, if structures and numbers are apart.
    pub fn pages(&self) -> Option<u64> {
        (self.strategy == Strategy::Pages).then_some(self.page)
    }

    /// Whether it is what a file does that says nothing about it.
    pub fn is_usual(&self) -> bool {
        *self == Self::default()
    }

    /// Whether there are lists in the file now.
    pub fn is_listed(&self) -> bool {
        self.lists != [NOWHERE; LISTS]
    }

    pub fn forget_lists(&mut self) {
        self.lists = [NOWHERE; LISTS];
    }

    /// Whether a new file can be so.
    pub fn check_new(&self) -> Result<()> {
        if Self::PAGE.contains(&self.page) { Ok(()) } else { argument("a page of a file has 512 bytes to 1 GB") }
    }

    /// Whether we can change such a file.
    pub fn check(&self) -> Result<()> {
        if self.margin != 0 {
            return unsupported("this file keeps the ends of its pages free, and cannot be changed yet");
        }
        Ok(())
    }

    /// The lists in the file: what they say is free, and where they are. If something cannot be true, there is nothing
    /// that is free: it costs some bytes, and what others need stays as it is.
    pub fn read(&self, store: &Store) -> Lists {
        let mut lists = Lists::default();
        for (number, &address) in self.lists.iter().enumerate().filter(|(_, address)| **address != NOWHERE) {
            let what = match number {
                OF_PAGES.. => None,
                OF_NUMBERS | OF_HEAPS => Some(Use::Numbers),
                _ => Some(Use::Structure),
            };
            if lists.read(store, address, what).is_err() {
                return Lists::default();
            }
        }
        if lists.are_apart(store) { lists } else { Lists::default() }
    }

    /// Writes down what is free, for a file that ends there now. The answer is what comes to its end, which is as long as
    /// some pages if the file has them.
    pub fn list(&mut self, rooms: &Rooms) -> Vec<u8> {
        let end = rooms.end;
        let mut parts: [Vec<Part>; LISTS] = Default::default();
        for (piece, what) in rooms.all() {
            let len = piece.end - piece.start;
            let (number, kind) = match (self.pages(), what) {
                (Some(_), None) => (OF_PAGES, 2),
                (Some(_), Some(Use::Structure)) => (OF_STRUCTURES, 1),
                (Some(_), Some(Use::Numbers)) => (OF_NUMBERS, 1),
                (None, _) => (if len < LONG { OF_STRUCTURES } else { OF_NUMBERS }, 0),
            };
            if len >= self.least {
                parts[number].push((len, piece.start, kind));
            }
        }
        self.forget_lists();
        parts.iter_mut().for_each(|parts| parts.sort_unstable());
        let plan = Plan::of(&parts, self.least.max(1), self.pages());
        for (number, piece) in &plan.free {
            let part = (piece.end - piece.start, end + piece.start, if *number == OF_PAGES { 2 } else { 1 });
            let parts = &mut parts[*number];
            parts.insert(parts.partition_point(|other| *other < part), part);
        }
        let mut all = vec![0; plan.end as usize];
        for (number, head, place) in plan.places {
            let parts = &parts[number];
            self.lists[number] = end + head;
            let body = body(parts, end + head);
            let (count, len) = (parts.len() as u64, body.len() as u64);
            let free = parts.iter().map(|part| part.0).sum();
            // When it gets shorter or longer, in percent, and how many bits an address has. The library writes the same.
            let about = Pen(b"FSHD\0\x01".to_vec()).all(&[free, count, count, 0]).u16(3).u16(80).u16(120).u16(63);
            // The library cannot do anything with a list that has more room than it needs.
            let about = about.all(&[i64::MAX as u64, end + place, len, len]).check().0;
            all[head as usize..][..about.len()].copy_from_slice(&about);
            all[place as usize..][..body.len()].copy_from_slice(&body);
        }
        all
    }
}

/// Where the lists come behind the end of a file. Places here count from there.
#[derive(Clone, Default)]
struct Plan {
    /// The number of each list, where its head is, and where the list itself is.
    places: Vec<(usize, u64, u64)>,
    /// What they leave free on their pages, and the numbers of the lists that say so.
    free: Vec<(usize, Range<u64>)>,
    end: u64,
}

impl Plan {
    /// A plan for these lists. What they leave free needs a place in a list too, which can make it longer. So this looks for
    /// a plan where all of it fits. If there is none, some bytes of the file are never used.
    fn of(parts: &[Vec<Part>; LISTS], least: u64, page: Option<u64>) -> Self {
        const ROUNDS: usize = 8;
        let len = |piece: &Range<u64>| piece.end - piece.start;
        let lens = |list: &Vec<Part>| list.chunk_by(|one, other| one.0 == other.0).count() as u64;
        let lens: Vec<_> = parts.iter().map(lens).collect();
        let with = |free: &[(usize, Range<u64>)]| {
            let mut plan = Self::default();
            for (number, parts) in parts.iter().enumerate() {
                let mut new: Vec<_> =
                    free.iter().filter(|(list, _)| *list == number).map(|(_, piece)| len(piece)).collect();
                let count = (parts.len() + new.len()) as u64;
                new.sort_unstable();
                new.dedup();
                new.retain(|new| parts.binary_search_by_key(new, |part| part.0).is_err());
                if count > 0 {
                    let head = plan.put(HEAD, page);
                    let place = plan.put(bytes_of(count, lens[number] + new.len() as u64), page);
                    plan.places.push((number, head, place));
                }
            }
            if let Some(page) = page {
                plan.go_to_page(page, OF_STRUCTURES);
            }
            plan.free.retain(|(_, piece)| len(piece) >= least);
            plan
        };
        let mut best = Self { free: vec![], ..with(&[]) };
        let mut next = with(&[]).free;
        for _ in 0..ROUNDS {
            let plan = with(&next);
            let has = |(list, piece): &(usize, Range<u64>)| {
                plan.free.iter().any(|(own, free)| own == list && free.start <= piece.start && piece.end <= free.end)
            };
            let sum = |free: &[(usize, Range<u64>)]| free.iter().map(|(_, piece)| len(piece)).sum::<u64>();
            let (is_done, is_better) = (plan.free == next, next.iter().all(has) && sum(&next) > sum(&best.free));
            let free = std::mem::replace(&mut next, plan.free.clone());
            if is_better {
                best = Self { free, ..plan };
            }
            if is_done {
                break;
            }
        }
        best
    }

    /// A place for something. If it is shorter than a page, it is on one of them, and if it is longer, it has pages of its
    /// own.
    fn put(&mut self, len: u64, page: Option<u64>) -> u64 {
        if let Some(page) = page.filter(|page| self.end % page + len > *page) {
            self.go_to_page(page, OF_STRUCTURES);
        }
        let place = self.end;
        self.end += len;
        if let Some(page) = page.filter(|page| len > *page) {
            self.go_to_page(page, OF_PAGES);
        }
        place
    }

    /// Goes on with the next page. What is left of this one is for that list.
    fn go_to_page(&mut self, page: u64, list: usize) {
        let next = self.end.next_multiple_of(page);
        if next > self.end {
            self.free.push((list, self.end..next));
        }
        self.end = next;
    }
}

/// A free piece: how long it is, where it begins, and its kind.
type Part = (u64, u64, u8);

/// How many bytes a list with so many pieces takes, which have so many different lengths.
fn bytes_of(count: u64, lens: u64) -> u64 {
    17 + lens * (bytes_for(count) as u64 + 8) + count * 9
}

/// A list. Pieces with the same length come together.
fn body(parts: &[Part], head: u64) -> Vec<u8> {
    let width = bytes_for(parts.len() as u64);
    let mut pen = Pen(b"FSSE\0".to_vec()).u64(head);
    for same in parts.chunk_by(|one, other| one.0 == other.0) {
        pen = pen.put(&(same.len() as u64).to_le_bytes()[..width]).u64(same[0].0);
        pen = same.iter().fold(pen, |pen, (_, start, kind)| pen.u64(*start).put(&[*kind]));
    }
    pen.check().0
}

/// What the lists of a file say.
#[derive(Default)]
pub struct Lists {
    pub free: Vec<(Range<u64>, Option<Use>)>,
    /// Where they are.
    pub places: Vec<Range<u64>>,
}

impl Lists {
    /// How many bytes they say are free.
    pub fn free_room(&self) -> u64 {
        self.free.iter().map(|(piece, _)| piece.end - piece.start).sum()
    }

    fn read(&mut self, store: &Store, address: u64, what: Option<Use>) -> Result<()> {
        let head = store.checked(address, HEAD, Some(b"FSHD"))?;
        self.places.push(address..address + HEAD);
        let mut cursor = Cursor::new(&head);
        if (cursor.u8()?, cursor.u8()?) != (0, 1) {
            return damaged("a list of free parts is of an unknown kind");
        }
        // How many bytes are free altogether, and all pieces, also those that are in no list.
        cursor.skip(16)?;
        let count = cursor.u64()?;
        cursor.skip(8 + 2 + 2 + 2)?;
        let (bits, most) = (cursor.u16()?, cursor.u64()?);
        let place = cursor.address(store.sizes)?;
        let (used, len) = (cursor.u64()?, cursor.u64()?);
        let Some(place) = place.filter(|_| count > 0) else { return Ok(()) };
        store.position(place, len)?;
        self.places.push(place..place + len);
        let list = store.checked(place, used, Some(b"FSSE"))?;
        let mut cursor = Cursor::new(&list);
        if (cursor.u8()?, cursor.u64()?) != (0, address) {
            return damaged("a list of free parts belongs to another one");
        }
        let (counts, starts, lens) = (bytes_for(count), usize::from(bits.div_ceil(8)).clamp(1, 8), bytes_for(most));
        let mut left = count;
        while left > 0 {
            let (same, len) = (cursor.uint(counts)?, cursor.uint(lens)?);
            if same == 0 || same > left || len == 0 {
                return damaged("a list of free parts has another number of them than it says");
            }
            left -= same;
            for _ in 0..same {
                let start = cursor.uint(starts)?;
                cursor.skip(1)?;
                store.position(start, len)?;
                self.free.push((start..start + len, what));
            }
        }
        Ok(())
    }

    /// Whether no byte is in two of its parts, and none of them has what every file needs.
    fn are_apart(&self, store: &Store) -> bool {
        let needed =
            [Some(0), Some(store.root().0), store.extension()].into_iter().flatten().map(|start| start..start + 1);
        let mut all: Vec<_> =
            self.free.iter().map(|(piece, _)| piece.clone()).chain(self.places.clone()).chain(needed).collect();
        all.sort_unstable_by_key(|piece| piece.start);
        all.windows(2).all(|two| two[0].end <= two[1].start)
    }
}
