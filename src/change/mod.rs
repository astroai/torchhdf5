//! Changes files that are there already.
//!
//! Every step first writes to parts of the file that nobody refers to, and then changes a single place that refers to them.
//! So a program that ends in the middle leaves a file that is as before the step or as after it, and never a broken one.

pub mod claim;
mod copy;
pub mod data;
mod group;
mod header;
mod index;
pub mod lists;
mod numbers;
mod object;
mod room;
mod scales;

pub use copy::Copying;
pub use data::{entries, entries_at};
pub use header::Draft;
pub use lists::{Habit, Strategy};
pub use object::{NewFile, Order};
pub use room::Rule;

use std::collections::BTreeMap;
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bolide_base::system::FileExt;
use bolide_base::{Source, pool};

use claim::Claim;
use data::Tray;
use lists::Lists;
use numbers::Ends;
use room::{Rooms, Use};

use crate::door::Disk;
use crate::error::{Error, Result, argument, damaged, unsupported};
use crate::file::Options;
use crate::object::{Header, kind};
use crate::store::Store;
use crate::write::out::{Out, Piece, keep};
use crate::write::pen::Pen;
use crate::write::tree;

/// So many bytes follow what was written, so that the length of the file is not written for each dataset.
const AHEAD: u64 = 64 << 10;
/// Threads write parts of so many bytes.
const AT_ONCE: usize = 8 << 20;

/// What a file needs that is open to be changed. The default is one that is closed.
#[derive(Default)]
pub struct Changes(Option<Box<State>>);

pub struct State {
    claim: Claim,
    disk: Disk,
    path: PathBuf,
    front: Front,
    rooms: Rooms,
    /// Where both parts end, if this is a split file.
    ends: Option<Ends>,
    /// Half of the most children of the nodes of groups and of chunks, and of the links in a list.
    halves: Halves,
    /// How the file uses its room, if it says so.
    habit: Option<Habit>,
    /// What is free in the file, as long as nobody has changed it.
    lists: Option<Lists>,
    /// Whether it still is as it was.
    is_old: bool,
    threads: Option<usize>,
    piece: Option<Piece>,
    /// Chunks that have changed, by the address of their dataset.
    trays: BTreeMap<u64, Tray>,
    /// Bytes of those that are not in the file yet.
    waiting: usize,
    /// Goes up with each of them.
    clock: u64,
}

impl State {
    fn count_waiting(&self) -> usize {
        self.trays.values().map(Tray::count).sum()
    }
}

#[derive(Clone, Copy)]
struct Halves {
    list: usize,
    group: usize,
    chunks: usize,
}

/// The superblock, as far as it changes.
struct Front {
    /// Where it is in the file, which is also where address 0 is.
    base: u64,
    version: u8,
    bytes: Vec<u8>,
    /// Where the file ends, as it says, or as it is if it is longer.
    end: u64,
}

impl Front {
    fn read(store: &Store, disk: &Disk) -> Result<(Self, Option<Halves>)> {
        let sizes = store.sizes;
        if (sizes.offset, sizes.length) != (8, 8) {
            return unsupported("only files with addresses of 8 bytes can be changed");
        }
        let base = store.position(0, 0)?;
        let bytes = store.front(52)?.to_vec();
        let version = bytes[8];
        let short = |at: usize| usize::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
        let halves = match version {
            0 => Some(Halves { list: short(16), group: short(18), chunks: 32 }),
            1 => Some(Halves { list: short(16), group: short(18), chunks: short(24) }),
            _ => None,
        };
        let mut front = Self { base, version, bytes, end: 0 };
        front.end = front.number(front.at_end()).saturating_sub(front.number(front.at_base()));
        let len = disk.halves().map_or(store.len(), |(_, [len, _])| len.saturating_sub(base));
        if front.end > len {
            return damaged("a part of the file is missing");
        }
        // Some programs put bytes of their own behind the end. Or the number is damaged, and new things must not come to
        // where others are.
        front.end = len;
        Ok((front, halves))
    }

    fn at_base(&self) -> usize {
        match self.version {
            0 => 24,
            1 => 28,
            _ => 12,
        }
    }

    fn at_end(&self) -> usize {
        self.at_base() + 16
    }

    fn number(&self, at: usize) -> u64 {
        self.bytes[at..].first_chunk().map_or(0, |bytes| u64::from_le_bytes(*bytes))
    }

    /// The flags that say that somebody writes to the file while others read it. Only new superblocks have them.
    fn with_mark(&mut self, is_shared: bool) -> Option<Vec<u8>> {
        const AT: usize = 11;
        const WRITTEN_AND_READ: u8 = 0b101;
        let flags = if is_shared { WRITTEN_AND_READ } else { 0 };
        if self.version != 3 || self.bytes[AT] == flags {
            return None;
        }
        self.bytes[AT] = flags;
        self.bytes = Pen(self.bytes[..44].to_vec()).check().0;
        Some(self.bytes.clone())
    }

    /// The bytes that say where the file ends, and where they are.
    fn with_end(&mut self, end: u64) -> (Vec<u8>, u64) {
        self.end = end;
        let at = self.at_end();
        let end = (end + self.number(self.at_base())).to_le_bytes();
        self.bytes[at..at + 8].copy_from_slice(&end);
        if self.version < 2 {
            return (end.to_vec(), at as u64);
        }
        self.bytes = Pen(self.bytes[..44].to_vec()).check().0;
        (self.bytes.clone(), 0)
    }
}

/// A file that others write to while it is open, but only through [`Hand`].
pub struct Live(pub Arc<fs::File>);

impl Source for Live {
    fn size(&self) -> u64 {
        self.0.metadata().map_or(0, |about| about.len())
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> bolide_base::Result<()> {
        self.0.read_exact_at(out, at).map_err(|error| Error::File(format!("the file cannot be read: {error}")))
    }

    fn is_far(&self) -> bool {
        false
    }
}

/// Opens a file to read and write, and keeps others from doing the same. `how` says whether it can be a new one.
fn open(path: &Path, how: &mut fs::OpenOptions, options: &Options) -> Result<Claim> {
    let disk = how.read(true).write(true).open(path).map_err(|error| Error::io(path, &error))?;
    Claim::new(disk, path, options.locks)
}

impl Changes {
    /// The store has the same file.
    pub fn open(
        store: &Store,
        claim: Claim,
        disk: Disk,
        path: PathBuf,
        rule: Rule,
        threads: Option<usize>,
    ) -> Result<Self> {
        /// Messages of the extension about the numbers of children, and about a table of messages that several objects have.
        const HALVES: u16 = 0x13;
        const TABLE: u16 = kind::SHARED_TABLE;
        let (front, halves) = Front::read(store, &disk)?;
        let mut halves =
            halves.unwrap_or(Halves { list: tree::HALVES.0, group: tree::HALVES.1, chunks: tree::OF_CHUNKS });
        if store.has_image() {
            return unsupported(
                "some structures of this file are in an image of a cache, so it cannot be changed yet. Copies of its objects \
                 in a new file can",
            );
        }
        let mut habit = None;
        if let Some(extension) = store.extension() {
            let header = Header::read(store, extension)?;
            if let Some(message) = header.find(HALVES) {
                let short = |at: usize| {
                    message.data().get(at..at + 2).map(|two| usize::from(u16::from_le_bytes([two[0], two[1]])))
                };
                if let (Some(chunks), Some(group), Some(list)) = (short(1), short(3), short(5)) {
                    halves = Halves { list, group, chunks };
                }
            }
            if header.find(TABLE).is_some() {
                // It also knows where messages are that only one object has, and the HDF5 library looks there.
                return unsupported(
                    "this file has a table for what its objects have in common, and cannot be changed yet. Copies of the \
                     objects in a new file can",
                );
            }
            habit = Habit::of(&header)?;
        }
        if [halves.list, halves.group, halves.chunks].iter().any(|half| !(1..=1 << 14).contains(half)) {
            return damaged("the superblock has impossible sizes");
        }
        habit.as_ref().map_or(Ok(()), Habit::check)?;
        let pages = habit.as_ref().and_then(Habit::pages);
        let mut rooms = Rooms::new(front.end, front.base, disk.size_of_part(), pages, rule);
        let ends = match disk.halves() {
            Some((start, [_, len])) => {
                if habit.as_ref().is_some_and(|habit| habit.has_lists || pages.is_some()) {
                    return unsupported(
                        "a file with its numbers in another one cannot be changed if it is in pages or has lists of what \
                         is free. Copies of its objects in a new file can",
                    );
                }
                rooms.split(start - front.base, len);
                Some(Ends::read(store, len)?)
            }
            None => None,
        };
        let state = State {
            claim,
            disk,
            path,
            front,
            rooms,
            ends,
            halves,
            lists: habit.as_ref().map(|habit| habit.read(store)),
            habit,
            is_old: true,
            threads,
            piece: None,
            trays: BTreeMap::new(),
            waiting: 0,
            clock: 0,
        };
        Ok(Self(Some(Box::new(state))))
    }

    /// The same as [`Changes::hand`], for somebody who changes something.
    pub fn begin<'a>(&'a mut self, store: &'a Store) -> Result<Hand<'a>> {
        let mut hand = self.hand(store)?;
        hand.begin()?;
        Ok(hand)
    }

    pub fn hand<'a>(&'a mut self, store: &'a Store) -> Result<Hand<'a>> {
        match self.0.as_deref_mut() {
            Some(state) => Ok(Hand { store, state }),
            None => Err(Error::Argument("this file is closed".into())),
        }
    }

    pub fn is_closed(&self) -> bool {
        self.0.is_none()
    }

    /// How many bytes of the file are free, as far as somebody knows.
    pub fn free_room(&self) -> u64 {
        let Some(state) = &self.0 else { return 0 };
        let len = |piece: &Range<u64>| piece.end - piece.start;
        let listed = state.lists.iter().map(Lists::free_room).sum::<u64>();
        listed + state.rooms.all().iter().map(|(piece, _)| len(piece)).sum::<u64>() + len(&state.rooms.rest())
    }

    /// Writes what is not in the file yet, and lets others open it.
    pub fn close(&mut self, store: &Store) -> Result<()> {
        let Some(state) = self.0.as_deref_mut() else { return Ok(()) };
        let mut hand = Hand { store, state };
        hand.state.rooms.use_again();
        hand.state.rooms.give_rest();
        let listed = hand.flush().and_then(|()| hand.list_rooms());
        let done = listed.and(hand.mark(false));
        self.0 = None;
        done
    }
}

/// What changes a file. Nobody else looks at the file meanwhile.
pub struct Hand<'a> {
    pub store: &'a Store,
    pub state: &'a mut State,
}

impl Hand<'_> {
    /// Writes to a place that is in the file, or that somebody has taken. A damaged file can name others.
    fn write_to(&self, bytes: &[u8], address: u64) -> Result<()> {
        if !self.state.rooms.is_within(address, bytes.len() as u64) {
            return damaged(format!("a change of {} bytes at {address} would lie behind the end", bytes.len()));
        }
        self.write_anywhere(bytes, address)
    }

    fn write_anywhere(&self, bytes: &[u8], address: u64) -> Result<()> {
        let at = self.state.front.base + address;
        self.state.disk.write_all_at(bytes, at).map_err(|error| Error::io(&self.state.path, &error))?;
        self.store.wrote(at..at + bytes.len() as u64);
        Ok(())
    }

    /// Writes to a place that may be in use, where these bytes are as good as those from before.
    pub fn write_here(&mut self, bytes: &[u8], address: u64) -> Result<()> {
        self.write_to(bytes, address)?;
        self.store.forget();
        Ok(())
    }

    /// Before its first change, the file says that it has no lists of its free parts, because they are not true any more.
    fn begin(&mut self) -> Result<()> {
        if let Some(lists) = self.state.lists.take() {
            let known = self.state.rooms.count_left();
            lists.places.iter().for_each(|place| self.state.rooms.mark(place, Some(Use::Structure)));
            lists.places.iter().for_each(|place| self.state.rooms.leave(place.clone()));
            let old = self.state.habit;
            if let Some(habit) = self.state.habit.as_mut().filter(|habit| habit.is_listed()) {
                habit.forget_lists();
                if let Err(error) = self.put_habit() {
                    self.state.rooms.keep_left(known);
                    (self.state.habit, self.state.lists) = (old, Some(lists));
                    return Err(error);
                }
            }
            for (piece, what) in lists.free {
                self.spoil(&piece)?;
                self.state.rooms.mark(&piece, what);
                self.state.rooms.free(piece);
            }
        }
        self.state.is_old = false;
        Ok(())
    }

    /// Writes down how the file uses its room.
    fn put_habit(&mut self) -> Result<()> {
        let draft = self.draft_of_habit()?;
        draft.map_or(Ok(()), |draft| self.put(draft))
    }

    fn draft_of_habit(&self) -> Result<Option<Draft>> {
        let (Some(habit), Some(extension)) = (&self.state.habit, self.store.extension()) else { return Ok(None) };
        let mut draft = Draft::read(self.store, extension)?;
        draft.set(kind::FREE_ROOM, habit.message(self.state.front.end));
        Ok(Some(draft))
    }

    /// Writes lists of what is free to the end of the file, if it is one that has them. Nobody may change it after that.
    fn list_rooms(&mut self) -> Result<()> {
        if self.state.is_old || !self.state.habit.as_ref().is_some_and(|habit| habit.has_lists) {
            return Ok(());
        }
        // Whatever this needs has its place before somebody writes down what is free.
        self.put_habit()?;
        self.flush()?;
        let State { habit, rooms, .. } = &mut *self.state;
        let Some(habit) = habit else { return Ok(()) };
        rooms.give_rest();
        let (bytes, end) = (habit.list(rooms), rooms.end);
        self.write_anywhere(&bytes, end)?;
        self.set_end(end + bytes.len() as u64)?;
        let draft = self.draft_of_habit()?;
        if draft.is_some_and(|draft| self.put_here(&draft).is_ok_and(|is_there| is_there)) {
            return Ok(());
        }
        self.set_end(end)
    }

    /// Writes to a place that is in use, which ends a step: everything that was written before belongs to the file now.
    pub fn commit(&mut self, bytes: &[u8], address: u64) -> Result<()> {
        self.reach()?;
        let new = self.new_part(bytes, address)?;
        self.write_here(&bytes[new.clone()], address + new.start as u64)?;
        self.end_step()
    }

    /// Now others can have the room of what the file no longer refers to.
    fn end_step(&mut self) -> Result<()> {
        self.state.rooms.done().iter().try_for_each(|piece| self.spoil(piece))
    }

    /// Whoever still needs something of a free part should find out in a test, and not when something else comes there.
    fn spoil(&mut self, piece: &Range<u64>) -> Result<()> {
        if !cfg!(debug_assertions) {
            return Ok(());
        }
        self.write_here(&vec![0xEE; (piece.end - piece.start) as usize], piece.start)
    }

    /// The part of these bytes that the file does not have at this place.
    fn new_part(&self, bytes: &[u8], address: u64) -> Result<Range<usize>> {
        let old = self.store.bytes(address, bytes.len() as u64)?;
        const STEP: usize = 32;
        // Most of it is the same, and whole steps are quicker to compare than single bytes.
        let steps = old.chunks(STEP).zip(bytes.chunks(STEP)).take_while(|(old, new)| old == new).count();
        let from = (steps * STEP).min(bytes.len());
        let start = from + old[from..].iter().zip(&bytes[from..]).take_while(|(old, new)| old == new).count();
        let (old, new) = (&old[start..], &bytes[start..]);
        let steps = old.rchunks(STEP).zip(new.rchunks(STEP)).take_while(|(old, new)| old == new).count();
        let to = new.len().saturating_sub(steps * STEP);
        let same = old[..to].iter().zip(&new[..to]).rev().take_while(|(old, new)| old == new).count();
        Ok(start..start + to - same)
    }

    /// Whether these bytes get there completely or not at all, also if the program is killed meanwhile. That is so for all
    /// that is within a page.
    pub fn is_one_step(&self, bytes: &[u8], address: u64) -> Result<bool> {
        let new = self.new_part(bytes, address)?;
        Ok(new.is_empty() || new.end as u64 <= self.rest_of_page(address + new.start as u64) + new.start as u64)
    }

    /// How many bytes there are from this address to the next page, or to the next part of the file.
    pub fn rest_of_page(&self, address: u64) -> u64 {
        let at = self.state.front.base + address;
        let page = room::PAGE - at % room::PAGE;
        self.state.disk.size_of_part().map_or(page, |size| page.min(size - at % size))
    }

    /// Makes the file so long that it has everything that was written.
    fn reach(&mut self) -> Result<()> {
        self.reach_numbers()?;
        let State { rooms, front, .. } = &mut *self.state;
        let end = rooms.end;
        if end <= front.end {
            return Ok(());
        }
        // A program that ends too early leaves a file that is a little longer than it needs to be. All of this could be a
        // hole as well. But whoever writes to a part of a page there waits for a server to say that it has nothing for
        // it, and so do all others who read the file at this moment.
        let mut rest = rooms.rest();
        rest.start = rest.start.max(front.end);
        let mut last = end..rooms.whole(end + AHEAD);
        if rest.end == end {
            last.start = rest.start;
        } else if !rest.is_empty() {
            self.write_anywhere(&vec![0; (rest.end - rest.start) as usize], rest.start)?;
        }
        self.write_anywhere(&vec![0; (last.end - last.start) as usize], last.start)?;
        self.say_end(last.end)
    }

    /// Changes the length of the file, and what the superblock says about it. The file is never shorter than that.
    fn set_end(&mut self, end: u64) -> Result<()> {
        let len = self.state.front.base + end;
        if end < self.state.front.end {
            self.say_end(end)?;
        }
        let State { front, disk, path, .. } = &*self.state;
        disk.set_len(len).map_err(|error| Error::io(path, &error))?;
        if end > front.end {
            self.say_end(end)?;
        }
        self.measure(len);
        Ok(())
    }

    /// Writes into the superblock where the file ends.
    fn say_end(&mut self, end: u64) -> Result<()> {
        self.say_ends(Some(end), None)?;
        let (bytes, at) = self.state.front.with_end(end);
        self.write_to(&bytes, at)
    }

    /// Lets other programs read the file while it changes (SWMR), also those with the HDF5 library. They keep places of
    /// the file for a while, so nothing new comes to where something was. If this program ends without closing the file,
    /// the mark stays there, as with that library.
    pub fn share(&mut self) -> Result<()> {
        if self.state.front.version < 3 {
            return argument(
                "others can read a file while it changes if it was made with libver=\"v110\" or a later one",
            );
        }
        self.flush()?;
        self.state.rooms.stop_using_again();
        self.mark(true)?;
        self.state.claim.share();
        Ok(())
    }

    fn mark(&mut self, is_shared: bool) -> Result<()> {
        match self.state.front.with_mark(is_shared) {
            Some(bytes) => {
                self.write_to(&bytes, 0)?;
                self.store.forget();
                Ok(())
            }
            None => Ok(()),
        }
    }

    /// Writes everything to the file, which then has no more bytes than it needs. While others read it, it never gets
    /// shorter.
    pub fn flush(&mut self) -> Result<()> {
        self.settle(None)?;
        if self.state.rooms.is_read() {
            return Ok(());
        }
        self.state.rooms.trim();
        self.cut_numbers()?;
        let end = self.state.rooms.end;
        if end != self.state.front.end {
            self.set_end(end)?;
            self.state.rooms.cut(Use::Structure);
            self.store.forget();
        }
        Ok(())
    }

    /// Says that nobody needs these bytes after the next step. A damaged file can name some that it does not have.
    pub fn leave(&mut self, address: u64, bytes: u64) {
        if self.store.position(address, bytes).is_ok() {
            self.state.rooms.leave(address..address + bytes);
        }
    }

    /// Room for so many bytes, and whether they are zeros.
    pub fn take(&mut self, bytes: u64, unit: u64, what: Use) -> (u64, bool) {
        let clean = self.state.rooms.clean_from(what);
        let start = self.state.rooms.take(bytes, unit, what);
        (start, start >= clean)
    }

    /// Writes a structure where there is room.
    pub fn add_whole(&mut self, bytes: &[u8]) -> Result<u64> {
        self.add(bytes)
    }

    /// Writes elements where there is room.
    fn add_numbers(&mut self, bytes: &[u8]) -> Result<u64> {
        let start = self.for_numbers(bytes.len() as u64, 8);
        self.write_to(bytes, start)?;
        Ok(start)
    }

    pub fn threads(&self) -> usize {
        self.state.threads.unwrap_or_else(pool::available).max(1)
    }
}

impl Out for Hand<'_> {
    fn path(&self) -> Option<&Path> {
        Some(&self.state.path)
    }

    fn is_newer(&self) -> bool {
        self.state.front.version >= 3
    }

    fn half_of_chunks(&self) -> usize {
        self.state.halves.chunks
    }

    fn take_piece(&mut self) -> Option<Piece> {
        self.state.piece.take()
    }

    fn keep_piece(&mut self, piece: Piece) {
        keep(&mut self.state.piece, piece);
    }

    fn aligned(&mut self, bytes: u64, unit: u64) -> u64 {
        self.take(bytes, unit, Use::Structure).0
    }

    fn has_pages(&self) -> bool {
        self.state.rooms.has_pages()
    }

    fn for_numbers(&mut self, bytes: u64, unit: u64) -> u64 {
        self.take(bytes, unit, Use::Numbers).0
    }

    fn write_at(&mut self, bytes: &[u8], at: u64) -> Result<()> {
        self.write_to(bytes, at)
    }

    fn write_long(&mut self, bytes: &[u8], at: u64, threads: Option<usize>) -> Result<()> {
        let threads = threads.unwrap_or_else(|| self.threads());
        let parts: Vec<_> = bytes.chunks(AT_ONCE).zip((at..).step_by(AT_ONCE)).collect();
        pool::run_each(parts, threads, |(part, at)| self.write_to(part, at))
    }
}
