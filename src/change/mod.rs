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
mod object;
mod room;
mod scales;

pub use copy::Copying;
pub use data::{entries, entries_at};
pub use header::Draft;
pub use object::{NewFile, Order};

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bolide_base::{Source, pool};

use claim::Claim;
use data::Tray;
use room::Rooms;

use crate::error::{Error, Result, argument, damaged, unsupported};
use crate::file::Options;
use crate::object::Header;
use crate::store::Store;
use crate::write::out::{Out, Piece, keep};
use crate::write::pen::Pen;

/// The file grows by at least so many bytes, so that its length is not written for each dataset.
const GROWTH: (u64, u64) = (64 << 10, 64 << 20);
/// Threads write parts of so many bytes.
const AT_ONCE: usize = 8 << 20;

/// What a file needs that is open to be changed. The default is one that is closed.
#[derive(Default)]
pub struct Changes(Option<Box<State>>);

pub struct State {
    claim: Claim,
    path: PathBuf,
    front: Front,
    rooms: Rooms,
    /// Half of the most children of the nodes of groups and of chunks, and of the links in a list.
    halves: Halves,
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
    /// Where the file ends, as it says.
    end: u64,
}

impl Front {
    fn read(store: &Store) -> Result<(Self, Option<Halves>)> {
        let sizes = store.sizes;
        if (sizes.offset, sizes.length) != (8, 8) {
            return unsupported("only files with addresses of 8 bytes can be changed");
        }
        let base = store.position(0, 0)?;
        let bytes = store.bytes(0, 48.min(store.len()))?.to_vec();
        let version = bytes[8];
        let short = |at: usize| usize::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]));
        let halves = match version {
            0 => Some(Halves { list: short(16), group: short(18), chunks: 32 }),
            1 => Some(Halves { list: short(16), group: short(18), chunks: short(24) }),
            _ => None,
        };
        let mut front = Self { base, version, bytes, end: 0 };
        front.end = front.number(front.at_end()).saturating_sub(front.number(front.at_base()));
        if front.end > store.len() {
            return damaged("a part of the file is missing");
        }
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
        read_all_at(&self.0, out, at).map_err(|error| Error::File(format!("the file cannot be read: {error}")))
    }

    fn is_far(&self) -> bool {
        false
    }
}

#[cfg(unix)]
pub fn read_all_at(file: &fs::File, out: &mut [u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, out, at)
}

#[cfg(unix)]
pub fn write_all_at(file: &fs::File, bytes: &[u8], at: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, bytes, at)
}

#[cfg(windows)]
pub fn read_all_at(file: &fs::File, mut out: &mut [u8], mut at: u64) -> io::Result<()> {
    while !out.is_empty() {
        match std::os::windows::fs::FileExt::seek_read(file, out, at)? {
            0 => return Err(io::ErrorKind::UnexpectedEof.into()),
            n => (out, at) = (&mut out[n..], at + n as u64),
        }
    }
    Ok(())
}

#[cfg(windows)]
pub fn write_all_at(file: &fs::File, mut bytes: &[u8], mut at: u64) -> io::Result<()> {
    while !bytes.is_empty() {
        let n = std::os::windows::fs::FileExt::seek_write(file, bytes, at)?;
        (bytes, at) = (&bytes[n..], at + n as u64);
    }
    Ok(())
}

/// Opens a file to read and write, and keeps others from doing the same. `how` says whether it can be a new one.
fn open(path: &Path, how: &mut fs::OpenOptions, options: &Options) -> Result<Claim> {
    let disk = how.read(true).write(true).open(path).map_err(|error| Error::io(path, &error))?;
    Claim::new(disk, path, options.locks)
}

impl Changes {
    /// The store has the same file.
    pub fn open(store: &Store, claim: Claim, path: PathBuf, threads: Option<usize>) -> Result<Self> {
        /// Messages of the extension about free room, and about the numbers of children.
        const FREE: u16 = 0x17;
        const HALVES: u16 = 0x13;
        let (front, halves) = Front::read(store)?;
        let mut halves = halves.unwrap_or(Halves { list: 4, group: 16, chunks: 32 });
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
            if header.find(FREE).is_some_and(|message| message.data().get(2) == Some(&1)) {
                return unsupported(
                    "this file has a list of its free parts, and cannot be changed yet. h5repack makes one \
                                    without it",
                );
            }
        }
        if [halves.list, halves.group, halves.chunks].iter().any(|half| !(1..=1 << 14).contains(half)) {
            return damaged("the superblock has impossible sizes");
        }
        let mut rooms = Rooms::new(front.end, front.base);
        // Some programs put bytes of their own behind the end.
        rooms.clean = store.len();
        let trays = BTreeMap::new();
        let state = State { claim, path, front, rooms, halves, threads, piece: None, trays, waiting: 0, clock: 0 };
        Ok(Self(Some(Box::new(state))))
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

    /// Writes what is not in the file yet, and lets others open it.
    pub fn close(&mut self, store: &Store) -> Result<()> {
        let Some(state) = self.0.as_deref_mut() else { return Ok(()) };
        let mut hand = Hand { store, state };
        hand.state.rooms.use_again();
        let done = hand.flush().and(hand.mark(false));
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
    fn write_to(&self, bytes: &[u8], address: u64) -> Result<()> {
        let at = self.state.front.base + address;
        write_all_at(&self.state.claim.disk, bytes, at).map_err(|error| Error::io(&self.state.path, &error))?;
        self.store.wrote(at..at + bytes.len() as u64);
        Ok(())
    }

    /// Writes to a place that may be in use, where these bytes are as good as those from before.
    pub fn write_here(&mut self, bytes: &[u8], address: u64) -> Result<()> {
        self.write_to(bytes, address)?;
        self.store.forget();
        Ok(())
    }

    /// Writes to a place that is in use, which ends a step: everything that was written before belongs to the file now.
    pub fn commit(&mut self, bytes: &[u8], address: u64) -> Result<()> {
        self.reach()?;
        let new = self.new_part(bytes, address)?;
        self.write_here(&bytes[new.clone()], address + new.start as u64)?;
        self.state.rooms.done();
        Ok(())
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

    /// How many bytes there are from this address to the next page.
    pub fn rest_of_page(&self, address: u64) -> u64 {
        room::PAGE - (self.state.front.base + address) % room::PAGE
    }

    /// Makes the file so long that it has everything that was written.
    fn reach(&mut self) -> Result<()> {
        let State { rooms, front, .. } = &mut *self.state;
        if rooms.end > front.end {
            // A program that ends too early leaves a file that is a little longer than it needs to be.
            let end = rooms.end + (rooms.end / 8).clamp(GROWTH.0, GROWTH.1);
            self.set_end(end, end)?;
        }
        Ok(())
    }

    /// Changes the length of the file, and what the superblock says about it. The file is never shorter than that.
    fn set_end(&mut self, end: u64, len: u64) -> Result<()> {
        let State { front, claim, path, .. } = &mut *self.state;
        let is_longer = end > front.end;
        let base = front.base;
        let (bytes, at) = front.with_end(end);
        let resize = || claim.disk.set_len(base + len).map_err(|error| Error::io(path, &error));
        if is_longer {
            resize()?;
        }
        self.write_to(&bytes, at)?;
        if !is_longer {
            let State { claim, path, .. } = &*self.state;
            claim.disk.set_len(base + len).map_err(|error| Error::io(path, &error))?;
        }
        self.store.set_len(base + len);
        Ok(())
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
        let end = self.state.rooms.end;
        if end != self.state.front.end {
            self.set_end(end, end)?;
            self.state.rooms.clean = end;
            self.store.forget();
        }
        Ok(())
    }

    /// Says that nobody needs these bytes after the next step.
    pub fn leave(&mut self, address: u64, bytes: u64) {
        self.state.rooms.leave(address..address + bytes);
    }

    /// Room for so many bytes, and whether they are zeros.
    pub fn take(&mut self, bytes: u64, unit: u64) -> (u64, bool) {
        let clean = self.state.rooms.clean;
        let start = self.state.rooms.take(bytes, unit);
        (start, start >= clean)
    }

    /// Writes a structure where there is room.
    pub fn add_whole(&mut self, bytes: &[u8]) -> Result<u64> {
        self.add(bytes)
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

    fn take_piece(&mut self) -> Option<Piece> {
        self.state.piece.take()
    }

    fn keep_piece(&mut self, piece: Piece) {
        keep(&mut self.state.piece, piece);
    }

    fn aligned(&mut self, bytes: u64, unit: u64) -> u64 {
        self.take(bytes, unit).0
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
