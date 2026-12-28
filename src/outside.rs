//! Elements in files without any format, as detectors and other programs write them. The dataset only says which parts of
//! which files have them, one after the other.

use std::fs::{self, OpenOptions};
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, Weak};

use bolide_base::lock::Lock;
use bolide_base::slow::Timed;
use bolide_base::{Error, Source, steady};

use crate::change::data::Flat;
use crate::change::{read_all_at, write_all_at};
use crate::cursor::{Cursor, text};
use crate::error::{Result, argument, damaged, unsupported};
use crate::file::File;
use crate::heap::LocalHeap;
use crate::store::Store;
use crate::write::out::Out;
use crate::write::pen::Pen;

/// A part of such a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub name: String,
    pub start: u64,
    /// How many bytes it has. Without a number, it goes to the end of the file, wherever that is.
    pub bytes: Option<u64>,
}

/// The parts of which the message of a dataset speaks.
pub fn parse(store: &Store, message: &[u8]) -> Result<Vec<Part>> {
    let sizes = store.sizes;
    let mut cursor = Cursor::new(message);
    let version = cursor.u8()?;
    if version != 1 {
        return unsupported(format!("version {version} of the list of files with data is not known yet"));
    }
    cursor.skip(5)?;
    let count = cursor.u16()?;
    let names = LocalHeap::open(store, cursor.place(sizes)?)?;
    let endless = u64::MAX >> (64 - 8 * sizes.length);
    let mut part = || {
        let name = text(&names.text(cursor.length(sizes)?)?);
        let (start, bytes) = (cursor.length(sizes)?, cursor.length(sizes)?);
        Ok(Part { name, start, bytes: (bytes != endless).then_some(bytes) })
    };
    (0..count).map(|_| part()).collect()
}

/// Writes the names of the files. The answer is the message for the dataset.
pub fn write(out: &mut dyn Out, parts: &[Part]) -> Result<Vec<u8>> {
    let Ok(count) = u16::try_from(parts.len()) else { return argument("a dataset can be in 65535 files") };
    // The heap begins with an empty name.
    let (mut names, mut slots) = (Pen::default().u64(0), Pen::default());
    for part in parts {
        if part.name.is_empty() || part.name.contains('\0') {
            return argument(format!("{:?} is no name of a file", part.name));
        }
        slots = slots.u64(names.0.len() as u64).u64(part.start).u64(part.bytes.unwrap_or(u64::MAX));
        names = names.put(part.name.as_bytes()).put(&[0]).pad();
    }
    let heap = out.aligned(32 + names.0.len() as u64, 8);
    // 1 says that nothing in it is free.
    let head = Pen(b"HEAP\0\0\0\0".to_vec()).u64(names.0.len() as u64).u64(1).u64(heap + 32);
    out.write_at(&head.put(&names.0).0, heap)?;
    Ok(Pen(vec![1, 0, 0, 0]).u16(count).u16(count).u64(heap).put(&slots.0).0)
}

/// Whether a dataset has enough room there. `most` says how long its axes can get.
pub fn check(parts: &[Part], shape: &[u64], most: &[Option<u64>], size: usize) -> Result<()> {
    if parts.iter().rev().skip(1).any(|part| part.bytes.is_none()) {
        return argument("only the last file can go to its end");
    }
    if shape.iter().zip(most).skip(1).any(|(length, most)| most.is_none_or(|most| most > *length)) {
        return argument("only the first axis can get longer if the elements are in other files");
    }
    let has_end = parts.last().is_none_or(|part| part.bytes.is_some());
    let room = parts.iter().fold(0, |room: u64, part| room.saturating_add(part.bytes.unwrap_or(u64::MAX)));
    let wanted = most.iter().try_fold(size as u64, |bytes, length| bytes.checked_mul((*length)?));
    if has_end && wanted.is_none_or(|wanted| wanted > room) {
        return argument(format!("the files have room for {room} bytes, and the dataset can need more"));
    }
    Ok(())
}

/// So many of these files stay open. Many systems allow no more than 256 for a process, and a detector can write one for each
/// image.
const MOST_OPEN: usize = 32;

/// Which bytes of a dataset each part has.
fn ranges(parts: &[Part]) -> Result<Vec<Range<u64>>> {
    let mut start = 0u64;
    let range = |part: &Part| {
        let end = part.bytes.map_or(Some(u64::MAX), |bytes| start.checked_add(bytes));
        let Some(end) = end else { return damaged("a file with data is impossibly long") };
        Ok(std::mem::replace(&mut start, end)..end)
    };
    parts.iter().map(range).collect()
}

type Raw = Timed<bolide_base::File>;

struct Open {
    /// The first part in this file that somebody has read.
    part: usize,
    raw: Arc<Raw>,
    /// When the path has led to this version of the file, see [`Segments::rounds`].
    round: usize,
}

/// These parts, to read them.
pub struct Segments {
    /// The file that speaks of them.
    file: Weak<File>,
    folder: Option<PathBuf>,
    parts: Vec<Part>,
    /// Which bytes of the dataset each of them has.
    ranges: Vec<Range<u64>>,
    /// The files that somebody has used last.
    open: Lock<Vec<Open>>,
    /// How often somebody has begun to read something.
    rounds: AtomicUsize,
    /// How many files had changed when they were closed.
    changed: AtomicUsize,
    /// Whether elements are zeros if a file is too short for them, as in the HDF5 library.
    is_filled: bool,
}

impl Segments {
    pub fn new(file: &Arc<File>, parts: &[Part], folder: Option<PathBuf>) -> Result<Self> {
        Ok(Self {
            file: Arc::downgrade(file),
            folder,
            parts: parts.to_vec(),
            ranges: ranges(parts)?,
            open: Lock::default(),
            rounds: AtomicUsize::new(0),
            changed: AtomicUsize::new(0),
            is_filled: file.options().fill_missing,
        })
    }

    /// The file of a part. Whoever reads other parts does not need it.
    fn open(&self, part: usize) -> Result<Arc<Raw>> {
        let (name, round) = (&self.parts[part].name, self.rounds.load(Relaxed));
        {
            let mut open = self.open.lock();
            if let Some(at) = open.iter().rposition(|other| self.parts[other.part].name == *name) {
                let mut known = open.remove(at);
                if known.round == round || known.raw.0.is_current() {
                    let raw = known.raw.clone();
                    known.round = round;
                    open.push(known);
                    return Ok(raw);
                }
                // Others may read it now.
                self.changed.fetch_add(1, Relaxed);
            }
        }
        let Some(file) = self.file.upgrade() else { return damaged("the file of a dataset is not open any more") };
        let Some(path) = file.locate(name, self.folder.as_deref())? else {
            return Err(Error::Missing(format!("the file {name} with the data is not there")));
        };
        let raw = Arc::new(Timed(bolide_base::File::open(path)?));
        let mut open = self.open.lock();
        open.push(Open { part, raw: raw.clone(), round });
        let gone = (open.len() > MOST_OPEN).then(|| open.remove(0));
        drop(open);
        if gone.is_some_and(|gone| !gone.raw.0.is_unchanged()) {
            self.changed.fetch_add(1, Relaxed);
        }
        Ok(raw)
    }

    /// The same as [`Store::look`](crate::store::Store::look) for these files. `print` makes a number of what `work` has
    /// read.
    pub fn read_whole(&self, mut work: impl FnMut() -> Result<()>, print: impl Fn() -> u64) -> Result<()> {
        let once = || {
            let (round, changed) = (self.rounds.fetch_add(1, Relaxed) + 1, self.changed.load(Relaxed));
            let made = work();
            let mut is_same = self.changed.load(Relaxed) == changed;
            for open in self.open.lock().iter().filter(|open| open.round >= round) {
                if !open.raw.0.is_unchanged() {
                    steady::wait_for_write(open.raw.0.file());
                    is_same = false;
                }
            }
            if !is_same {
                steady::note();
            }
            made
        };
        steady::steady_by(once, |()| print())
    }
}

impl Source for Segments {
    fn size(&self) -> u64 {
        self.ranges.last().map_or(0, |range| range.end)
    }

    fn read_at(&self, mut out: &mut [u8], mut at: u64) -> Result<()> {
        while !out.is_empty() {
            let i = self.ranges.partition_point(|range| range.end <= at);
            let Some(range) = self.ranges.get(i) else { return damaged("the files have no room for all of a dataset") };
            let here = (range.end - at).min(out.len() as u64) as usize;
            let (raw, start) = (self.open(i)?, self.parts[i].start.saturating_add(at - range.start));
            let has = raw.size().saturating_sub(start).min(here as u64) as usize;
            if has < here && !self.is_filled {
                let name = &self.parts[i].name;
                return damaged(format!("the file {name} with the data is shorter than the dataset says"));
            }
            raw.read_at(&mut out[..has], start)?;
            out[has..here].fill(0);
            (out, at) = (&mut out[here..], at + here as u64);
        }
        Ok(())
    }

    fn prepare(&self, range: Range<u64>) {
        let first = self.ranges.partition_point(|part| part.end <= range.start);
        for (i, part) in self.ranges.iter().enumerate().skip(first).take_while(|(_, part)| part.start < range.end) {
            let Ok(raw) = self.open(i) else { return };
            let (start, end) = (range.start.max(part.start), range.end.min(part.end));
            let place = |at: u64| self.parts[i].start.saturating_add(at - part.start);
            raw.prepare(place(start)..place(end));
        }
    }
}

/// The same parts, to write to them.
pub struct Writer<'a> {
    file: &'a File,
    folder: Option<&'a Path>,
    parts: &'a [Part],
    ranges: Vec<Range<u64>>,
    /// The files that somebody has used last, by the parts that are in them.
    open: Vec<(usize, PathBuf, fs::File)>,
}

impl<'a> Writer<'a> {
    pub fn new(file: &'a File, parts: &'a [Part], folder: Option<&'a Path>) -> Result<Self> {
        Ok(Self { file, folder, parts, ranges: ranges(parts)?, open: vec![] })
    }

    /// Makes the files that are not there yet, if it can.
    pub fn make(&self) -> Result<()> {
        let mut last = None;
        for part in self.parts.iter().filter(|part| last.replace(&part.name) != Some(&part.name)) {
            let path = self.file.place_for(&part.name, self.folder, true)?;
            // Without a folder for it, only the elements are missing, and whoever needs them gets to know that.
            let _ = OpenOptions::new().append(true).create(true).open(path);
        }
        Ok(())
    }

    /// The file of a part, which becomes a new one if it is not there.
    fn open(&mut self, part: usize) -> Result<&(usize, PathBuf, fs::File)> {
        let name = &self.parts[part].name;
        if let Some(at) = self.open.iter().rposition(|(other, ..)| self.parts[*other].name == *name) {
            let known = self.open.remove(at);
            self.open.push(known);
        } else {
            let path = self.file.place_for(name, self.folder, false)?;
            let raw = OpenOptions::new().read(true).write(true).create(true).truncate(false).open(&path);
            let raw = raw.map_err(|error| Error::io(&path, &error))?;
            if self.open.len() == MOST_OPEN {
                self.open.remove(0);
            }
            self.open.push((part, path, raw));
        }
        self.open.last().ok_or_else(|| Error::Missing(name.clone()))
    }

    /// Calls `work` for each piece of these bytes that is in one file: with the file, the place in it, and which of the
    /// bytes they are.
    fn each(
        &mut self,
        mut at: u64,
        len: usize,
        mut work: impl FnMut(&fs::File, u64, Range<usize>) -> io::Result<()>,
    ) -> Result<()> {
        let mut done = 0;
        while done < len {
            let i = self.ranges.partition_point(|range| range.end <= at);
            let Some(range) = self.ranges.get(i).cloned() else {
                return argument("the files have no room for all elements of the dataset");
            };
            let here = (range.end - at).min((len - done) as u64) as usize;
            let start = self.parts[i].start.saturating_add(at - range.start);
            let (_, path, raw) = self.open(i)?;
            work(raw, start, done..done + here).map_err(|error| Error::io(path, &error))?;
            (at, done) = (at + here as u64, done + here);
        }
        Ok(())
    }
}

impl Flat for Writer<'_> {
    /// Behind the end of a file, there are zeros.
    fn get(&mut self, out: &mut [u8], at: u64) -> Result<()> {
        out.fill(0);
        self.each(at, out.len(), |raw, start, piece| {
            let has = raw.metadata()?.len().saturating_sub(start).min(piece.len() as u64) as usize;
            read_all_at(raw, &mut out[piece][..has], start)
        })
    }

    fn put(&mut self, bytes: &[u8], at: u64) -> Result<()> {
        self.each(at, bytes.len(), |raw, start, piece| write_all_at(raw, &bytes[piece], start))
    }
}
