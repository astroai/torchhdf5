//! The structures of a file as checked bytes, and the superblock, which says how to read all others.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::hash::Hash;
use std::ops::{Deref, Range};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::SeqCst};

use bolide_base::lock::Lock;
use bolide_base::slow::{Timed, Together, is_slow, is_very_slow};
use bolide_base::steady::wait_for_write;
use bolide_base::{Source, Version};

use crate::cursor::{Cursor, Sizes, is_right};
use crate::error::{Error, Result, damaged, unsupported};
use crate::near::{Fetched, Parts, part_of};
use crate::read::Kept as Chunks;
use crate::sure::{is_settled, read_again, until_sure};

/// Structures are small and lie close together, so they are read in blocks of this size, which stay in memory.
const BLOCK: u64 = 16 << 10;
/// From far away, where every read costs a wait.
const REMOTE_BLOCK: u64 = 256 << 10;
/// So many bytes come along with a block where reads are very slow, and so many of them are in front of it. The shared
/// storage of a cluster takes 15 milliseconds for 4 KB and for 1 MB.
const AROUND: u64 = 1 << 20;
const BEFORE: u64 = 256 << 10;
/// So many bytes of blocks, and as many of structures, stay in memory.
const KEPT: u64 = 64 << 20;
/// No more bytes than this are asked for before somebody needs them.
const EXPECTED: u64 = 16 << 20;
/// The same for datasets that somebody reads together.
const BROUGHT: u64 = 64 << 20;

/// A source where every read costs a wait, such as a server. Many reads at the same time cost one wait.
pub trait Remote: Source {
    fn read_many(&self, ranges: &[Range<u64>]) -> Result<Vec<Vec<u8>>>;
}

/// Where the bytes of a file are.
#[derive(Clone)]
pub enum Place {
    Near(Arc<dyn Source>),
    Far(Arc<dyn Remote>),
}

impl Place {
    fn source(&self) -> &dyn Source {
        match self {
            Place::Near(source) => source,
            Place::Far(source) => &**source,
        }
    }
}

/// Whether the file system of this file is on a device. Linux gives the others the major number 0: those behind a network,
/// and some that have several devices or none.
#[cfg(target_os = "linux")]
fn has_device(file: &fs::File) -> bool {
    use std::os::linux::fs::MetadataExt;
    const MAJOR: u64 = 0xffff_f000_000f_ff00;
    file.metadata().is_ok_and(|about| about.st_dev() & MAJOR != 0)
}

#[cfg(not(target_os = "linux"))]
fn has_device(_: &fs::File) -> bool {
    false
}

const SIGNATURE: &[u8; 8] = b"\x89HDF\r\n\x1a\n";

/// A piece of a block, or bytes of its own.
#[derive(Clone)]
pub struct Bytes {
    block: Arc<[u8]>,
    range: Range<usize>,
}

impl Bytes {
    /// Leaves out the first bytes.
    pub fn skip(&mut self, n: usize) {
        self.range.start = (self.range.start + n).min(self.range.end);
    }
}

impl Deref for Bytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.block[self.range.clone()]
    }
}

/// What was read lately. When there is too much of it, all of it goes.
struct Kept<K, V> {
    map: HashMap<K, V>,
    bytes: u64,
}

impl<K, V> Default for Kept<K, V> {
    fn default() -> Self {
        Self { map: HashMap::new(), bytes: 0 }
    }
}

impl<K: Eq + Hash, V> Kept<K, V> {
    /// The answer is what has to go, for the caller to drop after opening the lock.
    #[must_use]
    fn keep(&mut self, key: K, value: V, bytes: u64) -> Option<HashMap<K, V>> {
        let gone = (self.bytes > KEPT).then(|| std::mem::take(self).map);
        self.bytes += bytes;
        self.map.insert(key, value);
        gone
    }
}

/// What has come from a file.
#[derive(Default)]
struct Here {
    /// Parts of the same length by their number. Only the last one can be shorter.
    blocks: Lock<Kept<u64, Arc<[u8]>>>,
    /// Others for somebody who has asked for them with [`Store::bring`].
    parts: Lock<Arc<Parts>>,
}

/// A source that is far away, and what has come from it already. Small datasets often come together with the structures.
struct Seen {
    source: Arc<dyn Remote>,
    here: Arc<Here>,
}

impl Seen {
    /// The bytes of a range, if all of them are here.
    fn known(&self, range: &Range<u64>) -> Option<Vec<u8>> {
        let parts = self.here.parts.lock().clone();
        if let Some(bytes) = part_of(&parts, range.clone()) {
            return Some(bytes.to_vec());
        }
        let (first, end) = (range.start / REMOTE_BLOCK, range.end.div_ceil(REMOTE_BLOCK));
        let blocks = self.here.blocks.lock();
        let parts = (first..end).map(|number| blocks.map.get(&number).cloned()).collect::<Option<Vec<_>>>()?;
        drop(blocks);
        let mut bytes = Vec::with_capacity((range.end - range.start) as usize);
        for (number, block) in (first..).zip(parts) {
            let start = number * REMOTE_BLOCK;
            let to = (range.end - start).min(REMOTE_BLOCK) as usize;
            bytes.extend_from_slice(block.get(range.start.saturating_sub(start) as usize..to)?);
        }
        Some(bytes)
    }
}

impl Source for Seen {
    fn size(&self) -> u64 {
        self.source.size()
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        match self.known(&(at..at + out.len() as u64)) {
            Some(bytes) => out.copy_from_slice(&bytes),
            None => self.source.read_at(out, at)?,
        }
        Ok(())
    }
}

impl Remote for Seen {
    fn read_many(&self, ranges: &[Range<u64>]) -> Result<Vec<Vec<u8>>> {
        let mut parts: Vec<Option<Vec<u8>>> = ranges.iter().map(|range| self.known(range)).collect();
        let missing: Vec<Range<u64>> =
            ranges.iter().zip(&parts).filter(|(_, part)| part.is_none()).map(|(range, _)| range.clone()).collect();
        if !missing.is_empty() {
            let come = self.source.read_many(&missing)?;
            if come.len() != missing.len() {
                return Err(Error::File("the source has sent fewer bytes than it should".into()));
            }
            parts.iter_mut().filter(|part| part.is_none()).zip(come).for_each(|(part, bytes)| *part = Some(bytes));
        }
        Ok(parts.into_iter().flatten().collect())
    }
}

/// What a structure is. In a damaged file, two of different kinds can be at the same place.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    Plain,
    Node,
    Checked(Option<[u8; 4]>),
}

pub struct Store {
    pub place: Place,
    /// The same file, if the system has it.
    disk: Option<Arc<fs::File>>,
    /// Whether it is on a device of this machine. That can be late as well when it has much to do, but there each byte that
    /// nobody needs makes it later, while a network takes as long for a megabyte as for a few bytes.
    is_near: bool,
    /// This grows with the file.
    size: AtomicU64,
    /// Where address 0 is. Some programs put their own bytes in front of the HDF5 file.
    base: u64,
    pub sizes: Sizes,
    pub root: u64,
    /// The object header with messages about the whole file.
    pub extension: Option<u64>,
    /// Another program has the file open to write, or ended without closing it.
    pub is_open_elsewhere: bool,
    here: Arc<Here>,
    /// Decoded chunks by the address of their dataset, and their own one.
    chunks: Lock<Arc<Chunks>>,
    /// The file as it was at the last look, and whether every change since then has given it another version.
    seen: Lock<Option<(Version, bool)>>,
    /// Goes up when the file is seen to have changed. What was read before does not stay in memory then.
    changes: AtomicU64,
    /// So many requests read everything again at the moment, because the file changes.
    careful: AtomicUsize,
    /// Structures that were looked at and are right, by address, length and kind.
    structures: Lock<Kept<(u64, u64, Kind), Bytes>>,
    /// The parts of `REMOTE_BLOCK` bytes that came along with others. A question takes time even if the bytes are there.
    asked: Lock<HashSet<u64>>,
}

impl Store {
    /// `disk` is the same file, if the system has it.
    pub fn open(place: Place, disk: Option<Arc<fs::File>>) -> Result<Self> {
        let here: Arc<Here> = Arc::default();
        let seen = disk.as_ref().and_then(|disk| Version::now(disk).ok()).map(|now| (now, is_settled(&now)));
        let place = match place {
            Place::Near(source) => Place::Near(Arc::new(Timed(source))),
            Place::Far(source) => Place::Far(Arc::new(Seen { source, here: here.clone() })),
        };
        let len = place.source().size();
        let mut store = Store {
            place,
            is_near: disk.as_deref().is_some_and(has_device),
            disk,
            size: AtomicU64::new(len),
            base: 0,
            sizes: Sizes { offset: 8, length: 8 },
            root: 0,
            extension: None,
            is_open_elsewhere: false,
            here,
            chunks: Lock::default(),
            seen: Lock::new(seen),
            changes: AtomicU64::new(0),
            careful: AtomicUsize::new(0),
            structures: Lock::default(),
            asked: Lock::default(),
        };
        // Structures lead from one to the next, and many of them are where a file begins or ends.
        if let Place::Far(_) = store.place {
            store.expect([(0, 1), (len.saturating_sub(1), 1)]);
        }
        store.ask_for_ends();
        let mut start = 0;
        while start + 8 > len || *store.bytes(start, 8)? != SIGNATURE[..] {
            start = if start == 0 { 512 } else { start * 2 };
            if start + 8 > len {
                return damaged("this is not an HDF5 file: its signature is missing");
            }
        }
        let head = store.bytes(start, 128.min(len - start))?;
        let mut cursor = Cursor::new(&head);
        cursor.skip(8)?;
        let version = cursor.u8()?;
        let (base, end) = match version {
            0 | 1 => {
                cursor.skip(4)?;
                store.sizes = sizes_of(cursor.u8()?, cursor.u8()?)?;
                // The unused byte, the sizes of nodes, which the nodes say too, and the flags. Version 1 has 4 more.
                cursor.skip(if version == 0 { 9 } else { 13 })?;
                let base = cursor.place(store.sizes)?;
                cursor.address(store.sizes)?;
                let end = cursor.place(store.sizes)?;
                if cursor.address(store.sizes)?.is_some() {
                    return unsupported("this file is one part of a file that was written in several parts");
                }
                cursor.address(store.sizes)?;
                store.root = cursor.place(store.sizes)?;
                (base, end)
            }
            2 | 3 => {
                store.sizes = sizes_of(cursor.u8()?, cursor.u8()?)?;
                // One flag says that somebody has the file open to write, and another one that others may read meanwhile.
                let flags = cursor.u8()?;
                store.is_open_elsewhere = version == 3 && flags & 0b101 != 0;
                let base = cursor.place(store.sizes)?;
                store.extension = cursor.address(store.sizes)?;
                let end = cursor.place(store.sizes)?;
                store.root = cursor.place(store.sizes)?;
                let checked = &head[..cursor.at()];
                if !is_right(checked, cursor.u32()?) {
                    return damaged("the checksum of the superblock is wrong");
                }
                (base, end)
            }
            _ => return unsupported(format!("version {version} of the HDF5 file format is not known yet")),
        };
        // If bytes were put in front of the file afterwards, its base is out of date, and the signature is right.
        store.base = start;
        let end = end.saturating_sub(base).saturating_add(start);
        if end > len {
            return damaged(format!("it should have {end} bytes and has {len}, so a part of it is missing"));
        }
        // The first reads may have shown that it is slow.
        store.ask_for_ends();
        Ok(store)
    }

    fn ask_for_ends(&self) {
        if !self.is_near && is_very_slow() {
            self.ask(0..AROUND);
            self.ask(self.size().saturating_sub(AROUND)..self.size());
        }
    }

    /// Whether it is on a disk of this machine.
    pub fn is_near(&self) -> bool {
        self.is_near
    }

    /// The file for the ways to read it that go past the source. Nobody takes them while the file changes.
    pub fn disk(&self) -> Option<&Arc<fs::File>> {
        self.disk.as_ref().filter(|_| self.careful.load(SeqCst) == 0)
    }

    /// Decoded chunks for a request that begins now. If the file changes, others take their place, and what the request
    /// may still add to these is for nobody. None if a change may go unnoticed.
    pub fn chunks(&self) -> Option<Arc<Chunks>> {
        let is_quiet = self.careful.load(SeqCst) == 0;
        is_quiet.then(|| self.chunks.lock().clone())
    }

    pub fn source(&self) -> &dyn Source {
        self.place.source()
    }

    /// Whether the file is still the one that was `seen` last. If not, or if somebody wrote to it so lately that another
    /// change may look like none, nothing of it stays in memory.
    fn is_unchanged(&self) -> bool {
        let Some(disk) = &self.disk else { return true };
        let now = Version::now(disk).ok();
        let mut seen = self.seen.lock();
        if let (Some((before, is_known)), Some(now)) = (&*seen, now)
            && *before == now
            && (*is_known || !is_settled(&now))
        {
            return *is_known;
        }
        // Its time is that at which a call began to write to it. Whoever reads next should not see half of that.
        wait_for_write(disk);
        let now = Version::now(disk).ok();
        *seen = now.map(|now| (now, is_settled(&now)));
        self.size.fetch_max(now.map_or(0, |now| now.size), SeqCst);
        // Whoever read something before the first of these does not keep it, and whoever got something out of memory
        // before the second one reads it again.
        self.changes.fetch_add(1, SeqCst);
        let blocks = std::mem::take(&mut *self.here.blocks.lock());
        let structures = std::mem::take(&mut *self.structures.lock());
        let chunks = std::mem::take(&mut *self.chunks.lock());
        self.changes.fetch_add(1, SeqCst);
        drop(seen);
        drop((blocks, structures, chunks));
        false
    }

    /// Whether every change from now on will be seen.
    fn is_settled(&self) -> bool {
        self.disk.is_none() || self.seen.lock().as_ref().is_some_and(|seen| seen.1)
    }

    /// The answer of `work`, which reads something from the file, or None if somebody wrote to the file meanwhile.
    fn unless_changed(&self, work: impl FnOnce() -> Result<()>) -> Option<Result<()>> {
        let changes = self.changes.load(SeqCst);
        let result = work();
        (self.is_unchanged() && self.changes.load(SeqCst) == changes).then_some(result)
    }

    /// Calls `work`, which reads something from the file. If another program writes to the file meanwhile, `work` is
    /// called again, see [`until_sure`].
    pub fn read_whole(&self, mut work: impl FnMut() -> Result<()>, print: impl Fn() -> u64) -> Result<()> {
        // The second question is whether it has settled since the last look.
        if (self.is_settled() || (!self.is_unchanged() && self.is_settled()))
            && let Some(result) = self.unless_changed(&mut work)
        {
            return result;
        }
        let _careful = Careful::new(&self.careful);
        until_sure(self.disk.as_deref().as_slice(), work, print)
    }

    /// Reads bytes that may stay in memory.
    fn read_surely(&self, out: &mut [u8], at: u64) -> Result<()> {
        let source = self.source();
        self.unless_changed(|| source.read_at(out, at))
            .unwrap_or_else(|| read_again(self.disk.as_deref().as_slice(), source, out, at))
    }

    /// Whether every read costs a wait at the moment, so that many threads should wait at the same time.
    pub fn is_waiting(&self) -> bool {
        matches!(self.place, Place::Far(_)) || is_very_slow()
    }

    /// Another number whenever the file is seen to have changed.
    pub fn version(&self) -> u64 {
        self.changes.load(SeqCst)
    }

    fn size(&self) -> u64 {
        self.size.load(SeqCst)
    }

    /// How many bytes there are from address 0 on.
    pub fn len(&self) -> u64 {
        self.size().saturating_sub(self.base)
    }

    /// Where these bytes are in the source, which has all of them.
    pub fn position(&self, address: u64, bytes: u64) -> Result<u64> {
        match address.checked_add(bytes) {
            Some(end) if end <= self.len() => Ok(self.base + address),
            _ => damaged(format!("{bytes} bytes at {address} would lie behind the end of the file")),
        }
    }

    /// Reads long bytes of a structure to where they belong.
    pub fn read_into(&self, out: &mut [u8], address: u64) -> Result<()> {
        let start = self.position(address, out.len() as u64)?;
        self.read_surely(out, start)
    }

    /// The bytes of a structure. Nothing is allocated for bytes that the file does not have.
    pub fn bytes(&self, address: u64, len: u64) -> Result<Bytes> {
        let start = self.position(address, len)?;
        let size = if let Place::Far(_) = self.place { REMOTE_BLOCK } else { BLOCK };
        let (first, last) = (start / size, (start + len.max(1) - 1) / size);
        if first == last {
            let from = (start % size) as usize;
            return Ok(Bytes { block: self.block(first, size)?, range: from..from + len as usize });
        }
        let mut whole = vec![0; len as usize];
        if last - first > 4 {
            self.read_surely(&mut whole, start)?;
        } else {
            for number in first..=last {
                let (block, at) = (self.block(number, size)?, number * size);
                let (from, to) = (start.max(at), (start + len).min(at + size));
                whole[(from - start) as usize..(to - start) as usize]
                    .copy_from_slice(&block[(from - at) as usize..(to - at) as usize]);
            }
        }
        Ok(Bytes { range: 0..whole.len(), block: whole.into() })
    }

    fn block(&self, number: u64, size: u64) -> Result<Arc<[u8]>> {
        let known = self.here.blocks.lock().map.get(&number).cloned();
        if let Some(block) = known {
            return Ok(block);
        }
        let version = self.changes.load(SeqCst);
        let start = number * size;
        let mut block = vec![0; size.min(self.size().saturating_sub(start)) as usize];
        if !self.is_near && is_slow() {
            // What is needed next is often close, and takes no more time.
            let (before, len) = if is_very_slow() { (BEFORE, AROUND) } else { (0, size) };
            let start = start.saturating_sub(before);
            self.ask(start..start + len);
        }
        self.read_surely(&mut block, start)?;
        let block: Arc<[u8]> = block.into();
        let mut blocks = self.here.blocks.lock();
        let gone = (self.changes.load(SeqCst) == version).then(|| blocks.keep(number, block.clone(), size));
        drop(blocks);
        drop(gone);
        Ok(block)
    }

    /// Asks for the parts of `REMOTE_BLOCK` bytes in which this range is, if nobody has done so before.
    fn ask(&self, range: Range<u64>) {
        let Place::Near(source) = &self.place else { return };
        let parts = range.start / REMOTE_BLOCK..range.end.min(self.size()).div_ceil(REMOTE_BLOCK);
        let mut asked = self.asked.lock();
        let new: Vec<u64> = parts.filter(|&part| asked.insert(part)).collect();
        // The question itself can take a while.
        drop(asked);
        let mut together = Together::new(|range| source.prepare(range));
        new.iter().for_each(|part| together.add(part * REMOTE_BLOCK..self.size().min((part + 1) * REMOTE_BLOCK)));
        together.finish();
    }

    /// Says that structures are needed soon, by address and length. Where every read costs a wait, they come at once.
    /// The lengths may be guesses.
    pub fn expect(&self, structures: impl IntoIterator<Item = (u64, u64)>) {
        let size = match self.place {
            Place::Near(_) if !is_slow() => return,
            Place::Near(_) => BLOCK,
            Place::Far(_) => REMOTE_BLOCK,
        };
        let most = (EXPECTED / size) as usize;
        let mut numbers = vec![];
        for (address, len) in structures {
            let start = self.base.saturating_add(address);
            let end = start.saturating_add(len).min(self.size());
            if start < end {
                numbers.extend((start / size..end.div_ceil(size)).take(most));
            }
            if numbers.len() >= 4 * most {
                break;
            }
        }
        numbers.sort_unstable();
        numbers.dedup();
        let blocks = self.here.blocks.lock();
        numbers.retain(|number| !blocks.map.contains_key(number));
        drop(blocks);
        numbers.truncate(most);
        // One block comes as fast when somebody reads it.
        if numbers.len() < 2 {
            return;
        }
        let range = |blocks: &[u64]| blocks[0] * size..self.size().min((blocks[blocks.len() - 1] + 1) * size);
        let runs: Vec<&[u64]> = numbers.chunk_by(|one, next| one + 1 == *next).collect();
        let ranges: Vec<Range<u64>> = runs.iter().map(|run| range(run)).collect();
        match &self.place {
            Place::Near(source) => ranges.into_iter().for_each(|range| source.prepare(range)),
            Place::Far(source) => {
                // Who needs a structure that did not come reads it again, and gets the error.
                let Ok(parts) = source.read_many(&ranges) else { return };
                for ((run, range), bytes) in runs.iter().zip(&ranges).zip(parts) {
                    if bytes.len() as u64 != range.end - range.start {
                        continue;
                    }
                    for (number, block) in run.iter().zip(bytes.chunks(size as usize)) {
                        let gone = self.here.blocks.lock().keep(*number, block.into(), size);
                        drop(gone);
                    }
                }
            }
        }
    }

    /// Brings ranges of a file that is far away with one question, for somebody who then reads each of them. They stay until
    /// the next call.
    pub fn bring(&self, mut ranges: Vec<Range<u64>>) {
        let Place::Far(source) = &self.place else { return };
        ranges.sort_unstable_by_key(|range| range.start);
        let mut bytes = 0;
        ranges.retain(|range| {
            bytes += range.end - range.start;
            bytes <= BROUGHT
        });
        // Who needs something that did not come reads it again, and gets the error.
        let parts = if ranges.len() < 2 { None } else { Fetched::new(&**source, ranges).ok() };
        let old = std::mem::replace(&mut *self.here.parts.lock(), Arc::new(parts.map_or_else(Vec::new, |it| it.parts)));
        drop(old);
    }

    /// The same as `bytes` for long structures without a checksum, which are needed again and again.
    pub fn kept(&self, address: u64, len: u64) -> Result<Bytes> {
        if len <= BLOCK {
            return self.bytes(address, len);
        }
        self.structure(address, len, Kind::Plain, || self.bytes(address, len))
    }

    /// The same for a node of an old B-tree, which has no checksum. `check` looks at it when it is read for the first
    /// time.
    pub fn node(&self, address: u64, len: u64, check: impl FnOnce(&[u8]) -> Result<()>) -> Result<Bytes> {
        self.structure(address, len, Kind::Node, || {
            let bytes = self.bytes(address, len)?;
            check(&bytes)?;
            Ok(bytes)
        })
    }

    /// A structure that ends with a checksum, and may begin with a signature. The answer has neither.
    pub fn checked(&self, address: u64, len: u64, signature: Option<&[u8; 4]>) -> Result<Bytes> {
        self.structure(address, len, Kind::Checked(signature.copied()), || {
            if len < 8 {
                return damaged("a structure is too short");
            }
            let mut bytes = self.bytes(address, len)?;
            if let Some(signature) = signature {
                Cursor::new(&bytes).signature(signature)?;
            }
            check(&bytes)?;
            bytes.range.end -= 4;
            bytes.skip(if signature.is_some() { 4 } else { 0 });
            Ok(bytes)
        })
    }

    fn structure(&self, address: u64, len: u64, kind: Kind, read: impl FnOnce() -> Result<Bytes>) -> Result<Bytes> {
        let key = (address, len, kind);
        let known = self.structures.lock().map.get(&key).cloned();
        if let Some(bytes) = known {
            return Ok(bytes);
        }
        let version = self.changes.load(SeqCst);
        let bytes = read()?;
        let mut structures = self.structures.lock();
        let gone = (self.changes.load(SeqCst) == version).then(|| structures.keep(key, bytes.clone(), len));
        drop(structures);
        drop(gone);
        Ok(bytes)
    }
}

/// Counts a request that reads everything again, for as long as this exists.
struct Careful<'a>(&'a AtomicUsize);

impl<'a> Careful<'a> {
    fn new(count: &'a AtomicUsize) -> Self {
        count.fetch_add(1, SeqCst);
        Self(count)
    }
}

impl Drop for Careful<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, SeqCst);
    }
}

/// Compares the last 4 bytes with the checksum of all others.
pub fn check(bytes: &[u8]) -> Result<()> {
    match bytes.split_last_chunk::<4>() {
        Some((body, sum)) if is_right(body, u32::from_le_bytes(*sum)) => Ok(()),
        _ => damaged("a checksum is wrong"),
    }
}

fn sizes_of(offset: u8, length: u8) -> Result<Sizes> {
    if [offset, length].iter().any(|size| ![2, 4, 8].contains(size)) {
        return unsupported(format!("addresses of {offset} bytes and lengths of {length} bytes"));
    }
    Ok(Sizes { offset: offset.into(), length: length.into() })
}

impl From<Vec<u8>> for Bytes {
    fn from(bytes: Vec<u8>) -> Self {
        Self { range: 0..bytes.len(), block: bytes.into() }
    }
}
