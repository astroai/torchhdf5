//! The structures of a file as checked bytes, and the superblock, which says how to read all others.

use std::collections::VecDeque;
use std::fs;
use std::hash::Hash;
use std::ops::{Deref, Range};
use std::sync::Arc;
use std::sync::atomic::Ordering::{Relaxed, SeqCst};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize};
use std::time::{Duration, Instant};

use bolide_base::lock::{self, Lock, Locked};
use bolide_base::slow::{Timed, Together, is_slow, is_very_slow};
use bolide_base::steady;
use bolide_base::{Source, Version};
use bolide_far::FarFile;

use crate::change::{Changes, Hand};
use crate::cursor::{Cursor, Sizes, is_right};
use crate::door::{Door, Held};
use crate::error::{Error, Result, damaged, unsupported};
use crate::glance::{self, Kind as Glance};
use crate::hash::{Map, Set};
use crate::image::Image;
use crate::look::{self, Again, Eye, Look, Within};
use crate::near::{Coming, Part, Parts, part_of};
use crate::object::{Header, kind};
use crate::parts;
use crate::queue;
use crate::read::{Kept as Chunks, Whole};
use crate::sure::{Effort, read_again, same_twice};

/// Structures are small, so they are read in blocks of this size, which stay in memory. Many files have them scattered among
/// the numbers. Then it takes longer to copy larger blocks than to read some more of them where they lie close together.
const BLOCK: u64 = 4 << 10;
/// From far away, where every read costs a wait.
const REMOTE_BLOCK: u64 = if cfg!(fuzzing) { 512 } else { 256 << 10 };
/// So many bytes come along with a block where reads are very slow, and so many of them are in front of it. The shared
/// storage of a cluster takes 15 milliseconds for 4 KB and for 1 MB.
const AROUND: u64 = 1 << 20;
const BEFORE: u64 = 256 << 10;
/// So often, a look at a file that grows all the time has to find the same numbers, and so many times more if the program
/// writes over old ones. Looks that take so long do not keep step with the writes, so fewer of them are enough.
const FOLLOWED: u32 = 3;
const MOST_FOLLOWED: u32 = 9;
const LONG_LOOK: Duration = Duration::from_millis(20);
/// After this time, a look finds out again whether nobody writes to such a file any more.
const LONGEST_REST: Duration = Duration::from_secs(1);
/// So many bytes of blocks, and as many of structures, stay in memory.
const KEPT: u64 = 64 << 20;
/// No more bytes than this are asked for before somebody needs them.
const EXPECTED: u64 = 16 << 20;
/// If so many bytes have come for [glances](glance), some may have gone away already before the last one.
const GLANCED: u64 = KEPT / 2;
/// If a file has no more blocks than this, all of them come after the first one.
const FEW: u64 = 4;
/// A glance notes the blocks of structures up to this length. Longer ones come when somebody needs them.
const LONG: u64 = 8 << 20;
/// The same for datasets that somebody reads together.
const BROUGHT: u64 = 64 << 20;

/// Where the bytes of a file are.
#[derive(Clone)]
pub enum Place {
    Near(Arc<dyn Source>),
    /// On a server, for example: every read costs a wait, and many at the same time cost one. Whoever can get the bytes
    /// is a [`bolide_far::Store`].
    Far(Arc<FarFile>),
}

impl Place {
    /// The file of somebody who can get its parts from far away. Its beginning comes together with its size.
    pub fn far(store: Arc<dyn bolide_far::Store>) -> Result<Self> {
        Ok(Place::Far(Arc::new(FarFile::open_with(store, REMOTE_BLOCK)?)))
    }
}

/// The same for a store.
pub enum Origin {
    Near(Arc<dyn Source>),
    Far(Seen),
}

impl Origin {
    fn source(&self) -> &dyn Source {
        match self {
            Origin::Near(source) => source,
            Origin::Far(file) => file,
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

/// How many stores there have been in this process.
static STORES: AtomicU64 = AtomicU64::new(0);

const SIGNATURE: &[u8; 8] = b"\x89HDF\r\n\x1a\n";

/// How a file of another kind begins, and what to say about it.
const OTHERS: [(&[u8], &str); 11] = [
    (b"CDF\x01", NETCDF),
    (b"CDF\x02", NETCDF),
    (b"CDF\x05", NETCDF),
    (b"\x0e\x03\x13\x01", ", but an HDF4 file, which is another format"),
    (b"MATLAB 5.0", ", but one that MATLAB has saved without -v7.3, which scipy.io.loadmat reads"),
    (b"GRIB", ", but a GRIB file, which is another format"),
    (b"\x93NUMPY", ", but an array of NumPy, which `numpy.load` reads"),
    (b"PK\x03\x04", ", but a ZIP archive, as `torch.save`, `numpy.savez` and Keras write them"),
    (b"\x1f\x8b", ", but packed with gzip as a whole. Unpack it first"),
    (
        b"version https://git-lfs",
        ", but only the note that Git LFS leaves in its place. `git lfs pull` brings the file",
    ),
    (b"<!DOCTYPE", ", but a web page, so something went wrong with the download"),
];
const NETCDF: &str = ", but an older netCDF file (netCDF-3), which is another format. \
                      `nccopy -k nc4 old.nc new.nc` makes one out of it that is HDF5";

/// What a file is that has no signature, as far as its first bytes tell.
fn what_else(first: &[u8]) -> &'static str {
    match OTHERS.iter().find(|(start, _)| first.starts_with(start)) {
        Some((_, what)) => what,
        None if first.is_empty() => ", because it is empty",
        None => ": its signature is missing",
    }
}

/// Whether an HDF5 file is at this path. Other bytes can be in front of it.
#[cfg_attr(not(feature = "python"), expect(dead_code, reason = "Rust opens the file and gets an error"))]
pub fn has_signature(path: &std::path::Path) -> bool {
    let Ok(source) = bolide_base::File::open(path) else { return false };
    let is_here = |start: u64| {
        let mut found = [0; 8];
        source.read_at(&mut found, start).is_ok() && found == *SIGNATURE
    };
    let starts = std::iter::successors(Some(0), |&start| Some(if start == 0 { 512 } else { start * 2 }));
    starts.take_while(|start| start + 8 <= source.size()).any(is_here)
}

/// A piece of a block, or bytes of its own.
#[derive(Clone)]
pub struct Bytes {
    block: Arc<[u8]>,
    range: Range<usize>,
}

impl Bytes {
    /// Leaves out the first bytes.
    pub fn skip(&mut self, n: usize) {
        self.range.start = self.range.start.saturating_add(n).min(self.range.end);
    }

    /// The first bytes from here on, without a copy.
    pub fn first(mut self, n: usize) -> Self {
        self.range.end = self.range.start.saturating_add(n).min(self.range.end);
        self
    }
}

impl Deref for Bytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.block[self.range.clone()]
    }
}

/// What was read lately. When there is too much of it, all of it goes.
pub struct Kept<K, V> {
    map: Map<K, V>,
    bytes: u64,
}

impl<K, V> Default for Kept<K, V> {
    fn default() -> Self {
        Self { map: Map::default(), bytes: 0 }
    }
}

impl<K: Eq + Hash, V> Kept<K, V> {
    /// The answer is what has to go, for the caller to drop after opening the lock.
    #[must_use]
    fn keep(&mut self, key: K, value: V, bytes: u64) -> Option<Map<K, V>> {
        let gone = (self.bytes > KEPT).then(|| std::mem::take(self).map);
        self.bytes += bytes;
        self.map.insert(key, value);
        gone
    }
}

/// Bytes to fill, where all who need them later find them. A `Vec` would be copied to such a place.
fn zeros(len: usize) -> Arc<[u8]> {
    std::iter::repeat_n(0, len).collect()
}

fn own(bytes: &mut Arc<[u8]>) -> &mut [u8] {
    Arc::get_mut(bytes).expect("nobody else has them yet")
}

/// Parts of a file of the same length by their number. Only the last one can be shorter.
pub type Blocks = Kept<u64, Arc<[u8]>>;
/// Structures that were looked at and are right, by address, length and kind.
pub type Structures = Kept<(u64, u64, Kind), Bytes>;

/// What has come from a file.
#[derive(Default)]
struct Here {
    blocks: Lock<Blocks>,
    /// Others for somebody who has asked for them with [`Store::bring`].
    parts: Lock<Arc<Parts>>,
    /// Whether somebody has asked for the last block.
    has_end: AtomicBool,
}

/// A file that is far away, and what has come from it already. Small datasets often come together with the structures.
pub struct Seen {
    file: Arc<FarFile>,
    here: Arc<Here>,
}

impl Seen {
    /// Which store it belongs to, for a [glance].
    pub fn name(&self) -> usize {
        Arc::as_ptr(&self.here).addr()
    }

    /// Asks for those of the ranges that are not here, and waits for none of them.
    pub fn ask(&self, ranges: &[Range<u64>]) -> Result<Vec<Part>> {
        let find = |range| glance::part(self.name(), range).or_else(|| self.known(range));
        let known: Vec<Option<Vec<u8>>> = ranges.iter().map(find).collect();
        let missing = ranges.iter().zip(&known).filter(|(_, known)| known.is_none()).map(|(range, _)| range.clone());
        if known.iter().any(Option::is_none) {
            glance::miss_numbers(self.name(), missing.clone())?;
            glance::end(self.name())?;
        }
        let known: Vec<Option<Part>> = ranges
            .iter()
            .zip(known)
            .map(|(range, known)| match known {
                Some(bytes) => Some(Part::Here(Arc::new(bytes))),
                None => queue::take(self.name(), range),
            })
            .collect();
        let missing = ranges.iter().zip(&known).filter(|(_, known)| known.is_none()).map(|(range, _)| range.clone());
        let mut asked = self.file.ask(&missing.collect::<Vec<_>>())?.into_iter();
        let parts: Option<Vec<Part>> =
            known.into_iter().map(|known| known.or_else(|| asked.next().map(Part::Asked))).collect();
        parts.ok_or_else(|| Error::Internal("a question has no answer".into()))
    }

    /// Whether [`known`](Self::known) has these bytes.
    fn is_known(&self, range: &Range<u64>) -> bool {
        let blocks = self.here.blocks.lock();
        (range.start / REMOTE_BLOCK..range.end.div_ceil(REMOTE_BLOCK)).all(|number| blocks.map.contains_key(&number))
    }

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
        self.file.size()
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        // The file would keep what it reads, and a store does so itself.
        for part in self.ask(std::slice::from_ref(&(at..at + out.len() as u64)))? {
            out.copy_from_slice((*part.wait()?).as_ref());
        }
        Ok(())
    }
}

/// What a structure is. In a damaged file, two of different kinds can be at the same place.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Kind {
    Plain,
    Node,
    Checked(Option<[u8; 4]>),
}

/// No superblock has more bytes.
const FRONT: u64 = 100;

/// What the superblock says.
#[derive(Clone, Copy, Hash)]
pub struct Head {
    /// How many bytes it has. It is in front of everything else.
    front: u64,
    /// Where address 0 is. Some programs put their own bytes in front of the HDF5 file.
    base: u64,
    sizes: Sizes,
    root: u64,
    /// The object header with messages about the whole file.
    extension: Option<u64>,
    /// Where the file says how its parts belong together, if it has several. Newer files say it in the extension.
    parts: Option<u64>,
}

/// What a store has whose file this program changes.
struct Ours {
    /// The process that opened it. For a child, the file is one that another program changes.
    process: u32,
    changes: Lock<Changes>,
    /// Objects that are no more, and in which version of the file they went away. Others can be at the same address.
    gone: Lock<Map<u64, u64>>,
    /// The shapes of datasets that got longer, by their address. The file gets them together with the new elements, so
    /// that nobody finds a dataset that is longer than what is in it.
    shapes: Lock<Map<u64, Vec<u64>>>,
}

/// Before the superblock is read.
impl Default for Head {
    fn default() -> Self {
        Self { front: 0, base: 0, sizes: Sizes { offset: 8, length: 8 }, root: 0, extension: None, parts: None }
    }
}

/// What a look at a file needs of that which may still wait in the memory of whoever changes it.
#[derive(Clone, Copy)]
pub enum Needs {
    /// Groups and attributes never wait, and the shapes that do are known, see [`Store::shape_of`].
    Structures,
    /// The elements of the dataset at this address.
    Elements(u64),
    Everything,
}

pub struct Store {
    /// No other store of this process has or had this number.
    pub number: u64,
    pub place: Origin,
    /// The same file, if the system has it.
    disk: Option<Arc<Door>>,
    /// Somebody has closed it.
    is_closed: AtomicBool,
    /// Whether it is on a device of this machine. That can be late as well when it has much to do, but there each byte that
    /// nobody needs makes it later, while a network takes as long for a megabyte as for a few bytes.
    is_near: bool,
    whole: Whole,
    /// How long the file is.
    size: AtomicU64,
    base: u64,
    pub sizes: Sizes,
    /// The superblock when the file had this many `changes`.
    head: Lock<(u64, Head)>,
    /// Another program has the file open to write, or ended without closing it.
    pub is_open_elsewhere: bool,
    parts: Option<parts::Kind>,
    /// Structures that are somewhere else than their address says.
    image: Option<Image>,
    /// All of these parts are here.
    pub has_parts: bool,
    /// The file says that a program writes to it in the order in which others can read it (SWMR).
    is_shared: AtomicBool,
    /// The system tells at once if others change the file.
    is_told: bool,
    /// All of the above is known.
    is_opened: bool,
    here: Arc<Here>,
    /// Decoded chunks by the address of their dataset, and their own one.
    chunks: Lock<Arc<Chunks>>,
    /// The version at the last look, or None if somebody could change the file and leave it with the same one.
    seen: Lock<Option<Version>>,
    /// Goes up when the file is seen to have changed. What was read before does not stay in memory then.
    changes: AtomicU64,
    /// So many requests read everything again at the moment, because the file changes.
    careful: AtomicUsize,
    /// How often they have read something that has no checksum.
    unchecked: AtomicU64,
    /// How likely it is that a program that lets others read the file writes over old numbers.
    rewrites: AtomicU32,
    /// When somebody has asked last whether a write to the file is under way, and how long the answer took.
    waited: Lock<Option<(Instant, Duration)>>,
    structures: Lock<Structures>,
    /// The parts of `REMOTE_BLOCK` bytes that came along with others. A question takes time even if the bytes are there.
    asked: Lock<Set<u64>>,
    /// If this program changes the file, only one thread at a time looks at it or changes it.
    changes_of_ours: Option<Ours>,
}

impl Store {
    /// `disk` is the same file, if the system has it, and `seen` its version, see [`Held::version_at_rest`].
    pub fn open(place: Place, disk: Option<Arc<Door>>, seen: Option<Version>) -> Result<Self> {
        Self::open_first(place, disk, seen, false)
    }

    /// The same, and `is_part` says that the name of the file is that of a family of files. Those of HDF5 1.6 do not say so
    /// themselves.
    pub fn open_first(place: Place, disk: Option<Arc<Door>>, seen: Option<Version>, is_part: bool) -> Result<Self> {
        let here: Arc<Here> = Arc::default();
        let place = match place {
            Place::Near(source) => Origin::Near(Arc::new(Timed(source))),
            Place::Far(file) => Origin::Far(Seen { file, here: here.clone() }),
        };
        let len = place.source().size();
        let mut store = Store {
            number: STORES.fetch_add(1, Relaxed),
            place,
            is_near: disk.as_ref().and_then(|disk| disk.file()).is_some_and(|disk| has_device(disk)),
            whole: Whole::default(),
            disk,
            is_closed: AtomicBool::new(false),
            size: AtomicU64::new(len),
            base: 0,
            sizes: Head::default().sizes,
            head: Lock::default(),
            is_open_elsewhere: false,
            parts: None,
            image: None,
            has_parts: false,
            is_shared: AtomicBool::new(false),
            is_told: true,
            is_opened: false,
            here,
            chunks: Lock::default(),
            seen: Lock::new(seen),
            changes: AtomicU64::new(0),
            careful: AtomicUsize::new(0),
            unchecked: AtomicU64::new(0),
            rewrites: AtomicU32::new(0),
            waited: Lock::default(),
            structures: Lock::default(),
            asked: Lock::default(),
            changes_of_ours: None,
        };
        store.ask_for_ends();
        let may_have_parts = |head: &Head| is_part || head.parts.is_some() || head.extension.is_some();
        let (head, is_open_elsewhere) = store.look(|| {
            let (head, end, is_open_elsewhere) = store.read_head()?;
            if !may_have_parts(&head) {
                store.check_end(end)?;
            }
            Ok((head, is_open_elsewhere))
        })?;
        store.is_opened = true;
        (store.base, store.sizes, store.is_open_elsewhere) = (head.base, head.sizes, is_open_elsewhere);
        store.head = Lock::new((0, head));
        if may_have_parts(&head) {
            // All parts but the last one are as long as the first.
            let usual = is_part.then_some(parts::Kind::Family(len));
            store.parts = store.look(|| store.find_parts())?.or(usual);
            if store.parts.is_none() {
                store.check_whole()?;
                store.image = store.look(|| store.find_image())?;
            }
        }
        // The first reads may have shown that it is slow.
        store.ask_for_ends();
        Ok(store)
    }

    /// The same for a file whose parts are all in this place.
    pub fn of_parts(place: Place, disk: Option<Arc<Door>>) -> Result<Self> {
        let mut store = Self { has_parts: true, ..Self::open(place, disk, None)? };
        store.check_whole()?;
        store.image = store.look(|| store.find_image())?;
        Ok(store)
    }

    /// The superblock, where the file should end, and whether another program has it open to write, or ended without closing
    /// it.
    fn read_head(&self) -> Result<(Head, u64, bool)> {
        /// Others may read it meanwhile.
        const SHARED: u8 = 0b100;
        const OPEN: u8 = 0b1 | SHARED;
        let len = self.size();
        let mut start = 0;
        while start + 8 > len || *self.raw(start, 8, true)? != SIGNATURE[..] {
            start = if start == 0 { 512 } else { start * 2 };
            if start + 8 > len {
                let first = self.raw(0, len.min(32), true)?;
                return Err(Error::File(format!("this is not an HDF5 file{}", what_else(&first))));
            }
        }
        let bytes = self.raw(start, 128.min(len - start), true)?;
        let mut cursor = Cursor::new(&bytes);
        cursor.skip(8)?;
        let version = cursor.u8()?;
        let (head, end, flags) = match version {
            0 | 1 => {
                cursor.skip(4)?;
                let sizes = sizes_of(cursor.u8()?, cursor.u8()?)?;
                // The unused byte, the sizes of nodes, which the nodes say too, and the flags. Version 1 has 4 more.
                cursor.skip(if version == 0 { 9 } else { 13 })?;
                let base = cursor.place(sizes)?;
                cursor.address(sizes)?;
                let end = cursor.place(sizes)?;
                let parts = cursor.address(sizes)?;
                cursor.address(sizes)?;
                let root = cursor.place(sizes)?;
                // What else is known about the root has 24 bytes.
                let front = cursor.at() as u64 + 24;
                (Head { front, base, sizes, root, extension: None, parts }, end, 0)
            }
            2 | 3 => {
                let sizes = sizes_of(cursor.u8()?, cursor.u8()?)?;
                let flags = cursor.u8()?;
                let base = cursor.place(sizes)?;
                let extension = cursor.address(sizes)?;
                let end = cursor.place(sizes)?;
                let root = cursor.place(sizes)?;
                let checked = &bytes[..cursor.at()];
                if !is_right(checked, cursor.u32()?) {
                    return damaged("the checksum of the superblock is wrong");
                }
                let front = cursor.at() as u64;
                (Head { front, base, sizes, root, extension, parts: None }, end, if version == 3 { flags } else { 0 })
            }
            _ => return unsupported(format!("version {version} of the HDF5 file format is not known yet")),
        };
        // If bytes were put in front of the file afterwards, its base is out of date, and the signature is right.
        let end = end.saturating_sub(head.base).saturating_add(start);
        self.is_shared.store(flags & SHARED != 0, SeqCst);
        Ok((Head { base: start, ..head }, end, flags & OPEN != 0))
    }

    /// What the superblock says, and in which [version](Store::lasting) of the file. For whoever looks at the file, that is
    /// this one.
    fn head(&self) -> (Option<u64>, Head) {
        match self.again() {
            Some(again) => (None, *again.head.lock()),
            None => {
                let (version, head) = *self.head.lock();
                (Some(version), head)
            }
        }
    }

    /// The address of the root, and in which version of the file it is there.
    pub fn root(&self) -> (u64, Option<u64>) {
        let (version, head) = self.head();
        (head.root, version)
    }

    /// The object header with messages about the whole file.
    pub fn extension(&self) -> Option<u64> {
        self.head().1.extension
    }

    /// Where an old file says how its parts belong together.
    pub fn address_of_parts(&self) -> Option<u64> {
        self.head().1.parts
    }

    /// How the file says that its parts belong together, if it has several.
    fn find_parts(&self) -> Result<Option<parts::Kind>> {
        /// No driver has so much to say.
        const MOST: u64 = 1 << 12;
        let head = self.head().1;
        if let Some(address) = head.parts {
            let front = self.bytes(address, 16)?;
            let len = u32::from_le_bytes([front[4], front[5], front[6], front[7]]).into();
            if len > MOST {
                return damaged("what says how the file is split is too long");
            }
            return parts::Kind::parse(&front[8..16], &self.bytes(address + 16, len)?).map(Some);
        }
        let Some(extension) = head.extension else { return Ok(None) };
        let header = Header::read(self, extension)?;
        let Some(message) = header.find(kind::PARTS) else { return Ok(None) };
        match message.data() {
            [0, name @ ..] if name.len() >= 10 => parts::Kind::parse(&name[..8], &name[10..]).map(Some),
            _ => damaged("what says how the file is split has an unknown form"),
        }
    }

    fn find_image(&self) -> Result<Option<Image>> {
        let Some(extension) = self.extension() else { return Ok(None) };
        let header = Header::read(self, extension)?;
        header.find(kind::CACHE_IMAGE).map(|message| Image::read(self, message.data())).transpose()
    }

    /// Whether some structures are not where they belong.
    pub fn has_image(&self) -> bool {
        self.image.is_some()
    }

    /// How the parts of the file belong together, if this is one that has several.
    pub fn parts(&self) -> Option<&parts::Kind> {
        self.parts.as_ref()
    }

    /// It is an error if the file ends before it should.
    pub fn check_whole(&self) -> Result<()> {
        self.look(|| self.check_end(self.read_head()?.1))
    }

    fn check_end(&self, end: u64) -> Result<()> {
        if self.has(end) {
            return Ok(());
        }
        let len = self.size();
        damaged(format!("it should have {end} bytes and has {len}, so a part of it is missing"))
    }

    /// Reads the superblock if the file has changed. Another program can have written a new file into the old one, where the
    /// root is somewhere else.
    fn look_at_head(&self) -> Result<()> {
        if !self.is_opened {
            return Ok(());
        }
        let (again, changes) = (self.again(), self.version());
        let is_known = match &again {
            Some(again) => !again.is_first(),
            None => self.head.lock().0 == changes,
        };
        if is_known {
            return Ok(());
        }
        let head = self.read_head()?.0;
        if (head.base, head.sizes) != (self.base, self.sizes) {
            return Err(Error::File("another program has written a new file into this one. Open it again".into()));
        }
        // Whoever changes such a file puts all structures where they belong.
        if let Some(image) = &self.image
            && !image.is_there(self)?
        {
            return Err(Error::File("another program has changed this file. Open it again".into()));
        }
        match again {
            Some(again) => *again.head.lock() = head,
            None => {
                let mut known = self.head.lock();
                // Another thread can have seen a newer version meanwhile.
                if self.version() == changes {
                    *known = (changes, head);
                }
            }
        }
        Ok(())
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

    /// What the system shows of it then.
    pub fn whole(&self) -> Option<&Whole> {
        self.is_near.then_some(&self.whole)
    }

    /// The file for the ways to read it that go past the source. Nobody takes them while the file changes.
    pub fn disk(&self) -> Option<&Arc<fs::File>> {
        self.disk.as_ref().filter(|_| self.careful.load(SeqCst) == 0)?.file()
    }

    /// The file, if other programs can change it.
    fn disk_of_others(&self) -> Option<Held<'_>> {
        self.disk.as_ref().filter(|_| !self.can_change())?.hold()
    }

    /// Closes the file. Whoever reads something at this moment gets it, or an error.
    pub fn close(&self) {
        self.is_closed.store(true, SeqCst);
        if let Some(disk) = &self.disk {
            disk.shut();
        }
        self.forget();
        let blocks = std::mem::take(&mut *self.here.blocks.lock());
        let structures = std::mem::take(&mut *self.structures.lock());
        drop((blocks, structures));
    }

    pub fn is_closed(&self) -> bool {
        self.is_closed.load(SeqCst)
    }

    /// It is an error if somebody has closed the file.
    pub fn check_open(&self) -> Result<()> {
        if self.is_closed() { Err(Error::Argument("this file is closed".into())) } else { Ok(()) }
    }

    /// Decoded chunks for a request that begins now. If the file changes, others take their place, and what the request
    /// may still add to these is for nobody. None if a change may go unnoticed.
    pub fn chunks(&self) -> Option<Arc<Chunks>> {
        let is_quiet = self.careful.load(SeqCst) == 0;
        is_quiet.then(|| self.chunks.lock().clone())
    }

    pub fn source(&self) -> &dyn Source {
        self.read_elements();
        self.place.source()
    }

    /// Something is read that has no checksum. This only counts it if a [look that happens again](Self::follow) needs it.
    fn note_unchecked(&self) {
        if self.careful.load(SeqCst) > 0 {
            self.unchecked.fetch_add(1, SeqCst);
        }
    }

    /// The elements of a dataset are read now, and what they lead to is read later.
    fn read_elements(&self) {
        self.note_unchecked();
        if let Some(again) = self.again() {
            again.go_on();
        }
    }

    /// Whether the file is still the one that was `seen` last. If not, or if somebody wrote to it so lately that another
    /// change may look like none, nothing of it stays in memory.
    fn is_unchanged(&self) -> bool {
        let Some(disk) = self.disk_of_others() else { return true };
        let now = disk.version();
        let mut seen = self.seen.lock();
        if seen.is_some() && *seen == now {
            return true;
        }
        // Whoever reads next should not see half of what somebody writes now.
        *seen = if self.may_wait() { self.wait_for_rest(&disk) } else { None };
        self.measure(&disk, &seen);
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

    /// Its version once no write is under way, see [`Held::version_at_rest`].
    fn wait_for_rest(&self, disk: &Held<'_>) -> Option<Version> {
        let start = Instant::now();
        let version = disk.version_at_rest();
        *self.waited.lock() = Some((Instant::now(), start.elapsed()));
        version.filter(|_| self.is_told)
    }

    /// Whether a look should wait for the end of a write. If a program lets others read the file, a look can do without,
    /// see [`follow`](Self::follow). Such a program may write all the time, and a server needs half a millisecond to say
    /// whether somebody has locked the file. So only a tenth of the time goes into that.
    fn may_wait(&self) -> bool {
        !self.is_shared.load(SeqCst)
            || self.waited.lock().is_none_or(|(end, took)| end.elapsed() >= (9 * took).min(LONGEST_REST))
    }

    /// Finds out how long the file is now. Another program can have made it longer or shorter. Only one thread at a time does
    /// this, with what it has `seen`, so that the last one has the last word.
    fn measure(&self, disk: &Held<'_>, _seen: &Locked<'_, Option<Version>>) {
        self.size.store(disk.len().unwrap_or_else(|| self.place.source().size()), SeqCst);
    }

    /// From now on, the times of the file say nothing about it, and each look reads everything itself.
    pub fn doubt(&mut self) {
        self.is_told = false;
        *self.seen.lock() = None;
    }

    /// Whether every change from now on will be seen.
    fn is_settled(&self) -> bool {
        self.disk_of_others().is_none() || self.seen.lock().is_some()
    }

    /// The answer of `work`, which reads something from the file, or None if somebody wrote to the file meanwhile.
    fn unless_changed<T>(&self, work: impl FnOnce() -> Result<T>) -> Option<Result<T>> {
        let changes = self.changes.load(SeqCst);
        let result = work();
        (self.is_unchanged() && self.changes.load(SeqCst) == changes).then_some(result)
    }

    /// Calls `work`, which may look at many places of the file. Its answer belongs to one version of the file: if another
    /// program writes to the file meanwhile, `work` is called again, until nobody does, or until its answer is the same for
    /// a while, see [`steady`]. A look within another one is a part of it.
    pub fn look<T: Hash>(&self, work: impl FnMut() -> Result<T>) -> Result<T> {
        self.look_by(Needs::Structures, work, steady::print)
    }

    /// The same if `work` has filled memory of somebody else. `print` makes a number of its answer that two different ones
    /// hardly ever share.
    pub fn look_by<T>(&self, needs: Needs, work: impl FnMut() -> Result<T>, print: impl Fn(&T) -> u64) -> Result<T> {
        self.check_open()?;
        if let Origin::Far(file) = &self.place
            && !glance::is_at(file.name())
        {
            return look::hear(|| self.glance(file, work), print);
        }
        if self.disk.is_none() || look::at(self.name()).is_some() {
            return look::hear(work, print);
        }
        Self::look_at(&[self], needs, work, print)
    }

    /// Calls `work`, which reads from a file that is far away, as often as it finds that something is missing.
    fn glance<T>(&self, file: &Seen, mut work: impl FnMut() -> Result<T>) -> Result<T> {
        let mut brought = 0;
        while brought < GLANCED {
            let (made, mut missing) = glance::at(file.name(), Glance::Alone, &mut work);
            if missing.is_empty() {
                return made;
            }
            brought += self.fetch(file, missing.take_blocks())?;
        }
        work()
    }

    /// Whether it is far away.
    pub fn is_far(&self) -> bool {
        matches!(self.place, Origin::Far(_))
    }

    /// Looks at many things in a file that is far away, side by side. This calls `work` with each of them, and `keep` with
    /// each answer, in any order. What `keep` returns are more things that were found on the way. With `gathers`, numbers
    /// come together as well, and not only structures. For another file, this does one after the other.
    pub fn glance_at_all<A, T>(
        &self,
        things: impl IntoIterator<Item = A>,
        gathers: bool,
        work: impl Fn(&A) -> Result<T>,
        mut keep: impl FnMut(A, Result<T>) -> Vec<A>,
    ) -> Result<()> {
        // Each with the numbers that have come for it.
        let mut things: VecDeque<(A, Vec<Arc<Parts>>)> = things.into_iter().map(|thing| (thing, vec![])).collect();
        let Origin::Far(file) = &self.place else {
            while let Some((thing, _)) = things.pop_front() {
                let made = work(&thing);
                things.extend(keep(thing, made).into_iter().map(|thing| (thing, vec![])));
            }
            return Ok(());
        };
        glance::end(file.name())?;
        let gathers = gathers && things.len() > 1;
        // Those with too many numbers to be here at once are read one after the other when all others are done.
        let (mut long, mut count) = (VecDeque::new(), 0);
        let _queue = gathers.then(|| queue::Within::new(file.name()));
        let mut brought = 0;
        loop {
            let (mut blocks, mut ranges, mut bytes, mut later) = (vec![], vec![], 0, VecDeque::new());
            while let Some((thing, here)) = things.pop_front() {
                if blocks.len() as u64 * REMOTE_BLOCK >= EXPECTED || bytes >= BROUGHT {
                    later.push_back((thing, here, false));
                    continue;
                }
                let kind = if gathers { Glance::Gathering(here.clone()) } else { Glance::Beside };
                let (made, mut missing) = glance::at(file.name(), kind, || work(&thing));
                if missing.is_empty() {
                    things.extend(keep(thing, made).into_iter().map(|thing| (thing, vec![])));
                    brought = 0;
                    continue;
                }
                let needed = missing.take_blocks();
                if missing.is_long {
                    let ranges = std::mem::take(&mut missing.ranges);
                    if needed.is_empty() {
                        queue::add(file.name(), count, ranges);
                        long.push_back((count, thing));
                        count += 1;
                        continue;
                    }
                }
                blocks.extend(needed);
                bytes += missing.ranges.iter().map(|range| range.end - range.start).sum::<u64>();
                let has_ranges = !missing.ranges.is_empty();
                ranges.append(&mut missing.ranges);
                later.push_back((thing, here, has_ranges));
            }
            if later.is_empty() {
                let Some((number, thing)) = long.pop_front() else { return Ok(()) };
                let made = queue::read(file.name(), number, || work(&thing));
                things.extend(keep(thing, made).into_iter().map(|thing| (thing, vec![])));
                continue;
            }
            if brought >= GLANCED
                && let Some((thing, ..)) = later.pop_front()
            {
                // This one needs more than there is room for. So it waits for each part.
                let made = work(&thing);
                later.extend(keep(thing, made).into_iter().map(|thing| (thing, vec![], false)));
                brought = 0;
            }
            let coming = Coming::new(file, ranges)?;
            queue::ask_more(file, BROUGHT.saturating_sub(bytes));
            if !blocks.is_empty() {
                brought += self.fetch(file, blocks)?;
            }
            let parts = Arc::new(coming.wait()?.parts);
            let with_parts = |(thing, mut here, has_ranges): (A, Vec<Arc<Parts>>, bool)| {
                here.extend(has_ranges.then(|| parts.clone()));
                (thing, here)
            };
            things = later.into_iter().map(with_parts).collect();
        }
    }

    /// The same for everything in several files at once.
    pub fn look_at_all<T>(stores: &[&Store], work: impl FnMut() -> Result<T>, print: impl Fn(&T) -> u64) -> Result<T> {
        stores.iter().try_for_each(|store| store.check_open())?;
        Self::look_at(&Self::new_ones(stores), Needs::Everything, work, print)
    }

    /// The same, but if a program writes to one of the files meanwhile, the answer is None.
    #[cfg_attr(not(feature = "python"), expect(dead_code, reason = "only Python has a GPU"))]
    pub fn look_once<T>(stores: &[&Store], work: impl FnMut() -> Result<T>) -> Option<Result<T>> {
        if let Err(error) = stores.iter().try_for_each(|store| store.check_open()) {
            return Some(Err(error));
        }
        look::hear_nothing();
        let stores = Self::new_ones(stores);
        Self::alone(&stores, Needs::Everything, |others| Self::at_first(others, work).transpose()).transpose()
    }

    /// Calls `work` with the files that only others change. Nobody changes those of ours meanwhile.
    fn alone<T>(stores: &[&Store], needs: Needs, work: impl FnOnce(&[&Store]) -> Result<T>) -> Result<T> {
        let ours = stores.iter().filter_map(|store| Some((store, store.ours()?)));
        // All threads lock them in the same order.
        let mut locked: Vec<_> = ours.map(|(store, ours)| (store, ours.changes.lock())).collect();
        if locked.is_empty() {
            return work(stores);
        }
        if locked.iter().any(|(_, changes)| changes.is_closed()) {
            return Err(Error::Argument("this file is closed".into()));
        }
        for (store, changes) in &mut locked {
            store.settle_by(needs, changes)?;
        }
        let look = locked.iter().map(|(store, _)| (store.name(), Eye::Alone));
        let _within = Within::new(Some(Look::new(look.collect())));
        let others: Vec<&Store> = stores.iter().copied().filter(|store| !store.can_change()).collect();
        work(&others)
    }

    /// Lets this program change the file, which is on this `disk`.
    pub fn allow_changes(&mut self, changes: Changes, disk: Arc<Door>) {
        self.is_near = disk.file().is_some_and(|disk| has_device(disk));
        self.disk = Some(disk);
        let ours = Ours {
            process: lock::process(),
            changes: Lock::new(changes),
            gone: Lock::default(),
            shapes: Lock::default(),
        };
        self.changes_of_ours = Some(ours);
    }

    fn ours(&self) -> Option<&Ours> {
        self.changes_of_ours.as_ref().filter(|ours| ours.process == lock::process())
    }

    /// Whether this program can change the file, or could until it was closed.
    pub fn can_change(&self) -> bool {
        self.ours().is_some()
    }

    /// Says that there is no object at this address any more.
    pub fn lose(&self, address: u64) {
        if let Some(ours) = self.ours() {
            ours.gone.lock().insert(address, self.version());
        }
    }

    /// The shape of the dataset at this address, if the file does not have it yet.
    pub fn shape_of(&self, dataset: u64) -> Option<Vec<u64>> {
        self.ours()?.shapes.lock().get(&dataset).cloned()
    }

    /// The datasets with such a shape.
    pub fn new_shapes(&self) -> Vec<u64> {
        self.ours().map_or_else(Vec::new, |ours| ours.shapes.lock().keys().copied().collect())
    }

    /// Keeps the new shape of a dataset for the file, or says that the file has it.
    pub fn keep_shape(&self, dataset: u64, shape: Option<&[u64]>) {
        let Some(ours) = self.ours() else { return };
        let mut shapes = ours.shapes.lock();
        match shape {
            Some(shape) => _ = shapes.insert(dataset, shape.to_vec()),
            None => _ = shapes.remove(&dataset),
        }
        drop(shapes);
        self.forget();
    }

    /// How many bytes are in front of the file itself. Its addresses begin behind them.
    #[cfg_attr(not(feature = "python"), expect(dead_code, reason = "only Python shows it"))]
    pub fn base(&self) -> u64 {
        self.base
    }

    /// Whether an object that was at this address in some version of the file is there now. None if only its name tells.
    pub fn is_there(&self, address: u64, version: Option<u64>) -> Option<bool> {
        let ours = self.ours()?;
        let gone = ours.gone.lock().get(&address).copied();
        Some(gone.is_none_or(|gone| version.is_some_and(|version| version > gone)))
    }

    /// Writes what waits in memory, so that whoever reads the file next finds it. It is an error if the file is closed.
    pub fn settle(&self, needs: Needs) -> Result<()> {
        if !self.can_change() || look::at(self.name()).is_some() {
            return Ok(());
        }
        self.change_all(|changes| self.settle_by(needs, changes))
    }

    fn settle_by(&self, needs: Needs, changes: &mut Changes) -> Result<()> {
        let dataset = match needs {
            Needs::Structures => return Ok(()),
            Needs::Elements(address) => Some(address),
            Needs::Everything => None,
        };
        let _within = Within::new(Some(Look::new(vec![(self.name(), Eye::Alone)])));
        changes.hand(self)?.settle(dataset)
    }

    /// Calls `work` with what changes the file. Nobody else looks at it meanwhile.
    pub fn change<T>(&self, work: impl FnOnce(&mut Hand<'_>) -> Result<T>) -> Result<T> {
        self.change_all(|changes| work(&mut changes.begin(self)?))
    }

    /// The same, also if the file is closed.
    pub fn change_all<T>(&self, work: impl FnOnce(&mut Changes) -> Result<T>) -> Result<T> {
        let Some(ours) = self.ours() else {
            let text = match self.changes_of_ours {
                Some(_) => "only the process that opened this file can change it",
                None => "this file is open to read, and the mode \"r+\" is for changes",
            };
            return Err(Error::Argument(text.into()));
        };
        if look::at(self.name()).is_some() {
            return Err(Error::Argument("nobody can change a file while it is read".into()));
        }
        let mut changes = ours.changes.lock();
        let _within = Within::new(Some(Look::new(vec![(self.name(), Eye::Alone)])));
        work(&mut changes)
    }

    /// The same with everything that is in another file, which nobody changes meanwhile either.
    pub fn change_from<T: Hash>(&self, other: &Store, mut work: impl FnMut(&mut Hand<'_>) -> Result<T>) -> Result<T> {
        let all = |hand: &mut Hand<'_>, work: &mut dyn FnMut(&mut Hand<'_>) -> Result<T>| {
            hand.settle(None)?;
            work(hand)
        };
        if self.name() == other.name() {
            return self.change(|hand| all(hand, &mut work));
        }
        let Some(theirs) = other.ours() else { return self.change(|hand| other.look(|| work(hand))) };
        if look::at(other.name()).is_some() {
            return Err(Error::Argument("nobody can change a file while it is read".into()));
        }
        // All threads lock files in the same order.
        let mut changes = None;
        if other.name() < self.name() {
            changes = Some(theirs.changes.lock());
        }
        self.change(|hand| {
            let mut changes = changes.unwrap_or_else(|| theirs.changes.lock());
            other.settle_by(Needs::Everything, &mut changes)?;
            let _within = Within::new(Some(Look::new(vec![(other.name(), Eye::Alone)])));
            work(hand)
        })
    }

    /// We have written to these places of the file, so what was read of them before is out of date.
    pub fn wrote(&self, range: Range<u64>) {
        let old = self.size.fetch_max(range.end, SeqCst);
        let (first, end) = (range.start / BLOCK, range.end.div_ceil(BLOCK));
        let mut blocks = self.here.blocks.lock();
        if range.end > old {
            // The block in which the file ended was a short one.
            blocks.map.remove(&(old / BLOCK));
        }
        if end - first > blocks.map.len() as u64 {
            blocks.map.retain(|number, _| !(first..end).contains(number));
        } else {
            (first..end).for_each(|number| _ = blocks.map.remove(&number));
        }
    }

    /// We have given the file this length.
    pub fn set_len(&self, len: u64) {
        let old = self.size.swap(len, SeqCst);
        // The block in which the file ended was a short one.
        self.here.blocks.lock().map.retain(|number, _| (number + 1) * BLOCK <= old.min(len));
    }

    /// The same for a file in parts of which another one than the last has a new length.
    pub fn set_len_of_parts(&self, len: u64) {
        self.size.store(len, SeqCst);
        self.here.blocks.lock().map.clear();
    }

    /// We have changed the structures of the file.
    pub fn forget(&self) {
        self.changes.fetch_add(1, SeqCst);
        let chunks = std::mem::take(&mut *self.chunks.lock());
        drop(chunks);
    }

    fn look_at<T>(
        stores: &[&Store],
        needs: Needs,
        mut work: impl FnMut() -> Result<T>,
        print: impl Fn(&T) -> u64,
    ) -> Result<T> {
        Self::alone(stores, needs, |stores| {
            if stores.is_empty() {
                return look::hear(&mut work, &print);
            }
            Self::at_first(stores, &mut work).unwrap_or_else(|| Self::look_again(stores, work, print))
        })
    }

    /// Those that can change, and at which this thread does not look already.
    fn new_ones<'a>(stores: &[&'a Store]) -> Vec<&'a Store> {
        let mut new: Vec<&Store> = stores.to_vec();
        new.retain(|store| store.disk.is_some() && look::at(store.name()).is_none());
        new.sort_unstable_by_key(|store| store.name());
        new.dedup_by_key(|store| store.name());
        new
    }

    /// Which one it is, for a [`Look`].
    fn name(&self) -> usize {
        std::ptr::from_ref(self).addr()
    }

    fn at_first<T>(stores: &[&Store], mut work: impl FnMut() -> Result<T>) -> Option<Result<T>> {
        // The second question is whether it has settled since the last look.
        if !stores.iter().all(|store| store.is_settled() || (!store.is_unchanged() && store.is_settled())) {
            return None;
        }
        let changes: Vec<u64> = stores.iter().map(|store| store.version()).collect();
        let look = stores.iter().zip(&changes).map(|(store, &changes)| (store.name(), Eye::First(changes)));
        let within = Within::new(Some(Look::new(look.collect())));
        let made = stores.iter().try_for_each(|store| store.look_at_head()).and_then(|()| work());
        drop(within);
        let is_same = |(store, changes): (&&Store, u64)| store.is_unchanged() && store.version() == changes;
        stores.iter().zip(changes).all(is_same).then_some(made)
    }

    fn look_again<T>(stores: &[&Store], mut work: impl FnMut() -> Result<T>, print: impl Fn(&T) -> u64) -> Result<T> {
        let _careful: Vec<_> = stores.iter().map(|store| Careful::new(&store.careful)).collect();
        if stores.iter().any(|store| store.is_shared.load(SeqCst))
            && let Some(made) = Self::follow(stores, &mut work, &print)
        {
            return made;
        }
        let files: Vec<Held<'_>> = stores.iter().filter_map(|store| store.disk.as_ref()?.hold()).collect();
        let files: Vec<&fs::File> = files.iter().flat_map(Held::files).collect();
        let is_told = stores.iter().all(|store| store.is_told);
        let work = || {
            // The file may be longer now, and nothing of its old version should stay in memory.
            stores.iter().for_each(|store| _ = store.is_unchanged());
            let all = stores.iter().map(|store| (store.name(), Eye::Again(Arc::default())));
            let _within = Within::new(Some(Look::new(all.collect())));
            let mut work = || {
                stores.iter().try_for_each(|store| store.look_at_head())?;
                work()
            };
            if is_told { steady::watch(&files, work) } else { work() }
        };
        if is_told { steady::steady_by(work, print) } else { same_twice(work, print) }
    }

    /// Looks at files that other programs change while they let everybody read them (SWMR). They write a structure before
    /// something leads to it, and never use the place of an old one again. Nearly all of these structures have checksums.
    /// So what a look finds in them is right at the moment when it reads them, one after the other, also if the next write
    /// comes before its end.
    ///
    /// All else, such as the numbers, is read again from the same places. If the same comes each time, all of it was in the
    /// file at one moment. That is so if the program only adds something. One that writes over old numbers can write the same
    /// ones every other time, and the looks can keep step with it. So more of them are needed if that seems likely.
    ///
    /// None if another one of the files changes as well.
    fn follow<T>(
        stores: &[&Store],
        work: &mut impl FnMut() -> Result<T>,
        print: &impl Fn(&T) -> u64,
    ) -> Option<Result<T>> {
        let unchecked = || stores.iter().map(|store| store.unchecked.load(SeqCst)).sum::<u64>();
        let is_told = stores.iter().all(|store| store.is_told);
        let mut effort = Effort::new();
        loop {
            let all: Vec<Arc<Again>> = stores.iter().map(|_| Again::along()).collect();
            let before = unchecked();
            let (mut made, rest) = Self::look_along(stores, &all, work)?;
            if rest.iter().all(Option::is_some) {
                return Some(made);
            }
            let is_checked = unchecked() == before;
            let is_right = match &made {
                Ok(_) | Err(Error::Argument(_)) if is_checked => true,
                Ok(first) => {
                    let most = stores.iter().map(|store| store.rewrites.load(SeqCst)).max();
                    let wanted = if effort.last_took() > LONG_LOOK { 2 } else { FOLLOWED } + most.unwrap_or(0);
                    let (first, mut same) = (print(first), 1);
                    while same < wanted {
                        // The next one needs the memory.
                        drop(made);
                        // Where nobody can wait for the end of a write, several quick looks can see the same half of it.
                        if is_told || most == Some(0) {
                            effort.lose_step()
                        } else {
                            effort.rest()
                        }
                        let next: Vec<Arc<Again>> = all.iter().map(Again::after).collect();
                        let now;
                        (made, now) = Self::look_along(stores, &next, work)?;
                        let is_other = rest.iter().zip(&now).any(|(before, now)| before.is_some() && before != now);
                        if is_other || !made.as_ref().is_ok_and(|made| print(made) == first) {
                            break;
                        }
                        same += 1;
                    }
                    let is_same = same == wanted;
                    for store in stores {
                        let known = store.rewrites.load(SeqCst);
                        let next = if is_same { known.saturating_sub(1) } else { MOST_FOLLOWED.min(known + FOLLOWED) };
                        store.rewrites.store(next, SeqCst);
                    }
                    is_same
                }
                Err(error) => {
                    if effort.is_sure_of(error) {
                        return Some(made);
                    }
                    false
                }
            };
            // The program may have gone meanwhile, and another one may have come that does what it likes.
            if is_right && stores.iter().zip(&rest).all(|(store, rest)| rest.is_some() || store.is_shared_now()) {
                return Some(made);
            }
            drop(made);
            if let Err(error) = effort.begin_again() {
                return Some(Err(error));
            }
        }
    }

    /// One of the looks of [`follow`](Self::follow). It says for each file which [version](Self::version) that had all the
    /// time, or None if somebody may have written to it. The answer is None if that was no program that lets others read.
    fn look_along<T>(
        stores: &[&Store],
        all: &[Arc<Again>],
        work: &mut impl FnMut() -> Result<T>,
    ) -> Option<(Result<T>, Vec<Option<u64>>)> {
        // This may wait for writes that are under way.
        stores.iter().for_each(|store| _ = store.is_unchanged());
        let before: Vec<_> = stores.iter().map(|store| (store.version(), *store.seen.lock())).collect();
        let eyes = stores.iter().zip(all).map(|(store, again)| (store.name(), Eye::Again(again.clone())));
        let within = Within::new(Some(Look::new(eyes.collect())));
        let made = stores.iter().try_for_each(|store| store.look_at_head()).and_then(|()| work());
        drop(within);
        let still = |(store, (version, seen)): (&&Store, (u64, Option<Version>))| {
            let now = || store.disk_of_others()?.version();
            (store.version() == version && seen.is_some() && now() == seen).then_some(version)
        };
        let rest: Vec<_> = stores.iter().zip(before).map(still).collect();
        let is_known = |(store, rest): (&&Store, &Option<u64>)| rest.is_some() || store.is_shared.load(SeqCst);
        stores.iter().zip(&rest).all(is_known).then_some((made, rest))
    }

    /// Whether the file still says that others can read it while a program writes to it.
    fn is_shared_now(&self) -> bool {
        let again = vec![(self.name(), Eye::Again(Again::along()))];
        let _within = Within::new(Some(Look::new(again)));
        self.read_head().is_ok() && self.is_shared.load(SeqCst)
    }

    /// What this look has read, if it is not the first one.
    fn again(&self) -> Option<Arc<Again>> {
        // Mostly nobody has to look again.
        if self.careful.load(SeqCst) == 0 {
            return None;
        }
        if let Some(Eye::Again(again)) = look::at(self.name()) { Some(again) } else { None }
    }

    /// The version of what may stay in memory for later looks: [`Store::version`]. None if this look reads everything
    /// itself, or if the file has changed since it began: what it finds now can be a mix of both versions.
    pub fn lasting(&self) -> Option<u64> {
        let version = self.version();
        match look::at(self.name()) {
            Some(Eye::Again(_)) => None,
            Some(Eye::First(changes)) if changes != version => None,
            _ => Some(version),
        }
    }

    /// Reads bytes that may stay in memory.
    fn read_surely(&self, out: &mut [u8], at: u64) -> Result<()> {
        let source = self.place.source();
        if self.again().is_some() {
            return source.read_at(out, at);
        }
        let read = self.unless_changed(|| source.read_at(out, at));
        // The look finds out as well that the file has changed.
        let is_part = read.is_none() && look::at(self.name()).is_some();
        let again = || {
            if is_part {
                return Ok(());
            }
            let disk = self.disk.as_ref().and_then(|disk| disk.hold());
            read_again(&disk.iter().flat_map(Held::files).collect::<Vec<_>>(), source, out, at)
        };
        read.unwrap_or_else(again)
    }

    /// Whether every read costs a wait at the moment, so that many threads should wait at the same time.
    pub fn is_waiting(&self) -> bool {
        matches!(self.place, Origin::Far(_)) || is_very_slow()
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

    /// Whether the file has so many bytes by now. Another program can have made it longer.
    fn has(&self, end: u64) -> bool {
        if end > self.size()
            && let Some(disk) = self.disk_of_others()
        {
            self.measure(&disk, &self.seen.lock());
        }
        end <= self.size()
    }

    /// Where these bytes are in the source, which has all of them.
    pub fn position(&self, address: u64, bytes: u64) -> Result<u64> {
        if address < FRONT && bytes > 0 && address < self.head().1.front {
            // Whoever changes these elements would destroy the whole file.
            return damaged(format!("{bytes} bytes at {address} would lie where the superblock is"));
        }
        match address.checked_add(bytes) {
            Some(end) if end <= self.len() || self.has(self.base.saturating_add(end)) => Ok(self.base + address),
            _ => damaged(format!("{bytes} bytes at {address} would lie behind the end of the file")),
        }
    }

    /// Reads long bytes of a structure to where they belong.
    pub fn read_into(&self, out: &mut [u8], address: u64) -> Result<()> {
        if self.image.is_some() {
            out.copy_from_slice(&self.bytes(address, out.len() as u64)?);
            return Ok(());
        }
        let start = self.position(address, out.len() as u64)?;
        self.read_elements();
        self.read_surely(out, start)
    }

    /// The bytes of a structure. Nothing is allocated for bytes that the file does not have.
    pub fn bytes(&self, address: u64, len: u64) -> Result<Bytes> {
        self.raw(self.position(address, len)?, len, false)
    }

    /// The same for a part of a structure that has a checksum. Whoever asks for it looks at the checksum later, with the
    /// whole of it.
    pub fn glimpse(&self, address: u64, len: u64) -> Result<Bytes> {
        self.raw(self.position(address, len)?, len, true)
    }

    /// The first bytes of the superblock, or fewer if the file has no more.
    pub fn front(&self, bytes: u64) -> Result<Bytes> {
        self.raw(self.base, bytes.min(self.len()), false)
    }

    /// The same for a place in the source. `are_checked` says whether these bytes have a checksum.
    fn raw(&self, start: u64, len: u64, are_checked: bool) -> Result<Bytes> {
        let bytes = self.raw_there(start, len, are_checked)?;
        match (&self.image, start.checked_sub(self.base)) {
            (Some(image), Some(address)) => Ok(image.patch(address, bytes)),
            _ => Ok(bytes),
        }
    }

    /// What is in this place, which can be out of date if the file has an image of a cache.
    fn raw_there(&self, start: u64, len: u64, are_checked: bool) -> Result<Bytes> {
        if !are_checked {
            self.note_unchecked();
        }
        let again = self.again();
        if let Some(again) = &again {
            let most = BLOCK.min(self.size().saturating_sub(start));
            let read = |out: &mut [u8]| self.read_surely(out, start);
            if let Some(found) = again.latest(start..start + len, most, read) {
                let (block, from) = found?;
                return Ok(Bytes { block, range: from..from + len as usize });
            }
        }
        let blocks = again.as_ref().map(|again| &again.blocks);
        let size = if let Origin::Far(_) = self.place { REMOTE_BLOCK } else { BLOCK };
        let (first, last) = (start / size, (start + len.max(1) - 1) / size);
        if let Origin::Far(file) = &self.place
            && len <= LONG
        {
            self.need(file, first..=last)?;
        }
        // Another program can have cut off the file since somebody asked how long it is.
        let gone = || Error::File(format!("{len} bytes at {} lie behind the end of the file now", start - self.base));
        if first == last {
            let (block, from) = (self.block(first, size, blocks)?, (start % size) as usize);
            let range = from..from + len as usize;
            return if range.end <= block.len() { Ok(Bytes { block, range }) } else { Err(gone()) };
        }
        let mut whole = zeros(len as usize);
        let out = own(&mut whole);
        // Longer ones come at once. Those that somebody looks at again and again stay in memory without the blocks.
        if len > if size == BLOCK { 2 * size } else { 4 * size } {
            self.ask_around(start, len);
            self.read_surely(out, start)?;
        } else {
            for number in first..=last {
                let (block, at) = (self.block(number, size, blocks)?, number * size);
                let (from, to) = (start.max(at), (start + len).min(at + size));
                let part = block.get((from - at) as usize..(to - at) as usize).ok_or_else(gone)?;
                out[(from - start) as usize..(to - start) as usize].copy_from_slice(part);
            }
        }
        Ok(Bytes { range: 0..whole.len(), block: whole })
    }

    /// `again` are the blocks of a look that happens again.
    fn block(&self, number: u64, size: u64, again: Option<&Lock<Blocks>>) -> Result<Arc<[u8]>> {
        let blocks = again.unwrap_or(&self.here.blocks);
        let known = blocks.lock().map.get(&number).cloned();
        let start = number * size;
        let len = size.min(self.size().saturating_sub(start)) as usize;
        // The last one of a file that has grown since then is too short.
        if let Some(block) = known.filter(|block| block.len() >= len) {
            return Ok(block);
        }
        let version = self.changes.load(SeqCst);
        let mut block = zeros(len);
        self.ask_around(start, size);
        self.read_surely(own(&mut block), start)?;
        let mut blocks = blocks.lock();
        let is_right = again.is_some() || self.changes.load(SeqCst) == version;
        let gone = is_right.then(|| blocks.keep(number, block.clone(), size));
        drop(blocks);
        drop(gone);
        Ok(block)
    }

    /// Before a read that somebody may have to wait for. What is needed next is often close, and takes no more time.
    fn ask_around(&self, start: u64, len: u64) {
        if !self.is_near && is_slow() {
            let (before, len) = if is_very_slow() { (BEFORE, AROUND) } else { (0, len) };
            let start = start.saturating_sub(before);
            self.ask(start..start + len);
        }
    }

    /// Asks for the parts of `REMOTE_BLOCK` bytes in which this range is, if nobody has done so before.
    fn ask(&self, range: Range<u64>) {
        let Origin::Near(source) = &self.place else { return };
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
    /// The lengths may be guesses, and an error is one of the server.
    pub fn expect(&self, structures: impl IntoIterator<Item = (u64, u64)>) -> Result<()> {
        let size = match self.place {
            Origin::Near(_) if !is_slow() => return Ok(()),
            Origin::Near(_) => BLOCK,
            Origin::Far(_) => REMOTE_BLOCK,
        };
        let most = (EXPECTED / size) as usize;
        // Many structures can be in one block, and many blocks can be here.
        let find_new = |numbers: &mut Vec<u64>| {
            numbers.sort_unstable();
            numbers.dedup();
            let blocks = self.here.blocks.lock();
            numbers.retain(|number| !blocks.map.contains_key(number));
        };
        let mut numbers = vec![];
        for (address, len) in structures {
            let start = self.base.saturating_add(address);
            let end = start.saturating_add(len).min(self.size());
            if start < end {
                numbers.extend((start / size..end.div_ceil(size)).take(4 * most));
            }
            if numbers.len() >= 4 * most {
                find_new(&mut numbers);
                if numbers.len() >= most {
                    break;
                }
            }
        }
        find_new(&mut numbers);
        numbers.truncate(most);
        if let Origin::Far(file) = &self.place
            && glance::expect(file.name(), &numbers)
        {
            return Ok(());
        }
        // One block comes as fast when somebody reads it.
        if numbers.len() < 2 {
            return Ok(());
        }
        match &self.place {
            Origin::Near(source) => {
                let runs = numbers.chunk_by(|one, next| one + 1 == *next);
                runs.for_each(|run| {
                    source.prepare(run[0] * size..self.size().min((run[run.len() - 1] + 1) * size));
                });
                Ok(())
            }
            Origin::Far(file) => self.fetch(file, numbers).map(drop),
        }
    }

    /// Brings those of these blocks that are not here, or ends a glance.
    fn need(&self, file: &Seen, numbers: impl Iterator<Item = u64>) -> Result<()> {
        let blocks = self.here.blocks.lock();
        let missing: Vec<u64> = numbers.filter(|number| !blocks.map.contains_key(number)).collect();
        drop(blocks);
        if missing.is_empty() {
            return Ok(());
        }
        glance::miss(file.name(), &missing)?;
        self.fetch(file, missing).map(drop)
    }

    /// Asks for these blocks at once, and waits until they are here. Several threads can wait for the same ones. If there are
    /// too many, only the first ones come. The answer is how many bytes that were.
    fn fetch(&self, file: &Seen, mut numbers: Vec<u64>) -> Result<u64> {
        // Many structures are where a file ends. So that comes along with the first ones that are not at its beginning. The
        // last block can be a very short one, and then the one before it comes too.
        if numbers != [0] && !self.here.has_end.swap(true, Relaxed) {
            let count = self.size().div_ceil(REMOTE_BLOCK);
            let first = self.size().saturating_sub(REMOTE_BLOCK / 2) / REMOTE_BLOCK;
            numbers.extend(if count <= FEW { 1 } else { first }..count);
        }
        let mut seen = Set::default();
        numbers.retain(|number| seen.insert(*number));
        numbers.truncate((EXPECTED / REMOTE_BLOCK) as usize);
        numbers.sort_unstable();
        let range = |number: &u64| number * REMOTE_BLOCK..self.size().min((number + 1) * REMOTE_BLOCK);
        let ranges: Vec<Range<u64>> = numbers.iter().map(range).collect();
        for (number, part) in numbers.iter().zip(file.ask(&ranges)?) {
            let block = (*part.wait()?).as_ref().into();
            let gone = self.here.blocks.lock().keep(*number, block, REMOTE_BLOCK);
            drop(gone);
        }
        Ok(numbers.len() as u64 * REMOTE_BLOCK)
    }

    /// Brings ranges of a file that is far away with one question, for somebody who then reads each of them. They stay until
    /// the next call.
    pub fn bring(&self, mut ranges: Vec<Range<u64>>) -> Result<()> {
        let Origin::Far(file) = &self.place else { return Ok(()) };
        ranges.sort_unstable_by_key(|range| range.start);
        let mut bytes = 0;
        ranges.retain(|range| {
            // Some have come together with structures.
            let is_wanted = !file.is_known(range);
            bytes += if is_wanted { range.end - range.start } else { 0 };
            is_wanted && bytes <= BROUGHT
        });
        let parts = if ranges.len() > 1 { Coming::new(file, ranges)?.wait()?.parts } else { vec![] };
        let old = std::mem::replace(&mut *self.here.parts.lock(), Arc::new(parts));
        drop(old);
        Ok(())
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
            let mut bytes = self.glimpse(address, len)?;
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
        // Blocks are enough for a file that changes all the time.
        if self.can_change() {
            return read();
        }
        let key = (address, len, kind);
        let again = self.again();
        let are_checked = matches!(kind, Kind::Checked(_));
        let structures = again.as_ref().map_or(&self.structures, |again| again.structures(are_checked));
        let known = structures.lock().map.get(&key).cloned();
        if let Some(bytes) = known {
            return Ok(bytes);
        }
        let version = self.changes.load(SeqCst);
        let bytes = read()?;
        let mut structures = structures.lock();
        let is_right = again.is_some() || self.changes.load(SeqCst) == version;
        let gone = is_right.then(|| structures.keep(key, bytes.clone(), len));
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DType, Data, File, Options, Packing, Writer};

    /// Between the question how long the file is and the read itself, another program can cut it off.
    #[test]
    fn a_file_that_gets_shorter_during_a_read() {
        let path = std::env::temp_dir().join(format!("torchhdf5-store-{}.h5", std::process::id()));
        let mut file = Writer::create(&path, true, None).unwrap();
        file.write("numbers", Data::Numbers(DType::UInt8, &[7; 5000]), &[5000], &Packing::default()).unwrap();
        file.finish().unwrap();
        let file = File::open(&path, Options::default()).unwrap();
        let store = &file.store;
        let whole = store.size();
        for (start, len) in [(0, 8), (100, 4096), (whole - 9, 9), (whole - 5000, 5000)] {
            assert_eq!(store.raw(start, len, false).unwrap().len() as u64, len);
            for size in [0, 5, start + len - 1] {
                store.here.blocks.lock().map.clear();
                store.size.store(size, SeqCst);
                assert!(store.raw(start, len, false).is_err(), "{len} bytes at {start} of {size}");
            }
            store.size.store(whole, SeqCst);
        }
        std::fs::remove_file(&path).unwrap();
    }

    /// Whoever follows a file spends little time on the question whether somebody writes to it at this moment.
    #[test]
    fn a_look_does_not_wait_each_time() {
        let path = std::env::temp_dir().join(format!("torchhdf5-store-waits-{}.h5", std::process::id()));
        Writer::create(&path, true, None).unwrap().finish().unwrap();
        let file = File::open(&path, Options::default()).unwrap();
        let store = &file.store;
        let waited = |took, ago| {
            *store.waited.lock() = Instant::now().checked_sub(Duration::from_millis(ago)).map(|end| (end, took));
            store.may_wait()
        };
        let (short, long) = (Duration::from_millis(100), Duration::from_secs(10));
        assert!(waited(short, 0), "nobody else reads this file meanwhile, so it soon comes to an end");
        store.is_shared.store(true, SeqCst);
        assert!(!waited(short, 0) && waited(short, 1000));
        assert!(!waited(long, 0) && waited(long, 1100), "the program may have gone meanwhile");
        *store.waited.lock() = None;
        assert!(store.may_wait());
        std::fs::remove_file(&path).unwrap();
    }
}
