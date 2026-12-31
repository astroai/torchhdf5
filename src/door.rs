//! What a file has of the system, and how that goes away when somebody closes the file while others still know of it.
//!
//! Elsewhere, it does not matter that a closed file stays open for the system until nobody knows of it any more. On
//! Windows, others cannot delete or replace it for as long. So there, everybody who needs it asks for it each time.

use std::borrow::Cow;
use std::sync::Arc;
use std::{fs, io};
#[cfg(windows)]
use std::{ops::Range, sync::RwLock};

use bolide_base::steady::{self, version_at_rest};
use bolide_base::system::FileExt;
#[cfg(windows)]
use bolide_base::{Error, array::Shared};
use bolide_base::{Source, Version};

use crate::parts::Many;

/// What has the bytes of a file.
#[derive(Clone)]
pub enum Disk {
    One(Arc<fs::File>),
    Many(Arc<Many>),
}

impl Disk {
    pub fn write_all_at(&self, bytes: &[u8], at: u64) -> io::Result<()> {
        match self {
            Disk::One(file) => file.write_all_at(bytes, at),
            Disk::Many(parts) => parts.write_all_at(bytes, at),
        }
    }

    pub fn set_len(&self, len: u64) -> io::Result<()> {
        match self {
            Disk::One(file) => file.set_len(len),
            Disk::Many(parts) => parts.set_len(len),
        }
    }

    /// After how many bytes another file begins, if there are several.
    pub fn size_of_part(&self) -> Option<u64> {
        if let Disk::Many(parts) = self { parts.size_of_part() } else { None }
    }

    /// Where the first byte of the second part is and how long both are, if this is a split file.
    pub fn halves(&self) -> Option<(u64, [u64; 2])> {
        if let Disk::Many(parts) = self { parts.halves() } else { None }
    }

    fn files(&self) -> Vec<Arc<fs::File>> {
        match self {
            Disk::One(file) => vec![file.clone()],
            Disk::Many(parts) => parts.files(),
        }
    }
}

/// The file while somebody needs it.
pub enum Held<'a> {
    One(Cow<'a, Arc<fs::File>>),
    Many(Vec<Arc<fs::File>>),
}

impl Held<'_> {
    pub fn files(&self) -> Vec<&fs::File> {
        match self {
            Held::One(file) => vec![file],
            Held::Many(files) => files.iter().map(|file| &**file).collect(),
        }
    }

    /// Its version now. If there are several files, it is a number that is another one if any of them has changed.
    pub fn version(&self) -> Option<Version> {
        self.version_by(|file| Version::now(file).ok())
    }

    /// The same once no write is under way, see [`version_at_rest`].
    pub fn version_at_rest(&self) -> Option<Version> {
        self.version_by(version_at_rest)
    }

    fn version_by(&self, of: impl Fn(&fs::File) -> Option<Version>) -> Option<Version> {
        let files = match self {
            Held::One(file) => return of(file),
            Held::Many(files) => files,
        };
        let all = files.iter().map(|file| of(file)).collect::<Option<Vec<_>>>()?;
        let print = steady::print(&all);
        let size = all.iter().map(|version| version.size).sum();
        Some(Version { inode: print, size, ..*all.first()? })
    }

    /// How long it is. None if only the source knows.
    pub fn len(&self) -> Option<u64> {
        match self {
            Held::One(file) => file.metadata().ok().map(|about| about.len()),
            Held::Many(_) => None,
        }
    }
}

#[cfg(not(windows))]
pub struct Door(Disk);

#[cfg(windows)]
pub struct Door(RwLock<Option<(Disk, Arc<dyn Source>)>>);

#[cfg(not(windows))]
impl Door {
    /// The door of a file, and what reads the file until the door is shut.
    pub fn new(disk: Disk, source: Arc<dyn Source>) -> (Arc<Self>, Arc<dyn Source>) {
        (Arc::new(Self(disk)), source)
    }

    /// The file for the ways to read it that go past the source. Windows has none of them, and nor have several files.
    pub fn file(&self) -> Option<&Arc<fs::File>> {
        if let Disk::One(file) = &self.0 { Some(file) } else { None }
    }

    /// None if it is shut.
    pub fn hold(&self) -> Option<Held<'_>> {
        Some(match &self.0 {
            Disk::One(file) => Held::One(Cow::Borrowed(file)),
            several => Held::Many(several.files()),
        })
    }

    pub fn shut(&self) {}
}

#[cfg(windows)]
impl Door {
    /// The door of a file, and what reads the file until the door is shut.
    pub fn new(disk: Disk, source: Arc<dyn Source>) -> (Arc<Self>, Arc<dyn Source>) {
        let door = Arc::new(Self(RwLock::new(Some((disk, source)))));
        (door.clone(), door)
    }

    /// The file for the ways to read it that go past the source. Windows has none of them.
    pub fn file(&self) -> Option<&Arc<fs::File>> {
        None
    }

    /// None if it is shut.
    pub fn hold(&self) -> Option<Held<'_>> {
        Some(match &self.0.read().ok()?.as_ref()?.0 {
            Disk::One(file) => Held::One(Cow::Owned(file.clone())),
            several => Held::Many(several.files()),
        })
    }

    /// Whoever reads bytes at this moment gets all of them. The next ones are an error.
    pub fn shut(&self) {
        let last = self.0.write().ok().and_then(|mut both| both.take());
        drop(last);
    }

    fn source(&self) -> Option<Arc<dyn Source>> {
        Some(self.0.read().ok()?.as_ref()?.1.clone())
    }
}

#[cfg(windows)]
impl Source for Door {
    fn size(&self) -> u64 {
        self.source().map_or(0, |source| source.size())
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> bolide_base::Result<()> {
        self.source().ok_or_else(|| Error::Argument("this file is closed".into()))?.read_at(out, at)
    }

    fn prepare(&self, range: Range<u64>) {
        if let Some(source) = self.source() {
            source.prepare(range);
        }
    }

    fn begin(&self, ranges: &[Range<u64>]) {
        if let Some(source) = self.source() {
            source.begin(ranges);
        }
    }

    fn version(&self) -> Option<Version> {
        self.source()?.version()
    }

    fn is_far(&self) -> bool {
        self.source().is_some_and(|source| source.is_far())
    }

    fn whole(&self) -> Option<Shared> {
        self.source()?.whole()
    }
}
