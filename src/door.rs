//! What a file has of the system, and how that goes away when somebody closes the file while others still know of it.
//!
//! Elsewhere, it does not matter that a closed file stays open for the system until nobody knows of it any more. On
//! Windows, others cannot delete or replace it for as long. So there, everybody who needs it asks for it each time.

use std::borrow::Cow;
use std::fs;
use std::sync::Arc;
#[cfg(windows)]
use std::{ops::Range, sync::RwLock};

use bolide_base::Source;
#[cfg(windows)]
use bolide_base::{Error, Version, array::Shared};

/// The file while somebody needs it.
pub type Held<'a> = Cow<'a, Arc<fs::File>>;

#[cfg(not(windows))]
pub struct Door(Arc<fs::File>);

#[cfg(windows)]
pub struct Door(RwLock<Option<Open>>);

#[cfg(windows)]
type Open = (Arc<fs::File>, Arc<dyn Source>);

#[cfg(not(windows))]
impl Door {
    /// The door of a file, and what reads the file until the door is shut.
    pub fn new(file: Arc<fs::File>, source: Arc<dyn Source>) -> (Arc<Self>, Arc<dyn Source>) {
        (Arc::new(Self(file)), source)
    }

    /// The file for the ways to read it that go past the source. Windows has none of them.
    pub fn file(&self) -> Option<&Arc<fs::File>> {
        Some(&self.0)
    }

    /// None if it is shut.
    pub fn hold(&self) -> Option<Held<'_>> {
        Some(Cow::Borrowed(&self.0))
    }

    pub fn shut(&self) {}
}

#[cfg(windows)]
impl Door {
    /// The door of a file, and what reads the file until the door is shut.
    pub fn new(file: Arc<fs::File>, source: Arc<dyn Source>) -> (Arc<Self>, Arc<dyn Source>) {
        let door = Arc::new(Self(RwLock::new(Some((file, source)))));
        (door.clone(), door)
    }

    /// The file for the ways to read it that go past the source. Windows has none of them.
    pub fn file(&self) -> Option<&Arc<fs::File>> {
        None
    }

    /// None if it is shut.
    pub fn hold(&self) -> Option<Held<'_>> {
        Some(Cow::Owned(self.0.read().ok()?.as_ref()?.0.clone()))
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
