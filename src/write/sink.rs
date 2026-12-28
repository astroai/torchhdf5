//! A file that nobody sees before it is complete.

use std::fs::File;
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use bolide_base::publish::Draft;
use bolide_base::{direct, pool};

use super::out::{Out, Piece, keep};
use crate::error::{Error, Result};

/// Bytes on their way to a file. It has another name until [`Sink::finish`], and goes away without it.
pub struct Sink {
    file: File,
    draft: Draft,
    path: PathBuf,
    replace: bool,
    /// Where the next structure can begin.
    end: u64,
    piece: Option<Piece>,
    /// Something went wrong in the middle of a dataset, so the file must not get its name.
    pub is_broken: bool,
}

impl Sink {
    /// A file that it replaces keeps its owner and who may read it, and a link stays and leads to the new file.
    pub fn create(path: &Path, replace: bool) -> Result<Self> {
        let path = path.canonicalize().ok().filter(|_| replace).unwrap_or_else(|| path.into());
        if path.file_name().is_none() {
            return Err(Error::Argument(format!("{} is no name for a file", path.display())));
        }
        check(&path, replace)?;
        let (draft, file) = Draft::new(&path, replace, ".part").map_err(|error| Error::io(&path, &error))?;
        Ok(Self { file, draft, path, replace, end: 0, piece: None, is_broken: false })
    }

    /// Whether it can get its name.
    pub fn check(&self) -> Result<()> {
        if self.is_broken {
            return Err(Error::File(format!("{} is not complete, because of an earlier error", self.path.display())));
        }
        check(&self.path, self.replace)
    }

    /// The length of the file.
    pub fn len(&self) -> u64 {
        self.end
    }

    /// Gives the file its name.
    pub fn finish(self) -> Result<()> {
        self.check()?;
        let Self { file, draft, path, replace, end, .. } = self;
        // The old file must not go before the new one is safe on the disk.
        let lasts = replace && path.exists();
        let done = file.set_len(end).and_then(|()| draft.publish(file, lasts));
        done.map_err(|error| match error.kind() {
            io::ErrorKind::AlreadyExists => exists(&path),
            _ => Error::io(&path, &error),
        })
    }
}

/// Whether a new file can have this name.
fn check(path: &Path, replace: bool) -> Result<()> {
    if path.is_dir() {
        return Err(Error::Argument(format!("{} is a folder", path.display())));
    }
    if !replace && path.exists() { Err(exists(path)) } else { Ok(()) }
}

fn exists(path: &Path) -> Error {
    Error::File(format!("{} exists already", path.display()))
}

impl Out for Sink {
    fn path(&self) -> Option<&Path> {
        Some(&self.path)
    }

    fn take_piece(&mut self) -> Option<Piece> {
        self.piece.take()
    }

    fn keep_piece(&mut self, piece: Piece) {
        keep(&mut self.piece, piece);
    }

    fn aligned(&mut self, bytes: u64, unit: u64) -> u64 {
        let start = self.end.next_multiple_of(unit);
        self.end = start + bytes;
        start
    }

    fn write_at(&mut self, bytes: &[u8], at: u64) -> Result<()> {
        let file = &mut self.file;
        let done = file.seek(SeekFrom::Start(at)).and_then(|_| file.write_all(bytes));
        self.is_broken |= done.is_err();
        done.map_err(|error| Error::io(&self.path, &error))
    }

    /// Many bytes go past the page cache, if a disk takes them faster that way.
    fn write_long(&mut self, bytes: &[u8], at: u64, threads: Option<usize>) -> Result<()> {
        let threads = threads.unwrap_or_else(pool::available).max(1);
        let done = direct::write_new_bytes(&self.file, at, bytes, threads);
        self.is_broken |= done.is_err();
        done.map_err(|error| Error::io(&self.path, &error))
    }
}
