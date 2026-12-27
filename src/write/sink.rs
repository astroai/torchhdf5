//! A file that nobody sees before it is complete.

use std::fs::{self, OpenOptions};
use std::io::{self, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use bolide_base::{direct, pool};

use super::out::{Out, Piece, keep};
use crate::error::{Error, Result};

/// Bytes on their way to a file. It has another name until [`Sink::finish`], and goes away without it.
pub struct Sink {
    file: fs::File,
    path: PathBuf,
    /// Its name until then.
    part: PathBuf,
    replace: bool,
    /// Where the next structure can begin.
    end: u64,
    piece: Option<Piece>,
    /// Something went wrong in the middle of a dataset, so the file must not get its name.
    pub is_broken: bool,
    is_done: bool,
}

impl Sink {
    pub fn create(path: &Path, replace: bool) -> Result<Self> {
        static NUMBER: AtomicU64 = AtomicU64::new(0);
        // A link stays, and leads to the new file.
        let real = if replace { fs::canonicalize(path).ok() } else { None };
        let path = real.as_deref().unwrap_or(path);
        let Some(name) = path.file_name() else {
            return Err(Error::Argument(format!("{} is no name for a file", path.display())));
        };
        let number = NUMBER.fetch_add(1, Ordering::Relaxed);
        let part = path.with_file_name(format!(".{}.{}-{number}.part", name.to_string_lossy(), std::process::id()));
        let file = OpenOptions::new().write(true).create_new(true).open(&part);
        let file = file.map_err(|error| Error::io(path, &error))?;
        let sink =
            Self { file, path: path.into(), part, replace, end: 0, piece: None, is_broken: false, is_done: false };
        sink.check()?;
        Ok(sink)
    }

    /// Whether it can get its name.
    pub fn check(&self) -> Result<()> {
        if self.is_broken {
            return Err(Error::File(format!("{} is not complete, because of an earlier error", self.path.display())));
        }
        if self.path.is_dir() {
            return Err(Error::Argument(format!("{} is a folder", self.path.display())));
        }
        if !self.replace && self.path.exists() {
            return Err(Error::File(format!("{} exists already", self.path.display())));
        }
        Ok(())
    }

    /// The length of the file.
    pub fn len(&self) -> u64 {
        self.end
    }

    /// Gives the file its name.
    pub fn finish(mut self) -> Result<()> {
        self.check()?;
        self.rename().map_err(|error| Error::io(&self.path, &error))?;
        self.is_done = true;
        Ok(())
    }

    fn rename(&self) -> io::Result<()> {
        self.file.set_len(self.end)?;
        if self.replace {
            if self.path.exists() {
                // The old file must not go before the new one is safe on the disk.
                self.file.sync_all()?;
            }
            return fs::rename(&self.part, &self.path);
        }
        // Unlike a new name, a second name never takes the place of a file that somebody has made meanwhile.
        match fs::hard_link(&self.part, &self.path) {
            Ok(()) => fs::remove_file(&self.part),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Err(error),
            // Some disks know no second names.
            Err(_) => fs::rename(&self.part, &self.path),
        }
    }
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

impl Drop for Sink {
    fn drop(&mut self) {
        if !self.is_done {
            // If this fails, a file with a strange name stays, and there is nobody to tell.
            let _ = fs::remove_file(&self.part);
        }
    }
}
