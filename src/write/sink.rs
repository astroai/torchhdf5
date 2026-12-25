//! A file that nobody sees before it is complete.

use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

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
    is_done: bool,
}

impl Sink {
    pub fn create(path: &Path, replace: bool) -> Result<Self> {
        static NUMBER: AtomicU64 = AtomicU64::new(0);
        let Some(name) = path.file_name() else {
            return Err(Error::Argument(format!("{} is no name for a file", path.display())));
        };
        let number = NUMBER.fetch_add(1, Ordering::Relaxed);
        let part = path.with_file_name(format!(".{}.{}-{number}.part", name.to_string_lossy(), std::process::id()));
        let file = OpenOptions::new().write(true).create_new(true).open(&part);
        let file = file.map_err(|error| Error::io(path, &error))?;
        let sink = Self { file, path: path.into(), part, replace, end: 0, is_done: false };
        sink.check()?;
        Ok(sink)
    }

    fn check(&self) -> Result<()> {
        if self.path.is_dir() {
            return Err(Error::Argument(format!("{} is a folder", self.path.display())));
        }
        if !self.replace && self.path.exists() {
            return Err(Error::File(format!("{} exists already", self.path.display())));
        }
        Ok(())
    }

    /// Room for so many bytes, at a multiple of 8.
    pub fn room(&mut self, bytes: u64) -> u64 {
        self.aligned(bytes, 8)
    }

    pub fn aligned(&mut self, bytes: u64, unit: u64) -> u64 {
        let start = self.end.next_multiple_of(unit);
        self.end = start + bytes;
        start
    }

    pub fn write_at(&mut self, bytes: &[u8], at: u64) -> Result<()> {
        let file = &mut self.file;
        let done = file.seek(SeekFrom::Start(at)).and_then(|_| file.write_all(bytes));
        done.map_err(|error| Error::io(&self.path, &error))
    }

    /// Writes a structure at the end, and says where it is.
    pub fn add(&mut self, bytes: &[u8]) -> Result<u64> {
        let start = self.room(bytes.len() as u64);
        self.write_at(bytes, start)?;
        Ok(start)
    }

    /// The length of the file.
    pub fn len(&self) -> u64 {
        self.end
    }

    /// Gives the file its name.
    pub fn finish(mut self) -> Result<()> {
        self.check()?;
        let done = self.file.set_len(self.end).and_then(|()| fs::rename(&self.part, &self.path));
        done.map_err(|error| Error::io(&self.path, &error))?;
        self.is_done = true;
        Ok(())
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
