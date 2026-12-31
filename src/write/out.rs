//! Where bytes go: a new file, or one that is there already.

use std::path::Path;

use super::tree::OF_CHUNKS;
use crate::error::Result;

/// A piece of the heap for texts and lists that has room for more. It has the usual length.
pub struct Piece {
    /// Its address.
    pub at: u64,
    /// So many of its bytes are in use.
    pub used: usize,
    /// The number of its last list.
    pub last: u16,
}

pub trait Out {
    /// The path of the file, if it has one.
    fn path(&self) -> Option<&Path> {
        None
    }

    /// Whether others can read the file while it changes. Only newer programs know such files.
    fn is_newer(&self) -> bool {
        false
    }

    /// Half of the most chunks of a node of their index, if that is a tree. Some files have another number than most.
    fn half_of_chunks(&self) -> usize {
        OF_CHUNKS
    }

    /// Whether the file has pages, so that no structure may be on two of them if it is shorter than one.
    fn has_pages(&self) -> bool {
        false
    }

    /// Room for so many bytes at a multiple of `unit`. The answer is where that is.
    fn aligned(&mut self, bytes: u64, unit: u64) -> u64;

    /// The same for the elements of a dataset, which some files keep apart from everything else.
    fn for_numbers(&mut self, bytes: u64, unit: u64) -> u64 {
        self.aligned(bytes, unit)
    }

    fn write_at(&mut self, bytes: &[u8], at: u64) -> Result<()>;

    /// The same for the numbers of a dataset, which can be many.
    fn write_long(&mut self, bytes: &[u8], at: u64, threads: Option<usize>) -> Result<()>;

    /// The piece of the heap for the next lists, if there is one.
    fn take_piece(&mut self) -> Option<Piece> {
        None
    }

    /// Keeps a piece for the next lists.
    fn keep_piece(&mut self, _: Piece) {}

    /// Writes a structure where there is room, and says where it is.
    fn add(&mut self, bytes: &[u8]) -> Result<u64> {
        let start = self.aligned(bytes.len() as u64, 8);
        self.write_at(bytes, start)?;
        Ok(start)
    }
}

/// Of two pieces of the heap, the one with more room stays.
pub fn keep(known: &mut Option<Piece>, piece: Piece) {
    if known.as_ref().is_none_or(|known| known.used > piece.used) {
        *known = Some(piece);
    }
}
