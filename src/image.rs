//! Structures that are all in one block, and not where they belong.
//!
//! A program can ask the HDF5 library to leave what is in its cache in the file when it closes it, so that the next program
//! needs only one read for it. The library calls this an image of its metadata cache. What is in the places of these
//! structures then can be old, or nothing at all.

use std::hash::{Hash, Hasher};
use std::ops::Range;

use crate::cursor::{Cursor, Sizes};
use crate::error::{Result, damaged, unsupported};
use crate::store::{Bytes, Store, check};

/// A block with more bytes is damaged. The library keeps up to 32 MB.
const MOST: u64 = 1 << 30;

pub struct Image {
    /// Where the block is, and how long it is.
    place: (u64, u64),
    block: Bytes,
    /// Where structures belong, one after the other, and where each begins in the block.
    pieces: Vec<(Range<u64>, usize)>,
}

impl Hash for Image {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.place.hash(state);
        self.block.hash(state);
    }
}

impl Image {
    /// The one that a message in the superblock extension leads to.
    pub fn read(store: &Store, message: &[u8]) -> Result<Image> {
        let mut cursor = Cursor::new(message);
        let version = cursor.u8()?;
        if version != 0 {
            return unsupported(format!("version {version} of an image of a cache is not known yet"));
        }
        let place = (cursor.place(store.sizes)?, cursor.length(store.sizes)?);
        if place.1 > MOST {
            return damaged("an image of a cache is too long");
        }
        let block = store.glimpse(place.0, place.1)?;
        check(&block)?;
        let pieces = pieces(&block, store.sizes)?;
        Ok(Image { place, block, pieces })
    }

    /// Whether the file still has it.
    pub fn is_there(&self, store: &Store) -> Result<bool> {
        Ok(*store.glimpse(self.place.0, self.place.1)? == *self.block)
    }

    /// The bytes from this address on, with the structures that the image has.
    pub fn patch(&self, address: u64, bytes: Bytes) -> Bytes {
        let end = address + bytes.len() as u64;
        let first = self.pieces.partition_point(|(place, _)| place.end <= address);
        let here = self.pieces[first..].iter().take_while(|(place, _)| place.start < end);
        let mut out: Option<Vec<u8>> = None;
        for (place, at) in here {
            let (start, stop) = (place.start.max(address), place.end.min(end));
            let from = at + (start - place.start) as usize;
            let part = &self.block[from..from + (stop - start) as usize];
            if part.len() == bytes.len() {
                let mut whole = self.block.clone();
                whole.skip(from);
                return whole.first(part.len());
            }
            let out = out.get_or_insert_with(|| bytes.to_vec());
            out[(start - address) as usize..(stop - address) as usize].copy_from_slice(part);
        }
        out.map_or(bytes, Bytes::from)
    }
}

fn pieces(block: &[u8], sizes: Sizes) -> Result<Vec<(Range<u64>, usize)>> {
    let mut cursor = Cursor::new(&block[..block.len().saturating_sub(4)]);
    cursor.signature(b"MDCI")?;
    let version = cursor.u8()?;
    if version != 0 {
        return unsupported(format!("version {version} of an image of a cache is not known yet"));
    }
    // Whether it says how large the cache was, and how many bytes come.
    cursor.skip(1)?;
    cursor.length(sizes)?;
    let count = cursor.u32()?;
    let mut pieces = vec![];
    for _ in 0..count {
        // The kind of the structure, what the cache knows about it, how many others depend on it, and on how many it does.
        cursor.skip(8)?;
        let parents = usize::from(cursor.u16()?);
        // How long ago it was used.
        cursor.skip(4)?;
        let (address, len) = (cursor.place(sizes)?, cursor.length(sizes)?);
        cursor.skip(parents * sizes.offset)?;
        let at = cursor.at();
        cursor.skip(usize::try_from(len).unwrap_or(usize::MAX))?;
        let Some(end) = address.checked_add(len) else { return damaged("a structure in an image has no place") };
        pieces.push((address..end, at));
    }
    pieces.sort_unstable_by_key(|(place, _)| place.start);
    if pieces.windows(2).any(|two| two[0].0.end > two[1].0.start) {
        return damaged("two structures in an image have the same place");
    }
    Ok(pieces)
}
