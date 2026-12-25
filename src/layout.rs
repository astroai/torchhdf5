//! Where the elements of a dataset are in the file.

use crate::cursor::{Cursor, Sizes};
use crate::error::{Result, damaged, unsupported};
use crate::space::Space;

#[derive(Clone, Debug)]
pub enum Layout {
    /// In the header of the dataset.
    Compact(Vec<u8>),
    /// In one piece. If nobody has written anything yet, there is no address.
    Contiguous(Option<u64>),
    Chunked(Chunks),
    /// In other datasets. An object in the heap of the file says which.
    Virtual(Option<(u64, u32)>),
}

/// Pieces of the same shape, which the file has in any order, or not at all.
#[derive(Clone, Debug)]
pub struct Chunks {
    pub shape: Vec<u64>,
    /// How many chunks fit along each axis when the dataset is as long as it can get.
    pub most: Vec<Option<u64>>,
    /// Chunks that are not full because the dataset ends in them are written without filters.
    pub is_edge_plain: bool,
    pub index: Index,
}

/// How to find a chunk.
#[derive(Clone, Copy, Debug)]
pub enum Index {
    /// Nobody has written a chunk yet.
    Nothing,
    /// There is one chunk. With filters, these are its size and the filters that were left out.
    Single(u64, Option<(u64, u32)>),
    /// All chunks are there, one after the other.
    Implicit(u64),
    FixedArray(u64),
    ExtensibleArray(u64),
    /// A B-tree of version 1.
    OldTree(u64),
    /// A B-tree of version 2.
    NewTree(u64),
}

impl Layout {
    pub fn parse(message: &[u8], sizes: Sizes, space: &Space, element: u64) -> Result<Self> {
        let mut cursor = Cursor::new(message);
        let version = cursor.u8()?;
        match version {
            1 | 2 => {
                let (lengths, class) = (usize::from(cursor.u8()?), cursor.u8()?);
                cursor.skip(5)?;
                let address = if class == 0 { None } else { cursor.address(sizes)? };
                let mut shape = (0..lengths).map(|_| cursor.uint(4)).collect::<Result<Vec<_>>>()?;
                match class {
                    0 => {
                        let len = cursor.u32()? as usize;
                        Ok(Layout::Compact(cursor.take(len)?.to_vec()))
                    }
                    1 => Ok(Layout::Contiguous(address)),
                    2 => {
                        // Here the size of an element is not one of the lengths, but the last one.
                        if lengths == space.shape.len() {
                            shape.push(cursor.uint(4)?);
                        }
                        Chunks::layout(shape, space, element, false, address.map_or(Index::Nothing, Index::OldTree))
                    }
                    _ => damaged(format!("a dataset has the unknown layout {class}")),
                }
            }
            3..=5 => match cursor.u8()? {
                0 => {
                    let len = cursor.u16()?;
                    Ok(Layout::Compact(cursor.take(len.into())?.to_vec()))
                }
                1 => Ok(Layout::Contiguous(cursor.address(sizes)?)),
                2 if version == 3 => {
                    let lengths = cursor.u8()?;
                    let address = cursor.address(sizes)?;
                    let shape = (0..lengths).map(|_| cursor.uint(4)).collect::<Result<Vec<_>>>()?;
                    Chunks::layout(shape, space, element, false, address.map_or(Index::Nothing, Index::OldTree))
                }
                2 => {
                    let (flags, lengths, bytes) = (cursor.u8()?, cursor.u8()?, usize::from(cursor.u8()?));
                    if !(1..=8).contains(&bytes) {
                        return damaged("the shape of chunks has an impossible size");
                    }
                    let shape = (0..lengths).map(|_| cursor.uint(bytes)).collect::<Result<Vec<_>>>()?;
                    let kind = cursor.u8()?;
                    let mut packed = None;
                    match kind {
                        1 if flags & 2 != 0 => packed = Some((cursor.length(sizes)?, cursor.u32()?)),
                        1 | 2 => {}
                        3 => cursor.skip(1)?,
                        4 => cursor.skip(5)?,
                        5 => cursor.skip(6)?,
                        _ => return unsupported(format!("chunks with an index of the kind {kind} are not known yet")),
                    }
                    let index = match (cursor.address(sizes)?, kind) {
                        (None, _) => Index::Nothing,
                        (Some(address), 1) => Index::Single(address, packed),
                        (Some(address), 2) => Index::Implicit(address),
                        (Some(address), 3) => Index::FixedArray(address),
                        (Some(address), 4) => Index::ExtensibleArray(address),
                        (Some(address), _) => Index::NewTree(address),
                    };
                    Chunks::layout(shape, space, element, flags & 1 != 0, index)
                }
                3 => {
                    let address = cursor.address(sizes)?;
                    let index = cursor.u32()?;
                    Ok(Layout::Virtual(address.map(|address| (address, index))))
                }
                class => damaged(format!("a dataset has the unknown layout {class}")),
            },
            _ => unsupported(format!("version {version} of layouts is not known yet")),
        }
    }
}

impl Chunks {
    /// `shape` ends with the size of an element.
    fn layout(mut shape: Vec<u64>, space: &Space, element: u64, is_edge_plain: bool, index: Index) -> Result<Layout> {
        let size = shape.pop();
        if shape.len() != space.shape.len() || shape.is_empty() || shape.contains(&0) || size != Some(element) {
            return damaged("the shape of the chunks does not fit the dataset");
        }
        let bytes = shape.iter().try_fold(element, |all, &length| all.checked_mul(length));
        if bytes.is_none_or(|bytes| bytes > 1 << 40) {
            return damaged("a chunk is impossibly large");
        }
        let most = space.most.iter().zip(&shape).map(|(most, &chunk)| most.map(|most| most.div_ceil(chunk))).collect();
        Ok(Layout::Chunked(Chunks { shape, most, is_edge_plain, index }))
    }
}
