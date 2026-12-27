//! Heaps, where the format keeps things that have no fixed size: names, long messages, text and lists.

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::Range;
use std::rc::Rc;

use crate::btree2::{All, Tree, bytes_for};
use crate::cursor::{Cursor, is_right};
use crate::error::{Result, damaged};
use crate::filters::Pipeline;
use crate::store::{Bytes, Store};

/// A heap of old groups, which has the names of the links.
pub struct LocalHeap(Bytes);

impl LocalHeap {
    pub fn open(store: &Store, address: u64) -> Result<Self> {
        let head = store.bytes(address, (8 + 2 * store.sizes.length + store.sizes.offset) as u64)?;
        let mut cursor = Cursor::new(&head);
        cursor.signature(b"HEAP")?;
        cursor.skip(4)?;
        let len = cursor.length(store.sizes)?;
        cursor.length(store.sizes)?;
        Ok(Self(store.kept(cursor.place(store.sizes)?, len)?))
    }

    /// The text that starts here, without the zero at its end.
    pub fn text(&self, offset: u64) -> Result<&[u8]> {
        let rest = usize::try_from(offset).ok().and_then(|offset| self.0.get(offset..));
        match rest.and_then(|rest| Some(&rest[..rest.iter().position(|&byte| byte == 0)?])) {
            Some(text) => Ok(text),
            None => damaged("a name is not where it should be"),
        }
    }
}

/// A piece of the heap that the whole file shares. Text and lists of a variable length are in such pieces.
pub struct GlobalHeap {
    bytes: Bytes,
    /// Pairs of an index and where its object is, sorted.
    objects: Vec<(u16, Range<usize>)>,
}

impl GlobalHeap {
    /// Most pieces have so many bytes. Only those with a long object have more.
    pub const USUAL: u64 = 4096;

    pub fn open(store: &Store, address: u64) -> Result<Self> {
        let sizes = store.sizes;
        let head = store.bytes(address, 8 + sizes.length as u64)?;
        let mut cursor = Cursor::new(&head);
        cursor.signature(b"GCOL")?;
        cursor.skip(4)?;
        let len = cursor.length(sizes)?;
        let bytes = store.bytes(address, len)?;
        let mut cursor = Cursor::new(&bytes);
        cursor.skip(head.len())?;
        cursor.align();
        let mut objects = vec![];
        while cursor.left() >= 8 + sizes.length {
            let index = cursor.u16()?;
            cursor.skip(6)?;
            let len = cursor.length(sizes)?;
            if index == 0 {
                break; // the space that is still free
            }
            cursor.align();
            let start = cursor.at();
            cursor.skip(usize::try_from(len).unwrap_or(usize::MAX))?;
            objects.push((index, start..cursor.at()));
            cursor.align();
        }
        objects.sort_by_key(|object| object.0);
        Ok(Self { bytes, objects })
    }

    pub fn get(&self, index: u32) -> Result<&[u8]> {
        let found = self.objects.binary_search_by_key(&index, |object| object.0.into());
        match found {
            Ok(at) => Ok(&self.bytes[self.objects[at].1.clone()]),
            Err(_) => damaged("an object is missing in the heap of the file"),
        }
    }
}

/// The pieces of the shared heap that were read lately. Neighbours in a dataset are neighbours in the heap.
#[derive(Default)]
pub struct GlobalHeaps {
    known: HashMap<u64, Rc<GlobalHeap>>,
    last: Option<(u64, Rc<GlobalHeap>)>,
    bytes: usize,
}

impl GlobalHeaps {
    const KEPT: usize = 32 << 20;
    /// Another read costs less than another copy of so many bytes.
    const LONG: usize = 16 << 10;

    /// Fills `out` with the first bytes of an object.
    pub fn copy(&mut self, store: &Store, address: u64, index: u32, out: &mut [u8]) -> Result<()> {
        if out.len() >= Self::LONG && !store.is_waiting() && !self.known.contains_key(&address) {
            // Mostly a long object is the first one of its piece, and alone there.
            let sizes = store.sizes;
            let head = store.bytes(address, 2 * (8 + sizes.length as u64).next_multiple_of(8))?;
            let mut cursor = Cursor::new(&head);
            cursor.signature(b"GCOL")?;
            cursor.skip(4)?;
            let all = cursor.length(sizes)?;
            cursor.align();
            let first = cursor.u16()?;
            cursor.skip(6)?;
            let len = cursor.length(sizes)?;
            let wanted = out.len() as u64;
            if u32::from(first) == index && len >= wanted && all >= head.len() as u64 + wanted {
                return store.read_into(out, address + head.len() as u64);
            }
        }
        match self.get(store, address)?.get(index)?.get(..out.len()) {
            Some(bytes) => out.copy_from_slice(bytes),
            None => return damaged("a list is longer than its place in the heap"),
        }
        Ok(())
    }

    pub fn get(&mut self, store: &Store, address: u64) -> Result<Rc<GlobalHeap>> {
        if let Some((last, heap)) = &self.last
            && *last == address
        {
            return Ok(heap.clone());
        }
        let heap = match self.known.get(&address) {
            Some(heap) => heap.clone(),
            None => {
                let heap = Rc::new(GlobalHeap::open(store, address)?);
                if self.bytes > Self::KEPT {
                    self.known.clear();
                    self.bytes = 0;
                }
                self.bytes += heap.bytes.len();
                self.known.insert(address, heap.clone());
                heap
            }
        };
        self.last = Some((address, heap.clone()));
        Ok(heap)
    }
}

/// A heap that grows by blocks of doubling size. New groups have their links in one, and objects their attributes.
pub struct FractalHeap<'a> {
    store: &'a Store,
    id: usize,
    pipeline: Option<Pipeline>,
    has_checksums: bool,
    huge: Option<u64>,
    width: u64,
    /// The sizes of the first and of the largest direct block.
    first: u64,
    largest: u64,
    /// How many bytes an offset and a length take in an identifier.
    sizes: (usize, usize),
    root: Option<u64>,
    /// 0 if the root is a direct block.
    root_rows: u32,
    root_packed: (u64, u32),
    blocks: RefCell<HashMap<u64, Rc<Bytes>>>,
}

impl<'a> FractalHeap<'a> {
    pub fn open(store: &'a Store, address: u64) -> Result<Self> {
        let sizes = store.sizes;
        let fixed = 4 + 1 + 2 + 2 + 1 + 4 + 12 * sizes.length + 3 * sizes.offset + 2 + 2 + 2 + 2;
        let filters = Cursor::new(&store.bytes(address, 9)?[7..]).u16()?;
        let packed = if filters > 0 { sizes.length + 4 + usize::from(filters) } else { 0 };
        let head = store.checked(address, (fixed + packed + 4) as u64, Some(b"FRHP"))?;
        let mut cursor = Cursor::new(&head);
        cursor.skip(1)?;
        let id = cursor.u16()?.into();
        cursor.skip(2)?;
        let flags = cursor.u8()?;
        let most = u64::from(cursor.u32()?);
        cursor.length(sizes)?;
        let huge = cursor.address(sizes)?;
        cursor.skip(sizes.length + sizes.offset + 8 * sizes.length)?;
        let width = cursor.u16()?.into();
        let (first, largest) = (cursor.length(sizes)?, cursor.length(sizes)?);
        let bits = cursor.u16()?;
        cursor.skip(2)?;
        let root = cursor.address(sizes)?;
        let root_rows = cursor.u16()?.into();
        let (mut root_packed, mut pipeline) = ((0, 0), None);
        if filters > 0 {
            root_packed = (cursor.length(sizes)?, cursor.u32()?);
            pipeline = Some(Pipeline::parse(cursor.rest())?);
        }
        let is_power = |size: u64| size.is_power_of_two() && size < 1 << 40;
        if !is_power(width) || !is_power(first) || !is_power(largest) || largest < first || bits > 64 || most == 0 {
            return damaged("a heap has impossible sizes");
        }
        let length = (largest.ilog2() as usize).div_ceil(8).min(bytes_for(most));
        Ok(Self {
            store,
            id,
            pipeline,
            has_checksums: flags & 2 != 0,
            huge,
            width,
            first,
            largest,
            sizes: (usize::from(bits).div_ceil(8), length),
            root,
            root_rows,
            root_packed,
            blocks: RefCell::default(),
        })
    }

    /// The bytes of the object with this identifier.
    pub fn get(&self, id: &[u8]) -> Result<Vec<u8>> {
        let mut cursor = Cursor::new(id);
        let head = cursor.u8()?;
        match head >> 4 {
            0 => {
                let (offset, len) = (cursor.uint(self.sizes.0)?, cursor.uint(self.sizes.1)?);
                let (block, start) = self.block_with(offset)?;
                let range =
                    usize::try_from(offset - start).ok().and_then(|from| Some(from..from.checked_add(len as usize)?));
                match range.and_then(|range| block.get(range)) {
                    Some(bytes) => Ok(bytes.to_vec()),
                    None => damaged("an object leaves its heap"),
                }
            }
            1 => self.huge(cursor),
            2 => {
                let low = usize::from(head & 15);
                let len = if self.id > 18 { (low << 8 | usize::from(cursor.u8()?)) + 1 } else { low + 1 };
                Ok(cursor.take(len)?.to_vec())
            }
            _ => damaged("an identifier of a heap is wrong"),
        }
    }

    /// An object that is too large for the blocks.
    fn huge(&self, mut cursor: Cursor<'_>) -> Result<Vec<u8>> {
        let sizes = self.store.sizes;
        let direct = sizes.offset + sizes.length + if self.pipeline.is_some() { 4 + sizes.length } else { 0 };
        let record = if direct < self.id {
            cursor.take(direct)?.to_vec()
        } else {
            let key = cursor.uint((self.id.max(1) - 1).min(8))?;
            let Some(tree) = self.huge else { return damaged("a heap has no index of its large objects") };
            let mut found = None;
            Tree::open(self.store, tree)?.search(&mut All(|record: &[u8]| {
                let mut cursor = Cursor::new(record);
                let about = cursor.take(direct)?;
                if cursor.length(sizes)? == key {
                    found = Some(about.to_vec());
                }
                Ok(())
            }))?;
            match found {
                Some(record) => record,
                None => return damaged("a large object is missing in its heap"),
            }
        };
        let mut cursor = Cursor::new(&record);
        let (address, len) = (cursor.place(sizes)?, cursor.length(sizes)?);
        let bytes = self.store.bytes(address, len)?;
        match &self.pipeline {
            Some(pipeline) => {
                let (mask, len) = (cursor.u32()?, cursor.length(sizes)?);
                pipeline.undo_all(&bytes, mask, len)
            }
            None => Ok(bytes.to_vec()),
        }
    }

    fn size_of_row(&self, row: u32) -> u64 {
        self.first.checked_shl(row.saturating_sub(1)).unwrap_or(u64::MAX)
    }

    /// The direct block that has this offset, and the offset where it starts.
    fn block_with(&self, offset: u64) -> Result<(Rc<Bytes>, u64)> {
        let sizes = self.store.sizes;
        let Some(mut address) = self.root else { return damaged("an object is in a heap without blocks") };
        if self.root_rows == 0 {
            return Ok((self.direct(address, self.first.max(1), self.root_packed)?, 0));
        }
        let direct_rows = self.largest.ilog2() - self.first.ilog2() + 2;
        let packed = if self.pipeline.is_some() { sizes.length + 4 } else { 0 };
        let (mut rows, mut start) = (self.root_rows, 0);
        loop {
            // In the first two rows, blocks have the first size, and then twice the size of the row before.
            let inside = offset - start;
            let first_row = self.width * self.first;
            let row = if inside < first_row { 0 } else { (inside / first_row).ilog2() + 1 };
            let row_start = if row == 0 { 0 } else { first_row << (row - 1) };
            let size = self.size_of_row(row);
            let column = (inside - row_start) / size;
            if row >= rows {
                return damaged("an object leaves its heap");
            }
            let (direct, all) = (u64::from(rows.min(direct_rows)) * self.width, u64::from(rows) * self.width);
            let (entry, offset_bytes) = ((sizes.offset + packed) as u64, self.sizes.0);
            let head = 5 + sizes.offset + offset_bytes;
            let len = head as u64 + direct * entry + (all - direct) * sizes.offset as u64 + 4;
            let block = self.store.checked(address, len, Some(b"FHIB"))?;
            let number = u64::from(row) * self.width + column;
            let at =
                if number < direct { number * entry } else { direct * entry + (number - direct) * sizes.offset as u64 };
            let mut cursor = Cursor::new(&block);
            cursor.skip(head - 4 + at as usize)?;
            address = cursor.place(sizes)?;
            start += row_start + column * size;
            if number < direct {
                let packed = if packed > 0 { (cursor.length(sizes)?, cursor.u32()?) } else { (0, 0) };
                return Ok((self.direct(address, size, packed)?, start));
            }
            // This row has blocks that are tables themselves, and smaller than the table that we come from.
            rows = (size / first_row).max(1).ilog2() + 1;
        }
    }

    fn direct(&self, address: u64, size: u64, (packed, mask): (u64, u32)) -> Result<Rc<Bytes>> {
        if let Some(block) = self.blocks.borrow().get(&address) {
            return Ok(block.clone());
        }
        let block = match &self.pipeline {
            Some(pipeline) => {
                let bytes = self.store.bytes(address, packed)?;
                Bytes::from(pipeline.undo_all(&bytes, mask, size)?)
            }
            None => self.store.bytes(address, size)?,
        };
        Cursor::new(&block).signature(b"FHDB")?;
        if self.has_checksums {
            let at = 5 + self.store.sizes.offset + self.sizes.0;
            let mut bytes = block.to_vec();
            let Some(sum) = bytes.get_mut(at..at + 4) else { return damaged("a block of a heap is too short") };
            let stored = u32::from_le_bytes([sum[0], sum[1], sum[2], sum[3]]);
            sum.fill(0);
            if !is_right(&bytes, stored) {
                return damaged("a checksum is wrong");
            }
        }
        let block = Rc::new(block);
        self.blocks.borrow_mut().insert(address, block.clone());
        Ok(block)
    }
}
