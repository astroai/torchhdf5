//! Heaps, where the format keeps things that have no fixed size: names, long messages, text and lists.

use std::cell::{OnceCell, RefCell};
use std::ops::Range;
use std::rc::Rc;

use crate::btree2::{All, Tree, bytes_for};
use crate::cursor::{Cursor, Sizes, is_right};
use crate::error::{Result, damaged};
use crate::filters::Pipeline;
use crate::hash::Map;
use crate::store::{Bytes, Store};

/// A heap of old groups, which has the names of the links.
pub struct LocalHeap<'a> {
    store: &'a Store,
    start: u64,
    len: u64,
    /// All of it, unless it is long and changes all the time. Then a search only reads the names that it meets.
    whole: Option<Bytes>,
}

/// So many bytes are read to find the end of a name. If they are too few, twice as many are read, and so on.
const NAME: u64 = 64;

impl<'a> LocalHeap<'a> {
    pub fn open(store: &'a Store, address: u64) -> Result<Self> {
        let head = store.bytes(address, (8 + 2 * store.sizes.length + store.sizes.offset) as u64)?;
        let mut cursor = Cursor::new(&head);
        cursor.signature(b"HEAP")?;
        cursor.skip(4)?;
        let len = cursor.length(store.sizes)?;
        cursor.length(store.sizes)?;
        let mut heap = Self { store, start: cursor.place(store.sizes)?, len, whole: None };
        if store.can_change() {
            store.position(heap.start, len)?;
        } else {
            heap.read_all()?;
        }
        Ok(heap)
    }

    /// Reads everything, for somebody who wants all names.
    pub fn read_all(&mut self) -> Result<()> {
        if self.whole.is_none() {
            self.whole = Some(self.store.kept(self.start, self.len)?);
        }
        Ok(())
    }

    /// The text that starts here, without the zero at its end.
    pub fn text(&self, offset: u64) -> Result<Bytes> {
        let end = |bytes: &[u8]| bytes.iter().position(|&byte| byte == 0);
        if let Some(whole) = &self.whole {
            let mut rest = whole.clone();
            rest.skip(usize::try_from(offset).unwrap_or(usize::MAX));
            return match end(&rest) {
                Some(end) => Ok(rest.first(end)),
                None => damaged("a name is not where it should be"),
            };
        }
        let rest = self.len.saturating_sub(offset);
        let mut len = NAME;
        loop {
            let bytes = self.store.bytes(self.start + offset.min(self.len), len.min(rest))?;
            match end(&bytes) {
                Some(end) => return Ok(bytes.first(end)),
                None if len < rest => len *= 2,
                None => return damaged("a name is not where it should be"),
            }
        }
    }
}

/// The objects in a piece of a shared heap: pairs of an index and where the bytes of the object are, sorted.
type Objects = Vec<(u16, Range<usize>)>;

/// A piece of the heap that the whole file shares. Text and lists of a variable length are in such pieces.
pub struct GlobalHeap {
    bytes: Bytes,
    objects: Objects,
}

impl GlobalHeap {
    /// Most pieces have so many bytes. Only those with a long object have more.
    pub const USUAL: u64 = 4096;

    pub fn open(store: &Store, address: u64) -> Result<Self> {
        let sizes = store.sizes;
        let head = store.bytes(address, Self::head(sizes))?;
        let bytes = store.bytes(address, Self::len(&head, sizes)?)?;
        let mut objects = vec![];
        Self::list(&bytes, sizes, &mut objects)?;
        Ok(Self { bytes, objects })
    }

    /// The bytes that say how long a piece is.
    fn head(sizes: Sizes) -> u64 {
        8 + sizes.length as u64
    }

    fn len(head: &[u8], sizes: Sizes) -> Result<u64> {
        let mut cursor = Cursor::new(head);
        cursor.signature(b"GCOL")?;
        cursor.skip(4)?;
        cursor.length(sizes)
    }

    /// Finds the objects in the bytes of a piece.
    fn list(bytes: &[u8], sizes: Sizes, objects: &mut Objects) -> Result<()> {
        objects.clear();
        let mut cursor = Cursor::new(bytes);
        cursor.skip(Self::head(sizes) as usize)?;
        cursor.align();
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
        if !objects.is_sorted_by_key(|object| object.0) {
            objects.sort_by_key(|object| object.0);
        }
        Ok(())
    }

    fn find<'a>(bytes: &'a [u8], objects: &Objects, index: u32) -> Result<&'a [u8]> {
        match objects.binary_search_by_key(&index, |object| object.0.into()) {
            Ok(at) => Ok(&bytes[objects[at].1.clone()]),
            Err(_) => damaged("an object is missing in the heap of the file"),
        }
    }

    pub fn get(&self, index: u32) -> Result<&[u8]> {
        Self::find(&self.bytes, &self.objects, index)
    }
}

/// The pieces of the shared heap that were read lately. Neighbours in a dataset are neighbours in the heap.
#[derive(Default)]
pub struct GlobalHeaps {
    known: Map<u64, Rc<GlobalHeap>>,
    last: Option<(u64, Rc<GlobalHeap>)>,
    bytes: usize,
    row: InARow,
}

/// A long part of a file whose pieces of the shared heap somebody needs one after the other. To read all of it at once and
/// look for each object there takes a fraction of the time.
#[derive(Default)]
struct InARow {
    /// Where the last piece ends, no matter how somebody has read it.
    end: u64,
    /// The address of the first byte.
    start: u64,
    bytes: Vec<u8>,
    /// The address of the piece that somebody looks at now, and where it is in these bytes.
    piece: Option<(u64, Range<usize>)>,
    objects: Objects,
}

impl InARow {
    /// So many bytes are read at once, at first and later. That still finds room in the caches of a processor.
    const FIRST: usize = 64 << 10;
    const MOST: usize = 512 << 10;
    /// Pieces are close to each other if there are fewer bytes between them.
    const GAP: u64 = 16 << 10;

    fn is_next(&self, address: u64) -> bool {
        self.end > 0 && address.checked_sub(self.end).is_some_and(|gap| gap <= Self::GAP)
    }

    /// Bytes of the file, if they are here.
    fn place(&self, address: u64, len: u64) -> Option<Range<usize>> {
        let start = usize::try_from(address.checked_sub(self.start)?).ok()?;
        let end = start.checked_add(usize::try_from(len).ok()?)?;
        (end <= self.bytes.len()).then_some(start..end)
    }

    /// Finds the piece with this address, and reads the next part of the file if it begins there. The answer is false if it
    /// is somewhere else, or too long.
    fn show(&mut self, store: &Store, address: u64) -> Result<bool> {
        if self.piece.as_ref().is_some_and(|piece| piece.0 == address) {
            return Ok(true);
        }
        let sizes = store.sizes;
        let head = GlobalHeap::head(sizes);
        let find = |row: &Self| -> Result<Option<Range<usize>>> {
            let Some(place) = row.place(address, head) else { return Ok(None) };
            Ok(row.place(address, GlobalHeap::len(&row.bytes[place], sizes)?))
        };
        let mut piece = find(self)?;
        if piece.is_none() && self.is_next(address) && !store.is_waiting() {
            let size = (2 * self.bytes.len()).clamp(Self::FIRST, Self::MOST) as u64;
            let size = size.min(store.len().saturating_sub(address)) as usize;
            self.piece = None;
            self.start = address;
            self.bytes.resize(size, 0);
            store.read_into(&mut self.bytes, address)?;
            piece = find(self)?;
        }
        let Some(piece) = piece else { return Ok(false) };
        GlobalHeap::list(&self.bytes[piece.clone()], sizes, &mut self.objects)?;
        self.end = address + piece.len() as u64;
        self.piece = Some((address, piece));
        Ok(true)
    }
}

impl GlobalHeaps {
    const KEPT: usize = 32 << 20;
    /// Another read costs less than another copy of so many bytes.
    const LONG: usize = 16 << 10;
    const LONG_IN_A_ROW: usize = 64 << 10;

    /// Fills `out` with the first bytes of an object.
    pub fn copy(&mut self, store: &Store, address: u64, index: u32, out: &mut [u8]) -> Result<()> {
        let long = if self.row.is_next(address) { Self::LONG_IN_A_ROW } else { Self::LONG };
        if out.len() >= long && !store.is_waiting() && !self.known.contains_key(&address) {
            // Mostly a long object is the first one of its piece, and alone there.
            let sizes = store.sizes;
            let head = store.bytes(address, 2 * (8 + sizes.length as u64).next_multiple_of(8))?;
            let all = GlobalHeap::len(&head, sizes)?;
            let mut cursor = Cursor::new(&head);
            cursor.skip(GlobalHeap::head(sizes) as usize)?;
            cursor.align();
            let first = cursor.u16()?;
            cursor.skip(6)?;
            let len = cursor.length(sizes)?;
            let wanted = out.len() as u64;
            if u32::from(first) == index && len >= wanted && all >= head.len() as u64 + wanted {
                self.row.end = address.saturating_add(all);
                return store.read_into(out, address + head.len() as u64);
            }
        }
        match self.object(store, address, index)?.get(..out.len()) {
            Some(bytes) => out.copy_from_slice(bytes),
            None => return damaged("a list is longer than its place in the heap"),
        }
        Ok(())
    }

    /// The bytes of an object.
    pub fn object(&mut self, store: &Store, address: u64, index: u32) -> Result<&[u8]> {
        if self.row.show(store, address)?
            && let Some((_, piece)) = &self.row.piece
        {
            return GlobalHeap::find(&self.row.bytes[piece.clone()], &self.row.objects, index);
        }
        self.get(store, address)?;
        let Some((_, heap)) = &self.last else { return damaged("a heap is missing") };
        heap.get(index)
    }

    fn get(&mut self, store: &Store, address: u64) -> Result<()> {
        if self.last.as_ref().is_some_and(|last| last.0 == address) {
            return Ok(());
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
        self.row.end = address.saturating_add(heap.bytes.len() as u64);
        self.last = Some((address, heap));
        Ok(())
    }
}

/// A block with objects.
struct Block {
    address: u64,
    /// The offset in the heap where it begins.
    start: u64,
    size: u64,
    /// Bytes in the file and a mask, if it went through filters.
    packed: (u64, u32),
}

/// A heap that grows by blocks of doubling size. New groups have their links in one, and objects their attributes.
pub struct FractalHeap<'a> {
    store: &'a Store,
    /// Where it begins, and the bytes of its first part.
    place: (u64, u64),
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
    blocks: RefCell<Map<u64, Rc<Bytes>>>,
    /// The records about large objects, by their numbers.
    large: OnceCell<Map<u64, Vec<u8>>>,
}

impl<'a> FractalHeap<'a> {
    pub fn open(store: &'a Store, address: u64) -> Result<Self> {
        let sizes = store.sizes;
        let fixed = 4 + 1 + 2 + 2 + 1 + 4 + 12 * sizes.length + 3 * sizes.offset + 2 + 2 + 2 + 2;
        let filters = Cursor::new(&store.bytes(address, 9)?[7..]).u16()?;
        let packed = if filters > 0 { sizes.length + 4 + usize::from(filters) } else { 0 };
        let place = (address, (fixed + packed + 4) as u64);
        let head = store.checked(address, place.1, Some(b"FRHP"))?;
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
            place,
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
            large: OnceCell::new(),
        })
    }

    /// The bytes of the object with this identifier.
    pub fn get(&self, id: &[u8]) -> Result<Vec<u8>> {
        let mut cursor = Cursor::new(id);
        let head = cursor.u8()?;
        match head >> 4 {
            0 => {
                let (offset, len) = (cursor.uint(self.sizes.0)?, cursor.uint(self.sizes.1)?);
                let Block { address, start, size, packed } = self.block_with(offset)?;
                let from = offset - start;
                if from.checked_add(len).is_none_or(|end| end > size) {
                    return damaged("an object leaves its heap");
                }
                if self.pipeline.is_none() && !self.has_checksums {
                    // The rest of the block does not matter, which can have some megabytes.
                    return Ok(self.store.bytes(address + from, len)?.to_vec());
                }
                match self.direct(address, size, packed)?.get(from as usize..(from + len) as usize) {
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
    fn huge(&self, cursor: Cursor<'_>) -> Result<Vec<u8>> {
        let sizes = self.store.sizes;
        let record = self.record_of(cursor)?;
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

    /// Bytes of what the heap says about a large object.
    fn about_large(&self) -> usize {
        let sizes = self.store.sizes;
        sizes.offset + sizes.length + if self.pipeline.is_some() { 4 + sizes.length } else { 0 }
    }

    /// What the heap says about a large object, whose identifier goes on here.
    fn record_of(&self, mut cursor: Cursor<'_>) -> Result<Vec<u8>> {
        let direct = self.about_large();
        if direct < self.id {
            return Ok(cursor.take(direct)?.to_vec());
        }
        let key = cursor.uint((self.id.max(1) - 1).min(8))?;
        if self.large.get().is_none() {
            let Some(tree) = self.huge else { return damaged("a heap has no index of its large objects") };
            let mut found = Map::default();
            Tree::open(self.store, tree)?.search(&mut All(|record: &[u8]| {
                let mut cursor = Cursor::new(record);
                let about = cursor.take(direct)?;
                found.insert(cursor.length(self.store.sizes)?, about.to_vec());
                Ok(())
            }))?;
            _ = self.large.set(found);
        }
        match self.large.get().and_then(|large| large.get(&key)) {
            Some(record) => Ok(record.clone()),
            None => damaged("a large object is missing in its heap"),
        }
    }

    /// Where the bytes of the object with this identifier are, if they are a piece of the file on its own.
    pub fn place_of(&self, id: &[u8]) -> Result<Option<u64>> {
        let mut cursor = Cursor::new(id);
        if cursor.u8()? >> 4 != 1 || self.pipeline.is_some() {
            return Ok(None);
        }
        Cursor::new(&self.record_of(cursor)?).address(self.store.sizes)
    }

    /// Where the heap is in the file, without its blocks and its large objects.
    pub fn places(&self) -> Result<Vec<(u64, u64)>> {
        let mut places = self.huge.map_or(Ok(vec![]), |tree| Tree::open(self.store, tree)?.places())?;
        places.push(self.place);
        Ok(places)
    }

    fn size_of_row(&self, row: u32) -> u64 {
        self.first.checked_shl(row.saturating_sub(1)).unwrap_or(u64::MAX)
    }

    /// The block that has this offset.
    fn block_with(&self, offset: u64) -> Result<Block> {
        let sizes = self.store.sizes;
        let Some(mut address) = self.root else { return damaged("an object is in a heap without blocks") };
        if self.root_rows == 0 {
            return Ok(Block { address, start: 0, size: self.first, packed: self.root_packed });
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
                return Ok(Block { address, start, size, packed });
            }
            // This row has blocks that are tables themselves, and smaller than the table that we come from.
            rows = (size / first_row).max(1).ilog2() + 1;
        }
    }

    fn direct(&self, address: u64, size: u64, (packed, mask): (u64, u32)) -> Result<Rc<Bytes>> {
        if let Some(block) = self.blocks.borrow().get(&address) {
            return Ok(block.clone());
        }
        let read =
            |len| if self.has_checksums { self.store.glimpse(address, len) } else { self.store.bytes(address, len) };
        let block = match &self.pipeline {
            Some(pipeline) => Bytes::from(pipeline.undo_all(&read(packed)?, mask, size)?),
            None => read(size)?,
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
