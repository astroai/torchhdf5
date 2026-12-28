//! Finds chunks. Each index of the format is searched only where wanted chunks can be, and never read as a whole,
//! because a large dataset has millions of chunks and a training step needs few of them.

use std::cmp::Ordering;
use std::ops::RangeInclusive;

use crate::btree2::{Search, Tree};
use crate::cursor::Cursor;
use crate::error::{Result, damaged, unsupported};
use crate::glance::{self, go_on};
use crate::layout::{Chunks, Index};
use crate::store::{Bytes, Store};

/// Where the bytes of a chunk are. A bit in the mask stands for a filter that was left out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub address: u64,
    pub len: u64,
    pub mask: u32,
}

/// The chunks along one axis that somebody wants, in order.
pub trait Wanted {
    fn len(&self) -> usize;
    fn get(&self, i: usize) -> u64;
    /// How many of them come before `bound`.
    fn before(&self, bound: u64) -> usize;
}

impl Wanted for Vec<u64> {
    fn len(&self) -> usize {
        self.len()
    }

    fn get(&self, i: usize) -> u64 {
        self[i]
    }

    fn before(&self, bound: u64) -> usize {
        self.partition_point(|&cell| cell < bound)
    }
}

impl<W: Wanted> Wanted for &W {
    fn len(&self) -> usize {
        W::len(self)
    }

    fn get(&self, i: usize) -> u64 {
        W::get(self, i)
    }

    fn before(&self, bound: u64) -> usize {
        W::before(self, bound)
    }
}

/// All chunks along an axis with so many. That can be far more than the file has, and than memory has room for.
pub struct Every(pub u64);

impl Wanted for Every {
    fn len(&self) -> usize {
        self.0 as usize
    }

    fn get(&self, i: usize) -> u64 {
        i as u64
    }

    fn before(&self, bound: u64) -> usize {
        self.0.min(bound) as usize
    }
}

/// The chunks that somebody wants: on each axis some of them, and all combinations of those.
pub struct Cells<'a, W> {
    pub axes: &'a [W],
}

impl<W: Wanted> Cells<'_, W> {
    pub fn count(&self) -> usize {
        self.axes.iter().map(W::len).product()
    }

    /// Goes to the next one, in the order in which a chunk comes before another one if it does on the first axis where
    /// they differ. False means that there is none.
    fn step(&self, at: &mut [usize]) -> bool {
        self.carry(at, self.axes.len())
    }

    /// The next one that differs on one of the first axes.
    fn carry(&self, at: &mut [usize], axes: usize) -> bool {
        at[axes..].fill(0);
        for axis in (0..axes).rev() {
            at[axis] += 1;
            if at[axis] < self.axes[axis].len() {
                return true;
            }
            at[axis] = 0;
        }
        false
    }

    /// Goes to the first one that does not come before `bound`, which can be a chunk that nobody wants.
    fn seek(&self, at: &mut [usize], bound: impl Fn(usize) -> u64) -> bool {
        for (axis, wanted) in self.axes.iter().enumerate() {
            let bound = bound(axis);
            // Mostly it is where we are, or the next one.
            let near = at[axis];
            let found = match (near.checked_sub(1).map(|i| wanted.get(i)), wanted.get(near)) {
                (before, here) if here >= bound && before.is_none_or(|before| before < bound) => near,
                _ => wanted.before(bound),
            };
            if found == wanted.len() {
                return self.carry(at, axis);
            }
            at[axis] = found;
            if wanted.get(found) > bound {
                at[axis + 1..].fill(0);
                return true;
            }
        }
        true
    }

    /// Whether some of them are here on the first axis. This is quick, and right enough to read ahead.
    fn are_in(&self, range: RangeInclusive<u64>) -> bool {
        self.axes.first().is_none_or(|wanted| {
            let next = wanted.before(*range.start());
            next < wanted.len() && wanted.get(next) <= *range.end()
        })
    }

    /// The number of a wanted chunk among all wanted chunks.
    fn number(&self, at: &[usize]) -> usize {
        at.iter().zip(self.axes).fold(0, |number, (&at, wanted)| number * wanted.len() + at)
    }
}

/// Calls `found` with the number and the place of each wanted chunk that the file has. The numbers only go up.
pub fn find<W: Wanted>(
    store: &Store,
    chunks: &Chunks,
    bytes: u64,
    is_filtered: bool,
    cells: &Cells<'_, W>,
    found: &mut dyn FnMut(usize, Place),
) -> Result<()> {
    if cells.axes.iter().any(|wanted| wanted.len() == 0) {
        return Ok(());
    }
    if cells.axes.iter().try_fold(1usize, |count, wanted| count.checked_mul(wanted.len())).is_none() {
        return damaged("a dataset has an impossible number of chunks");
    }
    let plain = |address: u64| Place { address, len: bytes, mask: 0 };
    let at = vec![0; cells.axes.len()];
    match chunks.index {
        Index::Nothing => Ok(()),
        Index::Single(address, packed) => {
            if cells.count() != 1 || cells.axes.iter().any(|wanted| wanted.get(0) != 0) {
                return damaged("a dataset has more than its single chunk");
            }
            found(0, packed.map_or(plain(address), |(len, mask)| Place { address, len, mask }));
            Ok(())
        }
        Index::Implicit(address) => numbered(chunks, None, cells, found, |number| {
            let start = number.checked_mul(bytes).and_then(|start| start.checked_add(address));
            let Some(start) = start else { return damaged("a chunk is impossibly far away") };
            // Nothing else says how many there are.
            store.position(start, bytes)?;
            Ok(Seen::Chunk(plain(start)))
        }),
        Index::FixedArray(address) => {
            let mut array = FixedArray::open(store, address)?;
            let entries = Entries { store, bytes, is_filtered, size: array.entry };
            numbered(chunks, None, cells, found, |number| match array.get(store, number)? {
                Entry::Here(entry) => Ok(entries.parse(entry)?.map_or(Seen::Nothing, Seen::Chunk)),
                Entry::MissingBefore(next) => Ok(Seen::NothingBefore(next)),
            })
        }
        Index::ExtensibleArray(address) => {
            let Some(long) = chunks.most.iter().position(Option::is_none) else {
                return damaged("an index that can grow belongs to a dataset that cannot");
            };
            let mut array = ExtensibleArray::open(store, address)?;
            let entries = Entries { store, bytes, is_filtered, size: array.entry };
            numbered(chunks, Some((long, array.end)), cells, found, |number| match array.get(store, number)? {
                Entry::Here(entry) => Ok(entries.parse(entry)?.map_or(Seen::Nothing, Seen::Chunk)),
                Entry::MissingBefore(next) => Ok(Seen::NothingBefore(next)),
            })
        }
        Index::OldTree(address) => {
            OldTree { store, chunk: &chunks.shape, cells, at, is_done: false, found }.node(address, None, None)
        }
        Index::NewTree(address) => {
            let tree = Tree::open(store, address)?;
            let axes = cells.axes.len();
            let fixed = store.sizes.offset + 8 * axes;
            let len = match tree.kind {
                10 if tree.record() == fixed => 0,
                11 if (5..=12).contains(&tree.record().wrapping_sub(fixed)) => tree.record() - fixed - 4,
                _ => return damaged("the index of the chunks is of another kind"),
            };
            if (len > 0) != is_filtered {
                return damaged("the index of the chunks is of another kind");
            }
            let entries = Entries { store, bytes, is_filtered, size: tree.record() - 8 * axes };
            tree.search(&mut NewTree { entries, cells, at, is_done: false, found })
        }
    }
}

/// What an index says about the chunk with a number.
enum Seen {
    Chunk(Place),
    Nothing,
    /// The file has neither this chunk nor the others up to the one with this number.
    NothingBefore(u64),
}

/// Looks up each wanted chunk by its number among all chunks that there can be. If one axis has no end, it counts as
/// the first one, and there are no chunks from the number on that comes with it.
fn numbered<W: Wanted>(
    chunks: &Chunks,
    long: Option<(usize, u64)>,
    cells: &Cells<'_, W>,
    found: &mut dyn FnMut(usize, Place),
    mut look_up: impl FnMut(u64) -> Result<Seen>,
) -> Result<()> {
    let axes = cells.axes.len();
    let first = long.map(|(axis, _)| axis);
    let order: Vec<_> = first.into_iter().chain((0..axes).filter(|&axis| Some(axis) != first)).collect();
    let most: Vec<_> = order.iter().map(|&axis| chunks.most[axis].unwrap_or(u64::MAX).max(1)).collect();
    let mut steps = vec![1u64; axes];
    for i in (1..axes).rev() {
        steps[i - 1] = steps[i].saturating_mul(most[i]);
    }
    // In the order of the index, which is also the best one to read its blocks.
    let turned: Vec<_> = order.iter().map(|&axis| &cells.axes[axis]).collect();
    let turned = Cells { axes: &turned };
    let is_same = order.is_sorted();
    let end = long.map_or(u64::MAX, |(_, end)| end);
    let mut later = vec![];
    let mut at = vec![0; axes];
    let mut own = vec![0; axes];
    loop {
        let number = at.iter().zip(turned.axes).zip(&steps).try_fold(0u64, |sum, ((&at, wanted), &step)| {
            wanted.get(at).checked_mul(step).and_then(|part| sum.checked_add(part))
        });
        let Some(number) = number else { return damaged("a chunk is impossibly far away") };
        if number >= end {
            break;
        }
        let is_more = match look_up(number)? {
            Seen::NothingBefore(next) => {
                // The first axis can be at its end.
                turned.seek(&mut at, |i| if i == 0 { next / steps[0] } else { next / steps[i] % most[i] })
            }
            Seen::Nothing => turned.step(&mut at),
            Seen::Chunk(place) => {
                for (&axis, &at) in order.iter().zip(&at) {
                    own[axis] = at;
                }
                match is_same {
                    true => found(cells.number(&own), place),
                    false => later.push((cells.number(&own), place)),
                }
                turned.step(&mut at)
            }
        };
        if !is_more {
            break;
        }
    }
    later.sort_unstable_by_key(|(number, _)| *number);
    later.into_iter().for_each(|(number, place)| found(number, place));
    Ok(())
}

/// What an index says about a chunk: its address, and with filters its size and mask.
struct Entries<'a> {
    store: &'a Store,
    bytes: u64,
    is_filtered: bool,
    size: usize,
}

impl Entries<'_> {
    fn parse(&self, entry: &[u8]) -> Result<Option<Place>> {
        let offset = self.store.sizes.offset;
        let len = match self.size.checked_sub(offset) {
            Some(0) if !self.is_filtered => 0,
            Some(rest @ 5..=12) if self.is_filtered => rest - 4,
            _ => return damaged("the index of the chunks is of another kind"),
        };
        let mut cursor = Cursor::new(entry);
        let Some(address) = cursor.address(self.store.sizes)? else { return Ok(None) };
        if len == 0 {
            return Ok(Some(Place { address, len: self.bytes, mask: 0 }));
        }
        Ok(Some(Place { address, len: cursor.uint(len)?, mask: cursor.u32()? }))
    }
}

/// What an array has at a place, or the first place behind it for which it has room in the file.
enum Entry<'a> {
    Here(&'a [u8]),
    MissingBefore(u64),
}

/// An index for a dataset that cannot grow.
struct FixedArray {
    entry: usize,
    count: u64,
    page: u64,
    /// Without pages: all entries. With pages: a bit for each of them that is there.
    head: Option<Bytes>,
    /// Where the pages are.
    start: u64,
    last: Option<(u64, Bytes)>,
    /// The first page after those that were read ahead of time.
    expected: u64,
}

/// So many blocks or pages of an array are read ahead of time.
const BLOCKS_AHEAD: u64 = 64;

impl FixedArray {
    fn open(store: &Store, address: u64) -> Result<Self> {
        let sizes = store.sizes;
        let head = store.checked(address, (12 + sizes.length + sizes.offset) as u64, Some(b"FAHD"))?;
        let mut cursor = Cursor::new(&head);
        version_0(&mut cursor, "a fixed array")?;
        let (entry, bits) = (usize::from(cursor.u8()?), u32::from(cursor.u8()?));
        let count = cursor.length(sizes)?;
        if entry == 0 || bits >= 40 || count > 1 << 50 {
            return damaged("the index of the chunks has impossible sizes");
        }
        let mut array = Self { entry, count, page: 1 << bits, head: None, start: 0, last: None, expected: 0 };
        if let Some(address) = cursor.address(sizes)? {
            let fixed = (6 + sizes.offset + 4) as u64;
            let inside = if count > array.page { count.div_ceil(array.page).div_ceil(8) } else { count * entry as u64 };
            let mut block = store.checked(address, fixed + inside, Some(b"FADB"))?;
            block.skip(2 + sizes.offset);
            (array.head, array.start) = (Some(block), address + fixed + inside);
        }
        Ok(array)
    }

    fn get(&mut self, store: &Store, i: u64) -> Result<Entry<'_>> {
        let Some(head) = &self.head else { return Ok(Entry::MissingBefore(self.count)) };
        if i >= self.count {
            return damaged("the index of the chunks is too short");
        }
        if self.count <= self.page {
            return Ok(Entry::Here(&head[i as usize * self.entry..][..self.entry]));
        }
        let (page, i) = (i / self.page, (i % self.page) as usize);
        if self.last.as_ref().is_none_or(|(last, _)| *last != page) {
            if head[page as usize / 8] & 0x80 >> (page % 8) == 0 {
                return Ok(Entry::MissingBefore((page + 1) * self.page));
            }
            let size = |count: u64| count * self.entry as u64 + 4;
            let count = self.page.min(self.count - page * self.page);
            if page >= self.expected {
                let ahead = BLOCKS_AHEAD.min(self.count.div_ceil(self.page) - page);
                store.expect([(self.start + page * size(self.page), ahead * size(self.page))])?;
                self.expected = page + ahead;
            }
            let bytes = store.checked(self.start + page * size(self.page), size(count), None)?;
            self.last = Some((page, bytes));
        }
        let (_, bytes) = self.last.as_ref().expect("the page was read");
        Ok(Entry::Here(&bytes[i * self.entry..][..self.entry]))
    }
}

/// An index for a dataset that can grow along one axis. It has blocks whose sizes and numbers double in turn.
struct ExtensibleArray {
    entry: usize,
    /// Bits of the largest number of entries.
    bits: u32,
    /// How many entries are in the first block, and in the smallest of the others.
    first: u64,
    least: u64,
    /// The first block has the addresses of all blocks with entries of so many groups. For the others, there is a
    /// block with addresses in between.
    groups: u32,
    page: u64,
    /// The first number that no chunk has.
    end: u64,
    head: Option<Bytes>,
    last: Option<(u64, u64, Bytes)>,
    /// The first entry behind the blocks that were read ahead of time.
    expected: u64,
}

impl ExtensibleArray {
    fn open(store: &Store, address: u64) -> Result<Self> {
        let sizes = store.sizes;
        let head = store.checked(address, (16 + 6 * sizes.length + sizes.offset) as u64, Some(b"EAHD"))?;
        let mut cursor = Cursor::new(&head);
        version_0(&mut cursor, "an extensible array")?;
        let (entry, bits, first) = (cursor.u8()?, cursor.u8()?, cursor.u8()?);
        let (least, pointers, page) = (u64::from(cursor.u8()?), u64::from(cursor.u8()?), cursor.u8()?);
        // Numbers and sizes of blocks.
        cursor.skip(4 * sizes.length)?;
        let end = cursor.length(sizes)?;
        cursor.skip(sizes.length)?;
        let is_possible = least.is_power_of_two() && pointers.is_power_of_two() && bits < 64 && page < 40;
        if entry == 0
            || !is_possible
            || u32::from(bits) < least.ilog2()
            || 1 + u32::from(bits) - least.ilog2() < 2 * pointers.ilog2()
        {
            return damaged("the index of the chunks has impossible sizes");
        }
        let mut array = Self {
            entry: entry.into(),
            bits: bits.into(),
            first: first.into(),
            least,
            groups: 2 * pointers.ilog2(),
            page: 1 << page,
            end,
            head: None,
            last: None,
            expected: 0,
        };
        if let Some(address) = cursor.address(sizes)? {
            let entries = usize::from(first) * array.entry;
            let blocks = 2 * (pointers as usize - 1) + (1 + array.bits - least.ilog2() - array.groups) as usize;
            let len = 6 + sizes.offset + entries + blocks * sizes.offset + 4;
            let mut block = store.checked(address, len as u64, Some(b"EAIB"))?;
            block.skip(2 + sizes.offset);
            array.head = Some(block);
        }
        Ok(array)
    }

    fn get(&mut self, store: &Store, i: u64) -> Result<Entry<'_>> {
        let Some(head) = self.head.clone() else { return Ok(Entry::MissingBefore(self.end)) };
        if i < self.first {
            let head = self.head.as_ref().expect("it is there");
            return Ok(Entry::Here(&head[i as usize * self.entry..][..self.entry]));
        }
        let is_last = |(start, count, _): &(u64, u64, Bytes)| (*start..start + count).contains(&i);
        if !self.last.as_ref().is_some_and(is_last) {
            match self.block(store, &head, i)? {
                Ok(block) => self.last = Some(block),
                Err(next) => return Ok(Entry::MissingBefore(next)),
            }
        }
        let (start, _, bytes) = self.last.as_ref().expect("the block was read");
        Ok(Entry::Here(&bytes[(i - start) as usize * self.entry..][..self.entry]))
    }

    /// The block or the page with this entry: the number of its first entry, how many it has, and those. If the file does
    /// not have it, the answer is the number of the first entry behind it.
    fn block(&mut self, store: &Store, head: &Bytes, i: u64) -> Result<std::result::Result<(u64, u64, Bytes), u64>> {
        let sizes = store.sizes;
        // Group 0 has one block of the smallest size. Then the next group has twice the size, and the one after it
        // twice the number, and so on. So before group g there are 2^g - 1 times the smallest size.
        if i >> self.bits != 0 {
            return damaged("the index of the chunks is too short");
        }
        let inside = i - self.first;
        let group = (inside / self.least + 1).ilog2();
        if group > self.bits - self.least.ilog2() {
            return damaged("the index of the chunks is too short");
        }
        let (blocks, size) = (1u64 << (group / 2), self.least << group.div_ceil(2));
        let start = ((1u64 << group) - 1) * self.least;
        let number = (inside - start) / size;
        let first = self.first + start + number * size;
        let address_at = |bytes: &[u8], at: usize| Cursor::new(&bytes[at..]).address(sizes);
        let entries = self.first as usize * self.entry;
        let owner = 6 + sizes.offset + (self.bits as usize).div_ceil(8);
        let all = size.saturating_mul(self.entry as u64);
        if group < self.groups {
            let before = 2 * (blocks - 1) + if group % 2 == 1 { blocks } else { 0 };
            let len = all.saturating_add(owner as u64 + 4);
            let at = |number: u64| address_at(head, entries + (before + number) as usize * sizes.offset);
            if i >= self.expected {
                store.expect((number..blocks).filter_map(|number| Some((at(number).ok()??, len))))?;
                self.expected = first + (blocks - number) * size;
            }
            let Some(address) = at(number)? else { return Ok(Err(first + size)) };
            let mut block = store.checked(address, len, Some(b"EADB"))?;
            block.skip(owner - 4);
            return Ok(Ok((first, size, block)));
        }
        let direct = 2 * ((1usize << (self.groups / 2)) - 1);
        let at = entries + (direct + (group - self.groups) as usize) * sizes.offset;
        let Some(address) = address_at(head, at)? else { return Ok(Err(first + (blocks - number) * size)) };
        let pages = if size > self.page { size / self.page } else { 0 };
        let bits = blocks.saturating_mul(pages.div_ceil(8));
        let len = bits.saturating_add(blocks.saturating_mul(sizes.offset as u64)).saturating_add(owner as u64 + 4);
        let table = store.checked(address, len, Some(b"EASB"))?;
        let table = &table[owner - 4..];
        let at = |number: u64| address_at(table, (bits + number * sizes.offset as u64) as usize);
        if i >= self.expected {
            let ahead = BLOCKS_AHEAD.min(blocks - number);
            let len = all.saturating_add(owner as u64 + 4 + 4 * pages);
            store.expect((number..number + ahead).filter_map(|number| Some((at(number).ok()??, len))))?;
            self.expected = first + ahead * size;
        }
        let Some(address) = at(number)? else { return Ok(Err(first + size)) };
        if pages == 0 {
            let mut block = store.checked(address, all.saturating_add(owner as u64 + 4), Some(b"EADB"))?;
            block.skip(owner - 4);
            return Ok(Ok((first, size, block)));
        }
        let page = (i - first) / self.page;
        let bit = number * pages + page;
        if table[bit as usize / 8] & 0x80 >> (bit % 8) == 0 {
            return Ok(Err(first + (page + 1) * self.page));
        }
        let len = self.page * self.entry as u64 + 4;
        let bytes = store.checked(address + owner as u64 + 4 + page * len, len, None)?;
        Ok(Ok((first + page * self.page, self.page, bytes)))
    }
}

fn version_0(cursor: &mut Cursor<'_>, what: &str) -> Result<()> {
    let version = cursor.u8()?;
    if version != 0 {
        return unsupported(format!("version {version} of {what} is not known yet"));
    }
    cursor.skip(1)
}

/// A search in a B-tree of version 1. Its nodes have a key before and after each child, which is the first element of
/// a chunk, and a byte of that element. The byte is 0 for every chunk. Only the last key of all may have another one,
/// which says that this key is behind the last chunk.
struct OldTree<'a, W> {
    store: &'a Store,
    chunk: &'a [u64],
    cells: &'a Cells<'a, W>,
    /// The next wanted chunk.
    at: Vec<usize>,
    is_done: bool,
    found: &'a mut dyn FnMut(usize, Place),
}

/// Children of a node, unless a program asks for another number.
const MOST_CHILDREN: usize = 64;

impl<W: Wanted> OldTree<'_, W> {
    /// Looks for wanted chunks up to `end`, a key of the node above.
    fn node(&mut self, address: u64, level: Option<u8>, end: Option<&[u8]>) -> Result<()> {
        let (sizes, axes) = (self.store.sizes, self.chunk.len());
        let head_len = 8 + 2 * sizes.offset;
        let head = self.store.bytes(address, head_len as u64)?;
        let mut cursor = Cursor::new(&head);
        cursor.signature(b"TREE")?;
        let (kind, here, count) = (cursor.u8()?, cursor.u8()?, usize::from(cursor.u16()?));
        if kind != 1 || level.is_some_and(|level| here != level) {
            return damaged("a B-tree has a node of another tree");
        }
        let key_len = 8 + 8 * (axes + 1);
        let step = key_len + sizes.offset;
        let node = self.store.node(address + head_len as u64, (count * step + key_len) as u64, |node| {
            let place = |i: usize| (0..=axes).map(move |axis| number(&node[i * step + 8..], axis));
            if (0..count).any(|i| place(i).cmp(place(i + 1)) != Ordering::Less) {
                return damaged("the index of the chunks is not in order");
            }
            if (0..count).any(|i| number(&node[i * step + 8..], axes) != 0) {
                return damaged("the index of the chunks has a chunk that begins inside of an element");
            }
            // A key inside of a chunk would also let the search stand still.
            if (0..=count).any(|i| place(i).zip(self.chunk).any(|(at, &length)| !at.is_multiple_of(length))) {
                return damaged("the index of the chunks has a chunk at an impossible place");
            }
            Ok(())
        })?;
        let key = |i: usize| &node[i * step..][..key_len];
        if here > 0 {
            let first = |i: usize| number(&key(i)[8..], 0) / self.chunk.first().copied().unwrap_or(1);
            let near = (0..count).filter(|&i| self.cells.are_in(first(i)..=first(i + 1)));
            // Nodes have the same size, but maybe not all of them are full.
            let len = (head_len + count.max(MOST_CHILDREN) * step + key_len) as u64;
            self.store.expect(
                near.filter_map(|i| Some((Cursor::new(&node[i * step + key_len..]).place(sizes).ok()?, len))),
            )?;
        }
        let mut i = 0;
        while !self.is_done && i < count {
            if self.compare(key(i)) == Ordering::Less {
                self.seek(key(i));
                continue;
            }
            if self.compare(key(i + 1)) != Ordering::Less {
                // The chunk is behind this child. Look for the right one between here and the end.
                let (mut low, mut high) = (i + 1, count);
                while low < high {
                    let middle = (low + high) / 2;
                    match self.compare(key(middle + 1)) {
                        Ordering::Less => high = middle,
                        _ => low = middle + 1,
                    }
                }
                i = low;
                continue;
            }
            let child = Cursor::new(&node[i * step + key_len..]).place(sizes)?;
            if here > 0 {
                go_on(self.node(child, Some(here - 1), Some(key(i + 1))))?;
                if !self.is_done && self.compare(key(i + 1)) == Ordering::Less {
                    self.seek(key(i + 1));
                }
            } else if self.compare(key(i)) == Ordering::Equal {
                let mut cursor = Cursor::new(key(i));
                let (len, mask) = (cursor.u32()?.into(), cursor.u32()?);
                (self.found)(self.cells.number(&self.at), Place { address: child, len, mask });
                self.is_done = !self.cells.step(&mut self.at);
            } else {
                self.seek(key(i + 1));
            }
            i += 1;
        }
        // Between the last key of this node and the end there is no chunk.
        if let (false, Some(end)) = (self.is_done, end)
            && self.compare(end) == Ordering::Less
        {
            self.seek(end);
        }
        glance::all()
    }

    /// The next wanted chunk, compared to a key.
    fn compare(&self, key: &[u8]) -> Ordering {
        let wanted =
            self.at.iter().zip(self.cells.axes).zip(self.chunk).map(|((&at, cells), chunk)| cells.get(at) * chunk);
        wanted.chain([0]).cmp((0..=self.chunk.len()).map(|axis| number(&key[8..], axis)))
    }

    /// Goes to the next wanted chunk that is not before a key.
    fn seek(&mut self, key: &[u8]) {
        self.is_done = !self.cells.seek(&mut self.at, |axis| number(&key[8..], axis) / self.chunk[axis]);
        if !self.is_done && self.compare(key) == Ordering::Less {
            self.is_done = !self.cells.step(&mut self.at);
        }
    }
}

/// Where a chunk is along an axis.
fn number(place: &[u8], axis: usize) -> u64 {
    u64::from_le_bytes(*place[8 * axis..].first_chunk().expect("a chunk has a number for each axis"))
}

/// A search in a B-tree of version 2. Its records are what an entry of an array has, and which chunk it is.
struct NewTree<'a, W> {
    entries: Entries<'a>,
    cells: &'a Cells<'a, W>,
    at: Vec<usize>,
    is_done: bool,
    found: &'a mut dyn FnMut(usize, Place),
}

impl<W: Wanted> NewTree<'_, W> {
    /// The next wanted chunk, compared to a record.
    fn compare(&self, record: &[u8]) -> Ordering {
        let wanted = self.at.iter().zip(self.cells.axes).map(|(&at, cells)| cells.get(at));
        let place = &record[self.entries.size..];
        wanted.cmp((0..self.cells.axes.len()).map(|axis| number(place, axis)))
    }
}

impl<W: Wanted> Search for NewTree<'_, W> {
    fn is_near(&self, low: Option<&[u8]>, high: Option<&[u8]>) -> bool {
        let first = |record: &[u8]| number(&record[self.entries.size..], 0);
        self.cells.are_in(low.map_or(0, first)..=high.map_or(u64::MAX, first))
    }

    fn is_between(&mut self, _: Option<&[u8]>, high: Option<&[u8]>) -> bool {
        // All before the lower one were looked at already.
        !self.is_done && high.is_none_or(|high| self.compare(high) == Ordering::Less)
    }

    fn visit(&mut self, record: &[u8]) -> Result<()> {
        if self.is_done {
            return Ok(());
        }
        if self.compare(record) == Ordering::Less {
            let place = &record[self.entries.size..];
            self.is_done = !self.cells.seek(&mut self.at, |axis| number(place, axis));
        }
        if !self.is_done && self.compare(record) == Ordering::Equal {
            if let Some(place) = self.entries.parse(record)? {
                (self.found)(self.cells.number(&self.at), place);
            }
            self.is_done = !self.cells.step(&mut self.at);
        }
        Ok(())
    }
}
