//! Finds chunks. Each index of the format is searched only where wanted chunks can be, and never read as a whole,
//! because a large dataset has millions of chunks and a training step needs few of them.

use std::cmp::Ordering;
use std::ops::RangeInclusive;

use crate::btree2::{Search, Tree};
use crate::cursor::Cursor;
use crate::error::{Result, damaged, unsupported};
use crate::layout::{Chunks, Index};
use crate::store::{Bytes, Store};

/// Where the bytes of a chunk are. A bit in the mask stands for a filter that was left out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    pub address: u64,
    pub len: u64,
    pub mask: u32,
}

/// The chunks that somebody wants: on each axis some of them, in order, and all combinations of those.
pub struct Cells<'a> {
    pub axes: &'a [Vec<u64>],
}

impl Cells<'_> {
    pub fn count(&self) -> usize {
        self.axes.iter().map(Vec::len).product()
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
            let found = match (near.checked_sub(1).map(|i| wanted[i]), wanted[near]) {
                (before, here) if here >= bound && before.is_none_or(|before| before < bound) => near,
                _ => wanted.partition_point(|&cell| cell < bound),
            };
            if found == wanted.len() {
                return self.carry(at, axis);
            }
            at[axis] = found;
            if wanted[found] > bound {
                at[axis + 1..].fill(0);
                return true;
            }
        }
        true
    }

    /// Whether some of them are here on the first axis. This is quick, and right enough to read ahead.
    fn are_in(&self, range: RangeInclusive<u64>) -> bool {
        self.axes.first().is_none_or(|wanted| {
            let next = wanted.partition_point(|cell| cell < range.start());
            wanted.get(next).is_some_and(|cell| cell <= range.end())
        })
    }

    /// The number of a wanted chunk among all wanted chunks.
    fn number(&self, at: &[usize]) -> usize {
        at.iter().zip(self.axes).fold(0, |number, (&at, wanted)| number * wanted.len() + at)
    }
}

/// Calls `found` with the number and the place of each wanted chunk that the file has. The numbers only go up.
pub fn find(
    store: &Store,
    chunks: &Chunks,
    bytes: u64,
    is_filtered: bool,
    cells: &Cells<'_>,
    found: &mut dyn FnMut(usize, Place),
) -> Result<()> {
    if cells.count() == 0 {
        return Ok(());
    }
    let plain = |address: u64| Place { address, len: bytes, mask: 0 };
    let at = vec![0; cells.axes.len()];
    match chunks.index {
        Index::Nothing => Ok(()),
        Index::Single(address, packed) => {
            if cells.count() != 1 || cells.axes.iter().any(|wanted| wanted[0] != 0) {
                return damaged("a dataset has more than its single chunk");
            }
            found(0, packed.map_or(plain(address), |(len, mask)| Place { address, len, mask }));
            Ok(())
        }
        Index::Implicit(address) => numbered(chunks, None, cells, |number| {
            let start = number.checked_mul(bytes).and_then(|start| start.checked_add(address));
            start.map_or_else(|| damaged("a chunk is impossibly far away"), |start| Ok(Some(plain(start))))
        })
        .try_for_each(|chunk| chunk.map(|(number, place)| found(number, place))),
        Index::FixedArray(address) => {
            let mut array = FixedArray::open(store, address)?;
            let entries = Entries { store, bytes, is_filtered, size: array.entry };
            numbered(chunks, None, cells, |number| match array.get(store, number)? {
                Some(entry) => entries.parse(entry),
                None => Ok(None),
            })
            .try_for_each(|chunk| chunk.map(|(number, place)| found(number, place)))
        }
        Index::ExtensibleArray(address) => {
            let Some(long) = chunks.most.iter().position(Option::is_none) else {
                return damaged("an index that can grow belongs to a dataset that cannot");
            };
            let mut array = ExtensibleArray::open(store, address)?;
            let entries = Entries { store, bytes, is_filtered, size: array.entry };
            numbered(chunks, Some(long), cells, |number| match array.get(store, number)? {
                Some(entry) => entries.parse(entry),
                None => Ok(None),
            })
            .try_for_each(|chunk| chunk.map(|(number, place)| found(number, place)))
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

/// Looks up each wanted chunk by its number among all chunks that there can be. If one axis has no end, it counts as
/// the first one.
fn numbered<'a>(
    chunks: &Chunks,
    long: Option<usize>,
    cells: &'a Cells<'_>,
    mut look_up: impl FnMut(u64) -> Result<Option<Place>> + 'a,
) -> impl Iterator<Item = Result<(usize, Place)>> + 'a {
    let axes = cells.axes.len();
    let mut steps = vec![0u64; axes];
    let mut step = Some(1u64);
    let order = (0..axes).filter(move |&axis| Some(axis) != long).rev().chain(long);
    for axis in order {
        steps[axis] = step.unwrap_or(0);
        step = step.and_then(|step| step.checked_mul(chunks.most[axis].unwrap_or(1)));
    }
    let mut at = vec![0; axes];
    let mut next = Some(0);
    std::iter::from_fn(move || {
        loop {
            let number = next?;
            let place = at.iter().zip(cells.axes).zip(&steps).try_fold(0u64, |sum, ((&at, wanted), &step)| {
                wanted[at].checked_mul(step).and_then(|part| sum.checked_add(part))
            });
            next = cells.step(&mut at).then_some(number + 1);
            let answer = match place {
                Some(place) => look_up(place),
                None => damaged("a chunk is impossibly far away"),
            };
            match answer {
                Ok(None) => continue,
                Ok(Some(place)) => return Some(Ok((number, place))),
                Err(error) => {
                    next = None;
                    return Some(Err(error));
                }
            }
        }
    })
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

    fn get(&mut self, store: &Store, i: u64) -> Result<Option<&[u8]>> {
        let Some(head) = &self.head else { return Ok(None) };
        if i >= self.count {
            return damaged("the index of the chunks is too short");
        }
        if self.count <= self.page {
            return Ok(Some(&head[i as usize * self.entry..][..self.entry]));
        }
        let (page, i) = (i / self.page, (i % self.page) as usize);
        if self.last.as_ref().is_none_or(|(last, _)| *last != page) {
            if head[page as usize / 8] & 0x80 >> (page % 8) == 0 {
                return Ok(None);
            }
            let size = |count: u64| count * self.entry as u64 + 4;
            let count = self.page.min(self.count - page * self.page);
            if page >= self.expected {
                let ahead = BLOCKS_AHEAD.min(self.count.div_ceil(self.page) - page);
                store.expect([(self.start + page * size(self.page), ahead * size(self.page))]);
                self.expected = page + ahead;
            }
            let bytes = store.checked(self.start + page * size(self.page), size(count), None)?;
            self.last = Some((page, bytes));
        }
        Ok(self.last.as_ref().map(|(_, bytes)| &bytes[i * self.entry..][..self.entry]))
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
        cursor.skip(6 * sizes.length)?;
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

    fn get(&mut self, store: &Store, i: u64) -> Result<Option<&[u8]>> {
        let Some(head) = self.head.clone() else { return Ok(None) };
        if i < self.first {
            let entries = self.head.as_ref().map(|head| &head[i as usize * self.entry..][..self.entry]);
            return Ok(entries);
        }
        let is_last = |(start, count, _): &(u64, u64, Bytes)| (*start..start + count).contains(&i);
        if !self.last.as_ref().is_some_and(is_last) {
            self.last = self.block(store, &head, i)?;
        }
        Ok(self.last.as_ref().map(|(start, _, bytes)| &bytes[(i - start) as usize * self.entry..][..self.entry]))
    }

    /// The block or the page with this entry: the number of its first entry, how many it has, and those.
    fn block(&mut self, store: &Store, head: &Bytes, i: u64) -> Result<Option<(u64, u64, Bytes)>> {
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
                store.expect((number..blocks).filter_map(|number| Some((at(number).ok()??, len))));
                self.expected = first + (blocks - number) * size;
            }
            let Some(address) = at(number)? else { return Ok(None) };
            let mut block = store.checked(address, len, Some(b"EADB"))?;
            block.skip(owner - 4);
            return Ok(Some((first, size, block)));
        }
        let direct = 2 * ((1usize << (self.groups / 2)) - 1);
        let at = entries + (direct + (group - self.groups) as usize) * sizes.offset;
        let Some(address) = address_at(head, at)? else { return Ok(None) };
        let pages = if size > self.page { size / self.page } else { 0 };
        let bits = blocks.saturating_mul(pages.div_ceil(8));
        let len = bits.saturating_add(blocks.saturating_mul(sizes.offset as u64)).saturating_add(owner as u64 + 4);
        let table = store.checked(address, len, Some(b"EASB"))?;
        let table = &table[owner - 4..];
        let at = |number: u64| address_at(table, (bits + number * sizes.offset as u64) as usize);
        if i >= self.expected {
            let ahead = BLOCKS_AHEAD.min(blocks - number);
            let len = all.saturating_add(owner as u64 + 4 + 4 * pages);
            store.expect((number..number + ahead).filter_map(|number| Some((at(number).ok()??, len))));
            self.expected = first + ahead * size;
        }
        let Some(address) = at(number)? else { return Ok(None) };
        if pages == 0 {
            let mut block = store.checked(address, all.saturating_add(owner as u64 + 4), Some(b"EADB"))?;
            block.skip(owner - 4);
            return Ok(Some((first, size, block)));
        }
        let page = (i - first) / self.page;
        let bit = number * pages + page;
        if table[bit as usize / 8] & 0x80 >> (bit % 8) == 0 {
            return Ok(None);
        }
        let len = self.page * self.entry as u64 + 4;
        let bytes = store.checked(address + owner as u64 + 4 + page * len, len, None)?;
        Ok(Some((first + page * self.page, self.page, bytes)))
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
struct OldTree<'a> {
    store: &'a Store,
    chunk: &'a [u64],
    cells: &'a Cells<'a>,
    /// The next wanted chunk.
    at: Vec<usize>,
    is_done: bool,
    found: &'a mut dyn FnMut(usize, Place),
}

/// Children of a node, unless a program asks for another number.
const MOST_CHILDREN: usize = 64;

impl OldTree<'_> {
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
            self.store
                .expect(near.filter_map(|i| Some((Cursor::new(&node[i * step + key_len..]).place(sizes).ok()?, len))));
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
                self.node(child, Some(here - 1), Some(key(i + 1)))?;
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
        Ok(())
    }

    /// The next wanted chunk, compared to a key.
    fn compare(&self, key: &[u8]) -> Ordering {
        let wanted = self.at.iter().zip(self.cells.axes).zip(self.chunk).map(|((&at, cells), chunk)| cells[at] * chunk);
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
struct NewTree<'a> {
    entries: Entries<'a>,
    cells: &'a Cells<'a>,
    at: Vec<usize>,
    is_done: bool,
    found: &'a mut dyn FnMut(usize, Place),
}

impl NewTree<'_> {
    /// The next wanted chunk, compared to a record.
    fn compare(&self, record: &[u8]) -> Ordering {
        let wanted = self.at.iter().zip(self.cells.axes).map(|(&at, cells)| cells[at]);
        let place = &record[self.entries.size..];
        wanted.cmp((0..self.cells.axes.len()).map(|axis| number(place, axis)))
    }
}

impl Search for NewTree<'_> {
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
