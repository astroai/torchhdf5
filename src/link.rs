//! The links of groups, in the three ways in which files have them.

use crate::btree2::{All, Search, Tree};
use crate::cursor::{Cursor, Sizes, is_replaced, lookup3, text};
use crate::error::{Result, damaged, unsupported};
use crate::glance::{self, go_on};
use crate::heap::{FractalHeap, LocalHeap};
use crate::object::{Header, kind};
use crate::store::Store;

/// Where a link leads.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    /// An object of the same file.
    Object(u64),
    /// Another link, by its path.
    Path(String),
    /// An object of another file.
    Other { file: String, path: String },
    /// Something that only the program that wrote it understands.
    Unknown(u8),
}

#[derive(Clone, Debug, Hash)]
pub struct Link {
    pub name: Vec<u8>,
    pub target: Target,
    order: u64,
}

const HARD: u8 = 0;
const SOFT: u8 = 1;
const EXTERNAL: u8 = 64;

/// All links of a group: in the order in which they were made, if the group knows it, and otherwise by name.
pub fn links(store: &Store, header: &Header) -> Result<Vec<Link>> {
    let mut links = vec![];
    if let Some(table) = header.find(kind::SYMBOL_TABLE) {
        Table::open(store, table.data())?.all(&mut |link| {
            links.push(link);
            Ok(())
        })?;
        // A search relies on this. If it is not so, names were damaged.
        if !links.is_sorted_by(|one, other| one.name < other.name) {
            return damaged("the names of a group are not in order");
        }
        return Ok(links);
    }
    if !is_group(header)? {
        return damaged("a dataset has no links");
    }
    let info = header.find(kind::LINK_INFO).map(|message| Info::parse(store, message.data())).transpose()?;
    match info {
        Some(Info { heap: Some(heap), names: Some(names), .. }) => {
            let heap = go_on(FractalHeap::open(store, heap))?;
            Tree::open(store, names)?.search(&mut All(|record: &[u8]| {
                let Some(heap) = &heap else { return glance::waits() };
                links.push(Link::parse(store, &heap.get(heap_id(record)?)?)?);
                Ok(())
            }))?;
        }
        _ => {
            for message in header.all(kind::LINK) {
                links.push(Link::parse(store, message.data())?);
            }
        }
    }
    if info.is_some_and(|info| info.is_ordered) {
        links.sort_by_key(|link| link.order);
    } else {
        links.sort_by(|one, other| one.name.cmp(&other.name));
    }
    Ok(links)
}

/// Whether a search would look at one link after the other, and there are several.
pub fn is_list(header: &Header) -> bool {
    header.find(kind::SYMBOL_TABLE).is_none() && header.all(kind::LINK).nth(8).is_some()
}

/// Whether an object can have links. If it is nothing at all, it was damaged.
fn is_group(header: &Header) -> Result<bool> {
    let has = |kinds: &[u16]| kinds.iter().any(|&kind| header.find(kind).is_some());
    match has(&[kind::LINK_INFO, kind::LINK, kind::GROUP_INFO]) {
        true => Ok(true),
        false if has(&[kind::LAYOUT, kind::DATATYPE]) => Ok(false),
        false => damaged("an object is neither a group nor a dataset"),
    }
}

/// The link that a message is about.
pub fn parse(store: &Store, message: &[u8]) -> Result<Link> {
    Link::parse(store, message)
}

/// The name of the link that a message is about.
pub fn name(message: &[u8]) -> Result<&[u8]> {
    Link::head(&mut Cursor::new(message)).map(|(_, _, name)| name)
}

/// The link with this name, as the group has it or as [`text`] shows it.
pub fn find(store: &Store, header: &Header, name: &[u8]) -> Result<Option<Target>> {
    let found = find_exactly(store, header, name)?;
    if found.is_none() && is_replaced(name) {
        let same = links(store, header)?.into_iter().find(|link| text(&link.name).as_bytes() == name);
        return Ok(same.map(|link| link.target));
    }
    Ok(found)
}

fn find_exactly(store: &Store, header: &Header, name: &[u8]) -> Result<Option<Target>> {
    let mut found = None;
    if let Some(table) = header.find(kind::SYMBOL_TABLE) {
        let table = Table::open(store, table.data())?;
        table.each(table.tree, Some(name), &mut |link| {
            if link.name == name {
                found = Some(link.target);
            }
            Ok(())
        })?;
        return Ok(found);
    }
    if !is_group(header)? {
        return Ok(None);
    }
    let info = header.find(kind::LINK_INFO).map(|message| Info::parse(store, message.data())).transpose()?;
    if let Some(Info { heap: Some(heap), names: Some(names), .. }) = info {
        let heap = go_on(FractalHeap::open(store, heap))?;
        Tree::open(store, names)?.search(&mut ByHash {
            hash: lookup3(name),
            visit: |record: &[u8]| {
                let Some(heap) = &heap else { return glance::waits() };
                let link = Link::parse(store, &heap.get(heap_id(record)?)?)?;
                if link.name == name {
                    found = Some(link.target);
                }
                Ok(())
            },
        })?;
        return Ok(found);
    }
    for message in header.all(kind::LINK) {
        let link = Link::parse(store, message.data())?;
        if link.name == name {
            return Ok(Some(link.target));
        }
    }
    Ok(None)
}

/// Behind the hash of the name, a record has the identifier of the link.
pub fn heap_id(record: &[u8]) -> Result<&[u8]> {
    match record.get(4..) {
        Some(id) => Ok(id),
        None => damaged("the index of a group has impossible sizes"),
    }
}

/// Looks for records that begin with a hash.
struct ByHash<F> {
    hash: u32,
    visit: F,
}

fn hash_of(record: &[u8]) -> u32 {
    record.first_chunk().map_or(0, |hash| u32::from_le_bytes(*hash))
}

impl<F: FnMut(&[u8]) -> Result<()>> Search for ByHash<F> {
    fn is_between(&mut self, low: Option<&[u8]>, high: Option<&[u8]>) -> bool {
        self.is_near(low, high)
    }

    fn visit(&mut self, record: &[u8]) -> Result<()> {
        if hash_of(record) == self.hash { (self.visit)(record) } else { Ok(()) }
    }

    fn is_near(&self, low: Option<&[u8]>, high: Option<&[u8]>) -> bool {
        low.is_none_or(|low| hash_of(low) <= self.hash) && high.is_none_or(|high| self.hash <= hash_of(high))
    }
}

struct Info {
    is_ordered: bool,
    heap: Option<u64>,
    names: Option<u64>,
}

impl Info {
    fn parse(store: &Store, message: &[u8]) -> Result<Self> {
        let mut cursor = Cursor::new(message);
        let (version, flags) = (cursor.u8()?, cursor.u8()?);
        if version != 0 {
            return unsupported(format!("version {version} of groups is not known yet"));
        }
        cursor.skip(if flags & 1 != 0 { 8 } else { 0 })?;
        let (heap, names) = (cursor.address(store.sizes)?, cursor.address(store.sizes)?);
        Ok(Self { is_ordered: flags & 1 != 0, heap, names })
    }
}

impl Link {
    /// The kind of a link, when it was made, and its name.
    fn head<'a>(cursor: &mut Cursor<'a>) -> Result<(u8, u64, &'a [u8])> {
        let (version, flags) = (cursor.u8()?, cursor.u8()?);
        if version != 1 {
            return unsupported(format!("version {version} of links is not known yet"));
        }
        let kind = if flags & 8 != 0 { cursor.u8()? } else { HARD };
        let order = if flags & 4 != 0 { cursor.u64()? } else { 0 };
        cursor.skip(if flags & 16 != 0 { 1 } else { 0 })?;
        let len = cursor.uint(1 << (flags & 3))?;
        Ok((kind, order, cursor.take(usize::try_from(len).unwrap_or(usize::MAX))?))
    }

    fn parse(store: &Store, message: &[u8]) -> Result<Self> {
        let mut cursor = Cursor::new(message);
        let (kind, order, name) = Self::head(&mut cursor)?;
        let target = match kind {
            HARD => Target::Object(cursor.place(store.sizes)?),
            SOFT => {
                let len = cursor.u16()?;
                Target::Path(text(cursor.take(len.into())?))
            }
            EXTERNAL => {
                let len = cursor.u16()?;
                let mut cursor = Cursor::new(cursor.take(len.into())?);
                cursor.skip(1)?;
                Target::Other { file: cursor.text()?, path: cursor.text()? }
            }
            kind => Target::Unknown(kind),
        };
        Ok(Self { name: name.to_vec(), target, order })
    }
}

/// The links of a group as the first versions of the format have them: a B-tree of lists, sorted by name.
struct Table<'a> {
    store: &'a Store,
    tree: u64,
    /// None if they have not come yet.
    names: Option<LocalHeap<'a>>,
}

/// Bytes of a list of links in front of the links.
const LIST_HEAD: usize = 8;
/// About so many bytes of a list are read ahead of time, or of a node above the lists.
const LIST: u64 = 1 << 10;

impl<'a> Table<'a> {
    fn open(store: &'a Store, message: &[u8]) -> Result<Self> {
        let mut cursor = Cursor::new(message);
        let (tree, heap) = (cursor.place(store.sizes)?, cursor.place(store.sizes)?);
        Ok(Self { store, tree, names: go_on(LocalHeap::open(store, heap))? })
    }

    /// Calls `work` with all links, or with those that are near a name.
    fn each(&self, root: u64, name: Option<&[u8]>, work: &mut dyn FnMut(Link) -> Result<()>) -> Result<()> {
        self.node(root, None, name, work)
    }

    /// Calls `work` with all links.
    fn all(&mut self, work: &mut dyn FnMut(Link) -> Result<()>) -> Result<()> {
        if let Some(names) = &mut self.names {
            go_on(names.read_all())?;
        }
        self.each(self.tree, None, work)
    }

    fn names(&self) -> Result<&LocalHeap<'a>> {
        self.names.as_ref().map_or_else(glance::waits, Ok)
    }

    fn node(
        &self,
        address: u64,
        level: Option<u8>,
        name: Option<&[u8]>,
        work: &mut dyn FnMut(Link) -> Result<()>,
    ) -> Result<()> {
        let sizes = self.store.sizes;
        let head_len = 8 + 2 * sizes.offset;
        let head = self.store.bytes(address, head_len as u64)?;
        let mut cursor = Cursor::new(&head);
        cursor.signature(b"TREE")?;
        let (kind, here, count) = (cursor.u8()?, cursor.u8()?, usize::from(cursor.u16()?));
        if kind != 0 || level.is_some_and(|level| here != level) {
            return damaged("a B-tree has a node of another tree");
        }
        let step = sizes.length + sizes.offset;
        let node = self.store.bytes(address + head_len as u64, (count * step + sizes.length) as u64)?;
        // Each child has the names behind one key, up to and with the next one.
        let key = |i: usize| self.names()?.text(Cursor::new(&node[i * step..]).length(sizes)?);
        let children = match name {
            None => 0..count,
            Some(name) => {
                let (mut low, mut high) = (0, count);
                while low < high {
                    let middle = (low + high) / 2;
                    if *key(middle + 1)? < *name { low = middle + 1 } else { high = middle }
                }
                low..(low + 1).min(count)
            }
        };
        let child = |i: usize| Cursor::new(&node[i * step + sizes.length..]).place(sizes);
        self.store.expect(children.clone().filter_map(|i| Some((child(i).ok()?, LIST))))?;
        for i in children {
            let child = child(i)?;
            go_on(match here {
                0 => self.list(child, work),
                _ => self.node(child, Some(here - 1), name, work),
            })?;
        }
        glance::all()
    }

    fn list(&self, address: u64, work: &mut dyn FnMut(Link) -> Result<()>) -> Result<()> {
        let sizes = self.store.sizes;
        let head = self.store.bytes(address, LIST_HEAD as u64)?;
        let mut cursor = Cursor::new(&head);
        cursor.signature(b"SNOD")?;
        if cursor.u8()? != 1 {
            return damaged("a list of links has an impossible version");
        }
        cursor.skip(1)?;
        let count = usize::from(cursor.u16()?);
        let entry = 2 * sizes.offset + 4 + 4 + 16;
        let list = self.store.bytes(address + LIST_HEAD as u64, (count * entry) as u64)?;
        let names = self.names()?;
        for entry in list.chunks_exact(entry) {
            let mut cursor = Cursor::new(entry);
            let name = names.text(cursor.uint(sizes.offset)?)?.to_vec();
            if name.is_empty() {
                return damaged("a link has no name");
            }
            work(Link { name, target: target_of(names, &mut cursor, sizes)?, order: 0 })?;
        }
        Ok(())
    }
}

/// Where a link of a list leads. That is what the list has behind its name.
pub fn target_of(names: &LocalHeap<'_>, cursor: &mut Cursor<'_>, sizes: Sizes) -> Result<Target> {
    let object = cursor.address(sizes)?;
    let kind = cursor.u32()?;
    cursor.skip(4)?;
    match (kind, object) {
        (2, _) => Ok(Target::Path(text(&names.text(cursor.u32()?.into())?))),
        (0 | 1, Some(object)) => Ok(Target::Object(object)),
        _ => damaged("a link leads nowhere"),
    }
}
