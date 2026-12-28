//! Attributes: small datasets with a name that belong to a group or a dataset.

use crate::btree2::{All, Tree};
use crate::cursor::{Cursor, is_replaced, text};
use crate::datatype::Datatype;
use crate::error::{Result, damaged, unsupported};
use crate::glance::{self, go_on};
use crate::heap::FractalHeap;
use crate::object::{Header, in_shared_heap, kind, shared};
use crate::space::Space;
use crate::store::Store;
use crate::write::pen::Pen;

#[derive(Clone, Debug)]
pub struct Attribute {
    pub space: Space,
    pub datatype: Datatype,
    pub data: Vec<u8>,
}

/// An attribute that was not looked into yet, and when it was made.
struct Raw {
    order: u32,
    name: Vec<u8>,
    message: Vec<u8>,
}

/// The names of all attributes, in the order in which they were made if the object knows it, and otherwise by name.
pub fn names(store: &Store, header: &Header) -> Result<Vec<String>> {
    Ok(all(store, header)?.into_iter().map(|raw| text(&raw.name)).collect())
}

/// All names with their attributes. One that cannot be read says why.
pub fn load(store: &Store, header: &Header) -> Result<Vec<(String, Result<Attribute>)>> {
    let one = |raw: Raw| (text(&raw.name), Attribute::parse(store, &raw.message));
    Ok(all(store, header)?.into_iter().map(one).collect())
}

/// The attribute with this name, as the object has it or as [`text`] shows it.
pub fn find(store: &Store, header: &Header, name: &[u8]) -> Result<Option<Attribute>> {
    message(store, header, name)?.map(|message| Attribute::parse(store, &message)).transpose()
}

/// The message about the attribute with this name.
pub fn message(store: &Store, header: &Header, name: &[u8]) -> Result<Option<Vec<u8>>> {
    let mut all = all(store, header)?.into_iter();
    let raw = if is_replaced(name) {
        all.find(|raw| raw.name == name || text(&raw.name).as_bytes() == name)
    } else {
        all.find(|raw| raw.name == name)
    };
    Ok(raw.map(|raw| raw.message))
}

fn all(store: &Store, header: &Header) -> Result<Vec<Raw>> {
    let mut found = vec![];
    for message in header.all(kind::ATTRIBUTE) {
        let bytes = message.body(store)?;
        found.push(Raw { order: message.order.into(), name: name_of(&bytes)?, message: bytes });
    }
    if let Some(info) = header.find(kind::ATTRIBUTE_INFO) {
        for InHeap { order, message, .. } in in_heap(store, info.data())? {
            found.push(Raw { order, name: name_of(&message)?, message });
        }
    }
    if header.has_attribute_order {
        found.sort_by_key(|raw| raw.order);
    } else {
        found.sort_by(|one, other| one.name.cmp(&other.name));
    }
    Ok(found)
}

/// An attribute that is in a heap.
pub struct InHeap {
    pub order: u32,
    pub message: Vec<u8>,
    /// Its address, if it is a piece of the file on its own.
    pub place: Option<u64>,
}

/// The attributes that are in a heap. `info` is the message that says where that is.
pub fn in_heap(store: &Store, info: &[u8]) -> Result<Vec<InHeap>> {
    let mut found = vec![];
    let mut cursor = Cursor::new(info);
    let (version, flags) = (cursor.u8()?, cursor.u8()?);
    if version != 0 {
        return unsupported(format!("version {version} of the list of attributes is not known yet"));
    }
    cursor.skip(if flags & 1 != 0 { 2 } else { 0 })?;
    if let (Some(heap), Some(names)) = (cursor.address(store.sizes)?, cursor.address(store.sizes)?) {
        let heap = go_on(FractalHeap::open(store, heap))?;
        Tree::open(store, names)?.search(&mut All(|record: &[u8]| {
            let Some(heap) = &heap else { return glance::waits() };
            let mut cursor = Cursor::new(record);
            let (id, flags, order) = (cursor.take(8)?, cursor.u8()?, cursor.u32()?);
            let (message, place) = match flags & 2 {
                0 => (heap.get(id)?, heap.place_of(id)?),
                _ => (in_shared_heap(store, id, kind::ATTRIBUTE)?, None),
            };
            found.push(InHeap { order, message, place });
            Ok(())
        }))?;
    }
    Ok(found)
}

/// Where the heap and its trees are in the file, without its blocks and without the attributes that are pieces on their own.
pub fn places(store: &Store, info: &[u8]) -> Result<Vec<(u64, u64)>> {
    let mut cursor = Cursor::new(info);
    cursor.skip(1)?;
    let flags = cursor.u8()?;
    cursor.skip(if flags & 1 != 0 { 2 } else { 0 })?;
    let Some(heap) = cursor.address(store.sizes)? else { return Ok(vec![]) };
    let mut places = FractalHeap::open(store, heap)?.places()?;
    for _ in 0..1 + (flags >> 1 & 1) {
        if let Some(tree) = cursor.address(store.sizes)? {
            places.extend(Tree::open(store, tree)?.places()?);
        }
    }
    Ok(places)
}

struct Head {
    version: u8,
    flags: u8,
    lengths: [usize; 3],
    start: usize,
}

fn head(message: &[u8]) -> Result<Head> {
    let mut cursor = Cursor::new(message);
    let (version, flags) = (cursor.u8()?, cursor.u8()?);
    let lengths = [cursor.u16()?.into(), cursor.u16()?.into(), cursor.u16()?.into()];
    match version {
        1 | 2 => {}
        3 => cursor.skip(1)?,
        _ => return unsupported(format!("version {version} of attributes is not known yet")),
    }
    Ok(Head { version, flags: if version == 1 { 0 } else { flags }, lengths, start: cursor.at() })
}

/// The name of the attribute that a message is about.
pub fn name_of(message: &[u8]) -> Result<Vec<u8>> {
    let head = head(message)?;
    let Some(name) = message.get(head.start..head.start + head.lengths[0]) else {
        return damaged("an attribute ends too early");
    };
    Ok(name.split(|&byte| byte == 0).next().unwrap_or(&[]).to_vec())
}

/// Where the type of an attribute is, if that has a name.
pub fn named_type(store: &Store, message: &[u8]) -> Option<u64> {
    let head = head(message).ok().filter(|head| head.flags & 1 != 0)?;
    let start = head.start + if head.version == 1 { head.lengths[0].next_multiple_of(8) } else { head.lengths[0] };
    crate::object::place_of_shared(store, message.get(start..start + head.lengths[1])?).ok()?
}

/// The messages of all attributes, with their order. If the object does not know that, they come by name.
pub fn messages(store: &Store, header: &Header) -> Result<Vec<(u16, Vec<u8>)>> {
    Ok(all(store, header)?.into_iter().map(|raw| (raw.order as u16, raw.message)).collect())
}

/// The parts of a message about an attribute.
pub struct Pieces {
    /// With the zero at its end.
    name: Vec<u8>,
    is_utf8: bool,
    pub datatype: Vec<u8>,
    space: Vec<u8>,
    pub data: Vec<u8>,
}

impl Pieces {
    pub fn of(store: &Store, message: &[u8]) -> Result<Self> {
        let Head { version, flags, lengths, start } = head(message)?;
        let mut cursor = Cursor::new(message);
        cursor.skip(start)?;
        let mut next = |len: usize| {
            let bytes = cursor.take(len)?.to_vec();
            cursor.skip(if version == 1 { len.next_multiple_of(8) - len } else { 0 })?;
            Ok(bytes)
        };
        let (name, mut datatype, mut space) = (next(lengths[0])?, next(lengths[1])?, next(lengths[2])?);
        if flags & 1 != 0 {
            datatype = shared(store, &datatype, kind::DATATYPE)?;
        }
        if flags & 2 != 0 {
            space = shared(store, &space, kind::DATASPACE)?;
        }
        let data = Attribute::parse(store, message)?.data;
        Ok(Self { name, is_utf8: version == 3 && message[8] == 1, datatype, space, data })
    }

    /// A message with them.
    pub fn message(&self) -> Result<Vec<u8>> {
        let Self { name, is_utf8, datatype, space, data } = self;
        let mut pen = Pen(vec![3, 0]);
        for part in [name, datatype, space] {
            let Ok(len) = u16::try_from(part.len()) else { return unsupported("an attribute with a very long name") };
            pen = pen.u16(len);
        }
        Ok(pen.put(&[u8::from(*is_utf8)]).put(name).put(datatype).put(space).put(data).0)
    }
}

impl Attribute {
    pub fn parse(store: &Store, message: &[u8]) -> Result<Self> {
        let Head { version, flags, lengths, start } = head(message)?;
        let mut cursor = Cursor::new(message);
        cursor.skip(start)?;
        let mut next = |len: usize| {
            let bytes = cursor.take(len)?;
            // Version 1 fills each part up.
            cursor.skip(if version == 1 { len.next_multiple_of(8) - len } else { 0 })?;
            Ok(bytes)
        };
        let (_, datatype, space) = (next(lengths[0])?, next(lengths[1])?, next(lengths[2])?);
        let datatype = match flags & 1 {
            0 => Datatype::parse(datatype)?,
            _ => Datatype::parse(&shared(store, datatype, kind::DATATYPE)?)?,
        };
        let space = match flags & 2 {
            0 => Space::parse(space, store.sizes)?,
            _ => Space::parse(&shared(store, space, kind::DATASPACE)?, store.sizes)?,
        };
        let bytes = space.count().checked_mul(datatype.size as u64).and_then(|bytes| usize::try_from(bytes).ok());
        let data = cursor.take(bytes.unwrap_or(usize::MAX))?.to_vec();
        Ok(Self { space, datatype, data })
    }
}
