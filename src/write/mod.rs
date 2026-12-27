//! Writes new files, which every HDF5 library since version 1.8 can read.
//!
//! The numbers go to the file at once, and what describes them at the end. The file only gets its name when it is
//! complete, so nobody ever sees a part of it, and another file with this name stays until then.

mod pack;
mod pen;
mod sink;
mod tree;

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;

use bolide_base::DType;

use crate::error::{Result, argument, unsupported};
use crate::object::kind;
pub use pack::{Codec, Packing, Split};
use pen::{NOWHERE, Pen, Type};
use sink::Sink;

/// The most axes of a dataset.
const MOST_AXES: usize = 32;
/// The most links that are a plain list, in the order in which they came. More go into a table, which is sorted.
const LISTED: usize = 1024;
/// The most bytes of a message, and so of an attribute.
const MOST_BYTES: usize = u16::MAX as usize;

/// The elements of a dataset or of an attribute, in C order.
#[derive(Clone, Copy, Debug)]
pub enum Data<'a> {
    /// The bytes of numbers, as they are in memory.
    Numbers(DType, &'a [u8]),
    Texts(&'a [&'a str]),
    /// Lists of numbers, one after the other. List `i` goes from offset `i` to offset `i + 1`.
    Lists {
        offsets: &'a [i64],
        dtype: DType,
        bytes: &'a [u8],
    },
    /// Not even one element.
    Nothing,
}

/// A new file. Without [`Writer::finish`], nothing stays of it.
pub struct Writer {
    sink: Sink,
    /// The first one is the root. Groups come before what is in them.
    objects: Vec<Object>,
    threads: Option<usize>,
}

struct Object {
    /// How many names it has.
    names: u32,
    /// Names, and the messages without them.
    attributes: Vec<(String, Vec<u8>)>,
    body: Body,
}

enum Body {
    Group { links: Vec<(String, usize)>, places: HashMap<String, usize> },
    Dataset(Box<Dataset>),
}

struct Dataset {
    kind: Type,
    /// None has no elements.
    shape: Option<Vec<u64>>,
    storage: Storage,
}

enum Storage {
    Flat { address: u64, bytes: u64 },
    Chunked(pack::Chunks),
}

impl Object {
    fn group() -> Self {
        Self { names: 1, attributes: vec![], body: Body::Group { links: vec![], places: HashMap::new() } }
    }
}

impl Writer {
    /// Begins a file. Unless `replace` is true, there must not be one with this name.
    pub fn create(path: impl AsRef<Path>, replace: bool, threads: Option<usize>) -> Result<Self> {
        let mut sink = Sink::create(path.as_ref(), replace)?;
        sink.room(SUPERBLOCK);
        Ok(Self { sink, objects: vec![Object::group()], threads })
    }

    /// Makes a group, and those that it is in, unless they are there.
    pub fn group(&mut self, path: &str) -> Result<()> {
        self.group_at(path).map(|_| ())
    }

    /// Makes a dataset with these elements. The groups in front of its name are made as well.
    pub fn write(&mut self, path: &str, data: Data<'_>, shape: &[usize], packing: &Packing) -> Result<()> {
        let (group, name) = self.free(path)?;
        let shape = shape_of(&data, shape)?;
        let (kind, bytes) = self.elements(data, false)?;
        let (storage, shape) = match shape {
            Some(shape) if packing.is_chunked(&shape) => {
                let mut chunks = pack::Chunks::new(&kind, &shape, packing, false)?;
                chunks.add(&mut self.sink, &bytes, shape[0], self.threads)?;
                (Storage::Chunked(chunks), Some(shape))
            }
            shape => {
                let len = bytes.len() as u64;
                // Large ones begin at a page, so that others can map them.
                let address = self.sink.aligned(len, if len >= 4096 { 4096 } else { 64 });
                self.sink.write_long(&bytes, address, self.threads)?;
                (Storage::Flat { address: if len > 0 { address } else { NOWHERE }, bytes: len }, shape)
            }
        };
        self.add(group, name, Dataset { kind, shape, storage });
        Ok(())
    }

    /// Adds elements at the end of the first axis. The first call makes the dataset, and says how it is packed.
    pub fn append(&mut self, path: &str, data: Data<'_>, shape: &[usize], packing: &Packing) -> Result<()> {
        let Some(shape) = shape_of(&data, shape)?.filter(|shape| !shape.is_empty()) else {
            return argument("what is appended needs an axis along which it can grow");
        };
        let known = self.find(path)?;
        if let Some(id) = known {
            let Body::Dataset(dataset) = &self.objects[id].body else {
                return argument(format!("{path} is a group"));
            };
            if !matches!(dataset.storage, Storage::Chunked(_)) {
                return argument(format!("{path} was written at once, and cannot grow"));
            }
            let is_same = dataset.shape.as_ref().is_some_and(|known| known[1..] == shape[1..]);
            if !is_same || dataset.kind != type_of(&data, true) {
                return argument(format!("this does not have the type and the shape of what is in {path} already"));
            }
        }
        let place = if known.is_none() { Some(self.free(path)?) } else { None };
        let (kind, bytes) = self.elements(data, true)?;
        let id = match (known, place) {
            (Some(id), _) => id,
            (None, Some((group, name))) => {
                let start = [&[0], &shape[1..]].concat();
                let storage = Storage::Chunked(pack::Chunks::new(&kind, &start, packing, true)?);
                self.add(group, name, Dataset { kind, shape: Some(start), storage })
            }
            _ => return argument("there is no place for this dataset"),
        };
        if let Body::Dataset(dataset) = &mut self.objects[id].body
            && let (Storage::Chunked(chunks), Some(known)) = (&mut dataset.storage, &mut dataset.shape)
        {
            let added = chunks.add(&mut self.sink, &bytes, shape[0], self.threads);
            // Some of the rows can be there already.
            self.sink.is_broken |= added.is_err();
            added?;
            known[0] += shape[0];
        }
        Ok(())
    }

    /// Gives an attribute to a group or to a dataset. The path of the root is empty.
    pub fn attribute(&mut self, path: &str, name: &str, data: Data<'_>, shape: &[usize]) -> Result<()> {
        let Some(id) = self.find(path)? else { return argument(format!("there is no {path} in this file")) };
        if name.is_empty() || name.contains('\0') {
            return argument("the name of an attribute is empty, or has a zero in it");
        }
        let shape = shape_of(&data, shape)?;
        let (kind, bytes) = self.elements(data, true)?;
        let (kind, space) = (kind.message(), pen::space(shape.as_deref(), false));
        let len = 9 + name.len() + 1 + kind.len() + space.len() + bytes.len();
        let attributes = &mut self.objects[id].attributes;
        if len > MOST_BYTES || attributes.len() >= MOST_BYTES {
            return argument(format!("the attribute {name} has more than 64 KB. Make it a dataset"));
        }
        // The last number says that the name is UTF-8.
        let pen = Pen(vec![3, 0]).u16(name.len() as u16 + 1).u16(kind.len() as u16).u16(space.len() as u16).put(&[1]);
        let message = pen.put(name.as_bytes()).put(&[0]).put(&kind).put(&space).put(&bytes).0;
        match attributes.iter_mut().find(|(known, _)| known == name) {
            Some((_, known)) => *known = message,
            None => attributes.push((name.into(), message)),
        }
        Ok(())
    }

    /// Gives a dataset one more name. Both names lead to the same numbers, which are in the file once.
    pub fn link(&mut self, path: &str, target: &str) -> Result<()> {
        let Some(id) = self.find(target)?.filter(|&id| matches!(self.objects[id].body, Body::Dataset(_))) else {
            return argument(format!("there is no dataset {target} in this file"));
        };
        let (group, name) = self.free(path)?;
        self.objects[id].names += 1;
        self.name(group, name, id);
        Ok(())
    }

    /// Completes the file, and gives it its name.
    pub fn finish(mut self) -> Result<()> {
        self.sink.check()?;
        // What is in a group comes behind it, so its address is known when the group needs it. A dataset can be in groups
        // that come later too, so all of them are first.
        let mut addresses = vec![0; self.objects.len()];
        let objects = std::mem::take(&mut self.objects).into_iter().enumerate().rev();
        let (datasets, groups): (Vec<_>, Vec<_>) = objects.partition(|(_, it)| matches!(it.body, Body::Dataset(_)));
        for (id, object) in datasets.into_iter().chain(groups) {
            let mut messages = match object.body {
                Body::Group { links, .. } => self.links(&links, &addresses)?,
                Body::Dataset(dataset) => self.dataset(*dataset)?,
            };
            if object.names > 1 {
                messages.push((kind::REFERENCE_COUNT, Pen(vec![0]).u32(object.names).0));
            }
            if !object.attributes.is_empty() {
                let count = object.attributes.len() as u16;
                messages.push((kind::ATTRIBUTE_INFO, Pen(vec![0, 1]).u16(count).all(&[NOWHERE; 2]).0));
                messages.extend(object.attributes.into_iter().map(|(_, message)| (kind::ATTRIBUTE, message)));
            }
            addresses[id] = self.sink.add(&pen::object(&messages))?;
        }
        let pen = Pen(b"\x89HDF\r\n\x1a\n\x02\x08\x08\0".to_vec());
        let superblock = pen.all(&[0, NOWHERE, self.sink.len(), addresses[0]]).check();
        self.sink.write_at(&superblock.0, 0)?;
        self.sink.finish()
    }

    fn links(&mut self, links: &[(String, usize)], addresses: &[u64]) -> Result<Vec<(u16, Vec<u8>)>> {
        if links.len() > LISTED {
            let links = links.iter().map(|(name, id)| (name.as_str(), addresses[*id])).collect();
            return Ok(vec![(kind::SYMBOL_TABLE, tree::links(&mut self.sink, links)?)]);
        }
        let info = Pen(vec![0, 1]).all(&[links.len() as u64, NOWHERE, NOWHERE]).0;
        let mut messages = vec![(kind::LINK_INFO, info), (kind::GROUP_INFO, vec![0, 0])];
        for (order, (name, id)) in links.iter().enumerate() {
            // It has a number, UTF-8 in its name, and two bytes for the length of that.
            let pen = Pen(vec![1, 0b1_0101]).u64(order as u64).put(&[1]).u16(name.len() as u16);
            messages.push((kind::LINK, pen.put(name.as_bytes()).u64(addresses[*id]).0));
        }
        Ok(messages)
    }

    fn dataset(&mut self, dataset: Dataset) -> Result<Vec<(u16, Vec<u8>)>> {
        let Dataset { kind, shape, storage } = dataset;
        let can_grow = matches!(&storage, Storage::Chunked(chunks) if chunks.can_grow);
        let mut messages =
            vec![(kind::DATASPACE, pen::space(shape.as_deref(), can_grow)), (kind::DATATYPE, kind.message())];
        // What nobody has written is 0, which is the value without a word about it.
        match storage {
            Storage::Flat { address, bytes } => {
                messages.push((kind::FILL, vec![3, 0x0a]));
                messages.push((kind::LAYOUT, Pen(vec![3, 1]).u64(address).u64(bytes).0));
            }
            Storage::Chunked(chunks) => {
                messages.push((kind::FILL, vec![3, 0x0b]));
                let filters = chunks.filters();
                let (index, shape) = chunks.finish(&mut self.sink, self.threads)?;
                let mut pen = Pen(vec![3, 2, shape.len() as u8 + 1]).u64(index);
                for length in shape {
                    pen = pen.u32(length as u32);
                }
                messages.push((kind::LAYOUT, pen.u32(kind.size() as u32).0));
                messages.extend(filters.map(|filters| (kind::FILTERS, filters)));
            }
        }
        Ok(messages)
    }

    /// The object at a path, if there is one.
    fn find(&self, path: &str) -> Result<Option<usize>> {
        let mut id = 0;
        for name in names(path) {
            let Body::Group { places, .. } = &self.objects[id].body else {
                return argument(format!("{path} goes through a dataset"));
            };
            match places.get(name) {
                Some(&next) => id = next,
                None => return Ok(None),
            }
        }
        Ok(Some(id))
    }

    /// The group at a path, which is made if there is none.
    fn group_at(&mut self, path: &str) -> Result<usize> {
        let mut id = 0;
        for name in names(path) {
            let Body::Group { places, .. } = &self.objects[id].body else {
                return argument(format!("{path} goes through a dataset"));
            };
            id = match places.get(name) {
                Some(&next) => next,
                None => self.put(id, check(name)?, Object::group()),
            };
        }
        match self.objects[id].body {
            Body::Group { .. } => Ok(id),
            Body::Dataset(_) => argument(format!("{path} is a dataset")),
        }
    }

    /// The group for a new dataset, and its name there.
    fn free<'a>(&mut self, path: &'a str) -> Result<(usize, &'a str)> {
        let end = path.trim_end_matches('/');
        let (group, name) = end.rsplit_once('/').unwrap_or(("", end));
        check(name)?;
        if self.find(path)?.is_some() {
            return argument(format!("there is something at {path:?} already"));
        }
        Ok((self.group_at(group)?, name))
    }

    fn add(&mut self, group: usize, name: &str, dataset: Dataset) -> usize {
        self.put(group, name, Object { names: 1, attributes: vec![], body: Body::Dataset(dataset.into()) })
    }

    fn put(&mut self, group: usize, name: &str, object: Object) -> usize {
        let id = self.objects.len();
        self.objects.push(object);
        self.name(group, name, id);
        id
    }

    fn name(&mut self, group: usize, name: &str, id: usize) {
        if let Body::Group { links, places } = &mut self.objects[group].body {
            links.push((name.into(), id));
            places.insert(name.into(), id);
        }
    }

    /// The type and the bytes of elements in the file. Text and lists of any length go there right away.
    fn elements<'a>(&mut self, data: Data<'a>, is_long: bool) -> Result<(Type, Cow<'a, [u8]>)> {
        let kind = type_of(&data, is_long);
        let bytes = match (data, &kind) {
            (Data::Numbers(_, bytes), _) => bytes.into(),
            (Data::Nothing, _) => (&[][..]).into(),
            (Data::Texts(texts), Type::Text(size)) => {
                let mut bytes = vec![0; texts.len() * *size as usize];
                for (text, slot) in texts.iter().zip(bytes.chunks_exact_mut(*size as usize)) {
                    slot[..text.len()].copy_from_slice(text.as_bytes());
                }
                bytes.into()
            }
            (Data::Texts(texts), _) => self.heap(texts.iter().map(|text| (text.len(), text.as_bytes())))?.into(),
            (Data::Lists { offsets, dtype, bytes }, _) => {
                let size = dtype.size();
                let lists = offsets.windows(2).map(|ends| {
                    let (start, end) = (ends[0] as usize, ends[1] as usize);
                    (end - start, &bytes[start * size..end * size])
                });
                self.heap(lists)?.into()
            }
        };
        Ok((kind, bytes))
    }

    /// Puts lists into pieces of a heap, and says for each how many elements it has and where it is.
    fn heap<'a>(&mut self, lists: impl Iterator<Item = (usize, &'a [u8])>) -> Result<Vec<u8>> {
        /// A piece begins a new one when it has so many bytes, or so many lists.
        const FULL: (usize, u16) = (1 << 20, u16::MAX);
        let mut slots = Pen::default();
        let mut piece = Pen::default();
        let mut waiting: Vec<(u32, u16)> = vec![];
        let mut flush = |piece: &mut Pen, waiting: &mut Vec<(u32, u16)>, slots: &mut Pen| {
            if waiting.iter().all(|&(_, index)| index == 0) {
                for (count, _) in waiting.drain(..) {
                    *slots = std::mem::take(slots).u32(count).u64(0).u32(0);
                }
                return Ok(());
            }
            // What is left belongs to object 0. The smallest piece that HDF5 reads has 4096 bytes.
            let size = (16 + piece.0.len() + 16).max(4096);
            let free = size - 16 - piece.0.len();
            let whole = Pen(b"GCOL\x01\0\0\0".to_vec()).u64(size as u64).put(&piece.0).u64(0).u64(free as u64);
            let mut whole = whole.0;
            whole.resize(size, 0);
            let address = self.sink.add(&whole)?;
            for (count, index) in waiting.drain(..) {
                let address = if index > 0 { address } else { 0 };
                *slots = std::mem::take(slots).u32(count).u64(address).u32(index.into());
            }
            piece.0.clear();
            Result::Ok(())
        };
        let mut index = 0;
        for (count, bytes) in lists {
            let Ok(count) = u32::try_from(count) else { return argument("a list is too long") };
            if bytes.is_empty() {
                waiting.push((0, 0));
                continue;
            }
            index += 1;
            piece = piece.u16(index).u16(0).u32(0).u64(bytes.len() as u64).put(bytes).pad();
            waiting.push((count, index));
            if piece.0.len() >= FULL.0 || index == FULL.1 {
                flush(&mut piece, &mut waiting, &mut slots)?;
                index = 0;
            }
        }
        flush(&mut piece, &mut waiting, &mut slots)?;
        Ok(slots.0)
    }
}

/// Bytes at the start of the file, which say where everything else is.
const SUPERBLOCK: u64 = 48;

fn names(path: &str) -> impl Iterator<Item = &str> {
    path.split('/').filter(|name| !name.is_empty())
}

fn check(name: &str) -> Result<&str> {
    if name.is_empty() || name == "." || name.contains('\0') || name.len() > 1 << 15 {
        return argument(format!("{name:?} is no name for a dataset or a group"));
    }
    Ok(name)
}

/// Text has the size of the longest one, unless that takes much more room than the texts, or `is_long` says so.
fn type_of(data: &Data<'_>, is_long: bool) -> Type {
    match data {
        Data::Numbers(dtype, _) => Type::Number(*dtype),
        Data::Nothing => Type::Number(DType::Float64),
        Data::Lists { dtype, .. } => Type::List(*dtype),
        Data::Texts(texts) => {
            let longest = texts.iter().map(|text| text.len()).max().unwrap_or(0).max(1);
            let all: usize = texts.iter().map(|text| text.len() + 32).sum();
            if is_long || longest.saturating_mul(texts.len()) > 2 * all || longest > MOST_BYTES {
                Type::LongText
            } else {
                Type::Text(longest as u32)
            }
        }
    }
}

/// The shape for the file. The elements have to fill it.
fn shape_of(data: &Data<'_>, shape: &[usize]) -> Result<Option<Vec<u64>>> {
    if shape.len() > MOST_AXES {
        return unsupported(format!("HDF5 has at most {MOST_AXES} axes"));
    }
    let count = shape.iter().try_fold(1usize, |count, &length| count.checked_mul(length));
    let found = match data {
        Data::Nothing => return Ok(None),
        Data::Numbers(dtype, bytes) => {
            if !bytes.len().is_multiple_of(dtype.size()) {
                return argument(format!("{} bytes are no whole number of {}", bytes.len(), dtype.name()));
            }
            bytes.len() / dtype.size()
        }
        Data::Texts(texts) => {
            if texts.iter().any(|text| text.contains('\0')) {
                return argument("a text has a zero in it, where it would end in the file");
            }
            texts.len()
        }
        Data::Lists { offsets, dtype, bytes } => {
            let is_right = offsets.first() == Some(&0)
                && offsets.is_sorted()
                && offsets.last().is_some_and(|&end| (end as usize).checked_mul(dtype.size()) == Some(bytes.len()));
            if !is_right {
                return argument("the offsets of the lists do not fit their elements");
            }
            offsets.len() - 1
        }
    };
    if count != Some(found) {
        return argument(format!("{found} elements do not fill the shape {shape:?}"));
    }
    Ok(Some(shape.iter().map(|&length| length as u64).collect()))
}
