//! Writes new files, which every HDF5 library since version 1.8 can read.
//!
//! The numbers go to the file at once, and what describes them at the end. The file only gets its name when it is
//! complete, so nobody ever sees a part of it, and another file with this name stays until then.

mod elements;
mod out;
mod pack;
mod pen;
mod sink;
mod tree;

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;

use crate::datatype::Datatype;
use crate::error::{Result, argument, unsupported};
use crate::object::kind;
pub use elements::{Data, Field};
use out::Out;
pub use pack::{Codec, Packing, Split};
pub use pen::Type;
use pen::{NOWHERE, Pen};
use sink::Sink;

/// The most axes of a dataset.
const MOST_AXES: usize = 32;
/// The most links that are a plain list, in the order in which they came. More go into a table, which is sorted.
const LISTED: usize = 1024;
/// The most bytes of a message, and so of an attribute.
const MOST_BYTES: usize = u16::MAX as usize;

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
    /// The names of what is in it, in the order in which they came, and where each of them is among these.
    Group {
        links: Vec<(String, Link)>,
        places: HashMap<String, usize>,
    },
    Dataset(Box<Dataset>),
}

/// Where a name leads.
#[derive(Clone, Debug)]
enum Link {
    /// The number of an object of the new file.
    Object(usize),
    Path(String),
    Other {
        file: String,
        path: String,
    },
}

struct Dataset {
    /// The message about its type, and what that says.
    kind: Vec<u8>,
    datatype: Datatype,
    /// None has no elements.
    shape: Option<Vec<u64>>,
    /// How long the axes can get, if one of them can grow.
    most: Option<Vec<Option<u64>>>,
    fill: Option<Vec<u8>>,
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

    fn dataset(dataset: Dataset) -> Self {
        Self { names: 1, attributes: vec![], body: Body::Dataset(dataset.into()) }
    }
}

impl Writer {
    /// Begins a file. Unless `replace` is true, there must not be one with this name.
    pub fn create(path: impl AsRef<Path>, replace: bool, threads: Option<usize>) -> Result<Self> {
        let mut sink = Sink::create(path.as_ref(), replace)?;
        sink.aligned(SUPERBLOCK, 8);
        Ok(Self { sink, objects: vec![Object::group()], threads })
    }

    /// Makes a group, and those that it is in, unless they are there.
    pub fn group(&mut self, path: &str) -> Result<()> {
        self.group_at(path).map(|_| ())
    }

    /// Makes a dataset with these elements. The groups in front of its name are made as well.
    pub fn write(&mut self, path: &str, data: Data<'_>, shape: &[usize], packing: &Packing) -> Result<()> {
        self.free(path)?;
        let shape = shape_of(&data, shape)?;
        let kind = packing.kind.clone().map_or_else(|| data.kind(packing.most.is_some()), Ok)?;
        self.put_dataset(path, kind, shape, Some(data), packing)
    }

    /// Makes a dataset without elements, or one in which nobody has written them. `packing` has to say what they are.
    /// [`Writer::append`] adds some at its end if it can grow.
    pub fn declare(&mut self, path: &str, shape: &[usize], packing: &Packing) -> Result<()> {
        self.free(path)?;
        let Some(kind) = packing.kind.clone() else { return argument("a dataset without elements needs a type") };
        check_axes(shape.len())?;
        self.put_dataset(path, kind, Some(shape.iter().map(|&length| length as u64).collect()), None, packing)
    }

    fn put_dataset(
        &mut self,
        path: &str,
        kind: Type,
        shape: Option<Vec<u64>>,
        data: Option<Data<'_>>,
        packing: &Packing,
    ) -> Result<()> {
        let message = kind.message();
        let datatype = Datatype::parse(&message)?;
        let threads = self.threads;
        if packing.fill.as_ref().is_some_and(|fill| fill.len() != datatype.size) {
            return argument("the fill value has another type than the dataset");
        }
        let limits = packing.limits(shape.as_deref().unwrap_or(&[]))?;
        let count = shape.as_ref().map_or(0, |shape| shape.iter().product::<u64>());
        let bytes: Cow<'_, [u8]> = match &data {
            Some(data) => elements::encode(data, &datatype, count as usize, &mut self.sink)?,
            None => (&[][..]).into(),
        };
        let mut most = None;
        let storage = match &shape {
            Some(shape) if packing.is_chunked(shape, &limits) => {
                let chunk = packing.chunk(shape, &limits, datatype.size)?;
                let fill = packing.fill.as_deref().unwrap_or(&[]);
                let mut chunks = pack::Chunks::new(&kind, &shape[1..], chunk, packing, fill);
                if data.is_some() {
                    chunks.add(&mut self.sink, &bytes, shape[0], threads)?;
                }
                most = Some(limits);
                Storage::Chunked(chunks)
            }
            _ => {
                let len = count * datatype.size as u64;
                // Large ones begin at a page, so that others can map them.
                let unit = if len >= 4096 { 4096 } else { 64 };
                let address = if data.is_some() && len > 0 { self.sink.aligned(len, unit) } else { NOWHERE };
                if address != NOWHERE {
                    self.sink.write_long(&bytes, address, threads)?;
                }
                Storage::Flat { address, bytes: len }
            }
        };
        let most = most.filter(|_| packing.most.is_some());
        let dataset = Dataset { kind: message, datatype, shape, most, fill: packing.fill.clone(), storage };
        let (group, name) = self.free(path)?;
        self.put(group, name, Object::dataset(dataset));
        Ok(())
    }

    /// Adds elements at the end of the first axis. The first call makes the dataset, and says how it is packed.
    pub fn append(&mut self, path: &str, data: Data<'_>, shape: &[usize], packing: &Packing) -> Result<()> {
        let Some(shape) = shape_of(&data, shape)?.filter(|shape| !shape.is_empty()) else {
            return argument("what is appended needs an axis along which it can grow");
        };
        let id = match self.find(path)? {
            Some(id) => id,
            None => {
                let start: Vec<usize> =
                    [0].into_iter().chain(shape[1..].iter().map(|&length| length as usize)).collect();
                let limits = || [None].into_iter().chain(shape[1..].iter().copied().map(Some)).collect();
                let packing = Packing {
                    kind: Some(packing.kind.clone().map_or_else(|| data.kind(true), Ok)?),
                    most: Some(packing.most.clone().unwrap_or_else(limits)),
                    ..packing.clone()
                };
                self.declare(path, &start, &packing)?;
                self.objects.len() - 1
            }
        };
        let Body::Dataset(dataset) = &mut self.objects[id].body else {
            return argument(format!("{path} is a group"));
        };
        let (Storage::Chunked(chunks), Some(known), Some([most, ..])) =
            (&mut dataset.storage, &mut dataset.shape, dataset.most.as_deref())
        else {
            return argument(format!("{path} was written at once, and cannot grow"));
        };
        if known[1..] != shape[1..] {
            return argument(format!(
                "rows with the shape {:?} do not fit {path}, which has {:?}",
                &shape[1..],
                &known[1..]
            ));
        }
        if most.is_some_and(|most| known[0] + shape[0] > most) {
            return argument(format!("{path} cannot get longer than {}", most.unwrap_or(0)));
        }
        let count = shape.iter().product::<u64>() as usize;
        let bytes = elements::encode(&data, &dataset.datatype, count, &mut self.sink)?;
        let added = chunks.add(&mut self.sink, &bytes, shape[0], self.threads);
        // Some of the rows can be there already.
        self.sink.is_broken |= added.is_err();
        added?;
        known[0] += shape[0];
        Ok(())
    }

    /// Gives an attribute to a group or to a dataset. The path of the root is empty.
    pub fn attribute(&mut self, path: &str, name: &str, data: Data<'_>, shape: &[usize]) -> Result<()> {
        let Some(id) = self.find(path)? else { return argument(format!("there is no {path} in this file")) };
        if name.is_empty() || name.contains('\0') {
            return argument("the name of an attribute is empty, or has a zero in it");
        }
        let shape = shape_of(&data, shape)?;
        let kind = data.kind(true)?.message();
        let count = shape.as_ref().map_or(0, |shape| shape.iter().product::<u64>());
        let bytes = elements::encode(&data, &Datatype::parse(&kind)?, count as usize, &mut self.sink)?;
        let space = pen::space(shape.as_deref(), None);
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
        self.name(group, name, Link::Object(id));
        Ok(())
    }

    /// Makes a name that leads to another path. There may be nothing.
    pub fn link_to_path(&mut self, path: &str, target: &str) -> Result<()> {
        let (group, name) = self.free(path)?;
        self.name(group, name, Link::Path(check_target(target)?.into()));
        Ok(())
    }

    /// Makes a name that leads to a path in another file.
    pub fn link_to_file(&mut self, path: &str, file: &str, target: &str) -> Result<()> {
        let (group, name) = self.free(path)?;
        let (file, path) = (check_target(file)?.into(), check_target(target)?.into());
        self.name(group, name, Link::Other { file, path });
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

    fn links(&mut self, links: &[(String, Link)], addresses: &[u64]) -> Result<Vec<(u16, Vec<u8>)>> {
        // A table has no place for links to other files.
        if links.len() > LISTED && !links.iter().any(|(_, link)| matches!(link, Link::Other { .. })) {
            let entry = |(name, link): &'_ (String, Link)| match link {
                Link::Object(id) => (name.clone(), Ok(addresses[*id])),
                Link::Path(path) | Link::Other { path, .. } => (name.clone(), Err(path.clone())),
            };
            return Ok(vec![(kind::SYMBOL_TABLE, tree::links(&mut self.sink, links.iter().map(entry).collect())?)]);
        }
        let info = Pen(vec![0, 1]).all(&[links.len() as u64, NOWHERE, NOWHERE]).0;
        let mut messages = vec![(kind::LINK_INFO, info), (kind::GROUP_INFO, vec![0, 0])];
        for (order, (name, link)) in links.iter().enumerate() {
            let target = match link {
                Link::Object(id) => pen::Target::Object(addresses[*id]),
                Link::Path(path) => pen::Target::Path(path),
                Link::Other { file, path } => pen::Target::Other(file, path),
            };
            messages.push((kind::LINK, pen::link(name, &target, Some(order as u64))));
        }
        Ok(messages)
    }

    fn dataset(&mut self, dataset: Dataset) -> Result<Vec<(u16, Vec<u8>)>> {
        let Dataset { kind, datatype, shape, most, fill, storage } = dataset;
        let space = pen::space(shape.as_deref(), most.as_deref());
        let mut messages = vec![(kind::DATASPACE, space), (kind::DATATYPE, kind)];
        match storage {
            Storage::Flat { address, bytes } => {
                messages.push((kind::FILL, pen::fill(fill.as_deref(), false)));
                messages.push((kind::LAYOUT, pen::flat(address, bytes)));
            }
            Storage::Chunked(chunks) => {
                messages.push((kind::FILL, pen::fill(fill.as_deref(), true)));
                let filters = chunks.filters();
                let (index, shape) = chunks.finish(&mut self.sink, self.threads)?;
                messages.push((kind::LAYOUT, pen::chunked(index, &shape, datatype.size)));
                messages.extend(filters.map(|filters| (kind::FILTERS, filters)));
            }
        }
        Ok(messages)
    }

    /// The object at a path, if there is one.
    fn find(&self, path: &str) -> Result<Option<usize>> {
        let mut id = 0;
        for name in names(path) {
            match self.link_at(id, path, name)? {
                Some(Link::Object(next)) => id = *next,
                Some(_) => return argument(format!("{path} is a link, or goes through one")),
                None => return Ok(None),
            }
        }
        Ok(Some(id))
    }

    /// The link with this name in a group. `path` is for a message.
    fn link_at(&self, group: usize, path: &str, name: &str) -> Result<Option<&Link>> {
        match &self.objects[group].body {
            Body::Group { links, places } => Ok(places.get(name).map(|&at| &links[at].1)),
            Body::Dataset(_) => argument(format!("{path} goes through a dataset")),
        }
    }

    /// The group at a path, which is made if there is none.
    fn group_at(&mut self, path: &str) -> Result<usize> {
        let mut id = 0;
        for name in names(path) {
            id = match self.link_at(id, path, name)? {
                Some(Link::Object(next)) => *next,
                Some(_) => return argument(format!("{path} is a link, or goes through one")),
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
        if let Some(id) = self.find(group)?
            && self.link_at(id, path, name)?.is_some()
        {
            return argument(format!("there is something at {path:?} already"));
        }
        Ok((self.group_at(group)?, name))
    }

    fn put(&mut self, group: usize, name: &str, object: Object) -> usize {
        let id = self.objects.len();
        self.objects.push(object);
        self.name(group, name, Link::Object(id));
        id
    }

    fn name(&mut self, group: usize, name: &str, link: Link) {
        if let Body::Group { links, places } = &mut self.objects[group].body {
            places.insert(name.into(), links.len());
            links.push((name.into(), link));
        }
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

fn check_target(path: &str) -> Result<&str> {
    if path.is_empty() || path.contains('\0') || path.len() > MOST_BYTES / 2 {
        return argument(format!("a link cannot lead to {path:?}"));
    }
    Ok(path)
}

fn check_axes(axes: usize) -> Result<()> {
    if axes > MOST_AXES { unsupported(format!("HDF5 has at most {MOST_AXES} axes")) } else { Ok(()) }
}

/// The shape for the file, or None if there is not even one element. The elements have to fill it.
fn shape_of(data: &Data<'_>, shape: &[usize]) -> Result<Option<Vec<u64>>> {
    check_axes(shape.len())?;
    if let Data::Nothing = data {
        return Ok(None);
    }
    let found = data.count(1)?;
    if shape.iter().try_fold(1usize, |count, &length| count.checked_mul(length)) != Some(found) {
        return argument(format!("{found} elements do not fill the shape {shape:?}"));
    }
    Ok(Some(shape.iter().map(|&length| length as u64).collect()))
}
