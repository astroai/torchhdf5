//! Datasets: what is in them, and how to read it.

use std::borrow::Cow;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::slice::from_ref;
use std::sync::Arc;

use bolide_base::slow::{Timed, WINDOW, is_slow, wait_for_all};
use bolide_base::{DType, Error, Source, pool};

use crate::attribute::Attribute;
use crate::canvas::Canvas;
use crate::columns::{Column, Item, Want, pairs};
use crate::cursor::Cursor;
use crate::datatype::Datatype;
use crate::error::{Result, argument, damaged, unsupported};
use crate::file::{Attributes, File, Object};
use crate::filters::Pipeline;
use crate::heap::{GlobalHeap, LocalHeap};
use crate::join::{Joined, Loaded, Piece, for_files, put_together};
use crate::layout::Layout;
use crate::look::share;
use crate::object::{Header, kind};
use crate::read::{Elements, Race, Storage, Where, first, print, read};
use crate::request::{Axis, Request, apart};
use crate::space::Space;
use crate::store::{Needs, Place, Store};
use crate::sure::until_sure;
use crate::values::{self, Part};
use crate::virtuals::{Mapping, Selection, are_apart};
use crate::write::Type;

/// What the header of a dataset says.
pub struct About {
    pub address: u64,
    /// The version of the file that says so, see [`Store::lasting`](crate::store::Store::lasting).
    version: Option<u64>,
    pub space: Space,
    pub datatype: Datatype,
    /// The tensors that it makes: one, or one for each part of an element.
    pub columns: Vec<Column>,
    pub pipeline: Pipeline,
    layout: Layout,
    race: Race,
    /// The bytes of an element that nobody has written. If there are none, they are zeros.
    fill: Vec<u8>,
    /// What the file calls the fill value. A dataset can have one and say that nothing gets it.
    pub(crate) named_fill: Vec<u8>,
    outside: Outside,
}

/// This is the same for two looks at the same dataset, see [`Store::look`](crate::store::Store::look). An axis that can
/// become longer does not count with its length: some programs add rows all the time, and each length is right for one
/// moment.
impl Hash for About {
    fn hash<H: Hasher>(&self, state: &mut H) {
        let Space { most, is_null, .. } = &self.space;
        (self.address, &self.datatype, most, is_null).hash(state);
    }
}

/// Data that is not where the layout says.
enum Outside {
    /// Files that are not there, or that may not be opened.
    Unreachable(Error),
    Nothing,
    /// In the header itself.
    Memory(Vec<u8>),
    /// In files without any format.
    Files(Segments),
    Mappings(Vec<Mapping>),
    /// In other datasets, one after the other.
    Joined(Joined),
}

#[derive(Clone)]
pub struct Dataset {
    pub file: Arc<File>,
    pub about: Arc<About>,
    /// The path from the root, if one has led to it.
    pub(crate) way: Option<Arc<str>>,
}

/// A column that somebody wants. Without a type, it is the one of the file.
#[derive(Clone, Copy, Debug)]
pub struct Ask {
    pub column: usize,
    pub dtype: Option<DType>,
}

impl Hash for Dataset {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.about.hash(state);
    }
}

impl About {
    pub(crate) fn parse(file: &Arc<File>, address: u64, header: &Header, version: Option<u64>) -> Result<Self> {
        let store = &file.store;
        let body = |kind| match header.find(kind) {
            Some(message) => Ok(Some(message.body(store)?)),
            None => Ok(None),
        };
        let (Some(space), Some(datatype), Some(layout)) =
            (body(kind::DATASPACE)?, body(kind::DATATYPE)?, body(kind::LAYOUT)?)
        else {
            return damaged("a dataset has no shape or no type");
        };
        let mut space = Space::parse(&space, store.sizes)?;
        if let Some(shape) = store.shape_of(address) {
            space.shape = shape;
        }
        let datatype = Datatype::parse(&datatype)?;
        space.check(datatype.size as u64)?;
        let columns = Column::of(&datatype)?;
        let layout = Layout::parse(&layout, store.sizes, &space, datatype.size as u64)?;
        let pipeline = body(kind::FILTERS)?.map(|message| Pipeline::parse(&message)).transpose()?.unwrap_or_default();
        let (value, is_used) = match (body(kind::FILL)?, body(kind::OLD_FILL)?) {
            (Some(message), _) => fill_value(&message)?,
            (None, Some(message)) => (old_fill_value(&message)?, true),
            (None, None) => (None, true),
        };
        let named_fill = match value {
            Some(value) if value.len() == datatype.size => value,
            None => vec![],
            _ => return damaged("the fill value has another type than the dataset"),
        };
        // What is in no part of a virtual dataset has it in any case.
        let fill = if is_used || matches!(layout, Layout::Virtual(_)) { named_fill.clone() } else { vec![] };
        let outside = match (&layout, body(kind::EXTERNAL_FILES)?) {
            (Layout::Compact(bytes), _) => {
                if (bytes.len() as u64) < space.count() * datatype.size as u64 {
                    return damaged("a dataset has fewer bytes than elements");
                }
                Outside::Memory(bytes.clone())
            }
            (Layout::Virtual(Some((heap, index))), _) => {
                let heap = GlobalHeap::open(store, *heap)?;
                let mut mappings = Mapping::parse(heap.get(*index)?, store.sizes)?;
                grow(file, &mut space, &mut mappings)?;
                space.check(datatype.size as u64)?;
                Outside::Mappings(mappings)
            }
            (Layout::Contiguous(_), Some(message)) => match Segments::open(file, &message) {
                Err(error @ (Error::Missing(_) | Error::Forbidden(_))) => Outside::Unreachable(error),
                files => Outside::Files(files?),
            },
            _ => Outside::Nothing,
        };
        let race = Race::default();
        Ok(Self { address, version, space, datatype, columns, pipeline, layout, race, fill, named_fill, outside })
    }

    /// Whether what somebody wants of an older version of this dataset is still there.
    pub(crate) fn has_all_of(&self, old: &About) -> bool {
        self.is_like(old) && self.shape().iter().zip(old.shape()).all(|(now, before)| now >= before)
    }

    /// Whether this can be the same dataset with another shape.
    fn is_like(&self, old: &About) -> bool {
        self.datatype == old.datatype
            && self.space.is_null == old.space.is_null
            && self.shape().len() == old.shape().len()
    }

    pub fn shape(&self) -> &[u64] {
        &self.space.shape
    }

    /// The shape of the chunks in which the data is written.
    pub fn chunks(&self) -> Option<&[u64]> {
        match (&self.layout, &self.outside) {
            (Layout::Chunked(chunks), _) => Some(&chunks.shape),
            (_, Outside::Joined(joined)) => joined.chunks(),
            _ => None,
        }
    }

    /// Whether an element is a number, or an array of them, and there are any.
    pub fn is_plain(&self) -> bool {
        !self.space.is_null
            && matches!(&self.columns[..], [Column { item: Item::Number(_), names, .. }] if names.is_empty())
    }

    /// Whether an element is a complex number with whole parts, which no tensor has.
    pub fn is_pair(&self) -> bool {
        pairs(&self.datatype).is_some()
    }

    /// How many bytes the elements take in the memory of whoever reads all of them.
    pub fn bytes(&self) -> u64 {
        self.space.count().saturating_mul(self.datatype.size as u64)
    }

    /// Where its elements are.
    pub(crate) fn layout(&self) -> &Layout {
        &self.layout
    }

    /// The bytes of an element that nobody has written, or none for zeros.
    pub(crate) fn fill(&self) -> &[u8] {
        &self.fill
    }

    /// Whether all of its elements are in its own file.
    pub(crate) fn is_here(&self) -> bool {
        matches!(self.outside, Outside::Nothing | Outside::Memory(_)) && !matches!(self.layout, Layout::Virtual(_))
    }

    pub fn is_virtual(&self) -> bool {
        matches!(self.layout, Layout::Virtual(_))
    }
}

/// Virtual datasets can have parts without end. They are as long as what is there now.
fn grow(file: &Arc<File>, space: &mut Space, mappings: &mut Vec<Mapping>) -> Result<()> {
    let mut ends: Vec<Option<u64>> = vec![None; space.shape.len()];
    let mut all = vec![];
    for mapping in std::mem::take(mappings) {
        let is_endless = mapping.end(&[u64::MAX; 32]).is_some();
        if is_endless {
            let mapping = mapping.plain();
            // The end of the data in the other dataset is the end here.
            let source = open(file, &mapping)?;
            let shape = source.as_ref().map_or(&[0; 32][..], |source| source.about.shape());
            if let Some((axis, end)) = mapping.end(shape)
                && let Some(known) = ends.get_mut(axis)
            {
                *known = (*known).max(Some(end));
            }
            all.push(mapping);
        } else if mapping.is_numbered() && mapping.here.has_no_end() {
            if let Some((axis, _)) = mapping.block_end(0)
                && let Some(known) = ends.get_mut(axis)
            {
                *known = (*known).max(Some(0));
            }
            // They end before the first one that is not there.
            for i in 0.. {
                let block = mapping.numbered(i);
                if find(file, &block)?.is_none() {
                    break;
                }
                if let Some((axis, end)) = mapping.block_end(i)
                    && let Some(known) = ends.get_mut(axis)
                {
                    *known = (*known).max(Some(end));
                }
                all.push(block);
            }
        } else {
            all.push(mapping.plain());
        }
    }
    for (axis, (length, end)) in space.shape.iter_mut().zip(ends).enumerate() {
        if let Some(end) = end {
            *length = all.iter().map(|mapping| mapping.planned_end(axis)).fold(end, u64::max);
        }
    }
    *mappings = all;
    Ok(())
}

/// The other dataset of a mapping. None means that it is not there, and that this is fine.
fn open(file: &Arc<File>, mapping: &Mapping) -> Result<Option<Dataset>> {
    let found = find(file, mapping)?;
    if found.is_none() && !file.options().fill_missing {
        let Mapping { file, path, .. } = mapping;
        return Err(Error::Missing(format!(
            "this dataset has data of the dataset {path} in the file {file}, which is not there"
        )));
    }
    Ok(found)
}

fn find(file: &Arc<File>, mapping: &Mapping) -> Result<Option<Dataset>> {
    let other = match file.other(&mapping.file) {
        Err(Error::Missing(_)) => return Ok(None),
        other => other?,
    };
    match other.map(|other| other.root().get(&mapping.path)).transpose()?.flatten() {
        Some(Object::Dataset(dataset)) => Ok(Some(dataset)),
        _ => Ok(None),
    }
}

/// The fill value, and whether elements that nobody has written get it.
fn fill_value(message: &[u8]) -> Result<(Option<Vec<u8>>, bool)> {
    const NEVER: u8 = 1;
    let mut cursor = Cursor::new(message);
    let version = cursor.u8()?;
    let (time, has_value) = match version {
        1 | 2 => {
            cursor.skip(1)?;
            (cursor.u8()?, cursor.u8()? != 0)
        }
        3 => {
            let flags = cursor.u8()?;
            (flags >> 2 & 3, flags & 0x20 != 0)
        }
        _ => return unsupported(format!("version {version} of fill values is not known yet")),
    };
    Ok((if has_value { old_fill_value(cursor.rest())? } else { None }, time != NEVER))
}

/// An empty value stands for zeros.
fn old_fill_value(message: &[u8]) -> Result<Option<Vec<u8>>> {
    let mut cursor = Cursor::new(message);
    let len = cursor.u32()?;
    if len == 0 || len == u32::MAX {
        return Ok(None);
    }
    Ok(Some(cursor.take(len as usize)?.to_vec()))
}

/// Parts of files without any format, one after the other.
struct Segments(Vec<(Range<u64>, Timed<bolide_base::File>, u64)>);

impl Segments {
    fn open(file: &Arc<File>, message: &[u8]) -> Result<Self> {
        let sizes = file.store.sizes;
        let mut cursor = Cursor::new(message);
        let version = cursor.u8()?;
        if version != 1 {
            return unsupported(format!("version {version} of the list of files with data is not known yet"));
        }
        cursor.skip(5)?;
        let count = cursor.u16()?;
        let names = LocalHeap::open(&file.store, cursor.place(sizes)?)?;
        let (mut parts, mut start) = (vec![], 0u64);
        for _ in 0..count {
            let name = crate::cursor::text(&names.text(cursor.length(sizes)?)?);
            let (offset, mut len) = (cursor.length(sizes)?, cursor.length(sizes)?);
            let Some(path) = file.locate(&name)? else {
                return Err(Error::Missing(format!("the file {name} with the data is not there")));
            };
            let raw = Timed(bolide_base::File::open(path)?);
            if len == u64::MAX >> (64 - 8 * sizes.length) {
                len = raw.size().saturating_sub(offset);
            }
            let Some(end) = start.checked_add(len) else { return damaged("a file with data is impossibly long") };
            parts.push((start..end, raw, offset));
            start = end;
        }
        Ok(Self(parts))
    }

    /// The same as [`Store::look`](crate::store::Store::look) for these files. `print` makes a number of what `work` has read.
    fn read_whole(&self, mut work: impl FnMut() -> Result<()>, print: impl Fn() -> u64) -> Result<()> {
        let is_quiet = || self.0.iter().all(|(_, raw, _)| raw.0.is_unchanged());
        if is_quiet() {
            let made = work();
            if is_quiet() {
                return made;
            }
        }
        let files: Vec<_> = self.0.iter().map(|(_, raw, _)| &**raw.0.file()).collect();
        until_sure(&files, work, print)
    }
}

impl Source for Segments {
    fn size(&self) -> u64 {
        self.0.last().map_or(0, |part| part.0.end)
    }

    fn read_at(&self, mut out: &mut [u8], mut at: u64) -> Result<()> {
        while !out.is_empty() {
            let i = self.0.partition_point(|part| part.0.end <= at);
            let Some((range, raw, offset)) = self.0.get(i) else {
                return damaged("the files with the data are shorter than the dataset");
            };
            let here = (range.end - at).min(out.len() as u64);
            let (now, later) = out.split_at_mut(here as usize);
            let start = offset.saturating_add(at - range.start);
            raw.read_at(now, start)?;
            (out, at) = (later, at + here);
        }
        Ok(())
    }

    fn prepare(&self, range: Range<u64>) {
        let first = self.0.partition_point(|part| part.0.end <= range.start);
        for (part, raw, offset) in self.0[first..].iter().take_while(|part| part.0.start < range.end) {
            let (start, end) = (range.start.max(part.start), range.end.min(part.end));
            raw.prepare(offset.saturating_add(start - part.start)..offset.saturating_add(end - part.start));
        }
    }
}

/// Bytes that are in memory already.
struct Memory<'a>(&'a [u8]);

impl Source for Memory<'_> {
    fn size(&self) -> u64 {
        self.0.len() as u64
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        match self.view(at..at.saturating_add(out.len() as u64)) {
            Some(bytes) => {
                out.copy_from_slice(bytes);
                Ok(())
            }
            None => damaged("a dataset has fewer bytes than elements"),
        }
    }

    fn view(&self, range: Range<u64>) -> Option<&[u8]> {
        self.0.get(usize::try_from(range.start).ok()?..usize::try_from(range.end).ok()?)
    }
}

impl Dataset {
    /// Datasets of the same kind one after the other on their first axis, as if they were one. The attributes are those of
    /// the first one.
    pub fn join(pieces: Vec<Piece>) -> Result<Dataset> {
        let (joined, first) = Joined::new(pieces)?;
        let about = &*first.about;
        let mut shape = about.space.shape.clone();
        shape[0] = joined.len();
        let space = Space { most: shape.iter().copied().map(Some).collect(), shape, is_null: false };
        space.check(about.datatype.size as u64)?;
        let about = About {
            address: about.address,
            version: about.version,
            space,
            datatype: about.datatype.clone(),
            columns: about.columns.clone(),
            pipeline: about.pipeline.clone(),
            layout: Layout::Contiguous(None),
            race: Race::default(),
            fill: vec![],
            named_fill: vec![],
            outside: Outside::Joined(joined),
        };
        Ok(Dataset { file: first.file, about: Arc::new(about), way: first.way })
    }

    /// Whether the file is still the version that says all this about the dataset.
    pub(crate) fn is_current(&self) -> bool {
        let version = self.about.version;
        version.is_some() && version == self.file.store.lasting()
    }

    /// The dataset as the file has it now, for whoever looks at the file. It may have become longer.
    pub(crate) fn now(&self) -> Result<Cow<'_, Dataset>> {
        self.now_if(About::has_all_of)
    }

    fn now_if(&self, is_fine: impl FnOnce(&About, &About) -> bool) -> Result<Cow<'_, Dataset>> {
        if self.joined().is_some() || self.is_current() {
            return Ok(Cow::Borrowed(self));
        }
        let About { address, version, .. } = *self.about;
        let address = self.file.address_now(address, self.way.as_ref(), version)?;
        match self.file.at(address)? {
            Object::Dataset(now) if is_fine(&now.about, &self.about) => {
                Ok(Cow::Owned(Dataset { way: self.way.clone(), ..now }))
            }
            _ => {
                let name = self.way.as_deref().unwrap_or("this dataset");
                Err(Error::File(format!("another program has made something else of {name}. Open it again")))
            }
        }
    }

    pub(crate) fn joined(&self) -> Option<&Joined> {
        match &self.about.outside {
            Outside::Joined(joined) => Some(joined),
            _ => None,
        }
    }

    /// How many rows it has of each dataset, if it is made of several.
    pub fn lengths(&self) -> Option<Vec<u64>> {
        self.joined().map(Joined::lengths)
    }

    /// All rows in pieces of about so many, which begin and end where chunks do, so that nothing is decoded twice.
    pub fn spans(&self, rows: u64) -> Vec<Range<u64>> {
        let parts = match (self.joined(), self.about.shape()) {
            (Some(joined), _) => joined.spans().collect(),
            (None, []) => vec![],
            (None, &[length, ..]) => vec![(0..length, self.about.chunks().map_or(1, |shape| shape[0]))],
        };
        let mut spans = vec![];
        for (part, chunk) in parts {
            let step = rows.div_ceil(chunk).max(1).saturating_mul(chunk);
            let mut start = part.start;
            while start < part.end {
                let end = start.saturating_add(step).min(part.end);
                spans.push(start..end);
                start = end;
            }
        }
        spans
    }

    /// The value of an element that nobody has written: one part, or one for each column.
    pub fn fill_value(&self) -> Result<Vec<Part>> {
        let About { datatype, named_fill: fill, .. } = &*self.about;
        let data = if fill.is_empty() { vec![0; datatype.size] } else { fill.clone() };
        let space = Space { shape: vec![], most: vec![], is_null: false };
        self.file.store.look(|| {
            Attribute { space: space.clone(), datatype: datatype.clone(), data: data.clone() }.load(&self.file.store)
        })
    }

    /// Its type as the file has it, for another dataset that gets the same one.
    pub fn kind(&self) -> Result<Type> {
        let store = &self.file.store;
        let message = store.look(|| {
            let header = Header::read(store, self.now()?.about.address)?;
            header.find(kind::DATATYPE).map_or_else(|| damaged("a dataset has no type"), |message| message.body(store))
        })?;
        Ok(Type::Known(message, self.about.datatype.size))
    }

    /// The parts of a virtual dataset, as the file has them.
    #[cfg_attr(not(feature = "python"), expect(dead_code, reason = "only Python shows them"))]
    pub(crate) fn mappings(&self) -> Result<Vec<Mapping>> {
        let store = &self.file.store;
        store.look(|| match self.now()?.about.layout {
            Layout::Virtual(Some((heap, index))) => {
                Mapping::parse(GlobalHeap::open(store, heap)?.get(index)?, store.sizes)
            }
            _ => Ok(vec![]),
        })
    }

    /// The same dataset as the file has it now, which can be longer or shorter.
    pub fn refreshed(&self) -> Result<Dataset> {
        self.file.store.look(|| Ok(self.now_if(About::is_like)?.into_owned()))
    }

    pub fn attributes(&self) -> Attributes {
        let About { address, version, .. } = *self.about;
        Attributes { file: self.file.clone(), address, version, way: self.way.clone() }
    }

    /// Fills one canvas for each column that somebody asks for.
    pub(crate) fn read(
        &self,
        requests: &[Request],
        asks: &[Ask],
        canvases: &[Canvas<'_>],
        threads: Option<usize>,
    ) -> Result<()> {
        let mut wants = vec![];
        for ask in asks {
            let Some(column) = self.about.columns.get(ask.column) else { return argument("there is no such column") };
            wants.push(Want::new(column, ask.dtype)?);
        }
        let read = |now: &Dataset| match &now.about.outside {
            Outside::Joined(joined) => joined.each(now, requests, threads, |dataset, wanted, threads| {
                dataset.read(wanted, asks, canvases, Some(threads))
            }),
            Outside::Mappings(mappings) => now.gather(mappings, requests, asks, &wants, canvases, threads),
            _ => now.read_wants(requests, &wants, canvases, threads),
        };
        self.look(read, || print(self.about.shape(), requests, &wants, canvases))
    }

    /// Calls `read` with the dataset as the file has it now, see [`Store::look`](crate::store::Store::look). `print` makes
    /// a number of what it has read.
    fn look(&self, read: impl Fn(&Dataset) -> Result<()>, print: impl Fn() -> u64) -> Result<()> {
        self.look_by(|| read(&*self.now()?), |()| print())
    }

    /// The same for any answer.
    pub(crate) fn look_by<T>(&self, work: impl FnMut() -> Result<T>, print: impl Fn(&T) -> u64) -> Result<T> {
        match self.joined() {
            Some(joined) => Store::look_at_all(&joined.stores(), work, print),
            None => self.file.store.look_by(self.needs(), work, print),
        }
    }

    fn needs(&self) -> Needs {
        match self.about.outside {
            Outside::Nothing => Needs::Elements(self.about.address),
            _ => Needs::Everything,
        }
    }

    /// Writes what waits in memory of what this dataset reads.
    pub(crate) fn settle(&self) -> Result<()> {
        match self.joined() {
            Some(joined) => joined.stores().iter().try_for_each(|store| store.settle(Needs::Everything)),
            None => self.file.store.settle(self.needs()),
        }
    }

    /// The files of which an answer has to be of one version.
    #[cfg_attr(not(feature = "python"), expect(dead_code, reason = "only samples have several datasets"))]
    pub(crate) fn stores(&self) -> Vec<&Store> {
        self.joined().map_or_else(|| vec![&self.file.store], Joined::stores)
    }

    /// Reads pairs of whole numbers as complex numbers of this type.
    pub(crate) fn read_pairs(
        &self,
        requests: &[Request],
        dtype: DType,
        canvas: &Canvas<'_>,
        threads: Option<usize>,
    ) -> Result<()> {
        let part = match dtype {
            DType::Complex64 => DType::Float32,
            DType::Complex128 => DType::Float64,
            _ => return argument("pairs of numbers become complex numbers"),
        };
        let Some(column) = pairs(&self.about.datatype) else { return argument("these are no pairs of whole numbers") };
        let want = Want::new(&column, Some(part))?;
        let (wants, canvases) = (from_ref(&want), from_ref(canvas));
        let read = |now: &Dataset| match &now.about.outside {
            Outside::Joined(joined) => joined.each(now, requests, threads, |dataset, wanted, threads| {
                dataset.read_pairs(wanted, dtype, canvas, Some(threads))
            }),
            _ => now.read_wants(requests, wants, canvases, threads),
        };
        self.look(read, || print(self.about.shape(), requests, wants, canvases))
    }

    /// Reads whole elements as the file has them.
    pub(crate) fn read_raw(&self, requests: &[Request], canvas: &Canvas<'_>, threads: Option<usize>) -> Result<()> {
        let want = Want::whole(self.about.datatype.size);
        let (wants, canvases) = (from_ref(&want), from_ref(canvas));
        let read = |now: &Dataset| match &now.about.outside {
            Outside::Joined(joined) => joined.each(now, requests, threads, |dataset, wanted, threads| {
                dataset.read_raw(wanted, canvas, Some(threads))
            }),
            _ => now.read_wants(requests, wants, canvases, threads),
        };
        self.look(read, || print(self.about.shape(), requests, wants, canvases))
    }

    /// Says that it is needed soon, or the first part of it, if that is one place in a file.
    pub(crate) fn prepare(&self) {
        if is_slow()
            && let Some(range) = self.place()
        {
            self.file.store.source().prepare(range.start..range.end.min(range.start + WINDOW));
        }
    }

    /// Where all of it is, if that is one place in its file.
    pub(crate) fn place(&self) -> Option<Range<u64>> {
        let about = &*self.about;
        let (Outside::Nothing, Layout::Contiguous(Some(address))) = (&about.outside, &about.layout) else {
            return None;
        };
        let start = self.file.store.position(*address, about.bytes()).ok()?;
        Some(start..start + about.bytes())
    }

    /// The same elements with a single axis, if they are in one place in the file.
    pub(crate) fn as_line(&self) -> Option<Dataset> {
        self.place()?;
        let About { address, version, space, datatype, columns, pipeline, layout, .. } = &*self.about;
        let count = space.count();
        let about = About {
            address: *address,
            version: *version,
            space: Space { shape: vec![count], most: vec![Some(count)], is_null: false },
            datatype: datatype.clone(),
            columns: columns.clone(),
            pipeline: pipeline.clone(),
            layout: layout.clone(),
            race: Race::default(),
            fill: vec![],
            named_fill: vec![],
            outside: Outside::Nothing,
        };
        Some(Dataset { file: self.file.clone(), about: Arc::new(about), way: None })
    }

    fn read_wants(
        &self,
        requests: &[Request],
        wants: &[Want],
        canvases: &[Canvas<'_>],
        threads: Option<usize>,
    ) -> Result<()> {
        let read = || self.read_once(requests, wants, canvases, threads);
        match &self.about.outside {
            Outside::Files(files) => files.read_whole(read, || print(self.about.shape(), requests, wants, canvases)),
            _ => read(),
        }
    }

    fn read_once(
        &self,
        requests: &[Request],
        wants: &[Want],
        canvases: &[Canvas<'_>],
        threads: Option<usize>,
    ) -> Result<()> {
        let about = &*self.about;
        let store = &self.file.store;
        let mut memory = None;
        let kept = if self.file.options().cache { store.chunks() } else { None };
        let storage = match (&about.outside, &about.layout) {
            (Outside::Memory(bytes), _) => Storage::Flat(memory.insert(Memory(bytes)), 0, Where::Anywhere),
            (Outside::Files(files), _) => Storage::Flat(files, 0, Where::Anywhere),
            (Outside::Unreachable(error), _) => return Err(error.clone()),
            (Outside::Mappings(_) | Outside::Joined(_), _) => {
                return unsupported("this kind of elements in a virtual dataset");
            }
            (_, Layout::Contiguous(Some(address))) => {
                let bytes = about.space.count() * about.datatype.size as u64;
                let place = match (&store.place, store.disk()) {
                    (Place::Far(remote), _) => Where::Far(&**remote),
                    (_, Some(disk)) => Where::Disk(disk, store.is_near()),
                    _ => Where::Anywhere,
                };
                Storage::Flat(store.source(), store.position(*address, bytes)?, place)
            }
            (_, Layout::Chunked(chunks)) => Storage::Chunked {
                store,
                owner: about.address,
                chunks,
                pipeline: &about.pipeline,
                race: &about.race,
                kept: kept.as_deref(),
            },
            _ => Storage::Nowhere,
        };
        self.elements(storage, requests, wants, canvases, threads)
    }

    /// Where the first byte of a box is in the file, if the bytes of all elements lie there one after the other. 0 is
    /// right for all others.
    pub(crate) fn begins_at(&self, requests: &[Request]) -> u64 {
        let About { layout, space, datatype, outside, .. } = &*self.about;
        match (layout, outside, requests) {
            (Layout::Contiguous(Some(address)), Outside::Nothing, [request]) => {
                let before = first(request, &space.shape).saturating_mul(datatype.size as u64);
                self.file.store.position(address.saturating_add(before), 0).unwrap_or(0)
            }
            _ => 0,
        }
    }

    fn elements(
        &self,
        storage: Storage<'_>,
        requests: &[Request],
        wants: &[Want],
        canvases: &[Canvas<'_>],
        threads: Option<usize>,
    ) -> Result<()> {
        let About { space, datatype, fill, .. } = &*self.about;
        read(&Elements { storage, shape: &space.shape, size: datatype.size, fill }, requests, wants, canvases, threads)
    }

    /// Reads a virtual dataset out of all others that have a part of it.
    fn gather(
        &self,
        mappings: &[Mapping],
        requests: &[Request],
        asks: &[Ask],
        wants: &[Want],
        canvases: &[Canvas<'_>],
        threads: Option<usize>,
    ) -> Result<()> {
        let requests = &apart(requests)[..];
        let parts = self.needed(mappings, requests)?;
        // Some elements can be in no part, and some in several. Then the last one counts.
        let count = |requests: &[Request]| requests.iter().map(Request::count).sum::<usize>();
        let are_apart = are_apart(mappings);
        if !are_apart || parts.iter().map(|part| count(&part.1)).sum::<usize>() < count(requests) {
            self.elements(Storage::Nowhere, requests, wants, canvases, threads)?;
        }
        let mut jobs = vec![];
        for (source, needed) in &parts {
            jobs.push((source, needed, source.like(self, asks, false)?));
        }
        let threads = threads.unwrap_or_else(pool::available);
        if jobs.len() < threads || !are_apart {
            return jobs
                .iter()
                .try_for_each(|(source, needed, asks)| source.read(needed, asks, canvases, Some(threads)));
        }
        let read = |i: usize| {
            let (source, needed, asks) = &jobs[i];
            source.read(needed, asks, canvases, Some(1))
        };
        if self.file.store.is_waiting() {
            return wait_for_all(jobs.len(), share(read)).map(drop);
        }
        pool::try_run(jobs.len(), threads, share(read))
    }

    /// What these boxes of a virtual dataset want of which other dataset.
    fn needed(&self, mappings: &[Mapping], requests: &[Request]) -> Result<Vec<(Dataset, Vec<Request>)>> {
        let is_needed = |mapping: &&Mapping| {
            mapping.here != Selection::Nothing && requests.iter().any(|request| mapping.touches(request))
        };
        let needed_ones: Vec<&Mapping> = mappings.iter().filter(is_needed).collect();
        let sources = self.file.each(needed_ones.len(), |i| open(&self.file, needed_ones[i]))?;
        let mut parts: Vec<(Dataset, Vec<Request>)> = vec![];
        for (mapping, source) in needed_ones.into_iter().zip(sources) {
            let Some(source) = source else { continue };
            let mut needed = vec![];
            for request in requests {
                needed.extend(mapping.requests(request, self.about.shape(), source.about.shape())?);
            }
            if !needed.is_empty() {
                parts.push((source, needed));
            }
        }
        Ok(parts)
    }

    /// Reads columns of a virtual dataset that are not all numbers. What stands for a text or a list leads into the file
    /// where it is, so each part is read on its own, and all of it is put in order then.
    pub(crate) fn load_parts(
        &self,
        requests: &[Request],
        shape: &[usize],
        asks: &[Ask],
        threads: Option<usize>,
    ) -> Result<Vec<Part>> {
        let requests = &apart(requests)[..];
        let parts = match &self.about.outside {
            Outside::Mappings(mappings) => self.needed(mappings, requests)?,
            _ => vec![],
        };
        // An element that is in no part has the fill value.
        let is_empty = self.about.space.count() == 0;
        let one = self.about.shape().iter().map(|_| Axis::Range { start: 0, step: 1, count: 1 }).collect();
        let (one, count) = ([Request::new(one)], if is_empty { 0 } else { 1 });
        let requests = if is_empty { &[][..] } else { &one };
        let load = |canvases: &[Canvas<'_>]| {
            let wants = asks.iter().map(|ask| Want::new(&self.about.columns[ask.column], ask.dtype));
            let wants = wants.collect::<Result<Vec<_>>>()?;
            self.elements(Storage::Nowhere, requests, &wants, canvases, Some(1))
        };
        let fill = values::load(&self.file.store, &self.about.columns, asks, &[count], 0, Some(1), load)?;
        let mut found = vec![Loaded { places: vec![], parts: fill, is_same_file: true }];
        let threads = threads.unwrap_or_else(pool::available);
        found.extend(for_files(parts.len(), |i| {
            let (source, wanted) = &parts[i];
            Loaded::new(self, source, wanted, &source.like(self, asks, true)?, threads.div_ceil(parts.len()))
        })?);
        put_together(self, &found, shape, asks)
    }

    /// The same columns as in another dataset, with the types that they have there. With `is_whole`, its texts and lists come
    /// as well, and not only what leads to them.
    fn like(&self, virtual_one: &Dataset, asks: &[Ask], is_whole: bool) -> Result<Vec<Ask>> {
        let is_text = |item: &Item| matches!(item, Item::Text(_) | Item::LongText);
        let (own, others) = (&self.about.columns, &virtual_one.about.columns);
        let find = |ask: &Ask| {
            let wanted = &others[ask.column];
            let place = own.iter().position(|column| column.names == wanted.names);
            let Some(column) = place.filter(|&i| own[i].shape().eq(wanted.shape())) else {
                return unsupported("a part of a virtual dataset has another type than the dataset");
            };
            match (&own[column].item, &wanted.item) {
                (Item::Number(_), Item::Number(number)) => {
                    let dtype = ask.dtype.map_or_else(|| number.dtype(), Ok)?;
                    Ok(Ask { column, dtype: Some(dtype) })
                }
                (Item::List(_), Item::List(_)) if is_whole => Ok(Ask { column, dtype: None }),
                (one, other) if is_whole && (one == other || is_text(one) && is_text(other)) => {
                    Ok(Ask { column, dtype: None })
                }
                _ => unsupported("a part of a virtual dataset has another type than the dataset"),
            }
        };
        asks.iter().map(find).collect()
    }
}

/// Makes tensors of elements that are in memory, as the file has them.
pub(crate) fn read_bytes(
    datatype: &Datatype,
    columns: &[Column],
    data: &[u8],
    shape: &[u64],
    canvases: &[Canvas<'_>],
) -> Result<()> {
    let wants = columns.iter().map(|column| Want::new(column, None)).collect::<Result<Vec<_>>>()?;
    let elements =
        Elements { storage: Storage::Flat(&Memory(data), 0, Where::Anywhere), shape, size: datatype.size, fill: &[] };
    read(&elements, &[whole(shape)], &wants, canvases, None)
}

/// All elements of a dataset.
pub fn whole(shape: &[u64]) -> Request {
    let axes = shape.iter().map(|&length| Axis::Range { start: 0, step: 1, count: length as usize }).collect();
    Request::new(axes)
}
