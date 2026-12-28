//! Everything that a dataset or an attribute can have, in memory: tensors of numbers, texts, lists and references.

use std::cell::RefCell;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

use bolide_base::lock::Lock;
use bolide_base::slow::{WINDOW, is_slow, wait_for_all};
use bolide_base::{Array, DType, pool, steady};

use crate::attribute::Attribute;
use crate::canvas::Canvas;
use crate::columns::{Column, Item, Want};
use crate::convert::Converter;
use crate::cursor::Cursor;
use crate::dataset::{Ask, Dataset, whole};
use crate::datatype::{Datatype, Padding};
use crate::error::{Error, Result, argument, damaged, unsupported};
use crate::hash::Map;
use crate::heap::{GlobalHeap, GlobalHeaps};
use crate::look::share;
use crate::request::{Request, in_a_row};
use crate::store::Store;
use crate::together::{self, Plain, Way};

pub enum Values {
    Numbers(Array),
    Texts(Texts),
    /// Lists of different lengths, one after the other. List `i` goes from offset `i` to offset `i + 1`.
    Lists {
        offsets: Vec<i64>,
        values: Vec<Part>,
    },
    /// Addresses of objects, for [`crate::File::at`]. None leads nowhere.
    References(Vec<Option<Pointer>>),
}

impl Hash for Values {
    fn hash<H: Hasher>(&self, state: &mut H) {
        match self {
            Values::Numbers(array) => array.bytes().hash(state),
            Values::Texts(texts) => texts.hash(state),
            Values::Lists { offsets, values } => (offsets, values).hash(state),
            Values::References(references) => references.hash(state),
        }
    }
}

/// Many texts, one after the other in memory. Mostly they are UTF-8, but nobody checks what a program writes.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct Texts {
    bytes: Vec<u8>,
    ends: Vec<usize>,
}

impl Texts {
    pub(crate) fn push(&mut self, text: &[u8]) -> Result<()> {
        append(&mut self.bytes, text)?;
        self.ends.push(self.bytes.len());
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.ends.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    pub fn get(&self, i: usize) -> Option<&[u8]> {
        let start = if i == 0 { 0 } else { *self.ends.get(i - 1)? };
        self.bytes.get(start..*self.ends.get(i)?)
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &[u8]> {
        let mut start = 0;
        self.ends.iter().map(move |&end| &self.bytes[std::mem::replace(&mut start, end)..end])
    }
}

/// The values of one column.
#[derive(Hash)]
pub struct Part {
    /// Its name, if an element has several parts, and those of the parts that it is in.
    pub names: Vec<String>,
    pub shape: Vec<usize>,
    pub values: Values,
}

impl Dataset {
    /// Reads some boxes, one after the other. All of them together have this shape.
    pub fn load(
        &self,
        requests: &[Request],
        shape: &[usize],
        asks: &[Ask],
        threads: Option<usize>,
    ) -> Result<Vec<Part>> {
        let requests = &in_a_row(requests, shape.iter().fold(1, |all: usize, &length| all.saturating_mul(length)))?;
        let columns = &self.about.columns;
        if asks.iter().any(|ask| !matches!(columns.get(ask.column), Some(Column { item: Item::Number(_), .. }))) {
            if let Some(joined) = self.joined() {
                let load = || joined.load(self, requests, shape, asks, threads);
                return self.look_by(load, steady::print);
            }
            if self.about.is_virtual() {
                return self.look_by(|| self.load_parts(requests, shape, asks, threads), steady::print);
            }
        }
        let at = self.begins_at(requests);
        let store = &self.file.store;
        let load =
            || load(store, columns, asks, shape, at, threads, |canvases| self.read(requests, asks, canvases, threads));
        // Texts and lists are somewhere else in the file than what leads to them.
        self.look_by(load, steady::print)
    }

    /// Reads all of it.
    pub fn load_all(&self) -> Result<Vec<Part>> {
        self.load_whole(None)
    }

    fn load_whole(&self, threads: Option<usize>) -> Result<Vec<Part>> {
        let shape = lengths(self.about.shape());
        let count = if self.about.space.is_null { 0 } else { self.about.columns.len() };
        let asks: Vec<Ask> = (0..count).map(|column| Ask { column, dtype: None }).collect();
        self.load(&[whole(self.about.shape())], &shape, &asks, threads)
    }

    /// Reads some boxes, one after the other, right into the memory of the caller, which has to have the right length.
    pub fn load_into(&self, out: &mut [u8], requests: &[Request], ask: Ask, threads: Option<usize>) -> Result<()> {
        let Some(column) = self.about.columns.get(ask.column) else { return argument("there is no such column") };
        let requests = &in_a_row(requests, elements(out, Want::new(column, ask.dtype)?.size)?)?;
        self.read(requests, &[ask], &[Canvas::new(out)], threads)
    }

    /// Reads pairs of whole numbers as complex numbers, see [`About::is_pair`](crate::About::is_pair).
    pub fn load_pairs(
        &self,
        requests: &[Request],
        shape: &[usize],
        dtype: DType,
        threads: Option<usize>,
    ) -> Result<Array> {
        let mut array = Array::new(dtype, shape)?;
        self.load_pairs_into(array.bytes_mut(), requests, dtype, threads)?;
        Ok(array)
    }

    pub fn load_pairs_into(
        &self,
        out: &mut [u8],
        requests: &[Request],
        dtype: DType,
        threads: Option<usize>,
    ) -> Result<()> {
        let requests = &in_a_row(requests, elements(out, dtype.size())?)?;
        self.read_pairs(requests, dtype, &Canvas::new(out), threads)
    }
}

/// Datasets with fewer bytes than this are read at the same time, and larger ones one after the other, each with all
/// threads.
const SMALL: u64 = 1 << 20;
/// Another thread is worth waking for so many bytes of small datasets.
const FOR_A_THREAD: usize = 64 << 10;
/// The same as [`SMALL`] where every read costs a wait.
const SMALL_AND_SLOW: u64 = 4 << 20;
/// So many of them are asked for at once if their files take a while to answer.
const MOST_AT_ONCE: usize = 256;

/// Reads all of many datasets.
///
/// Those of one file are from the same version of it, also if another program writes to it meanwhile.
pub fn load_many(datasets: &[Dataset], threads: Option<usize>) -> Result<Vec<Vec<Part>>> {
    Store::look_at_all(&stores(datasets), || load_once(&now(datasets)?, threads), steady::print)
}

/// Their files, each at least once.
fn stores(datasets: &[Dataset]) -> Vec<&Store> {
    let files = datasets.chunk_by(|one, next| Arc::ptr_eq(&one.file, &next.file));
    files.map(|same| &same[0].file.store).collect()
}

/// These datasets as their files have them now, as far as they have the same shape.
fn now(datasets: &[Dataset]) -> Result<Vec<Dataset>> {
    let now = |dataset: &Dataset| {
        let now = dataset.now()?;
        Ok(if now.about.shape() == dataset.about.shape() { now.into_owned() } else { dataset.clone() })
    };
    datasets.iter().map(now).collect()
}

fn load_once(datasets: &[Dataset], threads: Option<usize>) -> Result<Vec<Vec<Part>>> {
    let ask = Ask { column: 0, dtype: None };
    let (groups, rest) = sort(datasets, |_| ask)?;
    let mut found: Vec<Vec<Part>> = datasets.iter().map(|_| vec![]).collect();
    for group in groups {
        let mut arrays = vec![];
        for (i, place, _) in &group.1 {
            let column = &datasets[*i].about.columns[ask.column];
            let shape = lengths(datasets[*i].about.shape()).into_iter().chain(column.shape()).collect::<Vec<_>>();
            arrays.push((room(place.start, column, ask, &shape)?, shape));
        }
        fill_group(datasets, &group, arrays.iter_mut().map(|(array, _)| array.bytes_mut()), threads)?;
        for ((i, ..), (array, shape)) in group.1.into_iter().zip(arrays) {
            found[i] = vec![Part { names: vec![], shape, values: Values::Numbers(array) }];
        }
    }
    let others: Vec<Dataset> = rest.iter().map(|&i| datasets[i].clone()).collect();
    let parts = for_many(&others, threads, |i, threads| others[i].load_whole(Some(threads)))?;
    rest.into_iter().zip(parts).for_each(|(i, parts)| found[i] = parts);
    Ok(found)
}

/// Reads all of many datasets into memory of the caller, one place for each of them.
///
/// Those of one file are from the same version of it, also if another program writes to it meanwhile.
pub fn load_many_into(datasets: &[Dataset], places: Vec<(&mut [u8], Ask)>, threads: Option<usize>) -> Result<()> {
    if places.len() != datasets.len() {
        return argument("each dataset needs a place");
    }
    let places = RefCell::new(places);
    let load = || {
        let places = &mut *places.borrow_mut();
        load_into_once(&now(datasets)?, places.iter_mut().map(|(place, ask)| (&mut **place, *ask)).collect(), threads)
    };
    let print = |(): &()| steady::print(&places.borrow().iter().map(|(place, _)| &**place).collect::<Vec<_>>());
    Store::look_at_all(&stores(datasets), load, print)
}

fn load_into_once(datasets: &[Dataset], places: Vec<(&mut [u8], Ask)>, threads: Option<usize>) -> Result<()> {
    let (places, asks): (Vec<_>, Vec<_>) = places.into_iter().map(|(place, ask)| (Lock::new(place), ask)).unzip();
    let (groups, rest) = sort(datasets, |i| asks[i])?;
    for group in groups {
        let mut outs: Vec<_> = group.1.iter().map(|(i, ..)| places[*i].lock()).collect();
        fill_group(datasets, &group, outs.iter_mut().map(|out| &mut ***out), threads)?;
    }
    let others: Vec<Dataset> = rest.iter().map(|&i| datasets[i].clone()).collect();
    let read = |other: usize, threads| {
        let (i, request) = (rest[other], whole(others[other].about.shape()));
        others[other].load_into(&mut places[i].lock(), &[request], asks[i], Some(threads))
    };
    for_many(&others, threads, read).map(drop)
}

/// What somebody wants of a dataset: boxes that go into this memory, one after the other.
pub struct Selected<'a> {
    pub dataset: &'a Dataset,
    pub out: &'a mut [u8],
    pub requests: &'a [Request],
    pub ask: Ask,
}

/// Reads some boxes of each of several datasets, for example the same rows of images, labels and weights.
///
/// Those of one file are from the same version of it, also if another program writes to it meanwhile. If it is far away,
/// the bytes for all datasets are on their way at the same time. [Pairs](crate::About::is_pair) of whole numbers become
/// complex numbers for whoever asks for these.
pub fn load_selected_into(selected: Vec<Selected<'_>>, threads: Option<usize>) -> Result<()> {
    let threads = threads.unwrap_or_else(pool::available).max(1);
    let datasets: Vec<Dataset> = selected.iter().map(|one| one.dataset.clone()).collect();
    let places: Vec<_> = selected.into_iter().map(|one| (Lock::new(one.out), one.requests, one.ask)).collect();
    let load = || {
        let datasets = now(&datasets)?;
        let read = |&i: &usize, threads| {
            let (out, requests, ask) = &places[i];
            let (dataset, mut out) = (&datasets[i], out.lock());
            match ask.dtype {
                Some(dtype @ (DType::Complex64 | DType::Complex128)) if dataset.about.is_pair() => {
                    dataset.load_pairs_into(&mut out, requests, dtype, Some(threads))
                }
                _ => dataset.load_into(&mut out, requests, *ask, Some(threads)),
            }
        };
        // Those of one file are done together, and different files at the same time if that saves a wait.
        let mut files: Vec<Vec<usize>> = vec![];
        let mut of_file = Map::default();
        for (i, dataset) in datasets.iter().enumerate() {
            let place = *of_file.entry(Arc::as_ptr(&dataset.file)).or_insert(files.len());
            if place == files.len() {
                files.push(vec![]);
            }
            files[place].push(i);
        }
        let (mut far, mut near) = (vec![], vec![]);
        for file in files {
            if datasets[file[0]].file.store.is_far() { far.push(file) } else { near.extend(file) }
        }
        let bring = |i: usize| {
            let mut failed: Option<(usize, Error)> = None;
            let keep = |i, made: Result<()>| {
                if let Err(error) = made
                    && failed.as_ref().is_none_or(|(first, _)| i < *first)
                {
                    failed = Some((i, error));
                }
                vec![]
            };
            let store = &datasets[far[i][0]].file.store;
            store.glance_at_all(far[i].iter().copied(), true, |i| read(i, threads), keep)?;
            failed.map_or(Ok(()), |(_, error)| Err(error))
        };
        if far.len() > 1 {
            wait_for_all(far.len(), share(bring)).map(drop)?
        } else {
            (0..far.len()).try_for_each(bring)?
        }
        let is_small = |i: &usize| places[*i].0.lock().len() < SMALL as usize;
        let (small, large): (Vec<usize>, Vec<usize>) = near.into_iter().partition(is_small);
        if small.iter().any(|&i| datasets[i].file.store.is_waiting()) {
            wait_for_all(small.len(), share(|i| read(&small[i], 1))).map(drop)?;
        } else {
            let work = |&i: &usize| datasets[i].about.work(places[i].0.lock().len());
            let threads = threads.min(small.iter().map(work).fold(0, usize::saturating_add) / FOR_A_THREAD + 1);
            pool::run_each(small, threads, share(|i| read(&i, 1)))?;
        }
        large.iter().try_for_each(|i| read(i, threads))
    };
    let print =
        |(): &()| steady::print(&places.iter().map(|place| steady::print(&**place.0.lock())).collect::<Vec<_>>());
    Store::look_at_all(&stores(&datasets), load, print)
}

/// Datasets of one file for [`together::load`]: the number of each, where it is in the file, and what is wanted.
type Group = (Way, Vec<(usize, Range<u64>, Want)>);

/// Which datasets can be read together, and the others.
fn sort(datasets: &[Dataset], ask: impl Fn(usize) -> Ask) -> Result<(Vec<Group>, Vec<usize>)> {
    let (mut groups, mut rest, mut start) = (vec![], vec![], 0);
    for some in datasets.chunk_by(|one, next| Arc::ptr_eq(&one.file, &next.file)) {
        let mut group = vec![];
        for (i, dataset) in (start..).zip(some) {
            let (about, ask) = (&dataset.about, ask(i));
            let is_plain = about.is_plain() && ask.column == 0 && dataset.is_current();
            let place = dataset.place().filter(|place| is_plain && !place.is_empty());
            let want = place.is_some().then(|| Want::new(&about.columns[0], ask.dtype)).transpose()?;
            match (place, want) {
                (Some(place), Some(want)) if want.is_in_place(about.datatype.size) => {
                    group.push((i, place, want));
                }
                _ => rest.push(i),
            }
        }
        start += some.len();
        // A single one has a quick way of its own.
        let pays = |group: &[(usize, Range<u64>, Want)]| {
            group.len() > 1 && group.iter().map(|(_, place, _)| place.end - place.start).sum::<u64>() >= SMALL
        };
        if pays(&group) {
            let places: Vec<_> = group.iter().map(|(_, place, _)| place.clone()).collect();
            if let Some(way) = together::way(&some[0].file.store, &places) {
                let is_one =
                    |(_, place, _): &mut (_, Range<u64>, _)| together::is_one_of_many(way, place.end - place.start);
                let many: Vec<_> = group.extract_if(.., is_one).collect();
                if pays(&many) {
                    groups.push((way, many));
                } else {
                    group.extend(many);
                }
            }
        }
        rest.extend(group.into_iter().map(|(i, ..)| i));
    }
    rest.sort_unstable();
    Ok((groups, rest))
}

fn fill_group<'a>(
    datasets: &[Dataset],
    (way, group): &Group,
    outs: impl Iterator<Item = &'a mut [u8]>,
    threads: Option<usize>,
) -> Result<()> {
    let mut parts = vec![];
    for ((i, place, want), out) in group.iter().zip(outs) {
        let count = datasets[*i].about.space.count();
        if out.len() as u64 != count.saturating_mul(want.size as u64) {
            return argument(format!("there is room for {} bytes, and the dataset has {count} elements", out.len()));
        }
        parts.push(Plain { start: place.start, out, want });
    }
    let store = &datasets[group[0].0].file.store;
    together::load(store, *way, &mut parts, threads.unwrap_or_else(pool::available).max(1))
}

/// Calls `read` with the number of each dataset, and how many threads it can have.
fn for_many<T: Default + Send>(
    datasets: &[Dataset],
    threads: Option<usize>,
    read: impl Fn(usize, usize) -> Result<T> + Sync,
) -> Result<Vec<T>> {
    let threads = threads.unwrap_or_else(pool::available).max(1);
    let mut found: Vec<T> = datasets.iter().map(|_| T::default()).collect();
    let (mut small, mut large) = (vec![], vec![]);
    for (i, (place, dataset)) in found.iter_mut().zip(datasets).enumerate() {
        let most = if dataset.file.store.is_waiting() { SMALL_AND_SLOW } else { SMALL };
        if dataset.about.bytes() < most { &mut small } else { &mut large }.push((place, dataset, i));
    }
    for some in small.chunks_mut(MOST_AT_ONCE) {
        some.iter().for_each(|(_, dataset, _)| dataset.prepare());
        // Those of one file are next to each other.
        let mut files = some.chunk_by(|one, next| Arc::ptr_eq(&one.1.file, &next.1.file));
        let brought = files.try_for_each(|same| {
            same[0].1.file.store.bring(same.iter().filter_map(|(_, dataset, _)| dataset.place()).collect())
        });
        let done = if brought.is_err() {
            brought
        } else if some.iter().any(|(_, dataset, _)| dataset.file.store.is_waiting()) {
            let numbers: Vec<usize> = some.iter().map(|one| one.2).collect();
            wait_for_all(some.len(), share(|i| read(numbers[i], 1)))
                .map(|values| some.iter_mut().zip(values).for_each(|((place, ..), value)| **place = value))
        } else {
            let read = |(place, _, i): &mut (&mut T, &Dataset, usize)| {
                **place = read(*i, 1)?;
                Ok(())
            };
            pool::run_each(some.iter_mut().collect(), threads, share(read))
        };
        done.and(some.iter().try_for_each(|(_, dataset, _)| dataset.file.store.bring(vec![])))?;
    }
    // The first one that nobody has asked for, and how many bytes were, and were read.
    let (mut next, mut asked, mut done) = (0, 0, 0);
    let sizes: Vec<u64> = large.iter().map(|(_, dataset, _)| dataset.about.bytes()).collect();
    for i in 0..large.len() {
        while next < sizes.len() && (next <= i || asked - done < WINDOW) {
            large[next].1.prepare();
            asked += sizes[next];
            next += 1;
        }
        *large[i].0 = read(large[i].2, threads)?;
        done += sizes[i];
    }
    Ok(found)
}

/// How many elements of this size fill the memory of a caller.
fn elements(out: &[u8], size: usize) -> Result<usize> {
    if size == 0 || !out.len().is_multiple_of(size) {
        return argument(format!("{} bytes are no whole number of elements of {size} bytes", out.len()));
    }
    Ok(out.len() / size)
}

impl Attribute {
    pub fn load(&self, store: &Store) -> Result<Vec<Part>> {
        if self.space.is_null {
            return Ok(vec![]);
        }
        load_bytes(store, &self.datatype, &self.data, &self.space.shape)
    }
}

/// Elements that are in memory already, as the file has them.
fn load_bytes(store: &Store, datatype: &Datatype, data: &[u8], shape: &[u64]) -> Result<Vec<Part>> {
    let columns = Column::of(datatype)?;
    let asks: Vec<Ask> = (0..columns.len()).map(|column| Ask { column, dtype: None }).collect();
    load(store, &columns, &asks, &lengths(shape), 0, Some(1), |canvases| {
        crate::dataset::read_bytes(datatype, &columns, data, shape, canvases)
    })
}

fn lengths(shape: &[u64]) -> Vec<usize> {
    shape.iter().map(|&length| length as usize).collect()
}

/// Memory for a column, whose bytes may come from this place of the file as they are.
fn room(at: u64, column: &Column, ask: Ask, shape: &[usize]) -> Result<Array> {
    match (&column.item, ask.dtype) {
        (Item::Number(_), Some(dtype)) => Array::for_bytes_at(at, dtype, shape),
        (Item::Number(number), None) => Array::for_bytes_at(at, number.dtype()?, shape),
        (_, None) => Array::new(DType::UInt8, &[shape, &[column.size]].concat()),
        _ => argument("only numbers can become another type"),
    }
}

/// Fills tensors for some columns. If the bytes come from one place of the file as they are, that is `at`.
pub(crate) fn load(
    store: &Store,
    columns: &[Column],
    asks: &[Ask],
    shape: &[usize],
    at: u64,
    threads: Option<usize>,
    fill: impl FnOnce(&[Canvas<'_>]) -> Result<()>,
) -> Result<Vec<Part>> {
    let mut arrays = vec![];
    for ask in asks {
        let Some(column) = columns.get(ask.column) else { return argument("there is no such column") };
        let shape: Vec<usize> = shape.iter().copied().chain(column.shape()).collect();
        arrays.push(room(at, column, *ask, &shape)?);
    }
    let canvases: Vec<Canvas<'_>> = arrays.iter_mut().map(|array| Canvas::new(array.bytes_mut())).collect();
    fill(&canvases)?;
    drop(canvases);
    let mut parts = vec![];
    for (ask, array) in asks.iter().zip(arrays) {
        let column = &columns[ask.column];
        let shape = shape.iter().copied().chain(column.shape()).collect();
        let values = match &column.item {
            Item::Number(_) => Values::Numbers(array),
            Item::List(base) => lists(store, base, column.size, array.bytes(), threads)?,
            item => resolve(store, item, column.size, array.bytes())?,
        };
        parts.push(Part { names: column.names.clone(), shape, values });
    }
    Ok(parts)
}

/// The heaps of so many slots are read ahead of time.
const SLOTS_AHEAD: usize = 1 << 12;

/// Follows what a file has in place of texts and lists.
pub(crate) fn resolve(store: &Store, item: &Item, size: usize, data: &[u8]) -> Result<Values> {
    let mut heaps = GlobalHeaps::default();
    // Where each slot leads: behind a number of elements, or at once.
    let before = match item {
        Item::LongText | Item::List(_) => Some(4),
        Item::Reference(1) => Some(0),
        _ => None,
    };
    let slots = data.chunks(size * SLOTS_AHEAD).flat_map(|slots| {
        let mut last = 0;
        let heaps = slots.chunks_exact(size).filter_map(|slot| {
            let heap = Cursor::new(slot.get(before?..)?).address(store.sizes).ok()??;
            (std::mem::replace(&mut last, heap) != heap).then_some((heap, GlobalHeap::USUAL))
        });
        let error = if before.is_some() { store.expect(heaps).err() } else { None };
        error.map(Err).into_iter().chain(slots.chunks_exact(size).map(Ok))
    });
    match item {
        Item::Number(_) => Err(Error::Internal("numbers are where they are".into())),
        Item::Text(padding) => {
            let mut texts = Texts::default();
            slots.into_iter().try_for_each(|text| texts.push(trim(text?, *padding)))?;
            Ok(Values::Texts(texts))
        }
        Item::LongText => {
            let mut texts = Texts::default();
            for slot in slots {
                let start = texts.bytes.len();
                follow(store, &mut heaps, slot?, 1, &mut texts.bytes)?;
                // Some programs write the zero at the end of a text as well.
                let len = trim(&texts.bytes[start..], Padding::Zero).len();
                texts.bytes.truncate(start + len);
                texts.ends.push(texts.bytes.len());
            }
            Ok(Values::Texts(texts))
        }
        Item::List(_) => Err(Error::Internal("lists have a way of their own".into())),
        Item::Reference(kind) => {
            let references = slots.map(|slot| {
                let mut cursor = Cursor::new(slot?);
                let address = cursor.address(store.sizes)?.filter(|&address| address != 0);
                match (kind, address) {
                    (0, address) => Ok(address.map(|address| Pointer { address, region: None })),
                    (1, None) => Ok(None),
                    // The heap has the address of the dataset, and which part of it is meant.
                    (1, Some(heap)) => {
                        let mut region = Cursor::new(heaps.object(store, heap, cursor.u32()?)?);
                        let address = region.address(store.sizes)?;
                        let region = Some(region.rest().into());
                        Ok(address.map(|address| Pointer { address, region }))
                    }
                    _ => unsupported(format!("references of the kind {kind} are not known yet")),
                }
            });
            Ok(Values::References(references.collect::<Result<_>>()?))
        }
    }
}

/// Where a list is in the heaps of the file, and where its elements go.
type Slot = (u64, u32, Range<usize>);

/// Lists of any length, one after the other. Each slot has their number of elements, and where in the heap they are.
pub(crate) fn lists(
    store: &Store,
    base: &Datatype,
    size: usize,
    data: &[u8],
    threads: Option<usize>,
) -> Result<Values> {
    let (mut offsets, mut slots, mut total) = (vec![0], vec![], 0_usize);
    for slot in data.chunks_exact(size) {
        let mut cursor = Cursor::new(slot);
        let count = cursor.u32()? as usize;
        let (heap, index) = (cursor.address(store.sizes)?, cursor.u32()?);
        // A list without elements has no place.
        let heap = heap.filter(|&heap| heap > 0 && count > 0);
        let count = if heap.is_some() { count } else { 0 };
        let is_there = (count as u64).checked_mul(base.size as u64).is_some_and(|bytes| bytes <= store.len());
        let Some(next) = total.checked_add(count).filter(|_| is_there) else {
            return damaged("a list has more elements than the file has room for");
        };
        slots.extend(heap.map(|heap| (heap, index, total..next)));
        total = next;
        offsets.push(total as i64);
    }
    // Numbers can come right to where they belong. Everything else is taken apart after that.
    let columns = Column::of(base)?;
    let converter = match &columns[..] {
        [column @ Column { item: Item::Number(number), names, .. }]
            if names.is_empty() && column.shape().next().is_none() =>
        {
            Some(Converter::new(*number, None)?).filter(Converter::is_in_place)
        }
        _ => None,
    };
    let mut array = match (&columns[..], converter) {
        ([Column { item: Item::Number(number), .. }], Some(_)) => Array::new(number.dtype()?, &[total])?,
        _ => Array::new(DType::UInt8, &[total, base.size])?,
    };
    let threads = if total * base.size < SHORT_LISTS { 1 } else { threads.unwrap_or_else(pool::available) };
    let mut rest = array.bytes_mut();
    let at_once = if store.is_waiting() || is_slow() { SLOTS_AHEAD } else { slots.len().max(1) };
    for slots in slots.chunks(at_once) {
        store.expect(
            slots.iter().map(|(heap, _, range)| (*heap, GlobalHeap::USUAL.max((range.len() * base.size) as u64))),
        )?;
        // Neighbours are often in the same piece of the heap, so each thread gets many of them.
        let mut groups = vec![];
        let bytes = (slots[slots.len() - 1].2.end - slots[0].2.start) * base.size;
        let some = slots.len().div_ceil(if threads > 1 { (bytes / SHORT_LISTS).clamp(1, 8 * threads) } else { 1 });
        for slots in slots.chunks(some) {
            let bytes = (slots[slots.len() - 1].2.end - slots[0].2.start) * base.size;
            let (out, others) = std::mem::take(&mut rest).split_at_mut(bytes);
            rest = others;
            groups.push((slots, out));
        }
        let copy = |(slots, mut out): (&[Slot], &mut [u8])| {
            let mut heaps = GlobalHeaps::default();
            for (heap, index, range) in slots {
                let (list, others) = out.split_at_mut(range.len() * base.size);
                heaps.copy(store, *heap, *index, list)?;
                out = others;
            }
            Ok(())
        };
        pool::run_each(groups, threads, share(copy))?;
    }
    let values = match converter {
        Some(converter) => {
            converter.finish(array.bytes_mut());
            vec![Part { names: vec![], shape: vec![total], values: Values::Numbers(array) }]
        }
        None => load_bytes(store, base, array.bytes(), &[total as u64])?,
    };
    Ok(Values::Lists { offsets, values })
}

/// Fewer bytes than this are not worth another thread.
const SHORT_LISTS: usize = 256 << 10;

/// Where a reference leads.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Pointer {
    /// The address of an object, see [`File::at`](crate::File::at).
    pub address: u64,
    /// Which part of a dataset is meant, as the file says it, if it does.
    pub region: Option<Arc<[u8]>>,
}

/// Adds the elements to which a slot leads: their number, and their place in the heap of the file.
fn follow(store: &Store, heaps: &mut GlobalHeaps, slot: &[u8], size: usize, out: &mut Vec<u8>) -> Result<()> {
    let mut cursor = Cursor::new(slot);
    let count = cursor.u32()? as usize;
    let (heap, index) = (cursor.address(store.sizes)?, cursor.u32()?);
    let (Some(heap @ 1..), 1..) = (heap, count) else { return Ok(()) };
    let object = heaps.object(store, heap, index)?;
    match count.checked_mul(size).and_then(|len| object.get(..len)) {
        Some(bytes) => append(out, bytes),
        None => damaged("a list is longer than its place in the heap"),
    }
}

/// In a damaged file, many slots can lead to the same long list.
fn append(out: &mut Vec<u8>, bytes: &[u8]) -> Result<()> {
    out.try_reserve(bytes.len()).map_err(|_| Error::Memory("there is no room for all lists and texts".into()))?;
    out.extend_from_slice(bytes);
    Ok(())
}

fn trim(text: &[u8], padding: Padding) -> &[u8] {
    let cut = |text: &[u8], fill: u8| text.iter().rposition(|&byte| byte != fill).map_or(0, |last| last + 1);
    match padding {
        Padding::Zero => &text[..text.iter().position(|&byte| byte == 0).unwrap_or(text.len())],
        Padding::Zeros => &text[..cut(text, 0)],
        Padding::Spaces => {
            let text = &text[..cut(text, b' ')];
            // Nobody has written this one, although spaces should be there.
            &text[..cut(text, 0)]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn many_texts() {
        let mut texts = Texts::default();
        assert!(texts.is_empty() && texts.get(0).is_none());
        for text in ["one", "", "two"] {
            texts.push(text.as_bytes()).unwrap();
        }
        assert_eq!(texts.iter().collect::<Vec<_>>(), [&b"one"[..], b"", b"two"]);
        assert_eq!((texts.len(), texts.get(1), texts.get(2)), (3, Some(&b""[..]), Some(&b"two"[..])));
        assert_eq!(texts.get(3), None);
    }
}
