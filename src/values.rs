//! Everything that a dataset or an attribute can have, in memory: tensors of numbers, texts, lists and references.

use std::sync::Arc;

use bolide_base::lock::Lock;
use bolide_base::slow::{WINDOW, wait_for_all};
use bolide_base::{Array, DType, pool};

use crate::attribute::Attribute;
use crate::canvas::Canvas;
use crate::columns::{Column, Item, Want};
use crate::cursor::Cursor;
use crate::dataset::{Ask, Dataset, whole};
use crate::datatype::{Datatype, Padding};
use crate::error::{Error, Result, argument, damaged, unsupported};
use crate::heap::{GlobalHeap, GlobalHeaps};
use crate::request::{Request, in_a_row};
use crate::store::Store;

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

/// Many texts, one after the other in memory. Mostly they are UTF-8, but nobody checks what a program writes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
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
        if let Some(joined) = self.joined()
            && asks.iter().any(|ask| !matches!(columns.get(ask.column), Some(Column { item: Item::Number(_), .. })))
        {
            return joined.load(self, requests, shape, asks, threads);
        }
        let at = self.begins_at(requests);
        load(&self.file.store, columns, asks, shape, at, |canvases| self.read(requests, asks, canvases, threads))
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
/// The same where every read costs a wait.
const SMALL_AND_SLOW: u64 = 4 << 20;
/// So many of them are asked for at once if their files take a while to answer.
const MOST_AT_ONCE: usize = 256;

/// Reads all of many datasets.
pub fn load_many(datasets: &[Dataset], threads: Option<usize>) -> Result<Vec<Vec<Part>>> {
    for_many(datasets, threads, |i, threads| datasets[i].load_whole(Some(threads)))
}

/// Reads all of many datasets into memory of the caller, one place for each of them.
pub fn load_many_into(datasets: &[Dataset], places: Vec<(&mut [u8], Ask)>, threads: Option<usize>) -> Result<()> {
    if places.len() != datasets.len() {
        return argument("each dataset needs a place");
    }
    let (places, asks): (Vec<_>, Vec<_>) = places.into_iter().map(|(place, ask)| (Lock::new(place), ask)).unzip();
    let read = |i: usize, threads| {
        let request = whole(datasets[i].about.shape());
        datasets[i].load_into(&mut places[i].lock(), &[request], asks[i], Some(threads))
    };
    for_many(datasets, threads, read).map(drop)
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
        for same in some.chunk_by(|one, next| Arc::ptr_eq(&one.1.file, &next.1.file)) {
            same[0].1.file.store.bring(same.iter().filter_map(|(_, dataset, _)| dataset.place()).collect());
        }
        let done = if some.iter().any(|(_, dataset, _)| dataset.file.store.is_waiting()) {
            let numbers: Vec<usize> = some.iter().map(|one| one.2).collect();
            wait_for_all(some.len(), |i| read(numbers[i], 1))
                .map(|values| some.iter_mut().zip(values).for_each(|((place, ..), value)| **place = value))
        } else {
            pool::run_each(some.iter_mut().collect(), threads, |(place, _, i)| {
                **place = read(*i, 1)?;
                Ok(())
            })
        };
        some.iter().for_each(|(_, dataset, _)| dataset.file.store.bring(vec![]));
        done?;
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
    load(store, &columns, &asks, &lengths(shape), 0, |canvases| {
        crate::dataset::read_bytes(datatype, &columns, data, shape, canvases)
    })
}

fn lengths(shape: &[u64]) -> Vec<usize> {
    shape.iter().map(|&length| length as usize).collect()
}

/// Fills tensors for some columns. If the bytes come from one place of the file as they are, that is `at`.
fn load(
    store: &Store,
    columns: &[Column],
    asks: &[Ask],
    shape: &[usize],
    at: u64,
    fill: impl FnOnce(&[Canvas<'_>]) -> Result<()>,
) -> Result<Vec<Part>> {
    let mut arrays = vec![];
    for ask in asks {
        let Some(column) = columns.get(ask.column) else { return argument("there is no such column") };
        let shape: Vec<usize> = shape.iter().copied().chain(column.shape()).collect();
        arrays.push(match (&column.item, ask.dtype) {
            (Item::Number(_), Some(dtype)) => Array::for_bytes_at(at, dtype, &shape)?,
            (Item::Number(number), None) => Array::for_bytes_at(at, number.dtype()?, &shape)?,
            (_, None) => Array::new(DType::UInt8, &[&shape[..], &[column.size]].concat())?,
            _ => return argument("only numbers can become another type"),
        });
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
            item => resolve(store, item, column.size, array.bytes())?,
        };
        parts.push(Part { names: column.names.clone(), shape, values });
    }
    Ok(parts)
}

/// The heaps of so many slots are read ahead of time.
const SLOTS_AHEAD: usize = 1 << 12;

/// Follows what a file has in place of texts and lists.
fn resolve(store: &Store, item: &Item, size: usize, data: &[u8]) -> Result<Values> {
    let mut heaps = GlobalHeaps::default();
    // Where each slot leads: behind a number of elements, or at once.
    let before = match item {
        Item::LongText | Item::List(_) => Some(4),
        Item::Reference(1) => Some(0),
        _ => None,
    };
    let slots = data.chunks(size * SLOTS_AHEAD).flat_map(|slots| {
        if let Some(before) = before {
            let mut last = 0;
            store.expect(slots.chunks_exact(size).filter_map(|slot| {
                let heap = Cursor::new(slot.get(before..)?).address(store.sizes).ok()??;
                (std::mem::replace(&mut last, heap) != heap).then_some((heap, GlobalHeap::USUAL))
            }));
        }
        slots.chunks_exact(size)
    });
    match item {
        Item::Number(_) => Err(Error::Internal("numbers are where they are".into())),
        Item::Text(padding) => {
            let mut texts = Texts::default();
            slots.into_iter().try_for_each(|text| texts.push(trim(text, *padding)))?;
            Ok(Values::Texts(texts))
        }
        Item::LongText => {
            let mut texts = Texts::default();
            for slot in slots {
                let start = texts.bytes.len();
                follow(store, &mut heaps, slot, 1, &mut texts.bytes)?;
                // Some programs write the zero at the end of a text as well.
                let len = trim(&texts.bytes[start..], Padding::Zero).len();
                texts.bytes.truncate(start + len);
                texts.ends.push(texts.bytes.len());
            }
            Ok(Values::Texts(texts))
        }
        Item::List(base) => {
            let (mut offsets, mut bytes) = (vec![0], vec![]);
            for slot in slots {
                follow(store, &mut heaps, slot, base.size, &mut bytes)?;
                offsets.push((bytes.len() / base.size) as i64);
            }
            let count = (bytes.len() / base.size) as u64;
            Ok(Values::Lists { offsets, values: load_bytes(store, base, &bytes, &[count])? })
        }
        Item::Reference(kind) => {
            let references = slots.map(|slot| {
                let mut cursor = Cursor::new(slot);
                let address = cursor.address(store.sizes)?.filter(|&address| address != 0);
                match (kind, address) {
                    (0, address) => Ok(address.map(|address| Pointer { address, region: None })),
                    (1, None) => Ok(None),
                    // The heap has the address of the dataset, and which part of it is meant.
                    (1, Some(heap)) => {
                        let heap = heaps.get(store, heap)?;
                        let mut region = Cursor::new(heap.get(cursor.u32()?)?);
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

/// Where a reference leads.
#[derive(Clone, Debug, PartialEq, Eq)]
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
    let heap = heaps.get(store, heap)?;
    let object = heap.get(index)?;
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
