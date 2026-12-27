//! Elements exactly as a file has them, and what its heaps have for them. That is for programs that know what the bytes mean.

use bolide_base::{Array, DType, steady};

use crate::attribute::{self, Attribute};
use crate::canvas::Canvas;
use crate::change::Draft;
use crate::columns::{Column, Item, Want};
use crate::dataset::Dataset;
use crate::datatype::{Class, Datatype};
use crate::error::Result;
use crate::file::{Attributes, File};
use crate::object::{Header, kind, place_of_shared};
use crate::request::{Request, in_a_row};
use crate::store::Store;
use crate::values::{Pointer, Texts, Values, lists, resolve};

/// The bytes of some elements.
#[derive(Hash)]
pub struct Raw {
    /// One row for each element.
    pub bytes: Array,
    /// What is in the heaps, for each part of the elements that leads there. They have the order of the parts.
    pub heaps: Vec<InHeap>,
}

/// An attribute as a file has it.
#[derive(Hash)]
pub struct RawAttribute {
    /// The message about its type.
    pub kind: Vec<u8>,
    /// None has no value.
    pub shape: Option<Vec<u64>>,
    pub elements: Raw,
}

/// What a part of all elements has in the heaps of the file.
#[derive(Hash)]
pub enum InHeap {
    Texts(Texts),
    /// List `i` goes from offset `i` to offset `i + 1`.
    Lists {
        offsets: Vec<i64>,
        values: Raw,
    },
    /// Parts of datasets.
    Regions(Vec<Option<Pointer>>),
}

/// What a file writes about an object, in front of everything that belongs to it.
#[derive(Hash)]
pub struct Described {
    /// How many hard links lead to it.
    pub names: u32,
    /// When it has changed, in seconds since 1970, if the file says that.
    pub time: Option<u32>,
    /// The kind, the flags and the bytes of each message.
    pub messages: Vec<(u16, u8, Vec<u8>)>,
}

impl File {
    /// What the file writes about the object at this address.
    pub fn describe(&self, address: u64) -> Result<Described> {
        self.store.look(|| {
            let draft = Draft::read(&self.store, address)?;
            let messages = draft.lines.into_iter().map(|line| (line.kind, line.flags, line.data)).collect();
            Ok(Described { names: draft.names, time: draft.header.time(), messages })
        })
    }
}

impl Attributes {
    /// Where the type is that a dataset shares with others because it has a name of its own, or that an attribute of this name
    /// shares.
    pub fn named_type(&self, name: Option<&str>) -> Result<Option<u64>> {
        let store = &self.file.store;
        store.look(|| {
            let header = Header::read(store, self.address_now()?)?;
            let Some(name) = name else {
                let message = header.find(kind::DATATYPE).filter(|message| message.is_shared());
                return message.map_or(Ok(None), |message| place_of_shared(store, message.data()));
            };
            let all = attribute::messages(store, &header)?;
            let mut own = all
                .iter()
                .filter(|(_, message)| attribute::name_of(message).is_ok_and(|found| found == name.as_bytes()));
            Ok(own.next().and_then(|(_, message)| attribute::named_type(store, message)))
        })
    }
}

impl Dataset {
    /// Reads some boxes, one after the other, which have so many elements together.
    pub fn load_raw(&self, requests: &[Request], count: usize, threads: Option<usize>) -> Result<Raw> {
        let requests = &in_a_row(requests, count)?;
        let datatype = &self.about.datatype;
        let store = &self.file.store;
        let at = self.begins_at(requests);
        let load = || {
            let mut bytes = Array::for_bytes_at(at, DType::UInt8, &[count, datatype.size])?;
            self.read_raw(requests, &Canvas::new(bytes.bytes_mut()), threads)?;
            Raw::follow(store, datatype, bytes, threads)
        };
        self.look_by(load, steady::print)
    }
}

impl Dataset {
    /// An element that nobody has written, or None if all of its bytes are 0.
    pub fn fill_raw(&self) -> Result<Option<Raw>> {
        let fill = &self.about.named_fill;
        if fill.is_empty() {
            return Ok(None);
        }
        let store = &self.file.store;
        let load = || {
            let mut bytes = Array::new(DType::UInt8, &[1, fill.len()])?;
            bytes.bytes_mut().copy_from_slice(fill);
            Raw::follow(store, &self.about.datatype, bytes, Some(1))
        };
        store.look(load).map(Some)
    }
}

impl Attribute {
    /// Its elements.
    pub fn load_raw(&self, store: &Store) -> Result<Raw> {
        let mut bytes = Array::new(DType::UInt8, &[self.data.len() / self.datatype.size, self.datatype.size])?;
        bytes.bytes_mut().copy_from_slice(&self.data);
        Raw::follow(store, &self.datatype, bytes, Some(1))
    }
}

impl Raw {
    /// Gets what is in the heaps for these elements.
    fn follow(store: &Store, datatype: &Datatype, bytes: Array, threads: Option<usize>) -> Result<Raw> {
        let mut heaps = vec![];
        if has_heap(datatype) {
            let count = bytes.shape()[0];
            for column in Column::of(datatype)? {
                if !matches!(column.item, Item::LongText | Item::List(_) | Item::Reference(1)) {
                    continue;
                }
                let want = Want::new(&column, None)?;
                let mut slots = vec![0; count * want.size];
                want.copy(bytes.bytes(), datatype.size, &mut slots, &mut vec![])?;
                heaps.push(InHeap::load(store, &column, &slots, threads)?);
            }
        }
        Ok(Raw { bytes, heaps })
    }
}

impl InHeap {
    fn load(store: &Store, column: &Column, slots: &[u8], threads: Option<usize>) -> Result<Self> {
        let Item::List(base) = &column.item else {
            return Ok(match resolve(store, &column.item, column.size, slots)? {
                Values::Texts(texts) => InHeap::Texts(texts),
                Values::References(all) => InHeap::Regions(all),
                _ => InHeap::Regions(vec![]),
            });
        };
        let plain = Datatype { size: base.size, class: Class::Opaque(String::new()) };
        let Values::Lists { offsets, mut values } = lists(store, &plain, column.size, slots, threads)? else {
            return Ok(InHeap::Regions(vec![]));
        };
        let bytes = match values.pop().map(|part| part.values) {
            Some(Values::Numbers(bytes)) => bytes,
            _ => Array::new(DType::UInt8, &[0, base.size])?,
        };
        Ok(InHeap::Lists { offsets, values: Raw::follow(store, base, bytes, threads)? })
    }
}

fn has_heap(datatype: &Datatype) -> bool {
    match &datatype.class {
        Class::List(_) | Class::LongText | Class::Reference(1) => true,
        Class::Compound(members) => members.iter().any(|member| has_heap(&member.datatype)),
        Class::Array { base, .. } => has_heap(base),
        _ => false,
    }
}
