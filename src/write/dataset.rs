//! New datasets and attributes, for new files and for those that change.

use std::borrow::Cow;

use super::elements::{self, Data};
use super::out::Out;
use super::pack::{Chunks, FillTime, Packing};
use super::pen::{self, NOWHERE, Pen, Type};
use super::{MOST_BYTES, shape_of};
use crate::datatype::Datatype;
use crate::error::{Error, Result, argument};
use crate::object::kind;
use crate::outside;
use crate::space::check_new;
use crate::virtuals;

/// A dataset whose elements are in the file, as far as there are some, and whose header is not.
pub struct New {
    /// The message about its type, and what that says.
    kind: Vec<u8>,
    datatype: Datatype,
    /// None has no elements.
    shape: Option<Vec<u64>>,
    /// How long the axes can get, if it has chunks.
    most: Option<Vec<Option<u64>>>,
    fill: Option<Vec<u8>>,
    fill_time: FillTime,
    storage: Storage,
    /// Something went wrong between two rows.
    is_broken: bool,
}

enum Storage {
    Flat {
        address: u64,
        bytes: u64,
    },
    Chunked(Chunks),
    /// Where its parts are in a heap.
    Virtual(Vec<u8>),
    /// In files without any format. The message says in which.
    Raw {
        message: Vec<u8>,
        bytes: u64,
    },
}

impl New {
    /// Writes the elements, if there are some.
    pub fn store(
        out: &mut dyn Out,
        kind: &Type,
        shape: Option<Vec<u64>>,
        data: Option<&Data<'_>>,
        packing: &Packing,
        threads: Option<usize>,
    ) -> Result<Self> {
        let message = kind.message();
        let datatype = Datatype::parse(&message)?;
        if packing.fill.as_ref().is_some_and(|fill| fill.len() != datatype.size) {
            return argument("the fill value has another type than the dataset");
        }
        check_new(shape.as_deref().unwrap_or(&[]), datatype.size as u64)?;
        let limits = packing.limits(shape.as_deref().unwrap_or(&[]))?;
        let count = shape.as_ref().map_or(0, |shape| shape.iter().product::<u64>());
        let bytes: Cow<'_, [u8]> = match data {
            Some(data) => elements::encode(data, &datatype, count as usize, out)?,
            None => (&[][..]).into(),
        };
        let mut most = None;
        let storage = match (&shape, &packing.parts) {
            (Some(shape), None) if packing.raw.is_some() => {
                if packing.is_packed() {
                    return argument("elements in files without any format cannot be packed or be in chunks");
                }
                let raw = packing.raw.as_deref().unwrap_or(&[]);
                outside::check(raw, shape, &limits, datatype.size)?;
                most = packing.most.is_some().then_some(limits);
                Storage::Raw { message: outside::write(out, raw)?, bytes: count * datatype.size as u64 }
            }
            (Some(_), Some(parts)) => {
                if data.is_some() || packing.is_packed() {
                    return argument("a virtual dataset has no elements of its own, so there is nothing to pack");
                }
                let parts = virtuals::new::encode(parts, &limits, out.path())?;
                let slot = elements::heap(out, std::iter::once((1, &parts[..])))?;
                most = packing.most.is_some().then_some(limits);
                // How many elements it has is not wanted here.
                Storage::Virtual(slot[4..].to_vec())
            }
            (Some(shape), _) if packing.is_chunked(shape, &limits) => {
                let chunk = packing.chunk(shape, &limits, datatype.size)?;
                let fill = packing.fill.as_deref().unwrap_or(&[]);
                let mut chunks = Chunks::new(kind, &shape[1..], chunk, packing, fill)?;
                if data.is_some() {
                    chunks.add(out, &bytes, shape[0], threads)?;
                }
                most = Some(limits);
                Storage::Chunked(chunks)
            }
            _ => {
                let len = count * datatype.size as u64;
                let address = if data.is_some() && len > 0 { out.for_numbers(len, unit(len)) } else { NOWHERE };
                if address != NOWHERE {
                    out.write_long(&bytes, address, threads)?;
                }
                Storage::Flat { address, bytes: len }
            }
        };
        let Packing { fill, fill_time, .. } = packing;
        let (fill, fill_time) = (fill.clone(), *fill_time);
        Ok(Self { kind: message, datatype, shape, most, fill, fill_time, storage, is_broken: false })
    }

    /// Adds rows at its end. `path` is for messages.
    pub fn append(
        &mut self,
        out: &mut dyn Out,
        path: &str,
        data: &Data<'_>,
        shape: &[u64],
        threads: Option<usize>,
    ) -> Result<()> {
        let (Storage::Chunked(chunks), Some(known), Some([most, ..])) =
            (&mut self.storage, &mut self.shape, self.most.as_deref())
        else {
            return argument(format!("{path} was written at once, and cannot grow"));
        };
        if known[1..] != shape[1..] {
            let (rows, all) = (&shape[1..], &known[1..]);
            return argument(format!("rows with the shape {rows:?} do not fit {path}, which has {all:?}"));
        }
        if most.is_some_and(|most| known[0] + shape[0] > most) {
            return argument(format!("{path} cannot get longer than {}", most.unwrap_or(0)));
        }
        let count = shape.iter().product::<u64>() as usize;
        let bytes = elements::encode(data, &self.datatype, count, out)?;
        let added = chunks.add(out, &bytes, shape[0], threads);
        self.is_broken |= added.is_err();
        added?;
        known[0] += shape[0];
        Ok(())
    }

    /// Writes what is left, and says what its header has to say.
    pub fn messages(self, out: &mut dyn Out, threads: Option<usize>) -> Result<Vec<(u16, Vec<u8>)>> {
        let Self { kind, shape, most, fill, fill_time, storage, is_broken, .. } = self;
        if is_broken {
            return Err(Error::File("a dataset is not complete, because of an earlier error".into()));
        }
        let space = pen::space(shape.as_deref(), most.as_deref());
        let mut messages = vec![(kind::DATASPACE, space), (kind::DATATYPE, kind)];
        match storage {
            Storage::Flat { address, bytes } => {
                messages.push((kind::FILL, pen::fill(fill.as_deref(), fill_time, false)));
                messages.push((kind::LAYOUT, pen::flat(address, bytes)));
            }
            Storage::Raw { message, bytes } => {
                messages.push((kind::FILL, pen::fill(fill.as_deref(), fill_time, false)));
                messages.push((kind::EXTERNAL_FILES, message));
                messages.push((kind::LAYOUT, pen::flat(NOWHERE, bytes)));
            }
            Storage::Virtual(slot) => {
                messages.push((kind::FILL, pen::fill(fill.as_deref(), fill_time, true)));
                messages.push((kind::LAYOUT, pen::parts(&slot)));
            }
            Storage::Chunked(chunks) => {
                messages.push((kind::FILL, pen::fill(fill.as_deref(), fill_time, true)));
                let filters = chunks.filters();
                messages.push((kind::LAYOUT, chunks.finish(out, threads)?));
                messages.extend(filters.map(|filters| (kind::FILTERS, filters)));
            }
        }
        Ok(messages)
    }
}

/// Where a dataset in one piece can begin. Large ones begin at a page, so that others can map them.
pub fn unit(bytes: u64) -> u64 {
    if bytes >= 4096 { 4096 } else { 64 }
}

/// The message about an attribute. Without a type, it is that of the data. `named` is where the type is, if it has a name in
/// the same file.
pub fn attribute(
    out: &mut dyn Out,
    name: &str,
    data: &Data<'_>,
    shape: &[usize],
    kind: Option<&Type>,
    named: Option<u64>,
) -> Result<Vec<u8>> {
    if name.is_empty() || name.contains('\0') {
        return argument("the name of an attribute is empty, or has a zero in it");
    }
    let shape = shape_of(data, shape)?;
    let kind = kind.map_or_else(|| Ok(data.kind(true)?.message()), |kind| Ok(kind.message()))?;
    let count = shape.as_ref().map_or(0, |shape| shape.iter().product::<u64>());
    let bytes = elements::encode(data, &Datatype::parse(&kind)?, count as usize, out)?;
    let space = pen::space(shape.as_deref(), None);
    let kind = named.map_or(kind, pen::named);
    if name.len().max(kind.len()) >= MOST_BYTES {
        return argument("the name of an attribute, or what its type says, has more than 64 KB");
    }
    // The last number says that the name is UTF-8.
    let pen = Pen(vec![3, named.is_some().into()])
        .u16(name.len() as u16 + 1)
        .u16(kind.len() as u16)
        .u16(space.len() as u16)
        .put(&[1]);
    Ok(pen.put(name.as_bytes()).put(&[0]).put(&kind).put(&space).put(&bytes).0)
}
