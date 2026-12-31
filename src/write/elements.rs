//! Makes the bytes of a file out of numbers, texts and lists in memory.

use std::borrow::Cow;

use bolide_base::DType;

use super::out::{Out, Piece};
use super::pen::{NOWHERE, Pen, Type};
use crate::columns::{Column, Item};
use crate::convert::{Kind, Number, between, swap};
use crate::datatype::{Bits, Datatype, Order, Padding};
use crate::error::{Result, argument, unsupported};
use crate::heap::GlobalHeap;

/// Elements in C order.
#[derive(Clone, Copy, Debug)]
pub enum Data<'a> {
    /// The bytes of numbers, as they are in memory.
    Numbers(DType, &'a [u8]),
    Texts(&'a [&'a str]),
    /// Lists, one after the other. List `i` has the entries of `values` from offset `i` to offset `i + 1`.
    Lists {
        offsets: &'a [i64],
        values: &'a Data<'a>,
    },
    /// Several parts for each element, and all of them have a name.
    Table(&'a [Field<'a>]),
    /// The places of other objects of the same file. None leads nowhere.
    References(&'a [Option<u64>]),
    /// Elements of so many bytes, exactly as the file has them.
    Raw(usize, &'a [u8]),
    /// Not even one element.
    Nothing,
}

/// A part of the elements of a table.
#[derive(Clone, Copy, Debug)]
pub struct Field<'a> {
    pub name: &'a str,
    /// The axes that it has in each element. A number or a text has none.
    pub shape: &'a [usize],
    pub data: Data<'a>,
}

impl Data<'_> {
    /// How many elements these are, if each has so many numbers, texts or lists.
    pub fn count(&self, each: usize) -> Result<usize> {
        let found = match self {
            Data::Nothing => 0,
            Data::Raw(size, bytes) => {
                return match bytes.len().checked_div(*size) {
                    Some(count) if count * size == bytes.len() => Ok(count),
                    _ => argument(format!("{} bytes are no whole number of elements", bytes.len())),
                };
            }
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
            Data::Lists { offsets, values } => {
                let is_right = offsets.first() == Some(&0)
                    && offsets.is_sorted()
                    && offsets.last().map(|&end| end as usize) == Some(values.count(1)?);
                if !is_right {
                    return argument("the offsets of the lists do not fit their elements");
                }
                offsets.len() - 1
            }
            Data::References(all) => all.len(),
            Data::Table(fields) => {
                let Some((first, rest)) = fields.split_first() else {
                    return argument("a table needs a column");
                };
                let count = |field: &Field<'_>| field.data.count(field.shape.iter().product());
                let found = count(first)?;
                for (i, field) in rest.iter().enumerate() {
                    if count(field)? != found {
                        return argument(format!("the columns {} and {} are not equally long", first.name, field.name));
                    }
                    if fields[..=i].iter().any(|other| other.name == field.name) {
                        return argument(format!("there are two columns {}", field.name));
                    }
                }
                found
            }
        };
        if each == 0 || !found.is_multiple_of(each) {
            return if found == 0 {
                Ok(0)
            } else {
                argument(format!("{found} values are no whole number of elements"))
            };
        }
        Ok(found / each)
    }

    /// Whether there is nothing, which can be written wherever there is no place. The parts of a table still have names.
    fn is_empty(&self) -> bool {
        match self {
            Data::Numbers(_, bytes) | Data::Raw(_, bytes) => bytes.is_empty(),
            Data::Texts(texts) => texts.is_empty(),
            Data::Lists { offsets, .. } => offsets.len() < 2,
            Data::References(all) => all.is_empty(),
            Data::Table(_) => false,
            Data::Nothing => true,
        }
    }

    /// How a new dataset has them. Text has the size of the longest one, unless that takes much more room than the texts,
    /// or `is_long` says so. Without any text, nobody knows how long those are that come later.
    pub fn kind(&self, is_long: bool) -> Result<Type> {
        /// The most bytes of a text that is not in the heap.
        const MOST: usize = u16::MAX as usize;
        Ok(match self {
            Data::Numbers(dtype, _) => Type::Number(*dtype),
            Data::Nothing => Type::Number(DType::Float64),
            Data::Raw(..) => return argument("the bytes of elements need a type"),
            Data::Lists { values, .. } => Type::List(values.kind(true)?.into()),
            Data::References(_) => Type::Reference,
            Data::Texts(texts) => {
                let longest = texts.iter().map(|text| text.len()).max().unwrap_or(0).max(1);
                let all: usize = texts.iter().map(|text| text.len() + 32).sum();
                if is_long || texts.is_empty() || longest.saturating_mul(texts.len()) > 2 * all || longest > MOST {
                    Type::LongText
                } else {
                    Type::Text(longest as u32)
                }
            }
            Data::Table(fields) => {
                let part = |field: &Field<'_>| Ok((field.name.into(), field.shape.to_vec(), field.data.kind(is_long)?));
                Type::Table(fields.iter().map(part).collect::<Result<_>>()?)
            }
        })
    }
}

/// The bytes of so many elements in a file that has them in this way. Texts and lists of any length go there right away.
pub fn encode<'a>(data: &Data<'a>, datatype: &Datatype, count: usize, out: &mut dyn Out) -> Result<Cow<'a, [u8]>> {
    if count == 0 && data.is_empty() {
        return Ok((&[][..]).into());
    }
    if let &Data::Raw(size, bytes) = data {
        if size != datatype.size || bytes.len() != count * size {
            let (has, wants) = (bytes.len(), count * datatype.size);
            return argument(format!("there are {has} bytes for elements that have {wants}"));
        }
        return Ok(bytes.into());
    }
    let columns = Column::of(datatype)?;
    if let [column] = &columns[..]
        && column.names.is_empty()
        && column.is_whole(datatype.size)
    {
        return items(data, column, count * column.count(), out);
    }
    let mut elements = vec![0; count * datatype.size];
    let mut used = 0;
    for column in &columns {
        let part = find(data, &column.names)?;
        used += 1;
        let packed = items(&part, column, count * column.count(), out)?;
        column.put(&packed, datatype.size, &mut elements);
    }
    if used < parts(data) {
        let names: Vec<_> = columns.iter().map(|column| column.names.join("/")).collect();
        return argument(format!("the elements have the parts {names:?}, and no others"));
    }
    Ok(elements.into())
}

impl Type {
    /// One value, as a dataset of this type has it for the elements that nobody has written.
    pub fn fill(&self, value: Data<'_>) -> Result<Vec<u8>> {
        struct Nowhere;
        impl Out for Nowhere {
            fn aligned(&mut self, _: u64, _: u64) -> u64 {
                NOWHERE
            }
            fn write_at(&mut self, _: &[u8], _: u64) -> Result<()> {
                unsupported("only what has the same size in each element can have a fill value")
            }
            fn write_long(&mut self, bytes: &[u8], at: u64, _: Option<usize>) -> Result<()> {
                self.write_at(bytes, at)
            }
        }
        Ok(encode(&value, &Datatype::parse(&self.message())?, 1, &mut Nowhere)?.into_owned())
    }
}

/// How many columns there are.
fn parts(data: &Data<'_>) -> usize {
    match data {
        Data::Table(fields) => fields.iter().map(|field| parts(&field.data)).sum(),
        _ => 1,
    }
}

/// The part with these names, one inside of the other.
fn find<'a>(data: &Data<'a>, names: &[String]) -> Result<Data<'a>> {
    let Some((name, rest)) = names.split_first() else { return Ok(*data) };
    let Data::Table(fields) = data else {
        return argument(format!("the elements have several parts, and one of them is {name}. A dict has all of them"));
    };
    match fields.iter().find(|field| field.name == name) {
        Some(field) => find(&field.data, rest),
        None => argument(format!("the part {name} of the elements is missing")),
    }
}

/// So many numbers, texts, lists or references, as a column has them.
fn items<'a>(data: &Data<'a>, column: &Column, count: usize, out: &mut dyn Out) -> Result<Cow<'a, [u8]>> {
    let found = data.count(1)?;
    if found != count {
        return argument(format!("there are {found} values for {count} places"));
    }
    if count == 0 && data.is_empty() {
        return Ok((&[][..]).into());
    }
    match (data, &column.item) {
        (&Data::Numbers(dtype, bytes), Item::Number(number)) => numbers(dtype, bytes, *number),
        (Data::Texts(texts), &Item::Text(padding)) => fixed(texts, padding, column.size),
        (Data::Texts(texts), Item::LongText) => {
            Ok(heap(out, texts.iter().map(|text| (text.len(), text.as_bytes())))?.into())
        }
        (Data::Lists { offsets, values }, Item::List(base)) => {
            let bytes = encode(values, base, values.count(1)?, out)?;
            let lists = offsets.windows(2).map(|ends| {
                let (start, end) = (ends[0] as usize, ends[1] as usize);
                (end - start, &bytes[start * base.size..end * base.size])
            });
            Ok(heap(out, lists)?.into())
        }
        (Data::References(all), Item::Reference(0)) if column.size == 8 => {
            // Address 0 is that of the file itself, where no object is.
            Ok(all.iter().flat_map(|address| address.unwrap_or(0).to_le_bytes()).collect::<Vec<_>>().into())
        }
        (_, Item::Reference(kind)) if *kind != 0 => unsupported("references of this kind cannot be written"),
        _ => argument(format!("{} cannot be written where the file has {}", title(data), column.item.title())),
    }
}

fn title(data: &Data<'_>) -> &'static str {
    match data {
        Data::Numbers(..) => "numbers",
        Data::Texts(_) => "text",
        Data::Lists { .. } => "lists",
        Data::Table(_) => "tables",
        Data::References(_) => "references",
        Data::Raw(..) => "bytes",
        Data::Nothing => "nothing",
    }
}

/// Numbers in memory as a file has them. Whole numbers that do not fit are an error, and floats are rounded.
fn numbers(dtype: DType, bytes: &[u8], number: Number) -> Result<Cow<'_, [u8]>> {
    let into = number.dtype()?;
    let bytes = between(dtype, bytes, into)?;
    if number.is_plain() {
        if number.size == 1 || !number.is_swapped() {
            return Ok(bytes);
        }
        let mut bytes = bytes.into_owned();
        swap(number.size, &mut bytes);
        return Ok(bytes.into());
    }
    match number.kind {
        Kind::Bool if number.size == 1 => Ok(bytes),
        // Some detectors have numbers with fewer bits than there is room for.
        Kind::Integer { order: Order::Little, bits: Bits { at: 0, count }, is_signed }
            if number.size == into.size() =>
        {
            let fits = |number: &[u8]| {
                let mut wide = [0; 8];
                wide[..number.len()].copy_from_slice(number);
                let value = u64::from_le_bytes(wide);
                if is_signed { value >> (count - 1) == 0 } else { value >> count == 0 }
            };
            if !bytes.chunks_exact(number.size).all(fits) {
                return argument(format!("some of these numbers do not fit into the {count} bits that the file has"));
            }
            Ok(bytes)
        }
        _ => unsupported("the file has numbers of a rare form, which cannot be written yet"),
    }
}

fn fixed<'a>(texts: &[&str], padding: Padding, size: usize) -> Result<Cow<'a, [u8]>> {
    let filler = if padding == Padding::Spaces { b' ' } else { 0 };
    let room = if padding == Padding::Zero { size - 1 } else { size };
    let mut bytes = vec![filler; texts.len() * size];
    for (text, slot) in texts.iter().zip(bytes.chunks_exact_mut(size)) {
        if text.len() > room {
            return argument(format!("{text:?} has {} bytes, and the file has room for {room}", text.len()));
        }
        slot[..text.len()].copy_from_slice(text.as_bytes());
        if padding == Padding::Zero {
            slot[text.len()] = 0;
        }
    }
    Ok(bytes.into())
}

/// The smallest piece of a heap that HDF5 reads has so many bytes.
const PIECE: usize = GlobalHeap::USUAL as usize;

/// Puts lists into pieces of a heap, and says for each how many elements it has and where it is.
pub fn heap<'a>(out: &mut dyn Out, lists: impl Iterator<Item = (usize, &'a [u8])>) -> Result<Vec<u8>> {
    /// A piece ends when it has so many bytes.
    const FULL: usize = 1 << 20;
    let mut slots = Pen::default();
    // The lists that are not in the file yet, the slots that wait for their address, and the last piece, if there is room
    // in it.
    let (mut new, mut waiting) = (Pen::default(), vec![]);
    let mut open = out.take_piece();
    let mut index = open.as_ref().map_or(0, |open| open.last);
    for (count, bytes) in lists {
        let Ok(count) = u32::try_from(count) else { return argument("a list is too long") };
        if bytes.is_empty() {
            waiting.push((0, 0));
            continue;
        }
        let has_room = match &open {
            // Behind the lists is a head for what is free.
            Some(open) => open.used + new.0.len() + 16 + bytes.len().next_multiple_of(8) + 16 <= PIECE,
            None => new.0.len() < FULL,
        };
        if !has_room || index == u16::MAX {
            if let Some(piece) = finish(out, open.take(), &mut new, index, &mut waiting, &mut slots)? {
                out.keep_piece(piece);
            }
            index = 0;
        }
        index += 1;
        new = new.u16(index).u16(0).u32(0).u64(bytes.len() as u64).put(bytes).pad();
        waiting.push((count, index));
    }
    if let Some(piece) = finish(out, open, &mut new, index, &mut waiting, &mut slots)? {
        out.keep_piece(piece);
    }
    Ok(slots.0)
}

/// Writes lists into a piece of the heap, or into a new one. The answer is the piece, if there is room for more.
fn finish(
    out: &mut dyn Out,
    piece: Option<Piece>,
    new: &mut Pen,
    last: u16,
    waiting: &mut Vec<(u32, u16)>,
    slots: &mut Pen,
) -> Result<Option<Piece>> {
    let mut lists = std::mem::take(new);
    let mut address = 0;
    let mut now = piece;
    if !lists.0.is_empty() {
        let len = lists.0.len();
        // What is left belongs to object 0.
        let with_rest = |lists: Pen, free: usize| lists.u64(0).u64(free as u64);
        now = Some(match now {
            Some(Piece { at, used, .. }) => {
                lists = with_rest(lists, PIECE - used - len);
                out.write_at(&lists.0, at + used as u64)?;
                Piece { at, used: used + len, last }
            }
            None => {
                let size = (16 + len + 16).max(PIECE);
                let head = Pen(b"GCOL\x01\0\0\0".to_vec()).u64(size as u64).put(&lists.0);
                let mut whole = with_rest(head, size - 16 - len).0;
                whole.resize(size, 0);
                let at = out.for_numbers(size as u64, 8);
                out.write_at(&whole, at)?;
                Piece { at, used: if size == PIECE { 16 + len } else { PIECE }, last }
            }
        });
        address = now.as_ref().map_or(0, |piece| piece.at);
    }
    for (count, index) in waiting.drain(..) {
        let address = if index > 0 { address } else { 0 };
        *slots = std::mem::take(slots).u32(count).u64(address).u32(index.into());
    }
    Ok(now.filter(|piece| piece.used + 40 <= PIECE))
}
