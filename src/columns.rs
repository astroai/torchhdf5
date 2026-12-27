//! What an element is made of. A number, a text or a list makes one tensor. An element with named parts makes one for
//! each of them.

use bolide_base::{DType, stores};

use crate::convert::{Converter, Kind, Number, gather};
use crate::datatype::{Bits, Class, Datatype, Member, Order, Padding};
use crate::error::{Result, damaged, unsupported};

/// What a tensor has at each place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Item {
    Number(Number),
    Text(Padding),
    /// The place of a text in the heap of the file.
    LongText,
    /// The place of a list of these.
    List(Box<Datatype>),
    /// The place of another object, or of a part of a dataset.
    Reference(u8),
}

#[derive(Clone, Debug)]
pub struct Column {
    /// The name of the part, and of the parts in which it is.
    pub names: Vec<String>,
    /// Where it begins in an element.
    at: usize,
    /// The arrays that it is in: how long they are, and the bytes from one entry to the next.
    axes: Vec<(usize, usize)>,
    pub item: Item,
    /// Bytes of an item in the file.
    pub size: usize,
    /// Names of numbers.
    pub labels: Vec<(String, i64)>,
}

impl Item {
    /// What it is, for a message.
    pub fn title(&self) -> &'static str {
        match self {
            Item::Number(_) => "numbers",
            Item::Text(_) | Item::LongText => "text",
            Item::List(_) => "lists",
            Item::Reference(_) => "references",
        }
    }
}

impl Column {
    /// Whether its items, one after the other, are all bytes of an element of this size.
    pub fn is_whole(&self, size: usize) -> bool {
        self.at == 0 && self.count() * self.size == size
    }

    /// Puts its items into elements of so many bytes.
    pub fn put(&self, items: &[u8], size: usize, elements: &mut [u8]) {
        fn walk(axes: &[(usize, usize)], place: usize, work: &mut dyn FnMut(usize)) {
            match axes.split_first() {
                None => work(place),
                Some((&(length, step), rest)) => (0..length).for_each(|i| walk(rest, place + i * step, work)),
            }
        }
        let mut places = vec![];
        walk(&self.axes, self.at, &mut |place| places.push(place));
        let mut items = items.chunks_exact(self.size);
        for element in elements.chunks_exact_mut(size) {
            for (place, item) in places.iter().zip(&mut items) {
                element[*place..*place + self.size].copy_from_slice(item);
            }
        }
    }

    /// How many numbers, texts or lists an element of this type has. Those with parts count as one.
    pub fn each(datatype: &Datatype) -> Result<usize> {
        Ok(match &Self::of(datatype)?[..] {
            [column] if column.names.is_empty() => column.count(),
            _ => 1,
        })
    }

    /// The axes that it has behind those of the dataset.
    pub fn shape(&self) -> impl Iterator<Item = usize> {
        self.axes.iter().map(|axis| axis.0)
    }

    /// How many items there are in one element.
    pub fn count(&self) -> usize {
        self.shape().product()
    }

    pub fn dtype(&self) -> Result<DType> {
        match &self.item {
            Item::Number(number) => number.dtype(),
            _ => unsupported("only numbers have a dtype"),
        }
    }

    /// All parts of an element.
    pub fn of(datatype: &Datatype) -> Result<Vec<Column>> {
        let mut columns = vec![];
        let start = Column { names: vec![], at: 0, axes: vec![], item: Item::LongText, size: 0, labels: vec![] };
        start.add(datatype, &mut columns)?;
        Ok(columns)
    }

    fn add(mut self, datatype: &Datatype, columns: &mut Vec<Column>) -> Result<()> {
        // Types inside of types can describe more parts than there is room for.
        if columns.len() > 1 << 16 {
            return damaged("an element has too many parts");
        }
        self.size = datatype.size;
        let number = |kind| Item::Number(Number { size: datatype.size, kind, is_complex: false });
        self.item = match &datatype.class {
            Class::Compound(members) => match complex(members, datatype.size) {
                Some(Class::Float(float)) => {
                    Item::Number(Number { size: datatype.size / 2, kind: Kind::Float(*float), is_complex: true })
                }
                _ => {
                    for member in members {
                        let mut part = self.clone();
                        part.names.push(member.name.clone());
                        part.at += member.at;
                        part.add(&member.datatype, columns)?;
                    }
                    return Ok(());
                }
            },
            Class::Array { base, shape } => {
                let mut step = datatype.size;
                for &length in shape {
                    step /= length;
                    self.axes.push((length, step));
                }
                return self.add(base, columns);
            }
            Class::Opaque(_) => {
                self.axes.push((datatype.size, 1));
                self.size = 1;
                Item::Number(Number { size: 1, kind: bytes(), is_complex: false })
            }
            &Class::Integer { order, bits, is_signed } => number(Kind::Integer { order, bits, is_signed }),
            &Class::Bits { order, bits } => number(Kind::Integer { order, bits, is_signed: false }),
            Class::Float(float) => number(Kind::Float(*float)),
            Class::Complex(base) => {
                let Class::Float(float) = base.class else { return unsupported("complex numbers of whole numbers") };
                Item::Number(Number { size: base.size, kind: Kind::Float(float), is_complex: true })
            }
            Class::Enum { base, names } => {
                let Class::Integer { order, bits, is_signed } = base.class else {
                    return damaged("the names of numbers belong to something else");
                };
                let kind = Kind::Integer { order, bits, is_signed };
                self.labels = labels(Number { size: base.size, kind, is_complex: false }, names)?;
                let has =
                    |name: &str, value| self.labels.iter().any(|label| (label.0.as_str(), label.1) == (name, value));
                if self.labels.len() == 2 && has("FALSE", 0) && has("TRUE", 1) {
                    self.labels.clear();
                    number(Kind::Bool)
                } else {
                    number(kind)
                }
            }
            &Class::Text(padding) => Item::Text(padding),
            Class::LongText => Item::LongText,
            Class::List(base) => Item::List(base.clone()),
            &Class::Reference(kind) => Item::Reference(kind),
        };
        columns.push(self);
        Ok(())
    }
}

/// Pairs of numbers, as two entries of an array, if the parts of an element are a real and an imaginary number.
pub fn pairs(datatype: &Datatype) -> Option<Column> {
    let Class::Compound(members) = &datatype.class else { return None };
    let &Class::Integer { order, bits, is_signed } = complex(members, datatype.size)? else { return None };
    let size = datatype.size / 2;
    let item = Item::Number(Number { size, kind: Kind::Integer { order, bits, is_signed }, is_complex: false });
    Some(Column { names: vec![], at: 0, axes: vec![(2, size)], item, size, labels: vec![] })
}

fn bytes() -> Kind {
    Kind::Integer { order: Order::Little, bits: Bits { at: 0, count: 8 }, is_signed: false }
}

/// The type of both parts, if an element is a complex number. The format had none of its own until version 2.0 of the
/// library, so programs write two parts with these names.
fn complex(members: &[Member], size: usize) -> Option<&Class> {
    let [real, imaginary] = members else { return None };
    let names = [("r", "i"), ("re", "im"), ("real", "imag")];
    let is_pair = names.contains(&(real.name.as_str(), imaginary.name.as_str()))
        && (real.at, imaginary.at, size) == (0, real.datatype.size, 2 * real.datatype.size)
        && real.datatype == imaginary.datatype;
    is_pair.then_some(&real.datatype.class)
}

fn labels(number: Number, names: &[(String, Vec<u8>)]) -> Result<Vec<(String, i64)>> {
    let Kind::Integer { is_signed, .. } = number.kind else { return Ok(vec![]) };
    // An unsigned number of 64 bits can be too large. Then the label is of no use, and the number is.
    let converter = Converter::new(number, None)?;
    let label = |(name, value): &(String, Vec<u8>)| {
        let mut out = vec![0; converter.to()];
        converter.convert(value, &mut out)?;
        let is_negative = is_signed && out.last().is_some_and(|&byte| byte > 127);
        let mut wide = if is_negative { [255; 8] } else { [0; 8] };
        wide[..out.len()].copy_from_slice(&out);
        Ok((name.clone(), i64::from_le_bytes(wide)))
    };
    names.iter().map(label).collect()
}

/// A column that somebody wants, and how to get it out of the elements.
pub struct Want {
    at: usize,
    /// Items that have others between them, from the outermost array to the innermost.
    axes: Vec<(usize, usize)>,
    /// Bytes of the items that lie next to each other.
    run: usize,
    /// None leaves the bytes as they are.
    pub converter: Option<Converter>,
    /// Bytes of an element in the output.
    pub size: usize,
}

/// At most so many bytes are gathered before they are converted.
const BLOCK: usize = 16 << 10;

impl Want {
    pub fn new(column: &Column, dtype: Option<DType>) -> Result<Want> {
        let converter = match &column.item {
            Item::Number(number) => Some(Converter::new(*number, dtype)?),
            _ => None,
        };
        let item = converter.map_or(column.size, |converter| converter.to());
        let size = column.count().checked_mul(item);
        let Some(size) = size.filter(|&size| size > 0) else { return damaged("a part of an element has no size") };
        let mut axes = column.axes.clone();
        let mut run = column.size;
        while let Some(&(length, step)) = axes.last() {
            if step != run {
                break;
            }
            run *= length;
            axes.pop();
        }
        Ok(Want { at: column.at, axes, run, converter, size })
    }

    /// Whole elements of so many bytes, as they are.
    pub fn whole(size: usize) -> Want {
        Want { at: 0, axes: vec![], run: size, converter: None, size }
    }

    /// Whether elements of so many bytes can go to the output as they are, and be finished there.
    pub fn is_in_place(&self, element: usize) -> bool {
        self.run == element && self.converter.is_none_or(|converter| converter.is_in_place())
    }

    /// Where its bytes begin in an element, if they go to the output as they are.
    pub fn plain(&self) -> Option<usize> {
        (self.axes.is_empty() && self.converter.is_none_or(|converter| converter.is_copy())).then_some(self.at)
    }

    /// Copies elements that go to the output as they are, past the caches of the processor, and finishes them.
    pub fn bring(&self, mut bytes: &[u8], out: &mut [u8]) {
        if self.plain().is_some() {
            return stores::copy(bytes, out);
        }
        stores::fill(out, |out| {
            let (now, later) = bytes.split_at(out.len());
            out.copy_from_slice(now);
            self.finish(out);
            bytes = later;
        });
    }

    pub fn finish(&self, out: &mut [u8]) {
        if let Some(converter) = &self.converter {
            converter.finish(out);
        }
    }

    /// Fills `out` with elements that begin `step` bytes apart. Items go through `room` if they are not next to each
    /// other.
    pub fn copy(&self, from: &[u8], step: usize, out: &mut [u8], room: &mut Vec<u8>) -> Result<()> {
        let count = out.len() / self.size;
        let convert = |from: &[u8], out: &mut [u8]| match &self.converter {
            Some(converter) => converter.convert(from, out),
            None => {
                out.copy_from_slice(from);
                Ok(())
            }
        };
        let Some(from) = from.get(self.at..) else { return damaged("a chunk ends too early") };
        if self.axes.is_empty() && self.run == step {
            let Some(from) = from.get(..count * step) else { return damaged("a chunk ends too early") };
            return convert(from, out);
        }
        let packed = self.axes.iter().map(|axis| axis.0).product::<usize>() * self.run;
        if self.axes.is_empty() && self.converter.is_none_or(|converter| converter.is_copy()) {
            return gather(from, step, self.run, out);
        }
        let at_once = (BLOCK / packed).max(1);
        for (part, out) in out.chunks_mut(at_once * self.size).enumerate() {
            let Some(from) = from.get(part * at_once * step..) else { return damaged("a chunk ends too early") };
            let count = out.len() / self.size;
            room.resize(count * packed, 0);
            if self.axes.is_empty() {
                gather(from, step, self.run, room)?;
            } else {
                for (i, room) in room.chunks_exact_mut(packed).enumerate() {
                    let Some(from) = from.get(i * step..) else { return damaged("a chunk ends too early") };
                    self.flatten(&self.axes, from, room)?;
                }
            }
            convert(room, out)?;
        }
        Ok(())
    }

    fn flatten(&self, axes: &[(usize, usize)], from: &[u8], out: &mut [u8]) -> Result<()> {
        match axes {
            [] => out.copy_from_slice(&from[..self.run]),
            [(length, step)] => gather(from, *step, self.run, &mut out[..length * self.run])?,
            [(length, step), rest @ ..] => {
                let part = out.len() / length;
                for (i, out) in out.chunks_exact_mut(part).enumerate() {
                    let Some(from) = from.get(i * step..) else { return damaged("a chunk ends too early") };
                    self.flatten(rest, from, out)?;
                }
            }
        }
        Ok(())
    }
}
