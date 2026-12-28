//! Puts the structures of a file together, byte by byte.

use bolide_base::DType;

use super::pack::FillTime;
use crate::btree2::bytes_for;
use crate::cursor::lookup3;
use crate::file::NamedType;
use crate::object::kind;

/// An address that leads nowhere.
pub const NOWHERE: u64 = u64::MAX;

#[derive(Default)]
pub struct Pen(pub Vec<u8>);

impl Pen {
    pub fn put(mut self, bytes: &[u8]) -> Self {
        self.0.extend_from_slice(bytes);
        self
    }

    pub fn u16(self, number: u16) -> Self {
        self.put(&number.to_le_bytes())
    }

    pub fn u32(self, number: u32) -> Self {
        self.put(&number.to_le_bytes())
    }

    pub fn u64(self, number: u64) -> Self {
        self.put(&number.to_le_bytes())
    }

    pub fn all(self, numbers: &[u64]) -> Self {
        numbers.iter().fold(self, |pen, &number| pen.u64(number))
    }

    /// Zeros up to a multiple of 8 bytes.
    pub fn pad(mut self) -> Self {
        self.0.resize(self.0.len().next_multiple_of(8), 0);
        self
    }

    /// The checksum of everything before it.
    pub fn check(self) -> Self {
        let sum = lookup3(&self.0);
        self.u32(sum)
    }
}

/// How long the axes are, or None for no elements at all. `most` says how long each of them can get, if one can grow.
pub fn space(shape: Option<&[u64]>, most: Option<&[Option<u64>]>) -> Vec<u8> {
    let Some(shape) = shape else { return vec![2, 0, 0, 2] };
    let pen = Pen(vec![2, shape.len() as u8, most.is_some().into(), (!shape.is_empty()).into()]).all(shape);
    most.into_iter().flatten().fold(pen, |pen, length| pen.u64(length.unwrap_or(u64::MAX))).0
}

/// The value of elements that nobody has written, or none for zeros. `is_early` says that there is room for all of them.
pub fn fill(value: Option<&[u8]>, time: FillTime, has_chunks: bool) -> Vec<u8> {
    // Room is made late, or for one chunk after the other.
    let flags = if has_chunks { 3 } else { 2 } | (time as u8) << 2;
    match value {
        None => vec![3, flags],
        Some(value) => Pen(vec![3, flags | 0x20]).u32(value.len() as u32).put(value).0,
    }
}

/// What the elements are.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Type {
    Number(DType),
    /// UTF-8 in so many bytes. Shorter ones have zeros behind them.
    Text(u32),
    /// UTF-8 of any length, which is in the heap of the file.
    LongText,
    /// Lists of any length, which are there too.
    List(Box<Type>),
    /// Several parts for each element: their names, the axes that they have in it, and what they are.
    Table(Vec<(String, Vec<usize>, Type)>),
    /// The place of another object.
    Reference,
    /// Whole numbers with names.
    Labels(DType, Vec<(String, i64)>),
    /// A type that is in a file already.
    Known(Vec<u8>, usize),
    /// One that has a name in a file. What is new in the same file only says where the type is.
    Named(NamedType, usize),
}

impl Type {
    /// Bytes of an element.
    pub fn size(&self) -> usize {
        match self {
            Type::Number(dtype) => dtype.size(),
            Type::Text(size) => *size as usize,
            Type::LongText | Type::List(_) => 16,
            Type::Table(parts) => {
                parts.iter().map(|(_, shape, kind)| shape.iter().product::<usize>() * kind.size()).sum()
            }
            Type::Reference => 8,
            Type::Labels(dtype, _) => dtype.size(),
            Type::Known(_, size) | Type::Named(_, size) => *size,
        }
    }

    /// Texts of any length that are ASCII.
    pub fn ascii() -> Self {
        let mut message = Type::LongText.message();
        message[2] = 0;
        Type::Known(message, 16)
    }

    pub fn is_number(&self) -> bool {
        matches!(self, Type::Number(_) | Type::Labels(..))
    }

    pub fn message(&self) -> Vec<u8> {
        match self {
            Type::Number(dtype) => number(*dtype),
            Type::Text(size) => Pen(vec![0x13, 0x11, 0, 0]).u32(*size).0,
            Type::LongText => Pen(vec![0x19, 1, 1, 0]).u32(16).put(&number(DType::UInt8)).0,
            Type::List(kind) => Pen(vec![0x19, 0, 0, 0]).u32(16).put(&kind.message()).0,
            Type::Table(parts) => {
                let size = self.size();
                let count = (parts.len() as u16).to_le_bytes();
                let mut pen = Pen(vec![0x36, count[0], count[1], 0]).u32(size as u32);
                let mut at = 0u64;
                for (name, shape, kind) in parts {
                    // Places in the element have as many bytes as its size needs.
                    let place = at.to_le_bytes();
                    pen = pen.put(name.as_bytes()).put(&[0]).put(&place[..bytes_for(size as u64)]);
                    let size = shape.iter().product::<usize>() * kind.size();
                    if !shape.is_empty() {
                        pen = pen.put(&[0x3a, 0, 0, 0]).u32(size as u32).put(&[shape.len() as u8]);
                        pen = shape.iter().fold(pen, |pen, &length| pen.u32(length as u32));
                    }
                    pen = pen.put(&kind.message());
                    at += size as u64;
                }
                pen.0
            }
            Type::Reference => Pen(vec![0x17, 0, 0, 0]).u32(8).0,
            Type::Labels(dtype, labels) => {
                let count = (labels.len() as u16).to_le_bytes();
                let pen = Pen(vec![0x38, count[0], count[1], 0]).u32(dtype.size() as u32).put(&number(*dtype));
                let pen = labels.iter().fold(pen, |pen, (name, _)| pen.put(name.as_bytes()).put(&[0]));
                labels.iter().fold(pen, |pen, (_, value)| pen.put(&value.to_le_bytes()[..dtype.size()])).0
            }
            Type::Known(message, _) => message.clone(),
            Type::Named(named, _) => named.message.to_vec(),
        }
    }
}

/// The type of numbers that lie in memory as this machine has them, which is with the lowest byte first.
fn number(dtype: DType) -> Vec<u8> {
    let whole = |size: u32, is_signed: bool| {
        let pen = Pen(vec![0x10, if is_signed { 8 } else { 0 }, 0, 0]).u32(size);
        pen.u16(0).u16(8 * size as u16).0
    };
    let float = |size: u32, exponent: u8, mantissa: u8| {
        let pen = Pen(vec![0x11, 0x20, 8 * size as u8 - 1, 0]).u32(size).u16(0).u16(8 * size as u16);
        pen.put(&[mantissa, exponent, 0, mantissa]).u32((1 << (exponent - 1)) - 1).0
    };
    // The parts have the names that h5py gives them.
    let complex = |part: Vec<u8>, size: u8| {
        let pen = Pen(vec![0x36, 2, 0, 0]).u32(2 * u32::from(size));
        pen.put(&[b'r', 0, 0]).put(&part).put(&[b'i', 0, size]).put(&part).0
    };
    match dtype {
        DType::Bool => Pen(vec![0x38, 2, 0, 0]).u32(1).put(&whole(1, true)).put(b"FALSE\0TRUE\0\0\x01").0,
        DType::UInt8 => whole(1, false),
        DType::Int8 => whole(1, true),
        DType::UInt16 => whole(2, false),
        DType::Int16 => whole(2, true),
        DType::UInt32 => whole(4, false),
        DType::Int32 => whole(4, true),
        DType::UInt64 => whole(8, false),
        DType::Int64 => whole(8, true),
        DType::Float16 => float(2, 5, 10),
        DType::BFloat16 => float(2, 8, 7),
        DType::Float32 => float(4, 8, 23),
        DType::Float64 => float(8, 11, 52),
        DType::Complex64 => complex(float(4, 8, 23), 4),
        DType::Complex128 => complex(float(8, 11, 52), 8),
    }
}

/// What an object or an attribute has instead of the message about its type, if that is the type at this address.
pub fn named(address: u64) -> Vec<u8> {
    Pen(vec![2, 2]).u64(address).0
}

/// Where a link leads.
pub enum Target<'a> {
    Object(u64),
    Path(&'a str),
    /// A file, and a path in it.
    Other(&'a str, &'a str),
}

/// The message about a link. `order` is its number, if the group counts them.
pub fn link(name: &str, target: &Target<'_>, order: Option<u64>) -> Vec<u8> {
    // The name has UTF-8 in it, and two bytes for its length.
    let flags = 0b1_0001 | if order.is_some() { 0b100 } else { 0 };
    let pen = match target {
        Target::Object(_) => Pen(vec![1, flags]),
        Target::Path(_) => Pen(vec![1, flags | 8, 1]),
        Target::Other(..) => Pen(vec![1, flags | 8, 64]),
    };
    let pen = order.into_iter().fold(pen, Pen::u64).put(&[1]).u16(name.len() as u16).put(name.as_bytes());
    match target {
        Target::Object(address) => pen.u64(*address),
        Target::Path(path) => pen.u16(path.len() as u16).put(path.as_bytes()),
        Target::Other(file, path) => {
            // The first byte is a version, and both have a zero at the end.
            let len = 1 + file.len() + 1 + path.len() + 1;
            pen.u16(len as u16).put(&[0]).put(file.as_bytes()).put(&[0]).put(path.as_bytes()).put(&[0])
        }
    }
    .0
}

/// The elements themselves, which are few.
pub fn compact(bytes: &[u8]) -> Vec<u8> {
    Pen(vec![3, 0]).u16(bytes.len() as u16).put(bytes).0
}

/// Where the elements are if they are in one piece.
pub fn flat(address: u64, bytes: u64) -> Vec<u8> {
    Pen(vec![3, 1]).u64(address).u64(bytes).0
}

/// The same for a virtual dataset, whose parts are in a heap.
pub fn parts(slot: &[u8]) -> Vec<u8> {
    Pen(vec![4, 3]).put(slot).0
}

/// The same for chunks, which an old B-tree at `index` finds.
pub fn chunked(index: u64, shape: &[u64], size: usize) -> Vec<u8> {
    let pen = Pen(vec![3, 2, shape.len() as u8 + 1]).u64(index);
    shape.iter().fold(pen, |pen, &length| pen.u32(length as u32)).u32(size as u32).0
}

/// The same with a B-tree of version 2, whose nodes have so many bytes. HDF5 can read it since version 1.10.
pub fn chunked_by(tree: u64, shape: &[u64], size: usize, node: usize) -> Vec<u8> {
    let lengths = || shape.iter().copied().chain([size as u64]);
    let bytes = lengths().map(bytes_for).max().unwrap_or(1);
    let pen = Pen(vec![4, 2, 0, shape.len() as u8 + 1, bytes as u8]);
    let pen = lengths().fold(pen, |pen, length| pen.put(&length.to_le_bytes()[..bytes]));
    // When nodes split and join, in percent.
    pen.put(&[5]).u32(node as u32).put(&[100, 40]).u64(tree).0
}

/// The same without numbers.
pub fn object_by_name(messages: &[(u16, Vec<u8>)]) -> Vec<u8> {
    let len = messages.iter().map(|(_, message)| 4 + message.len()).sum::<usize>();
    let pen = Pen(b"OHDR\x02\x02".to_vec()).u32(len as u32);
    let add = |pen: Pen, (kind, message): &(u16, Vec<u8>)| {
        pen.put(&[*kind as u8]).u16(message.len() as u16).put(&[0]).put(message)
    };
    messages.iter().fold(pen, add).check().0
}

/// An object with its messages. They get numbers, so that attributes and links stay in the order in which they came.
pub fn object(messages: &[(u16, Vec<u8>)]) -> Vec<u8> {
    let len = messages.iter().map(|(_, message)| 6 + message.len()).sum::<usize>();
    // The size has 4 bytes, and there are numbers for the attributes.
    let mut pen = Pen(b"OHDR\x02\x06".to_vec()).u32(len as u32);
    let mut attributes = 0;
    for (kind, message) in messages {
        let number = if *kind == kind::ATTRIBUTE { attributes } else { 0 };
        attributes += u16::from(*kind == kind::ATTRIBUTE);
        pen = pen.put(&[*kind as u8]).u16(message.len() as u16).put(&[0]).u16(number).put(message);
    }
    pen.check().0
}
