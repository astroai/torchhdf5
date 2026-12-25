//! Puts the structures of a file together, byte by byte.

use bolide_base::DType;

use crate::cursor::lookup3;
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

/// How long the axes are, or None for no elements at all. If the first axis can grow, there is no limit for it.
pub fn space(shape: Option<&[u64]>, can_grow: bool) -> Vec<u8> {
    let Some(shape) = shape else { return vec![2, 0, 0, 2] };
    let pen = Pen(vec![2, shape.len() as u8, can_grow.into(), (!shape.is_empty()).into()]).all(shape);
    match shape {
        [_, rest @ ..] if can_grow => pen.u64(u64::MAX).all(rest).0,
        _ => pen.0,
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
    List(DType),
}

impl Type {
    /// Bytes of an element.
    pub fn size(&self) -> usize {
        match self {
            Type::Number(dtype) => dtype.size(),
            Type::Text(size) => *size as usize,
            Type::LongText | Type::List(_) => 16,
        }
    }

    pub fn message(&self) -> Vec<u8> {
        match self {
            Type::Number(dtype) => number(*dtype),
            Type::Text(size) => Pen(vec![0x13, 0x11, 0, 0]).u32(*size).0,
            Type::LongText => Pen(vec![0x19, 1, 1, 0]).u32(16).put(&number(DType::UInt8)).0,
            Type::List(dtype) => Pen(vec![0x19, 0, 0, 0]).u32(16).put(&number(*dtype)).0,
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
