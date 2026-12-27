//! Datatypes: what the bytes of an element mean.

use crate::cursor::Cursor;
use crate::error::{Result, damaged, unsupported};

/// Types inside of types go no deeper than this in any real file.
const MOST_LEVELS: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Order {
    Little,
    Big,
    /// Pairs of bytes in the order of the PDP-11.
    Vax,
}

/// The part of a number that has a meaning: so many bits, from this one on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Bits {
    pub at: u32,
    pub count: u32,
}

/// How a floating-point number is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Float {
    pub order: Order,
    pub sign: u32,
    pub exponent: Bits,
    pub mantissa: Bits,
    pub bias: u32,
    /// The first bit of the mantissa is always 1, and not written.
    pub is_implied: bool,
}

/// What ends a text that is shorter than its place.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Padding {
    /// The first zero, which is always there.
    Zero,
    Zeros,
    Spaces,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Class {
    Integer {
        order: Order,
        bits: Bits,
        is_signed: bool,
    },
    Float(Float),
    /// A number that stands for its bits.
    Bits {
        order: Order,
        bits: Bits,
    },
    Text(Padding),
    /// Bytes that only the program that wrote them understands.
    Opaque(String),
    Compound(Vec<Member>),
    /// The place of another object, or of a part of a dataset.
    Reference(u8),
    /// Numbers with names.
    Enum {
        base: Box<Datatype>,
        names: Vec<(String, Vec<u8>)>,
    },
    /// A list of any length, which is somewhere else.
    List(Box<Datatype>),
    /// Text of any length.
    LongText,
    Array {
        base: Box<Datatype>,
        shape: Vec<usize>,
    },
    Complex(Box<Datatype>),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Member {
    pub name: String,
    pub at: usize,
    pub datatype: Datatype,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Datatype {
    /// Bytes of an element.
    pub size: usize,
    pub class: Class,
}

impl Datatype {
    pub fn parse(message: &[u8]) -> Result<Self> {
        Self::next(&mut Cursor::new(message), 0)
    }

    /// Where a part of the elements with this name begins, and what it is. Parts of parts have a slash in front of their name.
    pub fn part(&self, name: &str) -> Option<(usize, &Datatype)> {
        let Class::Compound(members) = &self.class else { return None };
        members.iter().find_map(|member| {
            if member.name == name {
                return Some((member.at, &member.datatype));
            }
            let (at, datatype) = member.datatype.part(name.strip_prefix(&member.name)?.strip_prefix('/')?)?;
            Some((member.at + at, datatype))
        })
    }

    fn next(cursor: &mut Cursor<'_>, level: usize) -> Result<Self> {
        if level > MOST_LEVELS {
            return damaged("a datatype never ends");
        }
        let head = cursor.u8()?;
        let (class, version) = (head & 15, head >> 4);
        let flags = cursor.uint(3)? as u32;
        let size = cursor.u32()? as usize;
        if !(1..=5).contains(&version) {
            return unsupported(format!("version {version} of datatypes is not known yet"));
        }
        if size == 0 {
            return damaged("a datatype has no bytes");
        }
        let order = if flags & 1 == 0 { Order::Little } else { Order::Big };
        let class = match class {
            0 => Class::Integer { order, bits: bits(cursor, size)?, is_signed: flags & 8 != 0 },
            1 => Class::Float(float(cursor, size, flags)?),
            2 => {
                // Only PyTables writes times. They are seconds in 4 bytes, or seconds and microseconds in 4 bytes each, and
                // the format calls both a whole number.
                let count = cursor.u16()? as usize;
                if count != 8 * size || size > 8 {
                    return damaged("a time has a wrong size");
                }
                Class::Integer { order, bits: Bits { at: 0, count: count as u32 }, is_signed: true }
            }
            3 => Class::Text(padding(flags & 15)?),
            4 => Class::Bits { order, bits: bits(cursor, size)? },
            5 => {
                let tag = cursor.take((flags & 0xff) as usize)?;
                Class::Opaque(crate::cursor::text(tag.split(|&byte| byte == 0).next().unwrap_or(&[])))
            }
            6 => {
                let members = (0..flags & 0xffff).map(|_| member(cursor, size, version, level));
                let members = members.collect::<Result<Vec<_>>>()?;
                let mut places: Vec<_> = members.iter().map(|member| (member.at, member.datatype.size)).collect();
                places.sort_unstable();
                if places.windows(2).any(|two| two[0].0 + two[0].1 > two[1].0) {
                    return damaged("two members of a compound have the same bytes");
                }
                Class::Compound(members)
            }
            7 => Class::Reference((flags & 15) as u8),
            8 => {
                let base = Self::next(cursor, level + 1)?;
                if base.size != size || !matches!(base.class, Class::Integer { .. }) {
                    return damaged("the names of numbers belong to something else");
                }
                let names = (0..flags & 0xffff).map(|_| name(cursor, version)).collect::<Result<Vec<_>>>()?;
                let values = names.into_iter().map(|name| Ok((name, cursor.take(size)?.to_vec())));
                Class::Enum { names: values.collect::<Result<_>>()?, base: base.into() }
            }
            9 => {
                let base = Self::next(cursor, level + 1)?;
                match flags & 15 {
                    0 => Class::List(base.into()),
                    1 => Class::LongText,
                    kind => return unsupported(format!("lists of the kind {kind} are not known yet")),
                }
            }
            10 => {
                let axes = cursor.u8()?;
                cursor.skip(if version < 3 { 3 } else { 0 })?;
                let shape = (0..axes).map(|_| Ok(cursor.u32()? as usize)).collect::<Result<Vec<_>>>()?;
                cursor.skip(if version < 3 { 4 * usize::from(axes) } else { 0 })?;
                let base = Self::next(cursor, level + 1)?;
                array(base, shape, size)?
            }
            11 => {
                let base = Self::next(cursor, level + 1)?;
                if flags != 1 || !matches!(base.class, Class::Float(_)) || base.size * 2 != size {
                    return unsupported("complex numbers of this kind are not known yet");
                }
                Class::Complex(base.into())
            }
            _ => return unsupported(format!("datatypes of the class {class} are not known yet")),
        };
        Ok(Self { size, class })
    }
}

fn bits(cursor: &mut Cursor<'_>, size: usize) -> Result<Bits> {
    let bits = Bits { at: cursor.u16()?.into(), count: cursor.u16()?.into() };
    check(bits, size)?;
    Ok(bits)
}

fn check(bits: Bits, size: usize) -> Result<()> {
    if bits.count == 0 || (bits.at + bits.count) as usize > 8 * size {
        return damaged("a number has more bits than it has room for");
    }
    Ok(())
}

fn float(cursor: &mut Cursor<'_>, size: usize, flags: u32) -> Result<Float> {
    cursor.skip(4)?;
    let mut bits = || Ok(Bits { at: cursor.u8()?.into(), count: cursor.u8()?.into() });
    let (exponent, mantissa): (Bits, Bits) = (bits()?, bits()?);
    let bias = cursor.u32()?;
    let sign = flags >> 8 & 0xff;
    let mut parts = [exponent, mantissa, Bits { at: sign, count: 1 }];
    parts.iter().try_for_each(|&bits| check(bits, size))?;
    parts.sort_by_key(|bits| bits.at);
    if parts.windows(2).any(|two| two[0].at + two[0].count > two[1].at) {
        return damaged("two parts of a number have the same bits");
    }
    let order = match (flags & 1, flags >> 6 & 1) {
        (0, 0) => Order::Little,
        (1, 0) => Order::Big,
        (1, _) => Order::Vax,
        _ => return damaged("a number has an unknown order of bytes"),
    };
    Ok(Float { order, sign, exponent, mantissa, bias, is_implied: flags >> 4 & 3 == 2 })
}

fn padding(kind: u32) -> Result<Padding> {
    match kind {
        0 => Ok(Padding::Zero),
        1 => Ok(Padding::Zeros),
        2 => Ok(Padding::Spaces),
        _ => unsupported(format!("text with the padding {kind} is not known yet")),
    }
}

/// Before version 3, names were filled up to a multiple of 8 bytes.
fn name(cursor: &mut Cursor<'_>, version: u8) -> Result<String> {
    let start = cursor.at();
    let name = cursor.text()?;
    if version < 3 {
        let len = cursor.at() - start;
        cursor.skip(len.next_multiple_of(8) - len)?;
    }
    Ok(name)
}

fn member(cursor: &mut Cursor<'_>, size: usize, version: u8, level: usize) -> Result<Member> {
    let name = name(cursor, version)?;
    let at = cursor.uint(if version < 3 { 4 } else { crate::btree2::bytes_for(size as u64) })? as usize;
    let mut shape = vec![];
    if version == 1 {
        // Arrays were not types of their own then.
        let axes = usize::from(cursor.u8()?).min(4);
        cursor.skip(11)?;
        shape = (0..4).map(|_| Ok(cursor.u32()? as usize)).collect::<Result<Vec<_>>>()?;
        shape.truncate(axes);
    }
    let mut datatype = Datatype::next(cursor, level + 1)?;
    if !shape.is_empty() {
        let size = shape.iter().try_fold(datatype.size, |all, &length| all.checked_mul(length)).unwrap_or(0);
        datatype = Datatype { size, class: array(datatype, shape, size)? };
    }
    if at.checked_add(datatype.size).is_none_or(|end| end > size) {
        return damaged("a part of an element lies outside of it");
    }
    Ok(Member { name, at, datatype })
}

fn array(base: Datatype, shape: Vec<usize>, size: usize) -> Result<Class> {
    let bytes = shape.iter().try_fold(base.size, |all, &length| all.checked_mul(length));
    if bytes != Some(size) || size == 0 {
        return damaged("an array has another size than its elements");
    }
    Ok(Class::Array { base: base.into(), shape })
}
