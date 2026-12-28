//! The filter scaleoffset, which writes the distance to the smallest number of a chunk with as few bits as possible.

use bolide_codecs::Buffer;
use bolide_codecs::bits::{Bits, Writer};

use super::{Filter, id};
use crate::convert::{Kind, Number, swap};
use crate::datatype::{Class, Datatype, Order};
use crate::error::{Result, argument, damaged, unsupported};

/// The bytes in front of the numbers: how many bits they have, and the smallest of them.
const HEAD: usize = 21;

pub fn undo(filter: &Filter, packed: &[u8], out: &mut [u8]) -> Result<usize> {
    let param = |i| filter.param(i);
    let (kind, factor, count, is_float, size) = (param(0)?, param(1)? as i32, param(2)?, param(3)? == 1, param(4)?);
    let (is_big, has_fill) = (param(6)? == 1, param(7)? == 1);
    let Some(all) = count.checked_mul(size).filter(|&all| all <= out.len()) else {
        return damaged("scaleoffset describes a chunk of another size");
    };
    if ![1, 2, 4, 8].contains(&size) || is_float && (kind != 0 || size < 4) {
        return unsupported("this way to use the filter scaleoffset is not known");
    }
    let out = &mut out[..all];
    let full = 8 * size as u32;
    if !is_float && factor == full as i32 {
        let Some(data) = packed.get(..all) else { return damaged("a chunk ends too early") };
        out.copy_from_slice(data);
        return Ok(all);
    }
    let Some((head, data)) = packed.split_at_checked(HEAD) else { return damaged("a chunk ends too early") };
    let bits = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
    let mut least = [0; 8];
    let known = usize::from(head[4]).min(8);
    least[..known].copy_from_slice(&head[5..5 + known]);
    let least = u64::from_le_bytes(least);
    if bits > full {
        return damaged("scaleoffset has more bits than the type");
    }
    if bits == full {
        let Some(data) = data.get(..all) else { return damaged("a chunk ends too early") };
        out.copy_from_slice(data);
    } else {
        let mut fill = 0;
        for i in 0..size.div_ceil(4) {
            fill |= (filter.params.get(8 + i).copied().unwrap_or(0) as u64) << (32 * i);
        }
        // The highest number stands for the fill value, if there is one.
        let fill = has_fill.then_some(((1 << bits) - 1, fill));
        let mut input = Bits::new(data);
        let mut write = |change: &dyn Fn(u64) -> u64| {
            for out in out.chunks_exact_mut(size) {
                let number = input.get(bits);
                let number = match fill {
                    Some((mark, fill)) if number == mark => fill,
                    _ => change(number),
                };
                out.copy_from_slice(&number.to_le_bytes()[..size]);
            }
        };
        match (is_float, size) {
            (false, _) => write(&|number| number.wrapping_add(least)),
            (true, 4) => {
                let (scale, least) = (10f32.powf(factor as f32), f32::from_bits(least as u32));
                write(&|number| ((number as i32 as f32) / scale + least).to_bits().into());
            }
            (true, _) => {
                let (scale, least) = (10f64.powf(factor.into()), f64::from_bits(least));
                write(&|number| ((number as i64 as f64) / scale + least).to_bits());
            }
        }
        input.check()?;
    }
    if is_big {
        out.chunks_exact_mut(size).for_each(<[u8]>::reverse);
    }
    Ok(all)
}

/// The filter for chunks of so many numbers. `scale` is how many decimal places of floats stay. For whole numbers it is how
/// many bits they get at least, and 0 lets each chunk find out what it needs. The fill value has a mark of its own.
pub fn of(datatype: &Datatype, scale: i32, count: u64, fill: &[u8]) -> Result<Filter> {
    let size = datatype.size;
    let (class, sign, order, kind) = match datatype.class {
        Class::Integer { is_signed, order, bits } => {
            (0, u32::from(is_signed), order, Kind::Integer { order, bits, is_signed })
        }
        Class::Float(float) if size >= 4 => (1, 0, float.order, Kind::Float(float)),
        _ => return argument("only whole numbers, and floats of 4 or 8 bytes, can be written with a scale"),
    };
    if !(Number { size, kind, is_complex: false }).is_plain()
        || !(-300..=300).contains(&scale)
        || class == 0 && scale < 0
    {
        return argument(format!("such numbers cannot be written with the scale {scale}"));
    }
    let is_big = order == Order::Big;
    let mut value = [0; 8];
    for (i, &byte) in fill.iter().enumerate().take(size) {
        value[if is_big { size - 1 - i } else { i }] = byte;
    }
    let value = u64::from_le_bytes(value);
    let kind = if class == 1 { 0 } else { 2 };
    let mut params = vec![kind, scale as u32, count as u32, class, size as u32, sign, is_big.into(), 1];
    params.extend([value as u32, (value >> 32) as u32]);
    params.resize(20, 0);
    Ok(Filter::new(id::SCALEOFFSET, params))
}

/// Packs a chunk. The answer is how many bytes it has then, or None if this cannot be done to it. Whole numbers stay as they
/// are, even if somebody has asked for fewer bits than they need: each chunk says how many it has.
pub fn apply(filter: &Filter, plain: &[u8], out: &mut Buffer) -> Result<Option<usize>> {
    let param = |i| filter.param(i);
    let (kind, factor, count, is_float, size) = (param(0)?, param(1)? as i32, param(2)?, param(3)? == 1, param(4)?);
    let (is_signed, is_big, has_fill) = (param(5)? == 1, param(6)? == 1, param(7)? == 1);
    if count.checked_mul(size) != Some(plain.len()) || is_float && kind != 0 {
        return Ok(None);
    }
    if !is_float && factor == 8 * size as i32 {
        // As the numbers are, and without anything in front of them.
        out.sized(plain.len())?.copy_from_slice(plain);
        return Ok(Some(plain.len()));
    }
    let mut swapped = vec![];
    if is_big {
        swapped = plain.to_vec();
        swap(size, &mut swapped);
    }
    let plain = if is_big { &swapped } else { plain };
    let word = |i: usize| u64::from(filter.params.get(i).copied().unwrap_or(0));
    let fill = has_fill.then(|| word(8) | word(9) << 32);
    let pack = match (is_float, is_signed, size) {
        (false, false, 1) => pack::<u8, 1>,
        (false, true, 1) => pack::<i8, 1>,
        (false, false, 2) => pack::<u16, 2>,
        (false, true, 2) => pack::<i16, 2>,
        (false, false, 4) => pack::<u32, 4>,
        (false, true, 4) => pack::<i32, 4>,
        (false, false, 8) => pack::<u64, 8>,
        (false, true, 8) => pack::<i64, 8>,
        (true, _, 4) => pack::<f32, 4>,
        (true, _, 8) => pack::<f64, 8>,
        _ => return Ok(None),
    };
    pack(plain, fill, factor, out).map(Some)
}

fn pack<T: Scaled, const SIZE: usize>(plain: &[u8], fill: Option<u64>, factor: i32, out: &mut Buffer) -> Result<usize> {
    let (numbers, _) = plain.as_chunks::<SIZE>();
    let read = |bytes: &[u8; SIZE]| {
        let mut number = [0; 8];
        number[..SIZE].copy_from_slice(bytes);
        T::of(u64::from_le_bytes(number))
    };
    let (scale, fill) = (T::scale(factor), fill.map(T::of));
    let is_fill = |number: T| fill.is_some_and(|fill| number.is_like(fill, scale));
    let ends = numbers.iter().map(read).filter(|&number| !is_fill(number)).fold(None, |ends, number| match ends {
        None => Some((number, number)),
        Some((least, most)) => {
            Some((if number < least { number } else { least }, if number > most { number } else { most }))
        }
    });
    let (least, most) = ends.unwrap_or((T::of(0), T::of(0)));
    let full = 8 * SIZE as u32;
    // One more number stands for the fill value.
    let count = T::count(least, most, scale).and_then(|count| count.checked_add(fill.is_some().into()));
    let bits = count.map_or(full, |count| bits_for(count).max(T::least_bits(factor)));
    let is_odd = bits < full && T::CAN_BE_ODD && !numbers.iter().all(|number| read(number).is_finite());
    let is_plain = bits >= full || is_odd;
    // The HDF5 library writes one byte more than it needs, and may want to find it.
    let len = HEAD + if is_plain { plain.len() } else { (numbers.len() as u64 * u64::from(bits) / 8) as usize + 1 };
    let all = out.sized(len + Writer::SPARE)?;
    all[..4].copy_from_slice(&(if is_plain { full } else { bits }).to_le_bytes());
    all[4] = 8;
    all[5..13].copy_from_slice(&least.bits().to_le_bytes());
    all[13..HEAD].fill(0);
    if is_plain {
        all[HEAD..HEAD + plain.len()].copy_from_slice(plain);
        return Ok(len);
    }
    let mark = (1 << bits) - 1;
    let mut writer = Writer::new(&mut all[HEAD..]);
    for number in numbers {
        let number = read(number);
        writer.put(if is_fill(number) { mark } else { number.steps(least, scale) }, bits);
    }
    writer.finish();
    Ok(len)
}

/// So many bits have so many different numbers.
fn bits_for(count: u64) -> u32 {
    count.saturating_sub(1).checked_ilog2().map_or(0, |bits| bits + 1)
}

/// Numbers that are written as steps from the smallest one of a chunk.
trait Scaled: Copy + PartialOrd {
    /// Whether some of them are no numbers, or infinite.
    const CAN_BE_ODD: bool;
    /// How many steps there are from 0 to 1, and the reverse of that.
    type Scale: Copy;

    fn scale(factor: i32) -> Self::Scale;
    fn least_bits(factor: i32) -> u32;
    fn of(bits: u64) -> Self;
    fn bits(self) -> u64;
    fn is_finite(self) -> bool;
    fn is_like(self, fill: Self, scale: Self::Scale) -> bool;
    /// How many numbers there are between these two, with both of them, or None if there are too many.
    fn count(least: Self, most: Self, scale: Self::Scale) -> Option<u64>;
    fn steps(self, least: Self, scale: Self::Scale) -> u64;
}

macro_rules! whole {
    ($($type:ident as $unsigned:ident),*) => {
        $(impl Scaled for $type {
            const CAN_BE_ODD: bool = false;
            type Scale = ();

            fn scale(_: i32) {}

            fn least_bits(factor: i32) -> u32 {
                factor.max(0) as u32
            }

            #[inline(always)]
            fn of(bits: u64) -> Self {
                bits as Self
            }

            fn bits(self) -> u64 {
                self as u64
            }

            fn is_finite(self) -> bool {
                true
            }

            #[inline(always)]
            fn is_like(self, fill: Self, _: ()) -> bool {
                self == fill
            }

            fn count(least: Self, most: Self, scale: ()) -> Option<u64> {
                most.steps(least, scale).checked_add(1)
            }

            #[inline(always)]
            fn steps(self, least: Self, _: ()) -> u64 {
                (self.wrapping_sub(least) as $unsigned).into()
            }
        })*
    };
}
whole!(u8 as u8, i8 as u8, u16 as u16, i16 as u16, u32 as u32, i32 as u32, u64 as u64, i64 as u64);

/// These calculate exactly as the HDF5 library does, so that the same places stay.
macro_rules! floats {
    ($($type:ident, $bits:ident, $whole:ident);*) => {
        $(impl Scaled for $type {
            const CAN_BE_ODD: bool = true;
            type Scale = (Self, Self);

            fn scale(places: i32) -> (Self, Self) {
                let ten: Self = 10.0;
                (ten.powf(places as Self), ten.powf(-places as Self))
            }

            fn least_bits(_: i32) -> u32 {
                0
            }

            #[inline(always)]
            fn of(bits: u64) -> Self {
                Self::from_bits(bits as $bits)
            }

            fn bits(self) -> u64 {
                self.to_bits().into()
            }

            fn is_finite(self) -> bool {
                $type::is_finite(self)
            }

            #[inline(always)]
            fn is_like(self, fill: Self, (_, near): (Self, Self)) -> bool {
                (self - fill).abs() < near
            }

            fn count(least: Self, most: Self, (scale, _): (Self, Self)) -> Option<u64> {
                let span = (most * scale - least * scale).round();
                // What is no number is not smaller than this.
                (span < $whole::MAX as Self / 2.0).then(|| span as u64 + 1)
            }

            #[inline(always)]
            fn steps(self, least: Self, (scale, _): (Self, Self)) -> u64 {
                (self * scale - least * scale).round() as $whole as u64
            }
        })*
    };
}
floats!(f32, u32, i32; f64, u64, i64);
