//! Makes numbers of a tensor out of the bytes of a file. Numbers never change without being asked to: whole numbers
//! that do not fit into the type that somebody wants are an error.

use std::borrow::Cow;
use std::marker::PhantomData;

use bolide_base::DType;
use bolide_pack::wide::{Work, with_wide_vectors};

use crate::datatype::{Bits, Float, Order};
use crate::error::{Result, argument, damaged, unsupported};

const _: () = assert!(cfg!(target_endian = "little"), "only processors with the lowest byte first are supported");

/// So many bytes are converted at once where it takes more than one step. They fit into the nearest cache.
const BLOCK: usize = 4096;

/// How the file writes a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Integer {
        order: Order,
        bits: Bits,
        is_signed: bool,
    },
    Float(Float),
    /// Anything but 0 is true.
    Bool,
}

/// A number of the file: its bytes, and what they mean. A complex number has two such parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Number {
    pub size: usize,
    pub kind: Kind,
    pub is_complex: bool,
}

const HALF: (Bits, Bits, u32) = (Bits { at: 10, count: 5 }, Bits { at: 0, count: 10 }, 15);
const BRAIN: (Bits, Bits, u32) = (Bits { at: 7, count: 8 }, Bits { at: 0, count: 7 }, 127);
const SINGLE: (Bits, Bits, u32) = (Bits { at: 23, count: 8 }, Bits { at: 0, count: 23 }, 127);
const DOUBLE: (Bits, Bits, u32) = (Bits { at: 52, count: 11 }, Bits { at: 0, count: 52 }, 1023);

impl Number {
    /// The smallest type that has room for all of its values, and whether the bytes are such numbers already, apart
    /// from their order.
    fn natural(&self) -> Result<(DType, bool)> {
        self.check()?;
        let (dtype, is_plain) = match self.kind {
            Kind::Bool => (DType::Bool, false),
            Kind::Integer { bits, is_signed, order } => {
                let dtype = match (self.size.next_power_of_two(), is_signed) {
                    (1, false) => DType::UInt8,
                    (1, true) => DType::Int8,
                    (2, false) => DType::UInt16,
                    (2, true) => DType::Int16,
                    (4, false) => DType::UInt32,
                    (4, true) => DType::Int32,
                    (8, false) => DType::UInt64,
                    (8, true) => DType::Int64,
                    _ => return unsupported(format!("whole numbers of {} bytes have no tensors", self.size)),
                };
                let is_full = bits == Bits { at: 0, count: 8 * dtype.size() as u32 };
                (dtype, is_full && order != Order::Vax)
            }
            Kind::Float(float) => {
                let about = (float.exponent, float.mantissa, float.bias);
                let is_common =
                    float.is_implied && float.order != Order::Vax && float.sign as usize == 8 * self.size - 1;
                match self.size {
                    2 if is_common && about == HALF => (DType::Float16, true),
                    2 if is_common && about == BRAIN => (DType::BFloat16, true),
                    4 if is_common && about == SINGLE => (DType::Float32, true),
                    8 if is_common && about == DOUBLE => (DType::Float64, true),
                    _ if float.fits(10, -24, 15) => (DType::Float16, false),
                    _ if float.fits(23, -149, 127) => (DType::Float32, false),
                    _ if float.fits(52, -1074, 1023) => (DType::Float64, false),
                    _ => {
                        return unsupported(format!(
                            "floats of {} bytes are more precise than those of any tensor. Ask for float64 to round them",
                            self.size
                        ));
                    }
                }
            }
        };
        if !self.is_complex {
            return Ok((dtype, is_plain));
        }
        match dtype {
            DType::Float64 => Ok((DType::Complex128, is_plain)),
            // There are no tensors with complex numbers of 4 bytes in most libraries.
            DType::Float32 => Ok((DType::Complex64, is_plain)),
            DType::Float16 | DType::BFloat16 => Ok((DType::Complex64, false)),
            _ => unsupported("complex numbers with whole parts have no tensors"),
        }
    }

    pub fn dtype(&self) -> Result<DType> {
        Ok(self.natural()?.0)
    }

    /// [`Kind::write`] puts the bytes of a number into a whole number.
    fn check(&self) -> Result<()> {
        if self.size > MOST_BYTES && self.kind != Kind::Bool {
            return unsupported(format!("numbers of {} bytes have no tensors", self.size));
        }
        Ok(())
    }

    fn order(&self) -> Order {
        match self.kind {
            Kind::Integer { order, .. } | Kind::Float(Float { order, .. }) => order,
            Kind::Bool => Order::Little,
        }
    }

    /// Whether the bytes are numbers as memory has them, apart from their order.
    pub fn is_plain(&self) -> bool {
        self.natural().is_ok_and(|natural| natural.1)
    }

    /// Whether the highest byte comes first.
    pub fn is_swapped(&self) -> bool {
        self.order() == Order::Big
    }

    /// Bytes in the file, of both parts of a complex number.
    pub fn bytes(&self) -> usize {
        self.size * if self.is_complex { 2 } else { 1 }
    }
}

/// Longer numbers than this are not read.
const MOST_BYTES: usize = 16;

type Function = fn(&[u8], &mut [u8]) -> bool;

/// A way from the numbers of a file to those of a tensor.
#[derive(Clone, Copy)]
pub struct Converter {
    number: Number,
    /// The type of the file, or the next one that tensors have.
    natural: DType,
    pub dtype: DType,
    first: First,
    /// From `natural` to `dtype`, if they differ.
    cast: Option<Function>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum First {
    Copy,
    /// The bytes of each number, or of each part, are in the opposite order.
    Swap(usize),
    Bool,
    /// Bit by bit.
    Slow,
}

impl Converter {
    /// Without a type, it is the one that has room for all numbers that the file can have there.
    pub fn new(number: Number, dtype: Option<DType>) -> Result<Self> {
        number.check()?;
        let (natural, is_plain) = match (number.natural(), dtype) {
            // Rounding was asked for.
            (Err(_), Some(DType::Float64 | DType::Float32))
                if matches!(number.kind, Kind::Float(_)) && !number.is_complex =>
            {
                (DType::Float64, false)
            }
            (natural, _) => natural?,
        };
        let dtype = dtype.unwrap_or(natural);
        let first = match number.kind {
            Kind::Bool => First::Bool,
            _ if !is_plain => First::Slow,
            _ if number.order() == Order::Big && number.size > 1 => First::Swap(number.size),
            _ => First::Copy,
        };
        let cast = if dtype == natural { None } else { Some(cast_between(natural, dtype)?) };
        Ok(Self { number, natural, dtype, first, cast })
    }

    /// Bytes of a number in the file.
    pub fn from(&self) -> usize {
        self.number.bytes()
    }

    /// Bytes of a number in the tensor.
    pub fn to(&self) -> usize {
        self.dtype.size()
    }

    /// Whether the bytes of the file are those of the tensor, or become them where they are.
    pub fn is_in_place(&self) -> bool {
        self.cast.is_none() && self.first != First::Slow && self.from() == self.to()
    }

    pub fn is_copy(&self) -> bool {
        self.cast.is_none() && self.first == First::Copy
    }

    /// Makes the bytes of a file into numbers where they are, if [`Converter::is_in_place`].
    pub fn finish(&self, numbers: &mut [u8]) {
        match self.first {
            First::Copy | First::Slow => {}
            First::Swap(unit) => swap(unit, numbers),
            First::Bool => with_wide_vectors(Bools(numbers)),
        }
    }

    /// Converts numbers without gaps between them.
    pub fn convert(&self, from: &[u8], to: &mut [u8]) -> Result<()> {
        debug_assert_eq!(from.len() / self.from(), to.len() / self.to());
        let Some(cast) = self.cast else {
            self.first_step(from, to);
            return Ok(());
        };
        let is_fine = if self.first == First::Copy {
            cast(from, to)
        } else {
            let count = BLOCK / self.natural.size();
            let mut block = [0; BLOCK];
            from.chunks(count * self.from()).zip(to.chunks_mut(count * self.to())).fold(true, |is_fine, (from, to)| {
                let block = &mut block[..from.len() / self.from() * self.natural.size()];
                self.first_step(from, block);
                is_fine & cast(block, to)
            })
        };
        if !is_fine {
            return argument(format!(
                "some of these {} numbers do not fit into {}",
                self.natural.name(),
                self.dtype.name()
            ));
        }
        Ok(())
    }

    fn first_step(&self, from: &[u8], to: &mut [u8]) {
        match self.first {
            First::Copy => to.copy_from_slice(from),
            First::Swap(unit) => {
                to.copy_from_slice(from);
                swap(unit, to);
            }
            First::Bool => {
                for (from, to) in from.chunks_exact(self.number.size).zip(to) {
                    *to = from.iter().any(|&byte| byte != 0).into();
                }
            }
            First::Slow => {
                let parts = if self.number.is_complex { 2 } else { 1 };
                let size = self.natural.size() / parts;
                for (from, to) in from.chunks_exact(self.number.size).zip(to.chunks_exact_mut(size)) {
                    self.number.kind.write(from, to);
                }
            }
        }
    }
}

impl Float {
    /// Whether another type has all of its numbers: one with so many bits in the mantissa, and with these powers of 2 as
    /// the smallest and the largest one.
    fn fits(&self, bits: u32, least: i64, most: i64) -> bool {
        let first = 1 - i64::from(self.bias) - i64::from(self.mantissa.count);
        let last = (1i64 << self.exponent.count.min(40)) - 1 - i64::from(self.bias);
        // Mostly the last exponent stands for infinity.
        let last = if self.order == Order::Vax { last } else { last - 1 };
        self.mantissa.count <= bits && first >= least && last <= most
    }
}

impl Kind {
    /// Writes one number of any form, as a float or a whole number of the size of `to`.
    fn write(&self, from: &[u8], to: &mut [u8]) {
        let mut bytes = [0; MOST_BYTES];
        let bytes = &mut bytes;
        bytes[..from.len()].copy_from_slice(from);
        let used = &mut bytes[..from.len()];
        match self {
            Kind::Integer { order: Order::Big, .. } | Kind::Float(Float { order: Order::Big, .. }) => used.reverse(),
            Kind::Float(Float { order: Order::Vax, .. }) => {
                used.reverse();
                used.as_chunks_mut::<2>().0.iter_mut().for_each(|pair| pair.reverse());
            }
            _ => {}
        }
        let all = u128::from_le_bytes(*bytes);
        let part = |bits: Bits| all >> bits.at & (1u128 << bits.count).wrapping_sub(1);
        match *self {
            Kind::Bool => to.fill((all != 0).into()),
            Kind::Integer { bits, is_signed, .. } => {
                let mut number = part(bits) as u64;
                if is_signed && bits.count < 64 && number >> (bits.count - 1) & 1 == 1 {
                    number |= u64::MAX << bits.count;
                }
                to.copy_from_slice(&number.to_le_bytes()[..to.len()]);
            }
            Kind::Float(float) => {
                let number = wide_float(&float, part(float.exponent) as u64, part(float.mantissa));
                let number = if all >> float.sign & 1 == 1 { -number } else { number };
                match to.len() {
                    2 => to.copy_from_slice(&narrow::<5, 10>(number).to_le_bytes()),
                    4 => to.copy_from_slice(&(number as f32).to_le_bytes()),
                    _ => to.copy_from_slice(&number.to_le_bytes()),
                }
            }
        }
    }
}

/// The value of a float without its sign, rounded to 53 bits.
fn wide_float(float: &Float, exponent: u64, mantissa: u128) -> f64 {
    let bits = float.mantissa.count;
    let most = (1u64 << float.exponent.count) - 1;
    if exponent == most && float.order != Order::Vax {
        // Without an implied bit, the first bit of the mantissa is 1 also for infinity.
        let rest = if float.is_implied { mantissa } else { mantissa & (1u128 << (bits - 1)).wrapping_sub(1) };
        return if rest == 0 { f64::INFINITY } else { f64::NAN };
    }
    let mut mantissa = mantissa;
    let mut power = i64::from(exponent as u32) - i64::from(float.bias) - i64::from(bits);
    if float.is_implied {
        match exponent {
            0 if float.order == Order::Vax => return 0.0,
            0 => power += 1,
            _ => mantissa |= 1u128 << bits,
        }
    } else {
        power += 1;
    }
    // Keeps 64 bits, of which the last one is 1 if anything behind it was, so that the next step rounds correctly.
    let extra = (128 - mantissa.leading_zeros()).saturating_sub(64);
    let is_rounded = mantissa & (1u128 << extra).wrapping_sub(1) != 0;
    let mantissa = (mantissa >> extra) as u64 | u64::from(is_rounded);
    power += i64::from(extra);
    let mut number = mantissa as f64;
    // Several steps, because the power of 2 itself can be too large or too small. Only the last step can round.
    while power > 0 && number.is_finite() && number != 0.0 {
        let step = power.min(1000);
        number *= 2f64.powi(step as i32);
        power -= step;
    }
    if power < -1100 {
        return 0.0;
    }
    while power < 0 {
        let step = (-power).min(500);
        number *= 2f64.powi(-step as i32);
        power += step;
    }
    number
}

/// Turns around the bytes of each number.
pub fn swap(unit: usize, numbers: &mut [u8]) {
    match unit {
        2 => with_wide_vectors(Swap::<2>(numbers)),
        4 => with_wide_vectors(Swap::<4>(numbers)),
        8 => with_wide_vectors(Swap::<8>(numbers)),
        _ => numbers.chunks_exact_mut(unit).for_each(<[u8]>::reverse),
    }
}

struct Swap<'a, const SIZE: usize>(&'a mut [u8]);

impl<const SIZE: usize> Work for Swap<'_, SIZE> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        self.0.as_chunks_mut::<SIZE>().0.iter_mut().for_each(|number| number.reverse());
    }
}

struct Bools<'a>(&'a mut [u8]);

impl Work for Bools<'_> {
    type Result = ();

    #[inline(always)]
    fn run(self) {
        self.0.iter_mut().for_each(|byte| *byte = (*byte != 0).into());
    }
}

/// A type of numbers in memory.
trait Real: Copy {
    fn read(bytes: &[u8]) -> Self;
    fn write(self, bytes: &mut [u8]);
}

/// Another number of nearly the same value. False means that it is a whole number that does not fit.
trait To<T> {
    fn to(self) -> (T, bool);
}

/// The two floats of 16 bits, of which Rust knows neither.
#[derive(Clone, Copy)]
struct Half(u16);
#[derive(Clone, Copy)]
struct Brain(u16);
#[derive(Clone, Copy)]
struct Bool(u8);

macro_rules! real {
    ($($type:ty),*) => {
        $(impl Real for $type {
            #[inline(always)]
            fn read(bytes: &[u8]) -> Self {
                <$type>::from_le_bytes(*bytes.first_chunk().expect("a whole number"))
            }

            #[inline(always)]
            fn write(self, bytes: &mut [u8]) {
                bytes.copy_from_slice(&self.to_le_bytes());
            }
        })*
    };
}
real!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);

macro_rules! wrapped {
    ($($type:ident($inner:ty)),*) => {
        $(impl Real for $type {
            #[inline(always)]
            fn read(bytes: &[u8]) -> Self {
                $type(<$inner>::read(bytes))
            }

            #[inline(always)]
            fn write(self, bytes: &mut [u8]) {
                self.0.write(bytes);
            }
        })*
    };
}
wrapped!(Half(u16), Brain(u16), Bool(u8));

macro_rules! whole_to_whole {
    ($from:ty => $($to:ty),*) => {
        $(impl To<$to> for $from {
            #[inline(always)]
            #[allow(unused_comparisons, clippy::absurd_extreme_comparisons)]
            fn to(self) -> ($to, bool) {
                let new = self as $to;
                (new, (new as $from == self) & ((new < 0) == (self < 0)))
            }
        })*
    };
}
macro_rules! to_float {
    ($($from:ty),*) => {
        $(impl To<f32> for $from {
            #[inline(always)]
            fn to(self) -> (f32, bool) {
                (self as f32, true)
            }
        }
        impl To<f64> for $from {
            #[inline(always)]
            fn to(self) -> (f64, bool) {
                (self as f64, true)
            }
        }
        impl To<Half> for $from {
            #[inline(always)]
            fn to(self) -> (Half, bool) {
                (Half(narrow::<5, 10>(self as f64)), true)
            }
        }
        impl To<Brain> for $from {
            #[inline(always)]
            fn to(self) -> (Brain, bool) {
                (Brain(narrow::<8, 7>(self as f64)), true)
            }
        })*
    };
}
macro_rules! whole {
    ($($from:ty),*) => {
        $(whole_to_whole!($from => u8, i8, u16, i16, u32, i32, u64, i64);)*
        to_float!($($from),*);
    };
}
whole!(u8, i8, u16, i16, u32, i32, u64, i64);
to_float!(f32, f64);

macro_rules! through {
    ($from:ty, |$value:ident| $wide:expr => $($to:ty),*) => {
        $(impl To<$to> for $from {
            #[inline(always)]
            fn to(self) -> ($to, bool) {
                let $value = self;
                $wide.to()
            }
        })*
    };
}
through!(Half, |half| widen(half) => f32, f64, Half, Brain);
through!(Brain, |brain| f32::from_bits(u32::from(brain.0) << 16) => f32, f64, Half, Brain);
through!(Bool, |bool| bool.0 => u8, i8, u16, i16, u32, i32, u64, i64, f32, f64, Half, Brain);

#[inline(always)]
fn widen(half: Half) -> f32 {
    let (sign, rest) = (u32::from(half.0 & 0x8000) << 16, u32::from(half.0 & 0x7fff) << 13);
    let number = if rest >= 0x7c00 << 13 {
        // Infinity, or not a number.
        rest | 0x7f80_0000
    } else {
        // The exponent counts from another number. This multiplication also makes the small numbers normal.
        (f32::from_bits(rest) * f32::from_bits((254 - 15) << 23)).to_bits()
    };
    f32::from_bits(sign | number)
}

/// The nearest float with fewer bits, or of two that are equally near, the even one.
#[inline(always)]
fn narrow<const EXPONENT: u32, const MANTISSA: u32>(number: f64) -> u16 {
    let bits = number.to_bits();
    let sign = (bits >> 63 << (EXPONENT + MANTISSA)) as u16;
    let rest = bits & (u64::MAX >> 1);
    let infinite = ((1u64 << EXPONENT) - 1) << MANTISSA;
    if rest > 0x7ff << 52 {
        return sign | (infinite | 1 << (MANTISSA - 1)) as u16;
    }
    // The exponent of the smallest normal number here, as the wide type writes it.
    let least = 1023 - ((1 << (EXPONENT - 1)) - 1) + 1;
    let exponent = rest >> 52;
    let (whole, dropped) = if exponent >= least {
        (rest - ((least - 1) << 52), 52 - MANTISSA)
    } else {
        let dropped = (u64::from(52 - MANTISSA) + least - exponent).min(63) as u32;
        (rest & ((1 << 52) - 1) | 1 << 52, dropped)
    };
    let kept = whole >> dropped;
    let (rest, half) = (whole & ((1 << dropped) - 1), 1 << (dropped - 1));
    let kept = kept + u64::from(rest > half || rest == half && kept & 1 == 1);
    sign | kept.min(infinite) as u16
}

/// Says whether all numbers fit.
struct Cast<'a, S, D> {
    from: &'a [u8],
    to: &'a mut [u8],
    types: PhantomData<(S, D)>,
}

impl<S: Real + To<D>, D: Real> Work for Cast<'_, S, D> {
    type Result = bool;

    #[inline(always)]
    fn run(self) -> bool {
        let mut is_fine = true;
        for (from, to) in self.from.chunks_exact(size_of::<S>()).zip(self.to.chunks_exact_mut(size_of::<D>())) {
            let (number, fits) = S::read(from).to();
            number.write(to);
            is_fine &= fits;
        }
        is_fine
    }
}

fn cast<S: Real + To<D>, D: Real>(from: &[u8], to: &mut [u8]) -> bool {
    with_wide_vectors(Cast::<S, D> { from, to, types: PhantomData })
}

/// Numbers in memory as numbers of another type. Floats are rounded, and whole numbers that do not fit are an error.
pub fn between(from: DType, bytes: &[u8], to: DType) -> Result<Cow<'_, [u8]>> {
    if from == to {
        return Ok(Cow::Borrowed(bytes));
    }
    let is_whole = cast_between(from, DType::Int64).is_ok();
    if to == DType::Bool && is_whole {
        // 0 and 1 are often meant as false and true.
        let is_bool = |number: &[u8]| number[0] <= 1 && number[1..].iter().all(|&byte| byte == 0);
        if !bytes.chunks_exact(from.size()).all(is_bool) {
            return argument("only 0 and 1 can become bool");
        }
        return Ok(Cow::Owned(bytes.iter().copied().step_by(from.size()).collect()));
    }
    let mut out = vec![0; bytes.len() / from.size() * to.size()];
    if !cast_between(from, to)?(bytes, &mut out) {
        return argument(format!("some of these {} numbers do not fit into {}", from.name(), to.name()));
    }
    Ok(Cow::Owned(out))
}

fn cast_between(from: DType, to: DType) -> Result<Function> {
    macro_rules! floats {
        ($from:ty) => {
            match to {
                DType::Float16 => Some(cast::<$from, Half> as Function),
                DType::BFloat16 => Some(cast::<$from, Brain> as Function),
                DType::Float32 => Some(cast::<$from, f32> as Function),
                DType::Float64 => Some(cast::<$from, f64> as Function),
                _ => None,
            }
        };
    }
    macro_rules! all {
        ($from:ty) => {
            match to {
                DType::UInt8 => Some(cast::<$from, u8> as Function),
                DType::Int8 => Some(cast::<$from, i8> as Function),
                DType::UInt16 => Some(cast::<$from, u16> as Function),
                DType::Int16 => Some(cast::<$from, i16> as Function),
                DType::UInt32 => Some(cast::<$from, u32> as Function),
                DType::Int32 => Some(cast::<$from, i32> as Function),
                DType::UInt64 => Some(cast::<$from, u64> as Function),
                DType::Int64 => Some(cast::<$from, i64> as Function),
                _ => floats!($from),
            }
        };
    }
    let function = match from {
        DType::Bool => all!(Bool),
        DType::UInt8 => all!(u8),
        DType::Int8 => all!(i8),
        DType::UInt16 => all!(u16),
        DType::Int16 => all!(i16),
        DType::UInt32 => all!(u32),
        DType::Int32 => all!(i32),
        DType::UInt64 => all!(u64),
        DType::Int64 => all!(i64),
        DType::Float16 => floats!(Half),
        DType::BFloat16 => floats!(Brain),
        DType::Float32 => floats!(f32),
        DType::Float64 => floats!(f64),
        DType::Complex64 if to == DType::Complex128 => Some(cast::<f32, f64> as Function),
        DType::Complex128 if to == DType::Complex64 => Some(cast::<f64, f32> as Function),
        _ => None,
    };
    match function {
        Some(function) => Ok(function),
        None => argument(format!("{} cannot become {} without losing something", from.name(), to.name())),
    }
}

/// Floats of 16 bits as wide ones.
#[cfg(feature = "python")]
pub fn widen_all(array: &bolide_base::Array) -> Result<Vec<f64>> {
    let mut wide = bolide_base::Array::new(DType::Float64, array.shape())?;
    cast_between(array.dtype(), DType::Float64)?(array.bytes(), wide.bytes_mut());
    Ok(wide.numbers().to_vec())
}

/// Whole numbers of any type, or None if these are none.
#[cfg(feature = "python")]
pub fn whole_numbers(bytes: &[u8], dtype: DType) -> Option<Result<Vec<i64>>> {
    let wide = |bytes: &[u8]| bytes.as_chunks().0.iter().map(|number| i64::from_le_bytes(*number)).collect();
    if dtype == DType::Int64 {
        return Some(Ok(wide(bytes)));
    }
    if dtype == DType::Bool {
        return None;
    }
    let function = cast_between(dtype, DType::Int64).ok()?;
    let mut out = vec![0; bytes.len() / dtype.size() * 8];
    if !function(bytes, &mut out) {
        return Some(argument("a number of the index is too large"));
    }
    Some(Ok(wide(&out)))
}

/// Copies numbers of `size` bytes that lie `step` bytes apart, one after the other.
pub fn gather(from: &[u8], step: usize, size: usize, to: &mut [u8]) -> Result<()> {
    let count = to.len() / size;
    if count > 0
        && (count - 1).checked_mul(step).and_then(|last| last.checked_add(size)).is_none_or(|end| end > from.len())
    {
        return damaged("a chunk ends too early");
    }
    fn fixed<const SIZE: usize>(from: &[u8], step: usize, to: &mut [u8]) {
        for (i, to) in to.as_chunks_mut::<SIZE>().0.iter_mut().enumerate() {
            to.copy_from_slice(&from[i * step..i * step + SIZE]);
        }
    }
    match size {
        1 => fixed::<1>(from, step, to),
        2 => fixed::<2>(from, step, to),
        4 => fixed::<4>(from, step, to),
        8 => fixed::<8>(from, step, to),
        16 => fixed::<16>(from, step, to),
        _ => to.chunks_exact_mut(size).enumerate().for_each(|(i, to)| to.copy_from_slice(&from[i * step..][..size])),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn convert(number: Number, dtype: Option<DType>, from: &[u8]) -> Result<Vec<u8>> {
        let converter = Converter::new(number, dtype)?;
        let mut to = vec![0; from.len() / converter.from() * converter.to()];
        converter.convert(from, &mut to)?;
        Ok(to)
    }

    fn whole(size: usize, order: Order, at: u32, count: u32, is_signed: bool) -> Number {
        Number { size, kind: Kind::Integer { order, bits: Bits { at, count }, is_signed }, is_complex: false }
    }

    fn float(size: usize, order: Order, (exponent, mantissa, bias): (Bits, Bits, u32)) -> Number {
        let float = Float { order, sign: 8 * size as u32 - 1, exponent, mantissa, bias, is_implied: true };
        Number { size, kind: Kind::Float(float), is_complex: false }
    }

    #[test]
    fn whole_numbers_keep_their_values() {
        let big = whole(2, Order::Big, 0, 16, true);
        assert_eq!(convert(big, None, &[1, 2, 0xff, 0xfe]).unwrap(), [2, 1, 0xfe, 0xff]);
        assert_eq!(convert(big, Some(DType::Float32), &[0xff, 0xfe]).unwrap(), (-2f32).to_le_bytes());
        assert_eq!(convert(big, Some(DType::Int8), &[0xff, 0xfe]).unwrap(), [0xfe]);
        assert!(convert(big, Some(DType::UInt8), &[0xff, 0xfe]).is_err());
        assert!(convert(big, Some(DType::UInt64), &[0xff, 0xfe]).is_err());
        assert!(convert(big, Some(DType::Int8), &[1, 0]).is_err());
        assert!(convert(big, Some(DType::Bool), &[0, 1]).is_err());
        let three = whole(3, Order::Little, 0, 24, true);
        assert_eq!(convert(three, None, &[0xfe, 0xff, 0xff]).unwrap(), (-2i32).to_le_bytes());
        let twelve = whole(2, Order::Little, 2, 12, true);
        assert_eq!(convert(twelve, None, &(0x3ffcu16).to_le_bytes()).unwrap(), (-1i16).to_le_bytes());
        let unsigned = whole(8, Order::Little, 0, 64, false);
        assert!(convert(unsigned, Some(DType::Int64), &u64::MAX.to_le_bytes()).is_err());
    }

    #[test]
    fn floats_of_any_form_keep_their_values() {
        for number in [0.0, -0.0, 1.0, -1.5, 3.0e-39, 1.0e-45, f32::MAX, f32::MIN_POSITIVE, f32::INFINITY, f32::NAN] {
            let kind = float(4, Order::Big, SINGLE);
            assert_eq!(convert(kind, None, &number.to_be_bytes()).unwrap(), number.to_le_bytes());
            // The same number bit by bit.
            let mut out = [0; 8];
            kind.kind.write(&number.to_be_bytes(), &mut out);
            assert_eq!(f64::from_le_bytes(out).to_string(), f64::from(number).to_string());
        }
        for number in [1.0, f64::MIN_POSITIVE, 5e-324, f64::MAX, 0.1, -1e300, 1e-310] {
            let mut out = [0; 8];
            float(8, Order::Little, DOUBLE).kind.write(&number.to_le_bytes(), &mut out);
            assert_eq!(f64::from_le_bytes(out), number);
        }
        // The value 1.5 in the format of the x87, which has its first bit, and in that with 128 bits.
        let x87 = Float {
            order: Order::Little,
            sign: 79,
            exponent: Bits { at: 64, count: 15 },
            mantissa: Bits { at: 0, count: 64 },
            bias: 16383,
            is_implied: false,
        };
        let x87 = Number { size: 16, kind: Kind::Float(x87), is_complex: false };
        let bytes = ((16383u128 << 64) | (0b11 << 62)).to_le_bytes();
        assert!(convert(x87, None, &bytes).is_err());
        assert_eq!(convert(x87, Some(DType::Float64), &bytes).unwrap(), 1.5f64.to_le_bytes());
        let quad = float(16, Order::Big, (Bits { at: 112, count: 15 }, Bits { at: 0, count: 112 }, 16383));
        let bytes = ((16383u128 << 112) | (1 << 111)).to_be_bytes();
        assert_eq!(convert(quad, Some(DType::Float32), &bytes).unwrap(), 1.5f32.to_le_bytes());
    }

    #[test]
    fn small_floats_are_rounded_to_the_nearest() {
        for half in 0..=u16::MAX {
            let wide = widen(Half(half));
            let back = narrow::<5, 10>(wide.into());
            assert!(back == half || wide.is_nan(), "{half:x} {wide} {back:x}");
            let brain = f32::from_bits(u32::from(half) << 16);
            assert!(narrow::<8, 7>(brain.into()) == half || brain.is_nan());
        }
        let half = |number: f64| widen(Half(narrow::<5, 10>(number)));
        assert_eq!((half(65519.9), half(65520.0), half(1e300)), (65504.0, f32::INFINITY, f32::INFINITY));
        assert_eq!((half(1.0 + 1.0 / 2048.0), half(1.0 + 3.0 / 2048.0)), (1.0, 1.0 + 1.0 / 512.0));
        assert_eq!((half(2f64.powi(-25)), half(2f64.powi(-25) * 1.01)), (0.0, 2f32.powi(-24)));
        assert_eq!((half(1e-300), half(-0.0).is_sign_negative()), (0.0, true));
    }

    #[test]
    fn numbers_with_gaps_are_gathered() {
        let from: Vec<u8> = (0..40).collect();
        let mut to = [0; 6];
        gather(&from[3..], 10, 2, &mut to).unwrap();
        assert_eq!(to, [3, 4, 13, 14, 23, 24]);
        assert!(gather(&from[3..22], 10, 2, &mut to).is_err());
        gather(&from, 9, 3, &mut to).unwrap();
        assert_eq!(to, [0, 1, 2, 9, 10, 11]);
    }
}
