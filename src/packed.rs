//! Numbers that stand for others: many files have whole numbers in place of temperatures or pressures, which need fewer
//! bytes. What they mean is noted next to them, as netCDF and CF say it.

use bolide_base::{Array, DType, Element, pool};

use crate::error::{Result, argument, unsupported};
use crate::look::share;

/// A number that somebody has noted about a dataset, which can have another type than its elements.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Note {
    Whole(i128),
    Float(f64),
}

/// What the numbers of a dataset stand for: `number * scale + offset`, but some of them say that there is nothing.
#[derive(Clone, Debug)]
pub struct Meaning {
    pub scale: f64,
    pub offset: f64,
    pub missing: Vec<Note>,
    /// Whatever is smaller or larger than these is wrong, and counts as missing.
    pub least: Option<Note>,
    pub most: Option<Note>,
}

trait Packed: Element + PartialOrd {
    const LEAST: Self;
    const MOST: Self;
    fn double(self) -> f64;
    /// The same number in this type, or None if it has no such number.
    fn of(note: Note) -> Option<Self>;
}

macro_rules! packed {
    ($($whole:ty)*; $($float:ty)*) => {
        $(impl Packed for $whole {
            const LEAST: Self = <$whole>::MIN;
            const MOST: Self = <$whole>::MAX;
            fn double(self) -> f64 { self as f64 }
            fn of(note: Note) -> Option<Self> {
                match note {
                    Note::Whole(number) => number.try_into().ok(),
                    Note::Float(number) if number.fract() == 0. => (number as i128).try_into().ok(),
                    Note::Float(_) => None,
                }
            }
        })*
        $(impl Packed for $float {
            const LEAST: Self = <$float>::NEG_INFINITY;
            const MOST: Self = <$float>::INFINITY;
            fn double(self) -> f64 { self.into() }
            fn of(note: Note) -> Option<Self> {
                Some(match note { Note::Whole(number) => number as $float, Note::Float(number) => number as $float })
            }
        })*
    };
}
packed!(u8 i8 u16 i16 u32 i32 u64 i64; f32 f64);

trait Float: Element {
    fn of(number: f64) -> Self;
}

impl Float for f32 {
    fn of(number: f64) -> f32 {
        number as f32
    }
}

impl Float for f64 {
    fn of(number: f64) -> f64 {
        number
    }
}

/// The type with as many bytes, but with a sign if this one has none, and the other way round.
pub fn other_sign(dtype: DType) -> DType {
    match dtype {
        DType::UInt8 => DType::Int8,
        DType::UInt16 => DType::Int16,
        DType::UInt32 => DType::Int32,
        DType::UInt64 => DType::Int64,
        DType::Int8 => DType::UInt8,
        DType::Int16 => DType::UInt16,
        DType::Int32 => DType::UInt32,
        DType::Int64 => DType::UInt64,
        other => other,
    }
}

/// So many numbers are one piece of work.
const PIECE: usize = 1 << 16;

/// What these numbers stand for, as `Float32` or `Float64`, with NaN for those that are missing. They can come from several
/// datasets that note other things: the first of `parts` is about so many numbers, and so on.
pub fn unpack(raw: &Array, parts: &[(usize, &Meaning)], dtype: DType, threads: Option<usize>) -> Result<Array> {
    if parts.iter().map(|(count, _)| count).sum::<usize>() != raw.shape().iter().product::<usize>() {
        return argument("these parts have together another number of elements");
    }
    let mut out = Array::new(dtype, raw.shape())?;
    let threads = threads.unwrap_or_else(pool::available).max(1);
    macro_rules! of_type {
        ($($dtype:ident $number:ty),*) => {
            match (raw.dtype(), dtype) {
                $((DType::$dtype, DType::Float32) => fill::<$number, f32>(raw, parts, &mut out, threads),)*
                $((DType::$dtype, DType::Float64) => fill::<$number, f64>(raw, parts, &mut out, threads),)*
                _ => return unsupported(format!(
                    "{} as {} with a scale. That is there for float32 and float64", raw.dtype().name(), dtype.name()
                )),
            }
        };
    }
    of_type!(
        UInt8 u8, Int8 i8, UInt16 u16, Int16 i16, UInt32 u32, Int32 i32, UInt64 u64, Int64 i64, Float32 f32, Float64 f64
    )?;
    Ok(out)
}

fn fill<P: Packed, F: Float>(raw: &Array, parts: &[(usize, &Meaning)], out: &mut Array, threads: usize) -> Result<()> {
    let work = |(meaning, raw, out): (&Meaning, &[P], &mut [F])| {
        let least = meaning.least.and_then(P::of).unwrap_or(P::LEAST);
        let most = meaning.most.and_then(P::of).unwrap_or(P::MOST);
        let (scale, offset) = (meaning.scale, meaning.offset);
        for (out, &raw) in out.iter_mut().zip(raw) {
            let is_there = raw >= least && raw <= most;
            *out = F::of(if is_there { raw.double() * scale + offset } else { f64::NAN });
        }
        for missing in meaning.missing.iter().filter_map(|&note| P::of(note)) {
            for (out, &raw) in out.iter_mut().zip(raw) {
                *out = if raw == missing { F::of(f64::NAN) } else { *out };
            }
        }
        Result::Ok(())
    };
    let (mut raw, mut out, mut pieces) = (raw.numbers::<P>(), out.numbers_mut::<F>(), vec![]);
    for &(count, meaning) in parts {
        let (some, others) = raw.split_at(count);
        let (to, rest) = std::mem::take(&mut out).split_at_mut(count);
        pieces.extend(some.chunks(PIECE).zip(to.chunks_mut(PIECE)).map(|(raw, out)| (meaning, raw, out)));
        (raw, out) = (others, rest);
    }
    let threads = if pieces.len() < 2 { 1 } else { threads };
    pool::run_each(pieces, threads, share(work))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meaning(scale: f64, offset: f64, missing: &[Note]) -> Meaning {
        Meaning { scale, offset, missing: missing.to_vec(), least: None, most: None }
    }

    #[test]
    fn whole_numbers_become_what_they_stand_for() {
        let raw = Array::of(&[-1i16, 0, 1, 9, i16::MIN], &[5]).unwrap();
        let about =
            Meaning { least: Some(Note::Float(-5.)), ..meaning(0.5, 10., &[Note::Whole(9), Note::Whole(1 << 40)]) };
        let found = unpack(&raw, &[(5, &about)], DType::Float32, Some(1)).unwrap();
        let found: &[f32] = found.numbers();
        assert_eq!(found[..3], [9.5, 10., 10.5]);
        assert!(found[3].is_nan() && found[4].is_nan());
    }

    #[test]
    fn floats_keep_what_they_are() {
        let numbers = [0.1f32, f32::NAN, 1e20, f32::INFINITY, -3e-42];
        let about = meaning(1., 0., &[Note::Float(1e20)]);
        let found = unpack(&Array::of(&numbers, &[5]).unwrap(), &[(5, &about)], DType::Float32, None).unwrap();
        let found: &[f32] = found.numbers();
        assert_eq!([found[0], found[3], found[4]], [numbers[0], numbers[3], numbers[4]]);
        assert!(found[1].is_nan() && found[2].is_nan());
    }

    #[test]
    fn other_types_are_an_error() {
        let raw = Array::of(&[1u8, 2], &[2]).unwrap();
        let same = &meaning(1., 0., &[]);
        assert!(unpack(&raw, &[(2, same)], DType::Int32, None).is_err());
        assert!(unpack(&Array::of(&[[1f32, 2.]], &[1]).unwrap(), &[(1, same)], DType::Float32, None).is_err());
        assert!(unpack(&raw, &[(1, same)], DType::Float32, None).is_err());
    }

    #[test]
    fn parts_have_meanings_of_their_own() {
        let raw = Array::of(&[1u8, 2, 3, 4], &[2, 2]).unwrap();
        let (one, other) = (meaning(10., 0., &[]), meaning(1., 0.5, &[Note::Whole(3)]));
        let found = unpack(&raw, &[(1, &one), (0, &one), (3, &other)], DType::Float64, None).unwrap();
        let found: &[f64] = found.numbers();
        assert!(found[..2] == [10., 2.5] && found[2].is_nan() && found[3] == 4.5);
    }
}
