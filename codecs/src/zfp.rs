//! zfp, which packs arrays of numbers in blocks of 4 along each axis, mostly with a small loss.
//!
//! Each block becomes whole numbers with a common exponent, then a transform like that of JPEG makes most of them small,
//! and their bits are written from the highest to the lowest, those of all numbers together. This is a new decoder for
//! what the library zfp 1.0 of the Lawrence Livermore National Laboratory describes and writes, with the same answers.

use crate::{Result, damaged, unsupported};

/// The type of the numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Int32,
    Int64,
    Float32,
    Float64,
}

/// What the head of a stream says about it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Zfp {
    pub kind: Kind,
    /// The lengths of the axes, of which the first one changes from one number to the next.
    pub shape: Vec<usize>,
    /// At least and at most so many bits are there for each block.
    least_bits: u32,
    most_bits: u32,
    /// So many of the highest bits of each number are there, and none below this power of 2.
    precision: u32,
    least_exponent: i32,
}

/// The version of the code that all libraries since 0.5 write.
pub const VERSION: u32 = 5;
/// A block in 4 axes has no more bits than this.
const MOST_BITS: u32 = 16658;
const LEAST_EXPONENT: i32 = -1074;

impl Zfp {
    /// Reads the head: a mark, the type and the shape, and how much was left out.
    pub fn parse(head: &[u8]) -> Result<Self> {
        let mut bits = Bits { bytes: head, at: 0 };
        if (bits.take(8), bits.take(8), bits.take(8)) != (b'z'.into(), b'f'.into(), b'p'.into()) {
            return damaged("zfp has no head");
        }
        let version = bits.take(8) as u32;
        if version != VERSION {
            return unsupported(format!("version {version} of the code of zfp is not known"));
        }
        let kind = [Kind::Int32, Kind::Int64, Kind::Float32, Kind::Float64][bits.take(2) as usize];
        let axes = bits.take(2) as usize + 1;
        // 48 bits for all lengths together.
        let shape = (0..axes).map(|_| bits.take(48 / axes as u32) as usize + 1).collect();
        let mode = bits.take(12) as u32;
        let most = (1, MOST_BITS, 64, LEAST_EXPONENT);
        let (least_bits, most_bits, precision, least_exponent) = match mode {
            0..2048 => (mode + 1, mode + 1, 64, LEAST_EXPONENT),
            2048..2176 => (most.0, most.1, mode - 2047, most.3),
            2176 => (most.0, most.1, most.2, LEAST_EXPONENT - 1),
            2177..4095 => (most.0, most.1, most.2, mode as i32 - 2177 + LEAST_EXPONENT),
            _ => (
                bits.take(15) as u32 + 1,
                bits.take(15) as u32 + 1,
                bits.take(7) as u32 + 1,
                bits.take(15) as i32 - 16495,
            ),
        };
        if least_bits > most_bits || precision > 64 || bits.at > 8 * head.len() {
            return damaged("zfp has an impossible head");
        }
        Ok(Self { kind, shape, least_bits, most_bits, precision, least_exponent })
    }

    /// How many bytes all numbers take, or None if they are too many.
    pub fn bytes(&self) -> Option<usize> {
        let size = if matches!(self.kind, Kind::Int32 | Kind::Float32) { 4 } else { 8 };
        self.shape.iter().try_fold(size, |all: usize, &length| all.checked_mul(length))
    }

    /// Whether it gives back all bits of the numbers.
    fn is_exact(&self) -> bool {
        self.least_exponent < LEAST_EXPONENT
    }

    /// Unpacks a stream without its head. The numbers have their lowest byte first.
    pub fn unpack(&self, packed: &[u8], out: &mut [u8]) -> Result<usize> {
        let Some(out) = self.bytes().and_then(|bytes| out.get_mut(..bytes)) else {
            return damaged("a chunk is longer than it should be");
        };
        match self.kind {
            Kind::Int32 => words32::unpack::<i32>(self, packed, out)?,
            Kind::Float32 => words32::unpack::<f32>(self, packed, out)?,
            Kind::Int64 => words64::unpack::<i64>(self, packed, out)?,
            Kind::Float64 => words64::unpack::<f64>(self, packed, out)?,
        }
        Ok(out.len())
    }
}

/// Bits from the lowest of the first byte on. Behind the end there are zeros.
struct Bits<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Bits<'_> {
    /// The next bits, at least 57 of them, without a step ahead.
    #[inline(always)]
    fn look(&self) -> u64 {
        let start = self.at / 8;
        let word = match self.bytes.get(start..).and_then(|bytes| bytes.first_chunk()) {
            Some(word) => u64::from_le_bytes(*word),
            None => self.last(start),
        };
        word >> (self.at % 8)
    }

    #[cold]
    fn last(&self, start: usize) -> u64 {
        let mut word = [0; 8];
        let rest = self.bytes.get(start..).unwrap_or(&[]);
        word[..rest.len()].copy_from_slice(rest);
        u64::from_le_bytes(word)
    }

    /// Up to 64 bits.
    #[inline(always)]
    fn take(&mut self, count: u32) -> u64 {
        if count > 57 {
            return self.take(32) | self.take(count - 32) << 32;
        }
        let bits = self.look() & ((1 << count) - 1);
        self.at += count as usize;
        bits
    }
}

/// Eight rows with a bit of 64 numbers each become a byte for each number.
#[inline(always)]
fn turned(rows: [u64; 8]) -> [[u8; 8]; 8] {
    let mut out = [[0; 8]; 8];
    for (i, out) in out.iter_mut().enumerate() {
        let mut x = 0;
        for (j, row) in rows.iter().enumerate() {
            x |= (row >> (8 * i) & 0xff) << (8 * j);
        }
        for (shift, mask) in [(7, 0x00aa_00aa_00aa_00aa), (14, 0x0000_cccc_0000_cccc), (28, 0x0000_0000_f0f0_f0f0)] {
            let swap = (x ^ x >> shift) & mask;
            x ^= swap ^ swap << shift;
        }
        *out = x.to_le_bytes();
    }
    out
}

/// 2 to this power, or 0 if that is too small.
fn power(exponent: i32) -> f64 {
    match exponent {
        -1022..=1023 => f64::from_bits(((exponent + 1023) as u64) << 52),
        -1074..-1022 => f64::from_bits(1 << (exponent + 1074)),
        _ => 0.0,
    }
}

/// In which order the numbers of a block are written: those that change least from one place to the next come first.
const ORDER_1: [u8; 4] = [0, 1, 2, 3];
const ORDER_2: [u8; 16] = [0, 1, 4, 5, 2, 8, 6, 9, 3, 12, 10, 7, 13, 11, 14, 15];
const ORDER_3: [u8; 64] = [
    0, 1, 4, 16, 20, 17, 5, 2, 8, 32, 21, 6, 18, 24, 9, 33, 36, 3, 12, 48, 22, 25, 37, 40, 34, 10, 7, 19, 28, 13, 49,
    52, 41, 38, 26, 23, 29, 53, 11, 35, 44, 14, 50, 56, 42, 27, 39, 45, 30, 54, 57, 60, 51, 15, 43, 46, 58, 61, 55, 31,
    62, 59, 47, 63,
];
const ORDER_4: [u8; 256] = [
    0, 1, 4, 16, 64, 5, 80, 17, 68, 65, 20, 2, 8, 32, 128, 84, 81, 69, 21, 6, 18, 66, 24, 72, 9, 96, 33, 36, 129, 132,
    144, 3, 12, 48, 192, 85, 82, 70, 22, 73, 25, 88, 37, 100, 97, 148, 145, 133, 10, 160, 34, 136, 130, 40, 7, 19, 67,
    28, 76, 13, 112, 49, 52, 193, 196, 208, 86, 89, 101, 149, 161, 137, 41, 134, 38, 164, 26, 152, 146, 104, 98, 74,
    83, 71, 23, 77, 29, 92, 53, 116, 113, 212, 209, 197, 11, 35, 131, 44, 140, 14, 176, 50, 56, 194, 200, 224, 90, 165,
    102, 153, 150, 105, 168, 162, 138, 42, 87, 93, 117, 213, 27, 75, 99, 39, 135, 147, 108, 45, 141, 156, 30, 78, 177,
    180, 54, 114, 120, 57, 198, 210, 216, 201, 225, 228, 15, 240, 51, 204, 195, 60, 169, 166, 154, 106, 91, 103, 151,
    109, 157, 94, 181, 118, 121, 214, 217, 229, 163, 139, 43, 142, 46, 172, 58, 184, 178, 232, 226, 202, 241, 205, 61,
    199, 55, 244, 31, 220, 211, 124, 115, 79, 170, 167, 155, 107, 158, 110, 173, 122, 185, 182, 233, 230, 218, 95, 245,
    119, 221, 215, 125, 242, 206, 62, 203, 59, 248, 47, 236, 227, 188, 179, 143, 171, 174, 186, 234, 246, 222, 126,
    219, 123, 249, 111, 237, 231, 189, 183, 159, 252, 243, 207, 63, 175, 250, 187, 238, 235, 190, 253, 247, 223, 127,
    254, 251, 239, 191, 255,
];

/// The code for numbers of one size.
macro_rules! words {
    ($name:ident, $int:ty, $uint:ty, $float:ty, $exponent_bits:literal, $precision_bits:literal) => {
        mod $name {
            use super::{Bits, ORDER_1, ORDER_2, ORDER_3, ORDER_4, Zfp, power, turned};
            use crate::wide::{Work, run};
            use crate::{Result, damaged};
            use std::marker::PhantomData;

            const SIZE: usize = size_of::<$int>();
            /// Every second bit. Numbers are written to the base of -2, which needs no sign.
            const ODD: $uint = <$uint>::MAX / 3 * 2;
            const BIAS: i32 = (1 << ($exponent_bits - 1)) - 1;

            pub trait Number: Copy + Default {
                /// Reads a block of numbers.
                fn block<const N: usize>(zfp: &Zfp, bits: &mut Bits<'_>, order: &[u8; N], out: &mut [Self; N]);
                fn bytes(self) -> [u8; SIZE];
            }

            impl Number for $int {
                #[inline(always)]
                fn block<const N: usize>(zfp: &Zfp, bits: &mut Bits<'_>, order: &[u8; N], out: &mut [Self; N]) {
                    let (least, most) = (zfp.least_bits, zfp.most_bits);
                    if zfp.is_exact() {
                        exact(bits, least, most, order, out)
                    } else {
                        lossy(bits, least, most, zfp.precision, order, out)
                    }
                }

                fn bytes(self) -> [u8; SIZE] {
                    self.to_le_bytes()
                }
            }

            impl Number for $float {
                #[inline(always)]
                fn block<const N: usize>(zfp: &Zfp, bits: &mut Bits<'_>, order: &[u8; N], out: &mut [Self; N]) {
                    let start = bits.at;
                    let least = |used: u32| zfp.least_bits.saturating_sub(used);
                    if bits.take(1) == 0 {
                        *out = [0.0; N];
                        bits.at = start + zfp.least_bits.max(1) as usize;
                        return;
                    }
                    let mut whole = [0; N];
                    if zfp.is_exact() && bits.take(1) == 1 {
                        // The bits of the floats themselves.
                        exact(bits, least(2), zfp.most_bits.saturating_sub(2), order, &mut whole);
                        for (out, whole) in out.iter_mut().zip(whole) {
                            let sign = (whole >> (<$int>::BITS - 1)) as $uint >> 1;
                            *out = <$float>::from_bits(whole as $uint ^ sign);
                        }
                        return;
                    }
                    let exponent = bits.take($exponent_bits) as i32 - BIAS;
                    let used = (bits.at - start) as u32;
                    let most = zfp.most_bits.saturating_sub(used);
                    if zfp.is_exact() {
                        exact(bits, least(used), most, order, &mut whole);
                    } else {
                        let axes = N.ilog2() as i32 / 2;
                        let needed = (exponent - zfp.least_exponent + 2 * axes + 2).max(0) as u32;
                        lossy(bits, least(used), most, zfp.precision.min(needed), order, &mut whole);
                    }
                    let scale = if zfp.is_exact() && exponent == -BIAS {
                        0.0
                    } else {
                        power(exponent - (<$int>::BITS as i32 - 2)) as $float
                    };
                    for (out, whole) in out.iter_mut().zip(whole) {
                        *out = scale * whole as $float;
                    }
                }

                fn bytes(self) -> [u8; SIZE] {
                    self.to_le_bytes()
                }
            }

            /// Reads the bits of all numbers, from the highest to the lowest. `most` bits are there for them at most.
            #[inline(always)]
            fn planes<const N: usize>(bits: &mut Bits<'_>, most: u32, precision: u32) -> [$uint; N] {
                let mut numbers = [0; N];
                // One bit of each of 64 numbers.
                let mut planes = [0u64; <$uint>::BITS as usize];
                let mut left = most as usize;
                // How many numbers have had a bit that is not 0. Those behind them have only zeros so far.
                let mut known = 0;
                for place in (<$uint>::BITS.saturating_sub(precision)..<$uint>::BITS).rev() {
                    if left == 0 {
                        break;
                    }
                    let here = known.min(left);
                    left -= here;
                    if N <= 16 {
                        // No branches, because nobody can predict them.
                        let plane = bits.take(here as u32) as $uint;
                        for (i, number) in numbers.iter_mut().enumerate() {
                            *number |= (plane >> i & 1) << place;
                        }
                    } else if N == 64 {
                        planes[place as usize] = bits.take(here as u32);
                    } else {
                        for numbers in numbers[..here].chunks_mut(64) {
                            let mut plane = bits.take(numbers.len() as u32);
                            while plane != 0 {
                                numbers[plane.trailing_zeros() as usize] |= 1 << place;
                                plane &= plane - 1;
                            }
                        }
                    }
                    // For the others, a bit says whether there is one more, and then zeros lead to it.
                    while known < N && left > 0 {
                        let ahead = bits.look();
                        if ahead & 1 == 0 {
                            bits.at += 1;
                            left -= 1;
                            break;
                        }
                        let mut next = ahead >> 1;
                        (bits.at, left) = (bits.at + 1, left - 1);
                        let mut most = left.min(N - 1 - known);
                        loop {
                            let zeros = next.trailing_zeros() as usize;
                            if zeros < most.min(56) {
                                (known, bits.at, left) = (known + zeros, bits.at + zeros + 1, left - zeros - 1);
                                break;
                            }
                            let step = most.min(56);
                            (known, bits.at, left, most) = (known + step, bits.at + step, left - step, most - step);
                            if most == 0 {
                                break;
                            }
                            next = bits.look();
                        }
                        if N == 64 {
                            planes[place as usize] |= 1 << known;
                        } else {
                            numbers[known] |= 1 << place;
                        }
                        known += 1;
                    }
                }
                if N == 64 {
                    for (i, planes) in planes.as_chunks().0.iter().enumerate() {
                        if *planes != [0; 8] {
                            let bytes = turned(*planes);
                            for (number, byte) in numbers.iter_mut().zip(bytes.as_flattened()) {
                                *number |= <$uint>::from(*byte) << (8 * i);
                            }
                        }
                    }
                }
                numbers
            }

            #[inline(always)]
            fn sorted<const N: usize>(numbers: [$uint; N], order: &[u8; N], out: &mut [$int; N]) {
                for (number, &place) in numbers.iter().zip(order) {
                    out[usize::from(place)] = (number ^ ODD).wrapping_sub(ODD) as $int;
                }
            }

            #[inline(always)]
            fn lossy<const N: usize>(
                bits: &mut Bits<'_>,
                least: u32,
                most: u32,
                precision: u32,
                order: &[u8; N],
                out: &mut [$int; N],
            ) {
                let start = bits.at;
                sorted(planes(bits, most, precision), order, out);
                bits.at = bits.at.max(start + least as usize);
                each_line(out, |[mut x, mut y, mut z, mut w]| {
                    y = y.wrapping_add(w >> 1);
                    w = w.wrapping_sub(y >> 1);
                    y = y.wrapping_add(w);
                    w = (w << 1).wrapping_sub(y);
                    z = z.wrapping_add(x);
                    x = (x << 1).wrapping_sub(z);
                    y = y.wrapping_add(z);
                    z = (z << 1).wrapping_sub(y);
                    w = w.wrapping_add(x);
                    x = (x << 1).wrapping_sub(w);
                    [x, y, z, w]
                });
            }

            #[inline(always)]
            fn exact<const N: usize>(bits: &mut Bits<'_>, least: u32, most: u32, order: &[u8; N], out: &mut [$int; N]) {
                let start = bits.at;
                let precision = bits.take($precision_bits) as u32 + 1;
                sorted(planes(bits, most.saturating_sub($precision_bits), precision), order, out);
                bits.at = bits.at.max(start + least as usize);
                each_line(out, |[x, mut y, mut z, mut w]| {
                    w = w.wrapping_add(z);
                    z = z.wrapping_add(y);
                    w = w.wrapping_add(z);
                    y = y.wrapping_add(x);
                    z = z.wrapping_add(y);
                    w = w.wrapping_add(z);
                    [x, y, z, w]
                });
            }

            /// Changes all lines along the last axis, then those along the one before, and so on.
            #[inline(always)]
            fn each_line<const N: usize>(numbers: &mut [$int; N], change: impl Fn([$int; 4]) -> [$int; 4]) {
                let mut step = N / 4;
                while step > 0 {
                    for lines in numbers.chunks_exact_mut(4 * step) {
                        let (first, rest) = lines.split_at_mut(step);
                        let (second, rest) = rest.split_at_mut(step);
                        let (third, fourth) = rest.split_at_mut(step);
                        for (((x, y), z), w) in first.iter_mut().zip(second).zip(third).zip(fourth) {
                            [*x, *y, *z, *w] = change([*x, *y, *z, *w]);
                        }
                    }
                    step /= 4;
                }
            }

            pub fn unpack<T: Number>(zfp: &Zfp, packed: &[u8], out: &mut [u8]) -> Result<()> {
                let mut answer = Ok(());
                run(Blocks { zfp, packed, out, answer: &mut answer, kind: PhantomData::<T> });
                answer
            }

            struct Blocks<'a, T> {
                zfp: &'a Zfp,
                packed: &'a [u8],
                out: &'a mut [u8],
                answer: &'a mut Result<()>,
                kind: PhantomData<T>,
            }

            impl<T: Number> Work for Blocks<'_, T> {
                #[inline(always)]
                fn run(self) {
                    let Self { zfp, packed, out, answer, .. } = self;
                    *answer = match zfp.shape.len() {
                        1 => blocks::<T, 4>(zfp, packed, &ORDER_1, out),
                        2 => blocks::<T, 16>(zfp, packed, &ORDER_2, out),
                        3 => blocks::<T, 64>(zfp, packed, &ORDER_3, out),
                        _ => blocks::<T, 256>(zfp, packed, &ORDER_4, out),
                    }
                }
            }

            #[inline(always)]
            fn blocks<T: Number, const N: usize>(
                zfp: &Zfp,
                packed: &[u8],
                order: &[u8; N],
                out: &mut [u8],
            ) -> Result<()> {
                let mut shape = [1; 4];
                shape[..zfp.shape.len()].copy_from_slice(&zfp.shape);
                let [nx, ny, nz, nw] = shape;
                let (row, plane) = (nx * SIZE, nx * ny * SIZE);
                let mut bits = Bits { bytes: packed, at: 0 };
                let mut block = [T::default(); N];
                let starts = |length: usize| (0..length).step_by(4);
                for w in starts(nw) {
                    for z in starts(nz) {
                        for y in starts(ny) {
                            for x in starts(nx) {
                                T::block(zfp, &mut bits, order, &mut block);
                                let width = (nx - x).min(4);
                                for (i, line) in block.chunks_exact(4).enumerate() {
                                    let (j, k, l) = (i % 4, i / 4 % 4, i / 16);
                                    if y + j >= ny || z + k >= nz || w + l >= nw {
                                        continue;
                                    }
                                    let start = ((w + l) * nz + z + k) * plane + (y + j) * row + x * SIZE;
                                    let out = out[start..start + width * SIZE].chunks_exact_mut(SIZE);
                                    out.zip(line).for_each(|(out, number)| out.copy_from_slice(&number.bytes()));
                                }
                            }
                            if bits.at > 8 * packed.len() {
                                return damaged("a chunk of zfp ends too early");
                            }
                        }
                    }
                }
                Ok(())
            }
        }
    };
}

words!(words32, i32, u32, f32, 8, 5);
words!(words64, i64, u64, f64, 11, 6);
