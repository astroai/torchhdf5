//! Filters that sort the bytes or the bits of numbers, so that similar ones are next to each other.

use crate::wide::{Work, run};
use crate::{Result, damaged};

/// So many numbers are put together at once. Their bytes fit into the registers and the nearest cache.
const AT_ONCE: usize = 64;

/// Puts the bytes of numbers together again: first come the first bytes of all numbers, then all second bytes, and so
/// on. Bytes at the end that are no whole number stay where they are.
pub fn unshuffle(size: usize, sorted: &[u8], out: &mut [u8]) -> Result<usize> {
    let Some(out) = out.get_mut(..sorted.len()) else { return damaged("a chunk is longer than it should be") };
    if size <= 1 || sorted.len() < size {
        out.copy_from_slice(sorted);
        return Ok(sorted.len());
    }
    let whole = sorted.len() / size * size;
    let (sorted, rest) = sorted.split_at(whole);
    let (out, end) = out.split_at_mut(whole);
    end.copy_from_slice(rest);
    match size {
        2 => run(Two { sorted, out }),
        4 => run(Four { sorted, out }),
        8 => run(Eight { sorted, out }),
        _ => gather(size, sorted, out),
    }
    Ok(whole + rest.len())
}

/// Any size, one plane of bytes after the other, in pieces that stay in the cache.
fn gather(size: usize, sorted: &[u8], out: &mut [u8]) {
    let count = sorted.len() / size;
    for (part, out) in out.chunks_mut(256 * size).enumerate() {
        for (plane, bytes) in sorted.chunks_exact(count).enumerate() {
            for (number, byte) in out.chunks_exact_mut(size).zip(&bytes[part * 256..]) {
                number[plane] = *byte;
            }
        }
    }
}

/// Two rows of numbers become one row of numbers of twice the size. This is what the vectors do in one instruction.
macro_rules! join {
    ($name:ident, $half:ty, $whole:ty) => {
        #[inline(always)]
        fn $name(low: &[$half; AT_ONCE], high: &[$half; AT_ONCE]) -> [$whole; AT_ONCE] {
            let mut both = [0; AT_ONCE];
            for i in 0..AT_ONCE {
                both[i] = <$whole>::from(low[i]) | <$whole>::from(high[i]) << <$half>::BITS;
            }
            both
        }
    };
}
join!(join_8, u8, u16);
join!(join_16, u16, u32);
join!(join_32, u32, u64);

#[inline(always)]
fn row(plane: &[u8], at: usize) -> &[u8; AT_ONCE] {
    plane[at..].first_chunk().expect("a plane has a byte of every number")
}

macro_rules! unshuffle {
    ($name:ident, $size:literal, |$plane:ident| $numbers:expr) => {
        struct $name<'a> {
            sorted: &'a [u8],
            out: &'a mut [u8],
        }

        impl Work for $name<'_> {
            #[inline(always)]
            fn run(self) {
                let count = self.sorted.len() / $size;
                let mut planes = [&[][..]; $size];
                planes.iter_mut().zip(self.sorted.chunks_exact(count)).for_each(|(plane, bytes)| *plane = bytes);
                let (blocks, rest) = self.out.as_chunks_mut::<{ AT_ONCE * $size }>();
                let mut at = 0;
                for block in blocks {
                    let $plane = |i: usize| row(planes[i], at);
                    let numbers = $numbers;
                    for (out, number) in block.as_chunks_mut::<$size>().0.iter_mut().zip(numbers) {
                        *out = number.to_le_bytes();
                    }
                    at += AT_ONCE;
                }
                for number in rest.chunks_exact_mut($size) {
                    number.iter_mut().zip(&planes).for_each(|(byte, plane)| *byte = plane[at]);
                    at += 1;
                }
            }
        }
    };
}
unshuffle!(Two, 2, |plane| join_8(plane(0), plane(1)));
unshuffle!(Four, 4, |plane| join_16(&join_8(plane(0), plane(1)), &join_8(plane(2), plane(3))));
unshuffle!(Eight, 8, |plane| join_32(
    &join_16(&join_8(plane(0), plane(1)), &join_8(plane(2), plane(3))),
    &join_16(&join_8(plane(4), plane(5)), &join_8(plane(6), plane(7)))
));

/// Puts the bits of numbers together again. First comes the lowest bit of the first byte of all numbers. Numbers at the
/// end that are fewer than 8 stay as they are.
pub fn unshuffle_bits(size: usize, sorted: &[u8], out: &mut [u8]) -> Result<usize> {
    bits(size, sorted, out, &mut vec![])
}

pub fn bits(size: usize, sorted: &[u8], out: &mut [u8], room: &mut Vec<u8>) -> Result<usize> {
    let Some(out) = out.get_mut(..sorted.len()) else { return damaged("a chunk is longer than it should be") };
    let size = size.max(1);
    let whole = sorted.len() / (8 * size) * (8 * size);
    let (sorted, rest) = sorted.split_at(whole);
    let (out, end) = out.split_at_mut(whole);
    end.copy_from_slice(rest);
    if whole == 0 {
        return Ok(rest.len());
    }
    // Each plane of bytes has 8 rows with one bit of every number. Put next to each other, they are squares of 8 x 8.
    if room.len() < whole {
        room.resize(whole, 0);
    }
    let room = &mut room[..whole];
    for (bytes, rows) in room.chunks_exact_mut(whole / size).zip(sorted.chunks_exact(whole / size)) {
        run(Eight { sorted: rows, out: bytes });
        run(Turn(bytes));
    }
    unshuffle(size, room, out)?;
    Ok(whole + rest.len())
}

/// Exchanges the rows and the columns in squares of 8 x 8 bits.
struct Turn<'a>(&'a mut [u8]);

impl Work for Turn<'_> {
    #[inline(always)]
    fn run(self) {
        for square in self.0.as_chunks_mut::<8>().0 {
            let mut x = u64::from_le_bytes(*square);
            for (shift, mask) in [(7, 0x00aa_00aa_00aa_00aa), (14, 0x0000_cccc_0000_cccc), (28, 0x0000_0000_f0f0_f0f0)]
            {
                let swap = (x ^ x >> shift) & mask;
                x ^= swap ^ swap << shift;
            }
            *square = x.to_le_bytes();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_find_their_numbers() {
        for size in [1, 2, 3, 4, 8, 16] {
            for count in [0, 1, 7, 63, 64, 65, 1000] {
                for extra in [0, size / 2] {
                    let numbers: Vec<u8> = (0..count * size + extra).map(|i| (i * 7 + i / 256) as u8).collect();
                    let mut sorted = numbers.clone();
                    for i in 0..count * size {
                        sorted[i % size * count + i / size] = numbers[i];
                    }
                    let mut out = vec![0; numbers.len()];
                    assert_eq!(unshuffle(size, &sorted, &mut out).unwrap(), numbers.len());
                    assert_eq!(out, numbers, "{count} numbers of {size} bytes");
                }
            }
        }
    }

    #[test]
    fn bits_find_their_numbers() {
        for size in [1, 2, 4, 5, 8] {
            for count in [8, 16, 1000, 1003] {
                let numbers: Vec<u8> = (0..count * size).map(|i| (i * 37 + i / 256) as u8).collect();
                let mut sorted = numbers.clone();
                let whole = count / 8 * 8;
                sorted[..whole * size].fill(0);
                for i in 0..whole {
                    for bit in 0..8 * size {
                        let at = bit * whole + i;
                        sorted[at / 8] |= (numbers[i * size + bit / 8] >> (bit % 8) & 1) << (at % 8);
                    }
                }
                let mut out = vec![0; numbers.len()];
                assert_eq!(unshuffle_bits(size, &sorted, &mut out).unwrap(), numbers.len());
                assert_eq!(out, numbers, "{count} numbers of {size} bytes");
            }
        }
    }
}
