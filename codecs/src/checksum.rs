//! Checksums of chunks.

use crate::wide::{Work, run};

/// So many sums go on next to each other, each with every 32nd word.
const LANES: usize = 32;
/// After so many steps, the sums of sums still fit into 32 bits: 256 * 257 / 2 * 65535 < 2^32.
const STEPS: usize = 256;

/// The checksum of Fletcher over words of 16 bits with the high byte first, as HDF5 has it. A byte that is left over at
/// the end is the high byte of one more word.
pub fn fletcher32(bytes: &[u8]) -> u32 {
    let mut sums = (0, 0);
    run(Fletcher { bytes, sums: &mut sums });
    (sums.1 as u32) << 16 | sums.0 as u32
}

struct Fletcher<'a> {
    bytes: &'a [u8],
    /// The sum of all words, and the sum of what this was after each word. Both are less than 2^16.
    sums: &'a mut (u64, u64),
}

impl Work for Fletcher<'_> {
    #[inline(always)]
    fn run(self) {
        let (mut a, mut b) = *self.sums;
        let (words, odd) = self.bytes.as_chunks::<2>();
        let (steps, rest) = words.as_chunks::<LANES>();
        for steps in steps.chunks(STEPS) {
            let (mut sums, mut sums_of_sums) = ([0u32; LANES], [0u32; LANES]);
            for step in steps {
                for lane in 0..LANES {
                    sums[lane] += u32::from(u16::from_be_bytes(step[lane]));
                    sums_of_sums[lane] += sums[lane];
                }
            }
            // A word is in the sum of sums as often as there are words from it on: a whole step for each step from its
            // own on, without the lanes before its own.
            b += a * (steps.len() * LANES) as u64;
            for lane in 0..LANES {
                b += LANES as u64 * u64::from(sums_of_sums[lane]) - lane as u64 * u64::from(sums[lane]);
                a += u64::from(sums[lane]);
            }
            (a, b) = (fold(a), fold(b));
        }
        for word in rest {
            a += u64::from(u16::from_be_bytes(*word));
            b += a;
        }
        if let [last] = odd {
            a += u64::from(*last) << 8;
            b += a;
        }
        *self.sums = (fold(a), fold(b));
    }
}

/// The number modulo 65535 as this checksum has it, which never makes 0 of anything but 0.
#[inline(always)]
fn fold(mut sum: u64) -> u64 {
    while sum > 0xffff {
        sum = (sum & 0xffff) + (sum >> 16);
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn it_is_the_same_word_by_word() {
        let one_by_one = |bytes: &[u8]| {
            let (mut a, mut b) = (0u64, 0u64);
            for word in bytes.chunks(2) {
                a = fold(a + (u64::from(word[0]) << 8 | u64::from(*word.get(1).unwrap_or(&0))));
                b = fold(b + a);
            }
            (b << 16 | a) as u32
        };
        let mut dice = 1u64;
        let mut bytes: Vec<u8> = std::iter::repeat_with(|| {
            dice = dice.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (dice >> 56) as u8
        })
        .take(70_000)
        .collect();
        for len in (0..200).chain([16_383, 16_384, 16_385, 32_770, 69_999, 70_000]) {
            assert_eq!(fletcher32(&bytes[..len]), one_by_one(&bytes[..len]), "{len} bytes");
        }
        // The largest sums that there can be.
        bytes.fill(0xff);
        assert_eq!(fletcher32(&bytes), one_by_one(&bytes));
        assert_eq!(fletcher32(&[0; 99]), 0);
    }
}
