//! Squares of 8 x 8 bits, whose rows and columns are exchanged.

use crate::shuffle::unshuffle_8;
use crate::wide::{Work, run};

/// Takes 8 rows of bits, one behind the other, and puts the first bit of each row into the first byte, the second bit of
/// each row into the second byte, and so on.
pub fn turn(rows: &[u8], out: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    let done = x86::turn(rows, out);
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    turn_from(done, rows, out);
}

/// The squares from this one on, on any processor.
fn turn_from(done: usize, rows: &[u8], out: &mut [u8]) {
    let len = rows.len() / 8;
    if done == 0 && len >= 64 {
        unshuffle_8(rows, out);
        return run(InPlace(out));
    }
    for (at, square) in out.as_chunks_mut::<8>().0.iter_mut().enumerate().take(len).skip(done) {
        *square = turned(std::array::from_fn(|row| rows[row * len + at]));
    }
}

/// Does the same with squares whose rows are together. Twice is the same as not at all.
pub fn turn_here(squares: &mut [u8]) {
    run(InPlace(squares));
}

struct InPlace<'a>(&'a mut [u8]);

impl Work for InPlace<'_> {
    #[inline(always)]
    fn run(self) {
        for square in self.0.as_chunks_mut::<8>().0 {
            *square = turned(*square);
        }
    }
}

/// These bits have to move by so many places, the others by as many the other way.
const MOVES: [(u32, u64); 3] = [(7, 0x00aa_00aa_00aa_00aa), (14, 0x0000_cccc_0000_cccc), (28, 0x0000_0000_f0f0_f0f0)];

#[inline(always)]
fn turned(square: [u8; 8]) -> [u8; 8] {
    let mut x = u64::from_le_bytes(square);
    for (places, mask) in MOVES {
        let swap = (x ^ x >> places) & mask;
        x ^= swap ^ swap << places;
    }
    x.to_le_bytes()
}

/// The compiler takes twice the time for the same with vectors, because it puts them in order after each step.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    use super::MOVES;

    /// Turns as many squares as fit into whole vectors, and says how many that are.
    pub fn turn(rows: &[u8], out: &mut [u8]) -> usize {
        if !std::is_x86_feature_detected!("avx2") {
            return 0;
        }
        if std::is_x86_feature_detected!("gfni") {
            // SAFETY: the processor has these instructions.
            unsafe { with_gfni(rows, out) }
        } else {
            // SAFETY: as above.
            unsafe { with_avx2(rows, out) }
        }
    }

    /// Fetches 32 squares at a time, and stores them after `$turn`. `$order` says which row becomes which byte.
    macro_rules! turn {
        ($rows:ident, $out:ident, $order:expr, $turn:expr) => {{
            let len = $rows.len() / 8;
            let (blocks, _) = $out.as_chunks_mut::<256>();
            for (at, out) in blocks.iter_mut().enumerate().take(len / 32) {
                // First two rows are mixed byte by byte, then four, then all. The vectors have two halves that stay apart.
                let row = |byte: usize| {
                    let row = &$rows[$order[byte] * len + 32 * at..][..32];
                    // SAFETY: these are 32 bytes, which may be anywhere.
                    unsafe { _mm256_loadu_si256(row.as_ptr().cast()) }
                };
                let two = |a, b| [_mm256_unpacklo_epi8(a, b), _mm256_unpackhi_epi8(a, b)];
                let four = |[a, b]: [__m256i; 2], [c, d]: [__m256i; 2]| {
                    let (low, high) = (_mm256_unpacklo_epi16(a, c), _mm256_unpackhi_epi16(a, c));
                    [low, high, _mm256_unpacklo_epi16(b, d), _mm256_unpackhi_epi16(b, d)]
                };
                let low = four(two(row(0), row(1)), two(row(2), row(3)));
                let high = four(two(row(4), row(5)), two(row(6), row(7)));
                let (halves, _) = out.as_chunks_mut::<32>();
                for i in 0..4 {
                    let one = $turn(_mm256_unpacklo_epi32(low[i], high[i]));
                    let other = $turn(_mm256_unpackhi_epi32(low[i], high[i]));
                    let first = _mm256_permute2x128_si256::<0x20>(one, other);
                    let second = _mm256_permute2x128_si256::<0x31>(one, other);
                    for (out, bytes) in [(i, first), (i + 4, second)] {
                        // SAFETY: there is room for 32 bytes, and they may go anywhere.
                        unsafe { _mm256_storeu_si256(halves[out].as_mut_ptr().cast(), bytes) };
                    }
                }
            }
            blocks.len().min(len / 32) * 32
        }};
    }

    #[target_feature(enable = "avx2")]
    fn with_avx2(rows: &[u8], out: &mut [u8]) -> usize {
        const PLACES: [i32; 3] = [MOVES[0].0 as i32, MOVES[1].0 as i32, MOVES[2].0 as i32];
        let masks = MOVES.map(|(_, mask)| _mm256_set1_epi64x(mask as i64));
        turn!(rows, out, [0, 1, 2, 3, 4, 5, 6, 7], |mut x| {
            let swap = _mm256_and_si256(_mm256_xor_si256(x, _mm256_srli_epi64::<{ PLACES[0] }>(x)), masks[0]);
            x = _mm256_xor_si256(x, _mm256_xor_si256(swap, _mm256_slli_epi64::<{ PLACES[0] }>(swap)));
            let swap = _mm256_and_si256(_mm256_xor_si256(x, _mm256_srli_epi64::<{ PLACES[1] }>(x)), masks[1]);
            x = _mm256_xor_si256(x, _mm256_xor_si256(swap, _mm256_slli_epi64::<{ PLACES[1] }>(swap)));
            let swap = _mm256_and_si256(_mm256_xor_si256(x, _mm256_srli_epi64::<{ PLACES[2] }>(x)), masks[2]);
            _mm256_xor_si256(x, _mm256_xor_si256(swap, _mm256_slli_epi64::<{ PLACES[2] }>(swap)))
        })
    }

    /// One instruction multiplies matrices of 8 x 8 bits. It turns the first one if the second one has a single bit in
    /// each row, and wants the last row first.
    #[target_feature(enable = "avx2,gfni")]
    fn with_gfni(rows: &[u8], out: &mut [u8]) -> usize {
        let bits = _mm256_set1_epi64x(i64::from_le_bytes([1, 2, 4, 8, 16, 32, 64, 128]));
        turn!(rows, out, [7, 6, 5, 4, 3, 2, 1, 0], |x| _mm256_gf2p8affine_epi64_epi8::<0>(bits, x))
    }

    #[cfg(test)]
    mod tests {
        #[test]
        fn both_ways_are_right() {
            let rows: Vec<u8> = (0..8 * 100_u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8).collect();
            let right: Vec<u8> =
                (0..96).flat_map(|at| super::super::turned(std::array::from_fn(|row| rows[row * 100 + at]))).collect();
            let mut out = vec![0; 800];
            if std::is_x86_feature_detected!("avx2") {
                // SAFETY: the processor has these instructions.
                assert_eq!(unsafe { super::with_avx2(&rows, &mut out) }, 96);
                assert_eq!(out[..768], right);
            }
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("gfni") {
                out.fill(0);
                // SAFETY: as above.
                assert_eq!(unsafe { super::with_gfni(&rows, &mut out) }, 96);
                assert_eq!(out[..768], right);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_change_places() {
        for len in [1, 2, 31, 32, 33, 64, 200, 512] {
            let rows: Vec<u8> = (0..8 * len as u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 17) as u8).collect();
            let (mut out, mut plain) = (vec![0; 8 * len], vec![0; 8 * len]);
            turn(&rows, &mut out);
            turn_from(0, &rows, &mut plain);
            assert_eq!(out, plain);
            for column in 0..8 * len {
                for row in 0..8 {
                    let bit = rows[row * len + column / 8] >> (column % 8) & 1;
                    assert_eq!(out[column] >> row & 1, bit, "{len} bytes, row {row}, column {column}");
                }
            }
        }
    }
}
