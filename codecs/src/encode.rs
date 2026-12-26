//! The other way around: bytes become smaller.

use bolide_pack::deflate::{Packer, Wrapper};
use libdeflater::{CompressionLvl, Compressor};

use crate::wide::{Work, run};
use crate::{Buffer, Error, Result};

/// Encoders that keep their memory for the next chunk. Each thread should have one.
///
/// Each of them fills the front of `out` and says how many bytes that are. The answer is None if the bytes do not
/// become smaller. Then it is best to keep them as they are.
#[derive(Default)]
pub struct Encoder {
    deflate: Option<(u8, Compressor)>,
    numbers: Packer,
    zstd: Option<zstd_safe::CCtx<'static>>,
}

impl Encoder {
    /// Deflate with the head and the checksum of zlib, which HDF5 calls gzip. The level is from 0 to 12.
    pub fn zlib(&mut self, level: u8, bytes: &[u8], out: &mut Buffer) -> Result<Option<usize>> {
        let deflate = match &mut self.deflate {
            Some((known, deflate)) if *known == level => deflate,
            other => {
                let checked = CompressionLvl::new(level.into());
                let Ok(checked) = checked else { return argument("the level of gzip goes from 0 to 12") };
                &mut other.insert((level, Compressor::new(checked))).1
            }
        };
        let out = out.sized(bytes.len().saturating_sub(1))?;
        Ok(deflate.zlib_compress(bytes, out).ok())
    }

    /// The same for numbers whose bytes are sorted, or have one byte each. This is several times as fast as level 4, and
    /// the answer has about the same size. Texts become larger than with `zlib`, and take longer.
    pub fn zlib_of_numbers(&mut self, bytes: &[u8], out: &mut Buffer) -> Result<Option<usize>> {
        Ok(self.numbers.pack(bytes, Wrapper::Zlib, out.sized(bytes.len().saturating_sub(1))?))
    }

    pub fn zstd(&mut self, level: i32, bytes: &[u8], out: &mut Buffer) -> Result<Option<usize>> {
        if !(zstd_safe::min_c_level()..=zstd_safe::max_c_level()).contains(&level) {
            return argument(format!("the level of zstd goes up to {}", zstd_safe::max_c_level()));
        }
        let zstd = self.zstd.get_or_insert_with(zstd_safe::CCtx::create);
        Ok(zstd.compress(out.sized(bytes.len().saturating_sub(1))?, bytes, level).ok())
    }

    /// One block of LZ4, without its size.
    pub fn lz4(&mut self, bytes: &[u8], out: &mut Buffer) -> Result<Option<usize>> {
        let most = lz4_flex::block::get_maximum_output_size(bytes.len());
        let len = lz4_flex::block::compress_into(bytes, out.sized(most)?);
        Ok(len.ok().filter(|&len| len < bytes.len()))
    }
}

fn argument<T>(text: impl Into<String>) -> Result<T> {
    Err(Error::Argument(text.into()))
}

/// Puts the first bytes of all numbers first, then all second bytes, and so on. Bytes at the end that are no whole
/// number stay where they are.
///
/// # Panics
/// If `out` has another length.
pub fn shuffle(size: usize, numbers: &[u8], out: &mut [u8]) {
    assert_eq!(numbers.len(), out.len());
    if size <= 1 {
        return out.copy_from_slice(numbers);
    }
    let whole = numbers.len() / size * size;
    out[whole..].copy_from_slice(&numbers[whole..]);
    let (numbers, out) = (&numbers[..whole], &mut out[..whole]);
    match size {
        2 => run(Planes::<2> { numbers, out }),
        4 => run(Planes::<4> { numbers, out }),
        8 => run(Planes::<8> { numbers, out }),
        _ => {
            for (plane, out) in out.chunks_exact_mut((whole / size).max(1)).enumerate() {
                out.iter_mut().zip(numbers.chunks_exact(size)).for_each(|(out, number)| *out = number[plane]);
            }
        }
    }
}

struct Planes<'a, const N: usize> {
    numbers: &'a [u8],
    out: &'a mut [u8],
}

impl<const N: usize> Work for Planes<'_, N> {
    #[inline(always)]
    fn run(self) {
        /// So many numbers stay in the nearest cache, for one plane after the other.
        const AT_ONCE: usize = 1024;
        let numbers = self.numbers.as_chunks::<N>().0;
        for (part, numbers) in numbers.chunks(AT_ONCE).enumerate() {
            for plane in 0..N {
                let out = &mut self.out[plane * self.numbers.len() / N + part * AT_ONCE..][..numbers.len()];
                for (out, number) in out.iter_mut().zip(numbers) {
                    *out = number[plane];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Decoder, lz4, unshuffle};

    #[test]
    fn there_and_back() {
        let numbers: Vec<u8> = (0..30_001u32).flat_map(|i| (i / 3).to_le_bytes()).collect();
        for size in [1, 2, 3, 4, 8, 16] {
            for len in [0, 5, 4096 * 8, numbers.len()] {
                let (mut sorted, mut back) = (vec![1; len], vec![2; len]);
                shuffle(size, &numbers[..len], &mut sorted);
                unshuffle(size, &sorted, &mut back).unwrap();
                assert_eq!(back, numbers[..len], "{len} bytes in numbers of {size}");
            }
        }
        let (mut encoder, mut decoder, mut packed) = (Encoder::default(), Decoder::default(), Buffer::default());
        let mut back = vec![0; numbers.len()];
        for level in [1, 4, 4, 9] {
            let len = encoder.zlib(level, &numbers, &mut packed).unwrap().unwrap();
            assert_eq!(decoder.zlib(&packed.bytes()[..len], &mut back).unwrap(), numbers.len());
            assert_eq!(std::mem::replace(&mut back, vec![0; numbers.len()]), numbers);
            let len = encoder.zstd(level.into(), &numbers, &mut packed).unwrap().unwrap();
            assert_eq!(decoder.zstd(&packed.bytes()[..len], &mut back).unwrap(), numbers.len());
            assert_eq!(std::mem::replace(&mut back, vec![0; numbers.len()]), numbers);
        }
        for size in [1, 4] {
            let mut sorted = vec![0; numbers.len()];
            shuffle(size, &numbers, &mut sorted);
            let len = encoder.zlib_of_numbers(&sorted, &mut packed).unwrap().unwrap();
            assert_eq!(decoder.zlib(&packed.bytes()[..len], &mut back).unwrap(), numbers.len());
            assert_eq!(std::mem::replace(&mut back, vec![0; numbers.len()]), sorted);
        }
        let len = encoder.lz4(&numbers, &mut packed).unwrap().unwrap();
        assert_eq!(lz4(&packed.bytes()[..len], &mut back).unwrap(), numbers.len());
        assert_eq!(back, numbers);
        let noise: Vec<u8> = (0..999u64).map(|i| (i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8).collect();
        assert_eq!(encoder.zlib(4, &noise[..20], &mut packed).unwrap(), None);
        assert_eq!(encoder.zlib_of_numbers(&noise[..20], &mut packed).unwrap(), None);
        assert_eq!(encoder.zlib_of_numbers(&[], &mut packed).unwrap(), None);
        assert_eq!(encoder.lz4(&noise[..20], &mut packed).unwrap(), None);
        assert!(encoder.zlib(13, &noise, &mut packed).is_err());
    }
}
