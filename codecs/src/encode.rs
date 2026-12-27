//! The other way around: bytes become smaller.

use bolide_pack::deflate::{Packer, Wrapper};
use libdeflater::{Adler32, CompressionLvl, Compressor};

use crate::squares::turn_here;
use crate::wide::{Work, run};
use crate::{Buffer, Error, Result};

/// Encoders that keep their memory for the next chunk. Each thread should have one.
///
/// Each of them fills the front of `out` and says how many bytes that are. With gzip and zstd, bytes that do not become
/// smaller are just a little longer after it. For the others, the answer is None then.
#[derive(Default)]
pub struct Encoder {
    deflate: Option<(u8, Compressor)>,
    numbers: Packer,
    zstd: Option<zstd_safe::CCtx<'static>>,
    seen: Vec<u32>,
    pub(crate) snappy: Option<snap::raw::Encoder>,
    /// For the blocks of a chunk: sorted, on the way there, and packed.
    pub(crate) blocks: [Buffer; 3],
}

impl Encoder {
    /// Deflate with the head and the checksum of zlib, which HDF5 calls gzip. The level is from 0 to 12.
    pub fn zlib(&mut self, level: u8, bytes: &[u8], out: &mut Buffer) -> Result<usize> {
        let deflate = match &mut self.deflate {
            Some((known, deflate)) if *known == level => deflate,
            other => {
                let checked = CompressionLvl::new(level.into());
                let Ok(checked) = checked else { return argument("the level of gzip goes from 0 to 12") };
                &mut other.insert((level, Compressor::new(checked))).1
            }
        };
        match deflate.zlib_compress(bytes, out.sized(bytes.len().saturating_sub(1))?) {
            Ok(len) => Ok(len),
            Err(_) => stored(bytes, out),
        }
    }

    /// The same for numbers whose bytes are sorted, or have one byte each. This is several times as fast as level 4, and
    /// the answer has about the same size. Texts become larger than with `zlib`, and take longer.
    pub fn zlib_of_numbers(&mut self, bytes: &[u8], out: &mut Buffer) -> Result<usize> {
        match self.numbers.pack(bytes, Wrapper::Zlib, out.sized(bytes.len().saturating_sub(1))?) {
            Some(len) => Ok(len),
            None => stored(bytes, out),
        }
    }

    pub fn zstd(&mut self, level: i32, bytes: &[u8], out: &mut Buffer) -> Result<usize> {
        if !(zstd_safe::min_c_level()..=zstd_safe::max_c_level()).contains(&level) {
            return argument(format!("the level of zstd goes up to {}", zstd_safe::max_c_level()));
        }
        let zstd = self.zstd.get_or_insert_with(zstd_safe::CCtx::create);
        let done = zstd.compress(out.sized(zstd_safe::compress_bound(bytes.len()))?, bytes, level);
        done.map_err(|error| Error::Internal(format!("zstd failed: {}", zstd_safe::get_error_name(error))))
    }

    /// One block of LZ4, without its size.
    pub fn lz4(&mut self, bytes: &[u8], out: &mut Buffer) -> Result<Option<usize>> {
        Ok(Some(self.lz4_block(bytes, out)?).filter(|&len| len < bytes.len()))
    }

    /// The same, but also if it gets a little longer than the bytes.
    pub fn lz4_block(&mut self, bytes: &[u8], out: &mut Buffer) -> Result<usize> {
        let most = lz4_flex::block::get_maximum_output_size(bytes.len());
        let len = lz4_flex::block::compress_into(bytes, out.sized(most)?);
        len.map_err(|error| Error::Internal(format!("lz4 failed: {error}")))
    }

    /// The codec that h5py brings along.
    pub fn lzf(&mut self, bytes: &[u8], out: &mut Buffer) -> Result<Option<usize>> {
        self.copies(LZF, bytes, out)
    }

    /// The codec that blosc brings along.
    pub fn blosclz(&mut self, bytes: &[u8], out: &mut Buffer) -> Result<Option<usize>> {
        self.copies(BLOSCLZ, bytes, out)
    }

    fn copies(&mut self, format: Format, bytes: &[u8], out: &mut Buffer) -> Result<Option<usize>> {
        if bytes.is_empty() {
            return Ok(None);
        }
        // What an earlier chunk left there must not change the bytes of this one.
        self.seen.clear();
        self.seen.resize(1 << SEEN, 0);
        Ok(copies_into(format, bytes, out.sized(bytes.len().saturating_sub(1))?, &mut self.seen))
    }

    /// The size of the blocks is from 1 to 9 times 100 KB.
    pub fn bzip2(&mut self, level: u32, bytes: &[u8], out: &mut Buffer) -> Result<usize> {
        if !(1..=9).contains(&level) {
            return argument("the level of bzip2 goes from 1 to 9");
        }
        let mut state = bzip2::Compress::new(bzip2::Compression::new(level), 0);
        // This is what bzip2 promises for bytes that do not get shorter.
        let room = out.sized(bytes.len() + bytes.len() / 100 + 600)?;
        match state.compress(bytes, room, bzip2::Action::Finish) {
            Ok(bzip2::Status::StreamEnd) => Ok(state.total_out() as usize),
            other => Err(Error::Internal(format!("bzip2 failed: {other:?}"))),
        }
    }
}

/// Bytes as they are, in the form of zlib.
fn stored(bytes: &[u8], out: &mut Buffer) -> Result<usize> {
    const BLOCK: usize = 65_535;
    let blocks = bytes.len().div_ceil(BLOCK).max(1);
    let len = 2 + 5 * blocks + bytes.len() + 4;
    let out = out.sized(len)?;
    out[..2].copy_from_slice(&[0x78, 0x01]);
    let mut at = 2;
    for i in 0..blocks {
        let block = &bytes[i * BLOCK..bytes.len().min((i + 1) * BLOCK)];
        let size = block.len() as u16;
        out[at] = u8::from(i + 1 == blocks);
        out[at + 1..at + 3].copy_from_slice(&size.to_le_bytes());
        out[at + 3..at + 5].copy_from_slice(&(!size).to_le_bytes());
        out[at + 5..at + 5 + block.len()].copy_from_slice(block);
        at += 5 + block.len();
    }
    let mut sum = Adler32::new();
    sum.update(bytes);
    out[at..].copy_from_slice(&sum.sum().to_be_bytes());
    Ok(len)
}

/// So many bits say where three bytes were seen last.
const SEEN: u32 = 14;

/// Two codecs that only differ in how they write a copy of bytes that came before.
#[derive(Clone, Copy)]
struct Format {
    /// The most bytes of a copy, and how far away it can be.
    most: usize,
    far: usize,
    is_blosc: bool,
}

const LZF: Format = Format { most: 264, far: 1 << 13, is_blosc: false };
/// The last distance stands for a longer one, which has two bytes more.
const BLOSCLZ: Format = Format { most: usize::MAX, far: (1 << 13) - 1, is_blosc: true };

/// None if `out` is too short.
fn copies_into(format: Format, bytes: &[u8], out: &mut [u8], seen: &mut [u32]) -> Option<usize> {
    /// The most bytes that are written as they are.
    const PLAIN: usize = 32;
    let Format { most, far, is_blosc } = format;
    let mut to = 0;
    let mut put = |piece: &[u8]| {
        out.get_mut(to..to + piece.len())?.copy_from_slice(piece);
        to += piece.len();
        Some(())
    };
    let plain = |piece: &[u8], put: &mut dyn FnMut(&[u8]) -> Option<()>| {
        piece.chunks(PLAIN).try_for_each(|piece| {
            put(&[piece.len() as u8 - 1])?;
            put(piece)
        })
    };
    // Blosc cannot read a copy as the very last thing.
    let end = bytes.len() - usize::from(is_blosc);
    let (mut at, mut start) = (0, 0);
    while let Some(&[a, b, c]) = bytes.get(at..end).and_then(<[u8]>::first_chunk) {
        let three = u32::from_le_bytes([a, b, c, 0]);
        let slot = &mut seen[(three.wrapping_mul(0x9E37_79B1) >> (32 - SEEN)) as usize];
        // 0 stands for nowhere.
        let before = (*slot as usize).wrapping_sub(1);
        *slot = at as u32 + 1;
        if before < at && at - before <= far && bytes[before..before + 3] == [a, b, c] {
            let most = most.min(end - at);
            let same = bytes[at..at + most].iter().zip(&bytes[before..]).take_while(|(one, other)| one == other);
            let len = same.count();
            plain(&bytes[start..at], &mut put)?;
            let (distance, code) = (at - before - 1, len - 2);
            if code < 7 {
                put(&[(code << 5 | distance >> 8) as u8, distance as u8])?;
            } else {
                put(&[(7 << 5 | distance >> 8) as u8])?;
                let mut more = code - 7;
                while is_blosc && more >= 255 {
                    put(&[255])?;
                    more -= 255;
                }
                put(&[more as u8, distance as u8])?;
            }
            at += len;
            start = at;
        } else {
            // The longer there was nothing to copy, the fewer places are looked at. Those who want blosclz want it quickly.
            at += if is_blosc { 1 + ((at - start) >> 5) } else { 1 };
        }
    }
    plain(&bytes[start..], &mut put)?;
    // The first head is always one of plain bytes, so blosc has room for the version of its codec there.
    *out.first_mut()? |= u8::from(is_blosc) << 5;
    Some(to)
}

pub fn argument<T>(text: impl Into<String>) -> Result<T> {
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

/// Puts the lowest bits of the first bytes of all numbers first, then the next bits of them, and so on. Numbers at the end
/// that are fewer than 8 stay as they are.
///
/// # Panics
/// If `out` has another length.
pub fn shuffle_bits(size: usize, numbers: &[u8], out: &mut [u8]) -> Result<()> {
    shuffle_bits_into(size, numbers, out, &mut Buffer::default())
}

/// The same with memory that is there already.
pub fn shuffle_bits_into(size: usize, numbers: &[u8], out: &mut [u8], room: &mut Buffer) -> Result<()> {
    assert_eq!(numbers.len(), out.len());
    let size = size.max(1);
    let whole = numbers.len() / (8 * size) * (8 * size);
    out[whole..].copy_from_slice(&numbers[whole..]);
    if whole == 0 {
        return Ok(());
    }
    let planes = room.sized(whole)?;
    shuffle(size, &numbers[..whole], planes);
    turn_here(planes);
    // Of each square, the first byte now has the first bits of 8 numbers.
    let plane = whole / size;
    planes.chunks_exact(plane).zip(out.chunks_exact_mut(plane)).for_each(|(plane, rows)| shuffle(8, plane, rows));
    Ok(())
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
    use crate::{Decoder, lz4, lzf, unshuffle};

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
            let len = encoder.zlib(level, &numbers, &mut packed).unwrap();
            assert_eq!(decoder.zlib(&packed.bytes()[..len], &mut back).unwrap(), numbers.len());
            assert_eq!(std::mem::replace(&mut back, vec![0; numbers.len()]), numbers);
            let len = encoder.zstd(level.into(), &numbers, &mut packed).unwrap();
            assert_eq!(decoder.zstd(&packed.bytes()[..len], &mut back).unwrap(), numbers.len());
            assert_eq!(std::mem::replace(&mut back, vec![0; numbers.len()]), numbers);
        }
        for size in [1, 4] {
            let mut sorted = vec![0; numbers.len()];
            shuffle(size, &numbers, &mut sorted);
            let len = encoder.zlib_of_numbers(&sorted, &mut packed).unwrap();
            assert_eq!(decoder.zlib(&packed.bytes()[..len], &mut back).unwrap(), numbers.len());
            assert_eq!(std::mem::replace(&mut back, vec![0; numbers.len()]), sorted);
        }
        let len = encoder.lz4(&numbers, &mut packed).unwrap().unwrap();
        assert_eq!(lz4(&packed.bytes()[..len], &mut back).unwrap(), numbers.len());
        assert_eq!(back, numbers);
        // Zeros, few and many of them, are the longest repeats.
        for bytes in [&numbers[..], &[0; 100_000], &[7; 5], &[1, 2, 3].repeat(9_000), &numbers[..700]] {
            let len = encoder.lzf(bytes, &mut packed).unwrap().unwrap();
            let mut back = vec![9; bytes.len()];
            assert_eq!(lzf(&packed.bytes()[..len], &mut back).unwrap(), bytes.len());
            assert_eq!(back, bytes);
        }
        let noise: Vec<u8> = (0..999u64).map(|i| (i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8).collect();
        for bytes in [&noise[..20], &noise, &[], &noise.repeat(200)[..], &[5; 65_535 * 2]] {
            let stored = stored(bytes, &mut packed).unwrap();
            let lens =
                [encoder.zlib(4, bytes, &mut packed).unwrap(), encoder.zlib_of_numbers(bytes, &mut packed).unwrap()];
            assert!(lens.iter().all(|len| *len <= stored));
            for way in 0..3 {
                let len = match way {
                    0 => super::stored(bytes, &mut packed),
                    1 => encoder.zlib(0, bytes, &mut packed),
                    _ => encoder.zlib_of_numbers(bytes, &mut packed),
                };
                let (len, mut back) = (len.unwrap(), vec![9; bytes.len()]);
                assert_eq!(decoder.zlib(&packed.bytes()[..len], &mut back).unwrap(), bytes.len());
                assert_eq!(back, bytes);
            }
            let (len, mut back) = (encoder.zstd(3, bytes, &mut packed).unwrap(), vec![9; bytes.len()]);
            assert_eq!(decoder.zstd(&packed.bytes()[..len], &mut back).unwrap(), bytes.len());
            assert_eq!(back, bytes);
        }
        let len = encoder.bzip2(9, &numbers, &mut packed).unwrap();
        assert_eq!(decoder.bzip2(&packed.bytes()[..len], &mut back).unwrap(), numbers.len());
        assert_eq!(back, numbers);
        assert!(encoder.bzip2(0, &numbers, &mut packed).is_err());
        assert_eq!(encoder.lz4(&noise[..20], &mut packed).unwrap(), None);
        assert_eq!(encoder.lzf(&noise[..20], &mut packed).unwrap(), None);
        assert_eq!(encoder.lzf(&[], &mut packed).unwrap(), None);
        assert!(encoder.zlib(13, &noise, &mut packed).is_err());
    }
}
