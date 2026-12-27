//! Chunks in the format of Blosc 1.

use crate::blosc::{BITS_SHUFFLED, IS_COPY, IS_ONE_STREAM, LEAST_STREAM, SHUFFLED};
use crate::encode::{Encoder, argument, shuffle_bits_into};
use crate::{Buffer, Result, shuffle};

/// What packs the blocks of a chunk of Blosc.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BloscCodec {
    /// The one that blosc brings along.
    BloscLz,
    Lz4,
    Snappy,
    Zlib,
    Zstd,
}

/// What Blosc does before it packs a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sort {
    Nothing,
    Bytes,
    Bits,
}

/// How Blosc packs a chunk.
#[derive(Clone, Copy, Debug)]
pub struct Blosc {
    pub codec: BloscCodec,
    /// From 0, which only copies, to 9.
    pub level: u8,
    pub sort: Sort,
    /// Bytes of a number.
    pub size: usize,
}

/// What a chunk has in front.
const HEAD: usize = 16;
/// A stream has at most so many bytes, because lz4, blosclz and snappy do not look further back anyway.
const STREAM: usize = 32 << 10;
/// Blocks for the other codecs. They still are in the second cache.
const BLOCK: usize = 256 << 10;

impl Encoder {
    /// The answer is at most 16 bytes longer than the numbers.
    pub fn blosc(&mut self, how: &Blosc, bytes: &[u8], out: &mut Buffer) -> Result<usize> {
        let Blosc { codec, level, sort, size } = *how;
        // Larger ones are bytes for blosc.
        let size = if (1..=255).contains(&size) { size } else { 1 };
        let Ok(all) = u32::try_from(bytes.len()) else { return argument("a chunk of blosc has at most 4 GB") };
        let is_split = codec != BloscCodec::Zstd && size <= 16;
        let has_small = is_split && codec != BloscCodec::Zlib;
        let block = if has_small { STREAM * size } else { BLOCK / (8 * size) * (8 * size) }.min(bytes.len());
        let block = if block > size { block / size * size } else { block };
        let is_split = is_split && block / size >= LEAST_STREAM;
        let sort = if size == 1 && sort == Sort::Bytes { Sort::Nothing } else { sort };
        let code = match codec {
            BloscCodec::BloscLz => 0,
            BloscCodec::Lz4 => 1,
            BloscCodec::Snappy => 2,
            BloscCodec::Zlib => 3,
            BloscCodec::Zstd => 4,
        };
        let sorted = match sort {
            Sort::Nothing => 0,
            Sort::Bytes => SHUFFLED,
            Sort::Bits => BITS_SHUFFLED,
        };
        let flags = code << 5 | sorted | if is_split { 0 } else { IS_ONE_STREAM };
        let room = out.sized(HEAD + bytes.len())?;
        room[..4].copy_from_slice(&[2, 1, flags, size as u8]);
        room[4..8].copy_from_slice(&all.to_le_bytes());
        room[8..12].copy_from_slice(&(block as u32).to_le_bytes());
        let mut buffers = std::mem::take(&mut self.blocks);
        let len = if level > 0 && !bytes.is_empty() {
            self.blocks_of_blosc(how.level, codec, sort, size, is_split, (bytes, block), room, &mut buffers)?
        } else {
            None
        };
        self.blocks = buffers;
        let len = len.unwrap_or_else(|| {
            room[2] |= IS_COPY;
            room[HEAD..].copy_from_slice(bytes);
            room.len()
        });
        room[12..16].copy_from_slice(&(len as u32).to_le_bytes());
        Ok(len)
    }

    /// Writes all blocks behind the head. The answer is where they end, or None if there is no room for them.
    #[allow(clippy::too_many_arguments)]
    fn blocks_of_blosc(
        &mut self,
        level: u8,
        codec: BloscCodec,
        sort: Sort,
        size: usize,
        is_split: bool,
        (bytes, block): (&[u8], usize),
        out: &mut [u8],
        [sorted, room, packed]: &mut [Buffer; 3],
    ) -> Result<Option<usize>> {
        let mut to = HEAD + 4 * bytes.len().div_ceil(block);
        for (i, bytes) in bytes.chunks(block).enumerate() {
            let Some(start) = out.get_mut(HEAD + 4 * i..).and_then(|rest| rest.first_chunk_mut()) else {
                return Ok(None);
            };
            *start = (to as u32).to_le_bytes();
            let bytes = match sort {
                Sort::Bytes => {
                    shuffle(size, bytes, sorted.sized(bytes.len())?);
                    sorted.bytes()
                }
                // Blosc sorts no bits if the last few numbers would be left over.
                Sort::Bits if (bytes.len() / size).is_multiple_of(8) => {
                    shuffle_bits_into(size, bytes, sorted.sized(bytes.len())?, room)?;
                    sorted.bytes()
                }
                _ => bytes,
            };
            // The last block is in one piece if it is shorter than the others.
            let streams = if is_split && bytes.len() == block { size } else { 1 };
            for stream in bytes.chunks_exact(bytes.len() / streams) {
                let len = match codec {
                    BloscCodec::BloscLz => self.blosclz(stream, packed)?,
                    BloscCodec::Lz4 => self.lz4(stream, packed)?,
                    BloscCodec::Snappy => {
                        let room = packed.sized(snap::raw::max_compress_len(stream.len()))?;
                        // It fails only for more than 4 GB.
                        self.snappy.get_or_insert_with(snap::raw::Encoder::new).compress(stream, room).ok()
                    }
                    BloscCodec::Zlib => Some(self.zlib(level.min(9), stream, packed)?),
                    BloscCodec::Zstd => {
                        // The levels that blosc has for this one.
                        let level = if level < 9 { 2 * i32::from(level) - 1 } else { zstd_safe::max_c_level() };
                        Some(self.zstd(level, stream, packed)?)
                    }
                };
                let packed = match len {
                    Some(len) if len < stream.len() => &packed.bytes()[..len],
                    // It is there as it is.
                    _ => stream,
                };
                let Some(room) = out.get_mut(to..to + 4 + packed.len()) else { return Ok(None) };
                room[..4].copy_from_slice(&(packed.len() as u32).to_le_bytes());
                room[4..].copy_from_slice(packed);
                to += room.len();
            }
        }
        Ok(Some(to))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Decoder;

    #[test]
    fn there_and_back() {
        let numbers: Vec<u8> = (0..150_001u32).flat_map(|i| (i / 3 * 7).to_le_bytes()).collect();
        let noise: Vec<u8> = (0..70_000u64).map(|i| (i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56) as u8).collect();
        let (mut encoder, mut decoder, mut packed) = (Encoder::default(), Decoder::default(), Buffer::default());
        for codec in [BloscCodec::BloscLz, BloscCodec::Lz4, BloscCodec::Snappy, BloscCodec::Zlib, BloscCodec::Zstd] {
            for sort in [Sort::Nothing, Sort::Bytes, Sort::Bits] {
                for size in [1, 2, 4, 7, 8, 17, 300] {
                    let bytes = [&numbers[..], &numbers[..600], &numbers[..3], &[], &noise, &[0; 200_000]];
                    for (i, bytes) in bytes.into_iter().enumerate() {
                        let how = Blosc { codec, level: if i == 0 { 5 } else { 1 }, sort, size };
                        let len = encoder.blosc(&how, bytes, &mut packed).unwrap();
                        assert!(len <= bytes.len() + 16);
                        let mut back = vec![9; bytes.len()];
                        assert_eq!(decoder.blosc(&packed.bytes()[..len], &mut back).unwrap(), bytes.len());
                        assert!(back == bytes, "{how:?} {i}");
                        // Copies of snappy have at most 64 bytes, and 3 say where they are.
                        let most = if codec == BloscCodec::Snappy { 10_000 } else { 4000 };
                        assert!(i != 5 || len < most, "{how:?} {len}");
                    }
                }
            }
        }
    }
}
