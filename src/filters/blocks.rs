//! Filters that cut a chunk into blocks and pack each of them.

use torchhdf5_codecs::{Buffer, Decoder, Encoder, shuffle_bits_into};

use super::Filter;
use crate::error::{Result, damaged, unsupported};

/// The filter lz4 writes blocks of one size, and leaves those as they are that would grow.
pub fn lz4(packed: &[u8], out: &mut [u8]) -> Result<usize> {
    let short = || damaged("a chunk ends too early");
    let Some((head, mut packed)) = packed.split_first_chunk::<12>() else { return short() };
    let all = u64::from_be_bytes(*head.first_chunk().expect("12 bytes")) as usize;
    let block = u32::from_be_bytes(*head.last_chunk().expect("12 bytes")) as usize;
    if all > out.len() || block == 0 && all > 0 {
        return damaged("lz4 has impossible blocks");
    }
    for out in out[..all].chunks_mut(block.max(1)) {
        let Some((len, rest)) = packed.split_first_chunk::<4>() else { return short() };
        let Some((part, rest)) = rest.split_at_checked(u32::from_be_bytes(*len) as usize) else { return short() };
        packed = rest;
        if part.len() == out.len() {
            out.copy_from_slice(part);
        } else if torchhdf5_codecs::lz4(part, out)? != out.len() {
            return damaged("a block of lz4 has another size");
        }
    }
    Ok(all)
}

/// The filter bitshuffle, which sorts bits in blocks and can pack each block with lz4 or zstd.
pub fn bitshuffle(filter: &Filter, packed: &[u8], out: &mut [u8], decoder: &mut Decoder) -> Result<usize> {
    let (size, codec) = (filter.param(2)?, filter.params.get(4).copied().unwrap_or(0));
    if size == 0 || size > out.len().max(1) {
        return damaged("bitshuffle has an impossible size of numbers");
    }
    let mut block = filter.params.get(3).copied().unwrap_or(0) as usize * size;
    let mut packed = packed;
    let mut all = packed.len();
    if codec != 0 {
        let Some((head, rest)) = packed.split_first_chunk::<12>() else { return damaged("a chunk is too short") };
        all = u64::from_be_bytes(*head.first_chunk().expect("12 bytes")) as usize;
        block = u32::from_be_bytes(*head.last_chunk().expect("12 bytes")) as usize;
        packed = rest;
    } else if block == 0 {
        block = usual_block(size);
    }
    if all > out.len() || block == 0 || !block.is_multiple_of(8 * size) {
        return damaged("bitshuffle has impossible blocks");
    }
    // The last blocks: one that is shorter, and then up to 7 numbers that nothing has touched.
    let rest = all % (8 * size);
    let (out, end) = out[..all].split_at_mut(all - rest);
    let mut sorted = vec![0; if codec == 0 { 0 } else { block.min(out.len()) }];
    for out in out.chunks_mut(block) {
        let bytes = if codec == 0 {
            next(&mut packed, out.len())?
        } else {
            let len = next(&mut packed, 4)?;
            let part = next(&mut packed, u32::from_be_bytes([len[0], len[1], len[2], len[3]]) as usize)?;
            let sorted = &mut sorted[..out.len()];
            let n = match codec {
                2 => torchhdf5_codecs::lz4(part, sorted)?,
                3 => decoder.zstd(part, sorted)?,
                _ => return unsupported(format!("bitshuffle with the codec {codec} is not known")),
            };
            if n != out.len() {
                return damaged("a block of bitshuffle has another size");
            }
            sorted
        };
        decoder.unshuffle_bits(size, bytes, out)?;
    }
    end.copy_from_slice(next(&mut packed, rest)?);
    Ok(all)
}

/// Writes what [`lz4`] reads. Without an option, everything is one block.
pub fn pack_lz4(
    options: &[u32],
    plain: &[u8],
    out: &mut Buffer,
    encoder: &mut Encoder,
    packed: &mut Buffer,
) -> Result<usize> {
    let block = options.first().map_or(0, |&bytes| bytes as usize);
    let block = if block == 0 { plain.len() } else { block.min(plain.len()) };
    // A block that gets no shorter is there as it is, so this is enough for all.
    let out = out.sized(12 + plain.len() + 4 * plain.len().div_ceil(block.max(1)))?;
    out[..8].copy_from_slice(&(plain.len() as u64).to_be_bytes());
    out[8..12].copy_from_slice(&(block as u32).to_be_bytes());
    let mut to = 12;
    for plain in plain.chunks(block.max(1)) {
        let len = encoder.lz4(plain, packed)?;
        put(out, &mut to, len.map_or(plain, |len| &packed.bytes()[..len]));
    }
    Ok(to)
}

/// Puts bytes to where there is room, behind their number.
fn put(out: &mut [u8], to: &mut usize, bytes: &[u8]) {
    out[*to..*to + 4].copy_from_slice(&(bytes.len() as u32).to_be_bytes());
    out[*to + 4..*to + 4 + bytes.len()].copy_from_slice(bytes);
    *to += 4 + bytes.len();
}

/// Bytes of a block of bitshuffle, if nobody has said how many: they fit into the nearest cache.
fn usual_block(size: usize) -> usize {
    (8192 / size / 8 * 8).max(128) * size
}

/// Writes what [`bitshuffle`] reads.
pub fn pack_bitshuffle(
    filter: &Filter,
    plain: &[u8],
    out: &mut Buffer,
    encoder: &mut Encoder,
    [sorted, room, packed]: &mut [Buffer; 3],
) -> Result<usize> {
    let size = filter.param(2)?.max(1);
    let option = |i: usize| filter.params.get(i).copied().unwrap_or(0);
    let (codec, level) = (option(4), option(5) as i32);
    let block = if option(3) == 0 { usual_block(size) } else { option(3) as usize * size };
    let (whole, rest) = plain.split_at(plain.len() / (8 * size) * (8 * size));
    if codec == 0 {
        let out = out.sized(plain.len())?;
        for (plain, out) in whole.chunks(block).zip(out.chunks_mut(block)) {
            shuffle_bits_into(size, plain, &mut out[..plain.len()], room)?;
        }
        out[whole.len()..].copy_from_slice(rest);
        return Ok(plain.len());
    }
    // Here, a block can get longer.
    let more = |len: usize| 4 + len + len / 250 + 600;
    let out = out.sized(12 + whole.len().div_ceil(block) * more(block) + rest.len())?;
    out[..8].copy_from_slice(&(plain.len() as u64).to_be_bytes());
    out[8..12].copy_from_slice(&(block as u32).to_be_bytes());
    let mut to = 12;
    for plain in whole.chunks(block) {
        let sorted = sorted.sized(plain.len())?;
        shuffle_bits_into(size, plain, sorted, room)?;
        let len = match codec {
            2 => encoder.lz4_block(sorted, packed)?,
            3 => encoder.zstd(level, sorted, packed)?,
            _ => return unsupported(format!("bitshuffle with the codec {codec} is not known")),
        };
        put(out, &mut to, &packed.bytes()[..len]);
    }
    out[to..to + rest.len()].copy_from_slice(rest);
    Ok(to + rest.len())
}

fn next<'a>(bytes: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    match bytes.split_at_checked(n) {
        Some((next, rest)) => {
            *bytes = rest;
            Ok(next)
        }
        None => damaged("a chunk ends too early"),
    }
}
