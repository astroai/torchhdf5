//! Filters that cut a chunk into blocks and pack each of them.

use torchhdf5_codecs::Decoder;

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
        block = (8192 / size / 8 * 8).max(128) * size;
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

fn next<'a>(bytes: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    match bytes.split_at_checked(n) {
        Some((next, rest)) => {
            *bytes = rest;
            Ok(next)
        }
        None => damaged("a chunk ends too early"),
    }
}
