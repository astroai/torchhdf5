//! The formats of Blosc 1 and Blosc 2: blocks that are shuffled and then packed with a codec, several streams each.

use crate::{Decoder, Result, damaged, lz, shuffle, unsupported};

const SHUFFLED: u8 = 1;
const IS_COPY: u8 = 2;
const BITS_SHUFFLED: u8 = 4;
const IS_ONE_STREAM: u8 = 16;
/// Blosc 1 splits a block only if each of its streams has so many bytes.
const LEAST_STREAM: usize = 128;

/// Takes the first bytes away.
fn next<'a>(bytes: &mut &'a [u8], n: usize) -> Result<&'a [u8]> {
    match bytes.split_at_checked(n) {
        Some((next, rest)) => {
            *bytes = rest;
            Ok(next)
        }
        None => damaged("a chunk ends too early"),
    }
}

fn u32(bytes: &mut &[u8]) -> Result<u32> {
    let next = next(bytes, 4)?;
    Ok(u32::from_le_bytes([next[0], next[1], next[2], next[3]]))
}

/// What the head of a chunk says.
struct Head {
    is_new: bool,
    version: u8,
    flags: u8,
    size: usize,
    block: usize,
    /// Blosc 2 has a list of filters, and one number for each.
    filters: [(u8, u8); 6],
    len: usize,
}

impl Decoder {
    /// One chunk of Blosc 1 or 2, which says itself which codec and which filters it needs.
    pub fn blosc(&mut self, packed: &[u8], out: &mut [u8]) -> Result<usize> {
        undo(packed, out, self)
    }

    /// A chunk, or a whole file of Blosc 2 with one chunk in it.
    pub fn blosc_file(&mut self, packed: &[u8], out: &mut [u8]) -> Result<usize> {
        undo_file(packed, out, self)
    }
}

fn undo(packed: &[u8], out: &mut [u8], decoder: &mut Decoder) -> Result<usize> {
    let mut rest = packed;
    let head = next(&mut rest, 4)?;
    let (version, flags, size) = (head[0], head[2], usize::from(head[3]));
    let (all, block, len) = (u32(&mut rest)? as usize, u32(&mut rest)? as usize, u32(&mut rest)? as usize);
    let is_new = flags & (SHUFFLED | BITS_SHUFFLED) == SHUFFLED | BITS_SHUFFLED;
    if all > out.len() || len > packed.len() || size == 0 || block > all && all > 0 && !is_new {
        return damaged("blosc has impossible sizes");
    }
    let out = &mut out[..all];
    let mut head = Head { is_new, version, flags, size, block, filters: [(0, 0); 6], len: 16 };
    if is_new {
        let more = next(&mut rest, 16)?;
        head.len = 32;
        head.filters = std::array::from_fn(|i| (more[i], more[8 + i]));
        let (is_varied, more) = (more[14] & 1 != 0, more[15]);
        match more >> 4 & 7 {
            0 => {}
            1 | 4 => {
                out.fill(0);
                return Ok(all);
            }
            2 => {
                match size {
                    4 => out.as_chunks_mut().0.fill(f32::NAN.to_le_bytes()),
                    8 => out.as_chunks_mut().0.fill(f64::NAN.to_le_bytes()),
                    _ => return damaged("blosc has NaN of an impossible size"),
                }
                return Ok(all);
            }
            3 => {
                let value = next(&mut rest, size)?;
                out.chunks_mut(size).for_each(|out| out.copy_from_slice(&value[..out.len()]));
                return Ok(all);
            }
            _ => return unsupported("this chunk of blosc2 has a kind of values that is not known"),
        }
        if is_varied || more & 1 != 0 {
            return unsupported(
                "chunks of blosc2 with dictionaries or with blocks of several sizes cannot be read yet",
            );
        }
    }
    if all == 0 {
        return Ok(0);
    }
    if flags & IS_COPY != 0 {
        let Some(bytes) = packed.get(head.len..head.len + all) else { return damaged("a chunk ends too early") };
        out.copy_from_slice(bytes);
        return Ok(all);
    }
    if block == 0 {
        return damaged("blosc has impossible sizes");
    }
    let Some(mut starts) = packed[..len].get(head.len..) else { return damaged("a chunk ends too early") };
    let mut buffers = [std::mem::take(&mut decoder.sorted), std::mem::take(&mut decoder.room)];
    for out in out.chunks_mut(block) {
        let start = u32(&mut starts)? as usize;
        let Some(streams) = packed[..len].get(start..) else { return damaged("a block of blosc is not there") };
        head.undo_block(streams, out, &mut buffers, decoder)?;
    }
    [decoder.sorted, decoder.room] = buffers;
    Ok(all)
}

impl Head {
    fn undo_block(
        &self,
        packed: &[u8],
        out: &mut [u8],
        buffers: &mut [Vec<u8>; 2],
        decoder: &mut Decoder,
    ) -> Result<()> {
        let is_last = out.len() < self.block;
        let can_split = self.is_new || self.size <= 16 && self.block / self.size >= LEAST_STREAM;
        let streams = if self.flags & IS_ONE_STREAM == 0 && can_split && !is_last { self.size } else { 1 };
        if !out.len().is_multiple_of(streams) {
            return damaged("a block of blosc cannot be split");
        }
        let [sorted, room] = buffers;
        sorted.resize(out.len(), 0);
        let mut packed = packed;
        for stream in sorted.chunks_exact_mut(out.len() / streams) {
            let len = u32(&mut packed)? as i32;
            if self.is_new && len == 0 {
                stream.fill(0);
                continue;
            }
            if self.is_new && len < 0 {
                if next(&mut packed, 1)?[0] & 1 == 0 || len < -255 {
                    return damaged("a stream of blosc has an impossible length");
                }
                stream.fill(-len as u8);
                continue;
            }
            let bytes = next(&mut packed, usize::try_from(len).unwrap_or(usize::MAX))?;
            if bytes.len() == stream.len() {
                stream.copy_from_slice(bytes);
                continue;
            }
            let n = match self.flags >> 5 {
                0 => blosclz(bytes, stream)?,
                1 => lz::lz4(bytes, stream)?,
                3 => decoder.zlib(bytes, stream)?,
                4 => decoder.zstd(bytes, stream)?,
                2 => return unsupported("blosc with the codec snappy cannot be read yet"),
                _ => return unsupported("blosc with a codec of somebody else cannot be read"),
            };
            if n != stream.len() {
                return damaged("a stream of blosc has another size");
            }
        }
        self.undo_filters(sorted, out, room)
    }

    fn undo_filters(&self, sorted: &mut [u8], out: &mut [u8], room: &mut Vec<u8>) -> Result<()> {
        let mut filters = self.filters;
        if !self.is_new {
            let shuffles = self.flags & SHUFFLED != 0 && self.size > 1;
            filters = [(0, 0); 6];
            filters[0].0 = if shuffles { 1 } else { self.flags >> 2 & 1 << 1 };
            if !shuffles && self.flags & BITS_SHUFFLED != 0 && out.len() >= self.size {
                filters[0].0 = 2;
            }
        }
        for (filter, param) in filters.into_iter().rev() {
            match filter {
                // Filter 4 has made the numbers less precise, which cannot be undone.
                0 | 4 => continue,
                1 => {
                    let size = if param == 0 { self.size } else { param.into() };
                    shuffle::unshuffle(size, sorted, out)?;
                }
                // Until version 2 of the format, nothing was sorted if the numbers were no multiple of 8.
                2 if self.version <= 2 && !(out.len() / self.size).is_multiple_of(8) => continue,
                2 => {
                    shuffle::bits(self.size, sorted, out, room)?;
                }
                _ => return unsupported(format!("the filter {filter} of blosc2 cannot be undone yet")),
            }
            sorted.copy_from_slice(out);
        }
        out.copy_from_slice(sorted);
        Ok(())
    }
}

/// The codec that blosc brings along.
fn blosclz(packed: &[u8], out: &mut [u8]) -> Result<usize> {
    fn undo(packed: &[u8], out: &mut [u8]) -> Option<usize> {
        let (mut from, mut to) = (1, 0);
        let mut head = usize::from(*packed.first()?) & 31;
        loop {
            if head < 32 {
                let n = head + 1;
                out.get_mut(to..to + n)?.copy_from_slice(packed.get(from..from + n)?);
                from += n;
                to += n;
            } else {
                let mut next = || {
                    from += 1;
                    packed.get(from - 1).map(|&byte| usize::from(byte))
                };
                let (mut n, high) = ((head >> 5) + 2, (head & 31) << 8);
                if head >> 5 == 7 {
                    loop {
                        let more = next()?;
                        n += more;
                        if more != 255 {
                            break;
                        }
                    }
                }
                let low = next()?;
                let mut distance = high + low + 1;
                if low == 255 && high == 31 << 8 {
                    distance = (next()? << 8) + next()? + 8192;
                }
                to = lz::repeat(out, to, distance, n)?;
            }
            match packed.get(from) {
                Some(&byte) => head = byte.into(),
                None => return Some(to),
            }
            from += 1;
        }
    }
    match undo(packed, out) {
        Some(n) => Ok(n),
        None => damaged("a chunk is not what blosclz writes"),
    }
}

fn undo_file(packed: &[u8], out: &mut [u8], decoder: &mut Decoder) -> Result<usize> {
    let short = || damaged("a file of blosc2 ends too early");
    if packed.get(2..10) != Some(b"b2frame\0") {
        return undo(packed, out, decoder);
    }
    // Its numbers have the highest byte first, and each has one byte in front that says how long it is.
    let number = |at: usize, len: usize| {
        let bytes = packed.get(at..at + len)?;
        Some(bytes.iter().fold(0usize, |number, &byte| number << 8 | usize::from(byte)))
    };
    let (Some(head), Some(all), Some(len)) = (number(11, 4), number(30, 8), number(39, 8)) else { return short() };
    if all > out.len() {
        return damaged("a chunk is longer than it should be");
    }
    let mut place = [0; 8];
    let index = head.checked_add(len).and_then(|at| packed.get(at..));
    let Some(index) = index else { return short() };
    if all == 0 || undo(index, &mut place, decoder)? != 8 {
        return unsupported("a chunk has a file of blosc2 with several chunks, which cannot be read yet");
    }
    if place[7] & 0x80 != 0 {
        match place[7] & 7 {
            1 | 4 => out[..all].fill(0),
            _ => return unsupported("this chunk of blosc2 has a kind of values that is not known"),
        }
        return Ok(all);
    }
    let start = usize::try_from(u64::from_le_bytes(place)).ok().and_then(|at| at.checked_add(head));
    let Some(chunk) = start.and_then(|at| packed.get(at..)) else { return short() };
    match Blocks::find(&packed[..head.min(packed.len())]) {
        Some(blocks) => {
            let mut sorted = vec![0; out.len()];
            let n = undo(chunk, &mut sorted, decoder)?;
            blocks.put(&sorted[..n], out)
        }
        None => undo(chunk, out, decoder),
    }
}

/// A chunk of an array with several axes, which blosc2 cuts into blocks that have as many axes.
struct Blocks {
    chunk: Vec<usize>,
    block: Vec<usize>,
}

impl Blocks {
    /// Looks for the description of the array in the head of a file.
    fn find(head: &[u8]) -> Option<Blocks> {
        let at = head.windows(5).position(|bytes| bytes == b"\xa4b2nd")? + 5;
        let place = u32::from_be_bytes(*head.get(at + 1..)?.first_chunk()?) as usize;
        // Behind the head of the bytes: a list with the version, the number of axes, and three lists of lengths.
        let about = head.get(place + 5..)?;
        let axes = usize::from(*about.get(2)?);
        let list = |start: usize| -> Option<Vec<usize>> {
            let lengths = about.get(start + 1..)?.get(..5 * axes)?.as_chunks().0.iter();
            Some(lengths.map(|&[_, a, b, c, d]| u32::from_be_bytes([a, b, c, d]) as usize).collect())
        };
        let chunk = 3 + 1 + 9 * axes;
        Some(Blocks { chunk: list(chunk)?, block: list(chunk + 1 + 5 * axes)? })
    }

    fn put(&self, sorted: &[u8], out: &mut [u8]) -> Result<usize> {
        let product = |lengths: &[usize]| lengths.iter().try_fold(1usize, |all, &length| all.checked_mul(length));
        let wrong = || damaged("blosc2 describes a chunk of another shape");
        let axes = self.chunk.len();
        if axes == 0 || self.block.contains(&0) {
            return wrong();
        }
        let counts: Vec<usize> =
            self.chunk.iter().zip(&self.block).map(|(chunk, block)| chunk.div_ceil(*block)).collect();
        let sizes = (product(&self.chunk), product(&self.block), product(&counts));
        let (Some(numbers @ 1..), Some(block), Some(count)) = sizes else { return wrong() };
        let size = out.len() / numbers;
        if size == 0 || size * numbers != out.len() || block.checked_mul(count * size) != Some(sorted.len()) {
            return wrong();
        }
        let row = self.block[axes - 1];
        for (i, block) in sorted.chunks_exact(block * size).enumerate() {
            for (j, row_bytes) in block.chunks_exact(row * size).enumerate() {
                // Where this row begins in the chunk, from the last axis to the first.
                let (mut i, mut j, mut step, mut at) = (i, j * row, 1, 0);
                let mut is_inside = true;
                for axis in (0..axes).rev() {
                    let place = i % counts[axis] * self.block[axis] + j % self.block[axis];
                    is_inside &= place < self.chunk[axis];
                    at += place * step;
                    step *= self.chunk[axis];
                    i /= counts[axis];
                    j /= self.block[axis];
                }
                if is_inside {
                    let n = row.min(self.chunk[axes - 1] - at % self.chunk[axes - 1]) * size;
                    out[at * size..][..n].copy_from_slice(&row_bytes[..n]);
                }
            }
        }
        Ok(out.len())
    }
}
