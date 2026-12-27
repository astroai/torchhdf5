//! The formats of Blosc 1 and Blosc 2: blocks that are shuffled and then packed with a codec, several streams each.

use std::cell::RefCell;

use bolide_base::pool;

use crate::{Buffer, Decoder, Result, damaged, lz, shuffle, unsupported};

pub const SHUFFLED: u8 = 1;
pub const IS_COPY: u8 = 2;
pub const BITS_SHUFFLED: u8 = 4;
pub const IS_ONE_STREAM: u8 = 16;
/// Blosc 1 splits a block only if each of its streams has so many bytes.
pub const LEAST_STREAM: usize = 128;
/// Smaller chunks are done before another thread is awake.
const FOR_THREADS: usize = 256 << 10;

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
        undo(packed, out, self, 1)
    }

    /// One block of a chunk of Blosc 1 that begins with `head`, for somebody who reads only some blocks of a file.
    /// `packed` starts where the block does, and may go on behind it. `out` has as many bytes as the block.
    pub fn blosc_block(&mut self, head: &[u8; 16], packed: &[u8], out: &mut [u8]) -> Result<()> {
        let (flags, block) = (head[2], u32(&mut &head[8..])? as usize);
        let is_new = flags & (SHUFFLED | BITS_SHUFFLED) == SHUFFLED | BITS_SHUFFLED;
        if is_new || flags & IS_COPY != 0 || head[3] == 0 || out.is_empty() || out.len() > block {
            return damaged("blosc has no such block");
        }
        let head = Head {
            is_new,
            version: head[0],
            flags,
            size: head[3].into(),
            block,
            filters: [(0, 0); 6],
            len: head.len(),
        };
        head.undo_block(packed, out, None, self)
    }

    /// A chunk, or a whole file of Blosc 2 with one chunk in it.
    pub fn blosc_file(&mut self, packed: &[u8], out: &mut [u8], threads: usize) -> Result<usize> {
        undo_file(packed, out, self, threads)
    }
}

fn undo(packed: &[u8], out: &mut [u8], decoder: &mut Decoder, threads: usize) -> Result<usize> {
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
    let has_differences = head.filters.iter().any(|filter| filter.0 == 3);
    let mut blocks = vec![];
    let mut first = None;
    for (i, out) in out.chunks_mut(block).enumerate() {
        let start = u32(&mut starts)? as usize;
        let Some(streams) = packed[..len].get(start..) else { return damaged("a block of blosc is not there") };
        if i == 0 && has_differences {
            // The others say how they differ from this one.
            head.undo_block(streams, out, None, decoder)?;
            first = Some(&*out);
        } else {
            blocks.push((streams, out));
        }
    }
    let threads = if all < FOR_THREADS { 1 } else { threads };
    if threads <= 1 {
        blocks.into_iter().try_for_each(|(streams, out)| head.undo_block(streams, out, first, decoder))?;
        return Ok(all);
    }
    thread_local!(static OWN: RefCell<Decoder> = RefCell::default());
    pool::run_each(blocks, threads, |(streams, out)| {
        OWN.with_borrow_mut(|decoder| head.undo_block(streams, out, first, decoder))
    })?;
    Ok(all)
}

impl Head {
    /// `first` is the first block of the chunk, if the others only say how they differ from it.
    fn undo_block(&self, packed: &[u8], out: &mut [u8], first: Option<&[u8]>, decoder: &mut Decoder) -> Result<()> {
        let mut buffers = [std::mem::take(&mut decoder.sorted), std::mem::take(&mut decoder.room)];
        let done = self.undo_with(packed, out, first, &mut buffers, decoder);
        [decoder.sorted, decoder.room] = buffers;
        done
    }

    fn undo_with(
        &self,
        packed: &[u8],
        out: &mut [u8],
        first: Option<&[u8]>,
        [sorted, room]: &mut [Buffer; 2],
        decoder: &mut Decoder,
    ) -> Result<()> {
        let is_last = out.len() < self.block;
        let can_split = self.is_new || self.size <= 16 && self.block / self.size >= LEAST_STREAM;
        let streams = if self.flags & IS_ONE_STREAM == 0 && can_split && !is_last { self.size } else { 1 };
        if !out.len().is_multiple_of(streams) {
            return damaged("a block of blosc cannot be split");
        }
        let filters = self.filters_of(out.len())?;
        // Each filter that sorts takes the bytes from one place to the other, and the last one has to end in `out`.
        let mut is_out =
            filters.iter().filter(|filter| matches!(filter, Filter::Bytes(_) | Filter::Bits)).count() % 2 == 0;
        let sorted = sorted.sized(out.len())?;
        let target = if is_out { &mut *out } else { &mut sorted[..] };
        let mut packed = packed;
        let part = target.len() / streams;
        for stream in target.chunks_exact_mut(part) {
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
                2 => match snap::raw::Decoder::new().decompress(bytes, stream) {
                    Ok(len) => len,
                    Err(_) => return damaged("a chunk is not what snappy writes"),
                },
                _ => return unsupported("blosc with a codec of somebody else cannot be read"),
            };
            if n != stream.len() {
                return damaged("a stream of blosc has another size");
            }
        }
        for filter in filters {
            let (from, to) = if is_out { (&mut *out, &mut sorted[..]) } else { (&mut sorted[..], &mut *out) };
            match filter {
                Filter::Bytes(size) => shuffle::unshuffle(size, from, to)?,
                Filter::Bits => shuffle::bits(self.size, from, to, room)?,
                Filter::Differences => {
                    self.undo_differences(from, first);
                    continue;
                }
            };
            is_out = !is_out;
        }
        Ok(())
    }

    /// What has to be undone for a block of this length, one after the other.
    fn filters_of(&self, len: usize) -> Result<Vec<Filter>> {
        let has_bits = |rest: usize| self.size > 0 && len / self.size >= 1 && rest == 0;
        // Until version 2 of the format, bits were not sorted if the numbers were no multiple of 8.
        let rest = if self.version <= 2 { len / self.size % 8 } else { 0 };
        if !self.is_new {
            return Ok(if self.flags & SHUFFLED != 0 && self.size > 1 {
                vec![Filter::Bytes(self.size)]
            } else if self.flags & BITS_SHUFFLED != 0 && has_bits(rest) {
                vec![Filter::Bits]
            } else {
                vec![]
            });
        }
        let mut filters = vec![];
        for &(filter, param) in self.filters.iter().rev() {
            match filter {
                // Filter 4 has made the numbers less precise, which cannot be undone.
                0 | 4 => {}
                1 => filters.push(Filter::Bytes(if param == 0 { self.size } else { param.into() })),
                2 if rest == 0 => filters.push(Filter::Bits),
                2 => {}
                3 => filters.push(Filter::Differences),
                _ => return unsupported(format!("the filter {filter} of blosc2 cannot be undone yet")),
            }
        }
        Ok(filters)
    }

    /// The numbers of the first block say how they differ from the number before, and those of the others, how they
    /// differ from the same number in the first block.
    fn undo_differences(&self, block: &mut [u8], first: Option<&[u8]>) {
        let size = match self.size {
            size @ (1 | 2 | 4) => size,
            size if size % 8 == 0 => 8,
            _ => 1,
        };
        let len = block.len() / size * size;
        match first {
            Some(first) => block[..len].iter_mut().zip(first).for_each(|(byte, other)| *byte ^= other),
            None => (size..len).for_each(|i| block[i] ^= block[i - size]),
        }
    }
}

enum Filter {
    Bytes(usize),
    Bits,
    Differences,
}

/// Copies the longest rows that blosclz has, of 32 bytes with one in front, for as long as they follow each other. That is
/// what becomes of numbers that nothing makes smaller. Nobody has to wait for the length of one row to find the next.
/// The answer is how many there were.
fn long_rows(packed: &[u8], out: &mut [u8]) -> usize {
    let rows = packed.as_chunks::<33>().0.iter().zip(out.as_chunks_mut::<32>().0);
    let mut count = 0;
    for ([head, row @ ..], out) in rows {
        if *head != 31 {
            break;
        }
        *out = *row;
        count += 1;
    }
    count
}

/// The codec that blosc brings along.
fn blosclz(packed: &[u8], out: &mut [u8]) -> Result<usize> {
    fn undo(packed: &[u8], out: &mut [u8]) -> Option<usize> {
        let (mut from, mut to) = (1, 0);
        let mut head = usize::from(*packed.first()?) & 31;
        loop {
            let long = if head == 31 { long_rows(&packed[from - 1..], &mut out[to..]) } else { 0 };
            if long > 0 {
                from += long * 33 - 1;
                to += long * 32;
            } else if head < 32 {
                let n = head + 1;
                // Most rows are short, and 32 bytes at once are as fast as one.
                let source = packed.get(from..).and_then(|rest| rest.first_chunk::<32>());
                if let (Some(source), Some(target)) = (source, out[to..].first_chunk_mut()) {
                    *target = *source;
                } else {
                    out.get_mut(to..to + n)?.copy_from_slice(packed.get(from..from + n)?);
                }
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

fn undo_file(packed: &[u8], out: &mut [u8], decoder: &mut Decoder, threads: usize) -> Result<usize> {
    let short = || damaged("a file of blosc2 ends too early");
    if packed.get(2..10) != Some(b"b2frame\0") {
        return undo(packed, out, decoder, threads);
    }
    // Its numbers have the highest byte first, and each has one byte in front that says how long it is.
    let number = |at: usize, len: usize| {
        let bytes = packed.get(at..at + len)?;
        Some(bytes.iter().fold(0usize, |number, &byte| number << 8 | usize::from(byte)))
    };
    let (Some(head), Some(all), Some(len)) = (number(11, 4), number(30, 8), number(39, 8)) else { return short() };
    let blocks = Blocks::find(&packed[..head.min(packed.len())]);
    let room = blocks.as_ref().map_or(Ok(out.len()), |blocks| blocks.room(out.len()))?;
    if all > room {
        return damaged("a chunk is longer than it should be");
    }
    let mut place = [0; 8];
    let index = head.checked_add(len).and_then(|at| packed.get(at..));
    let Some(index) = index else { return short() };
    if all == 0 || undo(index, &mut place, decoder, 1)? != 8 {
        return unsupported("a chunk has a file of blosc2 with several chunks, which cannot be read yet");
    }
    if place[7] & 0x80 != 0 {
        let len = out.len();
        match place[7] & 7 {
            1 | 4 => out[..all.min(len)].fill(0),
            _ => return unsupported("this chunk of blosc2 has a kind of values that is not known"),
        }
        return Ok(all.min(len));
    }
    let start = usize::try_from(u64::from_le_bytes(place)).ok().and_then(|at| at.checked_add(head));
    let Some(chunk) = start.and_then(|at| packed.get(at..)) else { return short() };
    match blocks {
        Some(blocks) => {
            let mut sorted = Buffer::default();
            let sorted = sorted.sized(room)?;
            let n = undo(chunk, sorted, decoder, threads)?;
            blocks.put(&sorted[..n], out)
        }
        None => undo(chunk, out, decoder, threads),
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

    /// How many blocks there are along each axis, and how many bytes all of them have together for a chunk with `len` bytes.
    /// The blocks at the ends of the axes are as long as the others, so that can be more.
    fn sizes(&self, len: usize) -> Option<(Vec<usize>, usize)> {
        let product = |lengths: &[usize]| lengths.iter().try_fold(1usize, |all, &length| all.checked_mul(length));
        let mut lengths = self.block.iter().zip(&self.chunk);
        if self.chunk.is_empty() || !lengths.all(|(block, chunk)| (1..=*chunk).contains(block)) {
            return None;
        }
        let counts: Vec<usize> =
            self.chunk.iter().zip(&self.block).map(|(chunk, block)| chunk.div_ceil(*block)).collect();
        let numbers = product(&self.chunk).filter(|&numbers| numbers > 0 && len.is_multiple_of(numbers))?;
        let all = product(&self.block)?.checked_mul(product(&counts)?)?.checked_mul(len / numbers)?;
        (all > 0).then_some((counts, all))
    }

    /// The bytes that the blocks need. They need less than twice as many for each axis, so a damaged file could ask for a lot.
    fn room(&self, len: usize) -> Result<usize> {
        match self.sizes(len) {
            Some((_, all)) if all <= 16 * len.max(1 << 22) => Ok(all),
            _ => damaged("blosc2 describes a chunk of another shape"),
        }
    }

    fn put(&self, sorted: &[u8], out: &mut [u8]) -> Result<usize> {
        let axes = self.chunk.len();
        let found = self.sizes(out.len()).filter(|(_, all)| *all == sorted.len());
        let Some((counts, all)) = found else { return damaged("blosc2 describes a chunk of another shape") };
        let block = self.block.iter().product::<usize>();
        let size = all / counts.iter().product::<usize>() / block;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_block_alone_is_the_same() {
        // Three blocks of shuffled numbers. What does not get shorter is there as it is.
        let (all, block, size) = (5200_usize, 2048, 4);
        let mut head = [2, 1, SHUFFLED, size as u8].to_vec();
        head.extend([all, block, 0].iter().flat_map(|n| (*n as u32).to_le_bytes()));
        let (mut starts, mut blocks) = (vec![], vec![]);
        for len in [block, block, all - 2 * block] {
            starts.push(16 + 3 * 4 + blocks.len());
            let streams = if len == block { size } else { 1 };
            for stream in 0..streams {
                blocks.extend((len as u32 / streams as u32).to_le_bytes());
                blocks.extend((0..len / streams).map(|i| (i * 7 + i / 256 + 31 * stream + len) as u8));
            }
        }
        let table = starts.iter().flat_map(|start| (*start as u32).to_le_bytes());
        let mut packed = [head, table.collect(), blocks].concat();
        let len = packed.len() as u32;
        packed[12..16].copy_from_slice(&len.to_le_bytes());

        let (mut decoder, mut right, mut out) = (Decoder::default(), vec![0; all], vec![0; all]);
        assert_eq!(decoder.blosc(&packed, &mut right).unwrap(), all);
        let mut head: [u8; 16] = packed[..16].try_into().unwrap();
        for (start, out) in starts.iter().zip(out.chunks_mut(block)) {
            decoder.blosc_block(&head, &packed[*start..], out).unwrap();
        }
        assert_eq!(out, right);

        // What is no block is an error.
        let first = &packed[starts[0]..];
        assert!(decoder.blosc_block(&head, &first[..block], &mut out[..block]).is_err());
        assert!(decoder.blosc_block(&head, first, &mut out[..block + 1]).is_err());
        assert!(decoder.blosc_block(&head, first, &mut []).is_err());
        for (at, value) in [(2, IS_COPY), (2, SHUFFLED | BITS_SHUFFLED), (3, 0)] {
            let old = std::mem::replace(&mut head[at], value);
            assert!(decoder.blosc_block(&head, first, &mut out[..block]).is_err());
            head[at] = old;
        }
    }
}
