//! The filter szip: the lossless code of CCSDS 121.0, with the additions of the library that HDF5 uses for it.

use super::Filter;
use super::bits::Bits;
use crate::error::{Result, damaged};

const HIGH_BYTE_FIRST: usize = 16;
const DIFFERENCES: usize = 32;
/// The number that stands for "all blocks up to the end of the segment are 0".
const REST_OF_SEGMENT: u32 = 5;

pub fn undo(filter: &Filter, packed: &[u8], out: &mut [u8]) -> Result<usize> {
    let (options, block, bits, line) = (filter.param(0)?, filter.param(1)?, filter.param(2)?, filter.param(3)?);
    let Some((len, data)) = packed.split_first_chunk::<4>() else { return damaged("a chunk is too short") };
    let len = u32::from_le_bytes(*len) as usize;
    let is_possible = (1..=32).contains(&bits) || bits == 64;
    if !is_possible
        || block == 0
        || block > 256
        || block % 2 == 1
        || line == 0
        || line > 4096 * block
        || len > out.len()
    {
        return damaged("szip has impossible parameters");
    }
    // Numbers of 32 and 64 bits are packed as bytes: first all first bytes, then all second bytes, and so on.
    let planes = if bits == 32 || bits == 64 { bits / 8 } else { 1 };
    let bits = if planes > 1 { 8 } else { bits as u32 };
    let code = Code { bits, block, line, has_differences: options & DIFFERENCES != 0 };
    let size = if bits > 16 {
        4
    } else if bits > 8 {
        2
    } else {
        1
    };
    if planes > 1 {
        let mut sorted = vec![0; len];
        code.undo::<1>(data, &mut sorted, false)?;
        return torchhdf5_codecs::unshuffle(planes, &sorted, &mut out[..len]);
    }
    let (out, is_big) = (&mut out[..len], options & HIGH_BYTE_FIRST != 0);
    match size {
        1 => code.undo::<1>(data, out, is_big)?,
        2 => code.undo::<2>(data, out, is_big)?,
        _ => code.undo::<4>(data, out, is_big)?,
    }
    Ok(len)
}

struct Code {
    bits: u32,
    /// How many numbers share one way to write them.
    block: usize,
    /// How many numbers belong together. The code continues to the end of the last block of a line.
    line: usize,
    has_differences: bool,
}

impl Code {
    fn undo<const SIZE: usize>(&self, data: &[u8], out: &mut [u8], is_big: bool) -> Result<()> {
        if !out.len().is_multiple_of(SIZE) {
            return damaged("szip has a part of a number");
        }
        let mut input = Bits::new(data);
        let blocks = self.line.div_ceil(self.block);
        let mut segment = vec![0; blocks * self.block];
        for out in out.chunks_mut(self.line * SIZE) {
            let needed = out.len().div_ceil(SIZE).div_ceil(self.block);
            self.segment(&mut input, &mut segment, blocks, needed)?;
            if self.has_differences {
                self.add_up(&mut segment);
            }
            for (out, number) in out.as_chunks_mut::<SIZE>().0.iter_mut().zip(&segment) {
                if is_big {
                    out.copy_from_slice(&number.to_be_bytes()[4 - SIZE..]);
                } else {
                    out.copy_from_slice(&number.to_le_bytes()[..SIZE]);
                }
            }
            input.check()?;
        }
        Ok(())
    }

    /// Reads the first `needed` blocks of a segment, and leaves zeros in the others.
    fn segment(&self, input: &mut Bits<'_>, out: &mut [u32], blocks: usize, needed: usize) -> Result<()> {
        let choice = if self.bits > 16 {
            5
        } else if self.bits > 8 {
            4
        } else {
            3
        };
        let last = (1 << choice) - 1;
        let mut at = 0;
        while at < needed {
            let first = usize::from(at == 0 && self.has_differences);
            let numbers = &mut out[at * self.block..(at + 1) * self.block];
            let id = input.get(choice) as u32;
            if id == last {
                numbers.iter_mut().for_each(|number| *number = input.get(self.bits) as u32);
                at += 1;
                continue;
            }
            let is_pairs = id == 0 && input.get(1) == 1;
            if first == 1 {
                numbers[0] = input.get(self.bits) as u32;
            }
            if id > 0 {
                let low = id - 1;
                for number in &mut numbers[first..] {
                    *number = input.zeros().checked_shl(low).unwrap_or(0);
                }
                for number in &mut numbers[first..] {
                    *number = number.wrapping_add(input.get(low) as u32);
                }
            } else if is_pairs {
                let mut i = first;
                while i < self.block {
                    let (one, two) = pair(input.zeros())?;
                    if i % 2 == 0 {
                        numbers[i] = one;
                        i += 1;
                    }
                    numbers[i] = two;
                    i += 1;
                }
            } else {
                let count = match input.zeros().saturating_add(1) {
                    REST_OF_SEGMENT => (blocks - at).min(64 - at % 64),
                    count if count > REST_OF_SEGMENT => count as usize - 1,
                    count => count as usize,
                };
                if count > blocks - at {
                    return damaged("szip has more numbers than fit into a line");
                }
                out[at * self.block + first..(at + count) * self.block].fill(0);
                at += count;
                continue;
            }
            at += 1;
        }
        out[at * self.block..].fill(0);
        Ok(())
    }

    /// Numbers were written as the distance to the one before, with the sign in the lowest bit, and folded where one
    /// of the directions has no room left.
    fn add_up(&self, numbers: &mut [u32]) {
        let most = if self.bits == 32 { u32::MAX } else { (1 << self.bits) - 1 };
        let mut last = numbers[0];
        for number in &mut numbers[1..] {
            let distance = *number;
            let half = distance / 2 + distance % 2;
            let folded = if last > most / 2 { most } else { 0 };
            last = if half <= folded ^ last {
                last.wrapping_add(distance >> 1 ^ (distance & 1).wrapping_neg())
            } else {
                folded ^ distance
            };
            *number = last;
        }
    }
}

/// Two small numbers that were written as one.
fn pair(code: u32) -> Result<(u32, u32)> {
    let mut start = 0;
    for sum in 0..13 {
        if code <= start + sum {
            return Ok((sum - (code - start), code - start));
        }
        start += sum + 1;
    }
    damaged("szip has an impossible pair of numbers")
}
