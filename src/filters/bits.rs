//! Numbers of any number of bits, one after the other, and the filter nbit, which writes them.

use crate::error::{Result, damaged};

/// Reads numbers whose highest bit comes first.
pub struct Bits<'a> {
    data: &'a [u8],
    /// The next bits, from the highest one on. Behind the first `ready` there are zeros, or bits that come again with
    /// the next word.
    next: u64,
    ready: u32,
    /// How many bits behind the end were asked for.
    missing: u64,
}

impl<'a> Bits<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, next: 0, ready: 0, missing: 0 }
    }

    /// After this, at least 57 bits are ready. Behind the end of the data, they are 0.
    #[inline(always)]
    fn fill(&mut self) {
        if let Some((word, _)) = self.data.split_first_chunk::<8>() {
            self.next |= u64::from_be_bytes(*word) >> self.ready;
            let bytes = (63 - self.ready) / 8;
            self.data = &self.data[bytes as usize..];
            self.ready += 8 * bytes;
        } else {
            while self.ready <= 56 {
                match self.data.split_first() {
                    Some((&byte, rest)) => {
                        self.next |= u64::from(byte) << (56 - self.ready);
                        self.data = rest;
                    }
                    None => self.missing += 8,
                }
                self.ready += 8;
            }
        }
    }

    /// The next number, of up to 64 bits.
    #[inline(always)]
    pub fn get(&mut self, bits: u32) -> u64 {
        if bits > 56 {
            let high = self.get(bits - 32);
            return high << 32 | self.get(32);
        }
        if bits == 0 {
            return 0;
        }
        if self.ready < bits {
            self.fill();
        }
        let number = self.next >> (64 - bits);
        self.next <<= bits;
        self.ready -= bits;
        number
    }

    /// How many zeros come before the next one, which is skipped as well. Without an end, there are too many.
    #[inline(always)]
    pub fn zeros(&mut self) -> u32 {
        let mut zeros = 0;
        loop {
            let here = self.next.leading_zeros();
            if here < self.ready {
                self.next = self.next << here << 1;
                self.ready -= here + 1;
                return zeros + here;
            }
            zeros += self.ready;
            (self.next, self.ready) = (0, 0);
            if self.data.is_empty() {
                self.missing += 1 << 32;
                return zeros;
            }
            self.fill();
        }
    }

    /// Whether everything that was asked for was there.
    pub fn check(&self) -> Result<()> {
        if self.missing > u64::from(self.ready) {
            return damaged("a chunk ends too early");
        }
        Ok(())
    }
}

/// Writes numbers whose highest bit comes first.
pub struct Writer<'a> {
    out: &'a mut [u8],
    at: usize,
    /// The bits that wait, from the highest one on. There are fewer than 8 between two numbers.
    next: u64,
    waiting: u32,
}

impl<'a> Writer<'a> {
    /// There has to be room for so many bytes more than there are bits for.
    pub const SPARE: usize = 8;

    pub fn new(out: &'a mut [u8]) -> Self {
        Self { out, at: 0, next: 0, waiting: 0 }
    }

    /// Writes the lowest bits of a number, of which there are up to 64. The others have to be zero.
    #[inline(always)]
    pub fn put(&mut self, number: u64, bits: u32) {
        if bits > 56 {
            self.put(number >> 32, bits - 32);
            return self.put(number & u64::from(u32::MAX), 32);
        }
        if bits == 0 {
            return;
        }
        self.next |= number << (64 - self.waiting - bits);
        self.waiting += bits;
        self.out[self.at..self.at + 8].copy_from_slice(&self.next.to_be_bytes());
        let bytes = self.waiting / 8;
        self.at += bytes as usize;
        self.next <<= 8 * bytes;
        self.waiting %= 8;
    }

    /// Writes the last bits, and zeros behind them.
    pub fn finish(self) {
        self.out[self.at..].fill(0);
        self.out[self.at] = (self.next >> 56) as u8;
    }
}

/// A number, or some bytes, inside of an element.
enum Part {
    Number { at: usize, size: usize, is_big: bool, bits: u32, shift: u32 },
    Bytes { at: usize, size: usize },
}

/// The filter nbit leaves out the bits of a type that have no meaning.
pub fn undo_nbit(params: &[u32], packed: &[u8], out: &mut [u8]) -> Result<usize> {
    let [_, is_plain, count, class, rest @ ..] = params else { return damaged("nbit has too few parameters") };
    if *is_plain != 0 {
        let n = packed.len().min(out.len());
        out[..n].copy_from_slice(&packed[..n]);
        return Ok(n);
    }
    let mut parts = vec![];
    let size = rest.first().copied().unwrap_or(0) as usize;
    describe(*class, &mut Params(rest), 0, size, &mut parts, 0)?;
    let count = *count as usize;
    let Some(all) = size.checked_mul(count).filter(|&all| size > 0 && all <= out.len()) else {
        return damaged("nbit describes a chunk of another size");
    };
    out[..all].fill(0);
    let mut input = Bits::new(packed);
    for element in out[..all].chunks_exact_mut(size) {
        for part in &parts {
            match *part {
                Part::Number { at, size, is_big, bits, shift } => {
                    let number = input.get(bits) << shift;
                    let out = &mut element[at..at + size];
                    if is_big {
                        out.copy_from_slice(&number.to_be_bytes()[8 - size..]);
                    } else {
                        out.copy_from_slice(&number.to_le_bytes()[..size]);
                    }
                }
                Part::Bytes { at, size } => {
                    element[at..at + size].iter_mut().for_each(|byte| *byte = input.get(8) as u8);
                }
            }
        }
    }
    input.check()?;
    Ok(all)
}

struct Params<'a>(&'a [u32]);

impl Params<'_> {
    fn next(&mut self) -> Result<usize> {
        match self.0.split_first() {
            Some((&first, rest)) => {
                self.0 = rest;
                Ok(first as usize)
            }
            None => damaged("nbit has too few parameters"),
        }
    }
}

/// Makes a list of the parts of a type, which starts at `at` in an element and may have `room` bytes.
fn describe(
    class: u32,
    params: &mut Params<'_>,
    at: usize,
    room: usize,
    parts: &mut Vec<Part>,
    depth: usize,
) -> Result<()> {
    let size = params.next()?;
    if size == 0 || size > room || depth > 16 || parts.len() > 1 << 16 {
        return damaged("nbit describes an impossible type");
    }
    match class {
        1 => {
            let (is_big, bits, shift) = (params.next()? == 1, params.next()? as u32, params.next()? as u32);
            if size > 8 || bits.saturating_add(shift) > 8 * size as u32 || bits == 0 {
                return damaged("nbit describes an impossible number");
            }
            parts.push(Part::Number { at, size, is_big, bits, shift });
        }
        2 => {
            let class = params.next()? as u32;
            if class == 4 {
                params.next()?;
                parts.push(Part::Bytes { at, size });
                return Ok(());
            }
            let element = params.0.first().map_or(0, |&element| element as usize);
            if element == 0 {
                return damaged("nbit describes an impossible type");
            }
            let start = params.0;
            for i in 0..size / element {
                params.0 = start;
                describe(class, params, at + i * element, element, parts, depth + 1)?;
            }
        }
        3 => {
            for _ in 0..params.next()? {
                let (offset, class) = (params.next()?, params.next()? as u32);
                if offset >= size {
                    return damaged("nbit describes an impossible type");
                }
                describe(class, params, at + offset, size - offset, parts, depth + 1)?;
            }
        }
        4 => parts.push(Part::Bytes { at, size }),
        _ => return damaged("nbit describes an unknown type"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_come_highest_first() {
        let data: Vec<u8> = (1..=40).collect();
        let mut bits = Bits::new(&data);
        assert_eq!((bits.get(8), bits.get(4), bits.get(12)), (1, 0, 0x203));
        assert_eq!(bits.get(64), 0x0405060708090a0b);
        assert_eq!((bits.zeros(), bits.get(3)), (4, 4));
        for byte in 13..=40 {
            assert_eq!(bits.get(8), byte);
        }
        bits.check().unwrap();
        bits.get(1);
        assert!(bits.check().is_err());
    }

    #[test]
    fn what_is_written_is_read() {
        for bits in 1..=64 {
            let numbers: Vec<u64> = (1..100u64).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - bits)).collect();
            let mut out = vec![0xff; (99 * bits as usize).div_ceil(8) + Writer::SPARE];
            let mut writer = Writer::new(&mut out);
            numbers.iter().for_each(|&number| writer.put(number, bits));
            writer.finish();
            let mut read = Bits::new(&out);
            assert!(numbers.iter().all(|&number| read.get(bits) == number), "{bits} bits");
        }
    }

    #[test]
    fn long_rows_of_zeros_are_counted() {
        let mut data = vec![0; 20];
        data.push(0b0010_0001);
        let mut bits = Bits::new(&data);
        assert_eq!((bits.zeros(), bits.zeros()), (162, 4));
        bits.check().unwrap();
        bits.zeros();
        assert!(bits.check().is_err());
    }
}
