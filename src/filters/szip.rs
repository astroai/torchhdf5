//! The filter szip.

use bolide_codecs::bits::Writer;
use bolide_codecs::{Buffer, Szip, shuffle};

use super::Filter;
use crate::datatype::{Class, Datatype, Float, Order};
use crate::error::{Result, argument, damaged};

const ENTROPY: u32 = 4;
const LOW_BYTE_FIRST: u32 = 8;
const HIGH_BYTE_FIRST: u32 = 16;
const DIFFERENCES: u32 = 32;
/// What the HDF5 library adds for every dataset: one more way to write a block, and no header of its own.
const ALWAYS: u32 = 1 + 128;

/// A run of blocks that are 0 ends with a segment of so many blocks, and with a line.
const SEGMENT: usize = 64;
/// So many bits are put together before they are written.
const AT_ONCE: u32 = 56;

/// The numbers of a filter for new elements. A program gives what is packed, which is 4 for the numbers themselves and 32 for
/// their differences, and how many numbers are in a block.
pub fn options(options: &[u32], datatype: &Datatype, chunk: &[u64]) -> Result<Vec<u32>> {
    let option = |i: usize, usual: u32| options.get(i).copied().unwrap_or(usual);
    let (way, block) = (option(0, DIFFERENCES) & (ENTROPY | DIFFERENCES), u64::from(option(1, 8)));
    if way != ENTROPY && way != DIFFERENCES {
        return argument("szip packs either numbers (\"ec\", 4) or their differences (\"nn\", 32)");
    }
    if block == 0 || block > 32 || block % 2 == 1 {
        return argument(format!("a block of szip has an even count of numbers up to 32, and not {block}"));
    }
    let mut base = datatype;
    while let Class::Array { base: inner, .. } | Class::Enum { base: inner, .. } = &base.class {
        base = inner;
    }
    let (order, bits) = match &base.class {
        Class::Integer { order, bits, .. } | Class::Bits { order, bits } if bits.at == 0 => (*order, bits.count),
        Class::Integer { order, .. } | Class::Bits { order, .. } | Class::Float(Float { order, .. }) => {
            (*order, 8 * base.size as u32)
        }
        _ => return argument("szip only packs numbers"),
    };
    let bits = match bits {
        ..=24 => bits,
        25..=32 => 32,
        33..=64 => 64,
        _ => return argument(format!("szip packs numbers of up to 64 bits, and not of {bits}")),
    };
    let order = match order {
        Order::Little => LOW_BYTE_FIRST,
        Order::Big => HIGH_BYTE_FIRST,
        Order::Vax => return argument("szip does not know the order of bytes of a VAX"),
    };
    // A line is a row of the chunk, or all of the chunk if the rows are short.
    let (row, all) = (chunk.last().copied().unwrap_or(1), chunk.iter().product());
    let line = if row >= block { row.min(4096) } else { all };
    if all < block {
        return argument(format!("a chunk of {all} numbers is less than a block of szip, which has {block}"));
    }
    Ok(vec![way | order | ALWAYS, block as u32, bits, line.min(128 * block) as u32])
}

fn szip(filter: &Filter) -> Result<Szip> {
    let options = filter.param(0)? as u32;
    Ok(Szip {
        bits: filter.param(2)?,
        block: filter.param(1)?,
        line: filter.param(3)?,
        has_differences: options & DIFFERENCES != 0,
        is_big: options & HIGH_BYTE_FIRST != 0,
    })
}

pub fn undo(filter: &Filter, packed: &[u8], out: &mut [u8]) -> Result<usize> {
    let szip = szip(filter)?;
    // The filter puts the length of the chunk in front.
    let Some((len, packed)) = packed.split_first_chunk() else { return damaged("a chunk is too short") };
    let len = u32::from_le_bytes(*len) as usize;
    let Some(out) = out.get_mut(..len) else { return damaged("a chunk is longer than it should be") };
    szip.unpack(packed, out)
}

/// Packs a chunk. `sorted` is memory for its bytes in another order.
pub fn apply(filter: &Filter, plain: &[u8], out: &mut Buffer, sorted: &mut Buffer) -> Result<usize> {
    let szip = szip(filter)?;
    let Szip { bits, block, line, .. } = szip;
    if !(1..=24).contains(&bits) && bits != 32 && bits != 64
        || block == 0
        || block > 256
        || block % 2 == 1
        || line == 0
        || line > 4096 * block
    {
        return damaged("szip has impossible parameters");
    }
    let is_sorted = bits > 24;
    let (bits, size) = if is_sorted { (8, 1) } else { (bits as u32, bits.div_ceil(8).next_power_of_two()) };
    if !plain.len().is_multiple_of(if is_sorted { szip.bits / 8 } else { size }) {
        return damaged("szip has a part of a number");
    }
    let plain = if is_sorted {
        let sorted = sorted.sized(plain.len())?;
        shuffle(szip.bits / 8, plain, sorted);
        sorted
    } else {
        plain
    };
    let count = plain.len() / size;
    // At worst, a block is as it was behind the number of its way, or it is the only one of a run.
    let most = (count.div_ceil(line) * line.div_ceil(block)) * (block * bits as usize + 16) / 8;
    let bytes = out.sized(4 + most + Writer::SPARE)?;
    bytes[..4].copy_from_slice(&(plain.len() as u32).to_le_bytes());
    let mut pen = Pen { writer: Writer::new(&mut bytes[4..]), bits: 0 };
    let mut numbers = vec![0; line.next_multiple_of(block)];
    for plain in plain.chunks(line * size) {
        let count = plain.len() / size;
        read(plain, size, szip.is_big, &mut numbers[..count]);
        let numbers = &mut numbers[..count.next_multiple_of(block)];
        let last = if szip.has_differences { numbers[count - 1] } else { 0 };
        numbers[count..].fill(last);
        if szip.has_differences {
            subtract(numbers, bits);
        }
        pen.line(numbers, block, bits, szip.has_differences);
    }
    let len = 4 + pen.bits.div_ceil(8);
    pen.writer.finish();
    Ok(len)
}

/// Numbers of 1, 2 or 4 bytes.
fn read(bytes: &[u8], size: usize, is_big: bool, out: &mut [u32]) {
    match (size, is_big) {
        (1, _) => out.iter_mut().zip(bytes).for_each(|(out, &byte)| *out = byte.into()),
        (2, false) => read_as(bytes, out, |bytes| u16::from_le_bytes(bytes).into()),
        (2, true) => read_as(bytes, out, |bytes| u16::from_be_bytes(bytes).into()),
        (_, false) => read_as(bytes, out, u32::from_le_bytes),
        (_, true) => read_as(bytes, out, u32::from_be_bytes),
    }
}

fn read_as<const SIZE: usize>(bytes: &[u8], out: &mut [u32], number: impl Fn([u8; SIZE]) -> u32) {
    out.iter_mut().zip(bytes.as_chunks().0).for_each(|(out, bytes)| *out = number(*bytes));
}

/// Puts the distance to the number before in the place of each number but the first one. Small ones in both directions have
/// the sign in the lowest bit, and those that only one direction has room for follow them.
fn subtract(numbers: &mut [u32], bits: u32) {
    let most = (1 << bits) - 1;
    let mut last = numbers[0];
    for number in &mut numbers[1..] {
        let now = *number;
        let room = last.min(most - last.min(most));
        *number = if now >= last {
            let up = now - last;
            if up <= room { 2 * up } else { room + up }
        } else {
            let down = last - now;
            if down <= room { 2 * down - 1 } else { room + down }
        };
        last = now;
    }
}

/// Writes blocks, each in the way that takes the fewest bits.
struct Pen<'a> {
    writer: Writer<'a>,
    /// How many bits there are so far.
    bits: usize,
}

impl Pen<'_> {
    fn put(&mut self, number: u32, bits: u32) {
        self.put_long(number.into(), bits);
    }

    fn put_long(&mut self, number: u64, bits: u32) {
        self.writer.put(number, bits);
        self.bits += bits as usize;
    }

    /// Each number as so many zeros and a one.
    fn all_zeros(&mut self, numbers: impl Iterator<Item = u32>) {
        let (mut word, mut len) = (0, 0);
        for number in numbers {
            let more = number + 1;
            if len + more > AT_ONCE {
                self.put_long(word, len);
                (word, len) = (0, 0);
                if more > AT_ONCE {
                    self.zeros(number);
                    continue;
                }
            }
            word = word << more | 1;
            len += more;
        }
        self.put_long(word, len);
    }

    /// The lowest bits of each number.
    fn all(&mut self, numbers: &[u32], bits: u32) {
        let low = (1 << bits) - 1;
        for numbers in numbers.chunks((AT_ONCE / bits) as usize) {
            let word = numbers.iter().fold(0, |word, &number| word << bits | u64::from(number & low));
            self.put_long(word, bits * numbers.len() as u32);
        }
    }

    /// So many zeros, and a one.
    fn zeros(&mut self, mut count: u32) {
        while count >= 32 {
            self.put(0, 32);
            count -= 32;
        }
        self.put(1, count + 1);
    }

    /// The first number of a line stays as it is if the others are differences.
    fn line(&mut self, numbers: &[u32], block: usize, bits: u32, has_first: bool) {
        // How many bits say in which way a block is written.
        let choice = match bits {
            ..=8 => 3,
            9..=16 => 4,
            _ => 5,
        };
        let blocks = numbers.len() / block;
        let mut at = 0;
        // The best way for a block is mostly that of the one before.
        let mut low = 0;
        while at < blocks {
            let first = usize::from(at == 0 && has_first);
            let own = &numbers[at * block + first..(at + 1) * block];
            let start = (first == 1).then(|| numbers[0]);
            let some = own.iter().fold(0, |some, &number| some | number);
            if some == 0 {
                let end = blocks.min((at / SEGMENT + 1) * SEGMENT);
                let more = numbers[(at + 1) * block..end * block].chunks(block);
                let count = 1 + more.take_while(|block| block.iter().all(|&number| number == 0)).count();
                self.put(0, choice + 1);
                if let Some(start) = start {
                    self.put(start, bits);
                }
                self.zeros(match count as u32 {
                    // This stands for all blocks up to the end of the segment.
                    5.. if at + count == end => 4,
                    count @ 5.. => count,
                    count => count - 1,
                });
                at += count;
                continue;
            }
            let split = split(own, (1 << choice) - 3, &mut low);
            let (raw, pairs) =
                (own.len() as u64 * u64::from(bits), if some > 15 { u64::MAX } else { pairs(own, first) });
            if split < raw.min(pairs) {
                self.put(low + 1, choice);
                if let Some(start) = start {
                    self.put(start, bits);
                }
                self.all_zeros(own.iter().map(|&number| number >> low));
                if low > 0 {
                    self.all(own, low);
                }
            } else if raw <= pairs {
                self.put((1 << choice) - 1, choice);
                if let Some(start) = start {
                    self.put(start, bits);
                }
                self.all(own, bits);
            } else {
                self.put(1, choice + 1);
                if let Some(start) = start {
                    self.put(start, bits);
                }
                let (alone, own) = own.split_at(first);
                let pairs = own.as_chunks().0.iter().map(|&[one, two]| code(one, two));
                self.all_zeros(alone.iter().map(|&number| code(0, number)).chain(pairs));
            }
            at += 1;
        }
    }
}

/// How many bits a block takes if the lowest `low` bits of its numbers come as they are, and the others are counted in zeros.
/// This finds the best `low` up to `most`.
fn split(numbers: &[u32], most: u32, low: &mut u32) -> u64 {
    let bits = |low: u32| {
        // Up to 256 numbers of 24 bits.
        let zeros: u32 = numbers.iter().map(|&number| number >> low).sum();
        u64::from(zeros) + numbers.len() as u64 * u64::from(low + 1)
    };
    let mut least = bits(*low);
    // There is only one valley, so the way goes on as long as it goes down.
    for step in [1, -1] {
        while let Some(next) = low.checked_add_signed(step).filter(|&next| next <= most) {
            let more = bits(next);
            if more >= least {
                break;
            }
            (*low, least) = (next, more);
        }
    }
    least
}

/// How many bits a block takes if two numbers are written as one. That is more than any other way if they are not tiny.
fn pairs(numbers: &[u32], first: usize) -> u64 {
    let (alone, rest) = numbers.split_at(first);
    // The library reads no larger sums.
    if numbers.iter().any(|&number| number > 12) {
        return u64::MAX;
    }
    let mut bits = 1;
    for [one, two] in alone.iter().map(|&number| [0, number]).chain(rest.as_chunks().0.iter().copied()) {
        if one + two > 12 {
            return u64::MAX;
        }
        bits += u64::from(code(one, two)) + 1;
    }
    bits
}

/// The number for two small ones.
fn code(one: u32, two: u32) -> u32 {
    let sum = one + two;
    sum * (sum + 1) / 2 + two
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn everything_comes_back() {
        // Numbers that jump about, that are often the same, and that go up slowly.
        let mut random = 1u64;
        let mut next = move || {
            random = random.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (random >> 33) as u32
        };
        for case in 0..600 {
            let bits = [1, 3, 8, 9, 12, 16, 17, 24, 32, 64][case % 10];
            let size = if bits > 32 { 8 } else { (bits as usize).div_ceil(8).next_power_of_two() };
            let count = 1 + next() as usize % 3000;
            let calm = [0, 1, 3, 40, 1 << 31][next() as usize % 5];
            let mut number = 0u64;
            let mut plain = vec![];
            let options =
                [ENTROPY, DIFFERENCES][next() as usize % 2] | [LOW_BYTE_FIRST, HIGH_BYTE_FIRST][next() as usize % 2];
            for _ in 0..count {
                if calm > 0 && next() % 4 == 0 {
                    number = number.wrapping_add((next() % calm).into());
                }
                let number = number & (u64::MAX >> (64 - bits));
                if options & HIGH_BYTE_FIRST == 0 {
                    plain.extend(&number.to_le_bytes()[..size]);
                } else {
                    plain.extend(&number.to_be_bytes()[8 - size..]);
                }
            }
            let block = 2 * (1 + next() % 16);
            let line = 1 + next() % (128 * block);
            let filter = Filter::new(super::super::id::SZIP, vec![options, block, bits, line]);
            let (mut packed, mut out) = (Buffer::default(), vec![1; plain.len()]);
            let len = apply(&filter, &plain, &mut packed, &mut Buffer::default()).unwrap();
            assert_eq!(undo(&filter, &packed.bytes()[..len], &mut out).unwrap(), plain.len());
            assert_eq!(out, plain, "{:?}", filter.params);
        }
    }
}
