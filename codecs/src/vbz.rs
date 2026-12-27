//! The codec for the signals of nanopore sequencers: differences, of which each takes only the bytes that it needs,
//! mostly packed with zstd after that.

use crate::{Decoder, Result, damaged, unsupported, wide};

/// How the numbers were packed.
#[derive(Clone, Copy, Debug)]
pub struct Vbz {
    /// 0 or 1. They differ only for numbers of one byte.
    pub version: u32,
    /// The bytes of a number: 1, 2 or 4.
    pub size: usize,
    /// Whether differences were written instead of the numbers.
    pub is_delta: bool,
    pub is_zstd: bool,
}

impl Decoder {
    /// Undoes a chunk of vbz, which has its length in front.
    pub fn vbz(&mut self, vbz: Vbz, packed: &[u8], out: &mut [u8]) -> Result<usize> {
        let Vbz { version, size, is_delta, is_zstd } = vbz;
        if version > 1 || !matches!(size, 1 | 2 | 4) {
            return unsupported(format!("version {version} of vbz with numbers of {size} bytes is not known"));
        }
        let Some((len, packed)) = packed.split_first_chunk() else { return damaged("vbz has no length") };
        let len = u32::from_le_bytes(*len) as usize;
        if !len.is_multiple_of(size) || len > out.len() {
            return damaged(format!("vbz has {len} bytes, which do not fit"));
        }
        let mut room = std::mem::take(&mut self.room);
        let done = (|| {
            let n = len / size;
            let packed = if is_zstd {
                let bytes = room.sized(n.div_ceil(4) + 4 * n)?;
                let filled = self.zstd(packed, bytes)?;
                &bytes[..filled]
            } else {
                packed
            };
            let Some((keys, data)) = packed.split_at_checked(n.div_ceil(4)) else { return damaged("vbz is cut off") };
            let mut used = None;
            let is_half = version == 1 && size == 1;
            wide::run(Undo { keys, data, out: &mut out[..len], size, is_half, is_delta, used: &mut used });
            if used == Some(data.len()) { Ok(len) } else { damaged("vbz has too few or too many bytes") }
        })();
        self.room = room;
        done
    }
}

struct Undo<'a> {
    /// Two bits for each number, which say how long it is.
    keys: &'a [u8],
    data: &'a [u8],
    out: &'a mut [u8],
    size: usize,
    is_half: bool,
    is_delta: bool,
    /// How much of the data that took, if there was enough.
    used: &'a mut Option<usize>,
}

impl wide::Work for Undo<'_> {
    #[inline(always)]
    fn run(self) {
        let Self { keys, data, out, size, is_half, is_delta, used } = self;
        *used = match (size, is_half) {
            (1, true) => halves(keys, data, out, is_delta),
            (1, _) => whole::<1>(keys, data, out, is_delta),
            (2, _) => whole::<2>(keys, data, out, is_delta),
            _ => whole::<4>(keys, data, out, is_delta),
        };
    }
}

/// Differences have their sign in the lowest bit, so that small ones are short.
#[inline(always)]
fn number(last: &mut u32, value: u32, is_delta: bool) -> u32 {
    if !is_delta {
        return value;
    }
    *last = last.wrapping_add(value >> 1 ^ (value & 1).wrapping_neg());
    *last
}

/// How many bytes the four numbers of each key take, and which of them belong to which byte of the numbers.
const LENS: [u8; 256] = orders().0;
const ORDERS: [[u8; 16]; 256] = orders().1;

const fn orders() -> ([u8; 256], [[u8; 16]; 256]) {
    let (mut lens, mut orders) = ([0; 256], [[255; 16]; 256]);
    let mut key = 0;
    while key < 256 {
        let mut i = 0;
        while i < 16 {
            if i % 4 <= key >> (i / 4 * 2) & 3 {
                orders[key][i] = lens[key];
                lens[key] += 1;
            }
            i += 1;
        }
        key += 1;
    }
    (lens, orders)
}

/// Numbers of 1 to 4 bytes.
#[inline(always)]
fn whole<const SIZE: usize>(keys: &[u8], data: &[u8], out: &mut [u8], is_delta: bool) -> Option<usize> {
    let (out, _) = out.as_chunks_mut::<SIZE>();
    let (mut at, mut last) = (0, 0u32);
    let put = |out: &mut [u8; SIZE], value: u32| {
        *out = *value.to_le_bytes().first_chunk().unwrap_or(&[0; SIZE]);
    };
    for (&key, out) in keys.iter().zip(out.chunks_mut(4)) {
        let mut key = usize::from(key);
        if let (Some(data), Ok(out)) =
            (data.get(at..).and_then(<[u8]>::first_chunk), <&mut [_; 4]>::try_from(&mut *out))
        {
            let picked = wide::pick(*data, &ORDERS[key]);
            let mut values: [u32; 4] =
                std::array::from_fn(|i| u32::from_le_bytes(std::array::from_fn(|j| picked[4 * i + j])));
            if is_delta {
                let [a, b, c, d] = values.map(|value| value >> 1 ^ (value & 1).wrapping_neg());
                let [a, b, c, d] = [a, a.wrapping_add(b), b.wrapping_add(c), c.wrapping_add(d)];
                values = [a, b, a.wrapping_add(c), b.wrapping_add(d)].map(|sum| sum.wrapping_add(last));
                last = values[3];
            }
            for (out, value) in out.iter_mut().zip(values) {
                put(out, value);
            }
            at += usize::from(LENS[key]);
            continue;
        }
        for out in out {
            let len = key % 4 + 1;
            let mut value = [0; 4];
            value[..len].copy_from_slice(data.get(at..at + len)?);
            put(out, number(&mut last, u32::from_le_bytes(value), is_delta));
            at += len;
            key >>= 2;
        }
    }
    Some(at)
}

/// Numbers of no bits, 4, 8 or 16.
#[inline(always)]
fn halves(keys: &[u8], data: &[u8], out: &mut [u8], is_delta: bool) -> Option<usize> {
    const BITS: [u32; 4] = [0, 4, 8, 16];
    let (mut at, mut last) = (0, 0);
    // The bits that are read but not used yet, the next ones lowest.
    let (mut bits, mut n) = (0, 0);
    for (&key, out) in keys.iter().zip(out.chunks_mut(4)) {
        for (i, out) in out.iter_mut().enumerate() {
            let len = BITS[usize::from(key >> (2 * i) & 3)];
            while n < len {
                bits |= u32::from(*data.get(at)?) << n;
                at += 1;
                n += 8;
            }
            *out = number(&mut last, bits & ((1 << len) - 1), is_delta) as u8;
            bits >>= len;
            n -= len;
        }
    }
    Some(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the plugin of Oxford Nanopore writes: version, size, delta, the numbers and the bytes.
    const WRITTEN: [(u32, usize, bool, [i32; 16], &str); 7] = [
        (0, 1, false, BYTES, "10000000 000c00c0 00010203649cffffff0505050000000000 7f80ffffff"),
        (0, 1, true, BYTES, "10000000 00040040 00020202c28f01d2000009 00000000fefd01"),
        (1, 1, false, BYTES, "10000000 545e01e0 2143c6f95f557f80ff"),
        (1, 1, true, BYTES, "10000000 542e04e0 2222fc18209dfefd01"),
        (1, 2, false, SHORTS, "20000000 000d0040 00010203e8039cffffff05050500000000007f3075"),
        (1, 2, true, SHORTS, "20000000 00050040 00020202ca079708d2000009 00000000fe62e9"),
        (0, 4, true, INTS, "40000000 00c50b40 00020202ca079708d2f6ffff7f1fddfd7fdf220200000000fe62e9"),
    ];
    const BYTES: [i32; 16] = [0, 1, 2, 3, 100, -100, 5, 5, 5, 0, 0, 0, 0, 0, 127, -128];
    const SHORTS: [i32; 16] = [0, 1, 2, 3, 1000, -100, 5, 5, 5, 0, 0, 0, 0, 0, 127, 30000];
    const INTS: [i32; 16] = [0, 1, 2, 3, 1000, -100, 5, 1 << 30, 70000, 0, 0, 0, 0, 0, 127, 30000];

    #[test]
    fn numbers_come_back() {
        for (version, size, is_delta, numbers, packed) in WRITTEN {
            let digits: Vec<u8> = packed.bytes().filter(|byte| *byte != b' ').collect();
            let (digits, _) = digits.as_chunks::<2>();
            let packed: Vec<u8> =
                digits.iter().map(|two| u8::from_str_radix(str::from_utf8(two).unwrap(), 16).unwrap()).collect();
            let expected: Vec<u8> = numbers.iter().flat_map(|number| number.to_le_bytes()[..size].to_vec()).collect();
            for (is_zstd, bytes) in [(false, packed.clone()), (true, [&packed[..4], &zstd(&packed[4..])].concat())] {
                let vbz = Vbz { version, size, is_delta, is_zstd };
                let mut out = vec![7; expected.len() + 3];
                assert_eq!(Decoder::default().vbz(vbz, &bytes, &mut out).unwrap(), expected.len(), "{vbz:?}");
                assert_eq!(out[..expected.len()], expected, "{vbz:?}");
                assert!(Decoder::default().vbz(vbz, &bytes, &mut out[..expected.len() - 1]).is_err());
                assert!(Decoder::default().vbz(vbz, &bytes[..bytes.len() - 1], &mut out).is_err());
                assert!(Decoder::default().vbz(vbz, &[&bytes[..], &[0]].concat(), &mut out).is_err());
            }
        }
        let wrong = Vbz { version: 1, size: 3, is_delta: false, is_zstd: false };
        assert!(Decoder::default().vbz(wrong, &[0; 4], &mut [0; 9]).is_err());
    }

    fn zstd(bytes: &[u8]) -> Vec<u8> {
        let mut out = vec![0; 100];
        let len = zstd_safe::compress(&mut out[..], bytes, 3).unwrap();
        out.truncate(len);
        out
    }
}
