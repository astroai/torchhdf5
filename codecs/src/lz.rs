//! Codecs that copy what came before.

use crate::{Result, damaged};

/// One block of lz4, without the head of a file. The decoder of `lz4_flex` copies single bytes where numbers of 2 to
/// 8 bytes repeat, as weights and masks do all the time. This one is up to 20 times as fast there, and takes short
/// lengths as that one does.
pub fn lz4(packed: &[u8], out: &mut [u8]) -> Result<usize> {
    match unpack(packed, out) {
        Some(n) => Ok(n),
        None => damaged("a chunk is not what lz4 writes, or longer than it should be"),
    }
}

/// None means that bytes are missing, or that there is no room for them.
fn unpack(packed: &[u8], out: &mut [u8]) -> Option<usize> {
    /// The first 4 bits of a head say how many bytes come as they are, and the others how many are a copy. Both go on
    /// behind the head if they have this value.
    const LONG: u8 = 15;
    let (mut rest, mut to) = (packed, 0);
    loop {
        let (&head, after) = rest.split_first()?;
        rest = after;
        let (plain, copied) = (head >> 4, head & 15);
        // Mostly both are short. Then more bytes are taken than there are, and what comes next overwrites them.
        if plain < LONG && copied < LONG && rest.len() >= 18 && out.len() - to >= 34 {
            let (plain, copied) = (usize::from(plain), usize::from(copied) + 4);
            let near: &[u8; 16] = rest.first_chunk()?;
            *out[to..].first_chunk_mut()? = *near;
            to += plain;
            rest = &rest[plain + 2..];
            let distance = usize::from(u16::from_le_bytes([near[plain], near[plain + 1]]));
            if distance < copied {
                to = repeat(out, to, distance, copied)?;
                continue;
            }
            let from = to.checked_sub(distance)?;
            out[..to + 16].copy_within(from..from + 16, to);
            if copied > 16 {
                copy_two(out, from + 16, to + 16);
            }
            to += copied;
            continue;
        }
        let plain = length(plain, &mut rest)?;
        let (bytes, after) = rest.split_at_checked(plain)?;
        match (rest.first_chunk::<32>(), out[to..].first_chunk_mut()) {
            (Some(near), Some(room)) if plain <= 32 => *room = *near,
            _ => out.get_mut(to..to + plain)?.copy_from_slice(bytes),
        }
        to += plain;
        // The last bytes are no copy.
        let Some((&distance, after)) = after.split_first_chunk() else { return after.is_empty().then_some(to) };
        rest = after;
        let copied = length(copied, &mut rest)? + 4;
        to = repeat(out, to, u16::from_le_bytes(distance).into(), copied)?;
    }
}

/// A length that goes on behind its first 4 bits.
#[inline(always)]
fn length(first: u8, rest: &mut &[u8]) -> Option<usize> {
    let (mut n, mut last) = (usize::from(first), if first == 15 { u8::MAX } else { 0 });
    while last == u8::MAX {
        (last, *rest) = rest.split_first().map(|(&next, rest)| (next, rest))?;
        n += usize::from(last);
    }
    Some(n)
}

/// Few copies are that long, and the others are quicker without this.
#[cold]
#[inline(never)]
fn copy_two(out: &mut [u8], from: usize, to: usize) {
    out.copy_within(from..from + 2, to);
}

/// The codec that h5py brings along.
pub fn lzf(packed: &[u8], out: &mut [u8]) -> Result<usize> {
    fn undo(packed: &[u8], out: &mut [u8]) -> Option<usize> {
        let (mut from, mut to) = (0, 0);
        while let Some(&head) = packed.get(from) {
            from += 1;
            let head = usize::from(head);
            if head < 32 {
                let n = head + 1;
                // Most rows are short, and 32 bytes at once are as fast as one.
                if let (Some(source), Some(target)) = (packed[from..].first_chunk::<32>(), out[to..].first_chunk_mut())
                {
                    *target = *source;
                } else {
                    out.get_mut(to..to + n)?.copy_from_slice(packed.get(from..from + n)?);
                }
                from += n;
                to += n;
            } else {
                let mut n = head >> 5;
                if n == 7 {
                    n += usize::from(*packed.get(from)?);
                    from += 1;
                }
                let distance = ((head & 31) << 8 | usize::from(*packed.get(from)?)) + 1;
                from += 1;
                to = repeat(out, to, distance, n + 2)?;
            }
        }
        (from == packed.len() && to <= out.len()).then_some(to)
    }
    match undo(packed, out) {
        Some(n) => Ok(n),
        None => damaged("a chunk is not what lzf writes"),
    }
}

/// Longer copies have time to look for the quickest way.
const SHORT: usize = 128;

/// Copies `n` bytes from `distance` bytes before, which can be bytes that this copy has just written. The answer is
/// where the next byte goes. None means that the bytes are not there.
#[inline(always)]
pub fn repeat(out: &mut [u8], to: usize, distance: usize, n: usize) -> Option<usize> {
    let from = to.checked_sub(distance).filter(|_| distance > 0)?;
    let end = to.checked_add(n).filter(|&end| end <= out.len())?;
    if distance >= 16 && n <= SHORT && end + 16 <= out.len() {
        // A few bytes too many do not matter, because the next copy overwrites them.
        let mut done = 0;
        while done < n {
            out.copy_within(from + done..from + done + 16, to + done);
            done += 16;
        }
    } else if distance == 1 {
        let byte = out[from];
        out[to..end].fill(byte);
    } else {
        // What is there already gets longer with each copy.
        let mut done = 0;
        while done < n {
            let part = (n - done).min(distance + done);
            out.copy_within(from..from + part, to + done);
            done += part;
        }
    }
    Some(end)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_can_overlap() {
        for distance in 1..40 {
            for n in 0..70 {
                let mut out: Vec<u8> = (0..150).collect();
                let mut slow = out.clone();
                assert_eq!(repeat(&mut out, 40, distance, n), Some(40 + n));
                for i in 40..40 + n {
                    slow[i] = slow[i - distance];
                }
                assert_eq!(out[..40 + n], slow[..40 + n]);
            }
        }
        let mut out = [0; 10];
        assert!(repeat(&mut out, 4, 5, 1).is_none() && repeat(&mut out, 4, 0, 1).is_none());
        assert!(repeat(&mut out, 4, 1, 7).is_none());
    }

    #[test]
    fn lz4_is_what_others_make_of_it() {
        let mut seed = 1_u64;
        let mut below = |n: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (seed >> 33) as usize % n
        };
        for _ in 0..3000 {
            // Noise, and copies from any distance.
            let mut bytes: Vec<u8> = vec![];
            for _ in 0..below(20) {
                let (most, far) = ([3, 20, 700][below(3)], [9, 40, 3000][below(3)]);
                let distance = 1 + below(far);
                for _ in 0..below(most) {
                    bytes.push(below(256) as u8);
                }
                for _ in 0..below(most) * usize::from(distance <= bytes.len()) {
                    bytes.push(bytes[bytes.len() - distance]);
                }
            }
            let mut packed = lz4_flex::block::compress(&bytes);
            let mut out = vec![0; bytes.len()];
            assert_eq!(lz4(&packed, &mut out).unwrap(), bytes.len());
            assert_eq!(out, bytes);
            assert!(bytes.is_empty() || lz4(&packed, &mut out[1..]).is_err());
            // Bytes that nobody writes are an error for both, or they mean the same.
            for _ in 0..4 {
                match below(3) {
                    0 => packed.truncate(below(packed.len() + 1)),
                    _ if packed.is_empty() => {}
                    _ => {
                        let at = below(packed.len());
                        packed[at] = below(256) as u8;
                    }
                }
                let (mut ours, mut theirs) = (vec![0; bytes.len() + 9], vec![0; bytes.len() + 9]);
                let found = lz4(&packed, &mut ours).ok();
                assert_eq!(found, lz4_flex::block::decompress_into(&packed, &mut theirs).ok());
                assert_eq!(ours[..found.unwrap_or(0)], theirs[..found.unwrap_or(0)]);
            }
        }
    }

    #[test]
    fn lzf_undoes_a_small_chunk() {
        let mut out = [0; 12];
        assert_eq!(lzf(&[2, b'a', b'b', b'c', 0xe0, 0, 2], &mut out).unwrap(), 12);
        assert_eq!(&out, b"abcabcabcabc");
        assert!(lzf(&[2, b'a'], &mut out).is_err());
        assert!(lzf(&[0, b'a', 0x20, 5], &mut out).is_err());
    }
}
