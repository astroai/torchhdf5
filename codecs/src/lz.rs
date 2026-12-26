//! Codecs that copy what came before.

use crate::{Result, damaged};

/// One block of lz4, without the head of a file.
pub fn lz4(packed: &[u8], out: &mut [u8]) -> Result<usize> {
    lz4_flex::block::decompress_into(packed, out).or_else(|error| damaged(format!("lz4 says {error}")))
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
    fn lzf_undoes_a_small_chunk() {
        let mut out = [0; 12];
        assert_eq!(lzf(&[2, b'a', b'b', b'c', 0xe0, 0, 2], &mut out).unwrap(), 12);
        assert_eq!(&out, b"abcabcabcabc");
        assert!(lzf(&[2, b'a'], &mut out).is_err());
        assert!(lzf(&[0, b'a', 0x20, 5], &mut out).is_err());
    }
}
