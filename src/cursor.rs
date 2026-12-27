//! Reads the small fields of the format, and never past the end of what it was given.

use crate::error::{Result, damaged};

/// How many bytes an address and a length take in this file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Sizes {
    pub offset: usize,
    pub length: usize,
}

#[derive(Clone)]
pub struct Cursor<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, at: 0 }
    }

    pub fn at(&self) -> usize {
        self.at
    }

    pub fn left(&self) -> usize {
        self.data.len() - self.at
    }

    pub fn rest(&self) -> &'a [u8] {
        &self.data[self.at..]
    }

    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        match self.rest().get(..n) {
            Some(bytes) => {
                self.at += n;
                Ok(bytes)
            }
            None => damaged(format!("a structure ends {} bytes too early", n - self.left())),
        }
    }

    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.take(n).map(drop)
    }

    /// Goes on at the next multiple of 8 bytes, counted from the start. The last padding may be missing.
    pub fn align(&mut self) {
        self.at = self.at.next_multiple_of(8).min(self.data.len());
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub fn u16(&mut self) -> Result<u16> {
        Ok(self.uint(2)? as u16)
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(self.uint(4)? as u32)
    }

    pub fn u64(&mut self) -> Result<u64> {
        self.uint(8)
    }

    /// An unsigned number of up to 8 bytes, the lowest byte first.
    pub fn uint(&mut self, bytes: usize) -> Result<u64> {
        let mut wide = [0; 8];
        wide[..bytes].copy_from_slice(self.take(bytes)?);
        Ok(u64::from_le_bytes(wide))
    }

    pub fn length(&mut self, sizes: Sizes) -> Result<u64> {
        self.uint(sizes.length)
    }

    /// An address, or None if all of its bits are set, which means that nothing is there.
    pub fn address(&mut self, sizes: Sizes) -> Result<Option<u64>> {
        let address = self.uint(sizes.offset)?;
        Ok((address != u64::MAX >> (64 - 8 * sizes.offset)).then_some(address))
    }

    /// An address that has to be there.
    pub fn place(&mut self, sizes: Sizes) -> Result<u64> {
        match self.address(sizes)? {
            Some(address) => Ok(address),
            None => damaged("an address is missing"),
        }
    }

    /// Text up to a zero byte, which is skipped.
    pub fn text(&mut self) -> Result<String> {
        match self.rest().iter().position(|&byte| byte == 0) {
            Some(end) => {
                let text = text(&self.rest()[..end]);
                self.at += end + 1;
                Ok(text)
            }
            None => damaged("a name does not end"),
        }
    }

    pub fn signature(&mut self, expected: &[u8; 4]) -> Result<()> {
        let found = self.take(4)?;
        if found != expected {
            return damaged(format!("{:?} is not where it should be", String::from_utf8_lossy(expected)));
        }
        Ok(())
    }
}

/// Names are UTF-8 or ASCII. Other bytes, which some programs write, become replacement characters.
pub fn text(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).into_owned()
}

/// Whether [`text`] may have made this out of another name.
pub fn is_replaced(name: &[u8]) -> bool {
    name.windows(3).any(|bytes| bytes == "\u{fffd}".as_bytes())
}

/// Compares bytes with their checksum. Nobody who makes up files to find faults of this library should have to compute
/// it.
pub fn is_right(data: &[u8], sum: u32) -> bool {
    cfg!(fuzzing) || lookup3(data) == sum
}

/// Bob Jenkins' lookup3, which HDF5 uses as a checksum and to look up names.
pub fn lookup3(data: &[u8]) -> u32 {
    let start = 0xdeadbeefu32.wrapping_add(data.len() as u32);
    let (mut a, mut b, mut c) = (start, start, start);
    let word = |bytes: &[u8]| {
        let mut wide = [0; 4];
        wide[..bytes.len()].copy_from_slice(bytes);
        u32::from_le_bytes(wide)
    };
    // The last block, which may be full, is mixed in another way.
    let whole = data.len().saturating_sub(1) / 12 * 12;
    for block in data[..whole].as_chunks::<12>().0 {
        a = a.wrapping_add(word(&block[..4]));
        b = b.wrapping_add(word(&block[4..8]));
        c = c.wrapping_add(word(&block[8..]));
        a = a.wrapping_sub(c) ^ c.rotate_left(4);
        c = c.wrapping_add(b);
        b = b.wrapping_sub(a) ^ a.rotate_left(6);
        a = a.wrapping_add(c);
        c = c.wrapping_sub(b) ^ b.rotate_left(8);
        b = b.wrapping_add(a);
        a = a.wrapping_sub(c) ^ c.rotate_left(16);
        c = c.wrapping_add(b);
        b = b.wrapping_sub(a) ^ a.rotate_left(19);
        a = a.wrapping_add(c);
        c = c.wrapping_sub(b) ^ b.rotate_left(4);
        b = b.wrapping_add(a);
    }
    let last = &data[whole..];
    if last.is_empty() {
        return c;
    }
    let part = |i: usize| word(&last[(4 * i).min(last.len())..(4 * i + 4).min(last.len())]);
    a = a.wrapping_add(part(0));
    b = b.wrapping_add(part(1));
    c = c.wrapping_add(part(2));
    c = (c ^ b).wrapping_sub(b.rotate_left(14));
    a = (a ^ c).wrapping_sub(c.rotate_left(11));
    b = (b ^ a).wrapping_sub(a.rotate_left(25));
    c = (c ^ b).wrapping_sub(b.rotate_left(16));
    a = (a ^ c).wrapping_sub(c.rotate_left(4));
    b = (b ^ a).wrapping_sub(a.rotate_left(14));
    (c ^ b).wrapping_sub(b.rotate_left(24))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup3_gives_the_values_of_its_author() {
        assert_eq!(lookup3(b""), 0xdeadbeef);
        assert_eq!(lookup3(b"Four score and seven years ago"), 0x17770551);
    }

    #[test]
    fn a_cursor_stops_at_the_end() {
        let mut cursor = Cursor::new(&[1, 0, 0xff, 0xff]);
        assert_eq!(cursor.u16().unwrap(), 1);
        assert_eq!(cursor.address(Sizes { offset: 2, length: 2 }).unwrap(), None);
        assert!(cursor.u8().is_err());
    }
}
