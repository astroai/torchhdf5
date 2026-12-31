//! Files whose numbers are in a second one, as with the driver `split` of the HDF5 library.
//!
//! The first part says how long both are, and the library reads nothing behind that. So this has to be right before the
//! file refers to something new, and nothing behind it may be missing. While a program changes the file, both can be a
//! little longer than they need to be.

use super::room::{PAGE, Use};
use super::{AHEAD, Hand};
use crate::error::{Error, Result, damaged, unsupported};
use crate::object::{Header, kind};
use crate::parts;
use crate::store::Store;
use crate::write::pen::Pen;

/// The structure of the first part that says how long both are.
pub struct Ends {
    address: u64,
    bytes: Vec<u8>,
    /// Whether its last bytes are a checksum of the others.
    has_check: bool,
    /// Where the message about the parts begins in it.
    message: usize,
    /// How long the second part is, as the file says.
    numbers: u64,
}

impl Ends {
    /// `len` is how long the second part is.
    pub fn read(store: &Store, len: u64) -> Result<Self> {
        let (address, bytes, has_check, message) = if let Some(address) = store.address_of_parts() {
            let front = store.bytes(address, 16)?;
            let len = u32::from_le_bytes([front[4], front[5], front[6], front[7]]);
            (address, 16 + u64::from(len), false, 16)
        } else {
            let header = store.extension().map(|extension| Header::read(store, extension)).transpose()?;
            let message = header.as_ref().and_then(|header| header.find(kind::PARTS));
            let (Some(header), Some(message)) = (&header, message) else {
                return damaged("nothing says how the file is split");
            };
            let (address, len) = header.blocks[message.part];
            // The name of the driver and how much it says come first.
            (address, len, header.prefix[0] != 1, message.start() + 11)
        };
        let bytes = store.bytes(address, bytes)?.to_vec();
        let mut ends = Self { address, bytes, has_check, message, numbers: 0 };
        let at = message + parts::ENDS[1];
        let Some(numbers) = ends.bytes.get(at..).and_then(<[u8]>::first_chunk) else {
            return damaged("what says how the file is split ends too early");
        };
        ends.numbers = u64::from_le_bytes(*numbers);
        if ends.numbers > len {
            return damaged("a part of the file with the numbers is missing");
        }
        // A system that breaks down in the middle of a page leaves it as it was, or as it is.
        let place = store.position(address, ends.bytes.len() as u64)?;
        let first = place + (message + parts::ENDS[0]) as u64;
        let last = if has_check { place + ends.bytes.len() as u64 } else { place + at as u64 + 8 };
        if first / PAGE != (last - 1) / PAGE {
            return unsupported("what says how long the parts of this file are is on two pages. Copies can be changed");
        }
        Ok(ends)
    }

    fn set(&mut self, which: usize, len: u64) {
        let at = self.message + parts::ENDS[which];
        self.bytes[at..at + 8].copy_from_slice(&len.to_le_bytes());
    }
}

impl Hand<'_> {
    /// Writes down how long the parts of a split file are. The first one counts from address 0.
    pub(super) fn say_ends(&mut self, first: Option<u64>, second: Option<u64>) -> Result<()> {
        let base = self.state.front.base;
        let Some(ends) = &mut self.state.ends else { return Ok(()) };
        first.into_iter().for_each(|end| ends.set(0, base + end));
        if let Some(end) = second {
            ends.set(1, end);
            ends.numbers = end;
        }
        if ends.has_check {
            ends.bytes.truncate(ends.bytes.len() - 4);
            ends.bytes = Pen(std::mem::take(&mut ends.bytes)).check().0;
        }
        let (bytes, address) = (ends.bytes.clone(), ends.address);
        self.write_here(&bytes, address)
    }

    /// Makes the second part so long that it has all numbers.
    pub(super) fn reach_numbers(&mut self) -> Result<()> {
        let (Some(end), Some(ends)) = (self.state.rooms.end_of_numbers(), &self.state.ends) else { return Ok(()) };
        if end <= ends.numbers {
            return Ok(());
        }
        self.set_len_of_numbers(end + AHEAD)?;
        self.say_ends(None, Some(end + AHEAD))
    }

    /// Makes the second part no longer than it needs to be.
    pub(super) fn cut_numbers(&mut self) -> Result<()> {
        let (Some(end), Some(ends)) = (self.state.rooms.end_of_numbers(), &self.state.ends) else { return Ok(()) };
        let old = ends.numbers;
        if end < old {
            self.say_ends(None, Some(end))?;
        }
        if self.state.disk.halves().is_some_and(|(_, [_, len])| len != end) {
            self.set_len_of_numbers(end)?;
        }
        self.state.rooms.cut(Use::Numbers);
        if end > old {
            self.say_ends(None, Some(end))?;
        }
        Ok(())
    }

    fn set_len_of_numbers(&mut self, len: u64) -> Result<()> {
        let Some((start, _)) = self.state.disk.halves() else { return Ok(()) };
        self.state.disk.set_len(start + len).map_err(|error| Error::io(&self.state.path, &error))?;
        self.measure(start + len);
        Ok(())
    }

    /// Tells everybody that the file, or one of its parts, now ends here.
    pub(super) fn measure(&mut self, len: u64) {
        match self.state.disk.halves() {
            Some((_, [len, 0])) => self.store.set_len_of_parts(len),
            Some((start, [_, len])) => self.store.set_len_of_parts(start + len),
            None => self.store.set_len(len),
        }
    }
}
