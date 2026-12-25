//! Memory to use again and again.

use bolide_base::{Array, DType, Result};

/// Bytes that are there to be written. What is in them at first can be anything, so nobody waits for zeros, and an
/// error comes back if there is no room, for example because a damaged file asks for too much.
#[derive(Default)]
pub struct Buffer {
    memory: Option<Array>,
    len: usize,
}

impl Buffer {
    /// Changes its length, and gives its bytes. If it was shorter, they are not those of before.
    pub fn sized(&mut self, len: usize) -> Result<&mut [u8]> {
        if self.capacity() < len {
            self.memory = None;
            self.memory = Some(Array::new(DType::UInt8, &[len])?);
        }
        self.len = len;
        Ok(self.memory.as_mut().map_or(&mut [], |memory| &mut memory.bytes_mut()[..len]))
    }

    pub fn bytes(&self) -> &[u8] {
        self.memory.as_ref().map_or(&[], |memory| &memory.bytes()[..self.len])
    }

    pub fn capacity(&self) -> usize {
        self.memory.as_ref().map_or(0, |memory| memory.bytes().len())
    }

    /// Gives the memory back if it is more than this.
    pub fn shrink(&mut self, most: usize) {
        if self.capacity() > most {
            *self = Buffer::default();
        }
    }
}
