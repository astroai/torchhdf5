//! Where bytes go: a new file, or one that is there already.

use crate::error::Result;

pub trait Out {
    /// Room for so many bytes at a multiple of `unit`. The answer is where that is.
    fn aligned(&mut self, bytes: u64, unit: u64) -> u64;

    fn write_at(&mut self, bytes: &[u8], at: u64) -> Result<()>;

    /// The same for the numbers of a dataset, which can be many.
    fn write_long(&mut self, bytes: &[u8], at: u64, threads: Option<usize>) -> Result<()>;

    /// Writes a structure where there is room, and says where it is.
    fn add(&mut self, bytes: &[u8]) -> Result<u64> {
        let start = self.aligned(bytes.len() as u64, 8);
        self.write_at(bytes, start)?;
        Ok(start)
    }
}
