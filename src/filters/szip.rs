//! The filter szip.

use bolide_codecs::Szip;

use super::Filter;
use crate::error::{Result, damaged};

const HIGH_BYTE_FIRST: usize = 16;
const DIFFERENCES: usize = 32;

pub fn undo(filter: &Filter, packed: &[u8], out: &mut [u8]) -> Result<usize> {
    let options = filter.param(0)?;
    let szip = Szip {
        bits: filter.param(2)?,
        block: filter.param(1)?,
        line: filter.param(3)?,
        has_differences: options & DIFFERENCES != 0,
        is_big: options & HIGH_BYTE_FIRST != 0,
    };
    // The filter puts the length of the chunk in front.
    let Some((len, packed)) = packed.split_first_chunk() else { return damaged("a chunk is too short") };
    let len = u32::from_le_bytes(*len) as usize;
    let Some(out) = out.get_mut(..len) else { return damaged("a chunk is longer than it should be") };
    szip.unpack(packed, out)
}
