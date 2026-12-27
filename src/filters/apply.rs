//! Filters the way they were meant: they make the bytes of a chunk smaller.

use torchhdf5_codecs::{Buffer, Encoder, fletcher32, shuffle};

use super::{Filter, Pipeline, id};
use crate::error::Result;

/// Up to this level of gzip, numbers have a quick way of their own. Higher ones are for those who have the time.
const QUICK: usize = 4;

/// Memory for the next chunk. Each thread has its own.
#[derive(Default)]
pub struct Desk {
    encoder: Encoder,
    front: Buffer,
    back: Buffer,
}

/// A chunk as it goes to the file. A bit in the mask stands for a filter that has not run.
#[derive(Default)]
pub struct Packed {
    bytes: Buffer,
    pub mask: u32,
}

impl Packed {
    /// What somebody else has packed.
    pub fn of(bytes: &[u8], mask: u32) -> Result<Self> {
        let mut own = Buffer::default();
        own.sized(bytes.len())?.copy_from_slice(bytes);
        Ok(Self { bytes: own, mask })
    }

    pub fn bytes(&self) -> &[u8] {
        self.bytes.bytes()
    }
}

impl Pipeline {
    /// Applies the filters to a chunk. `is_number` says that the elements are numbers.
    ///
    /// Only LZF is left out if it does not make a chunk smaller, as in h5py. If the others were, the HDF5 library could
    /// read a wrong number later: when it writes new elements to a chunk that then has exactly as many bytes as before, it
    /// keeps the old mask.
    pub fn apply(&self, plain: &[u8], is_number: bool, desk: &mut Desk, out: &mut Packed) -> Result<()> {
        let Desk { encoder, front, back } = desk;
        out.mask = 0;
        // Where the bytes are after the filters so far. The first ones are only borrowed.
        let mut is_plain = true;
        // Numbers of one byte are as good as sorted.
        let mut is_sorted = false;
        for (i, filter) in self.0.iter().enumerate() {
            let input = if is_plain { plain } else { front.bytes() };
            let len = input.len();
            let made = match filter.id {
                id::SHUFFLE => match filter.params.first() {
                    Some(&size) if size > 1 => {
                        shuffle(size as usize, input, back.sized(len)?);
                        is_sorted = is_number;
                        Some(len)
                    }
                    Some(_) => {
                        is_sorted = is_number;
                        continue;
                    }
                    None => None,
                },
                id::DEFLATE => match filter.params.first().map_or(6, |&level| level as usize) {
                    1..=QUICK if is_sorted => Some(encoder.zlib_of_numbers(input, back)?),
                    level => Some(encoder.zlib(level.min(9) as u8, input, back)?),
                },
                id::ZSTD => Some(encoder.zstd(filter.params.first().map_or(3, |&level| level as i32), input, back)?),
                id::LZF => encoder.lzf(input, back)?,
                id::LZ4 => {
                    // This filter puts the size of everything, that of a block, and that of each packed block in front.
                    let packed = encoder.lz4(input, &mut out.bytes)?.map(|len| &out.bytes.bytes()[..len]);
                    // A block with the same size is there as it is.
                    let packed = packed.unwrap_or(input);
                    let bytes = back.sized(16 + packed.len())?;
                    bytes[..8].copy_from_slice(&(len as u64).to_be_bytes());
                    bytes[8..12].copy_from_slice(&(len as u32).to_be_bytes());
                    bytes[12..16].copy_from_slice(&(packed.len() as u32).to_be_bytes());
                    bytes[16..].copy_from_slice(packed);
                    Some(bytes.len())
                }
                id::FLETCHER32 => {
                    let sum = fletcher32(input).to_le_bytes();
                    let bytes = back.sized(len + 4)?;
                    bytes[..len].copy_from_slice(input);
                    bytes[len..].copy_from_slice(&sum);
                    Some(len + 4)
                }
                id::SCALEOFFSET => {
                    is_sorted = false;
                    super::scaleoffset::apply(filter, input, back)?
                }
                _ => None,
            };
            match made {
                Some(len) => {
                    back.sized(len)?;
                    std::mem::swap(front, back);
                    is_plain = false;
                }
                None => out.mask |= 1 << i.min(31),
            }
        }
        if is_plain {
            out.bytes.sized(plain.len())?.copy_from_slice(plain);
        } else {
            std::mem::swap(&mut out.bytes, front);
        }
        Ok(())
    }

    /// The message for the header of a dataset.
    pub fn message(&self) -> Vec<u8> {
        let mut message = vec![2, self.0.len() as u8];
        for Filter { id, name, params } in &self.0 {
            message.extend(id.to_le_bytes());
            let mut name = name.clone().into_bytes();
            if *id >= 256 {
                // The name of a filter that is not a part of the format ends with a zero, if it has one.
                name.extend((!name.is_empty()).then_some(0));
                message.extend((name.len() as u16).to_le_bytes());
            } else {
                name.clear();
            }
            // Reading works without it if it did not run, which 1 stands for.
            message.extend(1u16.to_le_bytes());
            message.extend((params.len() as u16).to_le_bytes());
            message.extend(name);
            params.iter().for_each(|param| message.extend(param.to_le_bytes()));
        }
        message
    }
}
