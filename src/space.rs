//! Dataspaces: how many elements a dataset has along each axis.

use crate::cursor::{Cursor, Sizes};
use crate::error::{Result, damaged, unsupported};

/// The format has no more axes than this.
const MOST_AXES: usize = 32;
/// No disk has room for so much.
const MOST_BYTES: u64 = 1 << 62;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Space {
    pub shape: Vec<u64>,
    /// How long each axis can get, or None if there is no limit.
    pub most: Vec<Option<u64>>,
    /// Whether it has no elements at all, which is not the same as an axis of length 0.
    pub is_null: bool,
}

impl Space {
    pub fn parse(message: &[u8], sizes: Sizes) -> Result<Self> {
        let mut cursor = Cursor::new(message);
        let (version, axes, flags) = (cursor.u8()?, usize::from(cursor.u8()?), cursor.u8()?);
        let is_null = match version {
            1 => {
                cursor.skip(5)?;
                false
            }
            2 => cursor.u8()? == 2,
            _ => return unsupported(format!("version {version} of dataspaces is not known yet")),
        };
        if axes > MOST_AXES {
            return damaged(format!("a dataset has {axes} axes"));
        }
        let shape = (0..axes).map(|_| cursor.length(sizes)).collect::<Result<Vec<_>>>()?;
        let mut most: Vec<_> = shape.iter().copied().map(Some).collect();
        if flags & 1 != 0 {
            let no_limit = u64::MAX >> (64 - 8 * sizes.length);
            for most in &mut most {
                *most = Some(cursor.length(sizes)?).filter(|&length| length != no_limit);
            }
        }
        if shape.iter().zip(&most).any(|(&length, most)| most.is_some_and(|most| length > most)) {
            return damaged("a dataset is longer than it may be");
        }
        let space = Self { shape, most, is_null };
        space.check(1)?;
        Ok(space)
    }

    /// Products of these lengths and the size of an element are taken in many places, so none of them may leave the
    /// range of numbers.
    pub fn check(&self, size: u64) -> Result<()> {
        let lengths = self.shape.iter().filter(|&&length| length > 0);
        let bytes = lengths.chain([&size]).try_fold(1u64, |all, &length| all.checked_mul(length));
        match bytes {
            Some(..=MOST_BYTES) => Ok(()),
            _ => damaged("a dataset has an impossible number of elements"),
        }
    }

    /// How many elements there are.
    pub fn count(&self) -> u64 {
        if self.is_null { 0 } else { self.shape.iter().product() }
    }
}
