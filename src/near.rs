//! Bytes of a source that were read before somebody asks for them.

use std::ops::Range;

use bolide_base::Source;

use crate::error::{Error, Result};
use crate::store::Remote;

/// What lies so close together in a source that is far away comes at once.
const GAP: u64 = 128 << 10;

/// A source of which some bytes are in memory.
pub struct Ahead<'a> {
    pub source: &'a dyn Source,
    pub start: u64,
    pub bytes: &'a [u8],
}

impl Source for Ahead<'_> {
    fn size(&self) -> u64 {
        self.source.size()
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        match self.view(at..at + out.len() as u64) {
            Some(bytes) => {
                out.copy_from_slice(bytes);
                Ok(())
            }
            None => self.source.read_at(out, at),
        }
    }

    fn view(&self, range: Range<u64>) -> Option<&[u8]> {
        let here = range.start.checked_sub(self.start).and_then(|start| {
            let end = usize::try_from(range.end - self.start).ok()?;
            self.bytes.get(start as usize..end)
        });
        here.or_else(|| self.source.view(range))
    }
}

/// Parts of a source that is far away, in memory.
pub struct Fetched {
    /// Where each begins, in order.
    pub parts: Vec<(u64, Vec<u8>)>,
}

impl Fetched {
    pub fn new(remote: &dyn Remote, mut ranges: Vec<Range<u64>>) -> Result<Self> {
        ranges.sort_by_key(|range| range.start);
        let mut merged: Vec<Range<u64>> = vec![];
        for range in ranges {
            match merged.last_mut() {
                Some(last) if range.start <= last.end.saturating_add(GAP) => last.end = last.end.max(range.end),
                _ => merged.push(range),
            }
        }
        let bytes = remote.read_many(&merged)?;
        if bytes.len() != merged.len()
            || bytes.iter().zip(&merged).any(|(bytes, range)| bytes.len() as u64 != range.end - range.start)
        {
            return Err(Error::File("the source has sent fewer bytes than it should".into()));
        }
        Ok(Self { parts: merged.into_iter().map(|range| range.start).zip(bytes).collect() })
    }
}

impl Source for Fetched {
    fn size(&self) -> u64 {
        self.parts.last().map_or(0, |(start, bytes)| start + bytes.len() as u64)
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        match self.view(at..at + out.len() as u64) {
            Some(bytes) => {
                out.copy_from_slice(bytes);
                Ok(())
            }
            None => Err(Error::Internal("bytes from far away were not asked for".into())),
        }
    }

    fn view(&self, range: Range<u64>) -> Option<&[u8]> {
        let i = self.parts.partition_point(|part| part.0 <= range.start).checked_sub(1)?;
        let (start, bytes) = &self.parts[i];
        bytes.get((range.start - start) as usize..(range.end - start) as usize)
    }
}
