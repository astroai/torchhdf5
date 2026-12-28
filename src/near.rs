//! Bytes of a source that were read before somebody asks for them.

use std::ops::Range;

use bolide_base::Source;
use bolide_base::array::Shared;
use bolide_far::Asked;

use crate::error::{Error, Result};
use crate::read::GAP;
use crate::store::Seen;

/// What lies so close together in a file that is far away comes as one, because another question takes as long as so many
/// bytes.
pub const FAR_GAP: u64 = 64 << 10;
/// But no more than so many bytes, because servers send several parts at the same time sooner than a long one.
const FAR_LONG: u64 = 8 << 20;
/// What is read together has to be in one part.
const _: () = assert!(FAR_GAP >= GAP);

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

/// Parts of a source by the place where each begins, in order.
pub type Parts = Vec<(u64, Shared)>;

/// Parts of a file that is far away, which are on their way or here already.
pub struct Coming<'a> {
    file: &'a Seen,
    parts: Vec<(u64, Part)>,
}

pub enum Part {
    Here(Shared),
    Asked(Asked),
}

impl<'a> Coming<'a> {
    /// Asks for ranges of a file, and waits for none of them. Several that are close to each other can be one part, but none
    /// is in two of them.
    pub fn new(file: &'a Seen, mut ranges: Vec<Range<u64>>) -> Result<Self> {
        ranges.sort_unstable_by_key(|range| range.start);
        ranges.dedup_by(|range, last| {
            let is_close = range.start <= last.end.saturating_add(FAR_GAP) && range.end - last.start <= FAR_LONG;
            let is_close = is_close || range.start < last.end;
            if is_close {
                last.end = last.end.max(range.end);
            }
            is_close
        });
        let parts = file.ask(&ranges)?;
        Ok(Self { file, parts: ranges.into_iter().map(|range| range.start).zip(parts).collect() })
    }

    /// Waits for all of them.
    pub fn wait(self) -> Result<Fetched<'a>> {
        let parts = self.parts.into_iter().map(|(start, part)| Ok((start, part.wait()?)));
        Ok(Fetched { file: self.file, parts: parts.collect::<Result<_>>()? })
    }
}

impl Part {
    pub fn wait(self) -> Result<Shared> {
        match self {
            Part::Here(bytes) => Ok(bytes),
            Part::Asked(asked) => match asked.wait()? {
                Some(bytes) => Ok(std::sync::Arc::new(bytes)),
                None => Err(Error::Missing("the server does not have this file any more".into())),
            },
        }
    }
}

/// A file that is far away, with parts of it in memory.
pub struct Fetched<'a> {
    file: &'a Seen,
    pub parts: Parts,
}

impl Source for Fetched<'_> {
    fn size(&self) -> u64 {
        self.file.size()
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        match self.view(at..at + out.len() as u64) {
            Some(bytes) => {
                out.copy_from_slice(bytes);
                Ok(())
            }
            // For example a chunk that was in the cache, and went away meanwhile.
            None => self.file.read_at(out, at),
        }
    }

    fn view(&self, range: Range<u64>) -> Option<&[u8]> {
        part_of(&self.parts, range)
    }
}

/// The bytes of a range, if one of these [`Parts`] has all of them.
pub fn part_of(parts: &[(u64, Shared)], range: Range<u64>) -> Option<&[u8]> {
    let i = parts.partition_point(|part| part.0 <= range.start).checked_sub(1)?;
    let (start, bytes) = &parts[i];
    (**bytes).as_ref().get((range.start - start) as usize..(range.end - start) as usize)
}
