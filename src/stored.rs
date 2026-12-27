//! Where the elements of a dataset are in its file, for programs that read them by themselves.

use bolide_base::steady;

use crate::change::{entries, entries_at};
use crate::dataset::{About, Dataset};
use crate::error::{Result, argument};
use crate::filters::Packed;
use crate::layout::{Chunks, Layout};

/// A chunk that a file has, or all elements of a dataset without chunks.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Stored {
    /// Its first element.
    pub start: Vec<u64>,
    /// Its first byte in the file.
    pub at: u64,
    pub len: u64,
    /// A bit for each filter that was left out.
    pub mask: u32,
}

impl About {
    /// How the dataset is cut into chunks, if one of them begins at `start`.
    pub(crate) fn chunk_at(&self, start: &[u64]) -> Result<&Chunks> {
        let Layout::Chunked(chunks) = self.layout() else {
            return argument("the dataset has no chunks");
        };
        let shape = self.shape();
        if start.len() != shape.len() {
            return argument(format!("the dataset has {} axes, and {start:?} has {}", shape.len(), start.len()));
        }
        let is_start = |((start, chunk), length): ((&u64, &u64), &u64)| start < length && start % chunk == 0;
        if !start.iter().zip(&chunks.shape).zip(shape).all(is_start) {
            return argument(format!("no chunk begins at {start:?}. They have the shape {:?}", chunks.shape));
        }
        Ok(chunks)
    }
}

impl Dataset {
    /// The chunk that begins at `start`, as it is in the file, and a bit for each filter that was left out. It is None if
    /// the file does not have it.
    pub fn packed(&self, start: &[u64]) -> Result<Option<(u32, Vec<u8>)>> {
        let store = &self.file.store;
        let load = || {
            let now = self.now()?;
            let about = &now.about;
            let chunks = about.chunk_at(start)?;
            let bytes = chunks.shape.iter().product::<u64>() as usize * about.datatype.size;
            let cell: Vec<_> = start.iter().zip(&chunks.shape).map(|(start, chunk)| vec![start / chunk]).collect();
            let found = entries_at(store, chunks, bytes, &about.pipeline, about.shape(), &cell)?;
            let Some((_, place)) = found.first() else { return Ok(None) };
            let first = store.position(place.address, place.len.into())?;
            Ok(Some((place.mask, store.source().read_range(first..first + u64::from(place.len))?)))
        };
        self.look_by(load, steady::print)
    }

    /// Writes the chunk that begins at `start`. The bytes are packed as the filters of the dataset would do it, without
    /// those that have a bit in `mask`.
    pub fn put_packed(&self, start: &[u64], mask: u32, bytes: &[u8]) -> Result<()> {
        let chunk = Packed::of(bytes, mask)?;
        self.file.store.change(|hand| hand.write_packed(&self.now()?.about, start, chunk))
    }

    /// All chunks that the file has, in the order of the dataset. There are none if the elements are not in the file, or
    /// if they are among its structures.
    pub fn stored(&self) -> Result<Vec<Stored>> {
        let store = &self.file.store;
        let load = || {
            let now = self.now()?;
            let about = &now.about;
            let place =
                |start, address, len: u64, mask| Ok(Stored { start, at: store.position(address, len)?, len, mask });
            match about.layout() {
                _ if !about.is_here() => Ok(vec![]),
                Layout::Contiguous(Some(address)) => {
                    Ok(vec![place(vec![0; about.shape().len()], *address, about.bytes(), 0)?])
                }
                Layout::Chunked(chunks) => {
                    let bytes = chunks.shape.iter().product::<u64>() as usize * about.datatype.size;
                    let all = entries(store, chunks, bytes, &about.pipeline, about.shape())?;
                    let chunk = |(start, chunk): (Vec<u64>, _)| {
                        let crate::write::tree::Place { address, len, mask } = chunk;
                        place(start, address, len.into(), mask)
                    };
                    all.into_iter().map(chunk).collect()
                }
                Layout::Compact(_) | Layout::Contiguous(None) | Layout::Virtual(_) => Ok(vec![]),
            }
        };
        self.look_by(load, steady::print)
    }
}
