//! Where the elements of a dataset are in its file, for programs that read them by themselves.

use bolide_base::steady;

use crate::change::entries;
use crate::dataset::Dataset;
use crate::error::Result;
use crate::layout::Layout;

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

impl Dataset {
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
