//! Chunks that were decoded lately. Who reads a dataset row by row needs each chunk many times.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use bolide_base::lock::Lock;
use torchhdf5_codecs::Buffer;

use crate::error::Result;

/// How many bytes of chunks a file keeps, unless somebody asks for another number.
pub const DEFAULT: usize = 64 << 20;

pub struct Cache {
    most: usize,
    kept: Lock<Kept>,
}

/// The address of a dataset, and that of its chunk. In a damaged file, two datasets can have the same chunk.
pub type Key = (u64, u64);

#[derive(Default)]
struct Kept {
    /// With the time of the last use.
    chunks: HashMap<Key, (u64, Arc<Buffer>)>,
    /// The chunk that was used last is at the end.
    order: BTreeMap<u64, Key>,
    time: u64,
    bytes: usize,
}

impl Cache {
    pub fn new(most: usize) -> Self {
        Self { most, kept: Lock::default() }
    }

    /// Whether so many bytes may stay, all of which one call decodes. One chunk always may, because otherwise each row
    /// of it would mean to decode it again.
    pub fn has_room(&self, chunks: usize, bytes: usize) -> bool {
        self.most > 0 && (chunks == 1 || chunks.saturating_mul(bytes) <= self.most / 2)
    }

    pub fn get(&self, key: Key) -> Option<Arc<Buffer>> {
        if self.most == 0 {
            return None;
        }
        let kept = &mut *self.kept.lock();
        let (used, chunk) = kept.chunks.get_mut(&key)?;
        kept.time += 1;
        kept.order.remove(&std::mem::replace(used, kept.time));
        kept.order.insert(kept.time, key);
        Some(chunk.clone())
    }

    /// Memory for a chunk, which can have any bytes in it. It comes from a chunk that has to go anyway, if there is
    /// one, because new memory from the system takes about as long as decoding.
    pub fn room(&self, bytes: usize) -> Result<Buffer> {
        let mut gone = vec![];
        {
            let kept = &mut *self.kept.lock();
            while kept.bytes + bytes > self.most
                && let Some((_, key)) = kept.order.pop_first()
                && let Some((_, chunk)) = kept.chunks.remove(&key)
            {
                kept.bytes -= chunk.bytes().len();
                gone.push(chunk);
            }
        }
        let mut room =
            gone.into_iter().filter_map(Arc::into_inner).find(|room| room.capacity() >= bytes).unwrap_or_default();
        room.sized(bytes)?;
        Ok(room)
    }

    pub fn keep(&self, key: Key, chunk: Arc<Buffer>) {
        let kept = &mut *self.kept.lock();
        kept.time += 1;
        let bytes = chunk.bytes().len();
        if let Entry::Vacant(entry) = kept.chunks.entry(key) {
            entry.insert((kept.time, chunk));
            kept.order.insert(kept.time, key);
            kept.bytes += bytes;
        }
    }
}
