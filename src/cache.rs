//! Chunks that were decoded lately. Who reads a dataset row by row needs each chunk many times.

use std::collections::hash_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use bolide_base::lock::Lock;

/// How many bytes of chunks a file keeps, unless somebody asks for another number.
pub const DEFAULT: usize = 64 << 20;

pub struct Cache {
    most: usize,
    kept: Lock<Kept>,
}

#[derive(Default)]
struct Kept {
    /// By address, with the time of the last use.
    chunks: HashMap<u64, (u64, Arc<Vec<u8>>)>,
    /// The addresses, the one that was used last at the end.
    order: BTreeMap<u64, u64>,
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

    pub fn get(&self, address: u64) -> Option<Arc<Vec<u8>>> {
        if self.most == 0 {
            return None;
        }
        let kept = &mut *self.kept.lock();
        let (used, chunk) = kept.chunks.get_mut(&address)?;
        kept.time += 1;
        kept.order.remove(&std::mem::replace(used, kept.time));
        kept.order.insert(kept.time, address);
        Some(chunk.clone())
    }

    /// Memory for a chunk, which can have any bytes in it. It comes from a chunk that has to go anyway, if there is
    /// one, because new memory from the system takes about as long as decoding.
    pub fn room(&self, bytes: usize) -> Vec<u8> {
        let mut gone = vec![];
        {
            let kept = &mut *self.kept.lock();
            while kept.bytes + bytes > self.most
                && let Some((_, address)) = kept.order.pop_first()
                && let Some((_, chunk)) = kept.chunks.remove(&address)
            {
                kept.bytes -= chunk.len();
                gone.push(chunk);
            }
        }
        let mut room =
            gone.into_iter().filter_map(Arc::into_inner).find(|room| room.capacity() >= bytes).unwrap_or_default();
        room.truncate(bytes);
        if room.len() < bytes {
            // Pages of zeros from the system are cheaper than zeros written by us.
            if room.capacity() < bytes { room = vec![0; bytes] } else { room.resize(bytes, 0) }
        }
        room
    }

    pub fn keep(&self, address: u64, chunk: Arc<Vec<u8>>) {
        let kept = &mut *self.kept.lock();
        kept.time += 1;
        let bytes = chunk.len();
        if let Entry::Vacant(entry) = kept.chunks.entry(address) {
            entry.insert((kept.time, chunk));
            kept.order.insert(kept.time, address);
            kept.bytes += bytes;
        }
    }
}
