//! Filters that somebody brings along, for what torchhdf5 does not have.

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock, RwLock};

use crate::error::Result;

/// A filter, or a part of one. It has to work on several threads at once.
pub trait Own: Send + Sync {
    /// Its name in new files.
    fn name(&self) -> &str;

    /// Undoes it for a chunk. The answer has `len` bytes if this is the only filter, and otherwise maybe a few more.
    fn undo(&self, options: &[u32], packed: &[u8], len: usize) -> Result<Vec<u8>>;

    /// Applies it to a chunk. The chunk stays as it is without an answer.
    fn apply(&self, options: &[u32], plain: &[u8]) -> Result<Option<Vec<u8>>>;

    /// What a new dataset says about the filter, if somebody asks for it with these options. `datatype` is the message about
    /// the elements.
    fn options(&self, options: &[u32], _datatype: &[u8], _chunk: &[u64]) -> Result<Vec<u32>> {
        Ok(options.to_vec())
    }

    fn can_undo(&self) -> bool {
        true
    }

    fn can_apply(&self) -> bool {
        true
    }
}

type Known = BTreeMap<u16, Arc<dyn Own>>;

static KNOWN: RwLock<Known> = RwLock::new(BTreeMap::new());

/// Looks for a filter that nobody has registered so far.
type Search = Box<dyn Fn(u16) -> Option<Arc<dyn Own>> + Send + Sync>;

static SEARCH: OnceLock<Search> = OnceLock::new();

/// Makes a filter known to the whole process, or forgets it. What torchhdf5 can do itself, it still does itself. The answer is
/// the filter that had this number before.
pub fn register(id: u16, filter: Option<Arc<dyn Own>>) -> Option<Arc<dyn Own>> {
    let mut known = KNOWN.write().unwrap_or_else(|broken| broken.into_inner());
    match filter {
        Some(filter) => known.insert(id, filter),
        None => known.remove(&id),
    }
}

/// Says who looks for filters that nobody has registered. Only the first one counts.
pub fn search_with(search: Search) {
    _ = SEARCH.set(search);
}

/// The filter with this number, if there is one.
pub fn find(id: u16) -> Option<Arc<dyn Own>> {
    let known = KNOWN.read().unwrap_or_else(|broken| broken.into_inner()).get(&id).cloned();
    known.or_else(|| {
        // Nobody holds the lock here, because this can take a while and register something.
        let found = SEARCH.get()?(id)?;
        register(id, Some(found.clone()));
        Some(found)
    })
}

/// The number of a registered filter with this name.
#[cfg_attr(not(feature = "python"), expect(dead_code, reason = "only Python calls filters by their names"))]
pub fn id_of(name: &str) -> Option<u16> {
    let known = KNOWN.read().unwrap_or_else(|broken| broken.into_inner());
    known.iter().find(|(_, filter)| filter.name() == name).map(|(&id, _)| id)
}
