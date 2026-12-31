//! Filters that somebody brings along, for what torchhdf5 does not have.

use std::collections::BTreeMap;
use std::sync::Arc;

use bolide_base::lock::{Latest, Lock, Once};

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

/// What a child process has is what its parent had, whatever other threads did at that moment.
static KNOWN: Once<Latest<Known>> = Once::new();
/// Whoever has this changes them.
static TURN: Lock<()> = Lock::new(());

fn known() -> &'static Latest<Known> {
    KNOWN.get_or_init(|| Latest::new(Arc::default()))
}

/// Looks for a filter that nobody has registered so far.
type Search = Box<dyn Fn(u16) -> Option<Arc<dyn Own>> + Send + Sync>;

static SEARCH: Once<Search> = Once::new();

/// Makes a filter known to the whole process, or forgets it. What torchhdf5 can do itself, it still does itself. The answer is
/// the filter that had this number before.
pub fn register(id: u16, filter: Option<Arc<dyn Own>>) -> Option<Arc<dyn Own>> {
    let _turn = TURN.lock();
    let mut all = Known::clone(&known().get());
    let before = match filter {
        Some(filter) => all.insert(id, filter),
        None => all.remove(&id),
    };
    known().replace(Arc::new(all));
    before
}

/// Says who looks for filters that nobody has registered. Only the first one counts.
pub fn search_with(search: Search) {
    _ = SEARCH.set(search);
}

/// The filter with this number, if there is one.
pub fn find(id: u16) -> Option<Arc<dyn Own>> {
    known().get().get(&id).cloned().or_else(|| {
        // Nobody holds the lock here, because this can take a while and register something.
        let found = SEARCH.get()?(id)?;
        register(id, Some(found.clone()));
        Some(found)
    })
}

/// The number of a registered filter with this name.
#[cfg_attr(not(feature = "python"), expect(dead_code, reason = "only Python calls filters by their names"))]
pub fn id_of(name: &str) -> Option<u16> {
    known().get().iter().find(|(_, filter)| filter.name() == name).map(|(&id, _)| id)
}
