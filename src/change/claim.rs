//! Who changes a file. Locks of the system keep other programs away, and those with the HDF5 library use the same ones.

use std::fs::{File, TryLockError};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use bolide_base::lock::{self, Lock};

use crate::error::{Error, Result};

/// The number of the system for something that somebody else has. Only the texts of its errors have a place for it.
const BUSY: i32 = libc::EAGAIN;

/// A file, by the numbers that the system has for it.
type Identity = (u64, u64);

/// The files that this process changes, with the number of the process. A child begins with the list of its parent.
static CLAIMS: Lock<Vec<(u32, Identity)>> = Lock::new(vec![]);

/// Whether locks are of any use. Some file systems have none, or let everybody wait for them. For these, the HDF5 library
/// knows this variable too.
fn has_locks(are_wanted: bool) -> bool {
    let choice = std::env::var("HDF5_USE_FILE_LOCKING");
    are_wanted && !choice.is_ok_and(|choice| choice == "0" || choice.eq_ignore_ascii_case("false"))
}

/// A file that only this process changes, and only for one owner, until this is gone.
pub struct Claim {
    pub disk: Arc<File>,
    own: (u32, Identity),
}

impl Claim {
    /// It is an error if somebody changes the file already.
    pub fn new(disk: File, path: &Path, with_lock: bool) -> Result<Self> {
        let own = (lock::process(), identity(&disk, path)?);
        let mut claims = CLAIMS.lock();
        if claims.contains(&own) {
            return Err(busy(path));
        }
        claims.push(own);
        drop(claims);
        let claim = Self { disk: Arc::new(disk), own };
        if has_locks(with_lock) && is_locked(&claim.disk) { Err(busy(path)) } else { Ok(claim) }
    }

    /// Lets others read the file, while they still cannot change it.
    pub fn share(&self) {
        // If this was locked, it still is afterwards.
        _ = self.disk.try_lock_shared();
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        // A child has a copy of what its parent has, and the lock is that of the parent.
        if self.own.0 == lock::process() {
            // Without locks, there is none.
            _ = self.disk.unlock();
            CLAIMS.lock().retain(|claim| *claim != self.own);
        }
    }
}

fn is_locked(disk: &File) -> bool {
    for _ in 0..5 {
        // There are other errors, from file systems without locks.
        if !matches!(disk.try_lock(), Err(TryLockError::WouldBlock)) {
            return false;
        }
        // Somebody may only be looking, as in `is_claimed`.
        std::thread::sleep(Duration::from_millis(1));
    }
    true
}

/// Opens a file so that nobody can change it until the answer is closed. It is an error if somebody else does so now. Without
/// locks, and for a file that this process changes itself, there is no answer.
#[cfg_attr(not(feature = "python"), expect(dead_code, reason = "only the module that is like h5py wants this"))]
pub fn keep(path: &Path) -> Result<Option<File>> {
    if !has_locks(true) {
        return Ok(None);
    }
    let disk = File::open(path).map_err(|error| Error::io(path, &error))?;
    if is_claimed(&disk, path, true) {
        return Err(busy(path));
    }
    Ok(disk.try_lock_shared().is_ok().then_some(disk))
}

fn busy(path: &Path) -> Error {
    with_number(path, "another program has this file open, or this one has it open a second time")
}

fn with_number(path: &Path, text: &str) -> Error {
    Error::File(format!("{}: {text} (os error {BUSY})", path.display()))
}

/// It is an error if somebody changes the file who could leave a part of it half done for a while.
pub fn check(disk: &File, path: &Path, with_lock: bool) -> Result<()> {
    if !is_claimed(disk, path, with_lock) {
        return Ok(());
    }
    let text = "another program has this file open to write, so what is in it may be incomplete. It can be read with \
                while_written=True";
    Err(with_number(path, text))
}

/// Whether somebody else changes the file. This library never leaves anything half done, so nothing has to be said about
/// files that this process changes itself.
fn is_claimed(disk: &File, path: &Path, with_lock: bool) -> bool {
    if !has_locks(with_lock) {
        return false;
    }
    if matches!(disk.try_lock_shared(), Err(TryLockError::WouldBlock)) {
        return !identity(disk, path).is_ok_and(|own| CLAIMS.lock().iter().any(|(_, file)| *file == own));
    }
    _ = disk.unlock();
    false
}

#[cfg(unix)]
fn identity(disk: &File, path: &Path) -> Result<Identity> {
    use std::os::unix::fs::MetadataExt;
    let about = disk.metadata().map_err(|error| Error::io(path, &error))?;
    Ok((about.dev(), about.ino()))
}

/// The standard library does not tell the numbers here, so this is one for the path.
#[cfg(not(unix))]
fn identity(_: &File, path: &Path) -> Result<Identity> {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    path.canonicalize().map_err(|error| Error::io(path, &error))?.hash(&mut hasher);
    Ok((hasher.finish(), 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_changes_a_file_and_others_wait() {
        let path = std::env::temp_dir().join(format!("torchhdf5-claim-{}", std::process::id()));
        let open = || File::options().create(true).truncate(false).read(true).write(true).open(&path).unwrap();
        for with_lock in [true, false] {
            let one = Claim::new(open(), &path, with_lock).unwrap();
            let error = Claim::new(open(), &path, with_lock).err().unwrap();
            assert!(error.text().ends_with(&format!("(os error {BUSY})")));
            // It is this process that changes it.
            assert!(!is_claimed(&open(), &path, with_lock));
            drop(one);
            Claim::new(open(), &path, with_lock).unwrap();
        }
        // As if another program did.
        let other = open();
        other.try_lock().unwrap();
        assert!(is_claimed(&open(), &path, true) && !is_claimed(&open(), &path, false));
        assert!(Claim::new(open(), &path, true).is_err() && keep(&path).is_err());
        other.unlock().unwrap();
        // While somebody else reads it, nobody changes it, and more can read it.
        let kept = keep(&path).unwrap();
        assert!(Claim::new(open(), &path, true).is_err() && !is_claimed(&open(), &path, true));
        drop(kept);
        let one = Claim::new(open(), &path, true).unwrap();
        one.share();
        assert!(matches!(open().try_lock(), Err(TryLockError::WouldBlock)) && open().try_lock_shared().is_ok());
        drop(one);
        std::fs::remove_file(&path).unwrap();
    }
}
