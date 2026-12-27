//! Reads that are right although another program writes to the file at the same time.
//!
//! If a program cuts a file off while the system copies the end of it for somebody else, that end can be zeros, and nothing
//! says so. The program may also write the same bytes again at once, so that the file looks as if nothing had happened.
//! Only its times tell. After a change, everything is read again, until nobody writes meanwhile, or until the same comes
//! for a while. So a file that grows because somebody writes to it all the time can be read like this too.

use std::cell::RefCell;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use bolide_base::steady;
use bolide_base::{Source, Version};

use crate::error::Result;

/// The times of files go on in steps of up to 10 ms, so a second change within a step looks like none.
const STEP_NS: i64 = 20_000_000;
/// Some file systems count in steps of 1 or 2 s.
const LONG_STEP_NS: i64 = 3_000_000_000;

/// Whether each change from now on gives a file another version than this one.
pub fn is_settled(version: &Version) -> bool {
    let Ok(now) = SystemTime::now().duration_since(UNIX_EPOCH) else { return false };
    let is_old = |time: i64| {
        let step = if time % 1_000_000_000 == 0 { LONG_STEP_NS } else { STEP_NS };
        // The clock of a server can be ahead of this one. Any time can be set that is far ahead, and no change gets it.
        (now.as_nanos() as i64).abs_diff(time) > step as u64
    };
    is_old(version.modified_ns) && is_old(version.changed_ns)
}

/// Reads bytes until nobody has written to the file meanwhile, as [`until_sure`] does it.
pub fn read_again(files: &[&fs::File], source: &dyn Source, out: &mut [u8], at: u64) -> Result<()> {
    let out = RefCell::new(out);
    until_sure(files, || source.read_at(&mut out.borrow_mut(), at), || steady::print(&**out.borrow()))
}

/// Calls `work`, which reads something from these files, until nobody has written to them meanwhile, or until the same
/// comes out for a while. `print` makes a number of what `work` has made, which two different results hardly ever share.
pub fn until_sure(files: &[&fs::File], mut work: impl FnMut() -> Result<()>, print: impl Fn() -> u64) -> Result<()> {
    steady::steady_by(|| steady::watch(files, &mut work), |()| print())
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::time::Duration;

    use super::*;

    #[test]
    fn work_is_done_until_nobody_writes_or_the_same_comes_out() {
        let path = std::env::temp_dir().join(format!("torchhdf5-sure-{}", std::process::id()));
        fs::write(&path, "some").unwrap();
        let file = fs::File::open(&path).unwrap();
        // Each try has one of these results, the last one again and again, and somebody writes to the file during those
        // above 9.
        let tries = |results: &[u64]| {
            std::thread::sleep(Duration::from_millis(100));
            let count = Cell::new(0);
            let result = || results[(count.get() - 1).min(results.len() - 1)];
            let work = || {
                count.set(count.get() + 1);
                if result() > 9 {
                    fs::write(&path, "other").unwrap();
                    // The clock for such times goes on in steps.
                    std::thread::sleep(Duration::from_millis(11));
                }
                Ok(())
            };
            until_sure(&[&file], work, result).unwrap();
            count.get()
        };
        assert_eq!(tries(&[1]), 1);
        assert_eq!(tries(&[10, 1]), 2);
        assert!(tries(&[10, 11]) >= 4);
        fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_time_says_enough_after_a_while() {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as i64 | 1;
        let at =
            |changed_ns, modified_ns| is_settled(&Version { device: 1, inode: 1, size: 1, modified_ns, changed_ns });
        let (second, year) = (1_000_000_000, 365 * 86400 * 1_000_000_000);
        assert!(at(now - second, now - second) && at(now - second, now + year));
        assert!(!at(now, now - second) && !at(now - second, now));
        // One second ago, or a little less, on a file system that counts in seconds.
        assert!(!at(now / second * second, now - second) && at((now / second - 5) * second, now - second));
    }
}
