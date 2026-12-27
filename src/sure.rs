//! Reads that are right although another program writes to the file at the same time.
//!
//! If a program cuts a file off while the system copies the end of it for somebody else, that end can be zeros, and nothing
//! says so. The program may also write the same bytes again at once, so that the file looks as if nothing had happened.
//! Only its times tell. After a change, everything is read again, until nobody writes meanwhile, or until the same comes
//! several times in a row. So a file that grows because somebody writes to it all the time can be read like this too.

use std::fs;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bolide_base::steady::{self, wait_for_write};
use bolide_base::{Error, Source, Version};

use crate::error::Result;

/// The times of files go on in steps of up to 10 ms, so a second change within a step looks like none.
const STEP_NS: i64 = 20_000_000;
/// Some file systems count in steps of 1 or 2 s.
const LONG_STEP_NS: i64 = 3_000_000_000;
/// So many bytes are compared at once. They fit into a cache.
const PIECE: usize = 64 << 10;
/// After so many different answers, nobody can say what is in the file.
const TRIES: usize = 100;
/// The same has to come out so often if the file has changed each time, or if a change may look like none.
const AFTER_CHANGE: usize = 3;
const IN_DOUBT: usize = 2;
/// How long to try.
const PATIENCE: Duration = Duration::from_secs(2);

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

/// Reads the same bytes again until the file gives the same ones twice in a row. `out` has what it gave the last time.
pub fn read_again(source: &dyn Source, out: &mut [u8], at: u64) -> Result<()> {
    let mut room = vec![0; out.len().min(PIECE)];
    for (out, at) in out.chunks_mut(PIECE).zip((at..).step_by(PIECE)) {
        let now = &mut room[..out.len()];
        let mut tries = 0;
        loop {
            source.read_at(now, at)?;
            if now == out {
                break;
            }
            out.copy_from_slice(now);
            tries += 1;
            if tries == TRIES {
                return Err(Error::File(format!(
                    "another program changes what is at byte {at} of the file all the time"
                )));
            }
        }
    }
    Ok(())
}

/// Calls `work`, which reads something from these files, until nobody has written to them meanwhile, or until the same
/// comes out several times in a row. `print` makes a number of what `work` has made, which two different results hardly
/// ever share.
pub fn until_sure(files: &[&fs::File], mut work: impl FnMut() -> Result<()>, print: impl Fn() -> u64) -> Result<()> {
    let now = || files.iter().map(|file| Version::now(file).ok()).collect::<Option<Vec<_>>>();
    let start = Instant::now();
    let (mut last, mut same) = (None, 0);
    loop {
        // The time of a file is that at which a call began to write to it. A long one could still be under way, and two
        // quick looks would see the same half of it.
        files.iter().for_each(|file| wait_for_write(file));
        let before = now();
        let made = work();
        let is_quiet = before.is_some() && now() == before;
        let is_settled = is_quiet && before.iter().flatten().all(is_settled);
        let found = made.as_ref().map_or_else(|error| steady::print(&error.to_string()), |()| print());
        same = if last == Some(found) { same + 1 } else { 1 };
        last = Some(found);
        if is_settled || same >= if is_quiet { IN_DOUBT } else { AFTER_CHANGE } {
            return made;
        }
        if start.elapsed() > PATIENCE {
            let text = "another program changes the file all the time, so nobody can say what is in it";
            return made.and_then(|()| Err(Error::File(text.into())));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};

    use super::*;

    /// Gives zeros for the last bytes in the first few reads.
    struct Torn(AtomicUsize);

    impl Source for Torn {
        fn size(&self) -> u64 {
            1 << 20
        }

        fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
            out.iter_mut().zip(at..).for_each(|(byte, at)| *byte = (at % 251) as u8 + 1);
            let times = self.0.load(SeqCst);
            if times > 0 {
                self.0.store(times - 1, SeqCst);
                let len = out.len();
                out[len - times..].fill(0);
            }
            Ok(())
        }
    }

    #[test]
    fn bytes_have_to_come_twice() {
        let torn = Torn(AtomicUsize::new(4));
        let mut bytes = vec![0; 3 * PIECE + 5];
        torn.read_at(&mut bytes, 7).unwrap();
        read_again(&torn, &mut bytes, 7).unwrap();
        assert!(bytes.iter().zip(7u64..).all(|(&byte, at)| byte == (at % 251) as u8 + 1));
        assert!(read_again(&Torn(AtomicUsize::new(1000)), &mut bytes, 7).is_err());
    }

    #[test]
    fn work_is_done_until_nobody_writes_or_the_same_comes_out() {
        let path = std::env::temp_dir().join(format!("torchhdf5-sure-{}", std::process::id()));
        fs::write(&path, "some").unwrap();
        let file = fs::File::open(&path).unwrap();
        // Each try has one of these results, and somebody writes to the file during those above 9.
        let tries = |results: &[u64], pause| {
            std::thread::sleep(Duration::from_millis(pause));
            let count = Cell::new(0);
            let work = || {
                count.set(count.get() + 1);
                if results[count.get() - 1] > 9 {
                    fs::write(&path, "other").unwrap();
                    // The clock for such times goes on in steps.
                    std::thread::sleep(Duration::from_millis(11));
                }
                Ok(())
            };
            until_sure(&[&file], work, || results[count.get() - 1]).unwrap();
            count.get()
        };
        assert_eq!(tries(&[1], 50), 1);
        assert_eq!(tries(&[10, 11, 11, 11], 50), 4);
        assert_eq!(tries(&[10, 1, 1], 50), 3);
        assert_eq!(tries(&[2, 3, 3], 0).min(2), 2);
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
