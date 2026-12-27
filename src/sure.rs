//! Reads that are right although another program writes to the file at the same time.
//!
//! If a program cuts a file off while the system copies the end of it for somebody else, that end can be zeros, and nothing
//! says so. The program may also write the same bytes again at once, so that the file looks as if nothing had happened.
//! Only its times tell. After a change, whoever reads takes only what comes twice in a row. A file that grows because
//! somebody writes to it all the time can be read like this too. It takes about twice as long.

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::time::{SystemTime, UNIX_EPOCH};

use bolide_base::array::Shared;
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

/// A source whose reads are made sure while anybody wants that.
pub struct Sure<S> {
    pub source: S,
    pub careful: Arc<AtomicUsize>,
}

impl<S: Source> Source for Sure<S> {
    fn size(&self) -> u64 {
        self.source.size()
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        self.source.read_at(out, at)?;
        if self.careful.load(SeqCst) > 0 { read_again(&self.source, out, at) } else { Ok(()) }
    }

    fn view(&self, range: Range<u64>) -> Option<&[u8]> {
        self.source.view(range)
    }

    fn prepare(&self, range: Range<u64>) {
        self.source.prepare(range);
    }

    fn begin(&self, ranges: &[Range<u64>]) {
        self.source.begin(ranges);
    }

    fn version(&self) -> Option<Version> {
        self.source.version()
    }

    fn is_far(&self) -> bool {
        self.source.is_far()
    }

    fn whole(&self) -> Option<Shared> {
        self.source.whole()
    }
}

#[cfg(test)]
mod tests {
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
        let source = Sure { source: Torn(AtomicUsize::new(4)), careful: Arc::new(AtomicUsize::new(1)) };
        let mut bytes = vec![0; 3 * PIECE + 5];
        source.read_at(&mut bytes, 7).unwrap();
        assert!(bytes.iter().zip(7u64..).all(|(&byte, at)| byte == (at % 251) as u8 + 1));
        let error = Sure { source: Torn(AtomicUsize::new(1000)), careful: source.careful }.read_at(&mut bytes, 7);
        assert!(error.is_err());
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
