//! Reads that are right although another program writes to the file at the same time.
//!
//! If a program cuts a file off while the system copies the end of it for somebody else, that end can be zeros, and nothing
//! says so. The program may also write the same bytes again at once, so that the file looks as if nothing had happened.
//! Only its times tell. After a change, everything is read again, until nobody writes meanwhile, or until the same comes
//! for a while. So a file that grows because somebody writes to it all the time can be read like this too.

use std::cell::RefCell;
use std::fs;
use std::time::{Duration, Instant};

use bolide_base::{Source, steady};

use crate::error::{Error, Result};

/// So long, somebody waits for the same answer twice in a row.
const PATIENCE: Duration = Duration::from_secs(2);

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

/// Calls `work`, which reads everything itself, until the same comes out twice in a row. This is for a file that somebody
/// writes to while its times say nothing about it. One write is complete before the next read, so an answer is wrong only
/// if it comes out of several of them, and then the next one is another.
pub fn same_twice<T>(mut work: impl FnMut() -> Result<T>, print: impl Fn(&T) -> u64) -> Result<T> {
    let (start, mut last) = (Instant::now(), None);
    loop {
        let made = work();
        let now = match &made {
            Ok(made) => Ok(print(made)),
            Err(error) => Err(steady::print(error.text())),
        };
        if last == Some(now) {
            return made;
        }
        if last.is_some() && start.elapsed() > PATIENCE {
            let text = "another program changes the file all the time, so nobody can say what is in it";
            return Err(Error::File(text.into()));
        }
        last = Some(now);
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::time::Duration;

    use super::*;

    #[test]
    fn the_same_comes_out_twice_in_a_row() {
        let tries = |results: &[Result<u64, &str>]| {
            let count = Cell::new(0);
            let work = || {
                count.set(count.get() + 1);
                results[count.get() - 1].map_err(|text| Error::File(text.into()))
            };
            (same_twice(work, |&made| made).ok(), count.get())
        };
        assert_eq!(tries(&[Ok(1), Ok(1)]), (Some(1), 2));
        assert_eq!(tries(&[Ok(1), Ok(2), Err("no"), Ok(1), Ok(2), Ok(2)]), (Some(2), 6));
        assert_eq!(tries(&[Ok(1), Err("no"), Err("other"), Err("other")]), (None, 4));
        let count = Cell::new(0);
        let work = || Ok(count.replace(count.get() + 1));
        assert!(same_twice(work, |&made| made).unwrap_err().text().contains("all the time"));
    }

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
}
