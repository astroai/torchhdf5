//! Reads that are right although another program writes to the file at the same time.
//!
//! If a program cuts a file off while the system copies the end of it for somebody else, that end can be zeros, and nothing
//! says so. The program may also write the same bytes again at once, so that the file looks as if nothing had happened.
//! Only its times tell. After a change, everything is read again, until nobody writes meanwhile, or until the same comes
//! for a while. So a file that grows because somebody writes to it all the time can be read like this too.

use std::cell::RefCell;
use std::fs;
use std::hint;
use std::thread;
use std::time::{Duration, Instant};

use bolide_base::{Source, steady};

use crate::error::{Error, Result};

/// So long, somebody waits for the same answer twice in a row.
const PATIENCE: Duration = Duration::from_secs(2);
/// An error has to come so often in a row to be right although the file changes, and for so long. If it takes long to look,
/// a few times are enough.
const OFTEN: (u32, Duration) = (12, Duration::from_millis(20));
const FEW: (u32, Duration) = (3, Duration::from_secs(1));
/// After so many tries that were for nothing, each one waits for this part of the time that all have taken.
const PAUSE: u32 = 16;
/// Nobody waits longer to get out of step with the writes.
const STEP: Duration = Duration::from_millis(2);
/// The system needs about as long to wake a thread, so it does not sleep for less. On Windows, that is a lot longer than most
/// looks take. To give the processor away for a moment takes even longer there, if others have much to do.
const NAP: Duration = Duration::from_micros(if cfg!(windows) { 1000 } else { 50 });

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
/// writes to while its times say nothing about it. Mostly, one write is complete before the next read, so an answer is wrong
/// only if it comes out of several of them, and then the next one is another. Nobody notices a write that takes so long that
/// both looks see the same half of it.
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
            return Err(changes_all_the_time());
        }
        last = Some(now);
    }
}

pub fn changes_all_the_time() -> Error {
    Error::File("another program changes the file all the time, so nobody can say what is in it".into())
}

/// How much somebody does to read a file that another program changes.
pub struct Effort {
    start: Instant,
    last: Instant,
    tries: u32,
    /// The error that came last, how often in a row, and since when.
    error: Option<(u64, u32, Instant)>,
}

impl Effort {
    pub fn new() -> Self {
        let now = Instant::now();
        Self { start: now, last: now, tries: 0, error: None }
    }

    /// Whether the same error has come so often that it does not come from a change that is under way.
    pub fn is_sure_of(&mut self, error: &Error) -> bool {
        let print = steady::print(error.text());
        let (_, count, since) = self.error.filter(|known| known.0 == print).unwrap_or((print, 0, Instant::now()));
        self.error = Some((print, count + 1, since));
        [OFTEN, FEW].iter().any(|(times, span)| count + 1 >= *times && since.elapsed() >= *span)
    }

    /// Before everything is read anew. This is an error if it has gone on for too long.
    pub fn begin_again(&mut self) -> Result<()> {
        self.tries += 1;
        if self.tries >= FEW.0 {
            if self.start.elapsed() > PATIENCE {
                return Err(changes_all_the_time());
            }
            thread::sleep(self.start.elapsed() / PAUSE);
        }
        self.lose_step();
        Ok(())
    }

    /// How much time the last look has taken, if it ends now.
    pub fn last_took(&self) -> Duration {
        self.last.elapsed()
    }

    /// Waits for any time up to twice the one that the last look has taken, so that the looks do not keep step with the
    /// writes and see the same half of each.
    pub fn lose_step(&mut self) {
        let most = (2 * self.last_took()).min(STEP);
        let any = Duration::from_nanos(steady::print(&self.start.elapsed()) % most.as_nanos().max(1) as u64);
        let now = Instant::now();
        if any > NAP {
            thread::sleep(any);
        }
        while now.elapsed() < any {
            hint::spin_loop();
        }
        self.last = Instant::now();
    }

    /// The same, but it takes so long that the other program can mostly end a write in which it has to wait itself.
    pub fn rest(&mut self) {
        thread::sleep(NAP);
        self.lose_step();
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
    fn an_error_is_sure_if_it_comes_again_and_again() {
        let error = |text: &str| Error::File(text.into());
        let mut effort = Effort::new();
        // Where a pause takes longer than asked for, the last of so many looks is enough.
        let mut tries = 1;
        while !effort.is_sure_of(&error("one")) {
            tries += 1;
            thread::sleep(Duration::from_millis(1));
        }
        assert!(tries >= OFTEN.0, "{tries}");
        assert!(
            effort.is_sure_of(&error("one")) && !effort.is_sure_of(&error("two")) && !effort.is_sure_of(&error("one"))
        );
        effort.error = effort.error.map(|(print, _, since)| (print, 2, since - FEW.1));
        assert!(effort.is_sure_of(&error("one")));
    }

    #[test]
    fn nobody_begins_again_for_ever() {
        let mut effort = Effort::new();
        assert!((0..5).all(|_| effort.begin_again().is_ok()));
        effort.start -= PATIENCE;
        assert!(effort.begin_again().unwrap_err().text().contains("all the time"));
        // Whoever has needed that long for the first look gets some more of them.
        let mut effort = Effort { start: Instant::now() - PATIENCE, ..Effort::new() };
        assert_eq!((0..5).take_while(|_| effort.begin_again().is_ok()).count() as u32, FEW.0 - 1);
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
            let done = until_sure(&[&file], work, result);
            (done, count.get())
        };
        assert!(matches!(tries(&[1]), (Ok(()), 1)));
        assert!(matches!(tries(&[10, 1]), (Ok(()), 2)));
        let start = Instant::now();
        let (done, count) = tries(&[10, 11]);
        // macOS and Windows can make pauses that are a lot longer than they should be, and then the time is over first.
        let is_over = |error: Error| {
            !cfg!(target_os = "linux") && start.elapsed() >= PATIENCE && error.text() == changes_all_the_time().text()
        };
        assert!(count >= 4 && done.err().is_none_or(is_over), "{count} tries in {:?}", start.elapsed());
        fs::remove_file(&path).unwrap();
    }
}
