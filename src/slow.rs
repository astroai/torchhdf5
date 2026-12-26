//! Disks and networks that take a while to answer, such as the shared storage of a cluster. Who asks there for one
//! piece after the other waits for each of them, maybe 50 milliseconds. Asked for all at once, they arrive together.
//! A file on a disk nearby needs none of this, so all reads are timed, and it begins when one was slow.

use std::ops::Range;
use std::panic::resume_unwind;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use bolide_base::array::Shared;
use bolide_base::lock::Lock;
use bolide_base::{Source, Version};

use crate::error::Result;

/// So many bytes are asked for before somebody reads them, and in so many pieces at most.
pub const WINDOW: u64 = 128 << 20;
const MOST_PIECES: usize = 4096;
/// One thread asks for about so many bytes, and at most so many pieces, before another one may ask for the next ones.
const TURN: u64 = 8 << 20;
const MOST_IN_TURN: u64 = 64;
/// What lies closer together than this comes as one.
const GAP: u64 = 256 << 10;
/// In pieces from this size on, Linux reads ahead by itself.
const LONG: u64 = 512 << 10;
/// Linux reads no more than this for one question about most disks, and drops the rest of the question.
const QUESTION: u64 = 128 << 10;
/// So many threads wait at the same time, however few processors there are.
const MOST_WAITING: usize = 24;
/// So many reads count as slow after one that was, and all for so many milliseconds after they were very slow.
const AFTER: i32 = 64;
const WHILE: u64 = 2000;

/// A read that takes longer than this is slow, apart from half a nanosecond for each byte. A disk nearby has such reads
/// as well. Questions about bytes that are there cost up to a third of the time to list a file, so they end soon.
const SLOW: Duration = Duration::from_micros(50);
/// Where reads take longer than this on average, many threads should wait at the same time. One read of a disk nearby can
/// take a few milliseconds as well, so the last ones count together. Here, each byte may take 2 nanoseconds: a disk that
/// reads no more than 500 MB in a second makes nobody wait for its answer.
const VERY_SLOW: Duration = Duration::from_millis(1);
/// The average is about that of so many reads. One that takes longer than all of them may is enough.
const LAST: u64 = 8;
/// What takes less than this is no wait. Then the average stays 0, and no thread has to tell the others.
const NO_WAIT: Duration = Duration::from_micros(100);
/// A call that is quicker than this did not wait for anything.
const QUICK: Duration = Duration::from_micros(300);

fn now() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

/// How many reads are left for which something counts.
struct Left(AtomicI32);

impl Left {
    fn begin(&self) {
        self.0.store(AFTER, Ordering::Relaxed);
    }

    /// Without a change most of the time, so that threads do not wait for each other here.
    fn count(&self) {
        if self.is_some() {
            self.0.fetch_sub(1, Ordering::Relaxed);
        }
    }

    fn is_some(&self) -> bool {
        self.0.load(Ordering::Relaxed) > 0
    }
}

/// How long reads take lately.
struct Pace {
    /// The next reads that count as slow.
    slow: Left,
    /// The average that `VERY_SLOW` is about, in nanoseconds.
    wait: AtomicU64,
    /// Until when all count as very slow, in milliseconds of `now`.
    very_slow_until: AtomicU64,
}

/// All files share it, because it is only a hint.
static PACE: Pace = Pace::new();

impl Pace {
    const fn new() -> Self {
        Self { slow: Left(AtomicI32::new(0)), wait: AtomicU64::new(0), very_slow_until: AtomicU64::new(0) }
    }

    /// Notes how long a read of so many bytes took.
    fn note(&self, took: Duration, bytes: u64) {
        if took > SLOW + Duration::from_nanos(bytes / 2) {
            self.slow.begin();
        } else {
            self.slow.count();
        }
        let wait = took.saturating_sub(Duration::from_nanos(bytes.saturating_mul(2)));
        let wait = if wait < NO_WAIT { 0 } else { wait.as_nanos() as u64 };
        let before = self.wait.load(Ordering::Relaxed);
        if before > 0 || wait > 0 {
            let average = before - before.div_ceil(LAST) + wait / LAST;
            self.wait.store(average, Ordering::Relaxed);
            if average > VERY_SLOW.as_nanos() as u64 {
                self.very_slow_until.store(now() + WHILE, Ordering::Relaxed);
            }
        }
    }

    fn is_slow(&self) -> bool {
        self.slow.is_some() || self.is_very_slow()
    }

    /// Whether one of the last reads was, which may have been an accident.
    fn may_be_very_slow(&self) -> bool {
        self.wait.load(Ordering::Relaxed) > VERY_SLOW.as_nanos() as u64 / LAST || self.is_very_slow()
    }

    fn is_very_slow(&self) -> bool {
        let until = self.very_slow_until.load(Ordering::Relaxed);
        until > 0 && now() < until
    }
}

/// Whether somebody had to wait for a file lately.
pub fn is_slow() -> bool {
    PACE.is_slow()
}

/// Whether that took so long that many threads should wait at the same time, and that a megabyte would hardly have taken
/// longer than a few bytes.
pub fn is_very_slow() -> bool {
    PACE.is_very_slow()
}

/// A source that notes when a read takes longer than to copy the bytes from the memory of the system.
pub struct Timed<S>(pub S);

impl<S: Source> Source for Timed<S> {
    fn size(&self) -> u64 {
        self.0.size()
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        let start = Instant::now();
        self.0.read_at(out, at)?;
        PACE.note(start.elapsed(), out.len() as u64);
        Ok(())
    }

    fn view(&self, range: Range<u64>) -> Option<&[u8]> {
        self.0.view(range)
    }

    fn prepare(&self, range: Range<u64>) {
        for start in range.clone().step_by(QUESTION as usize) {
            self.0.prepare(start..range.end.min(start + QUESTION));
        }
    }

    fn version(&self) -> Option<Version> {
        self.0.version()
    }

    fn whole(&self) -> Option<Shared> {
        self.0.whole()
    }
}

/// Calls `work` with every number below `n`, on many threads as soon as one call takes a while, because all that they do
/// is to wait for the source. The answers are in order, and an error is the one of the first call that failed.
pub fn wait_for_all<T: Send>(n: usize, work: impl Fn(usize) -> Result<T> + Sync) -> Result<Vec<T>> {
    let mut found = vec![];
    while found.len() < n {
        let start = Instant::now();
        found.push(work(found.len())?);
        if start.elapsed() > QUICK {
            break;
        }
    }
    let (next, failed) = (AtomicUsize::new(found.len()), AtomicBool::new(false));
    let some = || {
        let mut answers = vec![];
        while !failed.load(Ordering::Relaxed) {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            let answer = work(i);
            failed.fetch_or(answer.is_err(), Ordering::Relaxed);
            answers.push((i, answer));
        }
        answers
    };
    let mut answers = thread::scope(|scope| {
        // Without more threads, there are fewer answers at the same time.
        let threads: Vec<_> = (1..(n - found.len()).min(MOST_WAITING))
            .map_while(|_| thread::Builder::new().spawn_scoped(scope, some).ok())
            .collect();
        let mut answers = some();
        for thread in threads {
            answers.extend(thread.join().unwrap_or_else(|panic| resume_unwind(panic)));
        }
        answers
    });
    answers.sort_unstable_by_key(|answer| answer.0);
    for (_, answer) in answers {
        found.push(answer?);
    }
    Ok(found)
}

/// Calls `work` for ranges, which come in order. Those that are close together become one.
pub struct Together<F: FnMut(Range<u64>)> {
    range: Range<u64>,
    work: F,
}

impl<F: FnMut(Range<u64>)> Together<F> {
    pub fn new(work: F) -> Self {
        Self { range: 0..0, work }
    }

    pub fn add(&mut self, range: Range<u64>) {
        if range.start >= self.range.start && range.start <= self.range.end.saturating_add(GAP) {
            if self.range.is_empty() {
                self.range.start = range.start;
            }
            self.range.end = self.range.end.max(range.end);
        } else {
            self.finish();
            self.range = range;
        }
    }

    pub fn finish(&mut self) {
        let range = std::mem::take(&mut self.range);
        if !range.is_empty() {
            (self.work)(range);
        }
    }
}

/// Calls its last argument with the ranges of a piece.
pub type Ranges<'a> = dyn Fn(usize, &mut dyn FnMut(Range<u64>)) + Sync + 'a;

/// The pieces of a source that threads read one after the other. While it is slow, they also ask for the next ones.
pub struct Soon<'a> {
    source: &'a dyn Source,
    ranges: &'a Ranges<'a>,
    count: usize,
    /// How many are asked for ahead of time, and by one thread at once.
    ahead: usize,
    turn: usize,
    /// Whether it is worth to ask in any case, and now.
    needed: (bool, fn() -> bool),
    /// The first piece that nobody has asked for.
    next: Lock<usize>,
}

impl<'a> Soon<'a> {
    /// All `count` pieces together have about so many bytes.
    pub fn new(source: &'a dyn Source, count: usize, bytes: u64, ranges: &'a Ranges<'a>) -> Self {
        Self::when((false, is_slow), source, count, bytes, ranges)
    }

    /// The same for pieces that somebody only copies, without other work between them. The system itself reads ahead
    /// in long ones. On a quick disk, bytes that come long before they are needed only leave the caches again.
    pub fn of_copies(source: &'a dyn Source, count: usize, bytes: u64, ranges: &'a Ranges<'a>) -> Self {
        let is_long = bytes / count.max(1) as u64 >= LONG;
        // If there is a doubt, the questions come before the first piece. Later, Linux forgets those about folders that
        // are programs (FUSE).
        let needed: (bool, fn() -> bool) =
            if is_long { (PACE.may_be_very_slow(), is_very_slow) } else { (false, is_slow) };
        Self::when(needed, source, count, bytes, ranges)
    }

    fn when(
        needed: (bool, fn() -> bool),
        source: &'a dyn Source,
        count: usize,
        bytes: u64,
        ranges: &'a Ranges<'a>,
    ) -> Self {
        let mean = (bytes / count.max(1) as u64).max(1);
        let (ahead, turn) = ((WINDOW / mean) as usize, (TURN / mean).clamp(1, MOST_IN_TURN) as usize);
        Self { source, ranges, count, ahead: ahead.clamp(1, MOST_PIECES), turn, needed, next: Lock::default() }
    }

    /// Who is about to read this piece asks for it, because even one read of a long piece can become many short ones, and
    /// for others that come after it.
    pub fn ask(&self, piece: usize) {
        while self.needed.0 || (self.needed.1)() {
            let mine = {
                let mut next = self.next.lock();
                let start = (*next).max(piece);
                let end = self.count.min(piece + 1 + self.ahead);
                // Not one by one, whenever the window moves on by one piece.
                if start >= end || start > piece && end < self.count && end - start < self.turn {
                    return;
                }
                *next = end.min(start + self.turn);
                start..*next
            };
            let mut together = Together::new(|range| self.source.prepare(range));
            for piece in mine {
                (self.ranges)(piece, &mut |range| together.add(range));
            }
            together.finish();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::{Data, File, Options, Packing, Place, Remote, Split, Writer, load_many, whole};
    use bolide_base::DType;

    /// A file on a disk that takes 10 milliseconds to answer, in pages, as the memory of the system has them.
    struct Distant {
        bytes: Vec<u8>,
        /// When each page is here, or None if nobody has asked for it.
        pages: Mutex<Vec<Option<Instant>>>,
        /// How many reads wanted something that nobody had asked for before. Each of them is a wait of its own.
        surprises: AtomicUsize,
    }

    const PAGE: usize = 4096;

    impl Distant {
        fn new(path: &PathBuf) -> Arc<Self> {
            let bytes = std::fs::read(path).unwrap();
            let pages = Mutex::new(vec![None; bytes.len().div_ceil(PAGE)]);
            Arc::new(Self { bytes, pages, surprises: AtomicUsize::new(0) })
        }

        /// The answer is when the last page is here, and whether somebody asked for all of them before.
        fn ask(&self, range: &Range<u64>) -> (Option<Instant>, bool) {
            let soon = Instant::now() + Duration::from_millis(10);
            let mut pages = self.pages.lock().unwrap();
            let pages = &mut pages[range.start as usize / PAGE..(range.end as usize).div_ceil(PAGE)];
            let was_asked = pages.iter().all(Option::is_some);
            (pages.iter_mut().map(|page| *page.get_or_insert(soon)).max(), was_asked)
        }

        fn read(&self, ranges: &[Range<u64>]) {
            let answers: Vec<_> = ranges.iter().map(|range| self.ask(range)).collect();
            if answers.iter().any(|answer| !answer.1) {
                self.surprises.fetch_add(1, Ordering::Relaxed);
            }
            if let Some(until) = answers.iter().filter_map(|answer| answer.0).max() {
                thread::sleep(until.saturating_duration_since(Instant::now()));
            }
        }
    }

    impl Source for Distant {
        fn size(&self) -> u64 {
            self.bytes.len() as u64
        }

        fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
            let range = at..at + out.len() as u64;
            self.read(std::slice::from_ref(&range));
            out.copy_from_slice(&self.bytes[at as usize..][..out.len()]);
            Ok(())
        }

        fn prepare(&self, range: Range<u64>) {
            assert!(range.end <= self.size() && range.end - range.start <= QUESTION, "{range:?} of {}", self.size());
            self.ask(&range);
        }
    }

    impl Remote for Distant {
        fn read_many(&self, ranges: &[Range<u64>]) -> Result<Vec<Vec<u8>>> {
            self.read(ranges);
            Ok(ranges.iter().map(|range| self.bytes[range.start as usize..range.end as usize].to_vec()).collect())
        }
    }

    /// A file with many of everything, and what is in it.
    fn file(name: &str) -> (PathBuf, Vec<u8>) {
        let path = std::env::temp_dir().join(format!("torchhdf5-slow-{}-{name}.h5", std::process::id()));
        let mut dice = 1u64;
        let numbers: Vec<u8> = std::iter::repeat_with(|| {
            dice = dice.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (dice >> 56) as u8
        })
        .take(16 << 20)
        .collect();
        let mut file = Writer::create(&path, true, None).unwrap();
        let data = Data::Numbers(DType::UInt8, &numbers);
        let chunks = Packing { split: Split::Into(vec![1, 4096]), ..Packing::default() };
        file.write("chunks", data, &[4096, 4096], &chunks).unwrap();
        file.write("flat", data, &[4096, 4096], &Packing::default()).unwrap();
        let texts: Vec<String> = (0..20_000).map(|i| "x".repeat(i % 700)).collect();
        let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
        file.write("texts", Data::Texts(&texts), &[20_000], &Packing::default()).unwrap();
        for i in 0..300 {
            let some = Data::Numbers(DType::UInt8, &numbers[i * 20_000..][..20_000]);
            file.write(&format!("many/{}/{i}", i % 20), some, &[20_000], &Packing::default()).unwrap();
        }
        file.finish().unwrap();
        (path, numbers)
    }

    #[test]
    fn many_questions_are_one_wait() {
        /// The threads may begin with one each, and structures lead to others.
        const MOST: usize = 8;
        let (path, numbers) = file("waits");
        for is_far in [false, true] {
            let check_most = |most: usize, work: &dyn Fn(&Arc<File>)| {
                let source = Distant::new(&path);
                let place = if is_far { Place::Far(source.clone()) } else { Place::Near(source.clone()) };
                let file = File::new(place, None, Options::default()).unwrap();
                work(&file);
                let waits = source.surprises.load(Ordering::Relaxed);
                assert!(waits <= most, "{waits} waits, and {most} are enough. Far away: {is_far}");
            };
            let check = |work: &dyn Fn(&Arc<File>)| check_most(MOST, work);
            let open = |file: &Arc<File>, name: &str| match file.root().get(name).unwrap() {
                Some(crate::Object::Dataset(dataset)) => dataset,
                _ => panic!("there is no {name}"),
            };
            let read = |file: &Arc<File>, name: &str, request: crate::Request| {
                let mut out = vec![0; request.count()];
                let ask = crate::Ask { column: 0, dtype: None };
                open(file, name).load_into(&mut out, &[request], ask, Some(4)).unwrap();
                out
            };
            // The begin of the file, and then its end with all structures.
            check_most(2, &|file| drop(open(file, "many/7/27")));
            for name in ["chunks", "flat"] {
                check(&|file| assert!(read(file, name, whole(&[4096, 4096])) == numbers));
                check(&|file| {
                    let rows: Vec<u64> = (0..200).map(|i| i * 1009 % 4096).collect();
                    let request = crate::Request::new(vec![
                        crate::Axis::of(&rows),
                        crate::Axis::Range { start: 0, count: 4096, step: 1 },
                    ]);
                    let expected: Vec<u8> =
                        rows.iter().flat_map(|&row| &numbers[row as usize * 4096..][..4096]).copied().collect();
                    assert!(read(file, name, request) == expected);
                });
            }
            check(&|file| {
                let parts = open(file, "texts").load_all().unwrap();
                let crate::Values::Texts(texts) = &parts[0].values else { panic!() };
                assert!(texts.iter().enumerate().all(|(i, text)| text.len() == i % 700));
            });
            check(&|file| {
                let datasets: Vec<_> = file
                    .root()
                    .walk()
                    .unwrap()
                    .into_iter()
                    .filter_map(|(path, object)| match object {
                        crate::Object::Dataset(dataset) if path.starts_with("many") => Some(dataset),
                        _ => None,
                    })
                    .collect();
                assert_eq!(load_many(&datasets, Some(4)).unwrap().len(), 300);
            });
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn one_slow_read_is_an_accident() {
        let pace = Pace::new();
        let note = |took, times| (0..times).for_each(|_| pace.note(took, 0));
        let quick = SLOW / 2;
        note(quick, 10);
        assert!(!pace.is_slow());
        for took in [SLOW * 2, VERY_SLOW * 5] {
            note(took, 1);
            assert!(pace.is_slow() && !pace.is_very_slow());
            assert_eq!(pace.may_be_very_slow(), took > VERY_SLOW);
            note(quick, AFTER - 1);
            assert!(pace.is_slow());
            note(quick, 1);
            assert!(!pace.is_slow() && !pace.may_be_very_slow());
        }
        // What the shared storage of a cluster takes is enough at once.
        note(VERY_SLOW * 13, 1);
        assert!(pace.is_very_slow());
        note(quick, 10 * AFTER);
        assert!(pace.is_slow() && pace.is_very_slow() && pace.wait.load(Ordering::Relaxed) == 0);
        // Less than that is enough after a few reads.
        let pace = Pace::new();
        let reads = (1..100).find(|_| {
            pace.note(VERY_SLOW * 2, 0);
            pace.is_very_slow()
        });
        assert!((2..=8).contains(&reads.unwrap()), "{reads:?}");
        // A disk that reads 800 MB in a second, with a hiccup now and then.
        let pace = Pace::new();
        for i in 0..100 {
            pace.note(Duration::from_micros(if i % 30 == 0 { 9_000 } else { 2_500 }), 2 << 20);
            assert!(pace.is_slow() && !pace.is_very_slow());
        }
    }

    #[test]
    fn answers_are_in_order_and_the_first_error_counts() {
        assert_eq!(wait_for_all(1000, Ok).unwrap(), (0..1000).collect::<Vec<_>>());
        // All but the first 7 calls wait for each other, which only many threads can do.
        let many = std::sync::Barrier::new(MOST_WAITING);
        let wait = |i| {
            match i {
                6 => thread::sleep(2 * QUICK),
                7.. => drop(many.wait()),
                _ => {}
            }
            Ok(i)
        };
        let n = 7 + 5 * MOST_WAITING;
        assert_eq!(wait_for_all(n, wait).unwrap(), (0..n).collect::<Vec<_>>());
        assert!(wait_for_all(0, Ok).unwrap().is_empty());
        let failed = wait_for_all(1000, |i| if i % 100 == 7 { crate::error::damaged(format!("{i}")) } else { Ok(i) });
        assert!(failed.unwrap_err().to_string().contains('7'));
    }

    #[test]
    fn close_ranges_become_one() {
        let mut found = vec![];
        let mut together = Together::new(|range| found.push(range));
        for range in [0..0, 5..10, 10..20, 7..9, 1000..1001, 1 << 30..(1 << 30) + 1, 3..4, 1 << 30..1 << 31] {
            together.add(range);
        }
        together.finish();
        assert_eq!(found, [5..1001, 1 << 30..(1 << 30) + 1, 3..4, 1 << 30..1 << 31]);
    }
}
