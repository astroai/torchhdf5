//! How often a file on slow storage lets somebody wait. Each wait counts, and not how many bytes come with it.

use std::ops::Range;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use bolide_base::array::Shared;
use bolide_base::{DType, Result, Source};
use torchhdf5::far::{Answer, FarFile, Part, Store, Wanted};
use torchhdf5::{Data, File, Options, Packing, Place, Split, Writer, load_many, whole};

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
    fn look(&self, range: &Range<u64>) -> (Option<Instant>, bool) {
        let soon = Instant::now() + Duration::from_millis(10);
        let mut pages = self.pages.lock().unwrap();
        let pages = &mut pages[range.start as usize / PAGE..(range.end as usize).div_ceil(PAGE)];
        let was_asked = pages.iter().all(Option::is_some);
        (pages.iter_mut().map(|page| *page.get_or_insert(soon)).max(), was_asked)
    }
}

impl Source for Distant {
    fn size(&self) -> u64 {
        self.bytes.len() as u64
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        let (until, was_asked) = self.look(&(at..at + out.len() as u64));
        if !was_asked {
            self.surprises.fetch_add(1, Ordering::Relaxed);
        }
        if let Some(until) = until {
            thread::sleep(until.saturating_duration_since(Instant::now()));
        }
        out.copy_from_slice(&self.bytes[at as usize..][..out.len()]);
        Ok(())
    }

    fn prepare(&self, range: Range<u64>) {
        assert!(range.end <= self.size(), "{range:?} of {}", self.size());
        self.look(&range);
    }
}

/// The same file on a server. Here each round of questions is a wait: those that somebody asks after an answer to one of
/// the round before.
struct Server(Arc<Distant>);

struct Late {
    file: Arc<Distant>,
    range: Range<usize>,
    round: usize,
}

impl Store for Server {
    fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Box<dyn Answer>>> {
        let round = self.0.surprises.load(Ordering::SeqCst);
        let answer = |wanted: &Wanted| {
            let Part::Between(start, end) = wanted.part else { panic!("{wanted:?}") };
            Box::new(Late { file: self.0.clone(), range: start as usize..end as usize, round }) as Box<dyn Answer>
        };
        Ok(wanted.iter().map(answer).collect())
    }

    fn size(&self) -> Result<u64> {
        Ok(self.0.size())
    }
}

impl Answer for Late {
    fn wait(self: Box<Self>) -> Result<Option<Shared>> {
        // Only the first one of a round waits.
        let _ = self.file.surprises.compare_exchange(self.round, self.round + 1, Ordering::SeqCst, Ordering::SeqCst);
        Ok(Some(Arc::new(self.file.bytes[self.range].to_vec())))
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
            let place = if is_far {
                Place::Far(Arc::new(FarFile::open(Arc::new(Server(source.clone()))).unwrap()))
            } else {
                Place::Near(source.clone())
            };
            let file = File::new(place, None, Options::default()).unwrap();
            work(&file);
            let waits = source.surprises.load(Ordering::Relaxed);
            assert!(waits <= most, "{waits} waits, and {most} are enough. Far away: {is_far}");
        };
        let check = |work: &dyn Fn(&Arc<File>)| check_most(MOST, work);
        let open = |file: &Arc<File>, name: &str| match file.root().get(name).unwrap() {
            Some(torchhdf5::Object::Dataset(dataset)) => dataset,
            _ => panic!("there is no {name}"),
        };
        let read = |file: &Arc<File>, name: &str, request: torchhdf5::Request| {
            let mut out = vec![0; request.count()];
            let ask = torchhdf5::Ask { column: 0, dtype: None };
            open(file, name).load_into(&mut out, &[request], ask, Some(4)).unwrap();
            out
        };
        // The begin of the file, and then its end with all structures.
        check_most(2, &|file| drop(open(file, "many/7/27")));
        for name in ["chunks", "flat"] {
            check(&|file| assert!(read(file, name, whole(&[4096, 4096])) == numbers));
            check(&|file| {
                let rows: Vec<u64> = (0..200).map(|i| i * 1009 % 4096).collect();
                let request = torchhdf5::Request::new(vec![
                    torchhdf5::Axis::of(&rows),
                    torchhdf5::Axis::Range { start: 0, count: 4096, step: 1 },
                ]);
                let expected: Vec<u8> =
                    rows.iter().flat_map(|&row| &numbers[row as usize * 4096..][..4096]).copied().collect();
                assert!(read(file, name, request) == expected);
            });
        }
        check(&|file| {
            let parts = open(file, "texts").load_all().unwrap();
            let torchhdf5::Values::Texts(texts) = &parts[0].values else { panic!() };
            assert!(texts.iter().enumerate().all(|(i, text)| text.len() == i % 700));
        });
        check(&|file| {
            let datasets: Vec<_> = file
                .root()
                .walk()
                .unwrap()
                .into_iter()
                .filter_map(|(path, object)| match object {
                    torchhdf5::Object::Dataset(dataset) if path.starts_with("many") => Some(dataset),
                    _ => None,
                })
                .collect();
            assert_eq!(load_many(&datasets, Some(4)).unwrap().len(), 300);
        });
    }
    std::fs::remove_file(path).unwrap();
}
