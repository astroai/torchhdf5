//! Reads that go past the page cache. A process does that only once it has read more than the memory can hold, so this
//! one says that it has.
#![cfg(target_os = "linux")]

use std::path::Path;
use std::process::Command;

use bolide_base::DType;
use bolide_base::direct::{read_through_everything, seems_cached};
use torchhdf5::{Ask, Axis, Codec, Data, File, Object, Options, Packing, Request, Split, Writer, whole};

const ROWS: usize = 3000;
const ACROSS: usize = 5000;

/// Has the system forget what it knows about a file. The answer is false if it does not.
fn forget(path: &Path) -> bool {
    let of = format!("of={}", path.display());
    let options = ["if=/dev/null", &of, "oflag=nocache", "conv=notrunc,fdatasync", "count=0", "status=none"];
    let is_done = Command::new("dd").args(options).status().is_ok_and(|status| status.success());
    let file = std::fs::File::open(path).unwrap();
    let size = file.metadata().unwrap().len();
    is_done && seems_cached(&file, std::slice::from_ref(&(0..size))) == Some(false)
}

/// The numbers have some noise, so that they take room when they are packed.
fn numbers() -> Vec<u8> {
    (0..ROWS * ACROSS).map(|i| ((i * i % 251 * (i / ACROSS + 1)) >> 7) as u8).collect()
}

fn write(path: &Path) {
    let numbers = numbers();
    let data = Data::Numbers(DType::UInt8, &numbers);
    let mut file = Writer::create(path, true, None).unwrap();
    let chunks = |codec| Packing { split: Split::Into(vec![64, 1250]), codec, ..Packing::default() };
    for (name, packing) in
        [("flat", Packing::default()), ("chunks", chunks(None)), ("gzip", chunks(Some(Codec::Gzip(1))))]
    {
        file.write(name, data, &[ROWS, ACROSS], &packing).unwrap();
    }
    file.finish().unwrap();
}

fn read(path: &Path, name: &str, is_whole: bool, threads: usize) {
    let (request, expected) = if is_whole {
        (whole(&[ROWS as u64, ACROSS as u64]), numbers())
    } else {
        let axes = [(100, 2500), (7, 4000)].map(|(start, count)| Axis::Range { start, count, step: 1 });
        let rows = numbers();
        let rows = rows.chunks(ACROSS).skip(100).take(2500);
        (Request::new(axes.into()), rows.flat_map(|row| &row[7..4007]).copied().collect())
    };
    read_through_everything();
    let file = File::open(path, Options::default()).unwrap();
    let Some(Object::Dataset(dataset)) = file.root().get(name).unwrap() else { panic!("no {name}") };
    let mut out = vec![0; expected.len()];
    dataset.load_into(&mut out, &[request], Ask { column: 0, dtype: None }, Some(threads)).unwrap();
    assert!(out == expected);
}

/// Each case is a new process, because a slow disk only gets one chance to be quick.
#[test]
fn cold_data_past_the_page_cache_is_the_same() {
    const CASE: &str = "TORCHHDF5_COLD_CASE";
    if let Ok(case) = std::env::var(CASE) {
        let [path, name, is_whole, threads] = case.split(',').collect::<Vec<_>>()[..] else { panic!("{case}") };
        return read(Path::new(path), name, is_whole == "true", threads.parse().unwrap());
    }
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("cold-{}.h5", std::process::id()));
    write(&path);
    for name in ["flat", "chunks", "gzip"] {
        for (is_whole, threads) in [(true, 1), (true, 4), (false, 1), (false, 4)] {
            if !forget(&path) {
                break; // This file system has everything in memory.
            }
            let case = format!("{},{name},{is_whole},{threads}", path.display());
            let itself = std::env::current_exe().unwrap();
            let done = Command::new(itself).arg("--nocapture").env(CASE, &case).output().unwrap();
            assert!(done.status.success(), "{case}: {}", String::from_utf8_lossy(&done.stderr));
            print!("{}", String::from_utf8_lossy(&done.stderr));
        }
    }
    std::fs::remove_file(path).unwrap();
}
