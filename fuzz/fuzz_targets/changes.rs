//! Changes a damaged file, and reads all of it again. What the last bytes of the input say is what happens to the rest,
//! which is the file. Checksums count as right here. With `SHOW=1`, it tells what it does.

#![no_main]

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use libfuzzer_sys::fuzz_target;
use torchhdf5::{
    Axis, Codec, Copying, DType, Data, Dataset, File, Group, Object, Order, Packing, Request, Result, Split, Target,
};

#[path = "../everything.rs"]
mod everything;

use everything::{everything, options};

/// So many bytes at the end say what happens, in steps of four.
const STEPS: usize = 32;
/// No shape gets longer than this.
const LONG: u64 = 3000;

#[derive(Debug)]
struct Step {
    kind: u8,
    one: u8,
    two: u8,
    three: u8,
}

impl Step {
    /// One of several things.
    fn pick<'a, T>(&self, things: &'a [T]) -> Option<&'a T> {
        things.get(usize::from(self.one) % things.len().max(1))
    }

    fn name(&self) -> String {
        // Sometimes long, and sometimes the same as another one.
        "name".repeat(usize::from(self.three % 40)) + &(self.two % 8).to_string()
    }

    fn shape(&self, shape: &[u64]) -> Vec<u64> {
        let change = |(axis, &length): (usize, &u64)| match (axis, self.three % 5) {
            (0, _) => u64::from(self.two) * 9 % LONG,
            (_, 0) => (length / 2).min(LONG),
            (_, 1) => length.saturating_add(3).min(LONG),
            _ => length,
        };
        shape.iter().enumerate().map(change).collect()
    }
}

/// Some elements of a dataset, all from the same bytes.
fn write(dataset: &Dataset, step: &Step) -> Result<()> {
    let axes = dataset.about.shape().iter().map(|&length| Axis::Range {
        start: length * u64::from(step.two) / 256,
        step: 1 + u64::from(step.three % 3),
        count: (length > 0).into(),
    });
    let axes: Vec<Axis> = axes.collect();
    let (count, size) = (axes.iter().map(Axis::count).product::<usize>(), dataset.about.datatype.size);
    let bytes = vec![step.three; count * size.min(1 << 16)];
    let data = if step.two & 1 == 0 { Data::Numbers(DType::UInt8, &bytes[..count]) } else { Data::Raw(size, &bytes) };
    dataset.write(&Request::new(axes), &data, None)
}

fn make(root: &Group, step: &Step) -> Result<()> {
    let numbers = vec![step.three; usize::from(step.one) + 1];
    let is_split = step.two & 16 != 0;
    let packing = Packing {
        codec: (step.two & 32 != 0).then_some(Codec::Gzip(1)),
        split: if is_split { Split::Into(vec![1 + usize::from(step.three)]) } else { Split::IfNeeded },
        checksum: is_split && step.two & 64 != 0,
        most: (step.two & 128 != 0).then(|| vec![None]),
        ..Packing::default()
    };
    root.make_dataset(&step.name(), Some(Data::Numbers(DType::UInt8, &numbers)), &[numbers.len()], &packing).map(drop)
}

fn change(file: &Arc<File>, step: &Step) -> Result<()> {
    let root = file.root();
    let mut objects = root.walk()?;
    objects.truncate(200);
    objects.push((String::new(), Object::Group(root.clone())));
    let Some((path, object)) = step.pick(&objects) else { return Ok(()) };
    let attributes = match object {
        Object::Group(group) => group.attributes(),
        Object::Dataset(dataset) => dataset.attributes(),
        Object::Datatype(named) => named.attributes(),
    };
    let (name, order) = (step.name(), Order { links: step.two & 16 != 0, attributes: step.two & 32 != 0 });
    let bytes = vec![step.two; usize::from(step.three) * 300];
    match (step.kind % 15, object) {
        (0 | 1, Object::Dataset(dataset)) => write(dataset, step),
        (2 | 3, Object::Dataset(dataset)) => dataset.resize(&step.shape(dataset.about.shape())),
        (4, Object::Dataset(dataset)) => {
            let mut shape: Vec<usize> = dataset.about.shape().iter().map(|&length| length as usize).collect();
            let Some(first) = shape.first_mut() else { return Ok(()) };
            *first = 1 + usize::from(step.two % 3);
            let count = shape.iter().try_fold(1_usize, |all, &length| all.checked_mul(length));
            let Some(count) = count.filter(|&count| count < 1 << 16) else { return Ok(()) };
            dataset.append(&Data::Numbers(DType::UInt8, &vec![step.three; count]), &shape)
        }
        (5, _) => root.remove(path),
        (6, _) => root.rename(path, &name),
        (7, _) => root.copy(object, &name, Copying { is_shallow: step.two & 64 != 0, ..Copying::default() }),
        (8, _) => attributes.set(&name, &Data::Numbers(DType::UInt8, &bytes), &[bytes.len()], None),
        (9, _) => attributes.set(&name, &Data::Texts(&[&name, "", "a text"]), &[3], None),
        (10, _) => match step.pick(&attributes.names()?) {
            Some(name) => attributes.remove(name),
            None => Ok(()),
        },
        (11, Object::Group(group)) => make(group, step),
        (12, Object::Group(group)) => group.make_group(&name, order).map(drop),
        (13, _) if step.two & 64 != 0 => root.make_link(&name, &Target::Path(path.clone())),
        (13, _) => match root.target(path)? {
            Some(target) => root.make_link(&name, &target),
            None => Ok(()),
        },
        (14, _) => file.flush(),
        _ => make(&root, step),
    }
}

/// What a file has on the disk.
fn read(path: &PathBuf) -> Option<everything::Found> {
    Some(everything(&File::open(path, options()).ok()?))
}

fuzz_target!(|data: &[u8]| {
    let Some((bytes, steps)) = data.split_last_chunk::<STEPS>() else { return };
    let path = PathBuf::from(format!("/dev/shm/changes-{}.h5", std::process::id()));
    fs::write(&path, bytes).unwrap();
    let Ok(file) = File::open_to_change(&path, options(), Some(2)) else {
        assert!(fs::read(&path).unwrap() == bytes);
        return;
    };
    let before = everything(&file);
    let mut has_changed = false;
    for step in steps.chunks_exact(4) {
        let step = Step { kind: step[0], one: step[1], two: step[2], three: step[3] };
        let changed = change(&file, &step);
        if std::env::var_os("SHOW").is_some() {
            eprintln!("{step:?}: {changed:?}");
        }
        has_changed |= changed.is_ok();
    }
    let here = everything(&file);
    // An error leaves everything as it was.
    if !has_changed {
        assert_eq!(here, before);
    }
    let after = file.close().is_ok().then(|| read(&path));
    // And what somebody sees during the changes is what the file has in the end. In a damaged file, things can lie in the
    // same place, or behind the end, where nobody knows of them.
    if let Some(after) = after
        && before.iter().chain(&here).all(|(_, found)| found.is_some())
    {
        assert_eq!(after, Some(here));
    }
});
