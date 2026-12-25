//! Reads everything that a damaged file still seems to have. Checksums count as right here, so that it gets further.

#![no_main]

use std::ops::Range;
use std::sync::Arc;

use bolide_base::Source;
use libfuzzer_sys::fuzz_target;
use torchhdf5::{Ask, Axis, Dataset, File, Object, Options, Others, Place, Remote, Request, load_many};

struct Memory(Vec<u8>);

impl Source for Memory {
    fn size(&self) -> u64 {
        self.0.len() as u64
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> torchhdf5::Result<()> {
        out.copy_from_slice(self.view(at..at + out.len() as u64).ok_or(torchhdf5::Error::File("too short".into()))?);
        Ok(())
    }

    fn view(&self, range: Range<u64>) -> Option<&[u8]> {
        self.0.get(range.start as usize..range.end as usize)
    }
}

/// The same as something that is far away, so that all that is read ahead of time is read too.
struct Distant(Memory);

impl Source for Distant {
    fn size(&self) -> u64 {
        self.0.size()
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> torchhdf5::Result<()> {
        self.0.read_at(out, at)
    }
}

impl Remote for Distant {
    fn read_many(&self, ranges: &[Range<u64>]) -> torchhdf5::Result<Vec<Vec<u8>>> {
        ranges.iter().map(|range| self.0.read_range(range.clone())).collect()
    }
}

/// Elements of a dataset that are read at once.
const MOST: u64 = 1 << 16;

fn read(dataset: &Dataset) {
    let about = &dataset.about;
    let size = about.datatype.size as u64;
    if about.space.count().saturating_mul(size.max(8)) <= MOST {
        let _ = dataset.load_all();
    }
    // Some elements from the end, with gaps, and one twice.
    let mut axes: Vec<Axis> = vec![];
    for (axis, &length) in about.shape().iter().enumerate() {
        if length == 0 {
            return;
        }
        axes.push(match axis {
            0 => Axis::of(&[length - 1, length / 2, length - 1, 0]),
            _ => Axis::Range { start: length / 3, step: 2, count: (length - length / 3).div_ceil(2).min(3) as usize },
        });
    }
    let shape: Vec<usize> = axes.iter().map(Axis::count).collect();
    if shape.iter().product::<usize>() as u64 * size > MOST {
        return;
    }
    let asks: Vec<Ask> = (0..about.columns.len()).map(|column| Ask { column, dtype: None }).collect();
    let _ = dataset.load(&[Request::new(axes)], &shape, &asks, Some(1));
}

fuzz_target!(|data: &[u8]| {
    let options = Options { others: Others::Never, fill_missing: true, while_written: true, ..Options::default() };
    let memory = Memory(data.to_vec());
    let is_far = data.len() % 2 == 1;
    let place = if is_far { Place::Far(Arc::new(Distant(memory))) } else { Place::Near(Arc::new(memory)) };
    let Ok(file) = File::new(place, None, options) else { return };
    if is_far && let Ok(objects) = file.root().walk() {
        let datasets = objects.into_iter().filter_map(|(_, object)| match object {
            Object::Dataset(dataset) if dataset.about.bytes() <= MOST => Some(dataset),
            _ => None,
        });
        let _ = load_many(&datasets.take(20).collect::<Vec<_>>(), Some(2));
    }
    let mut waiting = vec![file.root()];
    let mut left = 200;
    while let Some(group) = waiting.pop() {
        for name in group.attributes().names().unwrap_or_default().iter().take(50) {
            let _ = group.attributes().get(name);
        }
        for name in group.names().unwrap_or_default().iter().take(50) {
            if left == 0 {
                return;
            }
            left -= 1;
            match group.get(name) {
                Ok(Some(Object::Group(group))) => waiting.push(group),
                Ok(Some(Object::Dataset(dataset))) => {
                    for name in dataset.attributes().names().unwrap_or_default().iter().take(50) {
                        let _ = dataset.attributes().get(name);
                    }
                    read(&dataset);
                }
                _ => {}
            }
        }
    }
});
