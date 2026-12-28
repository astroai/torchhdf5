//! Reads everything that a damaged file still seems to have. Checksums count as right here, so that it gets further.

#![no_main]

use std::hash::{DefaultHasher, Hash, Hasher};
use std::ops::Range;
use std::sync::Arc;

use bolide_base::Source;
use bolide_base::array::Shared;
use libfuzzer_sys::fuzz_target;
use torchhdf5::far::{Answer, Part, Store, Wanted};
use torchhdf5::{
    Ask, Attributes, Axis, Dataset, File, Object, Options, Others, Place, Request, Selected, load_many,
    load_selected_into, whole,
};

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

/// The same as something that is far away.
struct Distant(Memory);

struct Ready(Vec<u8>);

impl Store for Distant {
    fn ask(&self, wanted: &[Wanted]) -> torchhdf5::Result<Vec<Box<dyn Answer>>> {
        let answer = |wanted: &Wanted| {
            let Part::Between(start, end) = wanted.part else { panic!("{wanted:?}") };
            Ok(Box::new(Ready(self.0.read_range(start..end.min(self.0.size()))?)) as Box<dyn Answer>)
        };
        wanted.iter().map(answer).collect()
    }

    fn size(&self) -> torchhdf5::Result<u64> {
        Ok(self.0.size())
    }
}

impl Answer for Ready {
    fn wait(self: Box<Self>) -> torchhdf5::Result<Option<Shared>> {
        Ok(Some(Arc::new(self.0)))
    }
}

/// Elements of a dataset that are read at once.
const MOST: u64 = 1 << 16;

/// Everything that somebody has found, by its path: a number for what it is, or None for an error.
type Found = Vec<(String, Option<u64>)>;

fn print<T: Hash>(made: torchhdf5::Result<T>) -> Option<u64> {
    let mut hasher = DefaultHasher::new();
    made.ok()?.hash(&mut hasher);
    Some(hasher.finish())
}

fn read(dataset: &Dataset, path: &str, found: &mut Found) {
    let about = &dataset.about;
    let size = about.datatype.size as u64;
    if about.space.count().saturating_mul(size.max(8)) <= MOST {
        found.push((format!("{path} all"), print(dataset.load_all())));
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
    found.push((format!("{path} some"), print(dataset.load(&[Request::new(axes)], &shape, &asks, Some(1)))));
}

fn read_attributes(attributes: &Attributes, path: &str, found: &mut Found) {
    let names = attributes.names();
    found.push((format!("{path} attributes"), print(names.as_ref().map_err(Clone::clone))));
    for name in names.unwrap_or_default().iter().take(50) {
        found.push((format!("{path} attribute {name}"), attributes.get(name).is_ok().then_some(0)));
    }
}

/// Reads all of a file.
fn everything(file: &Arc<File>) -> Found {
    let mut found = vec![];
    let objects = file.root().walk();
    found.push(("objects".into(), objects.as_ref().ok().map(|objects| objects.len() as u64)));
    let datasets = objects.unwrap_or_default().into_iter().filter_map(|(_, object)| match object {
        Object::Dataset(dataset) if dataset.about.bytes() <= MOST => Some(dataset),
        _ => None,
    });
    let datasets = datasets.take(20).collect::<Vec<_>>();
    found.push(("datasets".into(), print(load_many(&datasets, Some(2)))));
    let mut outs: Vec<Vec<u8>> = datasets.iter().map(|dataset| vec![0; dataset.about.bytes() as usize]).collect();
    let requests: Vec<_> = datasets.iter().map(|dataset| [whole(dataset.about.shape())]).collect();
    let selected = datasets.iter().zip(&mut outs).zip(&requests).map(|((dataset, out), requests)| Selected {
        dataset,
        out,
        requests,
        ask: Ask { column: 0, dtype: None },
    });
    let done = load_selected_into(selected.collect(), Some(2));
    found.push(("the same datasets".into(), print(done.map(|()| &outs))));
    let mut waiting = vec![(String::new(), file.root())];
    let mut left = 200;
    while let Some((path, group)) = waiting.pop() {
        read_attributes(&group.attributes(), &path, &mut found);
        let names = group.names();
        found.push((format!("{path} names"), print(names.as_ref().map_err(Clone::clone))));
        for name in names.unwrap_or_default().iter().take(50) {
            if left == 0 {
                return found;
            }
            left -= 1;
            let path = format!("{path}/{name}");
            match group.get(name) {
                Ok(Some(Object::Group(group))) => waiting.push((path, group)),
                Ok(Some(Object::Dataset(dataset))) => {
                    read_attributes(&dataset.attributes(), &path, &mut found);
                    read(&dataset, &path, &mut found);
                }
                object => found.push((path, object.is_ok().then_some(0))),
            }
        }
    }
    found
}

fuzz_target!(|data: &[u8]| {
    let options = Options { others: Others::Never, fill_missing: true, while_written: true, ..Options::default() };
    let near = File::new(Place::Near(Arc::new(Memory(data.to_vec()))), None, options.clone());
    let place = Place::far(Arc::new(Distant(Memory(data.to_vec()))));
    let far = place.and_then(|place| File::new(place, None, options));
    assert_eq!(near.is_ok(), far.is_ok());
    if let (Ok(near), Ok(far)) = (near, far) {
        // From far away, the blocks of a file come in rounds. Nobody may see anything else because of that.
        for (near, far) in everything(&near).iter().zip(&everything(&far)) {
            assert_eq!(near, far);
        }
    }
});
