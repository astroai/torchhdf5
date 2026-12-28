//! Reads everything that a damaged file still seems to have. Checksums count as right here, so that it gets further.

#![no_main]

use std::ops::Range;
use std::sync::Arc;

use bolide_base::Source;
use bolide_base::array::Shared;
use libfuzzer_sys::fuzz_target;
use torchhdf5::far::{Answer, Part, Store, Wanted};
use torchhdf5::{File, Place};

#[path = "../everything.rs"]
mod everything;

use everything::{everything, options};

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

fuzz_target!(|data: &[u8]| {
    let near = File::new(Place::Near(Arc::new(Memory(data.to_vec()))), None, options());
    let place = Place::far(Arc::new(Distant(Memory(data.to_vec()))));
    let far = place.and_then(|place| File::new(place, None, options()));
    assert_eq!(near.is_ok(), far.is_ok());
    if let (Ok(near), Ok(far)) = (near, far) {
        // From far away, the blocks of a file come in rounds. Nobody may see anything else because of that.
        for (near, far) in everything(&near).iter().zip(&everything(&far)) {
            assert_eq!(near, far);
        }
    }
});
