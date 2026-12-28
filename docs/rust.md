# Rust

The crate `torchhdf5` needs no Python and no HDF5 library.

```rust,no_run
use torchhdf5::{Ask, Axis, DType, File, Object, Options, Request, Values};

# fn main() -> torchhdf5::Result<()> {
let file = File::open("data.h5", Options::default())?;
let Some(Object::Dataset(images)) = file.root().get("images")? else { panic!("there are no images") };
println!("{:?} {:?}", images.about.shape(), images.about.columns[0].item);

// All of it, one part for each column of a compound.
for part in images.load_all()? {
    if let Values::Numbers(array) = part.values {
        println!("{:?} {:?} {}", part.names, array.shape(), array.dtype().name());
    }
}

// Rows 7, 3 and 9, and every second element of the other axes, as floats into memory of your own.
let axes = vec![
    Axis::of(&[7, 3, 9]),
    Axis::Range { start: 0, step: 2, count: 14 },
    Axis::Range { start: 0, step: 2, count: 14 },
];
let mut out = vec![0; 3 * 14 * 14 * 4];
images.load_into(&mut out, &[Request::new(axes)], Ask { column: 0, dtype: Some(DType::Float32) }, None)?;
# Ok(())
# }
```

`load_many` and `load_many_into` read many whole datasets at once. `load_selected_into` reads boxes of several ones, for
example the same rows of images, labels and weights. If the file is on a server, it asks for all of them at the same time.

A `Writer` makes new files:

```rust,no_run
use torchhdf5::{Codec, DType, Data, Packing, Writer};

# fn main() -> torchhdf5::Result<()> {
let mut file = Writer::create("new.h5", false, None)?;
let packing = Packing { codec: Some(Codec::Gzip(4)), ..Packing::default() };
file.write("group/numbers", Data::Numbers(DType::UInt8, &[1, 2, 3, 4, 5, 6]), &[2, 3], &packing)?;
file.attribute("group", "unit", Data::Texts(&["m"]), &[])?;
file.finish()?;
# Ok(())
# }
```

And a file that is there can change:

```rust,no_run
use torchhdf5::{Axis, DType, Data, File, Object, Options, Packing, Request};

# fn main() -> torchhdf5::Result<()> {
let file = File::open_to_change("new.h5", Options::default(), None)?;
let root = file.root();
root.make_dataset("group/more", Some(Data::Numbers(DType::UInt8, &[1, 2])), &[2], &Packing::default())?;
if let Some(Object::Dataset(numbers)) = root.get("group/numbers")? {
    let axes = vec![Axis::Range { start: 0, step: 1, count: 1 }, Axis::Range { start: 0, step: 1, count: 3 }];
    let first_row = Request::new(axes);
    numbers.write(&first_row, &Data::Numbers(DType::UInt8, &[7, 8, 9]), None)?;
}
root.rename("group/more", "other")?;
file.close()?;
# Ok(())
# }
```

A filter that is missing here can be one of your own:

```rust
use std::sync::Arc;
use torchhdf5::{Codec, DType, Data, OwnFilter, Packing, Result, Split, Writer, register_filter};

/// Turns all bits around, which makes nothing smaller.
struct Turned;

impl OwnFilter for Turned {
    fn name(&self) -> &str {
        "turned bits"
    }

    fn undo(&self, _options: &[u32], packed: &[u8], _len: usize) -> Result<Vec<u8>> {
        Ok(packed.iter().map(|byte| !byte).collect())
    }

    fn apply(&self, _options: &[u32], plain: &[u8]) -> Result<Option<Vec<u8>>> {
        Ok(Some(plain.iter().map(|byte| !byte).collect()))
    }
}

# fn main() -> Result<()> {
register_filter(301, Some(Arc::new(Turned)));
let packing = Packing { codec: Some(Codec::Other(301, vec![])), split: Split::Into(vec![2]), ..Packing::default() };
# let path = std::env::temp_dir().join(format!("turned-{}.h5", std::process::id()));
let mut file = Writer::create(&path, false, None)?;
file.write("numbers", Data::Numbers(DType::UInt8, &[1, 2, 3, 4]), &[4], &packing)?;
file.finish()?;
# let bytes = std::fs::read(&path).unwrap();
# assert!(bytes.windows(2).any(|two| two == [254, 253]) && bytes.windows(11).any(|name| name == b"turned bits"));
# std::fs::remove_file(path).unwrap();
# Ok(())
# }
```

A file can also be on a server. Then something that can get its bytes is a `far::Store`. It gets many questions at once,
and does not wait for any answer:

```rust
use std::sync::Arc;
use torchhdf5::far::{Answer, Part, Store, Wanted};
use torchhdf5::{Data, DType, File, Object, Options, Packing, Place, Result, Shared, Writer};

/// This one has the bytes in memory.
struct Memory(Vec<u8>);

struct Ready(Vec<u8>);

impl Store for Memory {
    fn ask(&self, wanted: &[Wanted]) -> Result<Vec<Box<dyn Answer>>> {
        let bytes = |part| match part {
            Part::Between(start, end) => &self.0[start as usize..self.0.len().min(end as usize)],
            Part::Last(count) => &self.0[self.0.len().saturating_sub(count as usize)..],
            Part::Whole(_) => &self.0[..],
        };
        Ok(wanted.iter().map(|wanted| Box::new(Ready(bytes(wanted.part).to_vec())) as Box<dyn Answer>).collect())
    }

    fn size(&self) -> Result<u64> {
        Ok(self.0.len() as u64)
    }
}

impl Answer for Ready {
    fn wait(self: Box<Self>) -> Result<Option<Shared>> {
        Ok(Some(Arc::new(self.0)))
    }
}

# fn main() -> Result<()> {
# let path = std::env::temp_dir().join(format!("far-{}.h5", std::process::id()));
# let mut file = Writer::create(&path, false, None)?;
# file.write("numbers", Data::Numbers(DType::UInt8, &[1, 2, 3, 4]), &[4], &Packing::default())?;
# file.finish()?;
# let bytes = std::fs::read(&path).unwrap();
# std::fs::remove_file(path).unwrap();
let file = File::new(Place::far(Arc::new(Memory(bytes)))?, None, Options::default())?;
let Some(Object::Dataset(numbers)) = file.root().get("numbers")? else { panic!("it is not there") };
assert_eq!(numbers.about.shape(), [4]);
# Ok(())
# }
```

The encoders and decoders are in the crate `bolide-codecs`, for other formats that use the same ones, such as Zarr.
What reads files on servers is `bolide-far`.
