# torchhdf5

Reads HDF5 files straight into tensors of PyTorch and JAX. It is written in Rust from the specification of the format, and
needs neither the HDF5 library nor NumPy.

```python
import torchhdf5 as h5

file = h5.File("data.h5")  # or h5.File("data.h5", "jax")
file.keys()  # ['images', 'labels']
images = file["images"]  # nothing is read yet
images.shape, images.dtype  # (60000, 28, 28), torch.uint8
images.attrs["units"]  # plain values of Python

images[:32]  # a tensor
images[[7, 3, 3, 9]]  # rows in any order, also twice
images.read([7, 3, 9], dtype="float32")
images.read(slice(0, 64), out=batch)  # into a tensor that is there already
images.crops([[0, 5, 5], [8, 2, 0]], (20, 20))  # one box of 20 x 20 for each row of starts
```

Several datasets with the same first axis are a dataset for the `DataLoader`, also with several workers:

```python
samples = h5.Samples(image=file["images"], label=file["labels"], dtypes={"image": "float32"})
loader = torch.utils.data.DataLoader(samples, batch_size=64, shuffle=True, num_workers=4)
```

## What comes back

| in the file | in Python |
| --- | --- |
| whole numbers, floats, bool, complex numbers | a tensor of the same type |
| floats of other sizes | a tensor of the smallest type that has all of their values |
| pairs of whole numbers `r` and `i` | two tensors, or a complex one with `dtype="complex64"` |
| texts | a list of `str` |
| compounds | a dict of tensors; `table["name"]` or `table["name", :10]` reads only that part |
| lists of different lengths | `Ragged`, with all `values` in one tensor and the `offsets` between the lists |
| enums | their numbers; `dataset.labels` has the names |
| references | `Reference`, with `open()` and `region` |
| opaque values | a tensor of `uint8` with one more axis |
| nothing, not even one element | None, and the shape is None too |

Attributes are plain values of Python: numbers, `str`, lists and dicts.

Numbers never change silently. A number that does not fit the type that you ask for is an error, and so are floats that
should become whole numbers.

## If you know h5py

| h5py | torchhdf5 |
| --- | --- |
| `torch.from_numpy(data[...])` | `data[...]` |
| `file.visititems(f)` | `for name, thing in file.walk()` |
| `data[np.unique(rows)]`, then put in order again | `data[rows]` |
| `torch.stack([... for start in starts])` | `data.crops(starts, shape)` |
| `data.astype("f4")[...]` | `data.read(dtype="float32")` |
| `data.read_direct(array)` | `data.read(out=tensor)`; pinned memory is fine, and quick to copy to a GPU |
| `table.fields(["x", "y"])[...]` | `table["x", "y"]`, or `table.read(["x", "y"])` |
| `texts.asstr()[...]` | `texts[...]` |
| `h5py.File(path, rdcc_nbytes=n)`, for each dataset | `h5.File(path, cache=n)`, for the whole file |
| `h5py.File(path, swmr=True)` | `h5.File(path, while_written=True)` |
| `import hdf5plugin` | not needed |

A step can be more than 1 but not negative, and two lists of rows and columns at once are not allowed, as in h5py.

## Files

`h5.File(source, library="torch", *, cache=64 << 20, other_files="folder", fill_missing=False, while_written=False)`

- `source` is a path, an open file, or an address for fsspec such as `s3://bucket/data.h5`.
- `library` is `"torch"`, `"jax"`, `"numpy"` or None. None gives `torchhdf5.Array`, which every library can read.
- `cache` is how many bytes of decoded chunks stay in memory.
- `other_files` says where files may be to which links, virtual datasets and external data lead: in the same `"folder"`,
  `"anywhere"`, or `"never"`.
- `fill_missing` gives the fill value for data in files that are not there. Without it, that is an error.
- `while_written` opens a file that another program is writing.

An object is safe to use from several threads and after a fork, and can be pickled. A read takes all processors, or one
in a worker of a `DataLoader`. `threads=` changes that.

It reads all versions of the format up to HDF5 2, old and new groups, all kinds of chunk indexes, soft, hard and external
links, virtual datasets, and data in other files. The filters are gzip, shuffle, fletcher32, szip, nbit, scaleoffset, lzf,
lz4, zstd, bzip2, bitshuffle, blosc and blosc2.

It does not write files, and it does not read: zfp and other lossy filters, floats of more than 64 bits unless you ask for
`dtype="float64"`, selections of single points in virtual datasets, and files with an image of the metadata cache.

## Rust

The reader is a crate that needs no Python:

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

`codecs/` is a crate of its own with the decoders, for other formats that use the same ones, such as Zarr.

## Work on it

`python tests/real.py FOLDER` downloads real files from physics, weather, biology, neuroscience and machine learning.
With `TORCHHDF5_DATA=FOLDER`, `pytest` compares all of them with h5py, value by value.
`python tests/compare.py FILE` does that for any other file.
