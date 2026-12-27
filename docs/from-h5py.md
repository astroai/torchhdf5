# If you know h5py

Most programs that use h5py work with torchhdf5 if they import it in its place. What they get are tensors, and
`library="numpy"` gives arrays as before:

```python
import torchhdf5 as h5py

with h5py.File("data.h5", "w") as file:
    group = file.create_group("run")
    data = group.create_dataset("x", shape=(100, 3), maxshape=(None, 3), dtype="f4", chunks=(10, 3), compression="gzip")
    data[...] = 1.5
    data.attrs["units"] = "m"
    data.resize((120, 3))
    file.create_dataset("names", data=["a", "b"])

with h5py.File("data.h5", "r", library="numpy") as file:
    file["run/x"][:2]  # array([[1.5, 1.5, 1.5],       [1.5, 1.5, 1.5]], dtype=float32)
    file["run"]["x"].maxshape  # (None, 3)
    file.visititems(lambda name, thing: None)
```

## What is shorter or quicker here

| h5py | torchhdf5 |
| --- | --- |
| `torch.from_numpy(data[...])` | `data[...]` |
| `file.visititems(f)` | `for name, thing in file.walk()` |
| the same, to read all | `file.load()`, or `file["group"].load()` |
| `{name: file[name][...] for name in names}` | `file.load(names)`, which reads them at the same time |
| `np.concatenate([h5py.File(path)["x"][...] for path in paths])` | `h5.join(paths, "x")[...]` |
| `data[np.unique(rows)]`, then put in order again | `data[rows]` |
| `torch.stack([... for start in starts])` | `data.crops(starts, shape)` |
| `[data[a:b] for a, b in ...]`, such as rows of a sparse matrix | `data.ranges(starts, stops)` |
| `data.astype("f4")[...]` | the same, or `data.read(dtype="float32")` |
| `data.read_direct(array)` | the same, or `data.read(out=tensor)`, also into pinned memory or a GPU |
| `table.fields(["x", "y"])[...]` | `table["x", "y"]`, or `table.read(["x", "y"])` |
| `texts.asstr()[...]` | `texts[...]`; `asstr()` is there and changes nothing |
| `h5py.File(path, rdcc_nbytes=n)`, for each dataset | `h5.keep_unpacked(n)`, for all files together |
| `h5py.File(path, swmr=True)` | the same, or `while_written=True` |
| `import hdf5plugin` | not needed |
| `data.resize(...)`, then `data[n:] = rows` | `data.append(rows)` |

## What is different

- Texts come as `str`, and not as `bytes`.
- A compound is a dict with a tensor for each part, and not an array with a `dtype` of several fields.
- An enum gives its numbers, and `dataset.labels` has the names. Lists of different lengths come as `h5.Ragged`.
- Attributes are plain values of Python: numbers, `str`, lists and dicts.
- `astype` is an error if numbers would be lost. In h5py, 300 becomes 44 as `uint8`.
- An index can have rows in any order, and a row more than once.
- `len(file)`, `file.keys()` and so on are lists, and not views.
- A new dataset without `maxshape` cannot be resized, as in h5py. Chunks that are longer than an axis are cut to its
  length.
- `create_dataset(data=...)` takes a dict, which becomes a table. `file[name] = dict` makes a group.
- Files that are open to be changed are written in single steps, so a program that is killed does not damage them. There
  is no `libver` for new files: all of them can be read by every HDF5 library since 1.8, and only virtual datasets need
  1.10.

## What is not there

- The low-level API (`h5py.h5d`, `h5py.h5s` and so on), and `dataset.id`.
- Filters that are only for new files: `scaleoffset`, and those of hdf5plugin other than zstd and lz4.
- New files with a `userblock_size`, external files as the place of new data, and files in memory that change
  (`driver="core"`). Parallel HDF5 with MPI is not there either.
- Writing through a virtual dataset, and new references to a region.
- Committed datatypes as objects: `file["type"]` is an error, and datasets of such a type work.
- Reading SZ, SZ3, SPERR, HTJ2K and LZO, selections of single points in virtual datasets, and files with an image of the
  metadata cache.

Each of these is an error that says so.
