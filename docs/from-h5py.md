# If you know h5py

There are two ways to use torchhdf5 in a program that was written for h5py:

- `import torchhdf5 as h5py` gives tensors, and most calls stay the same. This is the way for your own programs.
- `import torchhdf5.h5py as h5py` gives exactly what h5py gives, for programs and libraries that nobody wants to change.

## With tensors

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

## Exactly like h5py

The module `torchhdf5.h5py` has the classes, functions and errors of h5py 3.16, and gives the same arrays of NumPy, with
the same types. It also has most of the functions that few programs call directly, in `h5py.h5d`, `h5py.h5s` and so on.

The tests of h5py itself run with it: 828 pass, and `tests/h5py_own.py` has a reason for each of the 23 that are left out.
So do the tests of other packages, which call h5py in all kinds of ways. `tests/packages.py` runs them:

| Package | Tests that pass | with h5py itself |
|---|--:|--:|
| PyNWB | 7,962 | 7,958 |
| AnnData | 2,944 | 2,944 |
| HDMF | 2,913 | 2,912 |
| Minari | 738 | 738 |
| silx | 606 | 610 |
| hdf5plugin | 591 | 594 |
| xarray | 522 | 522 |
| h5netcdf | 470 | 475 |
| Keras | 275 | 275 |
| nexusformat | 197 | 197 |
| h5io | 81 | 81 |

`tests/packages.py` also says why the others fail.

```python
import torchhdf5.h5py as h5py

with h5py.File("data.h5") as file:
    file["names"][0]  # b'a'
    file["run/x"].dtype.metadata is None  # True
    file["run/x"].id.get_create_plist().get_chunk()  # (10, 3)
```

With `install()`, every library in the process that imports h5py gets this module. Call it before the first of them:

```python no-run
import torchhdf5.h5py

torchhdf5.h5py.install()
import anndata  # reads and writes its files with torchhdf5
```

Each process needs its own call, also one that a `DataLoader` starts with "spawn".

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
| `file.swmr_mode = True` | `file.share()` |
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
- Files that are open to be changed are written in single steps, so a program that is killed does not damage them. Every
  HDF5 library since 1.8 can read new files, and only virtual datasets and `fs_strategy` need 1.10. With `libver="latest"`, all of a new
  file needs 1.10, and other programs can read it while it changes.

## What is not there

In both:

- Parallel HDF5 with MPI. Files with their numbers in a file of their own (`driver="split"`) can only be read.
- Changes of files with an image of the metadata cache or a table of shared messages. They can be read.
- SZ, SZ3, SPERR and HTJ2K need the package hdf5plugin, see [Other filters](writing.md#other-filters).

With tensors, these are missing too, and the module `torchhdf5.h5py` has them:

- The low-level API (`h5py.h5d`, `h5py.h5s` and so on), and `dataset.id`.
- New numbers of forms that no processor has, such as floats of 24 bits, and new bit fields.
- New files in memory (`driver="core"`, or an open file of Python), and new references to a region.

Each of these is an error that says so.
