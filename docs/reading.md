# Reading

All examples of this page work one after the other. They read this file, which the first one makes:

```python
import torch
import torchhdf5 as h5

with h5.Writer("data.h5") as file:
    file.write("images", torch.arange(100 * 28 * 28).reshape(100, 28, 28), chunks=(10, 28, 28), compression="gzip")
    file["labels"] = torch.arange(100) % 10
    file["info/names"] = [f"image {i}" for i in range(100)]
    file.write("info/table", {"x": torch.arange(100.0), "mark": ["a", "b"] * 50}, table=True)
    file["info/lists"] = h5.Ragged.of([torch.arange(i % 5) for i in range(100)])
    file.set_attrs("images", {"units": "counts", "size": [28, 28]})
```

## Open a file and look around

```python
file = h5.File("data.h5")

file.keys()  # ['images', 'labels', 'info']
file["info"].keys()  # ['names', 'table', 'lists']
"info/names" in file  # True
images = file["images"]
images.shape  # (100, 28, 28)
images.dtype  # torch.int64
images.chunks  # (10, 28, 28)
images.compression  # 'gzip'
images.attrs["units"]  # 'counts'
dict(images.attrs)  # {'units': 'counts', 'size': [28, 28]}
```

Nothing of a dataset is read before you ask for it. `file.walk()` gives the names and the objects of all groups and
datasets, however deep they are:

```python
[name for name, thing in file.walk() if isinstance(thing, h5.Dataset)]
# ['images', 'info/lists', 'info/names', 'info/table', 'labels']
```

A file closes when nobody uses it or something in it any more. `file.close()` closes it at once, and so does the end of
`with h5.File(...) as file:`. After that, its datasets cannot be read any more, while tensors stay as they are.

## Tensors of which library

A tensor is one of PyTorch. `h5.File(path, library="jax")` gives arrays of JAX and `library="numpy"` those of NumPy.
With `library=None`, it is an `h5.Array`, which any library can take over without a copy, through DLPack or the buffer
protocol. torchhdf5 needs none of these libraries itself, and imports only the one that you ask for.

`h5.File(path, device="cuda")` makes tensors on a GPU. With `library="jax"`, `device` is a name such as "gpu" or "cuda:1",
one of `jax.devices()`, or a sharding, which spreads an array over several devices.

No library gets other numbers than the file has without a word. JAX makes 32 bits of 64 unless it is told not to, and the
GPU of a Mac has no `float64`. Both are errors before anything is read, and `dtype="float32"` is a way out.

## Parts of a dataset

```python
images[0].shape  # (28, 28)
images[10:20, :, 5].shape  # (10, 28)
images[..., ::2].shape  # (100, 28, 14)
images[[7, 3, 3, 9], 0, 0]  # tensor([5488, 2352, 2352, 7056])
images[file["labels"][...] == 3].shape  # (10, 28, 28)
```

An index has numbers, slices, `...`, and one list or tensor of numbers, or one mask. The numbers of a list can be in any
order, and in it more than once. The step of a slice is 1 or more.

`read` takes the same index, and more choices:

```python
images.read(slice(0, 10), dtype="float32").dtype  # torch.float32

batch = torch.empty(10, 28, 28)
images.read(slice(20, 30), out=batch) is batch  # True
```

`out` can be pinned memory, or on a GPU. Numbers never change silently: if one does not fit the `dtype`, that is an
error, and so are floats that should become whole numbers.

Two kinds of parts have functions of their own, because one call for all of them is much quicker than one call for each:

```python
# Boxes of the same shape: here two of 20 x 20, in the images 0 and 8.
images.crops([[0, 5, 5], [8, 2, 0]], (20, 20)).shape  # (2, 20, 20)

# Pieces of different lengths, such as the rows of a sparse matrix.
pieces = file["labels"].ranges([0, 90], [3, 95])
pieces[1]  # tensor([0, 1, 2, 3, 4])
```

## Tables, texts and lists

| in the file | in Python |
| --- | --- |
| whole numbers, floats, bool, complex numbers | a tensor of the same type |
| floats of other sizes | a tensor of the smallest type that has all of their values |
| pairs of whole numbers `r` and `i` | two tensors, or a complex one with `dtype="complex64"` |
| texts | a list of `str` |
| compounds | a dict of tensors |
| lists of different lengths | `h5.Ragged` |
| enums | their numbers; `dataset.labels` has the names |
| references | `h5.Reference`, with `open()` and `region` |
| opaque values | a tensor of `uint8` with one more axis |
| nothing, not even one element | None, and the shape is None too |

```python
table = file["info/table"]
table.fields  # ['x', 'mark']
table[:3]  # {'x': tensor([0., 1., 2.]), 'mark': ['a', 'b', 'a']}
table["x", :3]  # tensor([0., 1., 2.])
table.read(["x"]).keys()  # dict_keys(['x'])
file["info/names"][2:4]  # ['image 2', 'image 3']

lists = file["info/lists"][:]
lists[3]  # tensor([0, 1, 2])
lists.values.shape, lists.offsets.shape  # ((200,), (101,))
```

A `Ragged` has the entries of all lists in one tensor, `values`. List `i` goes from `offsets[i]` to `offsets[i + 1]`.
`to_nested()` makes a nested tensor of PyTorch of it.

## Everything at once

```python
everything = h5.load("data.h5")
everything["info"]["names"][:2]  # ['image 0', 'image 1']

some = file.load(["images", "labels"])
list(some)  # ['images', 'labels']
```

`h5.load` reads a whole file, and `group.load()` a group of an open one. Many datasets are read at the same time, which
is much quicker than one after the other.

## Many files as one

```python
for part in range(3):
    h5.save(f"part-{part}.h5", {"x": torch.full((4, 2), part), "name": ["abcd"[i] for i in range(4)]})

joined = h5.join([f"part-{part}.h5" for part in range(3)], "x")
joined.shape  # (12, 2)
joined[[0, 5, 11], 0]  # tensor([0, 1, 2])
```

The files are opened when something of them is wanted, so there can be thousands. A virtual dataset is the same thing,
kept in a file: see [Writing](writing.md#virtual-datasets).

## Files somewhere else

`h5.File("s3://bucket/data.h5")` and `h5.File("https://…/data.h5")` read files from afar with
[fsspec](https://filesystem-spec.readthedocs.io), which you install with what it needs for that kind of address. Many
parts are on their way at the same time, and the next ones come while threads unpack the first. An object that is open for
reading works as well, and so do the bytes of a file:

```python
from pathlib import Path

h5.File(Path("data.h5").read_bytes())["labels"][:3]  # tensor([0, 1, 2])
```

Every question to a server takes a while, however short the answer is. So one question about many rows is much quicker
than many questions about one row each, and `h5.Samples` asks for the same rows of all its datasets at the same time.

### Files in parts

The HDF5 library can cut a file after every so many bytes, for disks that cannot hold long files. The name of such a family
has a place for the number of each part, as in C, and that is all it takes to open one:

```python
with h5.File("run-%05d.h5", "w", memb_size=1_000_000) as file:
    file["images"] = torch.zeros(1000, 28, 28)

with h5.File("run-%05d.h5") as file:  # run-00000.h5, run-00001.h5 and so on
    images = file["images"][:]
```

The path of the first part works too. The numbers of a dataset can also be in one file and all that describes them in
another one, so that the second one can be on a disk where it is quick to find things:

```python
with h5.File("run", "w", driver="split") as file:
    file["images"] = torch.zeros(1000, 28, 28)

with h5.File("run-m.h5") as file:  # and run-r.h5, which has to be next to it
    images = file["images"][:]
```

`meta_ext` and `raw_ext` are other ends for the names of the two, as in h5py.

## Memory

Decoded chunks stay in memory, for whoever wants another part of the same ones. Those of all files together take up to
256 MB. `h5.keep_unpacked(bytes)` changes that, and `h5.File(path, cache=False)` keeps none of this file.

## Links

Soft links and links to other files are followed. `group.get(name, getlink=True)` says where a link leads. A file of
somebody else should not reach all of your files, so by default it can only lead to files in its own folder:

- `other_files="folder"` is the default: links, virtual datasets and external data lead to the same folder, or below it.
- `other_files="anywhere"` allows all files, for files that you trust.
- `other_files="never"` allows none.

If a file with data is missing, that is an error. `fill_missing=True` gives the fill value then, as HDF5 does. The files of
[external data](writing.md#numbers-that-are-in-files-already) have to be there in any case. With `fill_missing=True`, they
can be too short, and the rest is zeros.
