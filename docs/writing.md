# Writing

There are two ways to write. `h5.Writer` makes a new file, which gets its name when it is complete. It is the quickest
way, and nobody ever sees a half file. `h5.File` with the mode `"r+"` or `"a"` changes a file that is there.

## New files

```python
import torch
import torchhdf5 as h5

images = torch.randint(0, 60, (100, 28, 28), dtype=torch.uint8)

with h5.Writer("data.h5") as file:
    file["labels"] = torch.arange(100)
    file["names"] = [f"image {i}" for i in range(100)]
    file["settings"] = {"rate": 0.1, "steps": [1, 2, 3]}
    file.write("images", images, compression="gzip", chunks=(10, 28, 28), attrs={"units": "counts"})
    for batch in range(5):
        file.append("features", torch.randn(32, 8), compression="zstd")
    file.set_attrs("/", {"made by": "me"})

file = h5.File("data.h5")
file.keys()  # ['labels', 'names', 'settings', 'images', 'features']
file["features"].shape  # (160, 8)
```

- Data can be tensors of PyTorch and JAX, arrays of NumPy, `h5.Ragged`, texts, numbers, lists of them, and dicts, which
  become groups. With `table=True`, a dict becomes one dataset whose elements have a part for each name.
- If there is a file with this name, that is an error. `h5.Writer(path, replace=True)` puts the new one in its place at
  the end.
- `h5.save(path, tree)` writes a dict in one call.
- The same data gives the same bytes, whatever the time and the number of threads.

## Chunks and compression

Without them, a dataset is in one piece, which is the quickest to read and to write.

- `compression` is `"gzip"`, `"zstd"`, `"lz4"` or `"lzf"`, with a `level` for the first two. Every program with the HDF5
  library reads gzip, h5py also reads lzf, and the others need a plugin there, such as those of the package hdf5plugin.
  Chunks are packed on all processors.
- `"bitshuffle"`, `"bitshuffle-zstd"`, `"blosc"`, `"blosc-zstd"`, `"blosc-zlib"`, `"blosc-snappy"`, `"bzip2"` and `"szip"`
  are there for programs that want them. Others are [below](#other-filters).
- Files of NASA often have szip. It takes `compression_opts=("nn", 8)` as in h5py, or `("ec", 8)` for numbers that are not
  close to the ones before them.
- For numbers, the levels 1 to 4 of gzip are the same: about as small as level 4 of zlib, and much quicker.
- `chunks` is a shape, a number of rows, or True. Without it, compressed data has chunks of about 256 KB. Chunks of one
  batch are best for training, and those of the shape of a crop for crops.
- The bytes of numbers are sorted before they are packed (`shuffle`), which makes most numbers smaller.
- `checksum=True` gives each chunk a checksum. A chunk that has changed on a disk is an error then, and not wrong
  numbers.

### Other filters

A filter that torchhdf5 does not have can be two functions in Python. Its number stands in the file, and everybody who reads
it needs the filter. HDF5 has the numbers from 256 to 511 for tests, and gives others to those who publish a filter:

```python
import lzma

h5.register_filter(
    300,
    decode=lambda data, options, size: lzma.decompress(data),
    encode=lambda data, options: lzma.compress(data),
    name="lzma",
)
h5.save("small.h5", {"x": torch.zeros(1000, 1000)}, compression="lzma")
h5.load("small.h5")["x"].shape  # (1000, 1000)
```

Plugins that somebody wrote in C for the HDF5 library work too. They are found after `import hdf5plugin`, in the folders of
the variable `HDF5_PLUGIN_PATH`, or with `h5.load_filters(path)`. So the package hdf5plugin adds SZ, SZ3, SPERR and HTJ2K for
reading, and these, ZFP, Blosc2 and FCIDECOMP for writing. To write with them, h5py has to be installed, because they ask the
HDF5 library about the dataset:

```python
import hdf5plugin

with h5.File("lossy.h5", "w") as file:
    file.write("x", torch.rand(100, 100), chunks=True, compression=hdf5plugin.Zfp(accuracy=0.01))
```

What torchhdf5 can do itself, it still does itself, on all processors. Plugins and functions in Python take turns.

## Change a file

```python
with h5.File("data.h5", "r+") as file:
    file["labels"][3] = -1  # one element
    file["images"][10:20] = 0  # some rows
    file["features"].append(torch.zeros(4, 8))  # rows at the end
    file["features"].resize(100, axis=0)
    file["new/dataset"] = torch.eye(3)
    file["images"].attrs["units"] = "photons"
    file.move("names", "info/names")
    file.copy("labels", "new/labels")
    del file["settings"]

h5.File("data.h5")["labels"][:5]  # tensor([ 0,  1,  2, -1,  4])
```

A dataset can only get longer than it is if it was made with a `maxshape`, or by `append`:

```python
with h5.File("log.h5", "a") as file:
    if "loss" not in file:
        file.create_dataset("loss", shape=(0,), maxshape=(None,), dtype="float32")
    file["loss"].append([0.5, 0.25])

h5.File("log.h5")["loss"][:]  # tensor([0.5000, 0.2500])
```

What is deleted leaves room in the file, which the next new things take while the file is open. To get rid of all of it,
copy what is left to a new file.

### Room in the file

Nobody remembers what is free after the file is closed, unless the file is made with a list of it, for which HDF5 needs
version 1.10. For a file that many programs change one after the other:

```python
with h5.File("many times.h5", "w", fs_strategy="fsm", fs_persist=True) as file:
    file["x"] = torch.rand(1000, 1000)
```

These names are those of h5py, and so are the others that say where new things go in a file:

| Choice | What it is for |
|---|---|
| `fs_strategy="page"`, `fs_page_size=n` | Pages with only structures or only numbers. h5py then reads whole pages with `page_buf_size`, which needs fewer requests for a file on a server. |
| `fs_persist=True`, `fs_threshold=n` | A list of all free parts, or of those from `n` bytes on. |
| `meta_block_size=n` | Structures together in blocks of `n` bytes, the first one at the beginning. Whoever reads that block of a file on a server knows where everything is. |
| `alignment_threshold=n`, `alignment_interval=m` | Whatever has `n` bytes or more begins at a multiple of `m`, such as a stripe of a parallel file system. |

The first two are written in the file, and whoever changes it follows them. The others are for one program at a time.

Better do not ask for pages and lists at once if h5py changes the file too: HDF5 2.0 sometimes never comes back from
`close()` then, also with files that only h5py has changed. The shorter the pages are, the more often that happens.

### If the program stops

Each change is one step for the file. A program that is killed, crashes or runs out of memory leaves the file as it was
before the change or after it, and never damaged: everything new is written to where nothing is, and then one write of a
few bytes makes it a part of the file. Rows that share a chunk wait in memory until `file.flush()`, `file.close()` or
the end of the program, and are lost if the program is killed before.

This is about programs, and not about the power. If the whole computer stops, the system may have written the last
changes in any order. For what you cannot lose, write a whole new file with `replace=True`: the old one goes when the
new one is safe on the disk.

### While others read it

One program at a time can change a file. Another one that tries gets an error. To read it meanwhile, a program with
torchhdf5 needs `while_written=True`. One with the HDF5 library, such as h5py, can follow the changes too (SWMR), if the
file is made for that and shared:

```python
with h5.File("log.h5", "w", libver="latest") as file:
    loss = file.create_dataset("loss", shape=(0,), maxshape=(None,), dtype="float32")
    file.share()
    for step in range(3):
        loss.append([1 / (step + 1)])
        file.flush()
        # Another program can have h5py.File("log.h5", swmr=True)["loss"] open, and see new rows after each refresh().
```

On Windows, that other program also needs `locking=False`, because h5py lets nobody write to what it reads there.

New rows come into the file together with their number, so nobody sees rows that are not written yet. Who follows a shared
file never has to wait for a break of the program that writes, and that is so for torchhdf5 too. While a file is shared,
room that gets free is not used again, because somebody may still read what was there. So it is best to append rows, and
to flush not more often than others need.

### Files that stay as they are

Some rare kinds of files can be read, and not changed. The error says so before anything happens to them:

- those with a table for what their objects have in common, which programs in C make with `H5Pset_shared_mesg_nindexes`;
- those with addresses that do not have 8 bytes, which programs in C make with `H5Pset_sizes`.

A copy in a new file can be changed:

```python
with h5.File("data.h5") as old, h5.File("copy.h5", "w") as new:
    new.attrs.update(old.attrs)
    for name in old:
        old.copy(name, new)
```

What has other addresses cannot be copied like that. Read its elements and write them, as with `new[name] = old[name][...]`.

## Tables

```python
with h5.File("table.h5", "w") as file:
    table = file.create_dataset(
        "people", shape=(0,), maxshape=(None,), dtype={"name": str, "height": "float32", "born": "int32"}
    )
    table.append({"name": ["Ada", "Alan"], "height": [1.65, 1.78], "born": [1815, 1912]})
    table[0] = ("Ada Lovelace", 1.65, 1815)
    table["height"][...]  # tensor([1.6500, 1.7800])
```

## Lists of different lengths

```python
with h5.File("lists.h5", "w") as file:
    file["tokens"] = h5.Ragged.of([[1, 2, 3], [], [4]])
    file.create_dataset("more", shape=(2,), dtype=list[torch.int32])
    file["more"][0] = [7, 8]
    file["more"][0]  # tensor([7, 8], dtype=torch.int32)
```

## Links and references

```python
with h5.File("links.h5", "w") as file:
    file["x"] = torch.arange(3)
    file["same"] = file["x"]  # a second name, and no copy
    file["soft"] = h5.SoftLink("/x")  # whatever /x is when somebody reads it
    file["far"] = h5.ExternalLink("data.h5", "/labels")
    file["places"] = [file["x"].ref, None]
    file["places"][0].open()[:]  # tensor([0, 1, 2])
```

## Names for axes

```python
with h5.File("map.h5", "w") as file:
    file["heat"] = torch.zeros(2, 3)
    file["heat"].dims[0].label = "time"
    file["hours"] = [0.0, 12.0]
    file["hours"].make_scale()
    file["heat"].dims[0].attach_scale(file["hours"])
    file["heat"].dims[0][0][...]  # tensor([ 0., 12.], dtype=torch.float64)
```

## Virtual datasets

A virtual dataset has no numbers of its own, but says in which other datasets they are. Every program with HDF5 reads it
like any other.

```python
for run in range(3):
    h5.save(f"run-{run}.h5", {"signal": torch.full((5,), float(run))})

# All rows of many files, one after the other.
with h5.File("all.h5", "w") as file:
    file.create_virtual_dataset("signal", h5.join([f"run-{run}.h5" for run in range(3)], "signal"))

# Or any plan: here each run is a row.
layout = h5.VirtualLayout((3, 5), "float32")
for run in range(3):
    layout[run] = h5.VirtualSource(f"run-{run}.h5", "signal", shape=(5,))
with h5.File("all.h5", "a") as file:
    file.create_virtual_dataset("stacked", layout, fillvalue=-1)

h5.File("all.h5")["signal"].shape  # (15,)
h5.File("all.h5")["stacked"][:, 0]  # tensor([0., 1., 2.])
```

If the files are in the same folder or below it, all of them can move together. `h5.UNLIMITED` as the end of a slice
follows a dataset that grows, and `%b` in a name counts files, as in the HDF5 library.

## Numbers that are in files already

Many detectors write plain numbers, without any format. A dataset can have its elements in such files, one after the
other. Then every program with HDF5 reads them with their shape, their type and all attributes, and nothing is copied.

```python
from pathlib import Path

# Three images as a camera writes them, each with a header of 64 bytes.
images = torch.arange(24, dtype=torch.int16).reshape(3, 2, 4)
for i, image in enumerate(images):
    Path(f"image-{i}.raw").write_bytes(bytes(64) + image.numpy().tobytes())

# The file of each part, its first byte there, and how many bytes there are. None stands for all that come.
parts = [(f"image-{i}.raw", 64, 16) for i in range(3)]
with h5.File("camera.h5", "w") as file:
    file.create_dataset("images", (3, 2, 4), "int16", external=parts)

h5.File("camera.h5")["images"][1]  # tensor([[ 8,  9, 10, 11], [12, 13, 14, 15]], dtype=torch.int16)
```

Files that are not there become new ones, and changes of the dataset go to them. Unlike all other changes, those are not
in single steps, so a program that stops may have written only a part. Such a dataset has no chunks and no compression.
Only its first axis can get longer.

A path that is not absolute starts at the folder of the HDF5 file. h5py and other programs with the HDF5 library start at
the folder in which they run, or at the one that `efile_prefix` or the variable `HDF5_EXTFILE_PREFIX` says. Both work here
too: `h5.File(path, efile_prefix="/data/raw")`. With `"${ORIGIN}"`, the others look next to the HDF5 file as well.
