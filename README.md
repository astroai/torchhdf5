# torchhdf5

HDF5 straight into tensors of PyTorch and JAX. It reads files of all versions of the format, writes new ones, and
changes those that are there. It is written in Rust from the specification, and needs neither the HDF5 library nor
NumPy.

```python
import torchhdf5 as h5

file = h5.File("data.h5")  # or h5.File("data.h5", library="jax")
file.keys()  # ['images', 'labels']
images = file["images"]  # nothing is read yet
images.shape, images.dtype  # (60000, 28, 28), torch.uint8

images[:32]  # a tensor
images[[7, 3, 3, 9]]  # rows in any order, also twice
images.read(slice(0, 64), out=batch, dtype="float32")  # into a tensor that is there already

for batch in h5.Samples(image=images, label=file["labels"]).batches(64, shuffle=True):
    batch["image"], batch["label"]

h5.save("checkpoint.h5", {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": 3})
h5.load_model(model, "checkpoint.h5", group="model")

with h5.File("data.h5", "a") as file:
    file["labels"][3] = 7
    file["notes"] = ["one", "two"]
```

Most code that is written for h5py works with `import torchhdf5 as h5py`, and gets tensors.

- **Quick.** 6 times as fast as h5py, as the mean of 144 questions about real files, most of them with one thread, and
  up to 30 times with 16 threads. None is slower. Models load about as fast as with safetensors. See
  [Speed](docs/speed.md).
- **Careful.** Numbers never change silently. A damaged file gives an error, and no crash or invented numbers. A program
  that is killed does not damage the file that it was changing. What one call returns is of one version of the file,
  also while another program writes to it. See [Safety](docs/safety.md).
- **At home in many fields.** Tables of MATLAB and pandas, single cells of AnnData, and the units of netCDF come as what they
  are, without these programs. See [Files of other programs](docs/programs.md).
- **Complete.** Compounds, texts, lists of different lengths, references, links, virtual datasets, dimension scales,
  checkpoints of PyTorch, weights of Keras, files on S3, tensors on a GPU, and 16 filters without a plugin.

## Install

It is not on PyPI yet. There are wheels for Python 3.11 and later on Linux, for x86 and ARM, with glibc 2.17 or later or with
musl as in Alpine, on macOS, and on Windows. Each has about 3 MB, and needs no other package, apart from PyTorch or JAX. With
Rust 1.89 and a compiler for C, `pip install .` builds one for your computer, and `sh module/wheels.sh FOLDER` builds all of
them. The tests run on Linux for both, on macOS and on Windows, where [some things are different](docs/safety.md#windows).

## Documentation

- [Reading](docs/reading.md): files, parts of datasets, tables and texts, many files as one, files from afar
- [Training](docs/training.md): epochs in random order, windows of long recordings, GPUs, and how to write files for
  that
- [Files of other programs](docs/programs.md): MATLAB, pandas, AnnData and 10x Genomics, netCDF
- [Models and checkpoints](docs/models.md)
- [Examples](examples/README.md): ten whole programs, from pictures of tissue and single cells to the weather
- [Writing](docs/writing.md): new files, compression, changes in a file, virtual datasets
- [If you know h5py](docs/from-h5py.md): what is the same, what is different, and what is not there
- [Safety](docs/safety.md): damaged files, files that change, threads and processes
- [Speed](docs/speed.md)
- [All classes and functions](docs/api.md)
- [Rust](docs/rust.md): the crate without Python

## What it reads

All versions of the format up to HDF5 2, old and new groups, all kinds of chunk indexes, soft, hard and external links,
virtual datasets, and data in other files. The filters are gzip, shuffle, fletcher32, szip, nbit, scaleoffset, lzf, lz4,
zstd, bzip2, bitshuffle, blosc and blosc2, and those of some fields: ZFP (simulations), FCIDECOMP or JPEG-LS (weather
satellites), VBZ (signals of nanopores) and what BitGroom, Granular BitRound and BitRound (climate) leave. It writes gzip, zstd, lz4, lzf, szip, bzip2, bitshuffle, blosc and scaleoffset.
Others can be [functions in Python, or plugins](docs/writing.md#other-filters) for the HDF5 library, such as SZ and SPERR.

It also reads files in several parts and those with an image of the metadata cache. It does not read floats of more than 64
bits unless you ask for `dtype="float64"`.

## Work on it

`pytest` runs the tests, most of which compare with h5py. `python tests/real.py FOLDER` downloads real files from
physics, weather, biology, neuroscience and machine learning, and with `TORCHHDF5_DATA=FOLDER`, `pytest` compares all of
them with h5py, value by value. `python tests/compare.py FILE` does that for any other file. `python tests/edits.py
compare 0 100 25` makes the same random changes to 100 files with both libraries, and `kill` in place of `compare` ends
programs in the middle of their changes. `python tests/packages.py` runs the tests of eleven packages that use h5py, such as
AnnData, Keras and xarray, on h5py and on `torchhdf5.h5py`.
