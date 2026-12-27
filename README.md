# torchhdf5

Reads HDF5 files straight into tensors of PyTorch and JAX, and writes them. It is written in Rust from the specification
of the format, and needs neither the HDF5 library nor NumPy.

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
images.ranges([0, 90], [3, 95])  # pieces of different lengths, next to each other in one tensor
```

Whole files take one call, also for checkpoints and models of PyTorch:

```python
h5.save("checkpoint.h5", {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": 3})
h5.load("checkpoint.h5")  # the same dict, with every value as it was
h5.load_model(model, "checkpoint.h5", group="model")  # right into the weights of the model
```

And one epoch of training:

```python
samples = h5.Samples(image=file["images"], label=file["labels"], dtypes={"image": "float32"})
for batch in samples.batches(64, shuffle=True, seed=epoch):
    batch["image"], batch["label"]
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

## Checkpoints and models

`h5.save(path, tree)` takes a dict of tensors, numbers, texts, None, types, devices, and of lists, tuples and dicts of
all that, such as the `state_dict` of a model, an optimizer, a scheduler, and the state of the random numbers.
`h5.load(path)` gives back the same. A tensor that is there twice is in the file once, and comes back as one. Sparse
tensors and floats of 8 bits work too. `group="model"` loads only that part. An
object of another class is an error on saving. There is no pickle in the file, so a file from somebody else runs no
code.

Tensors are plain datasets under the names of the dict, so every other program with HDF5 reads them. What HDF5 has no
type for, such as whether something was a list or a tuple, is in the attribute `torchhdf5 notes` as JSON.

`h5.save_model(model, path)` and `h5.load_model(model, path, strict=True)` are for the weights alone. The second one
reads right into the memory that the model has, or gives memory to a model that was made with `device="meta"`. It has
the same answer and errors as `model.load_state_dict`. `h5.File(path)[name][...]` reads one weight, and
`file.load(names)` some of them.

`h5.load_keras(model, path, names)` takes the weights that Keras has written into a model of PyTorch with the same
layers, and turns their axes: from `.weights.h5`, `.h5` and `.keras` files, and the `tf_model.h5` of Hugging Face. A
module gets the layer whose name ends with its own, and `names` says it for the others. `h5.keras_layers(path)` lists
the layers.

```python
names = dict(zip(["conv1", "norm1", "fc"], h5.keras_layers("model.keras")))
h5.load_keras(model, "model.keras", names)
```

## GPUs

```python
file = h5.File("data.h5", device="cuda")
file["images"][0:64]                          # a tensor on the GPU
weights = h5.load("model.h5", device="cuda")
h5.load_model(model, "model.h5")              # each weight goes where the model has it
```

`device` goes for everything that comes from the file, and is what `torch.device` takes. Numbers go to a GPU of NVIDIA or
AMD through a few MB of memory that it can fetch by itself, one piece after the other: while the GPU fetches one, all
processors read or unpack the next. So a dataset can be larger than the memory of the computer. When a call is back, all
numbers are there. In the workers of a `DataLoader`, PyTorch does not allow GPUs. For JAX, use `jax.device_put`.

To make floats of pictures, read whole numbers and convert them on the GPU: `images[0:64].float()`. That takes a quarter
of the way.

On an H100 (a part of one, with 47 GB) and with files that are in memory already, the best of several runs. The others work
with one thread. With one thread, torchhdf5 takes 401 ms for the first model and 30 ms for the second:

| | torchhdf5 | safetensors | h5py |
| --- | --- | --- | --- |
| a model of 2 GB | 130 ms | 377 ms | 894 ms |
| 400 tensors, 94 MB | 22 ms | 28 ms | 99 ms |
| one dataset of 1 GB, packed with gzip | 439 ms | | 4185 ms |

## Training data

| in the files | how to go through it |
| --- | --- |
| datasets with a row for each sample | `h5.Samples(image=file["images"], label=file["labels"])` |
| the same, over many files | `h5.Samples(image=h5.join(paths, "images"), label=h5.join(paths, "labels"))` |
| a long series, such as a text in tokens or a recording | `h5.Samples(token=file["tokens"], window=1025, stride=1024)` |
| many recordings, such as the episodes of a robot | `h5.Samples(action=[one["action"] for one in episodes], window=16)` |
| the same, in one dataset with a list of their ends | `h5.Samples(action=file["action"], window=16, ends=file["ends"][...])` |
| a dataset or a group for each sample | `h5.Each(file["proteins"])` |
| a file for each sample | `h5.Each(paths, "features")`, or `h5.Each(paths)` for everything in them |

All of them can go to the `DataLoader` of PyTorch, which then asks for whole batches. No window goes from one recording
to the next. With `pad=True`, windows also begin close to the end of a recording, and repeat its last row.
`transform=` is called with each sample or batch.

With `h5.File(path, device="cuda")`, batches are on the GPU. `samples.batches(64)` then brings many rows there at once,
and each batch is a part of them, so there is no wait for the GPU between two batches.

`h5.join` makes one dataset of many, with everything that a dataset has. Files are opened when something of them is
wanted, so there can be more than a process may have open.

`samples.batches(64)` is the quickest way through compressed files. For 64 random rows, 64 chunks have to be unpacked,
and nearly all of that is thrown away. So it reads random chunks, as many as fit into half of its `buffer` of 256 MB,
mixes all of their rows, and reads the next ones meanwhile. If a file is sorted, for example by the labels, take a
larger `buffer`. `share=(rank, world_size)` is for several processes that train one model, and `start=1000` goes on
after so many batches. If your `transform` is slow, let a loader call it in several processes:
`DataLoader(samples.batches(64), batch_size=None, num_workers=4)`.

## If you know h5py

| h5py | torchhdf5 |
| --- | --- |
| `torch.from_numpy(data[...])` | `data[...]` |
| `file.visititems(f)` | `for name, thing in file.walk()` |
| the same, to read all | `file.load()`, or `file["group"].load()` |
| `{name: file[name][...] for name in names}` | `file.load(names)`, which reads them at the same time |
| `np.concatenate([h5py.File(path)["x"][...] for path in paths])` | `h5.join(paths, "x")[...]` |
| `data[np.unique(rows)]`, then put in order again | `data[rows]` |
| `torch.stack([... for start in starts])` | `data.crops(starts, shape)` |
| `[data[a:b] for a, b in ...]`, such as rows of a sparse matrix | `data.ranges(starts, stops)`, which is a `Ragged` |
| `data.astype("f4")[...]` | `data.read(dtype="float32")` |
| `data.read_direct(array)` | `data.read(out=tensor)`; pinned memory is fine, and quick to copy to a GPU |
| `table.fields(["x", "y"])[...]` | `table["x", "y"]`, or `table.read(["x", "y"])` |
| `texts.asstr()[...]` | `texts[...]` |
| `h5py.File(path, rdcc_nbytes=n)`, for each dataset | `h5.keep_unpacked(n)`, for all files together |
| `h5py.File(path, swmr=True)` | `h5.File(path, while_written=True)` |
| `import hdf5plugin` | not needed |
| `file.create_dataset(name, data=x, compression="gzip")` | `file.write(name, x, compression="gzip")` with `h5.Writer` |
| `maxshape=(None, ...)`, `resize`, and `data[n:] = rows` | `file.append(name, rows)` |

In existing files, h5py changes what `h5.Writer` has written, and nothing here changes them.

A step can be more than 1 but not negative, and two lists of rows and columns at once are not allowed, as in h5py.

## How fast it is

Times in milliseconds with files in the memory of the system, on one thread and on 4, of an Intel Xeon with 4 processors
at 2.6 GHz. h5py 3.16 uses HDF5 2.0 and does not get faster with threads. Both keep up to 256 MB of decoded chunks. All
answers are the same.

| question | 1 thread | 4 threads | h5py |
| --- | --- | --- | --- |
| Galaxy10, images, gzip: all 21,785 | 1110 | 293 | 3510 |
| Galaxy10: 64 random images | 609 | | 1760 |
| GOES-16, weather satellite, gzip: a whole image | 431 | 112 | 981 |
| GOES-16: 100 random boxes | 35 | | 87 |
| LIGO, gravitational waves, gzip: all 16.8 million numbers | 308 | 80 | 733 |
| NCEP, pressure of the air, gzip: a year on the whole Earth | 71 | 19 | 201 |
| NCEP: a year at one place | 0.90 | | 5.4 |
| PBMC, genes of 10,000 cells, gzip: all numbers | 161 | 43 | 797 |
| PBMC: 100 random cells | 18 | | 58 |
| TopTag, particle physics, blosc: 2 fields of a table of 1.3 GB | 143 | | 230 |
| Fashion-MNIST as plain float32: all 60,000 images | 24 | 8.2 | 50 |
| Fashion-MNIST: 256 random images | 0.46 | | 15 |
| MobileNet, weights of a model: all 262 arrays | 5.3 | | 57 |
| Robomimic, robots: the names and shapes of 342 arrays | 1.3 | | 42 |
| write NCEP again, gzip | 273 | 79 | 872 |
| write 31 MB without compression | 7.1 | | 7.8 |

Models, on the same machine, with one thread:

| question | torchhdf5 | safetensors | `torch.load` | h5py |
| --- | --- | --- | --- | --- |
| read ResNet-18 into a model | 6.8 | 8.2 | 32 | 34 |
| Qwen2.5-0.5B, 942 MB of `bfloat16`, into a model | 161 | 180 | 452 | 519 |
| save Qwen2.5-0.5B | 271 | 300 | 823 | 379 |

One epoch over the 21,785 images of Galaxy10 in random batches of 64 takes 0.4 s with `samples.batches`, on 4
processors. With random rows for each batch, as a `DataLoader` asks for them, it takes 43 s, and with h5py 660 s. There,
1,362 images share a chunk.

A machine of a cluster with a newer Xeon (Platinum 8568Y+) gave 16 processors:

| question | 16 threads | h5py |
| --- | --- | --- |
| Galaxy10 | 105 | 4,760 |
| GOES-16: a whole image | 64 | 1,460 |
| LIGO | 50 | 1,170 |
| NCEP: a year on the whole Earth | 16 | 350 |
| PBMC | 32 | 810 |
| Fashion-MNIST | 4.7 | 64 |
| Jungfrau, X-rays, bitshuffle and LZ4: 4 images of a detector | 47 | 964 |
| cells of a mouse, gzip: 2,000 genes of 12,640 cells | 47 | 870 |
| nanopore sequencing, VBZ: the signals of 200 random molecules | 2.0 | 44 |
| NCEP packed with ZFP | 37 | 551 |
| write Fashion-MNIST, plain, with one thread | 5.9 | 18 |

The geometric mean over all questions of the test bench there, most of them with one thread and one processor:

| compared with | questions | times as fast |
| --- | --- | --- |
| h5py, arrays, parts, tables, lists of contents and writing | 59 | 6.9 |
| h5py, files of other fields | 42 | 6.2 |
| h5py, models | 20 | 5.1 |
| h5py, training | 10 | 3.2 |
| h5py, files on a server | 10 | 5.3 |
| `torch.save` and `torch.load`, models | 15 | 2.1 |
| safetensors, models | 13 | 1.15 |

Long arrays are written past the memory of the system where the disk is quicker. The gain is smallest where the system
only copies plain numbers. Two questions of 141 were clearly slower than with h5py there: 64 random windows of images of a
robot took 22 and not 8.4 ms, and 4 random proteins 2.6 and not 1.5. The test bench takes 15 of its 16 processors from the
process while it runs, and 16 threads shared the last one then. Now each call counts the processors that it may use. With
one processor from the beginning, these windows took 2.8 ms. safetensors is quicker for whoever loads a model and looks at
each number once, because it only shows the file: 11 and not 19 ms for ResNet-18. Here, all numbers are a copy, so that they
stay what they are when somebody writes to the file. The first read of a whole plain array from a slow disk takes about as
long as with h5py.

On storage that takes 20 milliseconds to answer, which a small program simulates here, with 4 threads:

| question | torchhdf5 | h5py |
| --- | --- | --- |
| GOES-16: a whole image | 300 | 13,800 |
| Fashion-MNIST: all images | 330 | 14,800 |
| Fashion-MNIST: 200 random images | 130 | 3,900 |
| Robomimic: all arrays, with `load()` | 380 | 10,700 |
| one virtual dataset over 200 files | 260 | 4,300 |

Real shared storage reads ahead for h5py too, so the gain is smaller there. The first read from a CephFS of a cluster,
with one thread:

| question | torchhdf5 | h5py |
| --- | --- | --- |
| Galaxy10 | 2,310 | 6,040 |
| GOES-16: a whole image | 801 | 1,590 |
| LIGO | 566 | 1,360 |
| PBMC | 370 | 1,100 |
| Fashion-MNIST | 230 | 382 |

Large first reads from a quick disk in the machine go past the page cache of the system, if that turns out to be
quicker. On a disk of that cluster, one thread read 188 MB of plain numbers in 39 ms that way, and in 60 to 90 ms the
first time in a process. h5py took 110. What a program reads again and again comes through the page cache.

## Files

`h5.File(source, library="torch", *, device=None, cache=True, other_files="folder", fill_missing=False,
while_written=False)`

- `source` is a path, an open file, or an address for fsspec such as `s3://bucket/data.h5`.
- `library` is `"torch"`, `"jax"`, `"numpy"` or None. None gives `torchhdf5.Array`, which every library can read.
- `device` is where the tensors of PyTorch are, such as `"cuda"`.
- `cache` keeps decoded chunks in memory, for whoever wants another part of the same ones. Those of all files together
  take up to 256 MB, or what `h5.keep_unpacked(bytes)` says.
- `other_files` says where files may be to which links, virtual datasets and external data lead: in the same `"folder"`,
  `"anywhere"`, or `"never"`.
- `fill_missing` gives the fill value for data in files that are not there. Without it, that is an error.
- `while_written` opens a file that another program is writing.

An object is safe to use from several threads and after a fork, and can be pickled. A read takes all processors, or one
in a worker of a `DataLoader`. `threads=` changes that.

A damaged file gives an error, and no crash or invented numbers, as far as the damage can be seen.

Another program may write to a file while it is open here. Everything that one call returns belongs to one version of the
file: the names in a group, the attributes, the numbers and texts of a dataset, and all that `load` brings. For that, the
times of the file are looked at after each call. If somebody has written to it meanwhile, everything is read again, until
nobody writes, or until the same comes out for a while. If a program writes over the file without any pause, there is an
error after two seconds. A file that only grows can be read all the time, and what one call returns can end at a different
row for each dataset then. HDF5 itself gives a mix of old and new parts, or zeros, and says nothing.

What is open sees the new numbers. A dataset keeps the shape that it had when it was opened, and its name counts: if a
program puts another dataset in its place, that one is read, and it is an error if this has other numbers or fewer rows.

Some changes cannot be seen from here. h5py and others write a file in many steps, and between two of them it can be
incomplete for a moment, so it is best to write a new file and give it the old name when it is complete, as `h5.save` does.
And the times say nothing if a program writes over old bytes through mapped memory or with `O_DIRECT`.

Long plain arrays that are in memory already are copied from where the system shows the file, which is quicker than to
read them. If the file is cut off then, the system sends the signal SIGBUS. So the first such read puts a handler for it
in front of the one that is there, and hands on everything that has nothing to do with these files.

It reads all versions of the format up to HDF5 2, old and new groups, all kinds of chunk indexes, soft, hard and
external links, virtual datasets, and data in other files. The filters are gzip, shuffle, fletcher32, szip, nbit,
scaleoffset, lzf, lz4, zstd, bzip2, bitshuffle, blosc and blosc2, and those of some fields: ZFP (simulations), FCIDECOMP
or JPEG-LS (weather satellites) and VBZ (signals of nanopores). The times of PyTables come as int32 with seconds, or as
int64 with `seconds << 32 | microseconds`, as they are in the file.

It does not read SZ, SZ3, SPERR, HTJ2K and LZO, floats of more than 64 bits unless you ask for `dtype="float64"`,
selections of single points in virtual datasets, and files with an image of the metadata cache.

### Slow storage

On the shared storage of a cluster, a read can take 50 milliseconds, however short it is. When the reader notices that,
it asks for all pieces of a request at once and works on those that are there. The same goes for indexes, for
`file.walk()`, and for the many small datasets that `file.load()` reads. For a server, `source` can be an open file of
fsspec.

## New files

```python
with h5.Writer("data.h5") as file:
    file["labels"] = labels
    file.write("images", images, compression="gzip", chunks=(64, 28, 28), attrs={"units": "counts"})
    for batch in batches:
        file.append("features", batch, compression="zstd")
    file.set_attrs("/", {"made by": "me"})
```

- The file gets its name when it is closed without an error. Until then nobody sees a part of it, and a file that has
  this name stays as it is. `h5.Writer(path, replace=True)` replaces it, and without `replace` that is an error.
- Data can be tensors of PyTorch and JAX, arrays of NumPy, `Ragged`, texts, numbers, lists of them, and dicts, which
  become groups.
- `compression` is `"gzip"`, `"zstd"` or `"lz4"`, with a `level`. Every program with the HDF5 library reads gzip. The
  others need a plugin there. Chunks are packed on all processors. For numbers, the levels 1 to 4 of gzip are the same:
  about as small as level 4 of zlib, and much quicker.
- `chunks` is a shape, a number of rows, or True. Without it, compressed data has chunks of about 256 KB. Chunks of one
  batch are best for training, and those of the shape of a crop for crops.
- `checksum=True` gives each chunk a checksum. A chunk that has changed on a disk is an error then, and not wrong
  numbers.
- `bfloat16` has no type of its own in other libraries, so h5py reads it as `float32`.

The same data gives the same bytes, whatever the time and the number of threads. Every library since HDF5 1.8 can read
these files, change them and add to them.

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

`codecs/` is a crate of its own with the encoders and decoders, for other formats that use the same ones, such as Zarr.

## Work on it

`python tests/real.py FOLDER` downloads real files from physics, weather, biology, neuroscience and machine learning.
With `TORCHHDF5_DATA=FOLDER`, `pytest` compares all of them with h5py, value by value.
`python tests/compare.py FILE` does that for any other file.
