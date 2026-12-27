# Speed

All times are for real, public files of many fields, and the answers of both libraries were compared number by number. A
question is asked many times in turns, and the table has the middle one of the times.

## A machine with 16 processors

Intel Xeon Platinum 8568Y+, files in the memory of the system, h5py 3.16 with HDF5 2.0, on 27 December 2026. h5py does
not get faster with threads.

| question | 1 thread | 16 threads | h5py |
| --- | --- | --- | --- |
| weather satellite GOES-16, gzip: a whole image | 657 ms | 75 ms | 1.52 s |
| the same: 100 random boxes | 35 ms | | 214 ms |
| pressure of the air (NCEP), gzip: a year on the whole Earth | 97 ms | 17.5 ms | 325 ms |
| the same: a year at one place | 0.86 ms | | 9.0 ms |
| gravitational waves (LIGO), gzip: 16.8 million numbers | 404 ms | 58 ms | 1.21 s |
| genes of 10,000 cells (PBMC), gzip: all numbers | 232 ms | 35 ms | 874 ms |
| the same: 100 random cells | 17 ms | | 133 ms |
| X-rays (Jungfrau), bitshuffle and LZ4: 4 images | 364 ms | 46 ms | 949 ms |
| nanopore sequencing, VBZ: 200 random molecules | 9.4 ms | 3.3 ms | 41 ms |
| a field packed with ZFP | 192 ms | 35 ms | 541 ms |
| cells of MATLAB 7.3: all of them | 402 ms | | 2.93 s |
| 4,403 proteins: names and shapes of all datasets | 23 ms | | 633 ms |
| 4,403 proteins: 256 random ones | 1.8 ms | | 30 ms |
| Fashion-MNIST, plain numbers: all images | 42 ms | 5.6 ms | 70 ms |
| the same: 256 random images | 0.51 ms | | 19 ms |
| particle physics (TopTag), blosc: 2 fields of a table of 1.3 GB | 156 ms | | 277 ms |
| write NCEP again, gzip | 362 ms | | 1.08 s |
| write Fashion-MNIST, plain | 6.1 ms | | 17 ms |

The geometric mean over 59 questions about files, arrays, parts, tables and writing is **6.6 times** as fast as h5py,
and **6.0 times** over 85 questions about servers, training, models and files of more fields. Most of them use one
thread. None of the 144 is slower.

## Models

The same machine, one thread:

| question | torchhdf5 | safetensors | `torch.save`, `torch.load` | h5py |
| --- | --- | --- | --- | --- |
| ResNet-18: load into a model | 13 ms | 19 ms | 26 ms | 27 ms |
| ResNet-18: save | 20 ms | 32 ms | 45 ms | 40 ms |
| ResNet-18: load, and look at every number | 20.5 ms | 12.1 ms | 32 ms | 45 ms |
| EfficientNet-B0: load into a model | 15.5 ms | 19 ms | 41 ms | 63 ms |
| a LoRA with 1,038 small tensors: load into a model | 62 ms | 67 ms | 116 ms | |
| a checkpoint with the state of Adam: load | 44 ms | | 86 ms | |

safetensors is quicker for whoever loads a large tensor and looks at each number once, because it only shows the file.
Here, all numbers are a copy, so that they stay what they are when somebody writes to the file.

On a part of an H100 with 47 GB, files in memory, the best of several runs. The others work with one thread. With one
thread, torchhdf5 takes 401 ms for the first model and 30 ms for the second:

| question | torchhdf5 | safetensors | h5py |
| --- | --- | --- | --- |
| a model of 2 GB to the GPU | 130 ms | 377 ms | 894 ms |
| 400 tensors, 94 MB | 22 ms | 28 ms | 99 ms |
| one dataset of 1 GB, packed with gzip | 439 ms | | 4185 ms |

## Training

Time for one sample, in batches of 64, or of 256 for the robots:

| one epoch in random order | 1 thread | 16 threads | h5py |
| --- | --- | --- | --- |
| Fashion-MNIST, plain | 1.4 µs | 0.65 µs | 3.7 µs |
| PatchCamelyon, tissue | 5.0 µs | | 14 µs |
| Robomimic, robots: windows of 16 steps | 2.6 µs | 3.3 µs | 10.6 µs |

h5py reads whole chunks in this comparison, as `samples.batches` does. If a program asks for 64 random rows of a packed
file instead, nearly all of what is unpacked is thrown away, and an epoch can take many times as long with any
library.

Small samples gain a lot from `samples.batches`, also without compression, because the `DataLoader` takes each batch
apart and puts it together again. With four processors, a row of 21 numbers in two datasets takes 0.2 µs. The
`DataLoader` needs 2.9 µs for it.

## Slow storage

When a read takes long, however short it is, torchhdf5 asks for all pieces of a request at once.

| question | torchhdf5 | h5py |
| --- | --- | --- |
| 32 random rows of a server far away | 124 ms | 3.26 s |
| a whole image of a server far away | 2.24 s | 10.6 s |
| one box of a file on S3, far away | 206 ms | 2.33 s |
| 200 files as one dataset: 256 random rows | 2.6 ms | 15.9 ms |

Large first reads from a quick disk in the machine go past the page cache of the system, if that turns out to be
quicker. What a program reads again and again comes through the page cache.

## Where it gains least

- Plain numbers that are in memory already, with one thread: both libraries only copy them. That is 1.6 to 1.8 times as
  fast.
- Many small writes one after the other: 1.8 times.
- A codec that takes nearly all of the time, such as JPEG-LS or blosc: about 2 times with one thread, and more with
  several.
