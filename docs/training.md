# Training

```python
import torch
import torchhdf5 as h5

with h5.Writer("train.h5") as file:
    file.write(
        "image", torch.randint(0, 256, (1000, 3, 32, 32), dtype=torch.uint8), chunks=(50, 3, 32, 32), compression="gzip"
    )
    file["label"] = torch.randint(0, 10, (1000,))
```

## Rows in random order

```python
file = h5.File("train.h5")
samples = h5.Samples(image=file["image"], label=file["label"], dtypes={"image": "float32"})

len(samples)  # 1000
samples[5]["image"].shape  # (3, 32, 32)
samples[[4, 900, 17]]["label"].shape  # (3,)

for epoch in range(2):
    for batch in samples.batches(64, shuffle=True, seed=epoch):
        batch["image"], batch["label"]
```

`samples.batches` is the quickest way through a file. If chunks are packed, a random row costs as much as its whole
chunk. So it reads random chunks, as many as fit into half of its `buffer` of 256 MB, mixes all of their rows, and reads
the next ones meanwhile. If rows that are close to each other are alike, for example because the file is sorted by the
labels, take a larger `buffer`.

Its other choices:

- `drop_last=True` leaves out the last batch if it is not full.
- `share=(rank, world_size)` is for several processes that train one model. Each of them gets other rows.
- `start=1000` goes on after so many batches, for example after a restart.

`samples.only` takes some of the samples, for example those for training and those for tests. It takes a slice, a list of
numbers, or True or False for each sample.

```python
numbers = torch.randperm(len(samples), generator=torch.Generator().manual_seed(0))
valid, train = samples.only(numbers[:100]), samples.only(numbers[100:])
len(train), len(valid), len(train.batches(64))  # (900, 100, 15)
```

`Samples` works with the `DataLoader` of PyTorch as well, which then asks for whole batches:

```python
from torch.utils.data import DataLoader

loader = DataLoader(samples, batch_size=64, shuffle=True, num_workers=2)
next(iter(loader))["image"].shape  # (64, 3, 32, 32)
```

If your `transform` is slow, use both: `DataLoader(samples.batches(64), batch_size=None, num_workers=4)`.

[Whole programs](../examples/README.md) show this with files of several fields.

## Which kind of data

| in the files | how to go through it |
| --- | --- |
| datasets with a row for each sample | `h5.Samples(image=file["images"], label=file["labels"])` |
| the same, over many files | `h5.Samples(image=h5.join(paths, "images"), label=h5.join(paths, "labels"))` |
| a long series, such as a text in tokens or a recording | `h5.Samples(token=file["tokens"], window=1025, stride=1024)` |
| many recordings, such as the episodes of a robot | `h5.Samples(action=[one["action"] for one in episodes], window=16)` |
| the same, in one dataset with a list of their ends | `h5.Samples(action=file["action"], window=16, ends=file["ends"][...])` |
| a dataset or a group for each sample | `h5.Each(file["proteins"])` |
| a file for each sample | `h5.Each(paths, "features")`, or `h5.Each(paths)` for everything in them |

No window goes from one recording to the next. With `pad=True`, windows also begin close to the end of a recording, and
repeat its last row. `transform=` is called with each sample or batch.

```python
with h5.Writer("series.h5") as file:
    file["signal"] = torch.arange(1000.0)

windows = h5.Samples(signal=h5.File("series.h5")["signal"], window=100, stride=50)
len(windows)  # 19
windows[1]["signal"][:3]  # tensor([50., 51., 52.])
```

## GPUs

With `h5.File(path, device="cuda")`, batches are on the GPU. `samples.batches(64)` brings many rows there at once, and
each batch is a part of them, so there is no wait for the GPU between two batches. In the worker processes of a
`DataLoader`, PyTorch does not allow GPUs.

To make floats of pictures, read whole numbers and convert them on the GPU: `images[0:64].float()`. That takes a quarter
of the way.

The same works for JAX with `h5.File(path, library="jax", device="gpu")`. With a sharding as `device`, each batch is
spread over several GPUs.

## How to write files for training

- Give images and other large rows chunks of one to a few rows if you read them in random order with a `DataLoader`, and
  chunks of 256 KB to 1 MB if you use `samples.batches`.
- `compression="lz4"` is the quickest to read, `"zstd"` is small and quick, and every other program reads `"gzip"`.
  Compression helps little for pictures that are packed already, such as JPEG. Keep those as lists of bytes, with
  `h5.Ragged.of([path.read_bytes() for path in paths])`.
- One dataset with many rows is much quicker than one dataset for each sample.
