"""Datasets for the `DataLoader` of PyTorch, and for every other loop over samples."""

import os
from bisect import bisect_right
from collections.abc import Mapping
from itertools import accumulate, pairwise

from ._native import Dataset, Group, _load_files, join
from ._ragged import Ragged


class Samples:
    """Several datasets with the same first axis: sample `i` is a dict with row `i` of each.

    >>> samples = Samples(image=file["images"], label=file["labels"])
    >>> loader = torch.utils.data.DataLoader(samples, batch_size=64, shuffle=True, num_workers=4)

    A list of numbers gives a whole batch, which is read at once. The loader above asks for its batches that way. If the
    file is compressed, `batches` is much quicker, because it reads what is packed together at the same time:

    >>> for batch in samples.batches(64, shuffle=True, seed=epoch): ...

    A list of datasets stands for all of their rows, one dataset after the other. `join` does that for many files.

    With `window`, a sample is so many rows in a row, for example some seconds of a recording or a piece of a text. The
    next one begins `stride` rows later. No window goes from one dataset of a list to the next one. If all recordings are
    in one dataset, `ends` says before which rows they end. With `pad`, windows also begin close to the end of a
    recording, and repeat its last row as often as necessary.

    `dtypes` says which of them become another type, for example `{"image": "float32"}`. `transform` is called with each
    dict, which is one sample or a batch, just as somebody has asked for it.
    """

    def __init__(
        self, datasets=None, /, *, window=None, stride=1, ends=None, pad=False, dtypes=None, transform=None, **named
    ):
        given = {**(datasets or {}), **named}
        self.datasets = {name: join(one) if isinstance(one, (list, tuple)) else one for name, one in given.items()}
        self.dtypes = dict(dtypes or {})
        self.transform = transform
        lengths = {name: len(dataset) for name, dataset in self.datasets.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"these datasets do not have the same length: {lengths}")
        if unknown := self.dtypes.keys() - self.datasets.keys():
            raise ValueError(f"there is no dataset {sorted(unknown)} for these dtypes")
        if window is None and (stride != 1 or ends is not None or pad):
            raise ValueError("stride, ends and pad are about windows, and window says how long they are")
        self.rows = next(iter(lengths.values()))
        self.windows = None if window is None else Windows(window, stride, pad, self._ends(ends))

    def _ends(self, ends):
        """Where each recording ends."""
        if ends is not None:
            return [int(end) for end in ends]
        parts = {name: getattr(dataset, "parts", None) for name, dataset in self.datasets.items()}
        parts = {name: lengths for name, lengths in parts.items() if lengths is not None}
        first = next(iter(parts.values()), [self.rows])
        if wrong := [name for name, lengths in parts.items() if lengths != first]:
            raise ValueError(f"the parts of {wrong[0]} and {next(iter(parts))} do not have the same lengths")
        return list(accumulate(first))

    def __len__(self):
        return self.rows if self.windows is None else len(self.windows)

    def __getitem__(self, i):
        sample = {name: self._read(name, i) for name in self.datasets}
        return sample if self.transform is None else self.transform(sample)

    def __getitems__(self, numbers):
        samples = split({name: self._read(name, numbers) for name in self.datasets})
        return samples if self.transform is None else [self.transform(sample) for sample in samples]

    def _read(self, name, i):
        dataset, dtype = self.datasets[name], self.dtypes.get(name)
        if self.windows is None:
            return dataset.read(i, dtype=dtype)
        return self.windows.read(dataset, i, dtype)

    def batches(self, size, **options):
        """All samples once, in batches, for one epoch. See `Batches` for the options."""
        from ._batches import Batches

        return Batches(self, size, **options)

    def _spans(self, bytes):
        """All samples in pieces, each with numbers from one to another, that are quick to read at once."""
        # Whatever has the most bytes takes the most time.
        main = max(self.datasets.values(), key=lambda dataset: getattr(dataset, "nbytes", 0))
        row = max(1, getattr(main, "nbytes", 0) // max(1, self.rows))
        spans = main._spans(max(1, bytes // row))
        if self.windows is not None:
            spans = [(self.windows.first_from(start), self.windows.first_from(end)) for start, end in spans]
        return [(start, end) for start, end in spans if start < end]

    def _bytes(self):
        """How many bytes a sample has, more or less."""
        bytes = sum(getattr(dataset, "nbytes", 0) for dataset in self.datasets.values()) // max(1, self.rows)
        return bytes if self.windows is None else bytes * self.windows.length


class Windows:
    """Pieces of the same length of recordings that lie one after the other."""

    def __init__(self, length, stride, pad, ends):
        if length < 1 or stride < 1:
            raise ValueError("window and stride are at least 1")
        if any(end < start for start, end in pairwise([0, *ends])):
            raise ValueError("the ends of the recordings do not rise")
        self.length, self.stride, self.ends = length, stride, ends
        self.starts = [0, *ends[:-1]]
        last = 1 if pad else length  # so many rows at least are there
        counts = [max(0, (end - start - last) // stride + 1) for start, end in zip(self.starts, ends)]
        self.before = [0, *accumulate(counts)]

    def __len__(self):
        return self.before[-1]

    def place(self, i):
        """The first row of a window, and where its recording ends."""
        if not -len(self) <= i < len(self):
            raise IndexError(f"sample {i} of {len(self)}")
        i = int(i) % len(self)
        part = bisect_right(self.before, i) - 1
        return self.starts[part] + (i - self.before[part]) * self.stride, self.ends[part]

    def first_from(self, row):
        """The number of the first window that begins at this row or after it."""
        part = min(bisect_right(self.ends, row), len(self.ends) - 1)
        number = max(0, -((self.starts[part] - row) // self.stride))
        return min(self.before[part] + number, self.before[part + 1])

    def read(self, dataset, i, dtype):
        if hasattr(i, "__index__") and not getattr(i, "ndim", 0):
            start, end = self.place(i)
            if start + self.length <= end:
                return dataset.read(slice(start, start + self.length), dtype=dtype)
            return dataset.read([min(row, end - 1) for row in range(start, start + self.length)], dtype=dtype)
        numbers = range(len(self))[i] if isinstance(i, slice) else getattr(i, "tolist", lambda: i)()
        places = [self.place(number) for number in numbers]
        if not isinstance(dataset, Dataset) or any(start + self.length > end for start, end in places):
            rows = [min(row, end - 1) for start, end in places for row in range(start, start + self.length)]
            return folded(dataset.read(rows, dtype=dtype), len(places), self.length)
        return dataset.crops([[start] for start, _ in places], (self.length,), dtype=dtype)


def folded(rows, count, length):
    """Rows with a new first axis: so many times this number of them."""
    if isinstance(rows, dict):
        return {name: folded(value, count, length) for name, value in rows.items()}
    if isinstance(rows, (list, Ragged)):
        return [rows[i * length : (i + 1) * length] for i in range(count)]
    return rows.reshape(count, length, *rows.shape[1:])


class Each:
    """One dataset for each sample, or one group. They can have different shapes.

    >>> Each(file["proteins"])                      # sample i is what has name i in this group
    >>> Each(file, ["train/a", "train/b"])          # these datasets or groups
    >>> Each(sorted(glob.glob("*.h5")), "features")  # this dataset or group of each file
    >>> Each(sorted(glob.glob("*.h5")))             # all of each file

    A dataset is a tensor, and a group is a dict with everything in it. A list of numbers gives a list, and all of it is
    read at once. Files are opened when a sample of them is wanted, and then closed again. `library` and the other
    `options` are those of `File`, for such files.
    """

    def __init__(self, source, name=None, *, transform=None, library="torch", **options):
        self.transform = transform
        if isinstance(source, Group):
            if options or library != "torch":
                raise TypeError("the file is open already, with its own library and options")
            self.group, self.names = (
                source,
                source.keys() if name is None else [name] if isinstance(name, str) else name,
            )
            return
        if isinstance(source, (str, os.PathLike)):
            raise TypeError("Each takes an open file or a group of it, or a list of paths")
        self.group, self.names = None, [os.fspath(path) for path in source]
        self.name, self.library, self.options = name or "/", library, options

    def __len__(self):
        return len(self.names)

    def read(self, key, *, dtype=None, threads=None):
        """One sample for a number, or a list of them for a slice or some numbers."""
        is_one = hasattr(key, "__index__") and not getattr(key, "ndim", 0)
        if isinstance(key, slice):
            names = self.names[key]
        else:
            names = [self.names[number] for number in ([key] if is_one else getattr(key, "tolist", lambda: key)())]
        if self.group is None:
            found = _load_files(names, self.name, self.library, threads=threads, **self.options)
        else:
            by_name = self.group.load(names, threads=threads)
            found = [by_name[name] for name in names]
        if dtype is not None:
            found = [converted(one, dtype) for one in found]
        return found[0] if is_one else found

    def __getitem__(self, i):
        found = self.read(i)
        if self.transform is None:
            return found
        return [self.transform(one) for one in found] if isinstance(found, list) else self.transform(found)

    __getitems__ = __getitem__

    def _spans(self, rows):
        return [(i, i + 1) for i in range(len(self))]


def converted(value, dtype):
    if isinstance(value, dict):
        return {name: converted(one, dtype) for name, one in value.items()}
    if hasattr(value, "is_floating_point"):
        import torch

        return value.to(getattr(torch, dtype) if isinstance(dtype, str) else dtype)
    return value.astype(dtype)


def split(batch):
    """A batch as a list of samples."""
    if isinstance(batch, Mapping):
        return [dict(zip(batch, sample)) for sample in zip(*map(split, batch.values()))]
    if isinstance(batch, (list, Ragged)):
        return list(batch)
    return [batch[i] for i in range(len(batch))]


# Rows are read many at once, in pieces of about this many bytes.
PIECE = 4 << 20


def each(dataset):
    """The rows of a dataset, one by one."""
    if dataset.ndim == 0:
        raise TypeError("a dataset without axes has no rows")
    # Whole chunks, so that none is decoded twice.
    for start, end in dataset._spans(max(1, PIECE // max(1, dataset.nbytes // max(1, len(dataset))))):
        yield from split(dataset[start:end])
