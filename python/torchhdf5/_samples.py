"""Datasets for the `DataLoader` of PyTorch, and for every other loop over samples."""

import copy
import os
from array import array
from bisect import bisect_left
from collections.abc import Mapping
from functools import partial
from itertools import accumulate, product
from math import prod

from ._native import Group, _load_files, _steadily, _together, _Windows, join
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
        self.windows = None if window is None else _Windows(window, stride, pad, self._ends(ends))
        # Which of them there are, if they are not all.
        self.numbers = None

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

    def only(self, samples):
        """The same with only some samples, for example those for training. `samples` is a slice, a list of numbers, or True
        or False for each one. They stay in the order of the file.

        >>> numbers = torch.randperm(len(samples), generator=torch.Generator().manual_seed(0))
        >>> valid, train = samples.only(numbers[:1000]), samples.only(numbers[1000:])
        """
        found = copy.copy(self)
        found.numbers = self._numbers(chosen(samples, len(self)))
        return found

    def _numbers(self, wanted):
        """The numbers that these samples would have if none was left out."""
        if self.numbers is None:
            return wanted
        if isinstance(wanted, (range, slice)):
            return self.numbers[wanted if isinstance(wanted, slice) else slice(wanted.start, wanted.stop, wanted.step)]
        return array("q", map(self.numbers.__getitem__, wanted))

    def __len__(self):
        if self.numbers is not None:
            return len(self.numbers)
        return self.rows if self.windows is None else len(self.windows)

    def __getitem__(self, i):
        sample = self._read(i)
        return sample if self.transform is None else self.transform(sample)

    def __getitems__(self, numbers):
        samples = split(self._read(numbers))
        return samples if self.transform is None else [self.transform(sample) for sample in samples]

    def _read(self, i):
        """One sample, or several as a batch, before anything transforms them. All of it is of one version of each file."""
        if self.numbers is not None:
            i = self.numbers[i] if hasattr(i, "__index__") and not getattr(i, "ndim", 0) else self._numbers(listed(i))
            i = slice(i.start, i.stop, i.step) if isinstance(i, range) else i
        sources = [getattr(dataset, "_source", dataset) for dataset in self.datasets.values()]
        reads = self._reads(i)
        return dict(zip(reads, _steadily(sources, lambda: _together(sources, list(reads.values()))), strict=True))

    def _reads(self, i):
        """For each dataset, a function that reads its part of what somebody has asked for."""
        if self.windows is None:
            return {
                name: partial(dataset.read, i, dtype=self.dtypes.get(name)) for name, dataset in self.datasets.items()
            }
        length, is_one = self.windows.length, hasattr(i, "__index__") and not getattr(i, "ndim", 0)
        numbers = [i] if is_one else range(len(self.windows))[i] if isinstance(i, slice) else i
        starts, are_whole = self.windows.starts(numbers)
        reads, rows = {}, None
        for name, dataset in self.datasets.items():
            dtype = self.dtypes.get(name)
            if not are_whole or not hasattr(dataset, "crops"):
                rows = self.windows.rows(numbers) if rows is None else rows
                read = partial(dataset.read, rows, dtype=dtype)
                reads[name] = read if is_one else lambda read=read: folded(read(), len(starts), length)
            elif is_one:
                reads[name] = partial(dataset.read, slice(starts[0], starts[0] + length), dtype=dtype)
            else:
                reads[name] = partial(dataset.crops, starts, (length,), dtype=dtype)
        return reads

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
        if self.numbers is not None:
            spans = [(bisect_left(self.numbers, start), bisect_left(self.numbers, end)) for start, end in spans]
        return [(start, end) for start, end in spans if start < end]

    def _bytes(self):
        """How many bytes a sample has, more or less."""
        bytes = sum(getattr(dataset, "nbytes", 0) for dataset in self.datasets.values()) // max(1, self.rows)
        return bytes if self.windows is None else bytes * self.windows.length


def is_mask(wanted):
    """Whether this is True or False for each sample, and not a list of numbers."""
    return "bool" in str(getattr(wanted, "dtype", "")) or len(wanted) > 0 and isinstance(wanted[0], bool)


def listed(wanted):
    """A list of numbers, or a slice as it is. True or False for each sample is a list too."""
    if isinstance(wanted, (slice, range)):
        return wanted
    wanted = wanted if hasattr(wanted, "__len__") else list(wanted)
    has_marks = is_mask(wanted)
    wanted = wanted.tolist() if hasattr(wanted, "tolist") else wanted
    return [i for i, is_wanted in enumerate(wanted) if is_wanted] if has_marks else wanted


def chosen(wanted, count):
    """The numbers of some of so many samples, in order."""
    if isinstance(wanted, slice):
        found = range(count)[wanted]
        return found if found.step > 0 else found[::-1]
    if hasattr(wanted, "__len__") and len(wanted) != count and is_mask(wanted):
        raise IndexError(f"there are {count} samples, and True or False for {len(wanted)}")
    found = array("q", (number + count if number < 0 else number for number in listed(wanted)))
    if any(not 0 <= number < count for number in found):
        raise IndexError(f"there are only {count} samples")
    return array("q", sorted(found))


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


def masked(dataset, mask, **options):
    """The elements where a mask for the first axes of the dataset is true, one after the other."""
    shape = tuple(mask.shape)
    if shape != dataset.shape[: len(shape)]:
        raise IndexError(f"the mask has the shape {shape}, and the dataset has {dataset.shape}")
    # Only rows in which something is wanted are read.
    rows = mask.reshape(shape[0], prod(shape[1:])).any(1)
    return _picked(dataset.read(rows, **options), mask[rows])


def write_masked(dataset, mask, values):
    """Changes the elements where a mask for the first axes of the dataset is true, one after the other."""
    shape = tuple(mask.shape)
    if shape != dataset.shape[: len(shape)]:
        raise IndexError(f"the mask has the shape {shape}, and the dataset has {dataset.shape}")
    rows = mask.reshape(shape[0], prod(shape[1:])).any(1)
    part, mask = dataset.read(rows), mask[rows]
    if hasattr(part, "is_floating_point"):
        import torch

        values = torch.as_tensor(values)
        if values.is_floating_point() and not (part.is_floating_point() or part.is_complex()):
            raise TypeError(f"numbers of {values.dtype} would change in a dataset of {part.dtype}")
        part[torch.as_tensor(mask)] = values.to(part)
    elif hasattr(part, "at"):
        part = part.at[mask].set(values)
    else:
        part[mask] = values
    dataset[rows] = part


def _picked(values, mask):
    if isinstance(values, dict):
        return {name: _picked(value, mask) for name, value in values.items()}
    if isinstance(values, Ragged):
        mask = mask.reshape(-1).tolist()
        return [one for one, is_wanted in zip(values, mask, strict=True) if is_wanted]
    if isinstance(values, list):
        return list(_picked_of_lists(values, mask.tolist()))
    if hasattr(values, "is_floating_point"):
        import torch

        return values[torch.as_tensor(mask)]
    return values[mask.numpy() if hasattr(mask, "numpy") else mask]


def _picked_of_lists(values, mask):
    for value, wanted in zip(values, mask, strict=True):
        if isinstance(wanted, list):
            yield from _picked_of_lists(value, wanted)
        elif wanted:
            yield value


def chunks(dataset, sel=None):
    """An index for each chunk of a dataset, or for the part of each chunk that is in `sel`."""
    if dataset.chunks is None:
        raise TypeError("this dataset has no chunks")
    sel = sel if isinstance(sel, tuple) else () if sel is None or sel is Ellipsis else (sel,)
    if not all(isinstance(side, slice) for side in sel) or len(sel) > dataset.ndim:
        raise TypeError("iter_chunks takes slices, one for each axis")
    sides = []
    for axis, (length, chunk) in enumerate(zip(dataset.shape, dataset.chunks, strict=True)):
        start, stop, step = (sel[axis] if axis < len(sel) else slice(None)).indices(length)
        if step != 1:
            raise ValueError("iter_chunks takes slices with every element")
        ends = [*range(start - start % chunk + chunk, stop, chunk), stop] if start < stop else []
        sides.append([slice(max(start, (end - 1) // chunk * chunk), end, 1) for end in ends])
    return product(*sides)
