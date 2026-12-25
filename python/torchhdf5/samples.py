"""Datasets for the `DataLoader` of PyTorch, and for every other loop over samples."""

from collections.abc import Mapping

from .ragged import Ragged


class Samples:
    """Several datasets with the same first axis: sample `i` is a dict with row `i` of each.

    >>> samples = Samples(image=file["images"], label=file["labels"])
    >>> loader = torch.utils.data.DataLoader(samples, batch_size=64, shuffle=True, num_workers=4)

    A list of numbers gives a whole batch, which is read at once. The loader above asks for its batches that way. It is
    still faster to let the loader take them as they are:

    >>> sampler = torch.utils.data.BatchSampler(torch.utils.data.RandomSampler(samples), 64, drop_last=True)
    >>> loader = torch.utils.data.DataLoader(samples, sampler=sampler, batch_size=None, num_workers=4)

    `dtypes` says which of them become another type, for example `{"image": "float32"}`. `transform` is called with each
    dict, which is one sample or a batch, just as somebody has asked for it.
    """

    def __init__(self, datasets=None, /, *, dtypes=None, transform=None, **named):
        self.datasets = {**(datasets or {}), **named}
        self.dtypes = dict(dtypes or {})
        self.transform = transform
        lengths = {name: len(dataset) for name, dataset in self.datasets.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"these datasets do not have the same length: {lengths}")
        if unknown := self.dtypes.keys() - self.datasets.keys():
            raise ValueError(f"there is no dataset {sorted(unknown)} for these dtypes")

    def __len__(self):
        return len(next(iter(self.datasets.values())))

    def __getitem__(self, i):
        sample = {name: dataset.read(i, dtype=self.dtypes.get(name)) for name, dataset in self.datasets.items()}
        return sample if self.transform is None else self.transform(sample)

    def __getitems__(self, numbers):
        batch = {name: dataset.read(numbers, dtype=self.dtypes.get(name)) for name, dataset in self.datasets.items()}
        samples = split(batch)
        return samples if self.transform is None else [self.transform(sample) for sample in samples]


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
    rows = max(1, PIECE // max(1, dataset.nbytes // max(1, len(dataset))))
    if dataset.chunks:
        # Whole chunks, so that none is decoded twice.
        rows = max(1, rows // dataset.chunks[0]) * dataset.chunks[0]
    for start in range(0, len(dataset), rows):
        yield from split(dataset[start : start + rows])
