"""Filters as h5py names them, and the size of chunks that it chooses."""

import math
from collections.abc import Mapping

import numpy as np

from . import h5d, h5f, h5p, h5z

# torchhdf5 reads what is packed with szip, but it does not write it.
encode = ("gzip", "lzf", "shuffle", "fletcher32", "scaleoffset")
decode = ("gzip", "szip", "lzf", "shuffle", "fletcher32", "scaleoffset")
DEFAULT_GZIP, DEFAULT_SZIP = 4, ("nn", 8)
CHUNK_BASE, CHUNK_MIN, CHUNK_MAX = 16 * 1024, 8 * 1024, 1024 * 1024

_NAMES = {
    h5z.FILTER_DEFLATE: "gzip",
    h5z.FILTER_SZIP: "szip",
    h5z.FILTER_SHUFFLE: "shuffle",
    h5z.FILTER_FLETCHER32: "fletcher32",
    h5z.FILTER_LZF: "lzf",
    h5z.FILTER_SCALEOFFSET: "scaleoffset",
}


class FilterRefBase(Mapping):
    """A compression with its options, as an argument: `create_dataset(..., **filter)`."""

    filter_id = None
    filter_options = ()

    @property
    def _kwargs(self):
        return {"compression": self.filter_id, "compression_opts": self.filter_options}

    def __hash__(self):
        return hash((self.filter_id, self.filter_options))

    def __eq__(self, other):
        return isinstance(other, FilterRefBase) and hash(self) == hash(other)

    def __len__(self):
        return len(self._kwargs)

    def __iter__(self):
        return iter(self._kwargs)

    def __getitem__(self, name):
        return self._kwargs[name]


class Gzip(FilterRefBase):
    """The compression gzip with a level."""

    filter_id = 1

    def __init__(self, level=4):
        self.filter_options = (level,)


def guess_chunk(shape, maxshape, typesize):
    """The chunks that h5py takes if somebody only says that there should be some.

    Their size grows with that of the dataset, from 8 KB to 1 MB. Beginning with the whole dataset, one axis after the
    other is cut in half until a chunk is small enough.
    """
    shape = [length or 1024 for length in shape] or [1]
    chunks = np.array(shape, dtype="=f8")
    if not np.all(np.isfinite(chunks)):
        raise ValueError("Illegal value in chunk tuple")
    bytes_of_all = np.prod(chunks) * typesize
    target = min(max(CHUNK_BASE * 2 ** math.log10(bytes_of_all / 1024.0 / 1024.0), CHUNK_MIN), CHUNK_MAX)
    axis = 0
    while True:
        size = np.prod(chunks) * typesize
        if (size < target or abs(size - target) / target < 0.5) and size < CHUNK_MAX:
            break
        if np.prod(chunks) == 1:
            break
        chunks[axis % len(chunks)] = np.ceil(chunks[axis % len(chunks)] / 2.0)
        axis += 1
    return tuple(int(length) for length in chunks)


def get_filter_name(code):
    """The name that h5py has for a filter, or its number."""
    return _NAMES.get(code, str(code))


def get_filters(plist):
    """The options of each filter in the properties of a dataset, by its name."""
    found = {}
    for number, _, options, _ in map(plist.get_filter, range(plist.get_nfilters())):
        if number == h5z.FILTER_DEFLATE:
            options = options[0]
        elif number == h5z.FILTER_SZIP:
            options = "ec" if options[0] & h5z.SZIP_EC_OPTION_MASK else "nn", options[1]
        elif number == h5z.FILTER_LZF or not options:
            options = None
        found[get_filter_name(number)] = options
    return found


__all__ = ["FilterRefBase", "Gzip", "get_filter_name", "get_filters", "guess_chunk", "h5d", "h5f", "h5p"]
