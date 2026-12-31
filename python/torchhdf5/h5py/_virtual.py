"""Virtual datasets, whose elements are in others."""

import os

import numpy as np

from .. import _native
from ._dataset import Dataset, _plain_index
from ._types import Kind
from .h5s import UNLIMITED, create_simple, pairs


class VirtualSource:
    """The elements of a dataset, or some of them, for a part of a virtual dataset."""

    def __init__(self, path_or_dataset, name=None, shape=None, dtype=None, maxshape=None):
        self._chosen = None
        if isinstance(path_or_dataset, Dataset):
            given = {"name": name, "shape": shape, "dtype": dtype, "maxshape": maxshape}
            given = {name: value for name, value in given.items() if value is not None}
            if given:
                raise TypeError(
                    "If a Dataset is passed as the first argument then no other arguments may be passed. "
                    f"You passed {given}"
                )
            self.dtype = path_or_dataset.dtype
            self._native = _native.VirtualSource(path_or_dataset._it)
            return
        if name is None:
            raise TypeError("The name parameter is required when specifying a source by path")
        if shape is None:
            raise TypeError("The shape parameter is required when specifying a source by path")
        self.dtype = dtype
        message = None if dtype is None else Kind.of(dtype).message()
        self._native = _native.VirtualSource(path_or_dataset, name, _axes(shape), message, _axes(maxshape))

    @property
    def shape(self):
        return self._native.shape

    @property
    def maxshape(self):
        return tuple(self._native.maxshape)

    @property
    def path(self):
        return self._native.path

    @property
    def name(self):
        return self._native.name

    def __getitem__(self, key):
        if self._chosen is not None:
            raise RuntimeError("VirtualSource objects can only be sliced once.")
        part = type(self).__new__(type(self))
        part.dtype, part._native, part._chosen = self.dtype, self._native[key], (self, key)
        return part


class VirtualLayout:
    """What is where in a virtual dataset."""

    def __init__(self, shape, dtype, maxshape=None, filename=None):
        self.dtype = np.dtype(dtype)
        self._filename = None if filename is None else os.fsdecode(filename)
        message = Kind.of(self.dtype).message()
        self._native = _native.VirtualLayout(_axes(shape), message, _axes(maxshape), self._filename)

    @property
    def shape(self):
        return self._native.shape

    @property
    def maxshape(self):
        return self._native.maxshape

    def __setitem__(self, key, source):
        if isinstance(source, Dataset):
            source = VirtualSource(source)
        try:
            self._native[key] = source._native
        except ValueError as error:
            whole, chosen = source._chosen or (source, ...)
            if UNLIMITED in (_ends(key) + _ends(chosen)):
                raise ValueError(f"the two sides have a different number of elements: {error}") from None
            # Elements go to a place of another shape in their order.
            for here, there in pairs(_space(self.shape, key), _space(whole.shape, chosen)):
                self._native[here] = whole._native[there]


def _ends(key):
    return [side.stop for side in (key if isinstance(key, tuple) else (key,)) if isinstance(side, slice)]


def _space(shape, key):
    """The elements that an index selects."""
    space = create_simple(shape)
    sides = list(_plain_index(key if isinstance(key, tuple) else (key,), shape))
    gap = next((i for i, side in enumerate(sides) if side is Ellipsis), len(sides))
    sides[gap : gap + 1] = [slice(None)] * (len(shape) - len(sides) + (gap < len(sides)))
    space._chosen = [np.arange(length)[side].reshape(-1) for side, length in zip(sides, shape)]
    return space


def _axes(shape):
    return (int(shape),) if isinstance(shape, (int, np.integer)) else shape
