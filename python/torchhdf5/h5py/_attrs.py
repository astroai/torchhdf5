"""Attributes, as h5py has them."""

from collections.abc import MutableMapping

import numpy as np

from .._native import _attribute, _have_order
from ._base import (
    Empty,
    HLObject,
    ItemsViewHDF5,
    KeysViewHDF5,
    ValuesViewHDF5,
    array_for,
    kind_and_array,
    text_of,
    type_for,
)
from ._types import Heaps, Kind, LongText, convert, raw_of


class AttributeManager(MutableMapping):
    """The attributes of an object. It is used like a dict."""

    def __init__(self, parent):
        self._parent = parent

    @property
    def _it(self):
        return self._parent._it.attrs

    @property
    def _id(self):
        return self._parent.id

    def _load(self, name):
        """The kind of an attribute, and its value as an array, or None if it has none."""
        found = _attribute(self._it, text_of(name))
        if found is None:
            raise KeyError(f"Unable to synchronously open attribute (can't locate attribute: {text_of(name)!r})")
        message, shape, raw, heaps = found
        kind = Kind.of_message(message)
        if shape is None:
            return kind, None
        array = kind.decode(raw, Heaps(heaps, self._parent._it.file))
        return kind, array.reshape((*shape, *kind.axes))

    def __getitem__(self, name):
        kind, array = self._load(name)
        if array is None:
            return Empty(kind.dtype)
        if isinstance(kind, LongText):
            texts = [text.decode("utf-8", "surrogateescape") for text in array.reshape(-1)]
            if array.ndim == 0:
                return texts[0]
            array = np.empty(array.shape, kind.dtype)
            array.reshape(-1)[:] = texts
            return array
        return array[()] if array.ndim == 0 else array

    def get_id(self, name):
        from .h5a import AttrID

        return AttrID(self, text_of(name))

    def _message(self, name):
        """The message about the type of an attribute."""
        return _attribute(self._it, name)[0]

    def __setitem__(self, name, value):
        self.create(name, data=value)

    def __delitem__(self, name):
        try:
            del self._it[text_of(name)]
        except KeyError:
            raise KeyError(f"Unable to delete attribute (can't locate attribute: {text_of(name)!r})") from None

    def create(self, name, data, shape=None, dtype=None):
        """Gives a value to an attribute, which takes the place of an old one."""
        name = text_of(name)
        if dtype is not None and not isinstance(dtype, HLObject):
            dtype = np.dtype(dtype)  # as h5py does, which takes nothing but a `Datatype` as it is
        named, exact, dtype = type_for(dtype)
        if isinstance(data, Empty):
            kind = exact or Kind.of(data.dtype if dtype is None else dtype)
            self._it.create(name, None, dtype=named or kind.message())
            return
        kind, array = kind_and_array(data, dtype)
        kind = exact or kind
        own = kind.axes
        if shape is None:
            shape = array.shape[: array.ndim - len(own)]
            if own and array.shape[array.ndim - len(own) :] != own:
                if array.shape != () and array.size != int(np.prod(own)):
                    raise ValueError(f"Array dtype shape {own} is incompatible with data shape {array.shape}")
                shape = ()
        shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
        if int(np.prod(shape + own)) != array.size:
            raise ValueError("Shape of new attribute conflicts with shape of data")
        array = _fit(kind, array).reshape(shape + own)
        self._it.create(name, raw_of(kind, array, self._parent._it.file), dtype=named or kind.message(), shape=shape)

    def modify(self, name, value):
        """Changes the value of an attribute, which keeps its type and its shape."""
        name = text_of(name)
        if name not in self:
            self[name] = value
            return
        kind, old = self._load(name)
        if old is None:
            raise OSError("Empty attributes can't be modified")
        array = array_for(value, None if isinstance(value, np.ndarray) else kind.dtype)
        shape = old.shape
        if array.shape != shape and not (array.size == 1 and int(np.prod(shape)) == 1):
            raise TypeError(f"Shape of data is incompatible with existing attribute: {array.shape} and {shape}")
        array = _fit(kind, array).reshape(shape)
        shape = shape[: len(shape) - len(kind.axes)]
        self._it.create(name, raw_of(kind, array, self._parent._it.file), dtype=kind.message(), shape=shape)

    def __len__(self):
        return len(self._it)

    def _names(self):
        """In the order in which they were made, if the object knows that, and otherwise by name."""
        names = self._it.keys()
        return (
            names if _have_order(self._it) else sorted(names, key=lambda name: name.encode("utf-8", "surrogateescape"))
        )

    def __iter__(self):
        yield from self._names()

    def __reversed__(self):
        yield from reversed(self._names())

    def _ipython_key_completions_(self):
        return sorted(self._names())

    def __contains__(self, name):
        return text_of(name) in self._it

    def keys(self):
        return KeysViewHDF5(self)

    def values(self):
        return ValuesViewHDF5(self)

    def items(self):
        return ItemsViewHDF5(self)

    def __bool__(self):
        return bool(self._parent) and len(self) > 0

    def __repr__(self):
        if not self._parent:
            return "<Attributes of closed HDF5 object>"
        return f"<Attributes of HDF5 object at {id(self._parent._native)}>"


def _fit(kind, array):
    """The elements with the type that they get in the file."""
    return convert(array, kind.dtype) if kind.is_plain else array
