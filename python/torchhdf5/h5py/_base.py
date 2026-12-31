"""What groups and datasets have in common."""

import posixpath
import warnings
from collections.abc import ItemsView, KeysView, ValuesView

import numpy as np

from .. import _native
from ._objects import ObjectInFile
from ._types import Kind, check_string_dtype, check_vlen_dtype, is_list, opaque_dtype, string_dtype


class Empty:
    """A dataset or an attribute that has a type, and no elements at all."""

    shape = None
    size = None

    def __init__(self, dtype):
        self._dtype = np.dtype(dtype)

    @property
    def dtype(self):
        return self._dtype

    def __eq__(self, other):
        return isinstance(other, Empty) and self.dtype == other.dtype

    __hash__ = None

    def __repr__(self):
        return f"Empty(dtype={self.dtype!r})"


class H5pyWarning(UserWarning):
    """All warnings of this module."""


class H5pyDeprecationWarning(H5pyWarning):
    """What a later version will not do any more."""


class HLObject:
    """A group, a dataset or a type with a name."""

    # The class of its identifiers.
    _low = ObjectInFile

    def __init__(self, bind):
        if not isinstance(bind, self._low) or bind._owner is None:
            raise ValueError(f"{bind!r} is no identifier of a {type(self).__name__}")
        self._native, self._home = bind._owner._native, bind._owner._home

    @classmethod
    def _of(cls, native, home):
        thing = cls.__new__(cls)
        thing._native, thing._home = native, home
        return thing

    @property
    def _it(self):
        """The object of torchhdf5, if the file is still open."""
        if not self._home.is_open:
            raise ValueError("Invalid location identifier (the file is closed)")
        return self._native

    @property
    def id(self):
        return self._low._of(self)

    # Some programs use it by this name.
    _id = id

    @property
    def name(self):
        return self._it.name

    @property
    def file(self):
        from ._files import File

        return File._of(self._it.file, self._home)

    @property
    def parent(self):
        if self.name is None:
            raise ValueError("Parent of an anonymous object is undefined")
        return self.file[posixpath.dirname(self.name)]

    @property
    def ref(self):
        from ._types import Reference

        return Reference(self._it.ref)

    @property
    def attrs(self):
        from ._attrs import AttributeManager

        return AttributeManager(self)

    @property
    def _place(self):
        """The number of the file and the address. A file that is open several times is still the same."""
        return self._home.number, self._native.ref.address

    def __bool__(self):
        return self._home.is_open

    def __eq__(self, other):
        if not isinstance(other, HLObject):
            return NotImplemented
        if not self._home.is_open or not other._home.is_open:
            return self is other
        return self._place == other._place

    def __hash__(self):
        return hash(self._place)

    def __getnewargs__(self):
        raise TypeError("h5py objects cannot be pickled")

    def __getstate__(self):
        raise TypeError("h5py objects cannot be pickled")


class KeysViewHDF5(KeysView):
    def __str__(self):
        return f"<KeysViewHDF5 {list(self)}>"

    def __reversed__(self):
        yield from reversed(self._mapping)

    __repr__ = __str__


class ValuesViewHDF5(ValuesView):
    def __contains__(self, value):
        return any(value == self._mapping.get(key) for key in self._mapping)

    def __iter__(self):
        for key in self._mapping:
            yield self._mapping.get(key)

    def __reversed__(self):
        for key in reversed(self._mapping):
            yield self._mapping.get(key)


class ItemsViewHDF5(ItemsView):
    def __contains__(self, item):
        key, value = item
        return key in self._mapping and self._mapping.get(key) == value

    def __iter__(self):
        for key in self._mapping:
            yield key, self._mapping.get(key)

    def __reversed__(self):
        for key in reversed(self._mapping):
            yield key, self._mapping.get(key)


def text_of(name):
    """The name of something, which can be bytes."""
    if isinstance(name, bytes):
        return name.decode("utf-8", "surrogateescape")
    if isinstance(name, str):
        return str(name)
    raise TypeError(f"A name should be string or bytes, not {type(name)}")


def _kind_of_all(data):
    """The one class of all things in lists of lists, or None."""
    if isinstance(data, np.ndarray):
        if data.dtype.kind == "O" and not check_string_dtype(data.dtype) and not check_vlen_dtype(data.dtype):
            classes = {type(value) for value in data.flat}
            return classes.pop() if len(classes) == 1 else None
        return None
    if isinstance(data, (list, tuple)):
        classes = {_kind_of_all(value) for value in data}
        return classes.pop() if len(classes) == 1 else None
    return type(data)


def guess_dtype(data):
    """The special type of something that has none, such as a text or a list of references."""
    from ._types import Reference, RegionReference, ref_dtype, regionref_dtype

    dtype = getattr(data, "dtype", None)
    if dtype is not None and (dtype.kind != "O" or dtype.metadata):
        return None
    known = {str: string_dtype(), bytes: string_dtype("ascii"), Reference: ref_dtype, RegionReference: regionref_dtype}
    return known.get(_kind_of_all(data))


def array_for(data, dtype=None):
    """Data for something new, as an array of this dtype, or of the one that fits."""
    data = _in_memory(data)
    # Whatever knows its type keeps it, and is converted later as HDF5 does it.
    is_wanted = dtype is not None and (not isinstance(data, np.ndarray) or dtype.kind in "OS")
    as_dtype = dtype if is_wanted else guess_dtype(data)
    if as_dtype is None:
        return np.asarray(data, order="C")
    if as_dtype.kind in "OS":
        return fill_objects(data, as_dtype)
    return np.asarray(data, dtype=as_dtype.base, order="C")


def check_opaque(dtype):
    return bool(np.dtype(dtype).metadata and np.dtype(dtype).metadata.get("h5py_opaque"))


def _in_memory(data):
    """An array for a tensor, wherever it is."""
    if hasattr(data, "detach"):
        return data.detach().cpu().numpy()
    return data


def fill_objects(data, dtype):
    """An array of texts, of lists or of references out of something."""
    if is_list(dtype):
        return array_of_lists(data, dtype, np.dtype(check_vlen_dtype(dtype)))
    data = _in_memory(data)
    if isinstance(data, np.ndarray) and data.dtype.kind == "O" and dtype.kind == "O":
        # This way it gets the metadata of the dtype.
        return np.asarray(data, order="C").view(dtype)
    if dtype.kind == "S":
        array = np.asarray(data)
        if array.dtype.kind in "UTO":
            texts = [text.encode() if isinstance(text, str) else text for text in array.reshape(-1).tolist()]
            array = np.array(texts, "S").reshape(array.shape)
        return array.astype(dtype, copy=False)
    if isinstance(data, np.ndarray) and data.dtype.kind in "SUT":
        return data.astype("O").astype(dtype, copy=False)
    return np.asarray(data, dtype=dtype, order="C")


def array_of_lists(data, dtype, base):
    """An array whose elements are arrays, for lists of any length."""
    is_inner = base.kind == "O" and not any(isinstance(one, (list, tuple, np.ndarray)) for one in np.ravel(data))
    if isinstance(data, np.ndarray) and data.dtype.kind == "O" and not is_inner:
        return data
    if isinstance(data, np.ndarray):
        # The last axis are the lists.
        if data.ndim > 1:
            array = np.empty(data.shape[:-1], dtype)
            array.reshape(-1)[:] = list(data.reshape(-1, data.shape[-1]))
            return array
        array = np.empty(1, dtype)
        array[0] = data
        return array.reshape(())
    if not len(data) or np.ndim(data[0]) == 0:
        array = np.empty((), dtype)
        array[()] = np.asarray(data, dtype=base)
        return array
    array = np.empty(len(data), dtype)
    for i, one in enumerate(data):
        array[i] = np.asarray(one, dtype=base)
    return array


def type_for(dtype):
    """What somebody wants as the type of something new: the type with a name in a file, or None, its kind, or None if it has
    to come from the dtype, and the dtype.
    """
    if isinstance(dtype, Kind):
        return None, dtype, dtype.dtype
    low = dtype.id if isinstance(dtype, HLObject) else dtype
    message = getattr(low, "_message", None)
    if message is None:
        return None, None, dtype
    kind = Kind.of_message(bytes(message))
    named = None if low._owner is None else low._owner._it
    return named if isinstance(named, _native.Datatype) else None, kind, kind.dtype


def kind_and_array(data, dtype):
    """The kind of something new, and the array with its elements, or None if there is no data."""
    if dtype is not None and not isinstance(dtype, Kind):
        dtype = np.dtype(dtype)
    if data is None:
        if dtype is None:
            text = "Creating a dataset without passing data or dtype is deprecated. Pass an explicit dtype"
            warnings.warn(text, H5pyDeprecationWarning, stacklevel=4)
        return Kind.of(np.dtype("f4") if dtype is None else dtype), None
    array = array_for(data, dtype)
    if dtype is None:
        if array.dtype.kind in "Mm" and not check_opaque(array.dtype):
            raise TypeError(f"No conversion path for dtype: {array.dtype!r}")
        return Kind.of(array.dtype), array
    return Kind.of(dtype), array


__all__ = ["Empty", "HLObject", "opaque_dtype"]
