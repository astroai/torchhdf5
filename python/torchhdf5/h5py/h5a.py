"""The low-level functions about attributes."""

from collections import namedtuple

import numpy as np

from .._native import _named_type, _Raw
from . import h5s, h5t
from ._objects import ObjectID, owner_of, path_of
from .h5d import _as_type

AttrInfo = namedtuple("AttrInfo", ["corder_valid", "corder", "cset", "data_size"])


class AttrID(ObjectID):
    """An attribute."""

    def __init__(self, manager, name):
        super().__init__(None)
        self._manager, self._name = manager, name
        self._kind, array = manager._load(name)
        self.shape = None if array is None else array.shape[: array.ndim - len(self._kind.axes)]

    @property
    def valid(self):
        return self._number is None and bool(self._manager._parent)

    @property
    def id(self):
        return 0

    def __eq__(self, other):
        return isinstance(other, AttrID) and (self._manager._parent, self._name) == (
            other._manager._parent,
            other._name,
        )

    def __hash__(self):
        return hash((self._manager._parent, self._name))

    @property
    def name(self):
        return self._name.encode("utf-8", "surrogateescape")

    def get_name(self):
        return self.name

    @property
    def dtype(self):
        return self._kind.dtype

    def get_type(self):
        manager = self._manager
        return h5t.type_in(manager._parent._home, manager._message(self._name), _named_type(manager._it, self._name))

    def get_space(self):
        return h5s.SpaceID(self.shape)

    def get_storage_size(self):
        return 0 if self.shape is None else self._kind.size * int(np.prod(self.shape))

    def read(self, arr, mtype=None):
        """Puts its value into an array."""
        if not arr.flags.c_contiguous or not arr.flags.writeable:
            raise TypeError("Array must be C-contiguous and writable")
        _, value = self._manager._load(self._name)
        _as_type(arr, mtype)[...] = value.reshape(-1)

    def write(self, arr, mtype=None):
        """Gives it another value."""
        arr = np.asarray(arr, order="C")
        if mtype is not None and mtype == self.get_type() and not self._kind.has_heap:
            raw = _as_type(arr, mtype).view(np.uint8).reshape(-1)
            message = self._manager._message(self._name)
            self._manager._it.create(
                self._name, _Raw(raw, self._kind.size, self.shape), dtype=message, shape=self.shape
            )
        else:
            self._manager.modify(self._name, arr)


def _manager(loc, obj_name=b"."):
    owner = owner_of(loc)
    return (owner if obj_name in (b".", ".") else owner[path_of(obj_name)]).attrs


def _name_at(manager, index):
    names = list(manager)
    if not -len(names) <= index < len(names):
        raise ValueError(f"there is no attribute {index}")
    return names[index]


def create(loc, name, tid, space, *, obj_name=b".", lapl=None):
    """Makes an attribute with a type and a space. It has zeros until somebody writes to it."""
    manager, name = _manager(loc, obj_name), path_of(name)
    if name in manager:
        raise OSError("Unable to synchronously create attribute (attribute already exists)")
    message, shape = tid.encode(), space.shape
    raw = None if shape is None else np.zeros(int(np.prod(shape)) * tid._kind.size, np.uint8)
    if shape is None:
        manager._it.create(name, None, dtype=message)
    else:
        manager._it.create(name, _Raw(raw, tid._kind.size, shape), dtype=message, shape=shape)
    return AttrID(manager, name)


def open(loc, name=None, index=-1, *, obj_name=b".", index_type=0, order=0, lapl=None):
    """An attribute, by its name or its number."""
    if (name is None) == (index < 0):
        raise TypeError("Exactly one of name or idx must be specified")
    manager = _manager(loc, obj_name)
    return AttrID(manager, _name_at(manager, index) if name is None else path_of(name))


def exists(loc, name, *, obj_name=b".", lapl=None):
    return path_of(name) in _manager(loc, obj_name)


def rename(loc, name, new_name, *, obj_name=b".", lapl=None):
    manager = _manager(loc, obj_name)
    if path_of(new_name) in manager:
        raise RuntimeError("Can't synchronously rename attribute (attribute with new name already exists)")
    old = AttrID(manager, path_of(name))
    value = manager.get(path_of(name))
    manager.create(path_of(new_name), value, shape=old.shape, dtype=old.dtype)
    del manager[path_of(name)]


def delete(loc, name=None, index=-1, *, obj_name=b".", index_type=0, order=0, lapl=None):
    if (name is None) == (index < 0):
        raise TypeError("Exactly one of name or index must be specified")
    manager = _manager(loc, obj_name)
    del manager[_name_at(manager, index) if name is None else path_of(name)]


def get_num_attrs(loc):
    return len(_manager(loc))


def get_info(loc, name=None, index=-1, *, obj_name=b".", lapl=None, index_type=0, order=0):
    from .._native import _have_order

    manager = _manager(loc, obj_name) if not isinstance(loc, AttrID) else loc._manager
    name = path_of(name) if name is not None else loc._name if isinstance(loc, AttrID) else _name_at(manager, index)
    has_order = _have_order(manager._it)
    cset = h5t.CSET_ASCII if name.isascii() else h5t.CSET_UTF8
    place = list(manager).index(name) if has_order else 0
    return AttrInfo(has_order, place, cset, AttrID(manager, name).get_storage_size())


def iterate(loc, func, index=0, *, index_type=0, order=0, corder=False, info=False):
    """Calls a function with the name of each attribute, until it gives something else than None."""
    if index < 0:
        raise ValueError("Starting index must be a non-negative integer.")
    for name in list(_manager(loc))[index:]:
        answer = func(name.encode("utf-8", "surrogateescape"), *([get_info(loc, name)] if info else []))
        if answer is not None:
            return answer
    return None
