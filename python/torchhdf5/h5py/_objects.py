"""What all identifiers of the low-level functions have in common."""

import os
from contextlib import contextmanager
from functools import wraps
from threading import RLock

# h5py does one thing at a time, and some programs take part in that. Nothing here has to wait for others.
phil = RLock()
if hasattr(os, "register_at_fork"):
    # In a new process, no lock may belong to a thread that is not there.
    os.register_at_fork(before=phil.acquire, after_in_parent=phil.release, after_in_child=phil.release)


def with_phil(work):
    @wraps(work)
    def locked(*args, **named):
        with phil:
            return work(*args, **named)

    return locked


class ObjectID:
    """Something of the HDF5 library that has a number there. Here, it leads to a group, a dataset, a type or an attribute,
    or it stands for itself.
    """

    # What belongs to it: something of the classes that most programs use.
    _owner = None

    def __init__(self, number=0):
        self._number = number

    @classmethod
    def _of(cls, owner):
        found = cls.__new__(cls)
        found._number, found._owner = None, owner
        return found

    @property
    def valid(self):
        return self._number is None and (self._owner is None or self._owner._home.is_open)

    def __bool__(self):
        return self.valid

    @property
    def id(self):
        if self._number is None:
            return self._owner._native.ref.address if self._owner is not None and self.valid else 0
        return self._number

    def __eq__(self, other):
        if not isinstance(other, ObjectID) or (self._owner is None) != (other._owner is None):
            return NotImplemented
        return self.id == other.id if self._owner is None else self._owner == other._owner

    def __hash__(self):
        if self._owner is None:
            raise TypeError("this identifier does not lead to anything in a file")
        return hash(self._owner)

    def __copy__(self):
        found = type(self).__new__(type(self))
        vars(found).update(vars(self))
        return found

    def close(self):
        """Whatever this has kept open is closed with the file."""
        self._number = 0

    _close = close

    def __repr__(self):
        return f"<{type(self).__name__} {self.id}>"


class ObjectInFile(ObjectID):
    """A group, a dataset or a type of a file."""

    @property
    def ref(self):
        return self._owner.ref

    @property
    def name(self):
        return None if self._owner.name is None else self._owner.name.encode("utf-8", "surrogateescape")

    @property
    def fileno(self):
        return self._owner._home.number


@contextmanager
def as_new(what, error=ValueError):
    """For something new: if its name is there already, this says so with the error that h5py has for it."""
    try:
        yield
    except ValueError as known:
        if "there is something at" not in str(known):
            raise
        raise error(f"Unable to {what} (name already exists)") from None


def owner_of(place):
    """The object behind an identifier, or the object itself."""
    return place._owner if isinstance(place, ObjectID) else place


def path_of(name):
    """A name as str. The low-level functions want bytes, and here both are fine."""
    return name.decode("utf-8", "surrogateescape") if isinstance(name, bytes) else name
