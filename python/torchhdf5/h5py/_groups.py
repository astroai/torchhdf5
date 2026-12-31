"""Groups, and the names in them."""

import os
import uuid
from collections.abc import MutableMapping
from contextlib import contextmanager

import numpy as np

from .. import _native
from ._base import HLObject, ItemsViewHDF5, KeysViewHDF5, ValuesViewHDF5, text_of
from ._dataset import Dataset
from ._new import FOLDERS, TUNING, create
from ._objects import as_new
from ._types import Kind, Reference
from .h5g import GroupID
from .h5t import TypeID, typewrap


class HardLink:
    """The name of an object of the same file."""


class SoftLink:
    """A name that leads to another path of the same file."""

    def __init__(self, path):
        self._path = str(path)

    @property
    def path(self):
        return self._path

    def __repr__(self):
        return f'<SoftLink to "{self.path}">'


class ExternalLink:
    """A name that leads to a path in another file."""

    def __init__(self, filename, path):
        self._filename, self._path = os.fsdecode(filename), path

    @property
    def path(self):
        return self._path

    @property
    def filename(self):
        return self._filename

    def __repr__(self):
        return f'<ExternalLink to "{self.path}" in file "{self.filename}"'


class _Nowhere:
    """The file of what is in no file."""

    is_open = True


_NOWHERE = _Nowhere()


class Datatype(HLObject):
    """A type with a name of its own in the file."""

    _low = TypeID

    def __init__(self, bind):
        if isinstance(bind, TypeID) and bind._owner is None:
            # It is not in a file.
            self._native, self._home = bind, _NOWHERE
        else:
            super().__init__(bind)

    @property
    def id(self):
        return self._it if self._home is _NOWHERE else typewrap(self._it._message, self)

    @property
    def dtype(self):
        return Kind.of_message(bytes(self._it._message)).dtype

    def __eq__(self, other):
        """Two of them are the same if their elements are."""
        return self._it._message == other._it._message if isinstance(other, Datatype) else NotImplemented

    def __hash__(self):
        return hash(self._it._message)

    def __repr__(self):
        if not self:
            return "<Closed HDF5 named type>"
        name = "(anonymous)" if self.name is None else f'"{self.name.rsplit("/", 1)[-1]}"'
        return f"<HDF5 named type {name} (dtype {self.dtype.str})>"


def wrap(native, home):
    """The class of h5py for something of torchhdf5."""
    if isinstance(native, _native.Dataset):
        return Dataset._of(native, home)
    return (Datatype if isinstance(native, _native.Datatype) else Group)._of(native, home)


class Group(HLObject):
    """A group. It is used like a dict, and a path with slashes leads through groups."""

    _low = GroupID

    # --- like a dict ---

    def __getitem__(self, name):
        if isinstance(name, Reference):
            if not name:
                raise ValueError("Invalid HDF5 object reference")
            return wrap(name._native.open(), self._home)
        native, name = self._it, text_of(name)
        try:
            found = native[name]
        except KeyError:
            raise KeyError(f"Unable to synchronously open object (object {name!r} doesn't exist)") from None
        except FileNotFoundError as error:
            raise KeyError(f"Unable to synchronously open object (unable to open external file: {error})") from None
        except NotImplementedError as error:
            raise KeyError(f"Unable to synchronously open object ({error})") from None
        place = _native._elsewhere(found)
        return wrap(found, self._home) if place is None else self._beyond(name, place)

    def _beyond(self, name, place, mode=None, **options):
        """An object of another file, to which a link leads that is somewhere in this path."""
        filename, address = os.fspath(place[0]), place[1]
        home = self._home.beside(filename, mode, **options)
        found = wrap(_native._reference(home.native, address).open(), home)
        way = _path_beyond(self._it, name)
        # The name is that in the other file.
        named = home.native.get(way) if way is not None else None
        return found if named is None or named.ref != found._native.ref else wrap(named, home)

    def get(
        self, name, default=None, getclass=False, getlink=False, *, elink_mode=None, elink_swmr=None, elink_locking=None
    ):
        """What has this name, or `default`. With `getclass` its class, and with `getlink` how the name leads there.

        `elink_mode` is the mode for the file of a link that leads to another one.
        """
        if getlink:
            try:
                link = self._it.get(text_of(name), getlink=True)
            except NotImplementedError:
                raise TypeError("Unknown link type") from None
            if link is None:
                return default
            if isinstance(link, _native.SoftLink):
                return SoftLink if getclass else SoftLink(link.path)
            if isinstance(link, _native.ExternalLink):
                return ExternalLink if getclass else ExternalLink(link.filename, link.path)
            return HardLink if getclass else HardLink()
        if elink_mode not in (None, "r", "r+"):
            raise ValueError(f"elink_mode must be 'r' or 'r+', not {elink_mode!r}")
        if elink_mode == "r+" and self._it.file.mode == "r":
            raise ValueError("a file that is open to read cannot open another one to write")
        options = {"swmr": elink_swmr, "locking": elink_locking}
        if elink_mode is not None or any(option is not None for option in options.values()):
            found = self._it.get(text_of(name))
            place = found and _native._elsewhere(found)
            if place:
                thing = self._beyond(text_of(name), place, elink_mode, **options)
                return type(thing) if getclass else thing
        try:
            thing = self[name]
        except KeyError:
            return default
        return type(thing) if getclass else thing

    def __setitem__(self, name, obj):
        name = text_of(name)
        if isinstance(obj, HLObject):
            with as_new("create link", OSError):
                self._it[name] = obj._it
        elif isinstance(obj, SoftLink):
            with as_new("synchronously create soft link", OSError):
                self._it[name] = _native.SoftLink(obj.path)
        elif isinstance(obj, ExternalLink):
            with as_new("create external link", RuntimeError):
                self._it[name] = _native.ExternalLink(obj.filename, obj.path)
        elif isinstance(obj, np.dtype):
            with as_new("commit datatype synchronously", KeyError):
                _native._name_type(self._it, name, Kind.of(obj).message())
        elif name in self:
            raise OSError("Unable to create link (name already exists)")
        else:
            self.create_dataset(name, data=obj)

    def __delitem__(self, name):
        name, native = text_of(name), self._it
        if native.file.mode == "r":
            raise KeyError("Couldn't delete link (no write intent on file)")
        try:
            del native[name]
        except KeyError:
            raise KeyError(f"Couldn't delete link (name doesn't exist: {name!r})") from None

    def __contains__(self, name):
        if not self:
            return False
        if isinstance(name, Reference):
            return bool(name)
        native, name = self._it, text_of(name)
        try:
            # A link that leads nowhere is there too.
            return native.get(name, getlink=True) is not None or name in native
        except FileNotFoundError:
            return False
        except NotImplementedError:
            # A link of another kind.
            return True

    def __len__(self):
        return len(self._it)

    def __iter__(self):
        yield from self._it.keys()

    def __reversed__(self):
        yield from reversed(self._it.keys())

    def keys(self):
        return KeysViewHDF5(self)

    def values(self):
        return ValuesViewHDF5(self)

    def items(self):
        return ItemsViewHDF5(self)

    # Groups are no real mappings, but they have the same functions.
    pop = MutableMapping.pop
    _MutableMapping__marker = MutableMapping._MutableMapping__marker
    popitem = MutableMapping.popitem
    clear = MutableMapping.clear
    update = MutableMapping.update
    setdefault = MutableMapping.setdefault

    def _ipython_key_completions_(self):
        return sorted(self.keys())

    # --- new things ---

    def _new(self, name, make):
        """Makes something with a name, or without one if there is none."""
        if name is not None:
            make(name := text_of(name))
            return self[name]
        hidden = f"/torchhdf5-{uuid.uuid4()}"
        make(hidden)
        return wrap(_native._forget_name(self._it, hidden), self._home)

    def create_group(self, name, track_order=None, *, track_times=False):
        """Makes a group. Without a name, it has none until it gets one."""
        if track_times not in (None, True, False):
            raise TypeError("track_times must be either True or False")
        track_order = bool(self._home.config.track_order if track_order is None else track_order)
        with as_new("synchronously create group"):
            return self._new(name, lambda name: self._it.create_group(name, track_order=track_order))

    def require_group(self, name):
        """The group with this name, which is made if it is not there."""
        if name not in self:
            return self.create_group(name)
        group = self[name]
        if not isinstance(group, Group):
            raise TypeError(f"Incompatible object ({type(group).__name__}) already exists")
        return group

    def create_dataset(self, name, shape=None, dtype=None, data=None, **kwds):
        """Makes a dataset, from `data` or with a `shape` and a `dtype`. Without a name, it has none until it gets one."""
        plist = kwds.pop("dcpl", None)
        if plist is not None:
            # Whatever is said by name counts more.
            kwds = {**plist._options(), **kwds}
        return self._new_dataset(name, shape, dtype, kwds, data)

    def _new_dataset(self, name, shape, dtype, options, data=None):
        config = self._home.config
        if options.get("dapl") is not None:
            own = options["dapl"]._values
            options = {**{name: own[name] for name in FOLDERS if own.get(name)}, **options}
        with as_new("synchronously create dataset"):
            found = self._new(name, lambda name: create(self._it, name, shape, dtype, data, dict(options), config))
        _open_with(found, options)
        return found

    def create_dataset_like(self, name, other, **kwupdate):
        """Makes a dataset with the shape, the type and the filters of another one, and without its elements."""
        same = ("shape", "dtype", "chunks", "compression", "compression_opts", "scaleoffset", "shuffle", "fletcher32")
        for key in (*same, "fillvalue"):
            kwupdate.setdefault(key, getattr(other, key))
        plist = other.id.get_create_plist()
        kwupdate.setdefault("track_times", plist.get_obj_track_times())
        kwupdate.setdefault("track_order", plist.get_attr_creation_order() > 0)
        if other.maxshape != other.shape:
            kwupdate.setdefault("maxshape", other.maxshape)
        return self.create_dataset(name, **kwupdate)

    def require_dataset(self, name, shape, dtype, exact=False, **kwds):
        """The dataset with this name, which is made if it is not there."""
        if name not in self:
            return self.create_dataset(name, shape, dtype, **kwds)
        shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
        dataset = self[name]
        if not isinstance(dataset, Dataset):
            raise TypeError(f"Incompatible object ({type(dataset).__name__}) already exists")
        if shape != dataset.shape:
            if "maxshape" not in kwds:
                raise TypeError(f"Shapes do not match (existing {dataset.shape} vs new {shape})")
            if dataset.maxshape != kwds["maxshape"]:
                raise TypeError(f"Max shapes do not match (existing {dataset.maxshape} vs new {kwds['maxshape']})")
        dtype = np.dtype(dtype)
        if exact:
            if dtype != dataset.dtype:
                raise TypeError(f"Datatypes do not exactly match (existing {dataset.dtype} vs new {dtype})")
        elif not np.can_cast(dtype, dataset.dtype):
            raise TypeError(f"Datatypes cannot be safely cast (existing {dataset.dtype} vs new {dtype})")
        _open_with(dataset, kwds)
        return dataset

    def create_virtual_dataset(self, name, layout, fillvalue=None):
        """Makes a dataset whose elements are in others, as a `VirtualLayout` says."""
        with as_new("synchronously create dataset"):
            return self._new(name, lambda name: self._it.create_virtual_dataset(name, layout._native, fillvalue, False))

    @contextmanager
    def build_virtual_dataset(self, name, shape, dtype, maxshape=None, fillvalue=None):
        """The same for a `with` block, which gives the layout."""
        from ._virtual import VirtualLayout

        layout = VirtualLayout(shape, dtype, maxshape, self.file.filename)
        yield layout
        self.create_virtual_dataset(name, layout, fillvalue)

    # --- what is there ---

    def copy(
        self,
        source,
        dest,
        name=None,
        shallow=False,
        expand_soft=False,
        expand_external=False,
        expand_refs=False,
        without_attrs=False,
    ):
        """Copies a dataset or a group with everything in it. Both sides can be in another file."""
        path = source.name if isinstance(source, HLObject) else text_of(source)
        source = source._it if isinstance(source, HLObject) else path
        if isinstance(dest, Group):
            dest = dest._it
            if name is None:
                if path is None:
                    raise ValueError("a copy of something without a name needs one")
                name = path.rstrip("/").rsplit("/", 1)[-1]
        else:
            dest = text_of(dest)
        flags = {"shallow": shallow, "expand_soft": expand_soft, "expand_external": expand_external}
        try:
            with as_new("synchronously copy object", RuntimeError):
                self._it.copy(source, dest, name, **flags, expand_refs=expand_refs, without_attrs=without_attrs)
        except KeyError as error:
            raise RuntimeError(f"Unable to synchronously copy object (object {error} doesn't exist)") from None

    def move(self, source, dest):
        """Gives something another name."""
        source, dest = text_of(source), text_of(dest)
        if source != dest:
            try:
                with as_new("move link"):
                    self._it.move(source, dest)
            except KeyError:
                raise ValueError("Unable to move link (name doesn't exist)") from None

    def visit(self, func):
        """Calls a function with the path of everything below this group, until it gives something else than None."""
        return self._it.visit(func)

    def visititems(self, func):
        """The same for a function that also gets the object."""
        return self._it.visititems(lambda name, native: func(name, wrap(native, self._home)))

    def visit_links(self, func):
        """The same for all names, also those that lead elsewhere."""
        return self.visititems_links(lambda name, _: func(name))

    def visititems_links(self, func):
        """The same for a function that also gets the link."""

        def walk(group, before):
            for name in sorted(group._it.keys(), key=str.encode):
                path, link = before + name, group.get(name, getlink=True)
                answer = func(path, link)
                if answer is not None:
                    return answer
                if isinstance(link, HardLink):
                    thing = group[name]
                    if isinstance(thing, Group) and thing not in seen:
                        seen.add(thing)
                        answer = walk(thing, f"{path}/")
                        if answer is not None:
                            return answer
            return None

        seen = {self}
        return walk(self, "")

    def __repr__(self):
        if not self:
            return "<Closed HDF5 group>"
        name = "(anonymous)" if self.name is None else f'"{self.name}"'
        return f"<HDF5 group {name} ({len(self)} members)>"


MutableMapping.register(Group)


def _path_beyond(group, path):
    """The path in the other file, for one that goes through a link to it."""
    parts = path.split("/")
    for end in range(1, len(parts) + 1):
        name = "/".join(parts[:end])
        link = group.get(name, getlink=True) if name.strip("/.") else None
        rest = "/".join(parts[end:])
        if isinstance(link, _native.ExternalLink):
            return f"/{link.path.strip('/')}/{rest}".rstrip("/") or "/"
        if isinstance(link, _native.SoftLink):
            start = "" if link.path.startswith("/") else "/".join(parts[: end - 1]) + "/"
            return _path_beyond(group, f"{start}{link.path}/{rest}".rstrip("/"))
    return None


def _open_with(dataset, options):
    """Takes what somebody says about how a dataset is opened."""
    dataset._tuning = {name: value for name, value in options.items() if name in TUNING}
    folders = [os.fsdecode(options.get(name) or "") for name in ("efile_prefix", "virtual_prefix")]
    if any(folders):
        dataset._native = _native._look_in(dataset._it, *(folder or None for folder in folders))
