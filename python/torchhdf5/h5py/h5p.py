"""The low-level lists of settings, for something new or for how something is opened.

Many of them say how the HDF5 library works: what it keeps in memory, or where it puts something. They are kept and given
back here, and change nothing.
"""

import os
import struct

import numpy as np

from .._native import _describe, _fill_of, _have_order
from . import h5d, h5s, h5t, h5z
from ._dataset import VDSmap
from ._objects import ObjectID, path_of
from .h5fd import CORE, FAMILY, MULTI, SEC2, STDIO

CRT_ORDER_TRACKED, CRT_ORDER_INDEXED = 1, 2
DEFAULT = 0

# The kinds of messages of a file about the fill value and about the filters.
FILL, FILTERS = 0x05, 0x0B


class PropID(ObjectID):
    """A list of settings, or a class of them."""


class PropClassID(PropID):
    """A class of settings, as an argument of `create`."""

    def __init__(self, name):
        super().__init__(None)
        self._name = name

    def __repr__(self):
        return f"<{self._name}>"

    __eq__, __hash__ = object.__eq__, object.__hash__


NAMES = (
    "OBJECT_CREATE",
    "FILE_CREATE",
    "FILE_ACCESS",
    "DATASET_CREATE",
    "DATASET_ACCESS",
    "DATASET_XFER",
    "LINK_CREATE",
)
NAMES += (
    "LINK_ACCESS",
    "GROUP_CREATE",
    "OBJECT_COPY",
    "DATATYPE_CREATE",
    "ATTRIBUTE_CREATE",
    "ATTRIBUTE_ACCESS",
    "ROOT",
)
for _name in NAMES:
    globals()[_name] = PropClassID(_name)


class PropInstanceID(PropID):
    """Settings. For each there is a function with `set_` in front of its name, and one with `get_`."""

    # What they are if nobody sets them.
    _usual = {}

    def __init__(self):
        super().__init__(None)
        self._values = {}

    def copy(self):
        found = type(self)()
        found._values = dict(self._values)
        return found

    def get_class(self):
        return next(kind for kind, made in CLASSES.items() if made is type(self))

    def equal(self, other):
        return type(self) is type(other) and {**self._usual, **self._values} == {**other._usual, **other._values}

    def __eq__(self, other):
        return self.equal(other) if isinstance(other, PropInstanceID) else NotImplemented

    __hash__ = None

    def __getattr__(self, name):
        kind, setting = name[:4], name[4:]
        if kind not in ("set_", "get_") or setting not in type(self)._usual:
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        if kind == "get_":
            return lambda *_: self._values.get(setting, self._usual[setting])

        def put(*values):
            self._values[setting] = values[0] if len(values) == 1 else values

        return put


class PropCreateID(PropInstanceID):
    pass


class PropOCID(PropCreateID):
    """Settings for a new object."""

    _usual = {"attr_phase_change": (8, 6), "attr_creation_order": 0, "obj_track_times": True}

    def set_attr_phase_change(self, max_compact=8, min_dense=6):
        if not 0 <= max_compact < 65536 or min_dense > max_compact:
            raise ValueError(
                "Invalid arguments to routine (max compact value must be < 65536, and at least the other one)"
            )
        self._values["attr_phase_change"] = max_compact, min_dense


class PropGCID(PropOCID):
    """Settings for a new group."""

    _usual = PropOCID._usual | {
        "link_creation_order": 0,
        "link_phase_change": (8, 6),
        "local_heap_size_hint": 0,
        "est_link_info": (4, 8),
    }


class PropFCID(PropOCID):
    """Settings for a new file."""

    _usual = PropOCID._usual | {
        "link_creation_order": 0,
        "userblock": 0,
        "sizes": (8, 8),
        "sym_k": (16, 4),
        "istore_k": 32,
        "file_space_strategy": (0, False, 1),
        "file_space_page_size": 4096,
        "version": (0, 0, 0, 0),
    }


class PropTCID(PropOCID):
    """Settings for a type that gets a name."""


class PropFAID(PropInstanceID):
    """Settings for how a file is opened."""

    _usual = {
        "alignment": (1, 1),
        "cache": (0, 8191, 1 << 23, 0.75),
        "driver": SEC2,
        "elink_acc_flags": 0,
        "evict_on_close": False,
        "fclose_degree": 0,
        "file_locking": (True, True),
        "libver_bounds": (1, 5),
        "mdc_config": None,
        "meta_block_size": 2048,
        "page_buffer_size": (0, 0, 0),
        "sieve_buf_size": 1 << 16,
    }

    def set_fapl_sec2(self):
        self._values["driver"] = SEC2

    def set_fapl_stdio(self):
        self._values["driver"] = STDIO

    def set_fapl_core(self, block_size=1 << 16, backing_store=1):
        self._values |= {"driver": CORE, "fapl_core": (block_size, bool(backing_store))}

    def get_fapl_core(self):
        return self._values["fapl_core"]

    def set_fapl_family(self, memb_size=2**31 - 1, memb_fapl=None):
        """The file is in parts of so many bytes."""
        self._values |= {"driver": FAMILY, "fapl_family": (memb_size, memb_fapl)}

    def get_fapl_family(self):
        return self._values["fapl_family"]

    def set_fapl_split(self, meta_ext="-m.h5", raw_ext="-r.h5"):
        """The structures of the file are in one file, and the numbers in another one."""
        self._values |= {"driver": MULTI, "fapl_split": {"meta_ext": meta_ext, "raw_ext": raw_ext}}

    def set_file_image(self, image):
        self._values["file_image"] = bytes(image)

    def get_mdc_config(self):
        from .h5ac import CacheConfig

        return self._values.get("mdc_config") or CacheConfig()


class PropDAID(PropInstanceID):
    """Settings for how a dataset is opened."""

    _usual = {
        "chunk_cache": (8191, 1 << 23, 0.75),
        "efile_prefix": b"",
        "virtual_prefix": b"",
        "virtual_view": h5d.VDS_LAST_AVAILABLE,
        "virtual_printf_gap": 0,
    }


class PropLCID(PropInstanceID):
    """Settings for a new link."""

    _usual = {"char_encoding": h5t.CSET_ASCII, "create_intermediate_group": False}


class PropLAID(PropInstanceID):
    """Settings for how a link is followed."""

    _usual = {"nlinks": 16, "elink_prefix": b"", "elink_fapl": None, "elink_acc_flags": 0xFFFF}


class PropDXID(PropInstanceID):
    """Settings for reading and writing."""

    _usual = {"buffer": 1 << 20, "edc_check": h5z.ENABLE_EDC, "dxpl_mpio": 0}


class PropCopyID(PropInstanceID):
    """Settings for copies of objects."""

    _usual = {"copy_object": 0}


def add_external(parts, name, offset, size):
    """Adds a part of a file without any format to those that a dataset has already."""
    if not name:
        raise ValueError("No name given (no name given)")
    if offset < 0:
        raise ValueError("Negative external file offset (negative external file offset)")
    if not 0 <= size <= h5s.UNLIMITED:
        raise OverflowError("can't convert negative value to hsize_t")
    if parts and parts[-1][2] == h5s.UNLIMITED:
        raise ValueError("Previous file size is unlimited (previous file size is unlimited)")
    parts.append((os.fsencode(name), offset, size))


class PropDCID(PropOCID):
    """Settings for a new dataset."""

    _usual = PropOCID._usual | {
        "chunk": None,
        "layout": h5d.CONTIGUOUS,
        "fill_time": h5d.FILL_TIME_IFSET,
        "alloc_time": h5d.ALLOC_TIME_LATE,
    }

    def __init__(self):
        super().__init__()
        # The number, the flags, the options and the name of each filter.
        self._filters = []
        self._external, self._sources = [], []

    def copy(self):
        found = super().copy()
        found._filters, found._external, found._sources = map(list, (self._filters, self._external, self._sources))
        return found

    @classmethod
    def _of_dataset(cls, dataset):
        """What a dataset of a file was made with."""
        found, native = cls(), dataset._it
        found._values["attr_creation_order"] = _order_of(native)
        _, time, messages = _describe(native.file, native.ref.address)
        found._values["obj_track_times"] = time is not None
        messages = {kind: data for kind, _, data in messages}
        if FILL in messages:
            found._values["alloc_time"], found._values["fill_time"] = _times_of(messages[FILL])
        if dataset.is_virtual:
            found._values["layout"] = h5d.VIRTUAL
            found._sources = dataset.virtual_sources()
        elif dataset.chunks is not None:
            found._values |= {"layout": h5d.CHUNKED, "chunk": dataset.chunks}
        found._filters = _filters_of(messages[FILTERS]) if FILTERS in messages else []
        for part in dataset.external or ():
            add_external(found._external, *part)
        if _fill_of(native) is not None:
            found._values["fill"] = np.asarray(dataset.fillvalue, dataset._kind.dtype.base)
        return found

    def set_layout(self, layout_code):
        self._values["layout"] = layout_code

    def set_chunk(self, chunksize):
        self._values |= {"layout": h5d.CHUNKED, "chunk": tuple(int(length) for length in chunksize)}

    def get_chunk(self):
        if self._values.get("chunk") is None:
            raise ValueError("Not a chunked storage layout")
        return self._values["chunk"]

    # --- filters ---

    def set_filter(self, filter_code, flags=0, values=()):
        self._filters.append((int(filter_code), flags, tuple(values or ()), h5z.NAMES.get(int(filter_code), b"")))

    def set_deflate(self, level=5):
        self.set_filter(h5z.FILTER_DEFLATE, h5z.FLAG_OPTIONAL, (level,))

    def set_shuffle(self):
        self.set_filter(h5z.FILTER_SHUFFLE, h5z.FLAG_OPTIONAL)

    def set_fletcher32(self):
        self.set_filter(h5z.FILTER_FLETCHER32)

    def set_szip(self, options, pixels_per_block):
        # The library adds what it always wants, and leaves out what only a chip would do.
        self.set_filter(h5z.FILTER_SZIP, h5z.FLAG_OPTIONAL, (options & ~2 | 129, pixels_per_block))

    def set_scaleoffset(self, scale_type, scale_factor):
        self.set_filter(h5z.FILTER_SCALEOFFSET, h5z.FLAG_OPTIONAL, (scale_type, scale_factor))

    def get_nfilters(self):
        return len(self._filters)

    def get_filter(self, filter_idx):
        """The number, the flags, the options and the name of a filter."""
        if not 0 <= filter_idx < len(self._filters):
            raise ValueError("Filter index must be a non-negative number that a filter has")
        return self._filters[filter_idx]

    def get_filter_by_id(self, filter_code):
        """The flags, the options and the name of a filter, or None if it is not there."""
        return next((tuple(rest) for number, *rest in self._filters if number == filter_code), None)

    def remove_filter(self, filter_class):
        if self.get_filter_by_id(filter_class) is None:
            raise RuntimeError("Can't delete filter (filter not found)")
        self._filters = [one for one in self._filters if one[0] != filter_class]

    def all_filters_avail(self):
        return all(h5z.filter_avail(number) for number, *_ in self._filters)

    # --- the fill value ---

    def set_fill_value(self, value):
        self._values["fill"] = np.array(value)

    def get_fill_value(self, value):
        """Puts the fill value into an array of one element."""
        value[...] = self._values.get("fill", np.zeros((), value.dtype))

    def fill_value_defined(self):
        return h5d.FILL_VALUE_USER_DEFINED if "fill" in self._values else h5d.FILL_VALUE_DEFAULT

    # --- elements in other files ---

    def get_external_count(self):
        return len(self._external)

    def get_external(self, idx=0):
        return self._external[idx]

    def set_external(self, name, offset, size):
        add_external(self._external, name, offset, size)

    def set_virtual(self, vspace, src_file, src_dset, src_space):
        """Says which elements of a new virtual dataset are where in another one."""
        if h5s.SEL_POINTS in (vspace.get_select_type(), src_space.get_select_type()):
            raise ValueError(
                "Invalid mapping selections (point selections not currently supported with virtual datasets)"
            )
        self._values["layout"] = h5d.VIRTUAL
        self._sources.append(VDSmap(vspace.copy(), os.fsdecode(src_file), path_of(src_dset), src_space.copy()))

    def get_virtual_count(self):
        return len(self._sources)

    def get_virtual_dsetname(self, index=0):
        return self._sources[index].dset_name

    def get_virtual_filename(self, index=0):
        return self._sources[index].file_name

    def get_virtual_vspace(self, index=0):
        return self._sources[index].vspace

    def get_virtual_srcspace(self, index=0):
        return self._sources[index].src_space

    # --- for a new dataset ---

    def _options(self):
        """The arguments of `create_dataset` for these settings."""
        options = {}
        if self._values.get("layout") == h5d.CHUNKED:
            options["chunks"] = self._values["chunk"]
        if "fill" in self._values:
            options["fillvalue"] = self._values["fill"]
        if self._external:
            options["external"] = self._external
        for number, _, values, _ in self._filters:
            if number == h5z.FILTER_SHUFFLE:
                options["shuffle"] = True
            elif number == h5z.FILTER_FLETCHER32:
                options["fletcher32"] = True
            elif number == h5z.FILTER_SCALEOFFSET:
                options["scaleoffset"] = values[1]
            elif "compression" in options:
                raise NotImplementedError("a new dataset with several compressions")
            else:
                options["compression"], options["compression_opts"] = number, values or None
        order = self._values.get("attr_creation_order")
        if order is not None:
            options["track_order"] = bool(order & CRT_ORDER_TRACKED)
        times = {h5d.FILL_TIME_ALLOC: "alloc", h5d.FILL_TIME_NEVER: "never", h5d.FILL_TIME_IFSET: "ifset"}
        options["fill_time"] = times[self.get_fill_time()]
        return options


def _order_of(native):
    """The flags about the order of attributes for an object of a file."""
    return CRT_ORDER_TRACKED | CRT_ORDER_INDEXED if _have_order(native.attrs) else 0


def _group_settings(group):
    """What a group of a file was made with."""
    from .h5l import _link_order

    found = PropGCID()
    found._values |= {"attr_creation_order": _order_of(group._it), "link_creation_order": _link_order(group)}
    return found


def _filters_of(message):
    """The number, the flags, the options and the name of each filter in a message about them."""
    version, count = message[:2]
    at, found = 8 if version == 1 else 2, []
    for _ in range(count):
        number, length = struct.unpack_from("<HH", message, at)
        at += 4
        if version != 1 and number < 256:
            at, length = at - 2, 0
        flags, many = struct.unpack_from("<HH", message, at)
        at += 4
        name = message[at : at + length].split(b"\0")[0]
        options = struct.unpack_from(f"<{many}I", message, at + length)
        at += length + 4 * (many + (many % 2 if version == 1 else 0))
        found.append((number, flags, options, name or h5z.NAMES.get(number, b"")))
    return found


def _times_of(message):
    """When a dataset gets its place in the file, and when that is filled."""
    if message[0] == 3:
        return message[1] & 3, message[1] >> 2 & 3
    return message[1], message[2]


CLASSES = {
    OBJECT_CREATE: PropOCID,  # noqa: F821
    FILE_CREATE: PropFCID,  # noqa: F821
    FILE_ACCESS: PropFAID,  # noqa: F821
    DATASET_CREATE: PropDCID,  # noqa: F821
    DATASET_ACCESS: PropDAID,  # noqa: F821
    DATASET_XFER: PropDXID,  # noqa: F821
    LINK_CREATE: PropLCID,  # noqa: F821
    LINK_ACCESS: PropLAID,  # noqa: F821
    GROUP_CREATE: PropGCID,  # noqa: F821
    OBJECT_COPY: PropCopyID,  # noqa: F821
    DATATYPE_CREATE: PropTCID,  # noqa: F821
}


def create(cls):
    """A new list of settings of a class, such as DATASET_CREATE."""
    return CLASSES[cls]()
