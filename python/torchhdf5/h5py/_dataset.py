"""Datasets, as h5py has them."""

import json
import math
import operator
import os
from collections import namedtuple

import numpy as np

from .._native import _elements, _fill_of, _region, _type_of
from ._base import Empty, HLObject, _in_memory, _kind_of_all, fill_objects
from ._objects import path_of
from ._types import (
    Array,
    Bool,
    Compound,
    Heaps,
    Kind,
    LongText,
    RegionReference,
    _is_direct,
    check_string_dtype,
    convert,
    is_list,
    is_opaque,
    raw_of,
)
from .h5d import DatasetID
from .h5s import UNLIMITED, SpaceID

VDSmap = namedtuple("VDSmap", ["vspace", "file_name", "dset_name", "src_space"])

# So many bytes come from the file at once for whoever goes through the rows.
AT_ONCE = 1 << 20

# Numbers that are a level of gzip, if somebody gives them as a compression.
_LEGACY_GZIP_COMPRESSION_VALS = frozenset(range(10))


class Dataset(HLObject):
    """A dataset. `dataset[...]` reads all of it."""

    @classmethod
    def _of(cls, native, home):
        dataset = super()._of(native, home)
        dataset._known, dataset._tuning = None, {}
        return dataset

    def __init__(self, bind, *, readonly=False):
        super().__init__(bind)
        self._known, self._tuning = None, {}

    _low = DatasetID

    def _access(self):
        """How the HDF5 library would keep its chunks in memory, as somebody has asked for it."""
        own = self._tuning
        known = self._home.shared.notes["access"]["cache"][1:]
        cache = tuple(own.get(name) or usual for name, usual in zip(("rdcc_nslots", "rdcc_nbytes", "rdcc_w0"), known))
        here = os.path.dirname(os.path.abspath(self.file.filename))
        folders = {name: os.fsdecode(own.get(name) or "") for name in ("efile_prefix", "virtual_prefix")}
        folders = {name: os.fsencode(folder.replace("${ORIGIN}", here, 1)) for name, folder in folders.items()}
        return {"chunk_cache": cache, **folders}

    @property
    def _kind(self):
        if self._known is None:
            self._known = Kind.of_message(_type_of(self._it))
        return self._known

    # --- what it is ---

    @property
    def dtype(self):
        return self._kind.dtype

    @property
    def shape(self):
        return self._it.shape

    @shape.setter
    def shape(self, shape):
        self.resize(shape)

    @property
    def ndim(self):
        return self._it.ndim

    @property
    def size(self):
        return None if self._is_empty else self._it.size

    @property
    def nbytes(self):
        return 0 if self._is_empty else self.dtype.itemsize * self.size

    @property
    def chunks(self):
        return self._it.chunks

    @property
    def maxshape(self):
        return self._it.maxshape

    @property
    def _filters(self):
        """The options of each filter, by its name, or by its number if h5py has no name for it."""
        found = {}
        for name, options in self._it.filters:
            if name == "gzip":
                options = options[0]
            elif name == "szip":
                options = "ec" if options[0] & 4 else "nn", options[1]
            elif name == "lzf" or not options:
                options = None
            else:
                options = tuple(options)
            found[name if name in NAMED else str(FILTERS.get(name, name))] = options
        return found

    @property
    def compression(self):
        found = self._filters
        for name in ("gzip", "lzf", "szip"):
            if name in found:
                return name
        return "unknown" if any(name not in NAMED for name in found) else None

    @property
    def compression_opts(self):
        return self._filters.get(self.compression)

    @property
    def shuffle(self):
        return self._it.shuffle

    @property
    def fletcher32(self):
        return self._it.fletcher32

    @property
    def scaleoffset(self):
        found = self._filters.get("scaleoffset")
        return None if found is None else found[1]

    @property
    def filter_ids(self):
        return tuple(FILTERS.get(name, name) for name, _ in self._it.filters)

    @property
    def filter_names(self):
        return tuple("deflate" if name == "gzip" else name for name, _ in self._it.filters)

    @property
    def external(self):
        """The parts of files without any format that have the elements: a name, a first byte and how many there are."""
        parts = self._it.external
        return parts and [(name, start, UNLIMITED if size is None else size) for name, start, size in parts]

    @property
    def fillvalue(self):
        found, kind = _fill_of(self._it), self._kind
        if found is not None:
            raw, heaps = found
            return kind.decode(raw, Heaps(heaps, self._it.file))[0]
        if isinstance(kind, LongText):
            return b""
        array = _unwritten(kind.dtype)
        if isinstance(kind, Array) and isinstance(kind.base, LongText):
            array[...] = b""
        return array[0]

    @property
    def _is_empty(self):
        return self._it.shape is None

    @property
    def dims(self):
        from ._dims import DimensionManager

        return DimensionManager(self)

    @property
    def regionref(self):
        return Regions(self)

    @property
    def is_virtual(self):
        return self._it.is_virtual

    def virtual_sources(self):
        if not self.is_virtual:
            raise RuntimeError("Not a virtual dataset")
        found = []
        for vspace, file, name, source in self._it.virtual_sources():
            vspace = SpaceID._of_index(vspace, self.shape, self.maxshape)
            found.append(VDSmap(vspace, file, name, SpaceID._of_index(source)))
        return found

    @property
    def is_scale(self):
        return self._it.is_scale

    def make_scale(self, name=""):
        self._it.make_scale(path_of(name))

    # --- reading ---

    def __getitem__(self, args, new_dtype=None):
        native, kind = self._it, self._known or self._kind
        if kind.is_usual and new_dtype is None:
            # Nearly all datasets.
            if type(args) in (int, slice) or args is Ellipsis:
                if native.shape != ():
                    try:
                        array = _of_numpy(native[args], kind.dtype)
                    except (IndexError, ValueError):
                        # This raises the error of h5py, if the index is wrong.
                        _plain_index((args,), native.shape)
                        raise
                    return array if array.ndim else array[()]
        args = args if isinstance(args, tuple) else (args,)
        names = tuple(_name(arg) for arg in args if isinstance(arg, (str, bytes)))
        args = tuple(arg for arg in args if not isinstance(arg, (str, bytes)))
        if self._is_empty:
            if names or args not in ((), (Ellipsis,)):
                raise ValueError("Empty datasets cannot be sliced")
            return Empty(self.dtype)
        if names and kind.dtype.names is None:
            raise ValueError("Field names only allowed for compound types")
        if len(args) == 1 and isinstance(args[0], RegionReference):
            array = self._region(args[0], names, new_dtype)
            return array if isinstance(array, Empty) or array.ndim else array[()]
        if self.shape == () and args not in ((), (Ellipsis,)):
            raise ValueError("Illegal slicing argument for scalar dataspace")
        array = self._read(args, names, new_dtype)
        return array if array.ndim or self.shape == () and args == (Ellipsis,) else array[()]

    def _read(self, args, names=(), new_dtype=None):
        """An array with the selected elements."""
        native, kind = self._it, self._kind
        args = _plain_index(args, self.shape)
        for name in names:
            if name not in kind.dtype.names:
                raise ValueError(f"Field {name} does not appear in this type.")
        if len(names) == 1:
            _, _, part = next(one for one in kind.parts if one[0] == names[0])
            # A pair of numbers that torchhdf5 reads as one complex number has no parts there.
            if part.is_usual and not native.is_virtual and not _is_mask(args) and names[0] in native.fields:
                array = _of_numpy(native.read((names[0], *args)), part.dtype)
                return array if new_dtype is None else convert(array, np.dtype(new_dtype))
        if native.is_virtual and not kind.is_plain and not _is_mask(args):
            array = self._assembled(kind, native.read(args), args)
        elif kind.is_usual or kind.is_plain and (native.is_virtual or _is_mask(args)):
            array = _of_numpy(native.read(args), kind.dtype)
        elif _is_mask(args):
            array = self._read((), names, None)[args[0]]
            names = ()
        else:
            shape, raw, heaps = _elements(native, args)
            array = kind.decode(raw, Heaps(heaps, native.file)).reshape((*shape, *kind.axes))
        if len(names) == 1:
            array = array[names[0]]
        elif names:
            array = _fields(array, names)
        return array if new_dtype is None else _as(array, np.dtype(new_dtype))

    def _assembled(self, kind, value, args):
        """An array out of what torchhdf5 gives for these elements: a dict for a compound, lists of texts, and so on."""
        if isinstance(value, np.ndarray):
            return value.astype(kind.dtype.base, copy=False)
        if isinstance(kind, Compound):
            parts = [self._assembled(part, value[name], args) for name, _, part in kind.parts]
            shape = parts[0].shape[: parts[0].ndim - len(kind.parts[0][2].axes)]
            array = np.empty(shape, kind.dtype)
            for (name, _, _), part in zip(kind.parts, parts):
                array[name] = part
            return array
        if check_string_dtype(kind.dtype):
            encode = np.frompyfunc(lambda text: text.encode("utf-8", "surrogateescape"), 1, 1)
            array = np.empty(np.shape(value), "O")
            array[...] = value
            return np.asarray(encode(array)).astype(kind.dtype)
        raise NotImplementedError(f"elements of this type in a virtual dataset: {kind.dtype!r}")

    def _region(self, reference, names, new_dtype):
        """An array with the elements that a reference means."""
        if not reference:
            raise ValueError("this reference leads nowhere")
        boxes = reference._native.region
        if boxes is None:
            return self._read((), names, new_dtype)
        if not boxes:
            return self._read((slice(0, 0),), names, new_dtype) if self.shape else Empty(self.dtype)
        sides = _sides(boxes)
        if sides is None:
            parts = [self._read(box, names, new_dtype).reshape(-1, *self._kind.axes) for box in boxes]
            return np.concatenate(parts)
        # One axis after the other, since each can have several parts.
        first, *rest = (np.concatenate([np.arange(side.start, side.stop) for side in some]) for some in sides)
        array = self._read((first,), names, new_dtype)
        for axis, wanted in enumerate(rest, 1):
            array = array.take(wanted, axis) if len(wanted) != array.shape[axis] else array
        return array

    def astype(self, dtype):
        """The same dataset, but with another type for what it reads."""
        if np.dtype(dtype).kind == "T" and check_string_dtype(self.dtype) is None:
            raise TypeError("StringDType can only be used for datasets with an HDF5 string datatype")
        return AsTypeView(self, dtype)

    def asstr(self, encoding=None, errors="strict"):
        """The same dataset, but its texts come as str."""
        info = check_string_dtype(self.dtype)
        if info is None:
            raise TypeError("dset.asstr() can only be used on datasets with an HDF5 string datatype")
        return AsStrView(self, encoding or info.encoding, errors)

    def fields(self, names, *, _prior_dtype=None):
        """The same dataset with only these parts of its elements."""
        return FieldsView(self, _prior_dtype or self.dtype, names)

    def read_direct(self, dest, source_sel=None, dest_sel=None):
        """Reads into an array."""
        if self._is_empty:
            raise TypeError("Empty datasets have no elements to read")
        if not dest.flags.c_contiguous or not dest.flags.writeable:
            raise TypeError("Array must be C-contiguous and writable")
        source = () if source_sel is None else source_sel
        part = dest if dest_sel is None else dest[dest_sel]
        kind = self._kind
        args = source if isinstance(source, tuple) else (source,)
        if isinstance(part, np.ndarray) and source_sel is None and _squeezed(part.shape) != _squeezed(self.shape):
            raise TypeError(f"Can't broadcast {self.shape} -> {part.shape}")
        is_view = isinstance(part, np.ndarray) and part.flags.c_contiguous and part.flags.writeable
        if kind.is_usual and is_view and part.dtype == kind.dtype and not _is_mask(args):
            self._it.read(_plain_index(args, self.shape), out=part)
            return
        array = self._read(args)
        if array.shape != np.shape(part):
            if array.size != np.size(part):
                raise TypeError(f"Can't broadcast {array.shape} -> {np.shape(part)}")
            array = array.reshape(np.shape(part))
        dest[() if dest_sel is None else dest_sel] = _as(array, dest.dtype)

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError(NO_COPY)
        array = np.empty(self.shape, dtype=self.dtype if dtype is None else dtype)
        if self.size:
            self.read_direct(array)
        return array

    def __len__(self):
        if self._is_empty or not self.shape:
            raise TypeError("Attempt to take len() of scalar dataset")
        return self.shape[0]

    def len(self):
        return self.__len__()

    def __iter__(self):
        shape = self.shape
        if not shape:
            raise TypeError("Can't iterate over a scalar dataset")
        row = max(1, self.nbytes // max(1, shape[0]))
        step = max(1, AT_ONCE // row)
        if self.chunks and step > self.chunks[0]:
            step -= step % self.chunks[0]
        for start in range(0, shape[0], step):
            yield from self[start : start + step]

    def iter_chunks(self, sel=None):
        """An index for each chunk, or for each part of `sel` that is in one chunk."""
        if self.chunks is None:
            raise TypeError("Chunked dataset required")
        if sel is not None:
            sel = sel if isinstance(sel, tuple) else (sel,)
            if len(sel) != self.ndim:
                raise ValueError("Invalid selection - selection region must be of same rank as dataset")
            sel = tuple(slice(one, one + 1) if isinstance(one, (int, np.integer)) else one for one in sel)
        return self._it.iter_chunks(sel)

    # --- writing ---

    def __setitem__(self, args, val):
        native, kind = self._it, self._kind
        if self._is_empty:
            raise TypeError("Empty datasets have no elements to write")
        args = args if isinstance(args, tuple) else (args,)
        names = tuple(_name(arg) for arg in args if isinstance(arg, (str, bytes)))
        args = tuple(arg for arg in args if not isinstance(arg, (str, bytes)))
        if names and kind.dtype.names is None:
            raise TypeError("Illegal slicing argument (not a compound dataset)")
        unknown = [name for name in names if name not in kind.dtype.names]
        if unknown:
            if len(names) == 1:
                raise ValueError(f"No such field for indexing: {names[0]}")
            text = ", ".join(f'"{name}"' for name in unknown)
            raise ValueError(f"Illegal slicing argument (fields {text} not in dataset type)")
        given = getattr(getattr(val, "dtype", None), "names", None)
        if given is not None and kind.dtype.names is not None and (names or set(given) != set(kind.dtype.names)):
            # Only what both have changes.
            both = [name for name in given if name in (names or kind.dtype.names)]
            if not both:
                raise TypeError(f"No conversion path for dtype: {val.dtype!r}")
            for name in both:
                self[(*args, name)] = val[name]
            return
        if len(names) > 1:
            raise TypeError("several fields need an array that has them")
        args = _plain_index(args, self.shape)
        if names:
            kind = next(part for name, _, part in kind.parts if name == names[0])
        array = values_for(val, kind)
        if _is_mask(args):
            self._write_mask(args[0], names, kind, array)
            return
        # torchhdf5 knows the usual numbers, and gets the bytes of all others.
        is_known = kind.is_plain and array.dtype.itemsize <= (16 if array.dtype.kind == "c" else 8)
        value = array if is_known and not names else raw_of(kind, array, native.file)
        try:
            native[(*args, *names)] = value
        except ValueError as error:
            if "values with the shape" in str(error):
                selected = tuple(json.loads(str(error).rsplit("do not fit ", 1)[1]))
                raise TypeError(f"Can't broadcast {array.shape} -> {selected}") from None
            raise

    def _write_mask(self, mask, names, kind, array):
        """Rows of the first axis, one after the other, each with those elements that the mask has there."""
        mask = np.asarray(mask)
        count = int(mask.sum())
        if array.shape not in ((), (1,), (count,), (count, *kind.axes)):
            raise TypeError("Broadcasting is not supported for point-wise selections")
        array = np.broadcast_to(array, (count, *array.shape[1:]) if array.ndim else (count,))
        whole = self._read((), names)
        whole[mask] = array
        self[(Ellipsis, *names)] = whole

    def write_direct(self, source, source_sel=None, dest_sel=None):
        """Writes an array, or a part of it."""
        if self._is_empty:
            raise TypeError("Empty datasets have no elements to write")
        if not source.flags.c_contiguous:
            raise TypeError("Array must be C-contiguous")
        part = source if source_sel is None else source[source_sel]
        self[() if dest_sel is None else dest_sel] = part

    def resize(self, size, axis=None):
        """Changes the shape, or the length of one axis."""
        if self.chunks is None:
            raise TypeError("Only chunked datasets can be resized")
        if axis is not None:
            if not 0 <= axis < self.ndim:
                raise ValueError(f"Invalid axis (0 to {self.ndim - 1} allowed)")
            try:
                length = int(size)
            except TypeError:
                raise TypeError("Argument must be a single int if axis is specified") from None
            size = list(self.shape)
            size[axis] = length
        self._it.resize(tuple(size))

    def refresh(self):
        self._it.refresh()

    def flush(self):
        self._it.flush()

    def __repr__(self):
        if not self:
            return "<Closed HDF5 dataset>"
        name = self.name
        name = "(anonymous)" if name is None else f'"{name.rsplit("/", 1)[-1] or "/"}"'
        return f'<HDF5 dataset {name}: shape {self.shape}, type "{self.dtype.str}">'


NO_COPY = "A new array is needed, so a memory allocation cannot be avoided"

# The filters for which h5py has names, and the numbers of filters.
NAMED = ("gzip", "lzf", "szip", "shuffle", "fletcher32", "scaleoffset")
FILTERS = {
    "gzip": 1, "shuffle": 2, "fletcher32": 3, "szip": 4, "nbit": 5, "scaleoffset": 6, "lzf": 32000, "blosc": 32001,
    "lz4": 32004, "bitshuffle": 32008, "zfp": 32013, "zstd": 32015, "fcidecomp": 32018, "blosc2": 32026, "bzip2": 307,
    "bitgroom": 32022, "granular bitround": 32023, "bitround": 32032,
}  # fmt: skip


class AbstractView:
    """A dataset that is read in another way."""

    def __init__(self, dset):
        self._dset = dset

    def __len__(self):
        return len(self._dset)

    @property
    def ndim(self):
        return self._dset.ndim

    @property
    def shape(self):
        return self._dset.shape

    @property
    def size(self):
        return self._dset.size

    def __array__(self, dtype=None, copy=None):
        if copy is False:
            raise ValueError(NO_COPY)
        array = np.asarray(self[()])
        return array if dtype is None else array.astype(dtype)


class AsTypeView(AbstractView):
    """With another type."""

    def __init__(self, dset, dtype):
        super().__init__(dset)
        self._dtype = np.dtype(dtype)

    @property
    def dtype(self):
        return self._dtype

    def __getitem__(self, idx):
        return self._dset.__getitem__(idx, new_dtype=self._dtype)


class AsStrView(AbstractView):
    """With str for its texts."""

    def __init__(self, dset, encoding, errors="strict"):
        super().__init__(dset)
        self.encoding, self.errors = encoding, errors

    @property
    def dtype(self):
        return np.dtype("O")

    def __getitem__(self, idx):
        texts = self._dset[idx]
        if isinstance(texts, bytes):
            return texts.decode(self.encoding, self.errors)
        array = np.empty(texts.shape, "O")
        array.reshape(-1)[:] = [text.decode(self.encoding, self.errors) for text in texts.reshape(-1).tolist()]
        return array


class FieldsView(AbstractView):
    """With only some parts of its elements."""

    def __init__(self, dset, prior_dtype, names):
        super().__init__(dset)
        self.extract_field = names if isinstance(names, str) else None
        names = [names] if isinstance(names, str) else list(names)
        if prior_dtype.names is None:
            raise ValueError("Field names only allowed for compound types")
        for name in names:
            if name not in prior_dtype.names:
                raise ValueError(f"Field {name} does not appear in this type.")
        self._names = names
        self.read_dtype = np.dtype([(name, prior_dtype.fields[name][0]) for name in names])

    @property
    def dtype(self):
        return self.read_dtype[self.extract_field] if self.extract_field is not None else self.read_dtype

    def __getitem__(self, idx):
        idx = idx if isinstance(idx, tuple) else (idx,)
        found = self._dset[(*idx, *self._names)]
        return found if self.extract_field is not None or len(self._names) > 1 else _one_field(found, self.read_dtype)


class Regions:
    """`dataset.regionref`: what a reference to a part of the dataset means."""

    def __init__(self, dset):
        self._dset = dset

    def __getitem__(self, args):
        dset = self._dset
        args = _plain_index(args if isinstance(args, tuple) else (args,), dset.shape)
        return RegionReference(_region(dset._it, args))

    def shape(self, ref):
        """The shape of the whole dataset."""
        return self._dset.shape

    def selection(self, ref):
        """The shape of the part that is meant."""
        boxes = ref._native.region
        if boxes is None:
            return self._dset.shape
        sides = _sides(boxes)
        sizes = lambda some: sum(side.stop - side.start for side in some)  # noqa: E731
        if sides is None:
            return (sum(math.prod(side.stop - side.start for side in box) for box in boxes),)
        return tuple(map(sizes, sides))


def _sides(boxes):
    """The parts on each axis, if boxes are all combinations of them. Otherwise it is None."""
    if not boxes:
        return []
    sides = [list(dict.fromkeys((side.start, side.stop) for side in axis)) for axis in zip(*boxes)]
    if math.prod(map(len, sides)) != len(boxes):
        return None
    return [[slice(*side) for side in sorted(some)] for some in sides]


def _squeezed(shape):
    """A shape without the axes that have one element."""
    return tuple(length for length in shape if length != 1)


def values_for(value, kind):
    """What somebody wants to write, as an array for elements of this kind."""
    dtype, value = kind.dtype, _in_memory(value)
    base = dtype.base
    if isinstance(value, Dataset):
        value = value[()]
    if is_list(base):
        array = fill_objects(value, base)
    elif base.kind == "S" and check_string_dtype(base).encoding == "utf-8" and _kind_of_all(value) is str:
        array = fill_objects(value, base)
    elif isinstance(value, np.ndarray) and base.kind != "O" and not (base.names and value.dtype.kind == "O"):
        # HDF5 converts these numbers.
        if value.dtype.kind == "U" and base.kind == "S":
            raise TypeError(f"No conversion path for dtype: {value.dtype!r}")
        array = _converted(np.ascontiguousarray(value).reshape(value.shape), kind)
    elif base.kind == "O":
        array = fill_objects(value, base)
    else:
        array = np.asarray(value, dtype=base, order="C")
    own = dtype.shape
    if own and array.shape[-len(own) :] != own:
        text = "When writing to array types, last N dimensions have to match"
        raise TypeError(f"{text} (got {array.shape[-len(own) :]}, but should be {own})")
    return array


def _converted(array, kind):
    base = kind.dtype.base
    if array.dtype.kind == "T" and base.kind == "S":
        return fill_objects(array, base)
    if array.dtype == base or base.names is not None and array.dtype.names is not None:
        return array
    if base.kind == "S" or array.dtype.kind == "S" or base.names is not None or array.dtype.names is not None:
        if (base.kind, base.names is None) != (array.dtype.kind, array.dtype.names is None):
            raise TypeError(f"No conversion path for dtype: {array.dtype!r}")
        return array.astype(base, copy=False)
    if array.dtype.kind == "c" and base.kind != "c" or isinstance(kind, Bool) and array.dtype.kind == "f":
        raise TypeError(f"No conversion path for dtype: {array.dtype!r}")
    return convert(array, base)


def _unwritten(dtype):
    """An array with one element that nobody has written: zeros, and None for texts, lists and references."""
    array = np.zeros(1, dtype)
    if dtype.subdtype:
        array[...] = _unwritten(dtype.base)
    elif dtype.names:
        for name in dtype.names:
            array[name] = _unwritten(dtype[name])
    elif dtype.hasobject:
        array[...] = None
    return array


def _of_numpy(array, dtype):
    """Numbers with the very type that NumPy has for them. There are two for 64 bits, which are equal."""
    array = np.asarray(array)
    return array.view(dtype) if array.dtype == dtype else array.astype(dtype)


def _as(array, dtype):
    if array.dtype.names is not None or array.dtype.kind in "OSV" or dtype.kind in "OSV":
        if dtype.names is not None and array.dtype.names is not None:
            return _fields(array, dtype.names).astype(dtype, copy=False)
        if is_opaque(array.dtype) != is_opaque(dtype):
            raise OSError("Can't synchronously read data (no appropriate function for conversion path)")
        return convert(array, dtype) if is_opaque(dtype) else array.astype(dtype, copy=False)
    return convert(array, dtype) if not dtype.shape else array.astype(dtype.base, copy=False)


def _fields(array, names):
    new = np.empty(array.shape, [(name, array.dtype.fields[name][0]) for name in names])
    for name in names:
        new[name] = array[name]
    return new


def _one_field(found, dtype):
    new = np.empty(np.shape(found)[: np.ndim(found) - len(dtype[0].shape)], dtype)
    new[dtype.names[0]] = found
    return new


def _name(name):
    return name.decode() if isinstance(name, bytes) else name


def _is_bool(thing):
    return getattr(getattr(thing, "dtype", None), "kind", None) == "b"


def _is_mask(args):
    """Whether this is one array of bool for several axes."""
    return len(args) == 1 and np.ndim(args[0]) > 1 and _is_bool(args[0])


def _plain_index(args, shape):
    """An index that torchhdf5 understands as h5py does. If something is wrong with it, the errors are those of h5py, because
    some programs read their texts.
    """
    if shape is None:
        raise ValueError("Empty datasets cannot be sliced")
    counts = [1 if type(arg) in (int, slice) else _count_axes(arg) for arg in args]
    left = sum(counts)
    if left > len(shape):
        raise ValueError(f"{left} indexing arguments for {len(shape)} dimensions")
    found, axis = [], 0
    for arg, count in zip(args, counts):
        if arg is Ellipsis:
            axis = len(shape) - left
        elif type(arg) is int:
            arg = _number(arg, shape[axis])
        elif not isinstance(arg, slice):
            arg = _list_or_number(arg, shape[axis : axis + count], len(args) == 1)
        elif arg.step is not None and arg.indices(shape[axis])[2] < 1:
            raise ValueError(f"Step must be >= 1 (got {arg.step})")
        found.append(arg)
        axis += count
        left -= count
    if sum(arg is Ellipsis for arg in found) > 1:
        raise ValueError("Only one ellipsis may be used.")
    if sum(isinstance(arg, np.ndarray) for arg in found) > 1:
        raise TypeError("Only one indexing vector or array is currently allowed for fancy indexing")
    return tuple(found)


def _count_axes(arg):
    """For how many axes this part of an index is."""
    if arg is None:
        raise TypeError("Indexing with None (or np.newaxis) is not supported")
    return 0 if arg is Ellipsis else np.ndim(arg) or 1 if _is_bool(arg) else 1


def _number(number, length):
    place = number + length if number < 0 else number
    if not length:
        raise IndexError(f"Index ({place}) out of range for empty dimension")
    if not 0 <= place < length:
        raise IndexError(f"Index ({place}) out of range for (0-{length - 1})")
    return place


def _list_or_number(arg, lengths, is_alone):
    """A part of an index that is no slice: an array with numbers or with one bool for each element, or else a number."""
    if isinstance(arg, MultiBlockSlice):
        return arg.numbers(lengths[0])
    given = arg
    if hasattr(arg, "detach"):
        arg = arg.detach().cpu().numpy()
    elif isinstance(arg, (list, tuple, range)):
        arg = np.asarray(arg) if len(arg) else np.empty(0, "i8")
    if not isinstance(arg, np.ndarray) or not arg.ndim:
        try:
            return _number(operator.index(arg), lengths[0])
        except TypeError:
            raise TypeError(f"Selection can't process {given!r}") from None
    if arg.dtype.kind == "b":
        if arg.shape != lengths:
            is_mask = is_alone and not isinstance(given, (list, tuple))
            text = "Boolean indexing array has incompatible shape"
            raise TypeError(text if is_mask else "boolean index did not match indexed array")
        return arg
    if arg.ndim > 1:
        text = "Only 1D arrays allowed for fancy indexing"
        raise TypeError(text if given is arg else f"Selection can't process {given!r}")
    if arg.dtype.kind not in "iu":
        raise TypeError("Indexing arrays must have integer dtypes")
    (length,) = lengths
    if arg.size and not (-length <= arg.min() and arg.max() < length):
        raise IndexError(f"Fancy indexing out of range for {f'(0-{length - 1})' if length else 'empty dimension'}")
    return arg.astype("i8")


class MultiBlockSlice:
    """Blocks of elements with gaps between them: `block` elements each, whose first ones are `stride` apart."""

    def __init__(self, start=0, stride=1, count=None, block=1):
        if start < 0:
            raise ValueError("Start can't be negative")
        if stride < 1 or (count is not None and count < 1) or block < 1:
            raise ValueError("Stride, count and block can't be 0 or negative")
        if block > stride:
            raise ValueError("Blocks will overlap if block > stride")
        self.start, self.stride, self.count, self.block = start, stride, count, block

    def indices(self, length):
        """The same with a count, for an axis of this length."""
        most = (length - self.start - self.block) // self.stride + 1
        count = most if self.count is None else self.count
        if count > most or count < 1:
            last = self.start + (count - 1) * self.stride + self.block - 1
            text = f"{self} range ({self.start} - {last}) extends beyond maximum index ({length - 1})"
            raise ValueError(text)
        return self.start, self.stride, count, self.block

    def numbers(self, length):
        start, stride, count, block = self.indices(length)
        return (start + stride * np.arange(count)[:, None] + np.arange(block)).reshape(-1)

    def __repr__(self):
        return f"MultiBlockSlice(start={self.start}, stride={self.stride}, count={self.count}, block={self.block})"


__all__ = ["Dataset", "MultiBlockSlice", "_is_direct"]
