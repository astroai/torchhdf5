"""The low-level functions about datasets."""

from collections import namedtuple

import numpy as np

from .._native import _named_type, _Raw, _stored, _type_of
from . import h5s, h5t
from ._objects import ObjectInFile, owner_of, path_of

COMPACT, CONTIGUOUS, CHUNKED, VIRTUAL = range(4)
ALLOC_TIME_DEFAULT, ALLOC_TIME_EARLY, ALLOC_TIME_LATE, ALLOC_TIME_INCR = range(4)
SPACE_STATUS_NOT_ALLOCATED, SPACE_STATUS_PART_ALLOCATED, SPACE_STATUS_ALLOCATED = range(3)
FILL_TIME_ALLOC, FILL_TIME_NEVER, FILL_TIME_IFSET = range(3)
FILL_VALUE_UNDEFINED, FILL_VALUE_DEFAULT, FILL_VALUE_USER_DEFINED = range(3)
VDS_FIRST_MISSING, VDS_LAST_AVAILABLE = range(2)

StoreInfo = namedtuple("StoreInfo", ["chunk_offset", "filter_mask", "byte_offset", "size"])


class DatasetID(ObjectInFile):
    """A dataset."""

    @property
    def shape(self):
        return self._owner.shape

    @property
    def rank(self):
        return self._owner.ndim

    @property
    def dtype(self):
        return self._owner.dtype

    def get_type(self):
        dataset = self._owner
        return h5t.type_in(dataset._home, _type_of(dataset._it), _named_type(dataset._it.attrs))

    def get_space(self):
        dataset = self._owner
        return h5s.SpaceID(dataset.shape, dataset.maxshape)

    def get_create_plist(self):
        from .h5p import PropDCID

        return PropDCID._of_dataset(self._owner)

    def get_access_plist(self):
        from .h5p import PropDAID

        found = PropDAID()
        found._values.update(self._owner._access())
        return found

    def set_extent(self, shape):
        self._owner.resize(shape)

    def extend(self, shape):
        """Makes it as large as this shape on every axis, and never smaller."""
        self._owner.resize(tuple(map(max, shape, self._owner.shape)))

    def flush(self):
        self._owner.flush()

    def refresh(self):
        self._owner.refresh()

    # --- elements ---

    def read(self, mspace, fspace, arr_obj, mtype=None, dxpl=None):
        """Puts the elements that `fspace` selects into those of an array that `mspace` selects."""
        if not arr_obj.flags.c_contiguous or not arr_obj.flags.writeable:
            raise TypeError("Array must be C-contiguous and writable")
        values = _load(self._owner, fspace)
        array = _as_type(arr_obj, mtype)
        array[_inside(mspace, len(array), len(values))] = values

    def write(self, mspace, fspace, arr_obj, mtype=None, dxpl=None):
        """The other way round."""
        if not arr_obj.flags.c_contiguous:
            raise TypeError("Array must be C-contiguous")
        array = _as_type(arr_obj, mtype)
        shape = self._owner.shape
        count = int(np.prod(shape)) if isinstance(fspace, int) else fspace.get_select_npoints()
        values = array[_inside(mspace, len(array), count)]
        _store(self._owner, fspace, values, mtype is not None and mtype == self.get_type())

    # --- where they are ---

    def _places(self):
        """Where its elements are in the file."""
        return [StoreInfo(*place) for place in _stored(self._owner._it)]

    def get_offset(self):
        """The first byte of a dataset without chunks, or None if it has some, or no elements in the file."""
        places = self._places() if self._owner.chunks is None else []
        return places[0].byte_offset if places else None

    def get_storage_size(self):
        """How many bytes its elements take in the file, or in files without any format."""
        if self._owner.external:
            return self._owner.nbytes
        return sum(place.size for place in self._places())

    def get_space_status(self):
        """Whether all of its elements have a place in the file, or some, or none."""
        dataset, places = self._owner, self._places()
        if dataset.external:
            return SPACE_STATUS_ALLOCATED
        if not places:
            return SPACE_STATUS_NOT_ALLOCATED
        if dataset.chunks is None:
            return SPACE_STATUS_ALLOCATED
        count = np.prod([-(-length // chunk) for length, chunk in zip(dataset.shape, dataset.chunks)])
        return SPACE_STATUS_ALLOCATED if len(places) == count else SPACE_STATUS_PART_ALLOCATED

    def _need_chunks(self):
        if self._owner.chunks is None:
            raise RuntimeError("the dataset has no chunks (not a chunked dataset)")

    def get_num_chunks(self, space=None):
        """How many chunks the file has."""
        self._need_chunks()
        return len(self._places())

    def get_chunk_info(self, index, space=None):
        """Where a chunk is in the file, by its number."""
        self._need_chunks()
        return self._places()[index]

    def get_chunk_info_by_coord(self, chunk_offset):
        """The same for the chunk that begins with this element."""
        self._need_chunks()
        wanted = tuple(chunk_offset)
        # What nobody has written is nowhere.
        missing = StoreInfo(wanted, 0, None, 0)
        return next((place for place in self._places() if place.chunk_offset == wanted), missing)

    def chunk_iter(self, callback):
        """Calls a function with the place of each chunk, until it gives something else than None."""
        self._need_chunks()
        for place in self._places():
            answer = callback(place)
            if answer is not None:
                return answer
        return None

    # --- packed chunks ---

    def read_direct_chunk(self, offsets, dxpl=None, out=None):
        """The chunk that begins with this element, as it is in the file: a number with a bit for each filter that it was
        written without, and its bytes. They go into `out`, if that is something to which one can write.
        """
        self._need_chunks()
        mask, data = self._owner._it.read_direct_chunk(tuple(offsets))
        if out is None:
            return mask, data
        view = memoryview(out)
        if view.readonly:
            raise BufferError("Object is not writable.")
        if not view.c_contiguous:
            raise ValueError("ndarray is not C-contiguous")
        view = view.cast("B") if view.format != "B" or view.ndim != 1 else view
        if len(view) < len(data):
            raise ValueError(f"out buffer is only {len(view)} bytes, {len(data)} bytes required")
        view[: len(data)] = data
        return mask, view[: len(data)]

    def write_direct_chunk(self, offsets, data, filter_mask=0, dxpl=None):
        """Writes the chunk that begins with this element. Its bytes are packed already, as the filters would do it."""
        self._need_chunks()
        self._owner._it.write_direct_chunk(tuple(offsets), data, filter_mask)


def _as_type(array, kind):
    """All elements of an array in a row. If `kind` says that its bytes are elements of another type, they are those."""
    array = array.reshape(-1)
    if kind is None:
        return array
    dtype = kind.dtype
    if dtype.hasobject or array.dtype.hasobject or dtype == array.dtype:
        return array
    return array.view(np.uint8).reshape(-1, dtype.itemsize).view(dtype).reshape(-1)


def _inside(space, count, wanted):
    """Which elements of an array with so many a space selects, for so many of a file."""
    if isinstance(space, int):
        if count < wanted:
            raise ValueError(f"the array has {count} elements, and {wanted} are selected")
        return slice(0, wanted)
    if space.get_select_npoints() != wanted:
        raise ValueError(f"{space.get_select_npoints()} elements are selected in memory, and {wanted} in the file")
    if space.get_simple_extent_npoints() > count:
        raise ValueError(f"the array has {count} elements, and the space {space.get_simple_extent_npoints()}")
    points = space._points()
    return np.ravel_multi_index(tuple(points.T), space.shape) if space.shape else np.zeros(1, int)


def _index(axes):
    """Places on each axis as slices, where they are regular. The second answer has the axes with others."""
    index, others = [], []
    for axis, places in enumerate(axes):
        steps = np.diff(places[:2])
        step = int(steps[0]) if len(steps) else 1
        if not len(places):
            index.append(slice(0, 0))
        elif step > 0 and (np.diff(places) == step).all():
            index.append(slice(int(places[0]), int(places[-1]) + 1, step))
        else:
            index.append(places)
            others.append(axis)
    return tuple(index), others


def _load(dataset, space):
    """The selected elements of a dataset in a row."""
    own = dataset._kind.axes
    if isinstance(space, int) or space._chosen is None:
        return dataset._read(()).reshape(-1, *own)
    axes = space._axes()
    points = None
    if axes is None:
        points = space._points()
        if not len(points):
            return dataset._read((slice(0, 0),)).reshape(0, *own)
        first = points.min(0)
        box = dataset._read(tuple(slice(a, b + 1) for a, b in zip(first.tolist(), points.max(0).tolist())))
        return box[tuple((points - first).T)]
    index, others = _index(axes)
    if len(others) <= 1:
        return dataset._read(index).reshape(-1, *own)
    # Only one axis can have a list. The others are read from the first place to the last.
    for axis in others[1:]:
        places = index[axis]
        index = (*index[:axis], slice(int(places.min()), int(places.max()) + 1), *index[axis + 1 :])
    array = dataset._read(index)
    for axis in others[1:]:
        array = array.take(axes[axis] - axes[axis].min(), axis)
    return array.reshape(-1, *own)


def _store(dataset, space, values, is_same):
    """Writes the selected elements of a dataset. `is_same` says that the values have the bytes of the file."""

    def put(index, part):
        kind = dataset._kind
        if is_same and not kind.has_heap:
            count = len(part)
            raw = np.ascontiguousarray(part).view(np.uint8).reshape(-1)
            dataset._it[index] = _Raw(raw, kind.size, (count,) if index == () else shape)
        else:
            dataset[index] = part.reshape(*shape, *kind.axes)

    shape = dataset.shape
    if isinstance(space, int) or space._chosen is None:
        if is_same and not dataset._kind.has_heap:
            raw = np.ascontiguousarray(values).view(np.uint8).reshape(-1)
            dataset._it[...] = _Raw(raw, dataset._kind.size, shape)
        else:
            dataset[...] = values.reshape(*shape, *dataset._kind.axes)
        return
    axes = space._axes()
    if axes is not None:
        index, others = _index(axes)
        shape = tuple(len(places) for places in axes)
        if len(others) <= 1:
            put(index, values)
            return
    shape = (1,) * len(dataset.shape)
    for point, value in zip(space._points().tolist(), values):
        put(tuple(slice(place, place + 1) for place in point), np.asarray(value)[None])


def create(loc, name, tid, space, dcpl=None, lcpl=None, dapl=None, gcpl=None):
    """Makes a dataset with a type and a space, without its elements. Without a name, it has none until it gets one."""
    group = owner_of(loc)
    options = {} if dcpl is None else dcpl._options()
    if dcpl is not None and dcpl.get_layout() == VIRTUAL:
        from ._virtual import VirtualLayout, VirtualSource

        layout = VirtualLayout(space.shape, tid.dtype, space._most)
        for vspace, file, dataset, source in dcpl._sources:
            # The source may get longer than it was when somebody looked at it.
            part = VirtualSource(file, dataset, shape=source._least(), maxshape=source._most)
            for here, there in h5s.pairs(vspace, source):
                layout[here] = part[there]
        return group.create_virtual_dataset(path_of(name), layout, options.get("fillvalue")).id
    if space.shape is not None and space._most != space.shape:
        options["maxshape"] = space._most
    if dapl is not None:
        options["dapl"] = dapl
    return group._new_dataset(path_of(name), space.shape, tid._kind, options).id


def open(loc, name, dapl=None):
    from ._dataset import Dataset
    from ._groups import _open_with

    found = owner_of(loc)[path_of(name)]
    if not isinstance(found, Dataset):
        raise KeyError("Unable to synchronously open dataset (not a dataset)")
    if dapl is not None:
        _open_with(found, dapl._values)
    return found.id
