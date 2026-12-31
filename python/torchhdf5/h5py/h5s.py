"""The low-level functions about shapes, and about some elements of a dataset."""

import itertools
from collections import namedtuple

import numpy as np

from ._objects import ObjectID

ALL = 0
SELECT_NOOP = -1
SELECT_SET, SELECT_OR, SELECT_AND, SELECT_XOR, SELECT_NOTB, SELECT_NOTA, SELECT_APPEND, SELECT_PREPEND = range(8)
SELECT_INVALID = 8
UNLIMITED = (1 << 64) - 1
NO_CLASS, SCALAR, SIMPLE, NULL = range(-1, 3)
SEL_ERROR, SEL_NONE, SEL_POINTS, SEL_HYPERSLABS, SEL_ALL = range(-1, 4)

# How each of the operations puts two selections together.
OPERATIONS = {
    SELECT_OR: np.logical_or,
    SELECT_AND: np.logical_and,
    SELECT_XOR: np.logical_xor,
    SELECT_NOTB: lambda old, new: old & ~new,
    SELECT_NOTA: lambda old, new: new & ~old,
}


class Slab(namedtuple("Slab", ["start", "count", "stride", "block"])):
    """Blocks of elements with the same distance along each axis. A count can be UNLIMITED."""

    def places(self, axis, length):
        """The places of the blocks on an axis with this length. Without an end, there are as many as it has."""
        start, count, stride, block = (side[axis] for side in self)
        if count == UNLIMITED:
            count = max(0, -(-(length - start) // stride))
            count -= bool(count) and start + stride * (count - 1) + block > length
        return (start + stride * np.arange(count)[:, None] + np.arange(block)).reshape(-1)

    def index(self, axis):
        """The same as a slice, which may have no end, or as a list of places."""
        start, count, stride, block = (side[axis] for side in self)
        is_endless = count == UNLIMITED
        if count == 1 or stride == block:
            return slice(start, UNLIMITED if is_endless else start + count * block)
        if block == 1:
            return slice(start, UNLIMITED if is_endless else start + (count - 1) * stride + 1, stride)
        if is_endless:
            raise NotImplementedError("blocks of several elements without an end")
        return self.places(axis, 0).tolist()


class SpaceID(ObjectID):
    """A shape, and which of its elements are selected.

    A selection is None for all elements, a `Slab`, a list with an array of places for each axis, a mask of bool, or an array
    of points, which has a row for each.
    """

    def __init__(self, shape, maxshape=None):
        super().__init__(None)
        self.shape = shape
        self._most = shape if maxshape is None else maxshape
        self._chosen = None

    # --- the shape ---

    def copy(self):
        found = SpaceID(self.shape, self._most)
        found._chosen = self._chosen
        return found

    def get_simple_extent_type(self):
        return NULL if self.shape is None else SIMPLE if self.shape else SCALAR

    def is_simple(self):
        return True

    def get_simple_extent_ndims(self):
        return len(self.shape or ())

    def get_simple_extent_dims(self, maxdims=0):
        if self.shape is None:
            return None
        return tuple(UNLIMITED if length is None else length for length in self._most) if maxdims else self.shape

    def get_simple_extent_npoints(self):
        return 0 if self.shape is None else int(np.prod(self.shape, dtype=object))

    def set_extent_simple(self, dims, max_dims=None):
        self.__init__(tuple(dims), max_dims and _limits(max_dims))

    def set_extent_none(self):
        self.__init__(None)

    def extent_copy(self, source):
        self.__init__(source.shape, source._most)

    def __eq__(self, other):
        return self is other

    __hash__ = object.__hash__

    # --- the selection ---

    def _axes(self):
        """For each axis the places of the selection, if it is all of their combinations, and otherwise None."""
        if self._chosen is None:
            return [np.arange(length) for length in self.shape or ()]
        if isinstance(self._chosen, Slab):
            return [self._chosen.places(axis, length) for axis, length in enumerate(self.shape)]
        return self._chosen if isinstance(self._chosen, list) else None

    def _index(self):
        """The selection as an index of a virtual dataset."""
        if isinstance(self._chosen, Slab):
            return tuple(map(self._chosen.index, range(len(self.shape))))
        axes = self._axes()
        if axes is None:
            return None
        return tuple(
            slice(0, length) if self._chosen is None else places.tolist() for length, places in zip(self.shape, axes)
        )

    def _rows(self):
        """The first element of each run of elements along the last axis, in their order, and how many are in each run."""
        axes = self._axes()
        if axes is None:
            points = self._points()
            is_next = (np.diff(points, axis=0) == [0] * (len(self.shape) - 1) + [1]).all(1)
            starts = np.concatenate([[0], np.flatnonzero(~is_next) + 1])
            return points[starts], np.diff([*starts, len(points)])
        if not axes:
            return np.zeros((1, 0), int), np.ones(1, int)
        runs = np.array(_runs(axes[-1]), dtype=np.int64).reshape(-1, 2)
        firsts = np.stack(np.meshgrid(*axes[:-1], runs[:, 0], indexing="ij"), -1).reshape(-1, len(axes))
        return firsts, np.resize(runs[:, 1] - runs[:, 0] + 1, len(firsts))

    def _least(self):
        """The shape, or a longer one if the selection goes beyond it."""
        if not isinstance(self._chosen, Slab):
            return self.shape
        ends = (self._chosen.index(axis).stop for axis in range(len(self.shape)))
        return tuple(length if end == UNLIMITED else max(length, end) for length, end in zip(self.shape, ends))

    @classmethod
    def _of_index(cls, index, shape=None, maxshape=None):
        """A space for an index as torchhdf5 has it for a virtual dataset. If nobody knows the shape, it is just large enough."""
        if index is Ellipsis:
            return cls(() if shape is None else shape, maxshape)
        if isinstance(index, list):
            # One for each block.
            found = cls(tuple(max(side.stop for side in sides) for sides in zip(*index)) if shape is None else shape)
            found._most = maxshape or found.shape
            found._chosen = np.zeros(found.shape, bool)
            for block in index:
                found._chosen[block] = True
            return found
        ends = [side.stop if isinstance(side, slice) else max(side) + 1 for side in index]
        found = cls(tuple(1 if end == UNLIMITED else end for end in ends) if shape is None else shape, maxshape)
        if any(isinstance(side, list) for side in index):
            found._chosen = [
                np.array(side) if isinstance(side, list) else np.arange(*side.indices(side.stop)) for side in index
            ]
            return found
        slabs = []
        for side, end in zip(index, ends):
            count = end if end == UNLIMITED else -(-(end - side.start) // side.step)
            slabs.append(
                (side.start, 1, 1, count) if side.step == 1 and end != UNLIMITED else (side.start, count, side.step, 1)
            )
        found._chosen = Slab(*zip(*slabs))
        return found

    def _mask(self):
        """The selection as an array of bool with this shape."""
        if isinstance(self._chosen, np.ndarray) and self._chosen.dtype == bool:
            return self._chosen
        mask = np.zeros(self.shape, bool)
        axes = self._axes()
        mask[tuple(self._chosen.T) if axes is None else np.ix_(*axes) if axes else ()] = True
        return mask

    def _points(self):
        """A row for each element, in its order."""
        axes = self._axes()
        if axes is not None:
            return (
                np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(axes))
                if axes
                else np.zeros((1, 0), int)
            )
        return np.argwhere(self._chosen) if self._chosen.dtype == bool else self._chosen

    def get_select_type(self):
        if self.shape is None or self.get_select_npoints() == 0:
            return SEL_NONE
        if self._chosen is None:
            return SEL_ALL
        is_points = isinstance(self._chosen, np.ndarray) and self._chosen.dtype != bool
        return SEL_POINTS if is_points else SEL_HYPERSLABS

    def get_select_npoints(self):
        if self.shape is None:
            return 0
        if self._chosen is None:
            return self.get_simple_extent_npoints()
        axes = self._axes()
        if axes is not None:
            return int(np.prod([len(places) for places in axes], dtype=object))
        return int(self._chosen.sum()) if self._chosen.dtype == bool else len(self._chosen)

    def select_all(self):
        self._chosen = None

    def select_none(self):
        self._chosen = [np.zeros(0, int) for _ in self.shape] if self.shape else np.zeros((), bool)

    def select_copy(self, source):
        self._chosen = source._chosen

    def select_valid(self):
        if self.get_select_npoints() == 0:
            return True
        _, last = self.get_select_bounds()
        return all(place < length for place, length in zip(last, self.shape))

    def get_select_bounds(self):
        """The first and the last place on each axis."""
        axes = self._axes()
        if axes is None:
            axes = self._points().T
        if self.get_select_npoints() == 0:
            raise ValueError("no elements are selected")
        return tuple(int(places.min()) for places in axes), tuple(int(places.max()) for places in axes)

    def select_elements(self, coords, op=SELECT_SET):
        """Selects points: `coords` has a row for each."""
        coords = np.asarray(coords, dtype=np.int64).reshape(-1, len(self.shape))
        if op in (SELECT_APPEND, SELECT_PREPEND):
            both = (self._points(), coords) if op == SELECT_APPEND else (coords, self._points())
            coords = np.concatenate(both)
        elif op != SELECT_SET:
            raise ValueError("points can be set, appended or prepended")
        if len(coords) and ((coords < 0) | (coords >= np.array(self.shape))).any():
            raise ValueError("a point is outside of the shape")
        self._chosen = coords

    def get_select_elem_npoints(self):
        return len(self._chosen)

    def get_select_elem_pointlist(self):
        return self._chosen.copy()

    def select_hyperslab(self, start, count, stride=None, block=None, op=SELECT_SET):
        """Selects on each axis `count` blocks of `block` elements, which begin every `stride` ones."""
        ones = (1,) * len(self.shape)
        slab = Slab(*(tuple(map(int, side)) for side in (start, count, stride or ones, block or ones)))
        if any(step < length and many > 1 for _, many, step, length in zip(*slab)):
            raise ValueError("the blocks of a hyperslab overlap")
        other = SpaceID(self.shape)
        other._chosen = slab
        if op == SELECT_SET:
            self._chosen = slab
        else:
            self.modify_select(other, op)

    def modify_select(self, other, op):
        """Changes the selection with that of another space."""
        if op == SELECT_SET:
            self._chosen = other._chosen
        elif op in OPERATIONS:
            self._chosen = OPERATIONS[op](self._mask(), other._mask())
        else:
            raise ValueError(f"{op} is no operation for selections")

    def combine_select(self, other, op):
        """The same as a new space."""
        found = self.copy()
        found.modify_select(other, op)
        return found

    def combine_hyperslab(self, start, count, stride=None, block=None, op=SELECT_SET):
        found = self.copy()
        found.select_hyperslab(start, count, stride, block, op)
        return found

    def _blocks(self):
        """The first and the last corner of each block."""
        axes = self._axes()
        if axes is not None:
            return [tuple(zip(*sides)) for sides in itertools.product(*map(_runs, axes))]
        return list(_blocks_of(self._mask()))

    def get_select_hyper_nblocks(self):
        return len(self._blocks())

    def get_select_hyper_blocklist(self, startblock=0, numblocks=-1):
        """The blocks: an array with the first and the last corner of each."""
        blocks = self._blocks()[startblock : None if numblocks < 0 else startblock + numblocks]
        return np.array(blocks, dtype=np.int64).reshape(-1, 2, len(self.shape))

    def is_regular_hyperslab(self):
        try:
            return self.get_select_type() == SEL_HYPERSLABS and bool(self.get_regular_hyperslab())
        except ValueError:
            return False

    def get_regular_hyperslab(self):
        """The start, the count, the stride and the block of a hyperslab."""
        if isinstance(self._chosen, Slab):
            start, count, stride, block = self._chosen
            return start, count, stride, block
        axes = self._axes()
        found = []
        for places in axes if axes is not None else [None]:
            runs = [] if places is None else _runs(places)
            starts, lengths = {b[0] - a[0] for a, b in itertools.pairwise(runs)}, {b - a + 1 for a, b in runs}
            if len(starts) > 1 or len(lengths) != 1:
                raise ValueError("the selection is no regular hyperslab")
            length = lengths.pop()
            found.append((runs[0][0], len(runs), starts.pop() if starts else length, length))
        start, count, stride, block = zip(*found)
        return start, count, stride, block

    def select_shape_same(self, other):
        """Whether both selections have the same form, wherever it is."""
        forms = []
        for space in (self, other):
            if not space.get_select_npoints():
                forms.append(())
                continue
            points = space._points()
            points = points - points.min(0)
            # Axes with one place in front do not count.
            axes = list(itertools.dropwhile(lambda places: not places.any(), points.T))
            forms.append(tuple(places.tobytes() for places in axes))
        return forms[0] == forms[1]

    def __repr__(self):
        return f"<SpaceID {self.shape}: {self.get_select_npoints()} elements selected>"


def _runs(places):
    """The first and the last of each run of places without a gap."""
    if not len(places):
        return []
    ends = np.flatnonzero(np.diff(places) != 1)
    first, last = places[np.concatenate([[0], ends + 1])], places[np.concatenate([ends, [len(places) - 1]])]
    return list(zip(first.tolist(), last.tolist()))


def _blocks_of(mask):
    """The blocks of a mask. Rows that follow each other with the same blocks are one block."""
    if mask.ndim == 1:
        yield from (((first,), (last,)) for first, last in _runs(np.flatnonzero(mask)))
        return
    rows = np.flatnonzero(mask.reshape(len(mask), -1).any(1))
    start = 0
    for end in range(1, len(rows) + 1):
        is_same = end < len(rows) and rows[end] == rows[end - 1] + 1 and (mask[rows[end]] == mask[rows[start]]).all()
        if not is_same:
            for first, last in _blocks_of(mask[rows[start]]):
                yield (int(rows[start]), *first), (int(rows[end - 1]), *last)
            start = end


def pairs(here, there):
    """Indexes for two selections of as many elements, which belong together in their order. If both have the same form, it is
    one index for each, and otherwise there is one for each piece of a row.
    """
    ours, theirs = here._index(), there._index()
    if ours is not None and theirs is not None:
        sizes = _sizes(ours)
        if UNLIMITED in sizes or sizes == _sizes(theirs):
            return [(ours, theirs)]
    (ours, some), (theirs, others) = here._rows(), there._rows()
    ends, other_ends = some.cumsum(), others.cumsum()
    if ends[-1:].tolist() != other_ends[-1:].tolist():
        raise ValueError("the two sides have a different number of elements")
    cuts = np.union1d([0], np.concatenate([ends, other_ends]))
    starts, lengths = cuts[:-1], np.diff(cuts)

    def pieces(firsts, some, ends):
        rows = ends.searchsorted(starts, "right")
        places = firsts[rows]
        places[:, -1:] += (starts - ends[rows] + some[rows])[:, None]
        for place, length in zip(places.tolist(), lengths.tolist()):
            yield tuple(slice(first, first + 1) for first in place[:-1]) + tuple(
                slice(first, first + length) for first in place[-1:]
            )

    return list(zip(pieces(ours, some, ends), pieces(theirs, others, other_ends)))


def _sizes(index):
    """How many elements an index has along the axes where it has not just one."""
    sizes = [
        len(side)
        if isinstance(side, list)
        else UNLIMITED
        if side.stop == UNLIMITED
        else len(range(*side.indices(side.stop)))
        for side in index
    ]
    return [size for size in sizes if size != 1]


def _limits(maxshape):
    return tuple(None if length in (None, UNLIMITED) else int(length) for length in maxshape)


def create(class_code):
    """A space of a class: SCALAR, SIMPLE or NULL."""
    if class_code not in (SCALAR, SIMPLE, NULL):
        raise ValueError(f"{class_code} is no class of spaces")
    return SpaceID(None if class_code == NULL else ())


def create_simple(dims_tpl, max_dims_tpl=None):
    """A space with this shape. `max_dims_tpl` is the largest that it can have, with UNLIMITED or None for no limit."""
    dims = tuple(int(length) for length in dims_tpl)
    if any(length < 0 for length in dims):
        raise OverflowError("can't convert negative value to hsize_t")
    return SpaceID(dims, None if max_dims_tpl is None else _limits(max_dims_tpl))


def decode(buf):
    raise NotImplementedError("h5s.decode")
