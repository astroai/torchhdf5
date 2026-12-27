"""The low-level functions about references."""

import numpy as np

from .._native import _region
from . import h5g, h5s
from ._objects import owner_of, path_of
from ._types import Reference, RegionReference

OBJECT, DATASET_REGION = 0, 1


def create(loc, name, ref_type, space=None):
    """A reference to an object, or to the elements of a dataset that a space selects."""
    found = owner_of(loc)
    found = found if name in (b".", ".") else found[path_of(name)]
    if ref_type == OBJECT:
        return found.ref
    if space is None:
        raise ValueError("Dataspace required for region reference")
    if space._chosen is None:
        return found.regionref[...]
    if not space.get_select_npoints():
        return RegionReference(_region(found._it, None))
    axes = space._axes()
    if axes is None:
        return found.regionref[space._mask()]
    from .h5d import _index

    return found.regionref[_index(axes)[0]]


def dereference(ref, loc):
    """The identifier of the object to which a reference leads, or None if it leads nowhere."""
    return owner_of(loc)[Reference(ref._native)].id if ref else None


def get_region(ref, loc):
    """A space that selects what a reference to a part of a dataset means."""
    from ._dataset import _sides

    if not ref:
        return None
    dataset, boxes = owner_of(loc)[Reference(ref._native)], ref._native.region
    space = h5s.SpaceID(dataset.shape, dataset.maxshape)
    if boxes is None:
        return space
    sides = _sides(boxes) if boxes else None
    if sides is not None:
        space._chosen = [np.concatenate([np.arange(side.start, side.stop) for side in some]) for some in sides]
        return space
    mask = np.zeros(dataset.shape, bool)
    for box in boxes:
        mask[box] = True
    space._chosen = mask
    return space


def get_obj_type(ref, loc):
    """What a reference leads to, as a number of `h5g`."""
    return h5g.get_objinfo(owner_of(loc)[Reference(ref._native)]).type if ref else None


def get_name(ref, loc):
    """The path of the object to which a reference leads."""
    if not ref:
        return None
    name = owner_of(loc)[Reference(ref._native)].name
    return None if name is None else name.encode("utf-8", "surrogateescape")
