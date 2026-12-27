"""The low-level functions about objects of any kind."""

from dataclasses import dataclass

from .. import _native
from ._objects import owner_of, path_of

TYPE_GROUP, TYPE_DATASET, TYPE_NAMED_DATATYPE = range(3)
COPY_SHALLOW_HIERARCHY_FLAG, COPY_EXPAND_SOFT_LINK_FLAG, COPY_EXPAND_EXT_LINK_FLAG = 1, 2, 4
COPY_EXPAND_REFERENCE_FLAG, COPY_WITHOUT_ATTR_FLAG, COPY_PRESERVE_NULL_FLAG = 8, 16, 32

# The kind of messages about what somebody has noted.
COMMENT = 0x0D


@dataclass(frozen=True)
class ObjInfo:
    """What an object is: `addr` is its number in the file, `rc` how many hard links lead to it, and `type` one of the TYPE_
    constants.
    """

    fileno: int
    addr: int
    type: int
    rc: int
    num_attrs: int = 0
    atime: int = 0
    mtime: int = 0
    ctime: int = 0
    btime: int = 0


def _at(loc, name=None, index=-1, obj_name=b"."):
    """What is meant with a name, or with a number in a group."""
    owner = owner_of(loc)
    if obj_name not in (b".", "."):
        owner = owner[path_of(obj_name)]
    if name is not None:
        return owner[path_of(name)]
    return owner if index < 0 else owner[owner._it.keys()[index]]


def get_info(loc, name=None, index=-1, *, obj_name=b".", index_type=0, order=0, lapl=None):
    try:
        found = _at(loc, name, index, obj_name)
    except KeyError:
        raise RuntimeError("Can't get info for object (name doesn't exist)") from None
    kinds = {_native.Dataset: TYPE_DATASET, _native.Datatype: TYPE_NAMED_DATATYPE}
    kind = next((number for one, number in kinds.items() if isinstance(found._it, one)), TYPE_GROUP)
    address = found._it.ref.address
    count, time, _ = _native._describe(found._it.file, address)
    return ObjInfo(found._home.number, address, kind, count, len(found.attrs), *[time or 0] * 4)


def exists_by_name(loc, name, lapl=None):
    """Whether there is something behind a name. A link that leads nowhere is not enough."""
    return owner_of(loc).get(path_of(name)) is not None


def open(loc, name=None, index=-1, *, obj_name=b".", idx=-1, index_type=0, order=0, lapl=None):
    """The identifier of an object, by its name or by its number in a group."""
    return _at(loc, name, max(index, idx), obj_name).id


def link(obj, loc, name, lcpl=None, lapl=None):
    """Gives a name to an object."""
    owner_of(loc)[path_of(name)] = owner_of(obj)


def copy(src_loc, src_name, dst_loc, dst_name, copypl=None, lcpl=None):
    flags = 0 if copypl is None else copypl.get_copy_object()
    owner_of(src_loc).copy(
        path_of(src_name),
        owner_of(dst_loc),
        path_of(dst_name),
        shallow=bool(flags & COPY_SHALLOW_HIERARCHY_FLAG),
        expand_soft=bool(flags & COPY_EXPAND_SOFT_LINK_FLAG),
        expand_external=bool(flags & COPY_EXPAND_EXT_LINK_FLAG),
        expand_refs=bool(flags & COPY_EXPAND_REFERENCE_FLAG),
        without_attrs=bool(flags & COPY_WITHOUT_ATTR_FLAG),
    )


def set_comment(loc, comment, *, obj_name=b".", lapl=None):
    raise NotImplementedError("comments for objects. Attributes are better known")


def get_comment(loc, comment=None, *, obj_name=b".", lapl=None):
    """What somebody has noted about an object."""
    found = _at(loc, obj_name=obj_name)
    _, _, messages = _native._describe(found._it.file, found._it.ref.address)
    return next((data.split(b"\0")[0] for number, _, data in messages if number == COMMENT), b"")


def visit(loc, func, *, idx_type=0, order=0, obj_name=b".", lapl=None, info=False):
    """Calls a function with the path of everything below a group, until it gives something else than None."""
    group = _at(loc, obj_name=obj_name)
    return group.visit(lambda name: func(name.encode(), *([get_info(group, name)] if info else [])))
