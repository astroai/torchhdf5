"""The low-level functions about groups."""

from collections import namedtuple

from .. import _native
from ._objects import ObjectInFile, owner_of, path_of
from .h5l import LinkProxy

CRT_ORDER_TRACKED = 1
UNKNOWN, GROUP, DATASET, TYPE, LINK = range(-1, 4)
LINK_ERROR, LINK_HARD, LINK_SOFT = range(-1, 2)

GroupStat = namedtuple("GroupStat", ["fileno", "objno", "nlink", "type", "mtime", "linklen"])


class GroupID(ObjectInFile):
    """A group."""

    @property
    def links(self):
        return LinkProxy(self._owner)

    def get_create_plist(self):
        from .h5p import _group_settings

        return _group_settings(self._owner)

    def __contains__(self, name):
        return self.links.exists(name)

    def __iter__(self):
        yield from (name.encode() for name in self._owner._it.keys())

    def __len__(self):
        return self.get_num_objs()

    def get_num_objs(self):
        return len(self._owner)

    def _name_at(self, idx):
        if idx < 0:
            raise ValueError("Object index must be a non-negative integer.")
        return self._owner._it.keys()[idx]

    def get_objname_by_idx(self, idx):
        return self._name_at(idx).encode()

    def get_objtype_by_idx(self, idx):
        return get_objinfo(self, self._name_at(idx)).type

    def get_linkval(self, name):
        return self.links.get_val(name)

    def link(self, current_name, new_name, link_type=LINK_HARD, remote=None):
        if link_type == LINK_SOFT:
            self.links.create_soft(new_name, current_name)
        else:
            (remote or self).links.create_hard(new_name, self, current_name)

    def unlink(self, name):
        del self._owner[path_of(name)]

    def move(self, current_name, new_name, remote=None):
        self.links.move(current_name, remote or self, new_name)

    def get_comment(self, name):
        from .h5o import get_comment

        return get_comment(self, obj_name=name)

    def set_comment(self, name, comment):
        raise NotImplementedError("comments for objects. Attributes are better known")


def create(loc, name, lcpl=None, gcpl=None):
    """Makes a group. Without a name, it has none until it gets one."""
    order = None if gcpl is None else bool(gcpl.get_link_creation_order() & CRT_ORDER_TRACKED)
    return owner_of(loc).create_group(path_of(name), track_order=order).id


def open(loc, name):
    from ._groups import Group

    try:
        found = owner_of(loc)[path_of(name)]
    except KeyError:
        raise ValueError(f"Unable to synchronously open group (object {path_of(name)!r} doesn't exist)") from None
    if not isinstance(found, Group):
        raise ValueError("Unable to synchronously open group (not a group)")
    return found.id


def get_objinfo(obj, name=b".", follow_link=1):
    """What is behind a name: its number in the file, how many names it has, and what it is."""
    owner, name = owner_of(obj), path_of(name)
    if name != "." and not follow_link:
        link = owner._it.get(name, getlink=True)
        if isinstance(link, _native.SoftLink):
            return GroupStat((0, 0), (0, 0), 0, LINK, 0, len(link.path) + 1)
    found = owner if name == "." else owner[name]
    kinds = {_native.Dataset: DATASET, _native.Datatype: TYPE}
    kind = next((number for one, number in kinds.items() if isinstance(found._it, one)), GROUP)
    address = found._it.ref.address
    count, time, _ = _native._describe(found._it.file, address)
    return GroupStat((found._home.number, 0), (address, 0), count, kind, time or 0, 0)


def iterate(loc, func, startidx=0, *, obj_name=b"."):
    """Calls a function with the name of everything in a group, until it gives something else than None."""
    if startidx < 0:
        raise ValueError("Starting index must be non-negative")
    owner = owner_of(loc)
    group = owner if obj_name in (b".", ".") else owner[path_of(obj_name)]
    return group.id.links.iterate(func, startidx=startidx)
