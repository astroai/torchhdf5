"""The low-level functions about links."""

from collections import namedtuple

from .. import _native
from . import h5t
from ._objects import as_new, owner_of, path_of

TYPE_HARD, TYPE_SOFT, TYPE_EXTERNAL = 0, 1, 64

LinkInfo = namedtuple("LinkInfo", ["type", "corder_valid", "corder", "cset", "u"])


class LinkProxy:
    """The names in a group."""

    def __init__(self, group):
        self._group = group

    def _link(self, name):
        found = self._group._it.get(path_of(name), getlink=True)
        if found is None:
            raise RuntimeError("Unable to get link info (name doesn't exist)")
        return found

    def create_hard(self, new_name, cur_loc, cur_name, lcpl=None, lapl=None):
        with as_new("synchronously create hard link", OSError):
            self._group._it[path_of(new_name)] = owner_of(cur_loc)[path_of(cur_name)]._it

    def create_soft(self, new_name, target, lcpl=None, lapl=None):
        from ._groups import SoftLink

        self._group[path_of(new_name)] = SoftLink(path_of(target))

    def create_external(self, link_name, file_name, obj_name, lcpl=None, lapl=None):
        from ._groups import ExternalLink

        self._group[path_of(link_name)] = ExternalLink(path_of(file_name), path_of(obj_name))

    def exists(self, name, lapl=None):
        return path_of(name) in self._group

    def get_val(self, name, lapl=None):
        """Where a soft link leads, or the file and the path of one to another file."""
        link = self._link(name)
        if isinstance(link, _native.SoftLink):
            return link.path.encode()
        if isinstance(link, _native.ExternalLink):
            return str(link.filename).encode(), link.path.encode()
        raise ValueError("Unable to synchronously get link value (it is a hard link)")

    def get_info(self, name, index=-1, *, lapl=None):
        """The type of a link, its number in the group and what it leads to."""
        group, name = self._group, path_of(name)
        link = self._link(name)
        kind = TYPE_HARD
        if isinstance(link, (_native.SoftLink, _native.ExternalLink)):
            kind = TYPE_SOFT if isinstance(link, _native.SoftLink) else TYPE_EXTERNAL
        parent, _, last = name.rstrip("/").rpartition("/")
        holder = group[parent or "/"] if parent or name.startswith("/") else group
        has_order = bool(_link_order(holder))
        order = list(holder._it.keys()).index(last) if has_order else 0
        cset = h5t.CSET_ASCII if last.isascii() else h5t.CSET_UTF8
        u = group[name]._it.ref.address if kind == TYPE_HARD else len(link.path) + 1
        return LinkInfo(kind, has_order, order, cset, u)

    def move(self, src_name, dst_loc, dst_name, lcpl=None, lapl=None):
        self._group.move(src_name, f"{owner_of(dst_loc).name.rstrip('/')}/{path_of(dst_name)}")

    def iterate(self, func, *, idx_type=0, order=0, obj_name=b".", lapl=None, info=False, startidx=0):
        """Calls a function with each name, until it gives something else than None."""
        for name in list(self._group._it.keys())[startidx:]:
            answer = func(name.encode(), *([self.get_info(name)] if info else []))
            if answer is not None:
                return answer
        return None

    def visit(self, func, *, idx_type=0, order=0, obj_name=b".", lapl=None, info=False):
        """The same for all names below the group."""
        return self._group.visit_links(lambda name: func(name.encode(), *([self.get_info(name)] if info else [])))


def _link_order(group):
    """The flags about the order of the names of a group."""
    from .h5p import CRT_ORDER_INDEXED, CRT_ORDER_TRACKED

    _, _, messages = _native._describe(group._it.file, group._it.ref.address)
    flags = next((data[1] for kind, _, data in messages if kind == 0x02), 0)
    return (CRT_ORDER_TRACKED if flags & 1 else 0) | (CRT_ORDER_INDEXED if flags & 2 else 0)
