"""The low-level functions about files."""

import builtins
import io
import os
from collections import namedtuple

from ._objects import owner_of
from .h5fd import CORE, DRIVERS, FAMILY, MULTI
from .h5g import GroupID

ACC_RDONLY, ACC_RDWR, ACC_TRUNC, ACC_EXCL, ACC_SWMR_WRITE, ACC_SWMR_READ = 0, 1, 2, 4, 32, 64
SCOPE_LOCAL, SCOPE_GLOBAL = range(2)
CLOSE_DEFAULT, CLOSE_WEAK, CLOSE_SEMI, CLOSE_STRONG = range(4)
OBJ_FILE, OBJ_DATASET, OBJ_GROUP, OBJ_DATATYPE, OBJ_ATTR, OBJ_ALL, OBJ_LOCAL = 1, 2, 4, 8, 16, 31, 32
UNLIMITED = (1 << 64) - 1
LIBVER_EARLIEST, LIBVER_V18, LIBVER_V110, LIBVER_V112, LIBVER_V114, LIBVER_V200 = range(6)
LIBVER_LATEST = LIBVER_V200
FILE_IMAGE_OPEN_RW = 1
FSPACE_STRATEGY_FSM_AGGR, FSPACE_STRATEGY_PAGE, FSPACE_STRATEGY_AGGR, FSPACE_STRATEGY_NONE = range(4)

PageStats = namedtuple("PageStats", ["meta", "raw"])
PageBufStats = namedtuple("PageBufStats", ["accesses", "hits", "misses", "evictions", "bypasses"])

# The versions of the library, by the names that `File` has for them.
VERSIONS = {"earliest": 0, "v108": 1, "v110": 2, "v112": 3, "v114": 4, "v200": 5}


class FileID(GroupID):
    """A file. It is its first group too."""

    @property
    def name(self):
        return os.fsencode(self._owner.filename)

    @property
    def _notes(self):
        return self._owner._home.shared.notes

    def _path(self):
        """Where its bytes are."""
        shared = self._owner._home.shared
        return shared.notes["first"] if shared.temporary is None else shared.temporary.name

    def get_filesize(self):
        """How many bytes it has. If its numbers are in another file, the first ones of these have a very high place."""
        self._owner.flush()
        return self._owner._it._size

    def get_file_image(self):
        """All bytes of the file."""
        self._owner.flush()
        if self._owner._home.driver in ("family", "split"):
            raise RuntimeError("Unable to get file image (not supported for files in several parts)")
        with builtins.open(self._path(), "rb") as file:
            return file.read()

    def get_vfd_handle(self, fapl=None):
        """The number that the system has for the open file."""
        if self._owner._home.driver in ("family", "split"):
            raise RuntimeError("Unable to get vfd handle (the file is in several parts)")
        return self._owner._home.shared.descriptor(self._path())

    def get_intent(self):
        """Whether it can be changed, as flags."""
        if self._owner.mode == "r":
            return ACC_RDONLY | (ACC_SWMR_READ if self._owner.swmr_mode else 0)
        return ACC_RDWR | (ACC_SWMR_WRITE if self._owner.swmr_mode else 0)

    def get_freespace(self):
        """How many bytes of it are free, as far as somebody knows."""
        return self._owner._it._free_room

    def get_access_plist(self):
        from .h5p import PropFAID

        found, notes = PropFAID(), self._notes
        found._values["driver"] = DRIVERS.get(self._owner._home.driver)
        found._values["libver_bounds"] = tuple(VERSIONS[name] for name in self._owner.libver)
        found._values.update(notes["access"])
        return found

    def get_create_plist(self):
        from .h5p import PropFCID, _group_settings

        found = PropFCID()
        found._values.update(_group_settings(self._owner)._values)
        found._values["userblock"] = self._owner.userblock_size
        *room, found._values["file_space_page_size"] = self._owner._it._habit
        found._values["file_space_strategy"] = tuple(room)
        return found

    def start_swmr_write(self):
        self._owner.swmr_mode = True

    def reopen(self):
        from ._files import File

        return File(self).id

    # --- what the HDF5 library keeps in memory, and this does not ---

    def get_mdc_hit_rate(self):
        return 0.0

    def get_mdc_size(self):
        return 0, 0, 0, 0

    def reset_mdc_hit_rate_stats(self):
        """Nothing is counted."""

    def get_mdc_config(self):
        from .h5ac import CacheConfig

        return self._notes.get("mdc_config") or CacheConfig()

    def set_mdc_config(self, config):
        self._notes["mdc_config"] = config

    def get_page_buffering_stats(self):
        return PageBufStats(*[PageStats(0, 0)] * 5)

    reset_page_buffering_stats = reset_mdc_hit_rate_stats


def _options(fapl):
    """The arguments of `File` for some settings."""
    if fapl is None:
        return {}
    names, options = {number: name for name, number in VERSIONS.items()}, {}
    if "libver_bounds" in fapl._values:
        options["libver"] = tuple(names[number] for number in fapl._values["libver_bounds"])
    if fapl._values.get("driver") == FAMILY:
        options |= {"driver": "family", "memb_size": fapl.get_fapl_family()[0]}
    if fapl._values.get("driver") == MULTI:
        options |= {"driver": "split", **fapl._values["fapl_split"]}
    if fapl._values.get("driver") == CORE:
        options |= {"driver": "core", "backing_store": fapl.get_fapl_core()[1]}
    if "page_buffer_size" in fapl._values:
        size, structures, numbers = fapl._values["page_buffer_size"]
        options |= {"page_buf_size": size, "min_meta_keep": structures, "min_raw_keep": numbers}
    if "alignment" in fapl._values:
        options["alignment_threshold"], options["alignment_interval"] = fapl._values["alignment"]
    if "meta_block_size" in fapl._values:
        options["meta_block_size"] = fapl._values["meta_block_size"]
    if "file_locking" in fapl._values:
        options["locking"] = bool(fapl._values["file_locking"][0])
    return options


def open(name, flags=ACC_RDWR, fapl=None):
    """Opens a file that is there."""
    from ._files import File

    if fapl is not None and "file_image" in fapl._values:
        return open_file_image(fapl._values["file_image"], flags)
    mode = "r+" if flags & ACC_RDWR else "r"
    file = File(os.fsdecode(name), mode, swmr=bool(flags & ACC_SWMR_READ), **_options(fapl))
    if flags & ACC_SWMR_WRITE:
        file.swmr_mode = True
    return file.id


def create(name, flags=ACC_TRUNC, fcpl=None, fapl=None):
    """Makes a new file. With ACC_EXCL there may be none with this name."""
    from ._files import STRATEGIES, File
    from .h5p import CRT_ORDER_TRACKED

    options = _options(fapl)
    if fcpl is not None:
        options["userblock_size"] = fcpl.get_userblock() or None
        options["track_order"] = bool(fcpl.get_link_creation_order() & CRT_ORDER_TRACKED)
        strategy, keep, least = fcpl.get_file_space_strategy()
        options |= {"fs_strategy": next(name for name, number in STRATEGIES.items() if number == strategy)}
        options |= {"fs_persist": keep, "fs_threshold": least, "fs_page_size": fcpl.get_file_space_page_size()}
    return File(os.fsdecode(name), "x" if flags & ACC_EXCL else "w", **options).id


def open_file_image(image, flags=0):
    """Opens the bytes of a file."""
    from ._files import File

    return File(io.BytesIO(image), "r+" if flags & FILE_IMAGE_OPEN_RW else "r").id


def flush(obj, scope=SCOPE_LOCAL):
    owner_of(obj).file.flush()


def is_hdf5(name):
    from ._files import is_hdf5

    return is_hdf5(name)


def get_name(obj):
    return os.fsencode(owner_of(obj).file.filename)


def mount(loc, name, fid):
    raise NotImplementedError("files that are mounted into others. External links lead to other files")


def unmount(loc, name):
    raise NotImplementedError("files that are mounted into others")


def get_obj_count(where=OBJ_ALL, types=OBJ_ALL):
    """How many files are open, or whether this one is. Other objects are not counted."""
    from ._files import Shared

    if not isinstance(where, int):
        return int(bool(types & OBJ_FILE) and where.valid)
    homes = sum(shared.users for some in list(Shared.everywhere.values()) for shared in some)
    return homes if types & OBJ_FILE else 0


def get_obj_ids(where=OBJ_ALL, types=OBJ_ALL):
    raise NotImplementedError("a list of all objects that are open")


__all__ = [name for name in dir() if not name.startswith("_") and name not in ("io", "os", "namedtuple", "path_of")]
