"""Files."""

import contextlib
import errno
import io
import itertools
import os
import tempfile
from collections import defaultdict
from threading import RLock
from types import SimpleNamespace
from weakref import WeakSet, WeakValueDictionary, finalize

import torchhdf5

from .. import _native
from .._native import _keep_unchanged
from ._base import text_of
from ._groups import Group
from ._objects import ObjectInFile
from ._types import NAMES
from .h5f import FileID


class H5PYConfig:
    """What is the same for all files."""

    def __init__(self):
        self.track_order = False
        self.mpi = self.ros3 = self.direct_vfd = self.has_native_complex = False
        self.default_file_mode = "r"
        self.swmr_min_hdf5_version = (1, 9, 178)
        self.vds_min_hdf5_version = (1, 9, 233)

    @property
    def complex_names(self):
        """The names of the two parts of complex numbers. A pair with other names is no complex number."""
        return NAMES["complex"]

    @complex_names.setter
    def complex_names(self, names):
        NAMES["complex"] = _pair("complex_names", names)

    @property
    def bool_names(self):
        """What False and True are called."""
        return tuple(name.encode() for name in NAMES["bool"])

    @bool_names.setter
    def bool_names(self, names):
        NAMES["bool"] = tuple(map(text_of, _pair("bool_names", names)))


def _pair(what, names):
    if not isinstance(names, tuple) or len(names) != 2:
        raise TypeError(f"{what} must be a length-2 tuple")
    return names


_config = H5PYConfig()
_numbers = itertools.count(1)


def get_config():
    return _config


class Shared:
    """A file that this process has open, for all that have opened it. The last one that closes it really does."""

    lock = RLock()
    # Those that are open, by the numbers of the device and of the file on it.
    everywhere = defaultdict(WeakSet)

    def __init__(self, native, path=None):
        self.native, self.users = native, 0
        # What it was opened with.
        self.notes = {}
        # An object that gets the bytes in the end, and the file that has them until then.
        self.back = self.temporary = self._descriptor = None
        # What keeps others from changing it.
        self.lock_of_file = None
        # A number for each file. Those that are opened several times keep it.
        self.number = next(_numbers)
        place = None if path is None else _place(path)
        if place is not None:
            with self.lock:
                self.number = next((one.number for one in self.everywhere[place] if one.users), self.number)
                self.everywhere[place].add(self)

    @classmethod
    def of(cls, path):
        """All that are open for a path."""
        place = _place(path)
        return [] if place is None else [one for one in cls.everywhere.get(place, ()) if one.users]

    def flush(self):
        self.native.flush()
        self._give_back()

    def descriptor(self, path):
        """The number that the system has for the file, which stays open for that."""
        if self._descriptor is None:
            flags = os.O_RDWR if self.native.mode == "r+" else os.O_RDONLY
            self._descriptor = os.open(path, flags | getattr(os, "O_BINARY", 0))
        return self._descriptor

    def leave(self):
        with self.lock:
            self.users -= 1
            if self.users:
                return
        try:
            self.native.close()
            self._give_back()
        finally:
            if self._descriptor is not None:
                os.close(self._descriptor)
                self._descriptor = None
            self.back = self.lock_of_file = None
            temporary = self.temporary
            if temporary is not None:
                temporary.close()

    def _give_back(self):
        """Puts the bytes where somebody wants them, if that is no file."""
        back = self.back
        if back is None:
            return
        with open(self.temporary.name, "rb") as file:
            new = file.read()
        back.seek(0)
        back.write(new)
        if hasattr(back, "truncate"):
            back.truncate(len(new))
        if hasattr(back, "flush"):
            back.flush()


def _place(path):
    """Numbers that a file has under all of its names, or None if there is no file."""
    try:
        about = os.stat(path)
    except (OSError, TypeError, ValueError):
        return None
    return about.st_dev, about.st_ino


class Home:
    """An open file, for everything that is in it. It closes when nobody uses it any more."""

    config = _config

    def __init__(self, shared, filename, driver="sec2"):
        self.shared, self.native = shared, shared.native
        self.filename, self.driver = filename, driver
        self.number = shared.number
        self.is_open = True
        # Files to which this one leads.
        self._others = WeakValueDictionary()
        with shared.lock:
            shared.users += 1

    def beside(self, filename, mode=None, swmr=None, locking=None):
        """The home of another file, to which a link leads. It is opened to be changed if this one is.

        Each time it is a new one. If a program closes it, what other links have found there stays open.
        """
        if self.native.mode == "r+" and self.shared.notes["swmr"] and (mode == "r" or swmr is False):
            raise ValueError("a file that others read while it is written opens other files in the same way")
        mode = mode or self.native.mode
        locking = self.shared.notes["locking"] if locking is None else locking
        with self.shared.lock:
            known = self._others.get((filename, mode))
            if known is not None and known.users:
                return Home(known, filename)
        swmr = bool(self.shared.notes["swmr"] if swmr is None else swmr) and mode == "r"
        home = File(filename, mode, swmr=swmr, locking=locking)._home
        self._others[(filename, mode)] = home.shared
        return home

    def close(self):
        if self.is_open:
            self.is_open = False
            self.shared.leave()

    __del__ = close


class File(Group):
    """An HDF5 file, which is its first group too."""

    def __init__(
        self,
        name,
        mode="r",
        driver=None,
        libver=None,
        userblock_size=None,
        swmr=False,
        rdcc_nslots=None,
        rdcc_nbytes=None,
        rdcc_w0=None,
        track_order=None,
        fs_strategy=None,
        fs_persist=False,
        fs_threshold=1,
        fs_page_size=None,
        page_buf_size=None,
        min_meta_keep=0,
        min_raw_keep=0,
        locking=None,
        alignment_threshold=1,
        alignment_interval=1,
        meta_block_size=None,
        *,
        track_times=False,
        **kwds,
    ):
        if isinstance(name, ObjectInFile):
            self._native, self._home = name._owner._native.file, name._owner._home
            return
        mode = {"w-": "x", None: "r"}.get(mode, mode)
        if mode not in ("r", "r+", "a", "w", "x"):
            raise ValueError("Invalid mode; must be one of r, r+, w, w-, x, a")
        if locking not in (None, True, False, "true", "false", "best-effort"):
            raise ValueError(f"Unsupported locking value: {locking}")
        if fs_strategy is not None and fs_strategy not in STRATEGIES:
            raise ValueError("Invalid file space strategy type")
        if fs_strategy is not None and (mode in ("r", "r+") or mode == "a" and os.path.exists(name)):
            raise ValueError("Unable to set file space strategy of an existing file")
        _check_userblock(userblock_size, mode)
        is_object = hasattr(name, "read") and hasattr(name, "seek")
        _check_driver(driver, is_object, kwds)
        is_new = mode in ("w", "x") or mode == "a" and not is_object and not os.path.exists(name)
        if is_new and page_buf_size and fs_strategy != "page":
            raise OSError('Unable to synchronously create file (only files with fs_strategy="page" have pages)')
        in_parts = {"driver": driver, **kwds} if driver in ("family", "split") else {}
        if driver == "family":
            in_parts.setdefault("memb_size", USUAL_PART)
        swmr = bool(swmr) and mode == "r"
        order = _config.track_order if track_order is None else track_order
        new = {"track_order": bool(order), "userblock_size": userblock_size or 0, "libver": _versions(libver)}
        if fs_strategy is not None:
            new |= {"fs_strategy": fs_strategy, "fs_persist": bool(fs_persist), "fs_threshold": fs_threshold}
            new |= {"fs_page_size": fs_page_size} if fs_page_size and fs_strategy == "page" else {}
        # Where new things go, in an old file as well.
        new |= {"alignment_threshold": alignment_threshold, "alignment_interval": alignment_interval}
        new |= {"meta_block_size": meta_block_size}
        new = new if mode != "r" else {}
        path = name if is_object else os.fsdecode(name)
        first = _first_part(path, **in_parts) if in_parts else path
        in_memory = driver == "core" and not kwds.get("backing_store", True)

        def open_it(source, mode):
            # What is missing in a virtual dataset has the fill value, as in h5py.
            choices = {"swmr": swmr, "locking": locking, "other_files": "anywhere", "fill_missing": True}
            # Files without any format are first looked for in the folder where the program is.
            choices["efile_prefix"] = ""
            choices |= in_parts
            start = first if in_parts else source
            is_empty = mode in ("a", "r+") and os.path.exists(start) and os.path.getsize(start) == 0
            return torchhdf5.File(source, mode, "numpy", **choices, **({"track_order": False} if is_empty else new))

        with Shared.lock:
            if is_object and mode == "r":
                shared = Shared(open_it(name, mode))
            elif is_object or in_memory:
                shared = _in_memory(name if is_object else None, path, mode, open_it)
            else:
                shared = _on_disk(first, mode, locking, lambda: open_it(path, mode))
                if swmr and shared.native.mode == "r" and _changes_alone(first, shared.native.userblock_size):
                    raise OSError("Unable to synchronously open file (file is not already open for SWMR writing)")
            self._native = shared.native
            shown = repr(name) if is_object else path
            self._home = Home(shared, shown, driver or ("fileobj" if is_object else "sec2"))
            if not is_object:
                shared.notes.setdefault("first", first)
        for key, value in {"libver": _versions(libver), "swmr": swmr, "locking": locking}.items():
            shared.notes.setdefault(key, value)
        cache = tuple(usual if own is None else own for own, usual in zip((rdcc_nslots, rdcc_nbytes, rdcc_w0), CACHE))
        access = {"cache": (0, *cache), "file_locking": LOCKING[locking]}
        access["alignment"] = alignment_threshold, alignment_interval
        access["meta_block_size"] = 2048 if meta_block_size is None else meta_block_size
        strategy, _, _, page = shared.native._habit
        if page_buf_size and strategy == STRATEGIES["page"]:
            # A program that keeps pages in memory has room for whole ones, and for one at least.
            access["page_buffer_size"] = max(page_buf_size // page, 1) * page, min_meta_keep, min_raw_keep
        if driver == "family":
            access["fapl_family"] = kwds.get("memb_size", USUAL_PART), None
        shared.notes.setdefault("access", access)
        if userblock_size and self.userblock_size != userblock_size:
            self.close()
            raise ValueError(f"Requested userblock size ({userblock_size}) does not match that of the file")

    @classmethod
    def in_memory(cls, file_image=None, **kwargs):
        """A file that is only in memory. `file_image` are the bytes of one."""
        return cls(io.BytesIO(file_image or b""), kwargs.pop("mode", "r+" if file_image else "w"), **kwargs)

    _low = FileID

    @property
    def filename(self):
        """Its path, as whoever opened it has given it."""
        return self._home.filename

    @property
    def driver(self):
        """How its bytes are read. The name for a file whose numbers are in another one is that of h5py."""
        return "unknown" if self._home.driver == "split" else self._home.driver

    @property
    def mode(self):
        """ "r", or "r+" if it can be changed."""
        return self._it.mode

    @property
    def libver(self):
        """The versions of HDF5 for which it was opened."""
        return self._home.shared.notes["libver"]

    @property
    def userblock_size(self):
        """So many bytes in front of it belong to whoever uses it."""
        return self._it.userblock_size

    @property
    def meta_block_size(self):
        return self._home.shared.notes["access"]["meta_block_size"]

    @property
    def swmr_mode(self):
        """Whether others read it while it is written."""
        return self._home.shared.notes["swmr"]

    @swmr_mode.setter
    def swmr_mode(self, value):
        if not value:
            raise ValueError("It is not possible to forcibly switch SWMR mode off.")
        if self.mode == "r":
            raise ValueError("a file that is open to read cannot begin to write")
        try:
            self._it.share()
        except ValueError as error:
            raise RuntimeError(f"Unable to start swmr writing ({error})") from None
        self._home.shared.notes["swmr"] = True

    @property
    def file(self):
        return self

    def flush(self):
        """Writes what is in memory to the file."""
        self._it  # It is an error if the file is closed.  # noqa: B018
        self._home.shared.flush()

    def close(self):
        """Closes the file. Nothing of it can be used after that."""
        home = getattr(self, "_home", None)
        if home is not None:
            home.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def __repr__(self):
        if not self:
            return "<Closed HDF5 file>"
        return f'<HDF5 file "{os.path.basename(self.filename)}" (mode {self.mode})>'


# How many chunks the HDF5 library would keep for each dataset, how many bytes, and which of them go first.
CACHE = (8191, 1 << 23, 0.75)
# How a file can use its room.
STRATEGIES = {"fsm": 0, "page": 1, "aggregate": 2, "none": 3}
# How many bytes are in each part of a family.
USUAL_PART = 2**31 - 1
# Whether a file is locked, and whether it is fine if the system cannot do that.
LOCKING = {None: (True, True), "best-effort": (True, True)}
LOCKING |= {True: (True, False), "true": (True, False), False: (False, False), "false": (False, False)}


def _on_disk(path, mode, locking, open_it):
    """A file with a path. If this process has it open already, both are the same one."""
    if os.name == "nt" and os.path.isdir(path):
        # Windows does not say that it is a folder, and neither does h5py there.
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)
    known = Shared.of(path)
    if known and mode == "w":
        text = "Unable to synchronously create file (unable to truncate a file which is already open)"
        raise OSError(errno.EBUSY, text, path)
    if mode == "a" and os.path.exists(path) and not os.access(path, os.W_OK):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)
    writer = next((one for one in known if one.native.mode == "r+"), None)
    if writer is None or mode == "x":
        what = "create" if mode in ("w", "x") else "open"
        try:
            # While a file is open to read, nobody can change it.
            has_lock = mode == "r" and LOCKING[locking][0] and "://" not in path
            lock = _keep_unchanged(path) if has_lock else None
            shared = Shared(open_it(), path)
        except BlockingIOError as error:
            text = f"unable to lock file, errno = {error.errno}, error message = '{os.strerror(error.errno)}'"
            raise BlockingIOError(error.errno, f"Unable to synchronously {what} file ({text})") from None
        except OSError as error:
            if "while_written=True" not in str(error):
                raise
            use = "write" if mode == "r" else "write/SWMR write"
            text = f"file is already open for {use} (may use <h5clear file> to clear file consistency flags)"
            raise OSError(f"Unable to synchronously open file ({text})") from None
        shared.lock_of_file = lock
        return shared
    before = writer.notes["locking"]
    if locking is not None and before is not None and locking != before:
        raise OSError(errno.EBUSY, "Unable to synchronously open file (file locking flag values don't match)", path)
    return writer


def _changes_alone(path, start):
    """Whether the file says that a program changes it and does not want others to read it meanwhile."""
    with open(path, "rb") as file:
        file.seek(start)
        head = file.read(12)
    return head[8] >= 3 and head[11] & 0b101 == 1


class _Temporary:
    """A file that goes away with this object. Windows lets nobody else open one of `NamedTemporaryFile`."""

    def __init__(self, folder, content):
        descriptor, self.name = tempfile.mkstemp(".h5", dir=folder)
        self.close = finalize(self, _remove, self.name, os.getpid())
        with open(descriptor, "wb") as file:
            file.write(content)


def _remove(path, process):
    if os.getpid() == process:
        with contextlib.suppress(OSError):
            os.remove(path)


def _in_memory(back, path, mode, open_it):
    """A file that nobody else sees, for a file that is only in memory."""
    folder = "/dev/shm" if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK) else None
    before = b""
    if back is not None:
        back.seek(0)
        before = b"" if mode == "w" else back.read()
        back.seek(0)
        back.write(before)
    elif mode in ("r", "r+") or mode == "a" and os.path.exists(path):
        with open(path, "rb") as file:
            before = file.read()
    if mode == "x" and before:
        raise FileExistsError(errno.EEXIST, "Unable to synchronously create file (there is something in it)", path)
    temporary = _Temporary(folder, before)
    shared = Shared(open_it(temporary.name, "w" if not before else "r+" if mode == "a" else mode))
    shared.back, shared.temporary = back, temporary
    return shared


def _check_userblock(size, mode):
    if not size:
        return
    if mode in ("r", "r+"):
        raise ValueError("User block may only be specified when creating a file")
    try:
        size = int(size)
    except (TypeError, ValueError):
        raise ValueError("User block size must be an integer") from None
    if size < 512 or size & (size - 1):
        raise ValueError("User block size must be a power of 2 and at least 512")


def _check_driver(driver, is_object, options):
    known = {None: (), "sec2": (), "stdio": (), "fileobj": ("fileobj",), "ros3": None}
    known["core"] = ("backing_store", "block_size")
    known |= {"family": ("memb_size",), "split": ("meta_ext", "raw_ext")}
    if driver in ("mpio", "direct"):
        raise NotImplementedError(f"the driver {driver!r}")
    if driver not in known:
        raise ValueError(f"Unknown driver type {driver!r}")
    if is_object != (driver == "fileobj") and (is_object and driver is not None or driver == "fileobj"):
        raise ValueError("Driver must be 'fileobj' for file-like object if specified.")
    wrong = [name for name in options if known[driver] is not None and name not in known[driver]]
    if wrong:
        raise TypeError(f"File() got an unexpected keyword argument {wrong[0]!r}")


def _first_part(path, driver, meta_ext="-m.h5", **_):
    """The file with the beginning, if there are several."""
    if driver == "split":
        end = text_of(meta_ext)
        return end.replace("%s", path) if "%s" in end else path + end
    try:
        return path % 0
    except (TypeError, ValueError):
        raise OSError("Unable to synchronously open file (file names not unique)") from None


VERSIONS = ("earliest", "v108", "v110", "v112", "v114", "v200")


def _versions(libver):
    if libver is None:
        return "earliest", VERSIONS[-1]
    libver = (libver, "latest") if isinstance(libver, str) else tuple(libver)
    libver = tuple(VERSIONS[-1] if one == "latest" else one for one in libver)
    if len(libver) != 2 or any(one not in VERSIONS for one in libver):
        raise ValueError(f"Invalid library version bounds {libver!r}")
    return libver


def is_hdf5(fname):
    """Whether there is an HDF5 file with this name, or in an object that is open."""
    if hasattr(fname, "read"):
        at = fname.tell()
        try:
            fname.seek(0)
            head = fname.read(8)
        finally:
            fname.seek(at)
        return head == b"\x89HDF\r\n\x1a\n"
    return _native.is_hdf5(os.fsdecode(fname))


version = SimpleNamespace(
    version="3.16.0",
    version_tuple=(3, 16, 0, "", "", ""),
    hdf5_version="2.0.0",
    hdf5_version_tuple=(2, 0, 0),
    hdf5_built_version_tuple=(2, 0, 0),
    api_version="1.8",
    info="torchhdf5 in place of h5py",
)
