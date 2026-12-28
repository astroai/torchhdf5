"""Filters that torchhdf5 does not have itself: functions of Python, and plugins that somebody wrote for the HDF5 library."""

import contextlib
import ctypes
import os
import sys
import threading
from importlib.machinery import EXTENSION_SUFFIXES, PathFinder

from . import _native


def register_filter(number, decode=None, encode=None, *, prepare=None, name=None):
    """Teaches this process the filter with a number, which stands in the files that use it.

    `decode(data, options, size)` gets the bytes of a chunk, the numbers that the dataset has for the filter, and how many
    bytes the elements of the chunk need, and it returns those bytes. `encode(data, options)` is the way back. If it returns
    None, the chunk stays as it is. Without one of them, there is only reading or only writing.

    New datasets get the filter with `compression=number, compression_opts=options`, or with `compression=name`.
    `prepare(options, dtype, chunks)` returns the options that the dataset gets, for filters that want to know something about
    the elements. The type is what NumPy calls it, such as "<f4".

    The functions can run on several threads at once. What torchhdf5 can read or write itself, it still does itself.
    """
    if decode is None and encode is None:
        raise TypeError("a filter needs a function `decode`, or `encode`, or both")
    if prepare is not None:
        given = prepare

        def prepare(options, dtype, chunks, message):
            return given(options, dtype, chunks)

    _native._register_filter(number, f"filter {number}" if name is None else name, decode, encode, prepare)


def forget_filter(number):
    """Forgets a filter that somebody registered or loaded. The answer is whether there was one."""
    return _native._register_filter(number)


def load_filters(path):
    """Loads filters that were written in C for the HDF5 library: one file, or all of a folder. Returns their numbers and names.

    Nobody has to call it for a folder in `HDF5_PLUGIN_PATH`, or for the package hdf5plugin once it is imported. Their filters
    are loaded when something needs them.
    """
    path = os.fspath(path)
    plugins = [Plugin.load(path)] if not os.path.isdir(path) else list(_plugins(path))
    if plugins == [None]:
        raise ValueError(f"{path} is no filter for the HDF5 library")
    for plugin in plugins:
        plugin.register()
    return {plugin.number: plugin.name for plugin in plugins}


# --- Plugins ---

# Where the HDF5 library looks for them.
folders = os.environ.get("HDF5_PLUGIN_PATH", "/usr/local/hdf5/lib/plugin").split(os.pathsep)


def _search(number):
    """Looks for a filter that nobody has registered."""
    if os.environ.get("HDF5_PLUGIN_PRELOAD") == "::":
        # This is how people tell the HDF5 library that it must not load anything.
        return None
    known = list(folders)
    package = getattr(sys.modules.get("hdf5plugin"), "__file__", None)
    if package is not None:
        known.append(os.path.join(os.path.dirname(package), "plugins"))
    for folder in known:
        for plugin in _plugins(folder):
            if plugin.number == number:
                return plugin.name, *plugin.functions()
    return None


_native._search_filters(_search)


def _plugins(folder):
    """The plugins in a folder. Other files are none of our business."""
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return
    for name in names:
        path = os.path.join(folder, name)
        if any(part in ("so", "dylib", "dll") for part in name.split(".")[1:]) and os.path.isfile(path):
            try:
                plugin = Plugin.load(path)
            except OSError:
                # It is for another machine, or something that it needs is missing.
                continue
            if plugin is not None:
                yield plugin


class FilterClass(ctypes.Structure):
    """What a plugin says about itself, which is `H5Z_class2_t` in C."""

    # The functions need the ids of the HDF5 library for a list of properties, a type and a shape.
    SetUp = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64)
    Run = ctypes.CFUNCTYPE(
        ctypes.c_size_t,
        ctypes.c_uint,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_uint),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_void_p),
    )
    _fields_ = [
        ("version", ctypes.c_int),
        ("number", ctypes.c_int),
        ("can_encode", ctypes.c_uint),
        ("can_decode", ctypes.c_uint),
        ("name", ctypes.c_char_p),
        ("can_apply", SetUp),
        ("set_local", SetUp),
        ("run", Run),
    ]


REVERSE, OPTIONAL = 0x0100, 1


class Plugin:
    """A filter that was written in C for the HDF5 library."""

    _loaded = {}

    def __init__(self, address, library=None):
        self.address, self.library = address, library
        self.it = FilterClass.from_address(address)
        if self.it.version != 1 or not 0 < self.it.number < 65536 or not self.it.run:
            raise ValueError("this is no filter, or one of another time")
        self.number, self.name = self.it.number, (self.it.name or b"").decode(errors="replace")

    @classmethod
    def load(cls, path):
        """The filter in a file, or None if there is none."""
        path = os.path.realpath(path)
        if path not in cls._loaded:
            meet_hdf5()
            library = ctypes.CDLL(path)
            try:
                kind, info = library.H5PLget_plugin_type, library.H5PLget_plugin_info
            except AttributeError:
                cls._loaded[path] = None
                return None
            info.restype = ctypes.c_void_p
            address = info() if kind() == 0 else None
            cls._loaded[path] = cls(address, library) if address else None
        return cls._loaded[path]

    def register(self):
        return _native._register_filter(self.number, self.name, *self.functions())

    def functions(self):
        """What `register_filter` needs."""
        encode, decode = self.encode if self.it.can_encode else None, self.decode if self.it.can_decode else None
        return decode, encode, self.prepare if self.it.set_local or self.it.can_apply else None

    def decode(self, data, options, size):
        found = self._run(REVERSE, data, options)
        if found is None:
            raise ValueError("it cannot undo a chunk")
        return found

    def encode(self, data, options):
        return self._run(0, data, options)

    def _run(self, flags, data, options):
        # The filter gets memory that it can exchange for other memory, as with `realloc`.
        memory = ctypes.c_void_p(libc.malloc(max(len(data), 1)))
        if not memory:
            raise MemoryError
        ctypes.memmove(memory, data, len(data))
        room = ctypes.c_size_t(len(data))
        options = (ctypes.c_uint * max(len(options), 1))(*options), len(options)
        try:
            # The HDF5 library never runs two at once, so some filters cannot do that.
            with lock():
                size = self.it.run(flags, options[1], options[0], len(data), ctypes.byref(room), ctypes.byref(memory))
            return ctypes.string_at(memory, size) if size > 0 else None
        finally:
            libc.free(memory)

    def prepare(self, options, dtype, chunks, message):
        """Lets the filter write its options for a new dataset. For that it asks the HDF5 library about the dataset."""
        with lock():
            return HDF5.of(self).options_for(self, options, chunks, message)


class HDF5:
    """The HDF5 library. Only some filters need it, and only for new datasets."""

    _known = None

    def __init__(self, path_or_library):
        found = path_or_library
        self.path, self.library = (None, found) if isinstance(found, ctypes.CDLL) else (found, ctypes.CDLL(found))
        id, size, number = ctypes.c_int64, ctypes.c_size_t, ctypes.c_uint
        pointer = ctypes.c_void_p
        kinds = {
            "H5open": (ctypes.c_int, []),
            "H5Eget_auto2": (ctypes.c_int, [id, pointer, pointer]),
            "H5Eset_auto2": (ctypes.c_int, [id, pointer, pointer]),
            "H5Pcreate": (id, [id]),
            "H5Pset_chunk": (ctypes.c_int, [id, ctypes.c_int, pointer]),
            "H5Pset_filter": (ctypes.c_int, [id, ctypes.c_int, number, size, pointer]),
            "H5Pget_filter_by_id2": (
                ctypes.c_int,
                [id, ctypes.c_int, pointer, pointer, pointer, size, pointer, pointer],
            ),
            "H5Screate_simple": (id, [ctypes.c_int, pointer, pointer]),
            "H5Zfilter_avail": (ctypes.c_int, [ctypes.c_int]),
            "H5Zregister": (ctypes.c_int, [pointer]),
            "H5Zunregister": (ctypes.c_int, [ctypes.c_int]),
            "H5Pclose": (ctypes.c_int, [id]),
            "H5Sclose": (ctypes.c_int, [id]),
            "H5Tclose": (ctypes.c_int, [id]),
        }
        # Its name changed with version 2.
        self.decode_type = getattr(self.library, "H5Tdecode", None) or self.library.H5Tdecode1
        self.decode_type.restype, self.decode_type.argtypes = id, [pointer]
        for name, (answer, arguments) in kinds.items():
            function = getattr(self.library, name)
            function.restype, function.argtypes = answer, arguments
        self.library.H5open()

    @classmethod
    def of(cls, plugin):
        """The library that a filter works with: the one that it was linked with, or that of h5py."""
        if plugin.library is not None and hasattr(plugin.library, "H5Pcreate"):
            return cls(plugin.library)
        if cls._known is None:
            path = hdf5_file()
            if path is None:
                raise ImportError("this filter needs the HDF5 library for new datasets, and h5py has one: install h5py")
            cls._known = cls(path)
        if hasattr(plugin.library, "init_filter"):
            # Those of hdf5plugin are not linked with the library. This tells them where it is.
            plugin.library.init_filter.argtypes = [ctypes.c_char_p]
            plugin.library.init_filter(os.fsencode(cls._known.path))
        return cls._known

    def options_for(self, plugin, options, chunks, message):
        library, number = self.library, plugin.number
        # It would print its errors.
        printer, more = ctypes.c_void_p(), ctypes.c_void_p()
        library.H5Eget_auto2(0, ctypes.byref(printer), ctypes.byref(more))
        library.H5Eset_auto2(0, None, None)
        is_new = library.H5Zfilter_avail(number) <= 0 and library.H5Zregister(plugin.address) >= 0
        shape = (ctypes.c_uint64 * len(chunks))(*chunks)
        plist = library.H5Pcreate(ctypes.c_int64.in_dll(library, "H5P_CLS_DATASET_CREATE_ID_g"))
        space = library.H5Screate_simple(len(chunks), shape, None)
        # The library reads the message about the type behind its number and a version.
        kind = self.decode_type(b"\x03\x00" + message)
        try:
            library.H5Pset_chunk(plist, len(chunks), shape)
            values = (ctypes.c_uint * max(len(options), 1))(*options)
            library.H5Pset_filter(plist, number, OPTIONAL, len(options), values)
            if min(plist, space, kind) < 0:
                raise RuntimeError("the HDF5 library does not know this type")
            if plugin.it.can_apply and plugin.it.can_apply(plist, kind, space) <= 0:
                raise ValueError("it cannot work with chunks of this type or shape")
            if plugin.it.set_local and plugin.it.set_local(plist, kind, space) < 0:
                raise ValueError("it does not want these options, or this type or shape")
            values, count = (ctypes.c_uint * 256)(), ctypes.c_size_t(256)
            if library.H5Pget_filter_by_id2(plist, number, None, ctypes.byref(count), values, 0, None, None) < 0:
                raise RuntimeError("the HDF5 library lost the filter")
            return values[: count.value]
        finally:
            for close, id in (library.H5Tclose, kind), (library.H5Sclose, space), (library.H5Pclose, plist):
                if id >= 0:
                    close(id)
            if is_new:
                library.H5Zunregister(number)
            library.H5Eset_auto2(0, printer, more)


def h5py_file(module):
    """Where h5py has a part that was compiled, if it is installed. It does not get imported."""
    found = PathFinder.find_spec("h5py")
    for folder in (found and found.submodule_search_locations) or ():
        for suffix in EXTENSION_SUFFIXES:
            path = os.path.join(folder, module + suffix)
            if os.path.exists(path):
                return path
    return None


def hdf5_file():
    """Where the HDF5 library of h5py is. A part of h5py leads there, except on Windows."""
    path = h5py_file("h5z")
    if path is None or os.name != "nt":
        return path
    beside = os.path.join(os.path.dirname(path), "hdf5.dll")
    return beside if os.path.exists(beside) else "hdf5"


def meet_hdf5():
    """On Windows, a plugin that is linked with the HDF5 library only loads if that is there already."""
    path = hdf5_file() if os.name == "nt" else None
    if path is not None:
        with contextlib.suppress(OSError):
            ctypes.CDLL(path)


_lock = threading.RLock()


def lock():
    """What keeps others out of the HDF5 library: the lock of h5py, if the program uses it too."""
    return getattr(sys.modules.get("h5py._objects"), "phil", None) or _lock


def _start_again():
    # Another thread may have held it when the process was forked.
    global _lock
    _lock = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_start_again)


class _Libc:
    """`malloc` and `free` of the filters, found when the first one runs."""

    def __getattr__(self, name):
        library = ctypes.CDLL(None) if os.name != "nt" else ctypes.cdll.ucrtbase
        self.malloc, self.free = library.malloc, library.free
        self.malloc.restype, self.malloc.argtypes = ctypes.c_void_p, [ctypes.c_size_t]
        self.free.restype, self.free.argtypes = None, [ctypes.c_void_p]
        return getattr(self, name)


libc = _Libc()
