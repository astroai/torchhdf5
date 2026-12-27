"""What h5py has, on top of torchhdf5: the same classes and functions, and the same arrays of NumPy.

>>> import torchhdf5.h5py as h5py

This is for programs that are written for h5py, and expect exactly what it gives: arrays, `bytes`, structured arrays, and
its errors. For libraries that import h5py themselves, `install` puts this in its place:

>>> import torchhdf5.h5py
>>> torchhdf5.h5py.install()
>>> import anndata                   # which uses torchhdf5 now

It needs NumPy. What is new here is better written with `torchhdf5` itself, which gives tensors.
"""

import math
import os
import sys
from functools import wraps
from threading import RLock
from types import ModuleType

from .._native import UNLIMITED
from . import _attrs, _base, _dataset, _dims, _files, _groups, _new, _types, _virtual
from ._attrs import AttributeManager
from ._base import Empty, H5pyDeprecationWarning, H5pyWarning, HLObject
from ._dataset import Dataset, MultiBlockSlice
from ._files import File, get_config, is_hdf5, version
from ._groups import Datatype, ExternalLink, Group, HardLink, SoftLink
from ._types import (
    Reference,
    RegionReference,
    check_complex_dtype,
    check_dtype,
    check_enum_dtype,
    check_opaque_dtype,
    check_ref_dtype,
    check_string_dtype,
    check_vlen_dtype,
    complex_compat_dtype,
    enum_dtype,
    opaque_dtype,
    ref_dtype,
    regionref_dtype,
    special_dtype,
    string_dtype,
    vlen_dtype,
)
from ._virtual import VirtualLayout, VirtualSource

__version__ = version.version


def register_driver(name, set_fapl):
    raise NotImplementedError("drivers of the HDF5 library")


unregister_driver = register_driver


def registered_drivers():
    return frozenset({"core", "fileobj", "ros3", "sec2", "stdio"})


# h5py does one thing at a time, and some programs take part in that. Nothing here has to wait for others.
_phil = RLock()
if hasattr(os, "register_at_fork"):
    # In a new process, no lock may belong to a thread that is not there.
    for _lock in (_phil, _files.Shared.lock):
        os.register_at_fork(before=_lock.acquire, after_in_parent=_lock.release, after_in_child=_lock.release)


def _with_phil(work):
    @wraps(work)
    def locked(*args, **named):
        with _phil:
            return work(*args, **named)

    return locked


def _module(name, **parts):
    """A module of h5py that some programs import, with what they want from it."""
    module = ModuleType(f"{__name__}.{name}")
    vars(module).update(parts)
    return module


def _some(module, *names):
    return {name: getattr(module, name) for name in names}


_DTYPES = [name for name in vars(_types) if name.endswith("_dtype")] + ["check_dtype", "special_dtype", "string_info"]
h5 = _module(
    "h5", get_config=get_config, get_libversion=lambda: version.hdf5_version_tuple, H5PYConfig=_files.H5PYConfig
)
h5t = _module("h5t", **_some(_types, *_DTYPES))
h5r = _module("h5r", Reference=Reference, RegionReference=RegionReference)
h5s = _module("h5s", UNLIMITED=UNLIMITED)
h5py_warnings = _module("h5py_warnings", H5pyWarning=H5pyWarning, H5pyDeprecationWarning=H5pyDeprecationWarning)
_objects = _module("_objects", phil=_phil, with_phil=_with_phil)
_selector = _module("_selector", MultiBlockSlice=MultiBlockSlice)
filters = _module(
    "filters",
    decode=("gzip", "shuffle", "fletcher32", "lzf", "szip", "scaleoffset", "nbit"),
    encode=("gzip", "shuffle", "fletcher32", "lzf"),
    Gzip=_new.Gzip,
    FilterRefBase=_new.FilterRefBase,
    guess_chunk=_dataset.guess_chunk,
)
vars(_base).update(phil=_phil, with_phil=_with_phil, is_hdf5=is_hdf5, product=math.prod)
_hl = _module(
    "_hl",
    __path__=[],
    attrs=_attrs,
    base=_base,
    dataset=_dataset,
    dims=_dims,
    files=_files,
    group=_groups,
    datatype=_groups,
    vds=_virtual,
    filters=filters,
)


def install():
    """Puts this in the place of h5py for everything that is imported after this."""
    if "h5py" in sys.modules and sys.modules["h5py"] is not sys.modules[__name__]:
        raise RuntimeError("h5py is imported already. install() has to come before that")
    sys.modules["h5py"] = sys.modules[__name__]
    for name in ("h5", "h5t", "h5r", "h5s", "_hl", "_objects", "_selector", "h5py_warnings"):
        sys.modules[f"h5py.{name}"] = globals()[name]
    for name in ("attrs", "base", "dataset", "dims", "files", "group", "datatype", "vds", "filters"):
        sys.modules[f"h5py._hl.{name}"] = getattr(_hl, name)
    sys.modules["h5py.version"] = version


__all__ = [
    "AttributeManager",
    "Dataset",
    "Datatype",
    "Empty",
    "ExternalLink",
    "File",
    "Group",
    "HLObject",
    "HardLink",
    "MultiBlockSlice",
    "Reference",
    "RegionReference",
    "SoftLink",
    "UNLIMITED",
    "VirtualLayout",
    "VirtualSource",
    "check_complex_dtype",
    "check_dtype",
    "check_enum_dtype",
    "check_opaque_dtype",
    "check_ref_dtype",
    "check_string_dtype",
    "check_vlen_dtype",
    "complex_compat_dtype",
    "enum_dtype",
    "filters",
    "get_config",
    "h5",
    "h5r",
    "h5s",
    "h5t",
    "install",
    "is_hdf5",
    "opaque_dtype",
    "ref_dtype",
    "regionref_dtype",
    "register_driver",
    "registered_drivers",
    "special_dtype",
    "string_dtype",
    "unregister_driver",
    "version",
    "vlen_dtype",
]
