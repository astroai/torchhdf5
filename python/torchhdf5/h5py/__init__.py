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
import sys
from importlib.machinery import ModuleSpec
from types import ModuleType

from .._native import UNLIMITED
from . import (
    _attrs,
    _base,
    _dataset,
    _dims,
    _errors,
    _files,
    _groups,
    _new,
    _objects,
    _virtual,
    h5a,
    h5ac,
    h5d,
    h5ds,
    h5f,
    h5fd,
    h5g,
    h5i,
    h5l,
    h5o,
    h5p,
    h5pl,
    h5r,
    h5s,
    h5t,
    h5z,
)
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


def _module(name, **parts):
    """A module of h5py that some programs import, with what they want from it."""
    module = ModuleType(f"{__name__}.{name}")
    vars(module).update(parts)
    return module


h5 = _module(
    "h5", get_config=get_config, get_libversion=lambda: version.hdf5_version_tuple, H5PYConfig=_files.H5PYConfig
)
h5py_warnings = _module("h5py_warnings", H5pyWarning=H5pyWarning, H5pyDeprecationWarning=H5pyDeprecationWarning)
_selector = _module("_selector", MultiBlockSlice=MultiBlockSlice)
filters = _module(
    "filters",
    decode=("gzip", "shuffle", "fletcher32", "lzf", "szip", "scaleoffset", "nbit"),
    encode=("gzip", "shuffle", "fletcher32", "lzf", "scaleoffset"),
    Gzip=_new.Gzip,
    FilterRefBase=_new.FilterRefBase,
    guess_chunk=_dataset.guess_chunk,
)
vars(_base).update(phil=_objects.phil, with_phil=_objects.with_phil, is_hdf5=is_hdf5, product=math.prod)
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


# Its modules, by the names that they have in h5py.
_MODULES = {
    **{
        name: globals()[name]
        for name in ("h5", "h5a", "h5ac", "h5d", "h5ds", "h5f", "h5fd", "h5g", "h5i", "h5l", "h5o")
    },
    **{name: globals()[name] for name in ("h5p", "h5pl", "h5r", "h5s", "h5t", "h5z", "h5py_warnings", "version")},
    **{"_hl": _hl, "_errors": _errors, "_objects": _objects, "_selector": _selector},
    **{f"_hl.{name}": module for name, module in vars(_hl).items() if not name.startswith("__")},
}


def install():
    """Puts this in the place of h5py for everything that is imported after this."""
    known = sys.modules.get("h5py")
    if known is not None:
        if getattr(known, "__spec__", None) is not _spec:
            raise RuntimeError("h5py is imported already. install() has to come before that")
        return
    module = ModuleType("h5py", __doc__)
    vars(module).update((name, value) for name, value in globals().items() if not name.startswith("__"))
    # Some programs ask for the version, for the name, or where something is from.
    vars(module).update(__version__=__version__, __all__=__all__, __path__=[], __spec__=_spec)
    sys.modules["h5py"] = module
    for name, part in _MODULES.items():
        sys.modules[f"h5py.{name}"] = part
        for thing in list(vars(part).values()):
            if isinstance(thing, type) and thing.__module__ == part.__name__:
                thing.__module__ = f"h5py.{name}"


_spec = ModuleSpec("h5py", None, is_package=True)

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
    "h5a",
    "h5ac",
    "h5d",
    "h5ds",
    "h5f",
    "h5fd",
    "h5g",
    "h5i",
    "h5l",
    "h5o",
    "h5p",
    "h5pl",
    "h5r",
    "h5s",
    "h5t",
    "h5z",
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
