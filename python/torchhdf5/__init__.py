"""Reads HDF5 files straight into tensors of PyTorch and JAX, and writes them, without NumPy and without the HDF5 library.

>>> import torchhdf5 as h5
>>> file = h5.File("data.h5")
>>> file.keys()
['images', 'labels']
>>> images = file["images"]          # nothing is read yet
>>> images[0:32]                     # a tensor
>>> images.read([7, 3, 9], dtype="float32")
>>> h5.save("new.h5", {"images": tensor, "names": ["one", "two"]}, compression="gzip")
"""

from ._anndata import load_anndata
from ._axes import Axes, Axis
from ._decoded import Decoded
from ._filters import forget_filter, load_filters, register_filter
from ._frames import load_frame
from ._keras import keras_layers, load_keras
from ._matlab import MatlabObject, load_matlab
from ._models import load_model, save_model
from ._native import (
    UNLIMITED,
    Array,
    Attributes,
    Dataset,
    Datatype,
    ExternalLink,
    File,
    Group,
    HardLink,
    Reference,
    SoftLink,
    VirtualLayout,
    VirtualSource,
    Writer,
    is_hdf5,
    join,
    keep_unpacked,
)
from ._ragged import Ragged
from ._samples import Each, Samples
from ._sparse import SparseRows
from ._tables import Categories, Table, Times
from ._whole import load, save

__all__ = [
    "Array",
    "Attributes",
    "Axes",
    "Axis",
    "Categories",
    "Dataset",
    "Datatype",
    "Decoded",
    "Each",
    "ExternalLink",
    "File",
    "Group",
    "HardLink",
    "MatlabObject",
    "Ragged",
    "Reference",
    "Samples",
    "SoftLink",
    "SparseRows",
    "Table",
    "Times",
    "UNLIMITED",
    "VirtualLayout",
    "VirtualSource",
    "Writer",
    "forget_filter",
    "is_hdf5",
    "join",
    "keep_unpacked",
    "keras_layers",
    "load",
    "load_anndata",
    "load_filters",
    "load_frame",
    "load_keras",
    "load_matlab",
    "load_model",
    "register_filter",
    "save",
    "save_model",
]
__version__ = "0.1.0"
