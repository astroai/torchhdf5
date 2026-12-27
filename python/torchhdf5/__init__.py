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

from ._native import Array, Attributes, Dataset, File, Group, Reference, Writer, join, keep_unpacked
from .keras import keras_layers, load_keras
from .models import load_model, save_model
from .ragged import Ragged
from .samples import Each, Samples
from .whole import load, save

__all__ = [
    "Array",
    "Attributes",
    "Dataset",
    "Each",
    "File",
    "Group",
    "Ragged",
    "Reference",
    "Samples",
    "Writer",
    "join",
    "keep_unpacked",
    "keras_layers",
    "load",
    "load_keras",
    "load_model",
    "save",
    "save_model",
]
__version__ = "0.1.0"
