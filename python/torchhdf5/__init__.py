"""Reads HDF5 files straight into tensors of PyTorch and JAX, without NumPy and without the HDF5 library.

>>> import torchhdf5 as h5
>>> file = h5.File("data.h5")
>>> file.keys()
['images', 'labels']
>>> images = file["images"]          # nothing is read yet
>>> images[0:32]                     # a tensor
>>> images.read([7, 3, 9], dtype="float32")
"""

from ._native import Array, Attributes, Dataset, File, Group, Reference
from .ragged import Ragged
from .samples import Samples

__all__ = ["Array", "Attributes", "Dataset", "File", "Group", "Ragged", "Reference", "Samples"]
__version__ = "0.1.0"
