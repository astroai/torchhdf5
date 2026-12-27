"""The axes of a dataset, as h5py has them."""

from .._axes import Axis


class DimensionProxy:
    """One axis: its label, and the datasets that say what is where along it."""

    def __init__(self, dataset, number):
        self._dataset, self._number = dataset, number
        self._axis = Axis(dataset._it, number)

    @property
    def label(self):
        return self._axis.label

    @label.setter
    def label(self, text):
        self._axis.label = text

    def _wrap(self, native):
        from ._dataset import Dataset

        return Dataset._of(native, self._dataset._home)

    def __iter__(self):
        yield from self.keys()

    def __len__(self):
        return len(self._axis.values())

    def __getitem__(self, item):
        if isinstance(item, int):
            scales = self._axis.values()
            if item >= len(scales):
                raise RuntimeError(f"Unable to synchronously iterate (axis {self._number} has {len(scales)} scales)")
            return self._wrap(scales[item])
        for name, scale in self._axis.items():
            if name == item:
                return self._wrap(scale)
        raise KeyError(item)

    def attach_scale(self, dset):
        self._axis.attach_scale(dset._it)

    def detach_scale(self, dset):
        self._axis.detach_scale(dset._it)

    def items(self):
        return [(name, self._wrap(scale)) for name, scale in self._axis.items()]

    def keys(self):
        return [name for name, _ in self._axis.items()]

    def values(self):
        return [self._wrap(scale) for scale in self._axis.values()]

    def __eq__(self, other):
        return isinstance(other, DimensionProxy) and (self._dataset, self._number) == (other._dataset, other._number)

    def __hash__(self):
        return hash((self._dataset, self._number))

    def __repr__(self):
        if not self._dataset:
            return "<Dimension of closed HDF5 dataset>"
        return f'<"{self.label}" dimension {self._number} of HDF5 dataset at {id(self._dataset._native)}>'


class DimensionManager:
    """All axes of a dataset."""

    def __init__(self, parent):
        self._dataset = parent

    def __getitem__(self, index):
        if index > len(self) - 1:
            raise IndexError("Index out of range")
        return DimensionProxy(self._dataset, index)

    def __len__(self):
        return self._dataset.ndim

    def __iter__(self):
        return (self[number] for number in range(len(self)))

    def create_scale(self, dset, name=""):
        dset.make_scale(name)

    def __repr__(self):
        if not self._dataset:
            return "<Dimensions of closed HDF5 dataset>"
        return f"<Dimensions of HDF5 object at {id(self._dataset._native)}>"
