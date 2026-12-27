"""What the axes of a dataset are: their names, and the datasets that say what is where along them."""


class Axes:
    """The axes of a dataset. `dataset.dims[0]` is the first one.

    >>> spectra.dims[1].label
    'wavelength'
    >>> spectra.dims[1][0][...]          # the first dataset that belongs to this axis
    """

    def __init__(self, dataset):
        self._dataset = dataset

    def __len__(self):
        return self._dataset.ndim

    def create_scale(self, scale, name=""):
        """The same as `scale.make_scale(name)`."""
        scale.make_scale(name)

    def __getitem__(self, axis):
        if not -len(self) <= axis < len(self):
            raise IndexError(f"axis {axis} of a dataset with {len(self)}")
        return Axis(self._dataset, axis % len(self))

    def __iter__(self):
        return (self[axis] for axis in range(len(self)))

    def __repr__(self):
        return f"<Axes {[axis.label for axis in self]} of {self._dataset.name}>"


class Axis:
    """One axis. Its scales are datasets that say what is where along it, such as times or wavelengths. They come by their
    number or their name."""

    def __init__(self, dataset, axis):
        self._dataset, self._axis = dataset, axis

    @property
    def label(self):
        labels = self._dataset.attrs.get("DIMENSION_LABELS")
        return (labels[self._axis] or "") if labels else ""

    @label.setter
    def label(self, label):
        self._dataset._set_label(self._axis, label)

    def attach_scale(self, scale):
        """Says that a dataset of the same file has what is where along this axis."""
        self._dataset._attach_scale(self._axis, scale)

    def detach_scale(self, scale):
        """Takes that back."""
        self._dataset._detach_scale(self._axis, scale)

    def values(self):
        """The datasets that belong to this axis."""
        lists = self._dataset.attrs.get("DIMENSION_LIST")
        return [one.open() for one in lists[self._axis] or []] if lists else []

    def items(self):
        """Their names, each with the dataset."""
        return [(scale.attrs.get("NAME") or "", scale) for scale in self.values()]

    def keys(self):
        """The names that they got from `make_scale`."""
        return [name for name, _ in self.items()]

    def __getitem__(self, key):
        if isinstance(key, str):
            for name, scale in self.items():
                if name == key:
                    return scale
            raise KeyError(key)
        return self.values()[key]

    def __len__(self):
        return len(self.values())

    def __iter__(self):
        return iter(self.keys())

    def __repr__(self):
        return f"<Axis {self._axis} of {self._dataset.name}: {self.label!r}, {self.keys()}>"
