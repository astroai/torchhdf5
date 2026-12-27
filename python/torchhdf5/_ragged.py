"""Lists of different lengths, as tensors that lie next to each other."""

from array import array
from itertools import accumulate, chain, pairwise


class Ragged:
    """List `i` has the entries of `values` from `offsets[i]` to `offsets[i + 1]`.

    `values` is a tensor, or a list or dict of what the lists have. `shape` says how the lists are arranged: mostly it is
    one axis with their number.
    """

    __slots__ = ("offsets", "shape", "values")

    def __init__(self, values, offsets, shape=None):
        self.values = values
        self.offsets = offsets
        self.shape = (len(offsets) - 1,) if shape is None else tuple(shape)

    @classmethod
    def of(cls, parts):
        """Puts lists of different lengths together: tensors with one axis, `bytes`, or lists of Python.

        >>> h5.save("photos.h5", {"jpeg": h5.Ragged.of([path.read_bytes() for path in paths])})
        """
        parts = list(parts)
        offsets = array("q", accumulate(map(len, parts), initial=0))
        kinds = {type(part) for part in parts}
        if kinds <= {bytes, bytearray, memoryview}:
            return cls(memoryview(b"".join(parts)), offsets)
        if kinds <= {list, tuple}:
            return cls(list(chain.from_iterable(parts)), offsets)
        if len(kinds) > 1:
            raise TypeError(f"these lists have different types: {sorted(kind.__name__ for kind in kinds)}")
        shape = next((part.shape for part in parts if len(part.shape) != 1), None)
        if shape is not None:
            raise ValueError(f"each list needs exactly one axis, and one of them has the shape {tuple(shape)}")
        if len({part.dtype for part in parts}) > 1:
            raise TypeError("the numbers in these lists have different types")
        kind = kinds.pop()
        if hasattr(parts[0], "new_tensor"):
            import torch

            return cls(torch.cat(parts), torch.tensor(offsets, dtype=torch.int64))
        if kind.__module__.startswith("numpy"):
            import numpy

            return cls(numpy.concatenate(parts), numpy.array(offsets))
        import jax

        return cls(jax.numpy.concatenate(parts), offsets)

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        if isinstance(i, slice):
            start, stop, step = i.indices(len(self))
            if step != 1 or len(self.shape) != 1:
                raise IndexError("only lists that follow each other can be taken out, one or some at a time")
            offsets = self.offsets[start : max(start, stop) + 1]
            part = slice(int(offsets[0]), int(offsets[-1]))
            first = offsets[0]
            offsets = array("q", (at - first for at in offsets)) if isinstance(offsets, array) else offsets - first
            return Ragged(_part(self.values, part, True), offsets, (len(offsets) - 1,))
        if not -len(self) <= i < len(self):
            raise IndexError(f"list {i} of {len(self)}")
        i %= len(self)
        part = slice(int(self.offsets[i]), int(self.offsets[i + 1]))
        return _part(self.values, part)

    def __iter__(self):
        if hasattr(self.values, "split_with_sizes"):  # PyTorch makes all parts with one call
            return iter(self.values.split_with_sizes(self.offsets.diff().tolist()))
        return (_part(self.values, slice(start, end)) for start, end in pairwise(self.offsets.tolist()))

    def to_nested(self):
        """The lists as a nested tensor of PyTorch, without a copy."""
        import torch

        return torch.nested.nested_tensor_from_jagged(self.values, self.offsets)

    def __repr__(self):
        return f"Ragged({len(self)} lists, values={self.values!r})"


def _part(values, part, together=False):
    if isinstance(values, dict):
        return {name: _part(value, part, together) for name, value in values.items()}
    if isinstance(values, Ragged) and not together:
        return [values[i] for i in range(part.start, part.stop)]
    return values[part]
