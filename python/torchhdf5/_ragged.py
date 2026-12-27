"""Lists of different lengths, as tensors that lie next to each other."""

from itertools import pairwise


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

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, i):
        if isinstance(i, slice):
            start, stop, step = i.indices(len(self))
            if step != 1 or len(self.shape) != 1:
                raise IndexError("only lists that follow each other can be taken out, one or some at a time")
            offsets = self.offsets[start : max(start, stop) + 1]
            part = slice(int(offsets[0]), int(offsets[-1]))
            return Ragged(_part(self.values, part, True), offsets - offsets[0], (len(offsets) - 1,))
        if not -len(self) <= i < len(self):
            raise IndexError(f"list {i} of {len(self)}")
        i %= len(self)
        part = slice(int(self.offsets[i]), int(self.offsets[i + 1]))
        return _part(self.values, part)

    def __iter__(self):
        ends = self.offsets.tolist()
        if hasattr(self.values, "split_with_sizes"):  # PyTorch makes all parts with one call
            return iter(self.values.split_with_sizes([end - start for start, end in pairwise(ends)]))
        return (_part(self.values, slice(start, end)) for start, end in pairwise(ends))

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
