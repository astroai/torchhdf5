"""Sparse matrices, of which a file only has the numbers that are not 0."""

from array import array
from bisect import bisect_right

from ._native import Dataset
from ._samples import listed


class SparseRows:
    """The rows of a sparse matrix in a file, for example the cells of AnnData or of 10x Genomics. Nothing is read before
    you ask for some of them, and they come as whole rows, with a 0 wherever the file has nothing.

    >>> cells = h5.SparseRows(file["X"])
    >>> cells[0:32]                             # a tensor with a column for each gene
    >>> cells.read([7, 3, 9], dtype="float32")
    >>> samples = h5.Samples(counts=cells, label=file["obs/cell_type/codes"], dtypes={"counts": "float32"})

    `matrix` is a group with the datasets `data`, `indices` and `indptr`, in which the numbers of a row lie next to each
    other. `columns` is a list of columns if you do not want all of them.
    """

    def __init__(self, matrix, *, columns=None):
        by_rows, (rows, count) = layout(matrix)
        if not by_rows:
            raise ValueError(
                f"the numbers of a column lie next to each other in {matrix.name}, not those of a row. So single rows "
                "take as long as all of them. Read all of it with load_anndata"
            )
        self.data, self.places = matrix["data"], matrix["indices"]
        self.ends = whole_numbers(matrix["indptr"])
        if len(self.ends) != rows + 1 or self.ends[0] != 0 or self.ends[-1] != len(self.data):
            raise OSError(f"the rows of {matrix.name} do not end where they should")
        self.columns, self.new = count, None
        if columns is not None:
            chosen = [int(column) for column in listed(columns)]
            new = array("q", [-1]) * count
            for i, column in enumerate(chosen):
                if not -count <= column < count or new[column] >= 0:
                    raise IndexError(f"column {column} of {count}, or it is there twice")
                new[column] = i
            self.new = new, len(chosen)

    @property
    def shape(self):
        """The number of rows and columns."""
        return len(self), self.columns if self.new is None else self.new[1]

    @property
    def dtype(self):
        """The type of the numbers in the file."""
        return self.data.dtype

    @property
    def nbytes(self):
        """How much memory all rows would need."""
        return len(self) * self.shape[1] * (self.data.nbytes // max(1, len(self.data)))

    def __len__(self):
        return len(self.ends) - 1

    def read(self, rows=slice(None), dtype=None):
        """Some rows: a number, a slice, or a list of numbers in any order. `dtype` is the type of the tensor."""
        is_one = hasattr(rows, "__index__") and not getattr(rows, "ndim", 0)
        starts, stops = self._ends(slice(rows, rows + 1 or None) if is_one else rows)
        if is_one and len(starts) != 1:
            raise IndexError(f"row {rows} of {len(self)}")
        found = self._spread(starts, stops, dtype)
        return found[0] if is_one else found

    __getitem__ = read

    def sparse(self, rows=slice(None), dtype=None):
        """The same as a sparse matrix of the library, which has all columns: CSR for PyTorch."""
        if self.new is not None:
            raise ValueError("a sparse matrix has all columns, so do not say which ones you want")
        starts, stops = self._ends(rows)
        values = self.data.ranges(starts, stops, dtype=dtype).values
        places = self.places._plain().ranges(starts, stops, dtype="int64")
        return sparse(values, places.values, places.offsets, (len(starts), self.columns), by_rows=True)

    def _ends(self, rows):
        """Where these rows start and end in the file."""
        if isinstance(rows, slice):
            start, stop, step = rows.indices(len(self))
            if step == 1:
                return self.ends[start : max(start, stop)], self.ends[start + 1 : max(start, stop) + 1]
            rows = range(start, stop, step)
        rows = array("q", listed(rows))
        if any(not -len(self) <= row < len(self) for row in rows):
            raise IndexError(f"there are only {len(self)} rows")
        rows = [row % len(self) for row in rows]
        return array("q", map(self.ends.__getitem__, rows)), array("q", [self.ends[row + 1] for row in rows])

    def _spread(self, starts, stops, dtype):
        device = self.data._device
        if device is None:
            return self.data._spread(self.places, starts, stops, self.columns, self.new, dtype)
        return self._spread_there(starts, stops, dtype, device)

    def _spread_there(self, starts, stops, dtype, device):
        """The same on a GPU, which gets the few numbers, and not all of the zeros."""
        import torch

        values = self.data.ranges(starts, stops, dtype=dtype)
        places = self.places.ranges(starts, stops, dtype="int64").values
        if len(places) and not 0 <= places.min() <= places.max() < self.columns:
            raise OSError(f"a sparse matrix with {self.columns} columns has a number outside of them")
        rows = torch.arange(len(starts), device=device).repeat_interleave(values.offsets.to(device).diff())
        values = values.values
        if self.new is not None:
            places = torch.tensor(self.new[0], device=device)[places]
            rows, values, places = (part[places >= 0] for part in (rows, values, places))
        out = torch.zeros(len(starts), self.shape[1], dtype=values.dtype, device=device)
        return out.index_put_((rows, places), values, accumulate=True)

    def _spans(self, rows):
        """All rows in pieces of about so many, which are quick to read at once."""
        chunks = self.data.chunks
        spans, start = [], 0
        while start < len(self):
            end = min(start + rows, len(self))
            if chunks and end < len(self):
                # The last one is in the same chunk as the ones before.
                chunk = max(1, self.ends[end] // chunks[0]) * chunks[0]
                if chunk <= self.ends[start]:
                    chunk = (self.ends[start] // chunks[0] + 1) * chunks[0]
                end = min(max(bisect_right(self.ends, chunk) - 1, start + 1), len(self))
            spans.append((start, end))
            start = end
        return spans

    def __repr__(self):
        return f"<SparseRows of {self.data.name}: shape {self.shape}, {self.dtype}>"


def layout(matrix):
    """Whether the numbers of a row lie next to each other, not those of a column, and the shape."""
    about = matrix.attrs
    kind = about.get("encoding-type") or about.get("h5sparse_format")
    shape = about.get("shape", about.get("h5sparse_shape"))
    if kind is not None and shape is not None:
        if kind not in ("csr", "csc", "csr_matrix", "csc_matrix"):
            raise ValueError(f"{matrix.name} is no sparse matrix, but {kind}")
        return kind.startswith("csr"), tuple(map(int, shape))
    if not all(isinstance(matrix.get(name), Dataset) for name in ("data", "indices", "indptr", "shape")):
        raise ValueError(f"{matrix.name} has not all that a sparse matrix needs: data, indices, indptr and its shape")
    # 10x Genomics has a column for each cell, and writes one column after the other. That is a row for each cell here.
    columns, rows = whole_numbers(matrix["shape"])
    return True, (rows, columns)


def whole_numbers(dataset):
    """A list of whole numbers, all of which are in memory."""
    found = array("q")
    found.frombytes(memoryview(dataset._plain().read(dtype="int64")).cast("B"))
    return found


def sparse(values, inside, ends, shape, *, by_rows):
    """A matrix whose rows, or whose columns, have `values` at the places `inside`. Row `i` begins at `ends[i]`. These two
    are arrays of no library with 64 bits, which JAX does not have without a setting."""
    if hasattr(values, "is_floating_point"):
        import torch

        make = torch.sparse_csr_tensor if by_rows else torch.sparse_csc_tensor
        ends, inside = (torch.from_dlpack(part).to(values.device) for part in (ends, inside))
        # Without the check, places outside of the matrix are read and written without a question.
        try:
            return make(ends, inside, values, shape, check_invariants=True)
        except RuntimeError:
            pass
        # In some files, the numbers of a row are in any order, and PyTorch has that only in the format COO.
        try:
            outside = torch.arange(len(ends) - 1, device=ends.device).repeat_interleave(ends.diff())
            places = torch.stack([outside, inside] if by_rows else [inside, outside])
            matrix = torch.sparse_coo_tensor(places, values, shape, check_invariants=True).coalesce()
        except RuntimeError as error:
            raise OSError(f"this is no sparse matrix: {error}") from error
        return matrix.to_sparse_csr() if by_rows else matrix.to_sparse_csc()
    if hasattr(values, "at"):
        import numpy as np
        from jax.experimental.sparse import BCOO

        ends, inside = np.asarray(ends), np.asarray(inside)
        lengths = np.diff(ends)
        if (lengths < 0).any() or len(inside) != ends[-1] or len(ends) != shape[not by_rows] + 1 or ends[0]:
            raise OSError("the rows of a sparse matrix do not end where they should")
        outside = np.repeat(np.arange(len(lengths)), lengths)
        places = np.stack([outside, inside] if by_rows else [inside, outside], 1)
        if ((places < 0) | (places >= shape)).any():
            raise OSError("a sparse matrix has numbers outside of its shape")
        return BCOO((values, places.astype("int32" if max(shape) < 1 << 31 else "int64")), shape=tuple(shape))
    from scipy import sparse

    try:
        matrix = (sparse.csr_array if by_rows else sparse.csc_array)((values, inside, ends), shape=tuple(shape))
        matrix.check_format()
    except ValueError as error:
        raise OSError(f"this is no sparse matrix: {error}") from error
    return matrix
