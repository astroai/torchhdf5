"""What tables have in them, for files of programs that have more than numbers: MATLAB, pandas and AnnData."""

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

# How many of these are how many seconds.
UNITS = {
    "ns": (10**9, 1),
    "us": (10**6, 1),
    "ms": (10**3, 1),
    "s": (1, 1),
    "min": (1, 60),
    "h": (1, 60 * 60),
    "D": (1, 24 * 60 * 60),
}


class Table(dict):
    """Columns of the same length by their names: tensors, lists of texts, `Categories` or `Times`.

    `index` says what the rows are called, like a column, or is None. If rows have several names, it is a dict of columns.
    `index_name` is its name, if it has one.
    """

    def __init__(self, columns=(), index=None, *, index_name=None, rows=None):
        columns = list(columns.items() if hasattr(columns, "items") else columns)
        super().__init__(columns)
        if len(self) < len(columns):
            names = [name for name, _ in columns]
            twice = next(name for name in names if names.count(name) > 1)
            raise ValueError(f"this table has two columns with the name {twice!r}")
        self.index, self.index_name = index, index_name
        if rows is None:
            some = next(iter(self.values()), index)
            some = next(iter(some.values()), None) if isinstance(some, dict) else some
            rows = 0 if some is None else len(some)
        self.rows = rows

    def tensor(self, *names, dtype="float32"):
        """Some columns of numbers side by side, or all of them: a tensor with a row for each row of the table."""
        columns = [self[name] for name in names] if names else list(self.values())
        for name, column in zip(names or self, columns):
            if not hasattr(column, "reshape"):
                raise TypeError(f"the column {name!r} has no numbers. Say the names of the columns that you want")
        columns = [column.reshape(self.rows, -1) for column in columns]
        if hasattr(columns[0], "permute"):
            import torch

            dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
            columns = neighbours(columns)
            shape = self.rows, sum(column.shape[1] for column in columns)
            out, at = torch.empty(shape, dtype=dtype, device=columns[0].device), 0
            for column in columns:
                out[:, at : at + column.shape[1]] = column
                at += column.shape[1]
            return out
        if hasattr(columns[0], "at"):
            import jax.numpy as library
        else:
            import numpy as library
        return library.concatenate([column.astype(dtype) for column in columns], 1)

    def __repr__(self):
        return f"<Table of {self.rows} rows: {', '.join(map(str, self))}>"


def neighbours(columns):
    """The same columns of PyTorch, but those that lie side by side in memory as one part, which is quicker to copy."""
    found = []
    for column in columns:
        last = found[-1] if found else None
        if (
            last is not None
            and last.dtype == column.dtype
            and last.stride() == column.stride() == (column.stride(0), 1)
            and last.untyped_storage().data_ptr() == column.untyped_storage().data_ptr()
            and last.storage_offset() + last.shape[1] == column.storage_offset()
        ):
            found[-1] = last.as_strided((len(last), last.shape[1] + column.shape[1]), last.stride())
        else:
            found.append(column)
    return found


class Categories:
    """Texts or numbers of which many are the same. `names[codes[i]]` is entry `i`, which is missing if the code is -1.

    `codes` is a tensor, and can be the labels for a classifier. `is_ordered` says whether the names have an order, such
    as small, medium and large.
    """

    __slots__ = ("codes", "is_ordered", "names")

    def __init__(self, codes, names, is_ordered=False):
        self.codes, self.names, self.is_ordered = codes, names, is_ordered

    def __len__(self):
        return len(self.codes)

    def __getitem__(self, i):
        """The name of one entry, or some of the entries."""
        codes = self.codes[i]
        if getattr(codes, "ndim", 0):
            return Categories(codes, self.names, self.is_ordered)
        return self.names[int(codes)] if codes >= 0 else None

    def tolist(self):
        """The name of each entry."""
        names = [*self._listed_names(), None]  # which is also the one with the number -1
        return _each(self.codes.tolist(), names.__getitem__)

    def _listed_names(self):
        return self.names.tolist() if hasattr(self.names, "tolist") else self.names

    def __repr__(self):
        return f"<Categories: {len(self)} entries with {len(self.names)} names>"


def categories(codes, names, is_ordered):
    """The same from a file, which can be damaged."""
    if len(codes) and not -1 <= int(codes.min()) <= int(codes.max()) < len(names):
        raise OSError(f"there are {len(names)} names of categories, and numbers of others")
    return Categories(codes, names, is_ordered)


class Times:
    """Points in time, or lengths of time.

    `values` is a tensor of numbers as the file has them, and `unit` says what they count: "ns", "us", "ms", "s", "min", "h" or "D".
    They begin at `begin`, a `datetime`, which is None for lengths of time. `zone` is the name of a time zone, or
    None if the file does not say it.
    """

    __slots__ = ("begin", "unit", "values", "zone")

    def __init__(self, values, unit, begin=datetime(1970, 1, 1), zone=None):
        self.values, self.unit, self.begin, self.zone = values, unit, begin, zone

    def __len__(self):
        return len(self.values)

    def __getitem__(self, i):
        return Times(self.values[i], self.unit, self.begin, self.zone)

    def tolist(self):
        """Each of them as a `datetime` or `timedelta`, to the microsecond, or as None if it is missing."""
        count, seconds = UNITS[self.unit]
        zone = None if self.zone is None else ZoneInfo(self.zone)

        def of(value):
            if value != value or value == -(1 << 63):
                return None
            # A float has more digits for what is over than for all of it.
            whole = int(value // 1)
            length = timedelta(microseconds=whole * seconds * 10**6 // count)
            if value != whole:
                length += timedelta(microseconds=(value - whole) * (seconds * 10**6 / count))
            if self.begin is None:
                return length
            if zone is None:
                return self.begin + length
            return (self.begin.replace(tzinfo=UTC) + length).astimezone(zone)

        return _each(self.values.tolist(), of)

    def __repr__(self):
        kind = "lengths of time" if self.begin is None else f"times since {self.begin}"
        return f"<Times: {len(self)} {kind} in {self.unit}{f', {self.zone}' if self.zone else ''}>"


def _each(value, work):
    """The same for each part of a list of lists."""
    return [_each(part, work) for part in value] if isinstance(value, list) else work(value)
