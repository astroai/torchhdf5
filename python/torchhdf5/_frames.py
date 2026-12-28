"""Tables that pandas has written with `DataFrame.to_hdf` or `HDFStore`."""

import io
import math
import pickle
import struct
import warnings

from ._native import File, Group, _steadily, _type_of
from ._tables import UNITS, Categories, Table, Times, categories


def load_frame(path, name=None, *, columns=None, rows=slice(None), library="torch", **options):
    """A table that pandas has written with `DataFrame.to_hdf` or `HDFStore`, as a `Table`. `name` is its name in the file,
    which only a file with several tables needs. `columns` is a list of the columns that you want, and `rows` a slice.

    Columns of numbers are tensors, those with text are lists, and the others are `Categories` or `Times`. A `Series` is a
    table with one column. Both formats of pandas are there, "fixed" and "table". Pandas keeps text in the format "fixed",
    and some names, as pickles, which can run any program when Python opens them. Here, they only give texts and numbers, and
    anything else in them is an error.

    `library` is "torch", "jax" or "numpy", and the other `options` are those of `File`.
    """
    if library not in ("torch", "jax", "numpy"):
        raise ValueError('library is "torch", "jax" or "numpy"')
    with File(path, library=library, **options) as file:
        return _steadily([file], lambda: frame(file, name, columns, rows))


def frame(file, name, columns, rows):
    if name is None:
        names = list(frames(file))
        if len(names) != 1:
            raise ValueError(f"which one of these tables? {names}" if names else "pandas has written no table into it")
        name = names[0]
    group = file[name]
    kind = group.attrs.get("pandas_type")
    if kind is None:
        raise ValueError(f"{name} is nothing that pandas has written")
    try:
        return whole_table(group, columns, rows) if "table" in group else fixed(group, kind, columns, rows)
    except (AttributeError, IndexError, KeyError, TypeError, struct.error) as error:
        raise OSError(f"{name} is not what pandas writes: {error!r}") from error


def frames(group, path=""):
    """The paths of all tables."""
    for name, thing in group.items():
        if isinstance(thing, Group):
            if "pandas_type" in thing.attrs:
                yield f"{path}{name}"
            else:
                yield from frames(thing, f"{path}{name}/")


# The format "fixed" has a dataset for all columns of the same type.


def fixed(group, kind, wanted, rows):
    if kind == "series":
        index, name = axis(group, "index", rows)
        title = unpickled(group.attrs.get("name"))
        return Table({"values" if title is None else title: values(group["values"], rows)}, index, index_name=name)
    if kind != "frame":
        raise NotImplementedError(f"pandas has written a {kind!r} here, and only tables and series are known")
    order = listed(axis(group, "axis0")[0])
    if len({*order}) != len(order):
        raise ValueError("some columns of this table have the same name")
    order = chosen(order, wanted)
    index, index_name = axis(group, "axis1", rows)
    columns = {}
    for i in range(group.attrs["nblocks"]):
        names = listed(axis(group, f"block{i}_items")[0])
        if not {*names} & {*order}:
            continue
        found = values(group[f"block{i}_values"], rows)
        for j, name in enumerate(names):
            columns[name] = found if isinstance(found, list) else found[:, j]
    return Table({name: columns[name] for name in order}, index, index_name=index_name)


def chosen(names, wanted):
    """The columns that someone wants."""
    if wanted is None:
        return names
    missing = [name for name in wanted if name not in names]
    if missing:
        raise ValueError(f"no column {missing[0]!r}. There are {names}")
    return list(wanted)


def axis(group, name, rows=slice(None)):
    """What the rows or columns are called, and what that is called."""
    if group.attrs.get(f"{name}_variety") == "multi":
        found = {}
        for i in range(group.attrs[f"{name}_nlevels"]):
            level, codes = group[f"{name}_level{i}"], group[f"{name}_label{i}"]
            title = unpickled(level.attrs.get("name"))
            found[i if title is None else title] = categories(values(codes, rows), values(level), False)
        return found, None
    return values(group[name], rows), unpickled(group[name].attrs.get("name"))


def listed(names):
    """Names of columns as values of Python."""
    if isinstance(names, dict):
        return list(zip(*(one.tolist() for one in names.values())))
    return names.tolist() if hasattr(names, "tolist") else names


def values(dataset, rows=slice(None)):
    """What is in a dataset of the format "fixed"."""
    about = dict(dataset.attrs.items())
    kind = about.get("value_type") or about.get("kind") or ""
    is_turned = about.get("transposed") != 1
    if "shape" in about:  # an array without elements, for which the file has another shape
        found = dataset[...].reshape(-1)[:0].reshape(unpickled(about["shape"]))
        found = turned(found) if is_turned and found.ndim > 1 else found
    elif about.get("PSEUDOATOM") == "object":
        found = unpickled(bytes(dataset._plain()[0]))
        if not isinstance(found, Values):
            raise OSError(f"{dataset.name} has no array of values")
        return (found.T if is_turned else found)[rows]
    elif is_turned and dataset.ndim > 1:
        found = turned(dataset[...])[rows]
    else:
        found = dataset[rows]
        if isinstance(found, list):
            missing = about.get("nan_rep")
            return [None if text == missing else text for text in found] if missing else found
    if kind == "bool" or is_bool(dataset):
        return found != 0
    if about.get("index_class") == "period":
        warnings.warn("the rows are called after periods of time, of which only the numbers are here", stacklevel=5)
    return dated(found, kind, unpickled(about.get("tz")))


def turned(found):
    return found.transpose(0, 1) if hasattr(found, "permute") else found.T


def dated(found, kind, zone):
    """Numbers, or the times for which they stand."""
    for name, begin in ("datetime64", {}), ("timedelta64", {"begin": None}):
        if kind.startswith(name):
            unit = kind.removeprefix(name).strip("[]").split(",")[0] or "ns"
            if unit not in UNITS:
                raise NotImplementedError(f"times in the unit {unit!r}")
            return Times(found, unit, zone=zone, **begin)
    return found


def is_bool(dataset):
    """Whether these are bits for the HDF5 library, which is how PyTables writes True and False."""
    return _type_of(dataset)[0] & 15 == 4


# The format "table" is one dataset with a record for each row.


def whole_table(group, wanted=None, rows=slice(None)):
    about = dict(group.attrs.items())
    records = group["table"]
    fields, facts = records[rows], dict(records.attrs.items())
    more = unpickled(about.get("info")) or {}
    missing = about.get("nan_rep")
    missing = "nan" if missing is None or unpickled(missing) is None else missing
    found = {}
    for field in fields:
        if field == "index":
            continue
        names = unpickled(facts.get(f"{field}_kind"))
        column, extra = fields[field], more.get(field, {})
        kind, zone = facts.get(f"{field}_dtype", ""), extra.get("tz")
        if kind == "bool":
            column = column != 0
        elif facts.get(f"{field}_meta") == "category":
            names_of = next(iter(whole_table(group[f"meta/{field}/meta"]).values()))
            column = categories(column.reshape(-1), names_of, bool(extra.get("ordered")))
        for j, name in enumerate(names if isinstance(names, list) else [names]):
            if isinstance(column, Categories):
                found[name] = column
            elif isinstance(column, list):
                texts = [row[j] if isinstance(row, list) else row for row in column]
                found[name] = [None if text == facts.get(f"{field}_nan_rep", missing) else text for text in texts]
            else:
                found[name] = dated(column[:, j] if column.ndim > 1 else column, kind, zone)
    order = unpickled(about["non_index_axes"])[0][1] if about.get("non_index_axes") else list(found)
    levels = unpickled(about.get("levels"))
    if isinstance(levels, list):  # the rows have several names, which are columns in the file
        index = {name: found.pop(name) for name in levels}
        return Table({name: found[name] for name in chosen([n for n in order if n in found], wanted)}, index)
    column = fields["index"]
    said = more.get("index", {})
    index_name = said.get("index_name")
    index = dated(column, facts.get("index_kind", ""), said.get("tz"))
    index = index != 0 if facts.get("index_kind") == "bool" else index
    order = [name for name in order if name in found] or [*found]  # a `Series` has no order
    return Table({name: found[name] for name in chosen(order, wanted)}, index, index_name=index_name)


# Pickles without the danger of them: nothing that they name is ever imported or called.


class Unknown:
    """Something in a pickle that is not needed, such as how far the dates of an index are apart."""

    def __init__(self, *_, **__):
        pass

    def __call__(self, *_, **__):
        return Unknown()

    def __setstate__(self, state):
        pass


class Values:
    """An array of NumPy with values of Python. A part of it is a list."""

    def __init__(self, *_):
        self.shape, self.items = (0,), []

    def __setstate__(self, state):
        _, self.shape, dtype, _, content = state
        self.items = content if isinstance(content, list) else numbers(dtype, content)
        if math.prod(self.shape) != len(self.items):
            raise pickle.UnpicklingError("an array has another number of values than its shape says")

    def tolist(self):
        return self.items

    @property
    def T(self):
        turned = Values()
        columns = self.shape[-1]
        turned.items = [value for column in range(columns) for value in self.items[column::columns]]
        turned.shape = self.shape[::-1]
        return turned

    def __getitem__(self, key):
        """The values of `rows`, or of the column of `rows, column`."""
        if isinstance(key, slice):
            if len(self.shape) == 1:
                return [None if value != value else value for value in self.items[key]]
            some = Values()
            columns = self.shape[1]
            some.items = [
                value for row in range(self.shape[0])[key] for value in self.items[row * columns : (row + 1) * columns]
            ]
            some.shape = len(some.items) // max(columns, 1), columns
            return some
        rows, column = key
        return [None if value != value else value for value in self.items[column :: self.shape[1]][rows]]


class Type:
    """A type of NumPy."""

    def __init__(self, name, *_):
        self.name, self.order = name, "<"

    def __setstate__(self, state):
        self.order = state[1]


def numbers(dtype, bytes):
    """Numbers of NumPy as those of Python."""
    letters = {"b1": "?", "i1": "b", "i2": "h", "i4": "i", "i8": "q", "u1": "B", "u2": "H", "u4": "I", "u8": "Q"}
    letters |= {"f2": "e", "f4": "f", "f8": "d"}
    if getattr(dtype, "name", None) not in letters:
        raise pickle.UnpicklingError("numbers of an unknown type")
    letter = letters[dtype.name]
    order = ">" if dtype.order == ">" else "<"
    return [one for (one,) in struct.iter_unpack(order + letter, bytes)]


def part_of(owner, name):
    """`ZoneInfo._unpickle`, which makes a time zone of its name."""
    return first if owner is first and name == "_unpickle" else Unknown()


def first(value="UTC", *_):
    return value


KNOWN = {
    ("numpy.core.multiarray", "_reconstruct"): Values,
    ("numpy", "ndarray"): Values,
    ("numpy", "dtype"): Type,
    ("numpy.core.multiarray", "scalar"): lambda dtype, bytes=b"": numbers(dtype, bytes)[0],
    ("codecs", "encode"): lambda text, _="latin1": text.encode("latin1"),
    ("builtins", "getattr"): part_of,
    ("zoneinfo", "ZoneInfo"): first,
    ("pytz", "_p"): first,
    ("pytz", "_UTC"): first,
}


# The one of `pickle` in C takes gigabytes of memory if a damaged file asks it to.
class Unpickler(pickle._Unpickler):
    def find_class(self, module, name):
        module = {"__builtin__": "builtins", "_codecs": "codecs"}.get(module, module).replace(
            "numpy._core", "numpy.core"
        )
        return KNOWN.get((module, name), Unknown)

    def persistent_load(self, _):
        return Unknown()


def unpickled(value):
    """What an attribute of PyTables stands for: it is a pickle, unless it is a plain text or number."""
    if not isinstance(value, (str, bytes)):
        return value
    if isinstance(value, str):
        if not value.endswith("."):
            return value
        value = value.encode()
    if not value.endswith(b"."):
        return value
    try:
        return Unpickler(io.BytesIO(value)).load()
    except (
        pickle.UnpicklingError,
        ValueError,
        IndexError,
        KeyError,
        EOFError,
        TypeError,
        AttributeError,
        struct.error,
    ):
        return value.decode(errors="replace")
