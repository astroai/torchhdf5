"""Files that MATLAB has saved with `-v7.3`, which are HDF5 files in which text, cells, tables and so on have a form of
their own."""

import importlib
import re
import struct
import sys
from array import array
from math import prod

from ._native import Dataset, File, Reference, _steadily
from ._sparse import sparse
from ._tables import UNITS, Categories, Table, Times, categories

# Classes of numbers, and the types that they have in PyTorch, JAX and NumPy.
NUMBERS = {"double": "float64", "single": "float32", "logical": "bool"}
NUMBERS.update((f"{sign}int{bits}", f"{sign}int{bits}") for sign in ("", "u") for bits in (8, 16, 32, 64))
# With this number begin the places of objects, whose content is in another part of the file.
MARK = 0xDD000000
# A text of the class `string` that is missing has this length.
MISSING = (1 << 64) - 1
ORDER = "le" if sys.byteorder == "little" else "be"


class MatlabObject(dict):
    """An object of a class of MATLAB for which there is nothing in Python: its properties by their names.

    `kind` is the name of the class.
    """

    def __init__(self, kind, properties=()):
        super().__init__(properties)
        self.kind = kind

    def __repr__(self):
        return f"<MatlabObject {self.kind}: {', '.join(self)}>"


def load_matlab(path, names=None, *, library="torch", squeeze=False, **options):
    """Variables of a file that MATLAB has saved with `-v7.3`, as a dict. `names` says which ones you want, if not all, and
    one name gives that variable without a dict. A name can be a path to a field, such as `"recording/signal"`.

    - Numbers are tensors with the axes as in MATLAB. There, each number is a matrix, so 5 is `tensor([[5.]])`. With
      `squeeze=True`, axes of length 1 go away, and what has only one element is a number.
    - Text is a `str`, or a list of them if it has several rows. An array of the class `string` is a list too.
    - A cell array is a list, and a struct a dict. A matrix of them is a list of rows.
    - A sparse matrix is one of the library, a `table` or a `timetable` is a `Table`, `categorical` is `Categories`,
      `datetime` and `duration` are `Times`, and a `containers.Map` or a `dictionary` is a dict.
    - Any other object is a `MatlabObject` with its properties, and a function is its text.

    `library` is "torch", "jax" or "numpy", and the other `options` are those of `File`.
    """
    if library not in ("torch", "jax", "numpy"):
        raise ValueError('library is "torch", "jax" or "numpy"')
    try:
        file = File(path, library=library, **options)
    except OSError as error:
        if is_older(path):
            raise OSError(f"{path} has been saved without -v7.3, and scipy.io.loadmat reads such files") from error
        raise
    with file:
        return _steadily([file], lambda: variables(file, names, library, squeeze))


def variables(file, names, library, squeeze):
    reader = Reader(file, library, squeeze)
    if names is None:
        names = [name for name in file.keys() if name not in ("#refs#", "#subsystem#")]
    things = [file[name] for name in ([names] if isinstance(names, str) else names)]
    try:
        values = [reader.value(thing) for thing in things]
    except (AttributeError, IndexError, KeyError, TypeError, struct.error) as error:
        raise OSError(f"this is not what MATLAB writes: {error!r}") from error
    return values[0] if isinstance(names, str) else dict(zip(names, values))


def is_older(path):
    """Whether MATLAB has made this file, which is no HDF5 file."""
    try:
        with open(path, "rb") as file:
            return file.read(10) == b"MATLAB 5.0"
    except (OSError, TypeError):
        return False


class Reader:
    """Reads the things in one file."""

    def __init__(self, file, library, squeeze):
        self.file, self.squeeze = file, squeeze
        self.library = importlib.import_module("jax.numpy" if library == "jax" else library)
        self.known = {}  # things to which references lead, by their address
        self.found = None  # what the file says about objects

    def follow(self, reference):
        """What is there where a reference leads."""
        if reference is None:
            return None
        address = reference.address
        if address not in self.known:
            self.known[address] = self  # until it is there
            self.known[address] = self.value(reference.open())
        if self.known[address] is self:
            raise OSError("a cell or a struct in this file has itself as a part, so the file is damaged")
        return self.known[address]

    def value(self, thing):
        """What a dataset or a group stands for."""
        about = dict(thing.attrs.items())
        kind = about.get("MATLAB_class")
        if not isinstance(thing, Dataset):
            return self.group(thing, kind, about)
        if "MATLAB_empty" in about:
            return self.nothing(kind, integers(thing))
        shape = thing.shape[::-1]
        if kind == "char":
            return self.text(content(thing), thing.nbytes // max(1, thing.size), shape)
        if kind == "cell":
            return nested([self.follow(one) for one in flat(thing[...])], shape)
        if about.get("MATLAB_object_decode") == 3 or kind == "uint32" and shape[-1:] == (1,) and thing.size > 4:
            try:
                found = None if str(thing.dtype) == "reference" else self.objects(integers(thing))
            except (AttributeError, IndexError, KeyError, TypeError, ValueError, struct.error) as error:
                raise OSError(f"what this file says about its objects is damaged: {error!r}") from error
            if found is not None:
                return found
            if "MATLAB_object_decode" in about:  # an object of Java or of another program
                saved = thing[...]
                saved = [self.follow(one) for one in flat(saved)] if isinstance(saved, list) else self.numbers(saved)
                return MatlabObject(kind, {"saved": saved})
        return self.numbers(thing[...], kind == "logical")

    def group(self, group, kind, about):
        if "MATLAB_sparse" in about:
            return self.sparse(group, kind, about["MATLAB_sparse"])
        if about.get("MATLAB_object_decode") == 1:  # a function
            text = re.sub(r"^sf%\d+", "", self.value(group["function_handle/function"]))
            return text if text.startswith("@") else f"@{text}"
        if "EnumerationInstanceTag" in group:
            return self.enumeration(group)
        fields = self.fields(about.get("MATLAB_fields")) or group.keys()
        parts = [group[field] for field in fields]
        # An array of structs has a dataset for each field, with references to the values.
        if parts and all(isinstance(part, Dataset) and is_loose(part) for part in parts):
            shape = parts[0].shape[::-1]
            columns = [[self.follow(one) for one in flat(part[...])] for part in parts]
            if any(part.shape[::-1] != shape for part in parts):
                raise OSError(f"{group.name} is an array of structs whose fields have different shapes")
            return nested([dict(zip(fields, row)) for row in zip(*columns)], shape)
        values = dict(zip(fields, map(self.value, parts)))
        return values if kind in (None, "struct") else MatlabObject(kind, values)

    def fields(self, names):
        """The names of the fields of a struct, in the order of MATLAB."""
        if isinstance(names, Reference):  # there are many
            names = names.open()[...]
        return ["".join(one.decode() if isinstance(one, bytes) else one for one in name) for name in names or ()]

    def nothing(self, kind, shape):
        """An array without elements."""
        if kind == "struct" and prod(shape) == 1:
            return {}
        if kind in NUMBERS and prod(shape):
            raise OSError(f"this file is damaged: an array without elements has the shape {shape}")
        if kind == "char":
            return [""] * shape[0] if shape[0] > 1 and prod(shape[2:]) == 1 else ""
        if kind not in NUMBERS:
            return []
        return self.zeros(kind, tuple(shape))

    def zeros(self, kind, shape):
        return self.library.zeros(shape, dtype=getattr(self.library, NUMBERS[kind]))

    def numbers(self, values, is_logical=False):
        """Numbers with the axes of MATLAB, which are the other way round in the file."""
        if isinstance(values, dict):
            values = joined(values["real"], values["imag"])
        if is_logical:
            values = values != 0
        if self.squeeze:
            values = values.squeeze()
            if not values.ndim:
                return values.item()
        axes = tuple(reversed(range(values.ndim)))
        return values.permute(axes) if hasattr(values, "permute") else values.transpose(axes)

    def text(self, bytes, size, shape):
        """Text, whose rows are the first axis."""
        text = bytes.decode({1: "latin-1", 2: f"utf-16-{ORDER}", 4: f"utf-32-{ORDER}"}[size], "surrogatepass")
        rows = shape[0] if shape else 1
        if rows == 1 and prod(shape[2:]) == 1:
            return text
        if len(text) != prod(shape):  # letters that take two places
            text = [bytes[i : i + size].decode(f"utf-16-{ORDER}", "surrogatepass") for i in range(0, len(bytes), size)]
        pages = [text[start : start + rows * shape[1]] for start in range(0, len(text), rows * shape[1])]
        lines = ["".join(page[row::rows]) for page in pages for row in range(rows)]
        lines = [line.encode("utf-16", "surrogatepass").decode("utf-16", "surrogatepass") for line in lines]
        return nested(lines, (rows, *shape[2:]))

    def sparse(self, group, kind, rows):
        ends = group["jc"]._plain().read(dtype="int64")
        columns = group["jc"].size - 1
        if "data" not in group:
            values, inside = self.zeros(kind, (0,)), group["jc"]._plain().read(slice(0), dtype="int64")
        else:
            values, inside = group["data"][...], group["ir"]._plain().read(dtype="int64")
            values = joined(values["real"], values["imag"]) if isinstance(values, dict) else values
            values = values != 0 if kind == "logical" else values
        return sparse(values, inside, ends, (int(rows), columns), by_rows=False)

    # What follows is about objects. MATLAB does not say how it saves them. This is what others have found out, see
    # https://github.com/foreverallama/matio/tree/main/docs.

    def about_objects(self):
        """The names, classes and properties that one part of the file has for all objects."""
        if self.found is None:
            cells = flat(self.file["#subsystem#/MCOS"][...])
            self.found = Objects(content(cells[0].open()), cells[1:])
        return self.found

    def objects(self, numbers):
        """The objects whose places these numbers are, or None if they are only numbers."""
        if numbers[0] != MARK or len(numbers) < 2:
            return None
        axes = numbers[1]
        shape, rest = numbers[2 : 2 + axes], numbers[2 + axes :]
        if len(shape) != axes or len(rest) != prod(shape) + 1:
            return None
        return nested([self.object(number, rest[-1]) for number in rest[:-1]], shape, is_one=True)

    def object(self, number, kind):
        about = self.about_objects()
        if number not in about.known:
            name, places = about.name_of(kind), about.properties(number, kind)
            if name in CLASSES:
                about.known[number], squeeze = None, self.squeeze
                self.squeeze = False
                about.known[number] = CLASSES[name](self, Properties(self, places, self.usual(kind)))
                self.squeeze = squeeze
            else:
                # Objects can know each other.
                about.known[number] = made = MatlabObject(name, self.usual(kind))
                made.update({name: self.property(*place) for name, place in places.items()})
                for more in about.added(number):  # properties that only this object has
                    more = self.object(more, about.numbers[more][0])
                    made[more["Name"]] = more.get("DynamicValue_")
        return about.known[number]

    def usual(self, kind):
        """The properties that a class has if an object says nothing else."""
        about = self.about_objects()
        if kind not in about.usual:
            about.usual[kind] = {}  # until they are there, since they can be objects themselves
            cells = about.cells[-1].open()
            places = flat(cells[...]) if "MATLAB_empty" not in cells.attrs else []
            found = self.follow(places[kind]) if kind < len(places) else None
            about.usual[kind] = found if isinstance(found, dict) else {}
        return about.usual[kind]

    def property(self, how, value):
        """A property is the name of a member of an enumeration, something in a cell, or a small number."""
        about = self.about_objects()
        if how == 0:
            return about.names[value]
        return self.follow(about.cells[value]) if how == 1 else value

    def enumeration(self, group):
        """The names of the members of an enumeration."""
        names, about = integers(group["ValueNames"]), self.about_objects()
        which = group["ValueIndices"]
        return nested([about.names[names[i]] for i in integers(which)], which.shape[::-1], is_one=True)


class Objects:
    """The part of a file that says which objects there are."""

    def __init__(self, bytes, cells):
        version, count = struct.unpack_from("<2I", bytes)
        if not 2 <= version <= 4:
            raise NotImplementedError(f"this file has objects in version {version}, and versions 2 to 4 are known")
        starts = struct.unpack_from("<8I", bytes, 8)
        words = lambda i: struct.unpack_from(f"<{(starts[i + 1] - starts[i]) // 4}I", bytes, starts[i])  # noqa: E731
        # Names have numbers from 1 on.
        self.names = ["", *(name.decode() for name in bytes[40 : starts[0]].split(b"\0")[:count])]
        self.kinds = rows(words(0), 4)
        self.numbers = rows(words(2), 6)
        self.saved, self.plain, self.more = blocks(words(1), 3), blocks(words(3), 3), blocks(words(4), 1)
        self.cells = cells[1:]
        self.known = {}
        self.usual = {}

    def name_of(self, kind):
        space, name = self.kinds[kind][:2]
        return f"{self.names[space]}.{self.names[name]}" if space else self.names[name]

    def properties(self, number, kind):
        """How each property is saved, and where."""
        _, _, _, saved, plain, _ = self.numbers[number]
        found = self.saved[saved] if saved else self.plain[plain]
        return {self.names[name]: (how, value) for name, how, value in rows(found, 3)}

    def added(self, number):
        """The numbers of the objects that say which properties somebody has added to this one."""
        place = self.numbers[number][5]
        return self.more[place] if place < len(self.more) else ()


def rows(words, length):
    return [words[i : i + length] for i in range(0, len(words) - length + 1, length)]


def blocks(words, length):
    """Lists that begin with how many entries they have, each of so many words. All of them have an even number of words."""
    found, at = [], 0
    while at < len(words):
        end = at + 1 + words[at] * length
        found.append(words[at + 1 : end])
        at = end + end % 2
    return found


class Properties:
    """What an object of a known class has."""

    def __init__(self, reader, places, usual):
        self.reader, self.places, self.usual = reader, places, usual

    def __getitem__(self, name):
        return self.reader.property(*self.places[name]) if name in self.places else self.usual[name]

    def get(self, name):
        return self[name] if name in self.places or name in self.usual else None

    def integers(self, name):
        """Whole numbers, which need no tensor."""
        return integers(self.reader.about_objects().cells[self.places[name][1]].open())


def strings(reader, made):
    """An array of the class `string`: how many axes there are and how long they are, how long each text is, and all of them
    one after the other."""
    words = made.integers("any")
    first = 2 + words[1]
    shape = words[2:first]
    begin = first + prod(shape)
    letters, found, at = array("Q", words[begin:]).tobytes(), [], 0
    for length in words[first:begin]:
        if length == MISSING:
            found.append(None)
            continue
        found.append(letters[at : at + 2 * length].decode(f"utf-16-{ORDER}", "surrogatepass"))
        at += 2 * length
    return nested(found, shape, is_one=True)


def times(reader, made):
    """Points in time. MATLAB has them as milliseconds, and in the imaginary part what does not fit into a double."""
    values, zone = made["data"], made.get("tz") or None
    if "complex" in str(values.dtype):
        if (values.imag != 0).any():
            return Times(column(nanoseconds(reader.library, values.real, values.imag)), "ns", zone=zone)
        values = values.real
    return Times(column(values), "ms", zone=zone)


def nanoseconds(library, values, rest):
    """Whole numbers for a sum of milliseconds, and the smallest number for a time that is missing."""
    is_missing = library.isnan(values)
    values, rest = (library.where(is_missing, library.zeros_like(part), part) for part in (values, rest))
    whole = library.round(values)
    rest = library.round((values - whole) * 1e6 + rest * 1e6)
    found = changed(whole, library.int64) * 10**6 + changed(rest, library.int64)
    return library.where(is_missing, library.full_like(found, -(1 << 63)), found)


def lengths_of_time(reader, made):
    return Times(column(made["millis"]), "ms", begin=None)


def categorical(reader, made):
    codes = column(changed(made["codes"], reader.library.int64)) - 1
    names = made["categoryNames"]
    return categories(codes, [names] if isinstance(names, str) else names, is_true(made.get("isOrdinal")))


def table(reader, made):
    about, rows = made["props"], int(made["nrows"].item())
    names = names_of(made["varnames"], about, "VariableNames", "useVariableNames", "Original")
    columns = (as_column(one, rows) for one in made["data"])
    return Table(zip(names, columns, strict=True), made.get("rownames") or None, rows=rows)


def timetable(reader, made):
    about = made["any"]
    rows, times = int(about["numRows"].item()), about["rowTimes"]
    if isinstance(times, dict):  # only the first time and the step from one to the next are there
        times = steps(reader.library, times, rows)
    names = names_of(about["varNames"], about, "varNames", "useVarNames", "Orig")
    return Table(zip(names, (as_column(one, rows) for one in about["data"]), strict=True), times, rows=rows)


def names_of(names, about, name, use, original):
    """The names of columns. Those that older versions of MATLAB cannot have, for example with spaces or more than 63
    letters, are in other lists."""
    for kind in ("2048", original):
        if is_true(about.get(f"{use}{kind}")):
            return about[f"{name}{kind}"]
    return names


def steps(library, about, rows):
    """Times that all have the same distance from the one before."""
    first, step = about["origin"], about["stepSize"]
    if is_true(about.get("specifiedAsRate")):
        step = 1000 / about["sampleRate"].item()
    elif isinstance(step, Times):
        step = step.values.item()
    else:  # a calendarDuration, for example of a month, which is not always the same time
        months, days, rest = (step["components"][name].item() for name in ("months", "days", "millis"))
        if months or first.zone or first.unit != "ms":
            return MatlabObject("steps", about)
        step = days * 86_400_000 + rest
    values = first.values.reshape(-1)
    unit = UNITS[first.unit][0] // UNITS["ms"][0]
    numbers = library.arange(rows, dtype=values.dtype)
    return Times(values + numbers * step * unit, first.unit, first.begin, first.zone)


def named_values(reader, made):
    """A `containers.Map`."""
    about = made["serialization"]
    return dict(zip(map(plain, listed(about["keys"])), listed(about["values"]), strict=True))


def dictionary(reader, made):
    about = made["data"]
    if "Key" not in about:  # nobody has put anything into it
        return {}
    keys, values = (
        [part[i : i + 1] for i in range(len(part))] if hasattr(part, "reshape") else listed(part)
        for part in (about["Key"], about["Value"])
    )
    keys = [plain(key) for key in keys]
    if not all(isinstance(key, (str, int, float)) for key in keys):
        return MatlabObject("dictionary", {"Key": keys, "Value": values})
    return dict(zip(keys, values, strict=True))


CLASSES = {
    "string": strings,
    "datetime": times,
    "duration": lengths_of_time,
    "categorical": categorical,
    "table": table,
    "timetable": timetable,
    "containers.Map": named_values,
    "dictionary": dictionary,
}


def integers(dataset):
    """All numbers of a dataset as a list, one after the other."""
    return memoryview(content(dataset)).cast({1: "B", 2: "H", 4: "I", 8: "Q"}[dataset.nbytes // dataset.size]).tolist()


def content(dataset):
    """The bytes of all elements in memory."""
    return bytes(dataset._plain()[...])


def flat(values):
    """The elements of a list of lists."""
    while values and isinstance(values, list) and isinstance(values[0], list):
        values = [one for part in values for one in part]
    return values if isinstance(values, list) else [values]


def nested(values, shape, *, is_one=False):
    """Values, of which the first axis is the fastest one, as a list of rows. It is a plain list if only one axis is longer
    than 1. With `is_one`, a single value is no list."""
    if is_one and len(values) == 1:
        return values[0]
    if sum(length != 1 for length in shape) <= 1:
        return values

    def rows(values, shape):
        if len(shape) == 1:
            return values
        return [rows(values[i :: shape[0]], shape[1:]) for i in range(shape[0])]

    return rows(values, shape)


def is_loose(dataset):
    """Whether this has values for one field of many structs."""
    return "MATLAB_class" not in dataset.attrs and str(dataset.dtype) == "reference"


def joined(real, imag):
    """Complex numbers. Those of whole numbers become floats in which each of them fits."""
    if hasattr(real, "permute"):
        import torch

        if not real.is_floating_point():
            real, imag = (part.to(torch.float32 if part.itemsize <= 2 else torch.float64) for part in (real, imag))
        return torch.complex(real, imag)
    if real.dtype.kind != "f":
        real, imag = (part.astype("float32" if part.dtype.itemsize <= 2 else "float64") for part in (real, imag))
    if hasattr(real, "at"):
        import jax

        return jax.lax.complex(real, imag)
    import numpy

    whole = numpy.empty(real.shape, "complex64" if real.dtype.itemsize == 4 else "complex128")
    whole.real, whole.imag = real, imag
    return whole


def changed(values, dtype):
    return values.to(dtype) if hasattr(values, "permute") else values.astype(dtype)


def column(values):
    """One axis, if there is only one that is longer than 1."""
    return values.reshape(-1) if sum(length != 1 for length in values.shape) <= 1 else values


def as_column(values, rows):
    """A column of a table with so many rows."""
    if hasattr(values, "reshape"):
        return values.reshape(rows) if tuple(values.shape) == (rows, 1) else values
    if isinstance(values, (Table, Categories, Times)) or isinstance(values, list) and len(values) == rows:
        return values
    return [values]


def listed(values):
    return values if isinstance(values, list) else [values]


def plain(value):
    """A tensor with a single element as a number."""
    return value.item() if hasattr(value, "item") and prod(value.shape) == 1 else value


def is_true(value):
    return value is not None and bool(plain(value))
