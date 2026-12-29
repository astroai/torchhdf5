"""What the numbers of a file stand for, as netCDF and CF note it next to them."""

import re
from bisect import bisect_right
from datetime import datetime, timedelta
from itertools import accumulate, groupby
from math import ceil, floor
from time import monotonic

from ._native import OTHER_NOTES, _type_of
from ._samples import listed
from ._tables import UNITS, Times

# What the netCDF library writes where nobody has written anything.
NOTHING = {
    "int16": -(2**15) + 1,
    "uint16": 2**16 - 1,
    "int32": -(2**31) + 1,
    "uint32": 2**32 - 1,
    "int64": -(2**63) + 2,
    "uint64": 2**64 - 2,
    "float32": 9.969209968386869e36,
    "float64": 9.969209968386869e36,
}
# For so many seconds, somebody waits for a moment in which nobody changes the notes.
PATIENCE = 2
ALL_THE_TIME = "another program changes the file all the time, so nobody can say what is in it"


class Decoded:
    """A dataset with what its numbers stand for. Many files have whole numbers in place of temperatures or pressures, and
    note next to them how to change them back. Nothing is read before you ask for a part of it.

    >>> sst = h5.Decoded(file["sst"])
    >>> sst[0, :10]                       # degrees, with NaN over land
    >>> samples = h5.Samples(sst=sst, window=8)

    These notes are attributes, as netCDF and the CF conventions have them: `scale_factor`, `add_offset`, `_FillValue`,
    `missing_value`, `valid_range`, `valid_min`, `valid_max` and `_Unsigned`. The answer is `float32` for whole numbers of
    one or two bytes and for `float32`, and `float64` for all others. `dtype` says that you want another one of these two.
    A dataset without any of these notes gives what it gives without this class.

    If `units` is something like "hours since 1970-01-01", the numbers come as `Times`. Texts of single characters come as
    whole texts.

    With datasets of many files that `join` has put together, each part has the notes of its own file. If another program
    changes the notes while the file is open, they count from the next call on.
    """

    def __init__(self, dataset, dtype=None):
        self.dataset, self._wanted = dataset, dtype
        self._about = About(dataset, dtype)

    @property
    def _source(self):
        return self.dataset

    @property
    def dtype(self):
        """The type of the numbers that come."""
        return self._about.dtype

    @property
    def shape(self):
        return self.dataset.shape[:-1] if self._about.is_text else self.dataset.shape

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def nbytes(self):
        """How much memory all of it would need."""
        if not self._about.notes:
            return self.dataset.nbytes
        return self.dataset.size * (8 if "64" in str(self.dtype) else 4)

    def __len__(self):
        return len(self.dataset)

    def read(self, key=..., dtype=None):
        """A part of it, as `Dataset.read` takes it."""
        return self._read(key, None, (), dtype)

    __getitem__ = read

    def crops(self, starts, shape, *, dtype=None):
        """Boxes of the same shape, as `Dataset.crops` takes them."""
        return self._read(..., starts, tuple(shape), dtype)

    def _read(self, *wanted):
        end = None
        while True:
            try:
                return self._about.read(*wanted)
            except OSError as error:
                # Another program has changed the notes, or the name leads to another dataset now.
                if OTHER_NOTES not in str(error):
                    raise
                if end is not None and monotonic() > end:
                    raise OSError(ALL_THE_TIME) from None
            end = end or monotonic() + PATIENCE
            self._about = About(self.dataset, self._wanted)

    def _spans(self, rows):
        return self.dataset._spans(rows)

    def __reduce__(self):
        return type(self), (self.dataset, self._wanted)

    def __repr__(self):
        return f"<Decoded {self.dataset.name}: shape {self.shape}, {self.dtype}>"


class About:
    """What the numbers of a dataset mean, as the file says it at one moment. To read them is an error with the text
    `OTHER_NOTES` if it says something else by then."""

    def __init__(self, dataset, dtype):
        # Notes about the numbers, or None if they are what they are, and before which row each of them ends.
        self.notes, self.ends, self.times = None, None, None
        kind_of = _type_of(dataset)
        self.is_text = dataset.ndim > 0 and kind_of[0] & 15 == 3 and int.from_bytes(kind_of[4:8], "little") == 1
        kind = "" if isinstance(dataset.dtype, dict) else str(dataset.dtype).removeprefix("torch.")
        self.dataset, self.dtype, self.other_sign = dataset, dataset.dtype, False
        if not kind.startswith(("int", "uint", "float")):
            return
        self.dataset, parts = dataset._sealed(NOTES)
        lengths, all_of_them = [], []
        for rows, about, nothing in parts:
            # In most files, these attributes have one axis with one element.
            about = {name: as_list(value) for name, value in about.items()}
            about["nothing"] = nothing.item() if hasattr(nothing, "item") else nothing
            lengths.append(rows)
            all_of_them.append(about)
        signs = {(note.get("_Unsigned") or [""])[0].lower() for note in all_of_them}
        others = {sign == "true" if kind.startswith("int") else sign == "false" for sign in signs}
        if len(others) > 1:
            raise ValueError("in some of these files, the numbers have a sign, and in others not")
        if others.pop() and not kind.startswith("float"):
            self.other_sign, kind = True, kind.removeprefix("u") if kind.startswith("u") else f"u{kind}"
        self.times = times(all_of_them[0])
        notes = [self._note(about, kind) for about in all_of_them]
        if any(note != notes[0] for note in notes):
            self.notes, self.ends = notes, list(accumulate(lengths))
        elif notes[0] != (1, 0, [], None, None) or self.other_sign:
            self.notes = notes[:1]
        if self.notes:
            small = kind in ("float32", "int8", "uint8", "int16", "uint16") and self.times is None
            self.dtype = dtype or ("float32" if small else "float64")

    def _note(self, about, kind):
        """What a file says about its numbers."""

        def one(name):
            return (about.get(name) or [None])[0]

        def number(value):
            """A note about numbers whose sign counts as a part of them, or the other way round."""
            if value is None or isinstance(value, (str, bytes)) or not self.other_sign:
                return None if isinstance(value, (str, bytes)) else value
            bits = int(kind.lstrip("uint"))
            value = int(value) % (1 << bits)
            return value - (1 << bits) if kind.startswith("int") and value >> (bits - 1) else value

        missing = [number(value) for name in ("_FillValue", "missing_value") for value in about.get(name, [])]
        nothing = NOTHING.get(kind)
        if "_FillValue" not in about and nothing is not None and about["nothing"] == nothing:
            missing.append(nothing)
        least, most = about.get("valid_range") or (one("valid_min"), one("valid_max"))
        scale, offset = one("scale_factor"), one("add_offset")
        scale, offset = 1.0 if scale is None else float(scale), 0.0 if offset is None else float(offset)
        if (scale, offset) != (1, 0) and "int" in kind and (isinstance(least, float) or isinstance(most, float)):
            # A range of floats is about what the numbers stand for, not about the whole numbers in the file.
            least, most = (None if value is None else (value - offset) / scale for value in (least, most))
            least, most = (most, least) if scale < 0 else (least, most)
            least = None if least is None else ceil(least - 1e-6)
            most = None if most is None else floor(most + 1e-6)
        own = times(about)
        if own != self.times:
            if own is None or self.times is None:
                raise ValueError(f"the times of these files are of different kinds: {one('units')!r}")
            # Other files begin to count at another time, so all of them get the beginning and the unit of the first one.
            (count, seconds), (first_count, first_seconds) = UNITS[own[0]], UNITS[self.times[0]]
            factor, later = seconds * first_count / count / first_seconds, (own[1] - self.times[1]).total_seconds()
            scale, offset = scale * factor, offset * factor + later * first_count / first_seconds
        return scale, offset, [value for value in missing if value is not None], number(least), number(most)

    def read(self, key, starts, shape, dtype):
        if self.notes:
            rows = self._parts(key, starts, shape) if self.ends else []
            dtype = dtype or self.dtype
            found = self.dataset._unpack(self.notes, rows, self.other_sign, dtype, key, starts, shape)
        elif starts is None:
            found = self.dataset.read(key, dtype=dtype)
        else:
            found = self.dataset.crops(starts, shape, dtype=dtype)
        if self.is_text:
            return joined(found)
        return found if self.times is None else Times(found, *self.times)

    def _parts(self, key, starts, shape):
        """How many rows of an answer are of the same file, and which one that is, one after the other."""
        if starts is not None:
            starts = [int(start if isinstance(start, int) else start[0]) for start in listed(starts)]
            rows = (row for start in starts for row in range(start, start + shape[0]))
        else:
            first = key[0] if isinstance(key, tuple) and key else key
            # Three dots or an empty index stand for all rows. So does an index that begins with a name.
            first = slice(None) if first is ... or isinstance(first, (tuple, str)) else first
            if hasattr(first, "__index__") and not getattr(first, "ndim", 0):
                first = [first.__index__()]
            rows = range(len(self.dataset))[first] if isinstance(first, slice) else listed(first)
            if isinstance(rows, range) and rows.step == 1:
                return self._spans_of(rows.start, rows.stop)
        which = (bisect_right(self.ends, row % len(self.dataset)) for row in rows)
        return [(sum(1 for _ in some), part) for part, some in groupby(which)]

    def _spans_of(self, start, stop):
        found, part = [], bisect_right(self.ends, start)
        while start < stop:
            end = min(stop, self.ends[part])
            found.append((end - start, part))
            start, part = end, part + 1
        return found


NOTES = ("scale_factor", "add_offset", "_FillValue", "missing_value", "_Unsigned")
NOTES += ("valid_range", "valid_min", "valid_max", "units", "calendar")


def as_list(value):
    value = value.tolist() if hasattr(value, "tolist") else value
    return value if isinstance(value, list) else [value]


def joined(characters):
    """Texts whose characters lie along the last axis."""
    if characters and isinstance(characters[0], list):
        return [joined(part) for part in characters]
    return "".join(characters)


DATE = re.compile(
    r"\s*(\w+)\s+since\s+(\d+)-(\d+)-(\d+)(?:[T\s]+(\d+):(\d+)(?::(\d+)(\.\d*)?)?)?\s*"
    r"(?:Z|UTC|GMT|([+-])?(\d\d?):?(\d\d)?)?\s*",
    re.ASCII | re.IGNORECASE,
)
COUNTED = {
    "ns": ("ns", "nsec", "nsecs", "nanosecond", "nanoseconds"),
    "us": ("us", "microsecond", "microseconds", "microsec", "microsecs"),
    "ms": ("ms", "msec", "msecs", "millisec", "millisecs", "millisecond", "milliseconds"),
    "s": ("s", "sec", "secs", "second", "seconds"),
    "min": ("min", "mins", "minute", "minutes"),
    "h": ("h", "hr", "hrs", "hour", "hours"),
    "D": ("d", "day", "days"),
}


def times(about):
    """The unit and the beginning for units such as "hours since 1970-01-01", or None if they say something else."""
    units, calendar = about.get("units", [""])[0], about.get("calendar", ["standard"])[0]
    found = DATE.fullmatch(units) if isinstance(units, str) else None
    unit = found and next((unit for unit, names in COUNTED.items() if found[1].lower() in names), None)
    if unit is None or not isinstance(calendar, str):
        return None
    year, month, day, hour, minute, second = (int(part or 0) for part in found.groups()[1:7])
    calendar = calendar.lower()
    # Before that day, the usual calendar of these files is the one of Julius Caesar.
    is_old = (year, month, day) < (1582, 10, 15) and calendar in ("standard", "gregorian")
    if is_old or calendar not in ("standard", "gregorian", "proleptic_gregorian"):
        return None
    try:
        begin = datetime(year, month, day, hour, minute, second, int(float(found[8] or 0) * 10**6))
        zone = timedelta(hours=int(found[10] or 0), minutes=int(found[11] or 0))
        return unit, begin + zone if found[9] == "-" else begin - zone
    except (OverflowError, ValueError):
        return None
