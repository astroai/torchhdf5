"""What the numbers of a file stand for, as netCDF and CF note it next to them."""

import re
from datetime import datetime, timedelta
from math import ceil, floor

from ._native import _type_of
from ._tables import Times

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
    """

    def __init__(self, dataset, dtype=None):
        about = {name: listed(dataset.attrs[name]) for name in NOTES if name in dataset.attrs}
        self.dataset, self.about, self.times = dataset, None, None
        kind_of = _type_of(dataset)
        self.itemsize = int.from_bytes(kind_of[4:8], "little")
        self.is_text = dataset.ndim > 0 and kind_of[0] & 15 == 3 and self.itemsize == 1
        kind = "" if isinstance(dataset.dtype, dict) else str(dataset.dtype).removeprefix("torch.")
        if not kind.startswith(("int", "uint", "float")):
            self.dtype = dataset.dtype
            return
        self.times = times(about.get("units", [""])[0], about.get("calendar", ["standard"])[0])
        self.other_sign = kind.startswith("int") and str(about.get("_Unsigned", [""])[0]).lower() == "true"
        self.other_sign |= kind.startswith("uint") and str(about.get("_Unsigned", [""])[0]).lower() == "false"
        if self.other_sign:
            kind = kind.removeprefix("u") if kind.startswith("u") else f"u{kind}"
        missing = [self._changed(number) for name in ("_FillValue", "missing_value") for number in about.get(name, [])]
        nothing = NOTHING.get(kind)
        if "_FillValue" not in about and nothing is not None and dataset.fillvalue == nothing:
            missing.append(nothing)
        least, most = about.get("valid_range", (None, None))
        least = about.get("valid_min", [None])[0] if least is None else least
        most = about.get("valid_max", [None])[0] if most is None else most
        scale, offset = (float(about.get(name, [other])[0]) for name, other in (("scale_factor", 1), ("add_offset", 0)))
        if (scale, offset) != (1, 0) and "int" in kind and (isinstance(least, float) or isinstance(most, float)):
            # A range of floats is about what the numbers stand for, not about the whole numbers in the file.
            least, most = (None if number is None else (number - offset) / scale for number in (least, most))
            least, most = (most, least) if scale < 0 else (least, most)
            least, most = least and ceil(least - 1e-6), most and floor(most + 1e-6)
        least, most = (self._changed(number) for number in (least, most))
        if missing or least is not None or most is not None or (scale, offset) != (1, 0) or self.other_sign:
            self.about = scale, offset, missing, least, most
        small = kind in ("float32", "int8", "uint8", "int16", "uint16")
        self.dtype = (
            dtype or ("float32" if small and self.times is None else "float64") if self.about else dataset.dtype
        )

    def _changed(self, number):
        """A note about numbers whose sign counts as a part of them, or the other way round."""
        if number is None or isinstance(number, str) or not self.other_sign:
            return None if isinstance(number, str) else number
        bits = 8 * self.itemsize
        number %= 1 << bits
        return number - (1 << bits) if "uint" in str(self.dataset.dtype) and number >> (bits - 1) else number

    @property
    def shape(self):
        return self.dataset.shape[:-1] if self.is_text else self.dataset.shape

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def nbytes(self):
        """How much memory all of it would need."""
        size = 8 if "64" in str(self.dtype) else 4
        return self.dataset.nbytes // self.itemsize * size if self.about else self.dataset.nbytes

    def __len__(self):
        return len(self.dataset)

    def read(self, key=..., dtype=None):
        """A part of it, as `Dataset.read` takes it."""
        return self._read(key, None, (), dtype)

    __getitem__ = read

    def crops(self, starts, shape, *, dtype=None):
        """Boxes of the same shape, as `Dataset.crops` takes them."""
        return self._read(..., starts, tuple(shape), dtype)

    def _read(self, key, starts, shape, dtype):
        if self.about:
            found = self.dataset._unpack(self.about, self.other_sign, dtype or self.dtype, key, starts, shape)
        elif starts is None:
            found = self.dataset.read(key, dtype=dtype)
        else:
            found = self.dataset.crops(starts, shape, dtype=dtype)
        if self.is_text:
            return joined(found)
        return found if self.times is None else Times(found, *self.times)

    def _spans(self, rows):
        return self.dataset._spans(rows)

    def __repr__(self):
        return f"<Decoded {self.dataset.name}: shape {self.shape}, {self.dtype}>"


NOTES = ("scale_factor", "add_offset", "_FillValue", "missing_value", "_Unsigned")
NOTES += ("valid_range", "valid_min", "valid_max", "units", "calendar")


def listed(value):
    """An attribute as a list. In most files, they have one axis with one element."""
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


def times(units, calendar):
    """The unit and the beginning for a text such as "hours since 1970-01-01", or None if it says something else."""
    found = DATE.fullmatch(units) if isinstance(units, str) else None
    unit = found and next((unit for unit, names in COUNTED.items() if found[1].lower() in names), None)
    if unit is None:
        return None
    year, month, day, hour, minute, second = (int(part or 0) for part in found.groups()[1:7])
    calendar = calendar.lower()
    # Before that day, the usual calendar of these files is the one of Julius Caesar.
    is_old = (year, month, day) < (1582, 10, 15) and calendar in ("standard", "gregorian")
    if is_old or calendar not in ("standard", "gregorian", "proleptic_gregorian"):
        return None
    try:
        begin = datetime(year, month, day, hour, minute, second, round(float(found[8] or 0) * 10**6))
    except ValueError:
        return None
    zone = timedelta(hours=int(found[10] or 0), minutes=int(found[11] or 0))
    return unit, begin + zone if found[9] == "-" else begin - zone
