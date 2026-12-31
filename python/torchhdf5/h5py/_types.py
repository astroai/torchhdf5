"""What the elements of a dataset are: the dtype that h5py has for them, and how to get arrays of it from the bytes of a
file and back.

A file describes a type with a message. `Kind.of_message` reads it, and `Kind.message` writes one.
"""

import struct
from collections import namedtuple

import numpy as np

from .._native import _Raw, _reference, _to_heap

string_info = namedtuple("string_info", ["encoding", "length"])


class Reference:
    """The place of an object in a file. `file[reference]` opens it. It is false if it leads nowhere."""

    def __init__(self, native=None):
        self._native = native

    def __bool__(self):
        return self._native is not None

    def __eq__(self, other):
        return isinstance(other, Reference) and self._native == other._native

    def __hash__(self):
        return hash(self._native)

    def __repr__(self):
        kind = "region" if isinstance(self, RegionReference) else "object"
        return f"<HDF5 {kind} reference{'' if self else ' (null)'}>"


class RegionReference(Reference):
    """The place of a part of a dataset."""


def _reference_of(native):
    return (RegionReference if native is not None and native.region is not None else Reference)(native)


# --- the types that NumPy does not have ------------------------------------------------------------------------------


def string_dtype(encoding="utf-8", length=None):
    """The type of texts: of any length, or with `length` bytes for each. `encoding` is "utf-8" or "ascii"."""
    encoding = encoding.lower().replace("utf8", "utf-8")
    if encoding not in ("ascii", "utf-8"):
        raise ValueError(f"Invalid encoding ({encoding!r}); 'utf-8' or 'ascii' allowed")
    if isinstance(length, (int, np.integer)):
        return np.dtype(f"|S{length}", metadata={"h5py_encoding": encoding})
    if length is not None:
        raise TypeError(f"length must be integer or None (got {length!r})")
    return np.dtype("O", metadata={"vlen": str if encoding == "utf-8" else bytes})


def vlen_dtype(basetype):
    """The type of lists of any length."""
    return np.dtype("O", metadata={"vlen": basetype})


def enum_dtype(values_dict, basetype=np.uint8):
    """The type of whole numbers with names."""
    dtype = np.dtype(basetype)
    if not np.issubdtype(dtype, np.integer):
        raise TypeError("Only integer types can be used as enums")
    return np.dtype(dtype, metadata={"enum": values_dict})


def opaque_dtype(np_dtype):
    """The type of values that only NumPy understands, such as times."""
    np_dtype = np.dtype(np_dtype)
    if np.issubdtype(np_dtype, np.object_):
        raise TypeError("Cannot store numpy object arrays as opaque data")
    if np_dtype.names is not None:
        raise TypeError("Cannot store numpy structured arrays as opaque data")
    if np_dtype.subdtype is not None:
        raise TypeError("Cannot store numpy sub-array dtype as opaque data")
    if np_dtype.itemsize == 0:
        raise TypeError("dtype for opaque data must have explicit size")
    return np.dtype(np_dtype, metadata={"h5py_opaque": True})


ref_dtype = np.dtype("O", metadata={"ref": Reference})
regionref_dtype = np.dtype("O", metadata={"ref": RegionReference})


def special_dtype(**kwds):
    """The older way to make these types."""
    if len(kwds) != 1:
        raise TypeError("Exactly one keyword may be provided")
    ((name, value),) = kwds.items()
    if name == "vlen":
        return np.dtype("O", metadata={"vlen": value})
    if name == "enum":
        try:
            basetype, values = value
        except (TypeError, ValueError):
            raise TypeError("Enums must be created with 2-tuple (basetype, values_dict)") from None
        return enum_dtype(values, basetype)
    if name == "ref":
        if value not in (Reference, RegionReference):
            raise ValueError("Ref class must be Reference or RegionReference")
        return np.dtype("O", metadata={"ref": value})
    raise TypeError(f'Unknown special type "{name}"')


def _note(dtype, name):
    # Some programs ask this about a class.
    notes = getattr(dtype, "metadata", None)
    return notes.get(name) if notes else None


def check_vlen_dtype(dt):
    return _note(dt, "vlen")


def is_list(dtype):
    """Whether the elements are lists of any length, and not texts."""
    vlen = check_vlen_dtype(dtype)
    # A dtype can be equal to None.
    return vlen is not None and vlen is not str and vlen is not bytes


def check_enum_dtype(dt):
    return _note(dt, "enum")


def check_ref_dtype(dt):
    return _note(dt, "ref")


def check_opaque_dtype(dt):
    return bool(_note(dt, "h5py_opaque"))


def check_complex_dtype(dt):
    """The complex type for one, or for a pair with the names of `config.complex_names`. Otherwise it is None."""
    if dt.kind == "c":
        return dt
    if dt.names != NAMES["complex"]:
        return None
    first, second = (dt.fields[name] for name in dt.names)
    size = first[0].itemsize
    is_pair = (
        first[0] == second[0] and first[0].kind == "f" and (first[1], second[1], dt.itemsize) == (0, size, 2 * size)
    )
    return _complex_of(first[0]) if is_pair else None


def complex_compat_dtype(dt):
    """Complex numbers as pairs, which is how files have them here in any case."""
    dt = np.dtype(dt)
    if dt.kind != "c":
        raise TypeError(f"{dt!r} is not a complex dtype")
    part = np.dtype(f"{dt.str[0]}f{dt.itemsize // 2}")
    return np.dtype([(name, part) for name in NAMES["complex"]])


def _complex_of(part):
    """The type of complex numbers with such parts, or None if NumPy has none."""
    return np.dtype(f"{part.str[0]}c{2 * part.itemsize}") if part.itemsize >= 4 else None


def check_string_dtype(dt):
    """The encoding and the length of texts, or None for other types."""
    vlen = check_vlen_dtype(dt)
    if vlen is str:
        return string_info("utf-8", None)
    if vlen is bytes:
        return string_info("ascii", None)
    if dt.kind == "S":
        return string_info(_note(dt, "h5py_encoding") or "ascii", dt.itemsize)
    if dt.kind == "T":
        return string_info("utf-8", None)
    return None


def check_dtype(**kwds):
    """The older way to look at these types."""
    if len(kwds) != 1:
        raise TypeError("Exactly one keyword may be provided")
    ((name, dtype),) = kwds.items()
    if name not in ("vlen", "enum", "ref"):
        raise TypeError(f'Unknown special type "{name}"')
    return _note(dtype, name)


# What `config` says about the names in files.
NAMES = {"complex": ("r", "i"), "bool": ("FALSE", "TRUE")}

# --- kinds of elements ------------------------------------------------------------------------------------------------


class Kind:
    """One type of a file.

    `dtype` is what h5py says. `size` is the number of bytes of an element in the file. `is_plain` says that these bytes
    are an array of this dtype already.
    """

    is_plain = False
    # The number of bytes of an element in memory for the HDF5 library, if it is another one.
    room = None
    # Whether torchhdf5 gives such arrays by itself.
    is_usual = False
    # Whether the bytes of the elements lead to a heap of the file.
    has_heap = False

    def message(self):
        raise NotImplementedError

    def decode(self, raw, heaps):
        """An array with an element for each row of bytes. `heaps` gives what is in the heap for one part after another."""
        return raw.view(self.dtype).reshape(self._shape(len(raw)))

    def encode(self, array, group):
        """A row of bytes for each element. What belongs into a heap goes to that of the file of `group`."""
        if is_opaque(self.dtype.base):
            array = convert(array, self.dtype)
        return np.ascontiguousarray(array, self.dtype.base).view(np.uint8).reshape(-1, self.size)

    @property
    def axes(self):
        """The shape of an element."""
        return self.dtype.shape

    def _shape(self, count):
        return (count, *self.axes)

    @staticmethod
    def of_message(message):
        return _Reader(message).kind()

    @staticmethod
    def of(dtype):
        return _of_dtype(np.dtype(dtype))


# The bits of floats with so many bytes: how many there are, the first one and the number of those of the exponent, the same
# for the mantissa, and the bias of the exponent.
FLOATS = {2: (16, 10, 5, 0, 10, 15), 4: (32, 23, 8, 0, 23, 127), 8: (64, 52, 11, 0, 52, 1023)}
if np.finfo(np.longdouble).nmant == 63:
    FLOATS[np.dtype(np.longdouble).itemsize] = (80, 64, 15, 0, 64, 16383)
elif np.finfo(np.longdouble).nmant == 112:
    FLOATS[16] = (128, 112, 15, 0, 112, 16383)


class Number(Kind):
    """Numbers as NumPy has them."""

    is_plain = True

    def __init__(self, dtype):
        self.dtype = np.dtype(dtype)
        self.size = self.dtype.itemsize
        self.is_usual = self.dtype.str[0] != ">" and self.size <= (16 if self.dtype.kind == "c" else 8)

    def message(self):
        dtype = self.dtype
        is_big = dtype.str[0] == ">"
        if dtype.kind in "iu":
            flags = is_big | (dtype.kind == "i") << 3
            return struct.pack("<BBBBIHH", 0x10, flags, 0, 0, self.size, 0, 8 * self.size)
        if dtype.kind == "c":
            part = Number(np.dtype(f"{dtype.str[0]}f{self.size // 2}"))
            first, second = NAMES["complex"]
            return Compound([(first, 0, part), (second, part.size, part)], self.size).message()
        bits, *form = FLOATS[self.size]
        flags = is_big | (0x20 if bits != 80 else 0)
        return struct.pack("<BBBBIHHBBBBI", 0x11, flags, bits - 1, 0, self.size, 0, bits, *form)


class Bits(Number):
    """Numbers whose bits have a meaning each, which a file has a type of its own for."""

    def __init__(self, dtype, message):
        super().__init__(dtype)
        self._message = bytes(message)

    def message(self):
        return self._message


def _bits(words, start, count):
    """So many bits of numbers with 128 bits, which have two rows of words."""
    low, high = words
    if start >= 64:
        found = high >> np.uint64(start - 64)
    else:
        found = low >> np.uint64(start)
        if start and start + count > 64:
            found = found | high << np.uint64(64 - start)
    return found & np.uint64((1 << count) - 1)


def _put_bits(words, value, start):
    """Puts numbers into the bits from `start` on of numbers with 128 bits, where there are zeros."""
    if start < 64:
        words[0] |= value << np.uint64(start)
    if start >= 64:
        words[1] |= value << np.uint64(start - 64)
    elif start:
        words[1] |= value >> np.uint64(64 - start)


class Odd(Kind):
    """Numbers of a rare form, such as those with 12 bits."""

    def __init__(self, dtype, size, message, is_big):
        self.dtype, self.size, self._message, self._is_big = np.dtype(dtype), size, message, is_big

    def message(self):
        return self._message

    def _words(self, raw):
        """The elements as numbers with 128 bits."""
        whole = np.zeros((len(raw), 16), np.uint8)
        whole[:, : self.size] = raw[:, ::-1] if self._is_big else raw
        return whole.view("<u8").T

    def _raw(self, words):
        """The bytes of elements that are numbers with 128 bits."""
        raw = np.ascontiguousarray(words.T, "<u8").view(np.uint8)[:, : self.size]
        return np.ascontiguousarray(raw[:, ::-1] if self._is_big else raw)


class OddInteger(Odd):
    """Whole numbers that have some of the bits of their bytes."""

    def __init__(self, dtype, size, message, is_big, at, count):
        super().__init__(dtype, size, message, is_big)
        self._at, self._count = at, count

    def decode(self, raw, heaps):
        found = _bits(self._words(raw), self._at, self._count)
        if self.dtype.kind == "i":
            # The first bit is the sign, and goes on to the left.
            rest = np.int64(64 - self._count)
            found = found.view(np.int64) << rest >> rest
        return found.astype(self.dtype)

    def encode(self, array, group):
        most = (1 << self._count) - 1
        least, last = (-(most // 2) - 1, most // 2) if self.dtype.kind == "i" else (0, most)
        numbers = np.clip(array.reshape(-1), least, last).astype(np.int64 if self.dtype.kind == "i" else np.uint64)
        words = (numbers.view(np.uint64) & np.uint64(most)) << np.uint64(self._at)
        return self._raw(np.stack([words, np.zeros_like(words)]))


class OddFloat(Odd):
    """Floats whose parts have other lengths, or are elsewhere."""

    def __init__(self, dtype, size, message, is_big, parts):
        super().__init__(dtype, size, message, is_big)
        self._parts = parts

    def decode(self, raw, heaps):
        words = self._words(raw)
        sign, at, exponent_size, mantissa_at, mantissa_size, bias, has_implied = self._parts
        exponent = _bits(words, at, exponent_size).astype(np.int64)
        # Of more bits than a float of this computer can have, the first ones count.
        size = min(mantissa_size, 64)
        mantissa = _bits(words, mantissa_at + mantissa_size - size, size)
        value = mantissa.astype(np.longdouble)
        is_usual = exponent > 0
        if has_implied:
            value = value + np.where(is_usual, np.ldexp(np.longdouble(1), size), 0)
        # The bit in front of the point is one of the others otherwise.
        is_last = exponent == (1 << exponent_size) - 1
        exponent[is_last] = 1
        value = np.ldexp(value, np.maximum(exponent, 1) - bias - size + (not has_implied))
        if is_last.any():
            rest = mantissa if has_implied else mantissa & np.uint64((1 << (size - 1)) - 1)
            value = np.where(is_last, np.where(rest == 0, np.inf, np.nan), value)
        value = np.where(_bits(words, sign, 1) != 0, -value, value)
        with np.errstate(over="ignore", under="ignore"):
            return value.astype(self.dtype)

    def encode(self, array, group):
        sign, at, exponent_size, mantissa_at, mantissa_size, bias, has_implied = self._parts
        numbers = array.reshape(-1).astype(np.longdouble)
        is_finite = np.isfinite(numbers)
        value = np.where(is_finite, abs(numbers), 0)
        # The mantissa behind the point. This computer has no more bits of it than fit into a number.
        size = mantissa_size - (not has_implied)
        bits = min(size, 63)
        exponent = np.maximum(np.frexp(value)[1].astype(np.int64) - 1 + bias, 1)
        # What lies in the middle goes up, as in the HDF5 library.
        mantissa = np.floor(np.ldexp(value, bits + bias - exponent) + 0.5)
        exponent += mantissa >= 2.0 ** (bits + 1)
        mantissa = np.where(mantissa >= 2.0 ** (bits + 1), 2.0**bits, mantissa).astype(np.uint64)
        one = np.uint64(1 << bits)
        exponent[mantissa < one] = 0
        last = (1 << exponent_size) - 1
        is_large = ~is_finite | (exponent >= last)
        exponent[is_large] = last
        mantissa[is_large] = np.where(np.isnan(numbers[is_large]), one | one >> np.uint64(1), one)
        words = np.zeros((2, len(numbers)), np.uint64)
        _put_bits(words, mantissa & (one - np.uint64(1)) if has_implied else mantissa, mantissa_at + size - bits)
        _put_bits(words, exponent.astype(np.uint64), at)
        _put_bits(words, np.signbit(numbers).astype(np.uint64), sign)
        return self._raw(words)


class Bool(Kind):
    """An enum of FALSE and TRUE."""

    dtype = np.dtype(bool)

    def __init__(self, base=None):
        self.base = base or Number("i1")
        self.size = self.base.size

    def message(self):
        return Enum(self.base, dict(zip(NAMES["bool"], (0, 1)))).message()

    def decode(self, raw, heaps):
        return self.base.decode(raw, heaps) != 0

    def encode(self, array, group):
        return self.base.encode(np.asarray(array).astype(self.base.dtype), group)


class Enum(Kind):
    """Whole numbers with names."""

    def __init__(self, base, names):
        self.base, self.names = base, names
        self.size = base.size
        self.dtype = np.dtype(base.dtype, metadata={"enum": names})

    def message(self):
        names = {name.encode() if isinstance(name, str) else name: value for name, value in self.names.items()}
        head = struct.pack("<BHBI", 0x38, len(names), 0, self.size)
        values = np.array(list(names.values()), self.base.dtype).tobytes()
        return head + self.base.message() + b"".join(name + b"\0" for name in names) + values


class Opaque(Kind):
    """Bytes with a note about what they are."""

    def __init__(self, dtype, tag=b""):
        self.dtype, self.tag = dtype, tag
        self.size = dtype.itemsize

    def message(self):
        tag = self.tag + b"\0" * (-len(self.tag) % 8)
        return struct.pack("<BBBBI", 0x15, len(tag), 0, 0, self.size) + tag


class Text(Kind):
    """Texts with so many bytes. Shorter ones end with a zero, or are filled up with zeros or spaces."""

    ZERO, ZEROS, SPACES = range(3)

    def __init__(self, size, encoding, padding=ZEROS):
        self.size, self.encoding, self.padding = size, encoding, padding
        self.dtype = string_dtype(encoding, size)

    def message(self):
        return struct.pack("<BBBBI", 0x13, self.padding | (self.encoding == "utf-8") << 4, 0, 0, self.size)

    def decode(self, raw, heaps):
        if self.padding == self.ZERO:
            is_zero = raw == 0
            is_rest = np.logical_or.accumulate(is_zero, axis=1) & ~is_zero
            if is_rest.any():
                raw = np.where(is_rest, np.uint8(0), raw)
        elif self.padding == self.SPACES:
            is_text = np.logical_or.accumulate((raw != 32)[:, ::-1], axis=1)[:, ::-1]
            raw = np.where(is_text, raw, np.uint8(0))
        return np.ascontiguousarray(raw).view(self.dtype).reshape(-1)

    def encode(self, array, group):
        array = np.asarray(array)
        if array.dtype.kind in "OUT":
            array = np.array([_as_bytes(text) for text in array.reshape(-1)], self.dtype)
        raw = super().encode(array, group)
        if self.padding == self.SPACES:
            is_text = np.logical_or.accumulate((raw != 0)[:, ::-1], axis=1)[:, ::-1]
            return np.where(is_text, raw, np.uint8(32))
        if self.padding == self.ZERO:
            raw = raw.copy()
            raw[:, -1] = 0
        return raw


class LongText(Kind):
    """Texts of any length."""

    size, has_heap, room = 16, True, 8

    def __init__(self, encoding):
        self.encoding = encoding
        self.dtype = string_dtype(encoding)

    def message(self):
        return bytes([0x19, 1, self.encoding == "utf-8", 0]) + struct.pack("<I", 16) + Number("u1").message()

    def decode(self, raw, heaps):
        return _objects(next(heaps), self.dtype)

    def encode(self, array, group):
        texts = [_as_bytes(text, self.encoding) for text in np.asarray(array).reshape(-1)]
        if any(b"\0" in text for text in texts):
            raise ValueError("VLEN strings do not support embedded NULLs")
        return _slots(group, texts, 1)


class List(Kind):
    """Lists of any length."""

    size, has_heap = 16, True

    def __init__(self, base):
        self.base = base
        self.dtype = vlen_dtype(base.dtype)

    def message(self):
        return bytes([0x19, 0, 0, 0]) + struct.pack("<I", 16) + self.base.message()

    def decode(self, raw, heaps):
        offsets, raw, inner = next(heaps)
        # What h5py notes about most types is missing in lists.
        values = self.base.decode(raw, heaps.below(inner))
        values = values.view(_bare(values.dtype))
        return _objects([values[start:end] for start, end in zip(offsets, offsets[1:])], self.dtype)

    def encode(self, array, group):
        lists = [_as_list(one, self.base.dtype) for one in np.asarray(array).reshape(-1)]
        if not self.base.has_heap:
            return _slots(group, [self.base.encode(one, group).tobytes() for one in lists], self.base.size)
        ends = np.cumsum([len(one) for one in lists])
        joined = _objects([value for one in lists for value in one], self.base.dtype)
        parts = np.split(self.base.encode(joined, group), ends[:-1])
        return _slots(group, [part.tobytes() for part in parts], self.base.size)


class Place(Kind):
    """Places of objects."""

    size, dtype = 8, ref_dtype

    def message(self):
        return struct.pack("<BBBBI", 0x17, 0, 0, 0, 8)

    def decode(self, raw, heaps):
        make = heaps.refer
        addresses = raw.view("<u8").reshape(-1).tolist()
        return _objects([Reference(make(address) if address else None) for address in addresses], self.dtype)

    def encode(self, array, group):
        references = np.asarray(array).reshape(-1)
        if any(isinstance(reference, RegionReference) for reference in references):
            raise TypeError("Can't convert a region reference to a reference of an object")
        addresses = [_address(reference, group) for reference in references]
        return np.array(addresses, "<u8").view(np.uint8).reshape(-1, 8)


class Region(Kind):
    """Places of parts of datasets."""

    size, dtype, has_heap = 12, regionref_dtype, True

    def message(self):
        return struct.pack("<BBBBI", 0x17, 1, 0, 0, 12)

    def decode(self, raw, heaps):
        return _objects([RegionReference(native) for native in next(heaps)], self.dtype)

    def encode(self, array, group):
        lists = []
        for reference in np.asarray(array).reshape(-1):
            if reference and not isinstance(reference, RegionReference):
                raise TypeError(f"Can't convert {reference!r} to a region reference")
            address = _address(reference, group)
            lists.append(address.to_bytes(8, "little") + reference._native._bytes if address else b"")
        # In front of the address in the heap, lists have their length, and references do not.
        return _slots(group, lists, 1)[:, 4:]


class Array(Kind):
    """An array in each element."""

    def __init__(self, base, shape):
        self.base = base
        self.dtype = np.dtype((base.dtype, shape))
        self.size, self.room = (size * int(np.prod(shape)) for size in (base.size, base.room or base.size))
        self.has_heap = base.has_heap

    def message(self):
        shape = self.dtype.shape
        return struct.pack(f"<BBBBIB{len(shape)}I", 0x3A, 0, 0, 0, self.size, len(shape), *shape) + self.base.message()

    def decode(self, raw, heaps):
        flat = np.ascontiguousarray(raw).reshape(-1, self.base.size)
        return self.base.decode(flat, heaps).reshape(self._shape(len(raw)))

    @property
    def axes(self):
        # Arrays can have arrays in them.
        return (*self.dtype.shape, *self.base.axes)

    def encode(self, array, group):
        return self.base.encode(array, group).reshape(-1, self.size)


class Compound(Kind):
    """Elements with several parts: the name, the first byte and the kind of each."""

    def __init__(self, parts, size):
        self.parts, self.size = parts, size
        self.has_heap = any(kind.has_heap for _, _, kind in parts)
        names, places, kinds = zip(*parts) if parts else ((), (), ())
        # If the bytes are what NumPy wants, nothing has to be moved.
        self.is_direct = all(_is_direct(kind) for kind in kinds)
        # The HDF5 library has another size for some parts in memory, and moves what is behind them.
        rooms = [kind.room or kind.size for kind in kinds]
        more = np.cumsum([0, *(room - kind.size for room, kind in zip(rooms, kinds))]).tolist()
        self.room = size + more[-1]
        if all(kind.dtype.itemsize <= room for room, kind in zip(rooms, kinds)):
            offsets = [place + move for place, move in zip(places, more)]
            form = {"names": names, "formats": [kind.dtype for kind in kinds], "offsets": offsets}
            self.dtype = np.dtype({**form, "itemsize": self.room})
        else:
            self.dtype = np.dtype([(name, kind.dtype) for name, _, kind in parts])

    def message(self):
        size = self.size
        width = max(1, (size.bit_length() + 7) // 8)
        parts = [name.encode() + b"\0" + at.to_bytes(width, "little") + kind.message() for name, at, kind in self.parts]
        return struct.pack("<BHBI", 0x36, len(parts), 0, size) + b"".join(parts)

    def decode(self, raw, heaps):
        if self.is_direct:
            return np.ascontiguousarray(raw).view(self.dtype).reshape(-1)
        array = np.empty(len(raw), self.dtype)
        for name, at, kind in self.parts:
            array[name] = kind.decode(np.ascontiguousarray(raw[:, at : at + kind.size]), heaps)
        return array

    def encode(self, array, group):
        array = np.asarray(array).reshape(-1)
        if self.is_direct and array.dtype == self.dtype:
            return super().encode(array, group)
        raw = np.zeros((len(array), self.size), np.uint8)
        for name, at, kind in self.parts:
            part = array[name]
            if kind.is_plain:
                part = convert(part, kind.dtype)
            raw[:, at : at + kind.size] = kind.encode(part, group)
        return raw


def _is_direct(kind):
    """Whether NumPy understands the bytes of the file."""
    if isinstance(kind, Text):
        return kind.padding == Text.ZEROS
    if isinstance(kind, (Array, Enum)):
        return _is_direct(kind.base)
    if isinstance(kind, Compound):
        return kind.is_direct
    return kind.is_plain or isinstance(kind, Opaque)


def _slots(group, lists, size):
    return np.frombuffer(_to_heap(group, lists, size), np.uint8).reshape(-1, 16)


def _bare(dtype):
    """The same dtype without what h5py has noted about it. Texts and compounds keep that."""
    if dtype.subdtype:
        return np.dtype((_bare(dtype.base), dtype.shape))
    return dtype if dtype.names or dtype.kind == "S" else np.dtype(dtype.str)


def _objects(things, dtype):
    array = np.empty(len(things), dtype)
    # A list of lists would become an array with two axes.
    for i, thing in enumerate(things):
        array[i] = thing
    return array


def _as_bytes(text, encoding="utf-8"):
    if isinstance(text, bytes):
        return text
    if isinstance(text, str):
        return text.encode(encoding, "surrogateescape")
    # What nobody has written yet is 0 in an array of objects.
    if text is None or (isinstance(text, (int, np.integer)) and text == 0):
        return b""
    raise TypeError(f"Can't implicitly convert non-string objects to strings: {type(text).__name__}")


def _as_list(values, dtype):
    if values is None or (isinstance(values, int) and values == 0):
        return np.empty(0, dtype)
    if dtype.kind == "O":
        return _objects(list(values), dtype)
    return convert(np.asarray(values), dtype).reshape((-1, *dtype.shape))


def _address(reference, group):
    if not reference:
        return 0
    if not isinstance(reference, Reference):
        raise TypeError(f"Can't convert {reference!r} to a reference")
    return reference._native.address


def is_opaque(dtype):
    """Whether these are bytes that NumPy knows nothing about, or numbers of a package that it only knows as such."""
    return dtype.kind == "V" and dtype.names is None and dtype.subdtype is None


def convert(array, dtype):
    """The same numbers with another type, as HDF5 does it: what does not fit becomes the largest or the smallest number
    that does, and a fraction is cut off.
    """
    array, base = np.asarray(array), dtype.base
    if array.dtype != base and is_opaque(base) and is_opaque(array.dtype) and array.dtype.itemsize == base.itemsize:
        return np.ascontiguousarray(array).view(base).reshape(array.shape)
    if array.dtype == base or base.kind not in "iu" or array.dtype.kind not in "iufb":
        return array.astype(base, copy=False)
    limits = np.iinfo(base)
    if array.dtype.kind == "f":
        out = np.zeros(array.shape, base)
        is_small, is_large = array <= float(limits.min), array >= float(limits.max)
        fits = ~(is_small | is_large | np.isnan(array))
        out[fits], out[is_small], out[is_large] = array[fits].astype(base), limits.min, limits.max
        return out
    if array.dtype.kind != "b":
        own = np.iinfo(array.dtype)
        if own.min < limits.min or own.max > limits.max:
            array = np.clip(array, max(own.min, limits.min), min(own.max, limits.max))
    return array.astype(base)


# --- messages ---------------------------------------------------------------------------------------------------------


class _Reader:
    """Reads the message of a file about a type."""

    def __init__(self, message):
        self.message, self.at = message, 0

    def take(self, form):
        values = struct.unpack_from("<" + form, self.message, self.at)
        self.at += struct.calcsize("<" + form)
        return values if len(values) > 1 else values[0]

    def text(self, version=3):
        end = self.message.index(b"\0", self.at)
        name = self.message[self.at : end].decode("utf-8", "surrogateescape")
        length = end + 1 - self.at
        self.at += length + (-length % 8 if version < 3 else 0)
        return name

    def kind(self):
        start = self.at
        head, flags, more, most, size = self.take("BBBBI")
        kind, version = head & 15, head >> 4
        return getattr(self, f"_{kind}")(version, flags | more << 8 | most << 16, size, start)

    def _0(self, version, flags, size, start):
        at, count = self.take("HH")
        sign = "i" if flags & 8 else "u"
        if at == 0 and count == 8 * size and size in (1, 2, 4, 8):
            return Number(np.dtype(f"{'<>'[flags & 1]}{sign}{size}"))
        if size > 8:
            raise TypeError(f"no type of NumPy has whole numbers with {size} bytes")
        room = next(room for room in (1, 2, 4, 8) if room >= size)
        dtype = f"{'<>'[flags & 1]}{sign}{room}"
        return OddInteger(dtype, size, self.message[start : self.at], flags & 1, at, count)

    def _1(self, version, flags, size, start):
        at, *form = self.take("HHBBBBI")
        if at == 0 and flags & 0x40 == 0 and tuple(form) == FLOATS.get(size):
            return Number(f"{'<>'[flags & 1]}f{size}")
        exponent_size, mantissa_size, bias = form[2], form[4], form[5]
        if size > 16 or flags & 0x40:
            raise TypeError("no type of NumPy has such floats")
        for dtype in (np.float16, np.float32, np.float64, np.longdouble):
            about = np.finfo(dtype)
            most = about.nmant + (about.nmant == 63)
            is_large = (1 << exponent_size) - bias - 1 <= about.maxexp and 1 - bias >= about.minexp
            if np.dtype(dtype).itemsize >= size and mantissa_size <= most and is_large:
                break
        parts = (flags >> 8 & 255, *form[1:], flags >> 4 & 3 == 2)
        dtype = np.dtype(dtype).newbyteorder("<>"[flags & 1])
        return OddFloat(dtype, size, self.message[start : self.at], flags & 1, parts)

    def _2(self, version, flags, size, start):
        self.take("H")
        return Number(f"<i{size}")

    def _3(self, version, flags, size, start):
        return Text(size, "utf-8" if flags >> 4 & 15 else "ascii", flags & 15)

    def _4(self, version, flags, size, start):
        self.take("HH")
        return Bits(f"{'<>'[flags & 1]}u{size}", self.message[start : self.at])

    def _5(self, version, flags, size, start):
        tag = self.message[self.at : self.at + (flags & 255)].split(b"\0")[0]
        self.at += flags & 255
        if tag.startswith(b"NUMPY:"):
            return Opaque(opaque_dtype(tag[6:].decode("ascii")), tag)
        return Opaque(np.dtype(f"V{size}"), tag)

    def _6(self, version, flags, size, start):
        parts = []
        for _ in range(flags & 0xFFFF):
            name = self.text(version)
            width = 4 if version < 3 else max(1, (size.bit_length() + 7) // 8)
            at = int.from_bytes(self.message[self.at : self.at + width], "little")
            self.at += width
            shape = ()
            if version == 1:
                axes, *shape = self.take("B11x4I")
                shape = tuple(shape[:axes])
            kind = self.kind()
            parts.append((name, at, Array(kind, shape) if shape else kind))
        names = tuple(name for name, _, _ in parts)
        if names == NAMES["complex"]:
            (_, first, real), (_, second, imaginary) = parts
            is_pair = (first, second, size) == (0, real.size, 2 * real.size) and real.dtype == imaginary.dtype
            if is_pair and real.is_plain and real.dtype.kind == "f" and _complex_of(real.dtype):
                return ComplexPair(names, real)
        return Compound(parts, size)

    def _7(self, version, flags, size, start):
        if flags & 15 > 1 or size != (8, 12)[flags & 1]:
            raise NotImplementedError("references of this kind")
        return Region() if flags & 1 else Place()

    def _8(self, version, flags, size, start):
        base = self.kind()
        names = [self.text(version) for _ in range(flags & 0xFFFF)]
        values = np.frombuffer(self.message, base.dtype, len(names), self.at).tolist()
        self.at += len(names) * size
        names = dict(zip(names, values))
        return Bool(base) if names == dict(zip(NAMES["bool"], (0, 1))) else Enum(base, names)

    def _9(self, version, flags, size, start):
        base = self.kind()
        return LongText("utf-8" if flags >> 8 & 15 else "ascii") if flags & 15 == 1 else List(base)

    def _10(self, version, flags, size, start):
        axes = self.take("B")
        self.at += 3 if version < 3 else 0
        shape = struct.unpack_from(f"<{axes}I", self.message, self.at)
        self.at += 4 * axes * (2 if version < 3 else 1)
        return Array(self.kind(), shape)

    def _11(self, version, flags, size, start):
        base = self.kind()
        return (ComplexNumber if base.is_plain else OddComplex)(base, self.message[start : self.at])


class ComplexPair(Number):
    """Complex numbers as a file without a type for them has them: two parts with names."""

    def __init__(self, names, part):
        super().__init__(_complex_of(part.dtype))
        self._parts = [(names[0], 0, part), (names[1], part.size, part)]

    def message(self):
        return Compound(self._parts, self.size).message()


class ComplexNumber(Number):
    """Complex numbers of HDF5 2."""

    def __init__(self, part, message):
        super().__init__(_complex_of(part.dtype))
        self._message = message

    def message(self):
        return self._message


class OddComplex(Odd):
    """Complex numbers whose parts are odd floats."""

    def __init__(self, part, message):
        super().__init__(_complex_of(part.dtype), 2 * part.size, message, False)
        self._part = part

    def decode(self, raw, heaps):
        return self._part.decode(raw.reshape(-1, self._part.size), heaps).view(self.dtype)


def _of_dtype(dtype):
    """The kind with which a new dataset has values of this dtype."""
    if dtype.subdtype is not None:
        return Array(_of_dtype(dtype.base), dtype.shape)
    if dtype.names is not None:
        if not dtype.names:
            raise TypeError("a compound needs a part")
        parts = [(name, dtype.fields[name][1], _of_dtype(dtype.fields[name][0])) for name in dtype.names]
        size = dtype.itemsize
        if any(kind.size != dtype.fields[name][0].itemsize for name, _, kind in parts):
            size, packed = 0, []
            for name, _, kind in parts:
                packed.append((name, size, kind))
                size += kind.size
            parts = packed
        return Compound(parts, size)
    if check_opaque_dtype(dtype):
        return Opaque(dtype, b"NUMPY:" + dtype.descr[0][1].encode("ascii"))
    names = check_enum_dtype(dtype)
    if names is not None:
        return Enum(Number(np.dtype(dtype.str)), dict(names))
    if dtype.kind == "O":
        return _of_objects(dtype)
    if dtype.kind == "b":
        return Bool()
    if dtype.kind == "S":
        return Text(max(dtype.itemsize, 1), _note(dtype, "h5py_encoding") or "ascii")
    if dtype.kind == "V":
        return Opaque(np.dtype(dtype.str))
    if dtype.kind == "T":
        return LongText("utf-8")
    if dtype.kind in "iufc":
        return Number(np.dtype(dtype.str))
    raise TypeError(f"No conversion path for dtype: {dtype!r}")


def _of_objects(dtype):
    vlen, reference = check_vlen_dtype(dtype), check_ref_dtype(dtype)
    if is_list(dtype):
        return List(_of_dtype(np.dtype(vlen)))
    if vlen is not None:
        return LongText("utf-8" if vlen is str else "ascii")
    if reference is not None:
        return Region() if issubclass(reference, RegionReference) else Place()
    raise TypeError(f"Object dtype {dtype!r} has no native HDF5 equivalent")


class Heaps:
    """What the heaps of a file have for some elements, one part after the other."""

    def __init__(self, parts, group):
        self._parts, self._group = iter(parts), group

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._parts)

    def below(self, parts):
        """The same for the elements of lists."""
        return Heaps(parts, self._group)

    def refer(self, address):
        return _reference(self._group, address)


def raw_of(kind, array, group):
    """The bytes of an array for the file of `group`, for a dataset with elements of this kind."""
    shape = array.shape[: array.ndim - len(kind.axes)]
    return _Raw(np.ascontiguousarray(kind.encode(array, group)).reshape(-1), kind.size, shape)
