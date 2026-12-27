"""The low-level functions about types. A type is what a file writes about it: a message of some bytes."""

import struct

import numpy as np

from . import _types
from ._objects import ObjectInFile, as_new, owner_of, path_of
from ._types import (  # noqa: F401  since programs look for them here
    Kind,
    check_complex_dtype,
    check_dtype,
    check_enum_dtype,
    check_opaque_dtype,
    check_ref_dtype,
    check_string_dtype,
    check_vlen_dtype,
    complex_compat_dtype,
    enum_dtype,
    opaque_dtype,
    ref_dtype,
    regionref_dtype,
    special_dtype,
    string_dtype,
    string_info,
    vlen_dtype,
)

NO_CLASS = -1
INTEGER, FLOAT, TIME, STRING, BITFIELD, OPAQUE, COMPOUND, REFERENCE, ENUM, VLEN, ARRAY, COMPLEX = range(12)
SGN_NONE, SGN_2 = range(2)
ORDER_LE, ORDER_BE, ORDER_VAX, ORDER_NONE = 0, 1, 2, 4
ORDER_NATIVE = np.little_endian ^ 1
DIR_DEFAULT, DIR_ASCEND, DIR_DESCEND = range(3)
STR_NULLTERM, STR_NULLPAD, STR_SPACEPAD = range(3)
NORM_IMPLIED, NORM_MSBSET, NORM_NONE = range(3)
CSET_ASCII, CSET_UTF8 = range(2)
PAD_ZERO, PAD_ONE, PAD_BACKGROUND = range(3)
BKG_NO, BKG_TEMP, BKG_YES = range(3)
# The size of texts that can have any length.
VARIABLE = (1 << 64) - 1


class TypeID(ObjectInFile):
    """A type: of a dataset or an attribute, with a name of its own in a file, or a new one."""

    def __init__(self, message):
        super().__init__(None)
        self._message = bytearray(message)
        self._is_locked = False

    @property
    def _kind(self):
        return Kind.of_message(bytes(self._message))

    def _change(self, at, form, *values):
        if self._is_locked or self._owner is not None:
            raise TypeError("this type cannot change. A copy can")
        struct.pack_into(form, self._message, at, *values)

    def _bits(self, at, first, count, value=None):
        """Some bits of a byte of the message, which get a new value if there is one."""
        mask = (1 << count) - 1
        if value is None:
            return self._message[at] >> first & mask
        return self._change(at, "B", self._message[at] & ~(mask << first) | (int(value) & mask) << first)

    @property
    def dtype(self):
        return self._kind.dtype

    def py_dtype(self):
        return self.dtype

    def get_class(self):
        return self._message[0] & 15

    def detect_class(self, wanted):
        """Whether it is of this class, or has a part that is."""
        return self.get_class() == wanted or any(part.detect_class(wanted) for part in self._parts())

    def _parts(self):
        """The types in it."""
        return ()

    def get_size(self):
        return struct.unpack_from("<I", self._message, 4)[0]

    def set_size(self, size):
        self._change(4, "<I", size)

    def get_super(self):
        """The type on which it is built."""
        parts = self._parts()
        if len(parts) != 1:
            raise TypeError("this type is not built on another one")
        return parts[0]

    def copy(self):
        return typewrap(bytes(self._message))

    def lock(self):
        self._is_locked = True

    def equal(self, other):
        return self == other

    def committed(self):
        """Whether it has a name in a file."""
        return self._owner is not None

    def commit(self, space, name, lcpl=None):
        """Gives it a name in a file."""
        from .._native import _name_type

        group = owner_of(space)
        with as_new("commit datatype synchronously", KeyError):
            _name_type(group._it, path_of(name), bytes(self._message))
        self._owner = group[path_of(name)]

    def encode(self):
        return bytes(self._message)

    def _same(self):
        """The bytes that all messages about this type can be written with."""
        try:
            return self._kind.message()
        except (NotImplementedError, TypeError):
            return bytes(self._message)

    def __eq__(self, other):
        return self._same() == other._same() if isinstance(other, TypeID) else NotImplemented

    def __hash__(self):
        return hash(self._same())

    def __repr__(self):
        return f"<{type(self).__name__} {self._message.hex()}>"


class TypeAtomicID(TypeID):
    """Numbers and bits."""

    def get_order(self):
        return self._bits(1, 0, 1)

    def set_order(self, order):
        self._bits(1, 0, 1, order)

    def get_offset(self):
        return struct.unpack_from("<H", self._message, 8)[0]

    def set_offset(self, offset):
        self._change(8, "<H", offset)

    def get_precision(self):
        return struct.unpack_from("<H", self._message, 10)[0]

    def set_precision(self, bits):
        self._change(10, "<H", bits)

    def set_size(self, size):
        super().set_size(size)
        if self.get_precision() > 8 * size:
            self.set_precision(8 * size)

    def get_pad(self):
        return self._bits(1, 1, 1), self._bits(1, 2, 1)

    def set_pad(self, low, high):
        self._bits(1, 1, 1, low)
        self._bits(1, 2, 1, high)


class TypeIntegerID(TypeAtomicID):
    def get_sign(self):
        return self._bits(1, 3, 1)

    def set_sign(self, sign):
        self._bits(1, 3, 1, sign)


class TypeBitfieldID(TypeAtomicID):
    pass


class TypeTimeID(TypeAtomicID):
    pass


class TypeFloatID(TypeAtomicID):
    # What HDF5 writes for each of the NORM_ constants.
    _NORMS = {NORM_NONE: 0, NORM_MSBSET: 1, NORM_IMPLIED: 2}

    def get_fields(self):
        """The bit of the sign, the first bit and the number of bits of the exponent, and the same for the mantissa."""
        return self._message[2], *self._message[12:16]

    def set_fields(self, spos, epos, esize, mpos, msize):
        self._change(2, "B", spos)
        self._change(12, "4B", epos, esize, mpos, msize)

    def get_ebias(self):
        return struct.unpack_from("<I", self._message, 16)[0]

    def set_ebias(self, bias):
        self._change(16, "<I", bias)

    def get_norm(self):
        return next(norm for norm, bits in self._NORMS.items() if bits == self._bits(1, 4, 2))

    def set_norm(self, norm):
        self._bits(1, 4, 2, self._NORMS[norm])

    def get_inpad(self):
        return self._bits(1, 3, 1)

    def set_inpad(self, pad):
        self._bits(1, 3, 1, pad)


class TypeStringID(TypeID):
    def is_variable_str(self):
        return self._message[0] & 15 == VLEN

    def get_class(self):
        # Both kinds of texts have the class of texts.
        return STRING

    def get_size(self):
        return 8 if self.is_variable_str() else super().get_size()

    def set_size(self, size):
        if size == VARIABLE:
            kind = _types.LongText("utf-8" if self.get_cset() else "ascii")
            padding, self._message = self.get_strpad(), bytearray(kind.message())
            self.set_strpad(padding)
        else:
            super().set_size(size)

    def get_strpad(self):
        return self._bits(1, 4, 4) if self.is_variable_str() else self._bits(1, 0, 4)

    def set_strpad(self, padding):
        self._bits(1, *((4, 4) if self.is_variable_str() else (0, 4)), padding)

    def get_cset(self):
        return self._bits(2, 0, 4) if self.is_variable_str() else self._bits(1, 4, 4)

    def set_cset(self, cset):
        self._bits(*((2, 0, 4) if self.is_variable_str() else (1, 4, 4)), cset)


class TypeOpaqueID(TypeID):
    def get_tag(self):
        return self._kind.tag

    def set_tag(self, tag):
        if len(tag) > 255:
            raise ValueError("a tag has up to 255 bytes")
        self._message = bytearray(_types.Opaque(np.dtype(f"V{self.get_size()}"), tag).message())


class TypeReferenceID(TypeID):
    pass


class TypeArrayID(TypeID):
    def get_array_ndims(self):
        return len(self.get_array_dims())

    def get_array_dims(self):
        return self._kind.dtype.shape

    def _parts(self):
        return (typewrap(self._kind.base.message()),)


class TypeVlenID(TypeID):
    def _parts(self):
        return (typewrap(self._kind.base.message()),)


class TypeComplexID(TypeID):
    def _parts(self):
        return (typewrap(bytes(self._message[8:])),)


class TypeCompositeID(TypeID):
    """What has parts with names."""

    def _names(self):
        raise NotImplementedError

    def get_nmembers(self):
        return len(self._names())

    def get_member_name(self, member):
        return self._names()[member]

    def get_member_index(self, name):
        return self._names().index(name)


class TypeEnumID(TypeCompositeID):
    def _parts(self):
        return (typewrap(_base_of(self._kind).message()),)

    def _members(self):
        kind = self._kind
        names = dict(zip(_types.NAMES["bool"], (0, 1))) if isinstance(kind, _types.Bool) else kind.names
        return {_bytes(name): value for name, value in names.items()}

    def _names(self):
        return list(self._members())

    def enum_insert(self, name, value):
        if self._is_locked or self._owner is not None:
            raise TypeError("this type cannot change. A copy can")
        members = {**self._members(), _bytes(name): value}
        self._message = bytearray(_types.Enum(_base_of(self._kind), members).message())

    def enum_nameof(self, value):
        return next(name for name, known in self._members().items() if known == value)

    def enum_valueof(self, name):
        return self._members()[_bytes(name)]

    def get_member_value(self, member):
        return list(self._members().values())[member]


class TypeCompoundID(TypeCompositeID):
    def _parts(self):
        return tuple(typewrap(part.message()) for _, _, part in self._members())

    def _members(self):
        kind = self._kind
        return kind._parts if isinstance(kind, _types.ComplexPair) else kind.parts

    def _names(self):
        return [_bytes(name) for name, _, _ in self._members()]

    def insert(self, name, offset, field):
        """Adds a part that begins with this byte."""
        parts = [*self._members(), (path_of(name), offset, field._kind)]
        self._message = bytearray(_types.Compound(parts, self.get_size()).message())

    def pack(self):
        """Takes the bytes out that belong to no part."""
        at, parts = 0, []
        for name, _, part in self._members():
            parts.append((name, at, part))
            at += part.size
        self._message = bytearray(_types.Compound(parts, at).message())

    def get_member_offset(self, member):
        return self._members()[member][1]

    def get_member_type(self, member):
        return self._parts()[member]

    def get_member_class(self, member):
        return self.get_member_type(member).get_class()


CLASSES = {
    INTEGER: TypeIntegerID,
    FLOAT: TypeFloatID,
    TIME: TypeTimeID,
    STRING: TypeStringID,
    BITFIELD: TypeBitfieldID,
    OPAQUE: TypeOpaqueID,
    COMPOUND: TypeCompoundID,
    REFERENCE: TypeReferenceID,
    ENUM: TypeEnumID,
    VLEN: TypeVlenID,
    ARRAY: TypeArrayID,
    COMPLEX: TypeComplexID,
}


def typewrap(message, owner=None):
    """The type that a message is about. `owner` is what has it in a file."""
    number = message[0] & 15
    is_text = number == VLEN and message[1] & 15 == 1
    found = (TypeStringID if is_text else CLASSES[number])(message)
    found._owner = owner
    return found


def _bytes(name):
    return name.encode("utf-8", "surrogateescape") if isinstance(name, str) else name


def _base_of(kind):
    return kind.base


def create(classtype, size):
    """A new compound, or some bytes that mean nothing here."""
    if classtype == COMPOUND:
        return TypeCompoundID(_types.Compound([], size).message())
    if classtype == OPAQUE:
        return TypeOpaqueID(_types.Opaque(np.dtype(f"V{size}")).message())
    raise ValueError("Class must be COMPOUND or OPAQUE.")


def open(group, name, tapl=None):
    """A type with a name in a file."""
    from ._groups import Datatype

    found = owner_of(group)[path_of(name)]
    if not isinstance(found, Datatype):
        raise TypeError(f"{name!r} is no type")
    return found.id


def array_create(base, dims):
    return typewrap(_types.Array(base._kind, tuple(dims)).message())


def enum_create(base):
    return typewrap(_types.Enum(base._kind, {}).message())


def vlen_create(base):
    return typewrap(_types.List(base._kind).message())


def decode(message):
    return typewrap(bytes(message))


def type_in(home, message, named):
    """The type of something in a file, which can be one with a name of its own there."""
    from ._groups import wrap

    return typewrap(message, None if named is None else wrap(named, home))


def _without_notes(dtype):
    """The same without what h5py notes in a dtype: names of numbers, or what objects of Python are."""
    if dtype.names:
        parts = [dtype.fields[name] for name in dtype.names]
        about = {"names": dtype.names, "formats": [_without_notes(part[0]) for part in parts]}
        return np.dtype({**about, "offsets": [part[1] for part in parts], "itemsize": dtype.itemsize})
    if dtype.subdtype:
        return np.dtype((_without_notes(dtype.subdtype[0]), dtype.shape))
    return np.dtype({"O": "V8", "i": dtype.str, "u": dtype.str}.get(dtype.kind, dtype))


def py_create(dtype, logical=False, aligned=False):
    """The type with which a file has elements of this dtype. Only a `logical` one knows what h5py notes in a dtype."""
    dtype = np.dtype(dtype)
    if logical:
        return typewrap(Kind.of(dtype).message())
    if dtype.kind == "O":
        tag = b"PYTHON:OBJECT".ljust(16, b"\0")
        return typewrap(struct.pack("<BBBBI", 0x15, len(tag), 0, 0, 8) + tag)
    return typewrap(Kind.of(_without_notes(dtype)).message())


def convert(src, dst, n, buf, bkg=None, dxpl=None):
    raise NotImplementedError("h5t.convert. NumPy converts arrays with `astype`")


def find(src, dst):
    raise NotImplementedError("h5t.find. NumPy converts arrays with `astype`")


def _known(**types):
    """Types that nobody can change."""
    for name, message in types.items():
        found = globals()[name] = typewrap(message)
        found.lock()


def _number(text):
    return Kind.of(np.dtype(text)).message()


def _all_numbers():
    for size in (8, 16, 32, 64):
        for order, sign in zip("LB", "<>"):
            _known(
                **{
                    f"STD_I{size}{order}E": _number(f"{sign}i{size // 8}"),
                    f"STD_U{size}{order}E": _number(f"{sign}u{size // 8}"),
                    f"STD_B{size}{order}E": struct.pack("<BBBBIHH", 0x14, sign == ">", 0, 0, size // 8, 0, size),
                }
            )
            if size > 8:
                _known(**{f"IEEE_F{size}{order}E": _number(f"{sign}f{size // 8}")})
        _known(**{f"NATIVE_INT{size}": _number(f"=i{size // 8}"), f"NATIVE_UINT{size}": _number(f"=u{size // 8}")})
        _known(**{f"NATIVE_B{size}": struct.pack("<BBBBIHH", 0x14, ORDER_NATIVE, 0, 0, size // 8, 0, size)})


_all_numbers()
_known(NATIVE_FLOAT16=_number("=f2"), NATIVE_FLOAT=_number("=f4"), NATIVE_DOUBLE=_number("=f8"))
_known(NATIVE_LDOUBLE=_number(np.longdouble), LDOUBLE_LE=_number(np.dtype(np.longdouble).newbyteorder("<")))
_known(C_S1=_types.Text(1, "ascii", _types.Text.ZERO).message(), FORTRAN_S1=_types.Text(1, "ascii", 2).message())
_known(STD_REF_OBJ=_types.Place().message(), STD_REF_DSETREG=_types.Region().message())
_known(LDOUBLE_BE=_number(np.dtype(np.longdouble).newbyteorder(">")))


def _complex(part):
    """A complex number of HDF5 2 with such parts."""
    message = _number(part)
    return struct.pack("<BBBBI", 0x5B, message[1] & 1, 0, 0, 2 * np.dtype(part).itemsize) + message


for _size in (16, 32, 64):
    _known(
        **{
            f"COMPLEX_IEEE_F{_size}LE": _complex(f"<f{_size // 8}"),
            f"COMPLEX_IEEE_F{_size}BE": _complex(f">f{_size // 8}"),
        }
    )
_known(NATIVE_FLOAT_COMPLEX=_complex("=f4"), NATIVE_DOUBLE_COMPLEX=_complex("=f8"))
_known(NATIVE_LDOUBLE_COMPLEX=_complex(np.longdouble))
__all__ = [name for name in dir() if not name.startswith("_") and name not in ("ObjectID", "np", "struct")]
