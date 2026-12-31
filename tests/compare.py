"""Compares every group, dataset and attribute of a file with what h5py reads.

As a program: python tests/compare.py FILE...
"""

import random
import sys

import h5py
import numpy as np

import torchhdf5 as h5

try:
    import hdf5plugin  # noqa: F401  so that h5py knows more filters
except ImportError:
    pass

# Larger datasets are compared in parts.
LARGE = 64 << 20


def expect(value, dtype):
    """What we should return for something that h5py has read."""
    value = np.asarray(value, dtype=None if dtype.subdtype is None else dtype.base)
    if dtype.subdtype is not None:
        dtype = dtype.base
    if dtype.names:
        return {name: expect(value[name], dtype[name]) for name in dtype.names}
    if h5py.check_ref_dtype(dtype) is not None:
        return nested(value, lambda reference: reference if reference else None)
    if h5py.check_string_dtype(dtype) is not None:
        return nested(value, text)
    if (base := h5py.check_vlen_dtype(dtype)) is not None:
        lists = [np.asarray(entry, dtype=None if base.subdtype else base) for entry in value.reshape(-1)]
        return Lists([expect(entry, base) for entry in lists], value.shape)
    if dtype.kind in "Mm":
        # Times of NumPy are opaque in a file, with a tag that only h5py knows.
        value, dtype = value.view(f"V{dtype.itemsize}"), np.dtype(f"V{dtype.itemsize}")
    if dtype.kind == "V":
        return np.frombuffer(value.tobytes(), "u1").reshape(*value.shape, dtype.itemsize)
    return value


class Lists:
    def __init__(self, lists, shape):
        self.lists, self.shape = lists, shape


def text(value):
    if isinstance(value, (bytes, np.bytes_)):
        return bytes(value).decode("utf-8", "surrogateescape")
    return "" if value is None else str(value)


def nested(value, function):
    if value.ndim == 0:
        return function(value[()])
    return [nested(np.asarray(part, dtype=value.dtype), function) for part in value]


def differ(ours, theirs, file, where=""):
    """Says how two things differ, or None."""
    if isinstance(theirs, dict):
        if isinstance(ours, np.ndarray) and ours.dtype.kind == "c" and len(theirs) == 2:
            # A table for h5py. NumPy has no complex numbers of 4 bytes, so these have more digits.
            parts = [ours.real, ours.imag]
            theirs = {name: part.astype("f4") if part.dtype.itemsize == 2 else part for name, part in theirs.items()}
            return first(numbers(*both, f"{where}.{name}") for name, both in zip(theirs, zip(parts, theirs.values())))
        if not isinstance(ours, dict) or list(ours) != list(theirs):
            return f"{where}: the parts are {list(ours) if isinstance(ours, dict) else type(ours)}, not {list(theirs)}"
        return first(differ(ours[name], theirs[name], file, f"{where}.{name}") for name in theirs)
    if isinstance(theirs, Lists):
        if theirs.shape == ():
            ours = [ours]
        elif isinstance(ours, h5.Ragged):
            if ours.shape != theirs.shape:
                return f"{where}: the lists have the shape {ours.shape}, not {theirs.shape}"
            ours = list(ours)
        else:
            ours = flat(ours, len(theirs.shape))
        if len(ours) != len(theirs.lists):
            return f"{where}: there are {len(ours)} lists, not {len(theirs.lists)}"
        return first(differ(*both, file, f"{where}[{i}]") for i, both in enumerate(zip(ours, theirs.lists)))
    if isinstance(theirs, h5py.Reference):
        if not isinstance(ours, h5.Reference):
            return f"{where}: {ours!r} is no reference"
        try:
            there = file[theirs]
        except (KeyError, ValueError):
            return None  # there is nothing that h5py knows
        if h5py.h5o.get_info(there.id).addr != ours.address:
            return f"{where}: refers to {ours.address}, not to {there}"
        return None
    if isinstance(theirs, h5py.RegionReference):
        there = file[theirs]
        if not isinstance(ours, h5.Reference) or h5py.h5o.get_info(there.id).addr != ours.address:
            return f"{where}: refers to {ours}, not to {there}"
        chosen = h5py.h5r.get_region(theirs, there.id)
        wanted, got = np.zeros(there.shape, bool), np.zeros(there.shape, bool)
        if chosen.get_select_type() == h5py.h5s.SEL_POINTS:
            wanted[tuple(chosen.get_select_elem_pointlist().T)] = True
        elif chosen.get_select_type() == h5py.h5s.SEL_HYPERSLABS:
            for start, end in chosen.get_select_hyper_blocklist():
                wanted[tuple(map(slice, start, end + 1))] = True
        else:
            wanted[...] = True
        for box in ours.region if ours.region is not None else [...]:
            got[box] = True
        return None if (wanted == got).all() else f"{where}: another part of {there.name}"
    if isinstance(theirs, list):
        if not isinstance(ours, list) or len(ours) != len(theirs):
            return f"{where}: {short(ours)}, not {short(theirs)}"
        return first(differ(*both, file, f"{where}[{i}]") for i, both in enumerate(zip(ours, theirs)))
    if isinstance(theirs, np.ndarray):
        return numbers(ours, theirs, where)
    return None if ours == theirs else f"{where}: {short(ours)}, not {short(theirs)}"


def numbers(ours, theirs, where):
    is_array = isinstance(ours, np.ndarray)
    if not is_array:
        try:
            ours = np.asarray(ours, dtype=theirs.dtype.newbyteorder("="))
        except (TypeError, ValueError, OverflowError) as error:
            return f"{where}: {short(ours)} is not {short(theirs)}: {error}"
    native = theirs.dtype.newbyteorder("=")
    if not is_array and theirs.size == 0:
        # Lists do not say how long the axes are behind one without elements.
        ours = ours.reshape(theirs.shape) if ours.size == 0 else ours
    if ours.shape != theirs.shape:
        return f"{where}: the shape is {ours.shape}, not {theirs.shape}"
    if ours.dtype != native:
        return f"{where}: the type is {ours.dtype}, not {native}"
    theirs = theirs.astype(native)
    if ours.tobytes() == theirs.tobytes():
        return None
    # Any NaN is as good as another.
    wrong = ~((ours == theirs) | ((ours != ours) & (theirs != theirs)))
    if not wrong.any():
        return None
    place = tuple(np.argwhere(wrong)[0])
    return (
        f"{where}: {wrong.sum()} of {wrong.size} differ, the first at {place}: {ours[place]!r}, not {theirs[place]!r}"
    )


def flat(lists, depth):
    for _ in range(depth - 1):
        lists = [entry for part in lists for entry in part]
    return lists


def first(differences):
    return next((difference for difference in differences if difference is not None), None)


def short(value):
    value = repr(value)
    return value if len(value) < 100 else value[:97] + "..."


def picks(shape, count, dice):
    """Some indexes for this shape."""
    for _ in range(count):
        key, has_list = [], False
        for length in shape:
            kind = dice.choice("nsssla")
            if length == 0 or kind == "a":
                key.append(slice(None))
            elif kind == "n":
                key.append(dice.randrange(-length, length))
            elif kind == "l" and not has_list:
                has_list = True
                key.append([dice.randrange(length) for _ in range(dice.randrange(1, 9))])
            else:
                start, end = sorted((dice.randrange(length + 1), dice.randrange(length + 1)))
                end = min(end, start + 3000)
                key.append(slice(start, end, dice.choice([None, 1, 1, 2, 3, 7, 100])))
        yield tuple(key)


def theirs_at(dataset, key):
    """h5py wants lists that are sorted and have nothing twice."""
    lists = [axis for axis, pick in enumerate(key) if isinstance(pick, list)]
    if not lists:
        value = dataset[key]
        if h5py.check_vlen_dtype(dataset.dtype) is not None and all(isinstance(pick, int) for pick in key):
            # A list on its own should not look like an array of lists.
            one = np.empty((), object)
            one[()] = value
            return one if key or dataset.shape == () else value
        return value
    axis = lists[0]
    places = sorted(set(key[axis]))
    value = dataset[key[:axis] + (places,) + key[axis + 1 :]]
    out = sum(not isinstance(pick, int) for pick in key[:axis])
    return np.take(value, [places.index(place) for place in key[axis]], axis=out)


def is_gap(error):
    """Whether h5py cannot read something that is right, which it has never learned."""
    return any(text in str(error) for text in GAPS)


GAPS = [
    "no appropriate function for conversion path",
    "Unknown reference type",
    "Insufficient precision",
    "cannot reshape array",
    "src and dest dataspaces have different number of elements",
]


def compare_dataset(ours, theirs, file, dice, count=6):
    try:
        size = theirs.nbytes
    except Exception as error:
        return [] if is_gap(error) else [f"h5py says {error}, and we open it"]
    if theirs.shape is None and ours.shape is None:
        return [] if ours[()] is None else ["has something, and should have nothing"]
    found = []
    if ours.shape != theirs.shape:
        return [f"the shape is {ours.shape}, not {theirs.shape}"]
    if ours.maxshape != theirs.maxshape:
        found.append(f"maxshape is {ours.maxshape}, not {theirs.maxshape}")
    if ours.chunks != theirs.chunks and not theirs.is_virtual:
        found.append(f"chunks is {ours.chunks}, not {theirs.chunks}")
    keys = [()] if size <= LARGE else []
    if theirs.shape:
        keys += picks(theirs.shape, count, dice)
    for key in keys:
        try:
            wanted = expect(theirs_at(theirs, key), theirs.dtype)
        except Exception as error:
            if is_gap(error):
                return found
            wanted = error
        try:
            got = ours[key]
        except Exception as error:
            if not isinstance(wanted, Exception):
                found.append(f"{key}: {type(error).__name__}: {error}, and h5py reads it")
                break
            continue
        if isinstance(wanted, Exception):
            found.append(f"{key}: h5py says {type(wanted).__name__}: {wanted}, and we read {short(got)}")
            break
        if difference := differ(got, wanted, file):
            found.append(f"{key}{difference}")
            break
    return found


def compare_attributes(ours, theirs, file):
    try:
        names = list(theirs)
    except Exception as error:
        return [f"h5py cannot list the attributes: {error}"]
    if list(ours) != names:
        return [f"the attributes are {list(ours)}, not {names}"]
    found = []
    for name in names:
        try:
            wanted = theirs[name]
            attribute = theirs.get_id(name)
            wanted = None if isinstance(wanted, h5py.Empty) else expect(wanted, attribute.dtype)
        except Exception as error:
            if is_gap(error):
                continue
            wanted = error
        try:
            got = ours[name]
        except Exception as error:
            if not isinstance(wanted, Exception):
                found.append(f"@{name}: {type(error).__name__}: {error}, and h5py reads it")
            continue
        if isinstance(wanted, Exception):
            found.append(f"@{name}: h5py says {type(wanted).__name__}: {wanted}, and we read {short(got)}")
        elif difference := differ(got, wanted, file):
            found.append(f"@{name}{difference}")
    return found


def compare(path, seed=0, against=None, **options):
    """Everything in which we differ from h5py for this file, or from what h5py finds in another one."""
    dice = random.Random(seed)
    try:
        theirs = h5py.File(against or path, "r")
    except Exception as error:
        try:
            h5.File(path, library="numpy", **options)
        except Exception:
            return []
        return [f"h5py says {error}, and we open it"]
    with theirs:
        try:
            ours = h5.File(path, library="numpy", **options)
        except Exception as error:
            return [f"{type(error).__name__}: {error}, and h5py opens it"]
        try:
            root = h5py.h5o.get_info(theirs.id)
        except Exception as error:
            return [f"h5py says {error}, and we open it"]
        return list(below(ours, theirs, theirs, dice, {(root.fileno, root.addr)}))


def below(ours, theirs, file, dice, seen):
    yield from (f"{theirs.name}: {found}" for found in compare_attributes(ours.attrs, theirs.attrs, file))
    try:
        names = list(theirs)
    except Exception as error:
        yield f"{theirs.name}: h5py cannot list it: {error}"
        return
    if ours.keys() != names:
        yield f"{theirs.name}: the names are {ours.keys()}, not {names}"
        return
    for name in names:
        path = f"{theirs.name.rstrip('/')}/{name}"
        try:
            wanted = theirs[name]
        except Exception as error:
            wanted = error
        try:
            got = ours[name]
        except Exception as error:
            if not isinstance(wanted, Exception):
                yield f"{path}: {type(error).__name__}: {error}, and h5py opens it"
            continue
        if isinstance(wanted, Exception):
            yield f"{path}: h5py says {type(wanted).__name__}: {wanted}, and we open it"
            continue
        info = h5py.h5o.get_info(wanted.id)
        if (info.fileno, info.addr) in seen:
            continue
        seen.add((info.fileno, info.addr))
        if isinstance(wanted, h5py.Group) != isinstance(got, h5.Group):
            yield f"{path}: {got!r}, not {wanted!r}"
        elif isinstance(wanted, h5py.Group):
            yield from below(got, wanted, wanted.file, dice, seen)
        else:
            if isinstance(wanted, h5py.Datatype):
                if not isinstance(got, h5.Datatype):
                    yield f"{path}: {got!r}, not {wanted!r}"
                    continue
            else:
                yield from (f"{path}: {found}" for found in compare_dataset(got, wanted, wanted.file, dice))
            yield from (f"{path}: {found}" for found in compare_attributes(got.attrs, wanted.attrs, wanted.file))


if __name__ == "__main__":
    count = 0
    for path in sys.argv[1:]:
        found = compare(path)
        count += len(found)
        print(f"{path}: {'the same' if not found else ''}", *(f"\n  {line[:400]}" for line in found[:12]), flush=True)
        if len(found) > 12:
            print(f"  and {len(found) - 12} more")
    sys.exit(count > 0)
