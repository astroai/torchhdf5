"""Compares what `torchhdf5.h5py` gives with what h5py gives, down to the types of all things.

python tests/alike.py FILE...
"""
# ruff: noqa: B023  All these functions are called at once.

import sys

import h5py
import hdf5plugin  # noqa: F401  so that h5py knows more filters
import numpy as np

import torchhdf5.h5py as ours_h5py

LARGE = 1 << 26
ABOUT = ["shape", "maxshape", "ndim", "size", "nbytes", "chunks", "compression", "compression_opts", "shuffle"]
ABOUT += ["fletcher32", "scaleoffset", "fillvalue", "is_virtual", "is_scale", "name"]


def attempt(work):
    """The answer of `work`, or its error."""
    try:
        return work()
    except Exception as error:
        return error


def notes(dtype):
    """What h5py has noted about a dtype, and what NumPy does not compare."""
    if dtype.subdtype:
        return dtype.shape, notes(dtype.base)
    if dtype.names:
        return dtype.itemsize, [(name, dtype.fields[name][1], notes(dtype[name])) for name in dtype.names]
    found = dict(dtype.metadata or {})
    if "vlen" in found and found["vlen"] not in (str, bytes):
        found["vlen"] = notes(np.dtype(found["vlen"]))
    if "ref" in found:
        found["ref"] = found["ref"].__name__
    return str(dtype), found


def differ(ours, theirs, where, files):
    """Says how two things differ, or None."""
    if isinstance(theirs, Exception):
        # What the HDF5 library cannot do is no example.
        return None
    if isinstance(ours, Exception):
        return f"{where}: {ours!r}, not {theirs!r}"
    if type(ours).__name__ != type(theirs).__name__:
        return f"{where}: {type(ours).__name__} {ours!r}, not {type(theirs).__name__} {theirs!r}"
    if isinstance(theirs, h5py.Empty):
        return None if notes(ours.dtype) == notes(theirs.dtype) else f"{where}: {ours.dtype}, not {theirs.dtype}"
    if isinstance(theirs, h5py.Reference):
        if bool(ours) != bool(theirs):
            return f"{where}: {ours!r}, not {theirs!r}"
        if not theirs:
            return None
        here, there = (attempt(lambda pair=pair: pair[0][pair[1]]) for pair in zip(files, (ours, theirs)))
        # An object can have several names.
        if isinstance(there, Exception) or here.name == there.name or files[0][there.name] == here:
            return None
        return f"{where}: a reference to {here!r}, not {there!r}"
    if isinstance(theirs, (np.ndarray, np.generic)):
        if notes(ours.dtype) != notes(theirs.dtype):
            return f"{where}: the type is {notes(ours.dtype)}, not {notes(theirs.dtype)}"
        if ours.shape != theirs.shape:
            return f"{where}: the shape is {ours.shape}, not {theirs.shape}"
        if theirs.dtype.names:
            return first(differ(ours[name], theirs[name], f"{where}.{name}", files) for name in theirs.dtype.names)
        if theirs.dtype.kind == "O":
            pairs = zip(ours.reshape(-1), theirs.reshape(-1))
            return first(differ(*pair, f"{where}[{i}]", files) for i, pair in enumerate(pairs))
        if ours.tobytes() == theirs.tobytes() or np.array_equal(ours, theirs, equal_nan=theirs.dtype.kind in "fcMm"):
            return None
        return f"{where}: {short(ours)}, not {short(theirs)}"
    if isinstance(theirs, (list, tuple)):
        if len(ours) != len(theirs):
            return f"{where}: {short(ours)}, not {short(theirs)}"
        return first(differ(*pair, f"{where}[{i}]", files) for i, pair in enumerate(zip(ours, theirs)))
    return None if ours == theirs else f"{where}: {short(ours)}, not {short(theirs)}"


def first(differences):
    return next(filter(None, differences), None)


def short(thing):
    text = str(attempt(lambda: repr(thing)))
    return text if len(text) < 200 else f"{text[:200]}…"


def picks(dataset):
    """Some parts of a dataset."""
    keys = [()] if dataset.nbytes < LARGE else []
    if not dataset.shape or 0 in dataset.shape:
        return keys
    keys += [0, -1, slice(0, 3), (Ellipsis, 0), (Ellipsis, slice(None, None, 2)), sorted({0, dataset.shape[0] - 1})]
    if dataset.dtype.names:
        keys += [dataset.dtype.names[0], (0, dataset.dtype.names[-1])]
    return keys if dataset.nbytes < LARGE else [0] if dataset[0:0].size == 0 and dataset.nbytes < LARGE << 6 else []


def alike(ours, theirs, files, seen):
    """What is different in a group."""
    names = attempt(lambda: list(theirs))
    if found := differ(attempt(lambda: list(ours)), names, theirs.name, files):
        yield found
        return
    if isinstance(names, Exception):
        return
    for name in names:
        where = f"{theirs.name.rstrip('/')}/{name}"
        links = [attempt(lambda group=group: group.get(name, getlink=True)) for group in (ours, theirs)]
        if type(links[0]).__name__ != type(links[1]).__name__ or repr(links[0]) != repr(links[1]) and vars(links[1]):
            yield f"{where}: {links[0]!r}, not {links[1]!r}"
        own, wanted = (attempt(lambda group=group: group[name]) for group in (ours, theirs))
        if isinstance(wanted, Exception) or isinstance(own, Exception):
            if not isinstance(wanted, Exception) or not isinstance(own, Exception) and isinstance(wanted, KeyError):
                yield f"{where}: {short(own)}, not {short(wanted)}"
            continue
        if type(own).__name__ != type(wanted).__name__:
            yield f"{where}: {short(own)}, not {short(wanted)}"
            continue
        info = h5py.h5o.get_info(wanted.id)
        if (info.fileno, info.addr) in seen:
            continue
        seen.add((info.fileno, info.addr))
        yield from attributes(own, wanted, where, files)
        if isinstance(wanted, h5py.Group):
            yield from alike(own, wanted, files, seen)
            continue
        kinds = [attempt(lambda thing=thing: notes(thing.dtype)) for thing in (own, wanted)]
        if isinstance(kinds[1], Exception):
            # h5py does not know the type.
            continue
        if isinstance(kinds[0], Exception) or kinds[0] != kinds[1]:
            yield f"{where}: the type is {kinds[0]}, not {kinds[1]}"
            continue
        if isinstance(wanted, h5py.Datatype):
            continue
        for about in ABOUT:
            here, there = (attempt(lambda thing=thing: getattr(thing, about)) for thing in (own, wanted))
            if found := differ(here, there, f"{where}.{about}", files):
                yield found
        if wanted.shape is None:
            pairs = [(attempt(lambda: own[()]), attempt(lambda: wanted[()]))]
            yield from filter(None, (differ(*pair, where, files) for pair in pairs))
            continue
        for key in picks(wanted):
            here, there = (attempt(lambda thing=thing: thing[key]) for thing in (own, wanted))
            if found := differ(here, there, f"{where}[{key}]", files):
                yield found
                break


def attributes(ours, theirs, where, files):
    names = attempt(lambda: list(theirs.attrs))
    if found := differ(attempt(lambda: list(ours.attrs)), names, f"{where}.attrs", files):
        yield found
        return
    if not isinstance(names, Exception):
        for name in names:
            here, there = (attempt(lambda thing=thing: thing.attrs[name]) for thing in (ours, theirs))
            if found := differ(here, there, f"{where}.attrs[{name}]", files):
                yield found


def compare(path, right=None, module=ours_h5py):
    """All differences between what a module gives for a file and what h5py gives for it, or for the file `right`."""
    theirs = attempt(lambda: h5py.File(right or path))
    ours = attempt(lambda: module.File(path))
    if isinstance(theirs, Exception) or isinstance(ours, Exception):
        return [] if isinstance(theirs, Exception) else [f"{ours!r}, not {theirs!r}"]
    with theirs, ours:
        files, seen = (ours, theirs), set()
        return [*attributes(ours, theirs, "/", files), *alike(ours, theirs, files, seen)]


if __name__ == "__main__":
    for name in sys.argv[1:]:
        for difference in compare(name):
            print(f"{name.rsplit('/', 1)[-1]}: {difference}")
