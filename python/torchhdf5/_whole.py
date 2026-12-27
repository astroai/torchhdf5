"""Whole files with one call."""

import json
import sys
from collections.abc import Mapping

from ._native import Dataset, File, Writer

# An attribute of the file with this name says for some paths what was there in Python, as JSON. A tensor and a text need
# no word. Whoever reads the file without it finds the same names and numbers.
NOTES = "torchhdf5 notes"
# From so many names on, a group in a file is sorted, and does not keep their order.
MANY = 1024
# All whole numbers up to here are floats too.
EXACT = 1 << 53


def load(path, library="torch", *, group=None, device=None, threads=None, **options):
    """Everything in a file, in memory: dicts for its groups, and in them tensors, texts and so on.

    What `save` has written comes back as it was. `group` is a path in the file, for a part of it: a group, or a single
    dataset. `device` is where tensors of PyTorch should be. `library` and `options` are those of `File`.
    `file.load()` and `file["group"].load()` do the same for open files, without a look at what `save` has noted.
    """
    with File(path, library, **options) as file:
        name = (group or "").strip("/")
        one = file[name] if name else file
        value = one.read(threads=threads) if isinstance(one, Dataset) else one.load(threads=threads)
        notes = file.attrs.get(NOTES)
    if notes is not None:
        value = restore(value, json.loads(notes), name)
    return value if device is None else move(value, device, {})


def save(path, data, *, attrs=None, replace=False, threads=None, **how):
    """Writes a dict of tensors, texts, numbers, lists and other dicts, which become groups.

    That can be a whole checkpoint, such as `{"model": model.state_dict(), "optimizer": optimizer.state_dict()}`. `load`
    gives all of it back as it was, with tensors for all arrays. No code comes along, unlike with pickle: an object of any
    other class is an error.

    `how` is what `Writer.write` takes, and goes for all tensors: `compression`, `level`, `chunks`, `shuffle` and
    `checksum`.
    Unless `replace` is true, there must be no file with this name. The file is there when it is complete.
    """
    if not isinstance(data, Mapping):
        raise TypeError(f"a file has a name for everything in it, so this has to be a dict and not {kind(data)}")
    with Writer(path, replace=replace, threads=threads) as file:
        tree = Tree(file, how)
        tree.members("", data)
        if tree.notes:
            file.set_attrs("/", {NOTES: json.dumps(tree.notes)})
        if attrs:
            file.set_attrs("/", attrs)


def kind(value):
    return f"{type(value).__module__}.{type(value).__qualname__}".removeprefix("builtins.")


class Tree:
    """Writes things of Python into a file, and notes what the file alone does not say."""

    def __init__(self, file, how):
        self.file, self.how = file, how
        self.notes = {}
        self.known = {}  # where tensors are already
        self.torch = sys.modules.get("torch")
        # Numbers of NumPy are numbers.
        self.number_types = (
            getattr(sys.modules.get("numpy"), "number", ()),
            getattr(sys.modules.get("numpy"), "bool_", ()),
        )

    def put(self, path, value):
        torch = self.torch
        if isinstance(value, self.number_types):
            value = value.item()
        if value is None or isinstance(value, str):
            self.file[path] = value
        elif isinstance(value, Mapping):
            self.file.group(path)
            self.members(path, value)
        elif torch and isinstance(value, torch.Tensor):
            self.tensor(path, value)
        elif torch and isinstance(value, (torch.dtype, torch.device)):
            self.file[path] = str(value).removeprefix("torch.")
            self.notes[path] = "dtype" if isinstance(value, torch.dtype) else "device"
        elif type(value) in (bool, int, float, complex):
            self.number(path, value)
        elif isinstance(value, (list, tuple)):
            self.list(path, value)
        elif isinstance(value, bytes):
            self.file[path] = memoryview(value) if value else []
            self.notes[path] = "bytes"
        else:
            try:
                self.file.write(path, value, **self.how)
            except TypeError as error:
                raise TypeError(
                    f"{path} is a {kind(value)}. A file can have tensors, numbers, texts, None, and lists and dicts of them"
                ) from error

    def members(self, path, data):
        names = self.names(path, data)
        for name, value in zip(names, data.values()):
            self.put(f"{path}/{name}" if path else name, value)

    def names(self, path, data):
        """The names of what is in a dict."""
        keys = list(data)
        if all(type(key) is int for key in keys):
            if keys:
                self.notes[path] = "numbers"
            names = [str(key) for key in keys]
            if len(keys) > MANY:
                self.notes[path] = {"keys": keys, "names": names}
            return names
        if all(isinstance(key, str) and is_path(key) for key in keys) and not any(is_inside(key, data) for key in keys):
            # A slash in a name makes groups, as everywhere in HDF5.
            if len(keys) > MANY or any("/" in key for key in keys):
                self.notes[path] = {"keys": keys, "names": keys}
            return keys
        if strange := [key for key in keys if type(key) not in (str, int, float, bool, type(None))]:
            raise TypeError(
                f"{path or 'data'} has a {kind(strange[0])} as a key, and only numbers and texts can be keys"
            )
        names = [str(number) for number in range(len(keys))]
        self.notes[path] = {"keys": keys, "names": names}
        return names

    def number(self, path, value):
        self.notes[path] = type(value).__name__
        if type(value) is int and not -(1 << 63) <= value < 1 << 64:
            value = str(value)
        self.file[path] = value

    def list(self, path, value):
        torch = self.torch
        if torch and isinstance(value, torch.Size):
            note = "size"
        elif type(value) in (list, tuple):
            note = type(value).__name__
        else:
            raise TypeError(f"{path} is a {kind(value)}, and only plain lists and tuples come back as they were")
        value = [one.item() if isinstance(one, self.number_types) else one for one in value]
        value = value if note == "list" else tuple(value)
        if torch and self.is_row(value):
            # Not one dataset for each number.
            self.tensor(path, torch.stack([one.detach() for one in value]))
            self.notes[path] = {"tensors": note}
            return
        levels, leaves = flatten(value)
        kinds = {type(one) for one in leaves}
        is_small = int not in kinds or all(-(1 << 63) <= one < 1 << 63 for one in leaves if type(one) is int)
        if levels and len(kinds) < 2 and kinds <= {bool, int, float, complex} and is_small:
            self.file[path] = value
            note = note if len(levels) == 1 else {"levels": levels}
        elif levels and kinds == {str} and not any("\0" in one for one in leaves):
            self.file[path] = value
            if set(levels) == {"list"}:
                return
            note = note if len(levels) == 1 else {"levels": levels}
        elif (
            len(levels) == 1
            and kinds == {int, float}
            and all(type(one) is float or -EXACT <= one <= EXACT for one in value)
        ):
            self.file[path] = list(value)
            note = {note: [i for i, one in enumerate(value) if type(one) is int]}
        else:
            self.file.group(path)
            for number, one in enumerate(value):
                self.put(f"{path}/{number}", one)
        self.notes[path] = note

    def is_row(self, value):
        """Whether these are tensors with one number each, all of the same kind."""
        if len(value) < 2 or not all(isinstance(one, self.torch.Tensor) and one.ndim == 0 for one in value):
            return False
        kinds, places = {(one.dtype, one.device, one.layout) for one in value}, {one.data_ptr() for one in value}
        return len(kinds) == 1 and len(places) == len(value) and value[0].dtype.itemsize > 1

    def tensor(self, path, value):
        torch = self.torch
        value = value.detach()
        if value.layout != torch.strided:
            return self.sparse(path, value)
        if value.is_quantized or value.is_nested or value.device.type == "meta":
            what = "without numbers" if value.device.type == "meta" else "of numbers that only PyTorch knows"
            raise TypeError(f"{path} is a tensor {what}, which has no place in the file")
        same = (value.dtype, value.device, value.shape, value.stride(), value.is_conj(), value.is_neg())
        same = (value.data_ptr(), *same) if value.numel() and value.data_ptr() else None
        if same in self.known:
            return self.file.link(path, self.known[same][0])
        try:
            self.file.write(path, value, **self.how)
        except TypeError:
            if value.dtype.is_complex or value.dtype.is_floating_point and value.dtype.itemsize > 1:
                raise
            # Floats of 8 bits have no type in HDF5 that all programs know.
            self.file.write(path, value.contiguous().reshape(-1).view(torch.uint8).reshape(value.shape), **self.how)
            self.notes[path] = {"view": str(value.dtype).removeprefix("torch.")}
        if same:
            # The tensor stays here too, so that no other one gets its memory meanwhile.
            self.known[same] = (path, value)
        return None

    def sparse(self, path, value):
        layout = str(value.layout).removeprefix("torch.sparse_")
        if layout == "coo":
            note = {"sparse": layout, "shape": list(value.shape), "is_coalesced": value.is_coalesced()}
            parts = {"indices": value._indices(), "values": value._values()}
        elif layout in ("csr", "bsr"):
            note = {"sparse": layout, "shape": list(value.shape)}
            parts = {"indptr": value.crow_indices(), "indices": value.col_indices(), "data": value.values()}
        elif layout in ("csc", "bsc"):
            note = {"sparse": layout, "shape": list(value.shape)}
            parts = {"indptr": value.ccol_indices(), "indices": value.row_indices(), "data": value.values()}
        else:
            raise TypeError(f"{path} is a tensor with the layout {value.layout}, which has no place in the file")
        self.file.group(path)
        for name, part in parts.items():
            self.tensor(f"{path}/{name}", part)
        self.notes[path] = note


def is_path(key):
    try:
        size = len(key.encode())
    except UnicodeEncodeError:
        return False
    return size < 1 << 15 and "\0" not in key and not {"", "."} & set(key.split("/"))


def is_inside(key, data):
    """Whether another key leads to a part of this path."""
    while "/" in key:
        key = key.rpartition("/")[0]
        if key in data:
            return True
    return False


def flatten(value):
    """Which lists are in which, and what is in the innermost ones, if all of a level have the same type and length."""
    levels, some = [], [value]
    while some and type(some[0]) in (list, tuple):
        if any(type(one) is not type(some[0]) or len(one) != len(some[0]) for one in some):
            return [], []
        levels.append(type(some[0]).__name__)
        some = [part for one in some for part in one]
    # Without anything in it, a list of lists would not come back.
    return (levels, some) if some or len(levels) == 1 else ([], [])


def restore(tree, notes, group=""):
    """What was in Python, from what is in the file. `tree` is what the group has."""
    own = {}
    for path, note in notes.items():
        if path == group:
            own[()] = note
        elif not group or path.startswith(group + "/"):
            own[tuple(path[len(group) + bool(group) :].split("/"))] = note
    # What is inside comes first, because a dict can become a list.
    for path in sorted(own, key=len, reverse=True):
        if not path:
            tree = one(tree, own[path])
            continue
        place = tree
        for name in path[:-1]:
            place = place[name]
        place[path[-1]] = one(place[path[-1]], own[path])
    return tree


def one(value, note):
    """A thing of Python from what the file has in its place."""
    what, more = next(iter(note.items())) if isinstance(note, dict) else (note, None)
    if what in ("bool", "int", "float", "complex"):
        return int(value) if isinstance(value, str) else value.item()
    if what in ("list", "tuple", "size"):
        if isinstance(value, dict):
            value = [value[str(number)] for number in range(len(value))]
        elif not isinstance(value, list):
            value = value.tolist()
        for i in more or ():
            value[i] = int(value[i])
        return value if what == "list" else size(value) if what == "size" else tuple(value)
    if what == "tensors":
        return list(value) if more == "list" else tuple(value)
    if what == "levels":
        return nest(value if isinstance(value, list) else value.tolist(), more)
    if what == "numbers":
        return {int(name): value[name] for name in value}
    if what == "keys":
        return {key: at(value, name) for key, name in zip(more, note["names"])}
    if what == "bytes":
        return bytes(value.tolist())
    if what == "dtype":
        return dtype(value)
    if what == "device":
        return torch().device(value)
    if what == "view":
        value = torch().as_tensor(value)
        return value.reshape(-1).view(dtype(more)).reshape(value.shape)
    if what == "sparse":
        return sparse(value, note)
    raise ValueError(f"a newer torchhdf5 has written this file, with a {what} that this one does not know")


def torch():
    import torch

    return torch


def dtype(name):
    found = getattr(torch(), name, None)
    if not isinstance(found, torch().dtype):
        raise ValueError(f"this PyTorch has no type {name!r}")
    return found


def nest(value, levels):
    if len(levels) > 1:
        value = [nest(one, levels[1:]) for one in value]
    return tuple(value) if levels[0] == "tuple" else value


def size(value):
    return torch().Size(value)


def at(value, name):
    for part in name.split("/"):
        value = value[part]
    return value


def sparse(parts, note):
    torch_, shape = torch(), note["shape"]
    if note["sparse"] not in ("coo", "csr", "csc", "bsr", "bsc"):
        raise ValueError(f"there is no layout {note['sparse']!r}")
    if note["sparse"] == "coo":
        value = torch_.sparse_coo_tensor(parts["indices"], parts["values"], shape, check_invariants=True)
        return value._coalesced_(note["is_coalesced"])
    layout = getattr(torch_, f"sparse_{note['sparse']}")
    parts = parts["indptr"], parts["indices"], parts["data"]
    return torch_.sparse_compressed_tensor(*parts, shape, layout=layout, check_invariants=True)


def move(value, device, known):
    """The same with all tensors on another device. Shared ones stay shared."""
    if isinstance(value, dict):
        return {key: move(one, device, known) for key, one in value.items()}
    if type(value) in (list, tuple):
        return type(value)(move(one, device, known) for one in value)
    if not isinstance(value, torch().Tensor):
        return value
    if id(value) not in known:
        known[id(value)] = value.to(device)
    return known[id(value)]
