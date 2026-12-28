"""Random changes to random files.

As a program:
    python tests/edits.py compare FIRST COUNT STEPS    h5py and torchhdf5 do the same, and then the files have to be equal
    python tests/edits.py kill FIRST COUNT STEPS       a program ends in the middle of a change, at each of its writes
    python tests/edits.py damage FIRST COUNT STEPS     torchhdf5 changes damaged copies of a file

FIRST is the number of the first file, and each file gets STEPS changes. The second one needs a C compiler and Linux.
"""

import ctypes
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np

import torchhdf5 as h5

VERSIONS = [None, "earliest", "latest", ("earliest", "v108"), ("v108", "v108"), ("v110", "v110")]
TYPES = ["f4", "f8", "i2", "i8", "u1", ">i4", "f2", "?"]
OPTIONS = [
    {},
    {},
    {"chunks": True},
    {"compression": "gzip"},
    {"compression": "gzip", "shuffle": True},
    {"compression": "lzf"},
    {"fletcher32": True},
    {"chunks": True, "fletcher32": True, "compression": "gzip", "compression_opts": 1},
]
TABLE = np.dtype([("time", "f8"), ("place", "f4", (3,)), ("count", "i4")])
LETTERS = "abcdefghijklmnopqrstuvwxyz"


class Different(Exception):
    """Two files that should be equal are not."""


def plain(value):
    """An array as something that can be compared, whatever the order of its bytes is."""
    if isinstance(value, np.ndarray) and value.dtype.kind == "O":
        return [item.tolist() if hasattr(item, "tolist") else item for item in value.ravel()]
    value = np.asarray(value)
    value = value.astype(value.dtype.newbyteorder("<"))
    return value.shape, value.dtype.str, str(value.dtype), value.tobytes()


def contents(file):
    """Everything that h5py finds in a file, by path."""
    found = {}

    def attributes(thing):
        return {name: plain(value) for name, value in thing.attrs.items()}

    def values(thing):
        for part in thing.virtual_sources() if thing.is_virtual else ():
            source = thing.file.get(part.dset_name)
            if not isinstance(source, h5py.Dataset):
                return "from nowhere"
            if part.src_space.get_select_type() != h5py.h5s.SEL_ALL:
                ends = part.src_space.get_select_bounds()[1]
                # The HDF5 library sometimes fails if there are fewer elements now.
                if len(ends) != source.ndim or any(
                    end >= length for end, length in zip(ends, source.shape, strict=True)
                ):
                    return "from outside"
            elif source.shape != thing.shape:
                return "from another shape"
        return plain(thing[()])

    def walk(group, path):
        found[path] = {"kind": "group", "attributes": attributes(group), "names": sorted(group)}
        for name in group:
            here = f"{path}/{name}"
            link = group.get(name, getlink=True)
            if not isinstance(link, h5py.HardLink):
                found[here] = {"kind": type(link).__name__, **vars(link)}
                continue
            thing = group[name]
            if isinstance(thing, h5py.Group):
                walk(thing, here)
                continue
            found[here] = {
                "kind": "dataset",
                "shape": thing.shape,
                "maxshape": thing.maxshape,
                "names": h5py.h5o.get_info(thing.id).rc,
                "attributes": attributes(thing),
                "values": values(thing),
            }

    walk(file, "")
    return found


def compare(one, other):
    """Says what is different, if anything is."""
    for path in sorted(set(one) | set(other)):
        a, b = one.get(path, {}), other.get(path, {})
        for part in sorted(set(a) | set(b)):
            if a.get(part) != b.get(part):
                raise Different(f"{path}: {part}\n{str(a.get(part))[:300]}\n{str(b.get(part))[:300]}")


def library(file):
    return h5py if isinstance(file, h5py.File) else h5


class Edits:
    """Changes that depend only on the seed and on what is in the file."""

    def __init__(self, seed):
        self.dice = random.Random(seed)
        self.numbers = np.random.default_rng(seed)
        self.log = []

    def data(self, shape, dtype):
        dtype = np.dtype(dtype)
        if dtype.names:
            table = np.empty(shape, dtype)
            for name in dtype.names:
                table[name] = self.data(table[name].shape, table[name].dtype)
            return table
        if dtype.kind == "f":
            return np.asarray(self.numbers.normal(size=shape)).astype(dtype)
        return np.asarray(self.numbers.integers(0, 120, size=shape)).astype(dtype)

    def text(self, letters, most):
        return "".join(self.dice.choices(letters, k=self.dice.randrange(most)))

    def new_dataset(self, name):
        """A function that makes a dataset in a file."""
        dice = self.dice
        kind = dice.random()
        if kind < 0.1:
            text = self.text("abcäöü ", 40)
            return lambda file: file.__setitem__(name, text)
        if kind < 0.2:
            texts = [self.text("xyzß", 20) for _ in range(dice.randrange(1, 30))]
            return lambda file: file.create_dataset(name, data=texts, dtype=h5py.string_dtype())
        if kind < 0.27:
            lists = np.empty(dice.randrange(1, 20), object)
            for i in range(len(lists)):
                lists[i] = self.data(dice.randrange(9), "i4")
            return lambda file: file.create_dataset(name, data=lists, dtype=h5py.vlen_dtype("i4"))
        shape = tuple(dice.choice([1, 2, 3, 5, 8, 17, 40, 100]) for _ in range(dice.choice([0, 1, 1, 2, 2, 3])))
        dtype = TABLE if kind < 0.35 else dice.choice(TYPES)
        options = dict(dice.choice(OPTIONS)) if shape else {}
        most = shape
        if shape and dice.random() < 0.5:
            most = tuple(None if dice.random() < 0.6 else length + dice.choice([0, 3, 50]) for length in shape)
            options["maxshape"] = most
        if shape and options and dice.random() < 0.6:
            ends = [2 * length if end is None else length for length, end in zip(shape, most)]
            options["chunks"] = tuple(dice.randrange(1, min(end, 30) + 1) for end in ends)
        if dtype is not TABLE and dice.random() < 0.3:
            options["fillvalue"] = 1 if dtype == "?" else dice.randrange(1, 99)
        if dice.random() < 0.4:
            # What h5py leaves undefined cannot be compared.
            if dtype is not TABLE:
                options.setdefault("fillvalue", dice.randrange(2))
            elif shape:
                options.setdefault("chunks", True)
            return lambda file: file.create_dataset(name, shape=shape, dtype=dtype, **options)
        data = self.data(shape, dtype)
        return lambda file: file.create_dataset(name, data=data, **options)

    def key(self, shape):
        """An index for some of the elements."""
        dice = self.dice
        key, has_list = [], False
        for length in shape:
            kind = dice.random()
            if kind < 0.25 and length:
                key.append(dice.randrange(length))
            elif kind < 0.7:
                start, stop = sorted([dice.randrange(length + 1), dice.randrange(length + 1)])
                key.append(slice(start, stop, dice.choice([1, 1, 1, 2, 3])))
            elif kind < 0.8 and length and not has_list:
                has_list = True
                key.append(sorted(dice.sample(range(length), dice.randrange(1, min(length, 9) + 1))))
            else:
                key.append(slice(None))
        if dice.random() < 0.2:
            key = [*key[: dice.randrange(len(key) + 1)], Ellipsis]
        return tuple(key)

    def attribute(self, can_be_long=False):
        dice = self.dice
        if can_be_long and dice.random() < 0.1:
            return self.data(dice.randrange(8000, 20000), "f8")
        kinds = [
            lambda: dice.randrange(-9, 9),
            dice.random,
            lambda: self.text("abcé", 60),
            lambda: self.data(dice.randrange(1, 40), dice.choice(TYPES)),
            lambda: ["a", "bc", "d" * dice.randrange(1, 30)],
            lambda: self.data((3, dice.randrange(1, 300)), "f8"),
            lambda: self.data(dice.randrange(1, 60), "i4"),
        ]
        return dice.choice(kinds)()

    def next(self, file):
        """What the next change is, and a function that makes it. It fits what is in this file of h5py."""
        while (step := self.maybe(file)) is None:
            pass
        self.log.append(step[0])
        return step

    def maybe(self, file):
        dice = self.dice
        groups, datasets, virtual_ones, links = [], [], [], []

        def walk(group, path, above=()):
            groups.append(path or "/")
            # A copy that follows links can have a group in itself.
            above = (*above, h5py.h5o.get_info(group.id).addr)
            for name in group:
                here = f"{path}/{name}"
                if not isinstance(group.get(name, getlink=True), h5py.HardLink):
                    links.append(here)
                elif not isinstance(group[name], h5py.Group):
                    (virtual_ones if group[name].is_virtual else datasets).append(here)
                elif h5py.h5o.get_info(group[name].id).addr not in above:
                    walk(group[name], here, above)

        walk(file, "")
        things = groups + datasets + virtual_ones

        def can_follow(link):
            # The HDF5 library stops at a link that leads nowhere, and writes a damaged file if the copy of a link has the
            # link in itself.
            if isinstance(file.get(link, getlink=True), h5py.ExternalLink):
                return True
            target = file.get(link)
            return isinstance(target, h5py.Dataset) or (target is not None and not any_link(target))

        def any_link(group, above=()):
            above = (*above, h5py.h5o.get_info(group.id).addr)
            return any(
                not isinstance(group.get(name, getlink=True), h5py.HardLink)
                or (
                    isinstance(group[name], h5py.Group)
                    and h5py.h5o.get_info(group[name].id).addr not in above
                    and any_link(group[name], above)
                )
                for name in group
            )

        name = "".join(dice.choices(LETTERS, k=dice.choice([1, 2, 3, 8, 30])))
        if dice.random() < 0.15:
            name = f"q{name[:3]}/{name}"
        new = f"{dice.choice(groups).rstrip('/')}/{name}"
        some = dice.choice([path for path in things if path != "/"] + links or ["/none"])
        kind = dice.random()
        if kind < 0.18 or not datasets:
            return f"dataset {new}", self.new_dataset(new)
        if kind < 0.22:
            path = dice.choice(datasets)
            shape = file[path].shape

            def make(file):
                # Every second row, if there are some.
                rows = slice(1, None, 2) if shape[0] > 1 else ...
                same = file[path].dtype if library(file) is h5py else file[path]
                layout = library(file).VirtualLayout(shape, same)
                layout[rows] = library(file).VirtualSource(file[path])[rows]
                file.create_virtual_dataset(new, layout)

            return (f"parts of {path} in {new}", make) if shape else None
        if kind < 0.27:
            is_ordered = dice.random() < 0.3
            return f"group {new} {is_ordered}", lambda file: file.create_group(new, track_order=is_ordered)
        if kind < 0.32:
            path = dice.choice(datasets)
            return f"name {new} for {path}", lambda file: file.__setitem__(new, file[path])
        if kind < 0.35:
            # Nobody copies a group into itself.
            path = dice.choice([path for path in things if not f"{new}/".startswith(f"{path.rstrip('/')}/")] or [""])
            options = {name: dice.random() < 0.2 for name in ("shallow", "expand_soft", "without_attrs")}
            options["expand_soft"] &= all(map(can_follow, links))
            step = f"copy {path} to {new} {options}", lambda file: file.copy(path, new, **options)
            return step if path else None
        if kind < 0.38:
            path = dice.choice([*things, "/nowhere/x"])
            return f"link {new} to {path}", lambda file: file.__setitem__(new, library(file).SoftLink(path))
        if kind < 0.4:
            link = ("other.h5", "/x/y")
            return f"link {new} to a file", lambda file: file.__setitem__(new, library(file).ExternalLink(*link))
        if kind < 0.45:
            return f"remove {some}", lambda file: file.__delitem__(some)
        if kind < 0.49:
            return None if new.startswith(f"{some}/") else (f"move {some} {new}", lambda file: file.move(some, new))
        path = dice.choice(things)
        if kind < 0.6:
            name = dice.choice(["a", "b", "units", "the long name of an attribute", f"k{dice.randrange(30)}"])
            # Objects of the first version have no place for an attribute with more than 64 KB.
            value = self.attribute(h5py.h5o.get_info(file[path].id).hdr.version > 1)
            return f"attribute {path} {name}", lambda file: file[path].attrs.__setitem__(name, value)
        if kind < 0.63:
            names = list(file[path].attrs)
            name = dice.choice(names or [""])
            step = f"remove attribute {path} {name}", lambda file: file[path].attrs.__delitem__(name)
            return step if names else None
        path = dice.choice(datasets)
        return self.resize(path, file[path]) if kind < 0.75 and file[path].chunks else self.write(path, file[path])

    def resize(self, path, dataset):
        shape = []
        for length, most in zip(dataset.shape, dataset.maxshape):
            # The HDF5 library loses the fill value of an axis that was empty.
            shorter = max(min(length, 1), length - self.dice.randrange(9))
            longer = length + self.dice.randrange(30)
            shape.append(self.dice.choice([length, length, shorter, longer if most is None else min(longer, most)]))
        return f"resize {path} {dataset.shape} to {shape}", lambda file: file[path].resize(shape)

    def write(self, path, dataset):
        dice, shape, dtype = self.dice, dataset.shape, dataset.dtype
        if dtype.kind == "O":
            if not shape or not shape[0]:
                return None
            i = dice.randrange(shape[0])
            is_text = h5py.check_string_dtype(dtype) is not None
            value = self.text("neu", 27) if is_text else self.data(dice.randrange(30), "i4")
            return f"write {path} {i}", lambda file: file[path].__setitem__(i, value)
        key = self.key(shape)
        has_list = any(isinstance(part, list) for part in key)
        try:
            part = np.empty(shape, "u1")[key].shape
        except IndexError:
            return None
        if has_list and any(isinstance(part, int) for part in key):
            return None
        if dtype.names:
            if len(shape) != 1 or dice.random() < 0.5:
                value = self.data(part, dtype)
                return f"write {path} {key}", lambda file: file[path].__setitem__(key, value)
            field = dice.choice(dtype.names)
            value = self.data(shape, dtype)[field]
            return f"write {path} {field}", lambda file: file[path].__setitem__(field, value)
        kind = 1 if has_list else dice.random()
        if kind < 0.25:
            part = ()
        elif kind < 0.4 and len(part) > 1:
            part = part[1:]
        value = self.data(part, dtype)
        return f"write {path} {key} {part}", lambda file: file[path].__setitem__(key, value)

    def start(self, path):
        """A file of h5py."""
        dice = self.dice
        block = dice.choice([0, 0, 0, 512, 4096])
        options = {"libver": dice.choice(VERSIONS), "track_order": dice.random() < 0.3, "userblock_size": block}
        self.log.append(f"{options}")
        many = dice.random()
        with h5py.File(path, "w", **options) as file:
            for _ in range(dice.choice([0, 3, 10])):
                make(self.next(file)[1], file)
            if many < 0.15:
                group = file.create_group("many")
                for i in range(dice.choice([5, 20, 100, 700])):
                    group.create_group(f"m{i}") if i % 2 else group.create_dataset(f"m{i}", data=i)
            if many > 0.85:
                for i in range(dice.choice([7, 9, 40])):
                    file.attrs[f"at{i}"] = self.attribute()
        if block:
            with open(path, "r+b") as file:
                file.write(b"MATLAB".ljust(block, b"x"))
        if many < 0.35:
            # Such links are in no table, so they go to a heap.
            with h5.File(path, "r+") as file:
                group = file.create_group("others", track_order=dice.random() < 0.5)
                for i in range(dice.choice([10, 70, 200, 900])):
                    place = h5.ExternalLink("other.h5", f"/{i}") if dice.random() < 0.5 else h5.SoftLink(f"/no/{i}")
                    group[f"{i}{'x' * dice.choice([0, 0, 5, 1200])}"] = place


def make(change, file):
    """Changes a file. The answer is the error if it does not take that."""
    try:
        change(file)
    except (IndexError, KeyError, NotImplementedError, OSError, RuntimeError, TypeError, ValueError) as error:
        return error


def same_edits(seed, steps, folder):
    """h5py changes one file, and torchhdf5 another one. Then h5py goes on with both."""
    edits = Edits(seed)
    dice = edits.dice
    theirs, ours = (Path(folder) / f"{seed}_{name}.h5" for name in ("theirs", "ours"))
    mode = "w"
    if dice.random() < 0.75:
        edits.start(theirs)
        shutil.copy(theirs, ours)
        mode = "r+"

    def go_on(open_ours, steps):
        with h5py.File(theirs, mode) as a, open_ours() as b:
            for _ in range(steps):
                step, change = edits.next(a)
                errors = make(change, a), make(change, b)
                if (errors[0] is None) != (errors[1] is None):
                    raise Different(f"only one of them can do it: {step}: {errors}")
                if dice.random() < 0.05:
                    b.flush()
                path = step.split()[1]
                if dice.random() < 0.1 and step.startswith("write") and a[path].dtype.kind not in "OV":
                    if plain(np.asarray(a[path])) != plain(b[path][()]):
                        raise Different(f"it reads something else after: {step}")
        with h5py.File(theirs) as a, h5py.File(ours) as b:
            compare(contents(a), contents(b))

    try:
        for _ in range(dice.choice([1, 1, 2, 3])):
            threads = dice.choice([1, None])
            go_on(lambda: h5.File(ours, mode, "numpy", threads=threads), steps)  # noqa: B023
            mode = "r+"
            go_on(lambda: h5py.File(ours, "r+"), dice.choice([0, 10]))
    except Exception as error:
        raise Different(
            f"seed {seed}: {error}\n" + "\n".join(edits.log[:1] + edits.log[-int(os.environ.get("LOG", 9)) :])
        ) from error
    theirs.unlink()
    ours.unlink()


def is_known(now, before, after):
    """Whether something is as it was before a change, or after it, or, for the elements of a dataset, partly each."""
    if now in (before, after) or now is None and None in (before, after):
        return True
    if now and before and after and now["kind"] == before["kind"] == after["kind"] == "group":
        # Something that moves has both names for a while.
        old, new, names = (set(some["names"]) for some in (before, after, now))
        has_known = now["attributes"] in (before["attributes"], after["attributes"])
        return has_known and old & new <= names <= old | new
    if now is None or now["kind"] != "dataset":
        return False
    known = [old for old in (before, after) if old and old["kind"] == "dataset"]
    # One more name than anybody finds only keeps the dataset in the file.
    if any({**now, "names": 0} == {**old, "names": 0} and now["names"] == old["names"] + 1 for old in known):
        return True
    known = [old for old in known if now["attributes"] == old["attributes"]]
    if not any(now["shape"] == old["shape"] for old in known):
        return False
    if isinstance(now["values"], list):
        return True
    values = [now["values"], *(old["values"] for old in known)]
    if "from nowhere" in values:
        # What a virtual dataset shows moves in the same step.
        return True
    size = np.dtype(np.uint8), int(np.prod(now["shape"], dtype=int))
    if not size[1]:
        return True
    width = len(now["values"][3]) // size[1]
    arrays = [np.frombuffer(value[3], "u1").reshape(*value[0], width) for value in values]
    right = np.zeros(arrays[0].shape, bool)
    for array in arrays[1:]:
        part = tuple(slice(min(a, b)) for a, b in zip(right.shape, array.shape))
        right[part] |= arrays[0][part] == array[part]
    return bool(right.all())


def stopper(folder):
    """The library that ends programs in the middle of a write. LD_PRELOAD has to name it."""
    path = Path(folder) / "stop.so"
    source = Path(__file__).with_name("stop.c")
    subprocess.run(["cc", "-shared", "-fPIC", "-O1", "-o", path, source, "-ldl"], check=True)
    return path


def in_a_child(work, stop):
    """Does something in another process, which ends at the write with this number. The answer is how it ended, and the
    number of its writes."""
    shim = ctypes.CDLL(None)
    reader, writer = os.pipe()
    child = os.fork()
    if child == 0:
        code = 1
        try:
            shim.stop_at(ctypes.c_long(stop))
            code = 2 if make(work, None) else 0
            os.write(writer, str(shim.writes()).encode())
        finally:
            os._exit(code)
    os.close(writer)
    with open(reader) as pipe:
        writes = pipe.read()
    return os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]), int(writes or 0)


def killed_edits(seed, steps, folder):
    """Kills programs that change a file. Then h5py has to find everything, as it was before the change or after it, and
    the next program has to be able to go on. The answer is how many there were."""
    edits = Edits(seed)
    dice = edits.dice
    start, end, killed = (Path(folder) / f"{seed}_{name}.h5" for name in ("start", "end", "killed"))
    edits.start(start)
    count = 0
    for _ in range(steps):
        with h5py.File(start) as file:
            before = contents(file)
            step, change = edits.next(file)

        def work(path, change=change):
            with h5.File(path, "r+", threads=1) as file:
                change(file)

        shutil.copy(start, end)
        code, writes = in_a_child(lambda _: work(end), -1)
        if code == 2:
            continue
        with h5py.File(end) as file:
            after = contents(file)
        for stop in sorted(dice.sample(range(writes), min(writes, 60))):
            shutil.copy(start, killed)
            code, _ = in_a_child(lambda _: work(killed), stop)
            try:
                if code != 9:
                    raise Different(f"it ended with {code}")
                with h5py.File(killed) as file:
                    now = contents(file)
                for path in set(before) | set(after) | set(now):
                    if not is_known(now.get(path), before.get(path), after.get(path)):
                        raise Different(f"{path} is neither old nor new")
                with h5.File(killed, "r+") as file:
                    file["the next one"] = np.arange(3000)
                    file["the next one"].attrs["a"] = "b"
                with h5py.File(killed) as file:
                    later = contents(file)
                    if (file["the next one"][...] != np.arange(3000)).any():
                        raise Different("the next program cannot write")
                del later["/the next one"]
                later[""]["names"].remove("the next one")
                compare(now, later)
            except Exception as error:
                raise Different(f"seed {seed}, write {stop} of {writes} of: {step}\n{error}") from error
            count += 1
        shutil.move(end, start)
    for path in (start, end, killed):
        path.unlink(missing_ok=True)
    return count


def damaged_edits(seed, steps, folder):
    """Changes damaged files. Each change is made, or it is an error."""
    edits = Edits(seed)
    dice = edits.dice
    path, damaged = (Path(folder) / f"{seed}_{name}.h5" for name in ("whole", "damaged"))
    edits.start(path)
    whole = path.read_bytes()
    # What is behind these says where everything is.
    names = rb"\x89HDF|TREE|SNOD|HEAP|OHDR|OCHK|FRHP|FHDB|BTHD|BTLF|GCOL|FAHD|EAHD"
    places = [match.start() for match in re.finditer(names, whole)]
    for _ in range(10):
        data = bytearray(whole)
        for _ in range(dice.choice([1, 1, 2, 5])):
            place = dice.choice(places) + dice.randrange(120) if dice.random() < 0.8 else dice.randrange(len(data))
            place = min(place, len(data) - 1)
            data[place] = dice.choice([0, 1, 255, data[place] ^ 1 << dice.randrange(8), dice.randrange(256)])
        if dice.random() < 0.1:
            del data[dice.randrange(len(data)) :]
        damaged.write_bytes(data)
        with h5py.File(path) as file:
            changes = [edits.next(file)[1] for _ in range(steps)]
        try:
            with h5.File(damaged, "r+", threads=1) as file:
                for change in changes:
                    make(change, file)
        except (AttributeError, OSError, ValueError, NotImplementedError):
            pass  # an AttributeError where a dataset has become a type
        if damaged.stat().st_size > len(whole) + (64 << 20):
            raise Different(f"seed {seed}: a damaged file became very long")
    path.unlink()
    damaged.unlink()


def main():
    way = sys.argv[1]
    first, count, steps = map(int, sys.argv[2:5])
    with tempfile.TemporaryDirectory() as folder:
        if way == "kill" and "LD_PRELOAD" not in os.environ:
            environment = {**os.environ, "LD_PRELOAD": str(stopper(folder))}
            sys.exit(subprocess.run([sys.executable, *sys.argv], env=environment).returncode)
        work = {"compare": same_edits, "kill": killed_edits, "damage": damaged_edits}[way]
        done = [work(seed, steps, folder) for seed in range(first, first + count)]
    killed = f", {sum(done)} programs killed" if way == "kill" else ""
    print(f"{count} files{killed}: no difference")


if __name__ == "__main__":
    main()
