"""Objects behind references and behind links to other files: their names, whether they are the same, and other processes."""

import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pytest
import torch
from h5py._hl.filters import guess_chunk

import torchhdf5 as h5
import torchhdf5.h5py as ours_h5py

MODULES = [h5py, ours_h5py]


@pytest.fixture
def folder(tmp_path, monkeypatch):
    with h5py.File(tmp_path / "b.h5", "w") as file:
        file["g/k/x"], file["y"] = np.arange(3), np.arange(5)
        file.attrs["r"], file["g"].attrs["r"] = file["g"].ref, file["g/k"].ref
    with h5py.File(tmp_path / "a.h5", "w") as file:
        file["y"], file["q/n/z"] = np.arange(7), 1
        file["q/far"], file["q/soft"] = h5py.ExternalLink("b.h5", "/g"), h5py.SoftLink("/q/far/k")
        file.attrs["r"], file.attrs["y"] = file["q"].ref, file["y"].ref
    monkeypatch.chdir(tmp_path)
    return tmp_path


def about(thing):
    try:
        parent = thing.parent.name
    except KeyError as error:
        parent = str(error)
    shape = thing.shape if hasattr(thing, "shape") else sorted(thing)
    return thing.name, os.path.basename(thing.file.filename), parent, shape


@pytest.mark.parametrize("order", ["direct", "reference first"])
def test_names(folder, order):
    """An object has the name by which it was found."""

    def names(module):
        with module.File("a.h5") as file:
            if order == "direct":
                file["q/far/k/x"], file["q/n"]
            group, far = file[file.attrs["r"]], file["q/far"]
            things = [group, group["n"], group["n/z"], group["n"]["z"], group["/y"], file[file.attrs["y"]]]
            things += [far, far["k"], far["k/x"], far["/y"], far["/g/k"], far.file["y"]]
            things += [group["far"], group["far/k"], group["far"]["/y"]]
            behind = far[far.attrs["r"]]
            things += [behind, behind["x"], behind["/y"], *group["n"].values()]
            found = [about(thing) for thing in things]
            group.visititems(lambda name, thing: found.append((name, thing.name)))
            return found

    theirs, ours = map(names, MODULES)
    assert theirs == ours


def test_the_same_or_not(folder):
    def seen(module):
        found = []
        one, two, other = (module.File(name) for name in ("a.h5", "a.h5", "b.h5"))
        far, deep = one["q/far"], one["q/far/k"]
        found += [one == two, one["y"] == two["y"], hash(one["y"]) == hash(two["y"]), one["y"] == one["q"]]
        found += [far == other["g"], far.id == other["g"].id, one["y"] == other["y"], len({one["y"], two["y"]})]
        found += [one["y"].ref == two["y"].ref, one["y"].ref == one["q"].ref]
        # Closing the file of one way leaves the others open.
        far.file.close()
        found += map(bool, (far, deep, one, other))
        far = one["q/far"]
        one.close()
        found += [*map(bool, (far, deep, one, two, other)), sorted(far)]
        for thing in (far, deep, two, other):
            thing.file.close()
        return found + [*map(bool, (far, deep, two, other))]

    theirs, ours = map(seen, MODULES)
    assert theirs == ours


def test_other_processes(folder, monkeypatch):
    """What comes out of a pickle is the same object, also in another folder."""
    file = h5.File("a.h5", library="numpy")
    group, far = file[file.attrs["r"]], file["q/far"]
    things = [file["y"], group, group["n/z"], group["far"], group["/y"], far, far["k/x"], far["/y"], far["/g/k"]]
    things += [far[far.attrs["r"]]["x"]]
    packed = [pickle.dumps(thing) for thing in things]
    monkeypatch.chdir("/")
    for thing, bytes_ in zip(things, packed, strict=True):
        again = pickle.loads(bytes_)
        assert (again.name, again.file.filename) == (thing.name, str(folder / os.path.basename(thing.file.filename)))
        if isinstance(thing, h5.Dataset):
            assert np.array_equal(again[...], thing[...])
        else:
            assert again.keys() == thing.keys()
    # The links of a file that was opened with a path from another folder still lead to the same files.
    assert file["q/far/k/x"].shape == (3,)


def test_a_dataset_that_gets_shorter(tmp_path):
    for module, name in ((ours_h5py, "x"), (h5py, "x"), (h5, "x")):
        with module.File(tmp_path / "file.h5", "w") as file:
            dataset = file.create_dataset(name, data=np.arange(20.0), maxshape=(None,), chunks=(4,))
            for count in (9, 3, 12, 0, 2):
                dataset.resize((count,))
                assert dataset.shape == (count,) == dataset[...].shape == file[name].shape
            assert dataset[...].tolist() == [0, 0]


def errors(module, path, indexes):
    """What comes of these indexes, to read and to write: a shape, or an error."""
    found = []
    with module.File(path, "w") as file:
        file["plain"], file["empty"], file["one"] = np.zeros((5, 4)), np.zeros((0, 4)), 1.0
        file["table"] = np.zeros(3, [("x", "f4"), ("y", "i4")])
        for name, index in indexes:
            dataset = file[name]
            for work in (dataset.__getitem__, lambda index, dataset=dataset: dataset.__setitem__(index, 0)):
                try:
                    found.append((name, index, np.shape(work(index))))
                except Exception as error:
                    found.append((name, index, error))
    return found


@pytest.mark.parametrize("mode", ["r", "r+", "in memory"])
def test_a_closed_file(tmp_path, mode):
    path = tmp_path / "file.h5"
    with h5py.File(path, "w") as file:
        file["x"] = np.arange(6)
        file["x"].attrs["unit"] = "m"
        file.create_dataset("chunks", data=np.arange(1000), chunks=(10,), compression="gzip")
        file["group/one"], file["none"] = 1, np.zeros(0)
    source, modes = (path.read_bytes(), ()) if mode == "in memory" else (path, (mode,))
    with h5.File(source, *modes) as file:
        x, group, chunks = file["x"], file["group"], file["chunks"]
        attrs, samples = x.attrs, h5.Samples(x=x, window=2)
        assert file and x and group
        whole, some, part = x[:], chunks[:15], x[2:4]
    assert not (file or x or group)
    file.close()
    # Tensors stay, and what is known without the file too.
    assert whole.tolist() == [*range(6)] and part.tolist() == [2, 3] and some.tolist() == [*range(15)]
    assert (x.name, x.shape, chunks.compression) == ("/x", (6,), "gzip")
    assert repr(file).endswith(": closed>") and repr(group) == "<Group /group: closed>"
    ways = [file.keys, file.load, file.flush, file.walk, group.keys, x.read, attrs.keys, lambda: file["x"]]
    ways += [lambda: chunks[:], lambda: chunks[[3, 500]], lambda: x[2], lambda: file["none"][:]]
    ways += [lambda: attrs["unit"], lambda: len(file)]
    ways += [lambda: samples[1], lambda: samples[[0, 1]], lambda: "x" in file, lambda: pickle.dumps(x)]
    ways += [lambda: h5.join([x, x])[:]]
    if mode == "r+":
        ways += [lambda: file.create_dataset("new", data=1), lambda: x.resize(3)]
    for way in ways:
        with pytest.raises(ValueError, match="closed"):
            way()
    # Now others can do with it what they want, which Windows does not allow with an open file.
    os.replace(path, tmp_path / "other.h5")
    with h5.File(tmp_path / "other.h5", "r+") as file:
        file["new"] = 3
    os.remove(tmp_path / "other.h5")
    assert not os.path.exists(tmp_path / "other.h5")


def test_a_file_that_closes_while_threads_read_it(tmp_path):
    path = tmp_path / "file.h5"
    right = np.random.default_rng(1).integers(0, 50, (300, 40))
    with h5py.File(path, "w") as file:
        file.create_dataset("x", data=right, chunks=(7, 11), compression="gzip")
    right = torch.from_numpy(right)

    def read(file):
        count = 0
        try:
            while True:
                assert torch.equal(file["x"][:], right)
                count += 1
        except ValueError as error:
            assert "closed" in str(error)
        return count

    for wait in 0, 0.001, 0.02:
        file = h5.File(path)
        with ThreadPoolExecutor(3) as pool:
            work = [pool.submit(read, file) for _ in range(3)]
            time.sleep(wait)
            file.close()
            counts = [one.result() for one in work]
    assert all(counts)


def test_texts_of_errors(tmp_path):
    """Some programs read them."""
    indexes = [("plain", index) for index in (5, -6, (0, 4), (-9, 1), (1, -5), (0, 0, 0), (slice(None), 7), (..., 9))]
    indexes += [
        ("empty", 0),
        ("empty", -1),
        ("table", 3),
        ("table", -4),
        ("one", 0),
        ("plain", (..., ...)),
        ("plain", "a"),
    ]
    theirs, ours = (errors(module, tmp_path / "file.h5", indexes) for module in MODULES)
    for (*index, right), (*_, found) in zip(theirs, ours, strict=True):
        assert (type(right), str(right)) == (type(found), str(found)), index


INDEXES = [(0, 4), [0, 5], ([7],), (slice(0, 9),), 1.5, None, slice(0, 4, -1), slice(3, 1), [-7], [[1, 2]]]
INDEXES += [slice(0, 4, 0), (2, "x"), np.array([5]), np.array([1.5]), np.zeros((4, 4), bool), np.zeros(4, bool), {}]
INDEXES += [(0, np.zeros(5, bool)), True, [True, False], np.array(3), np.array([[1, 2]]), (0, ..., 9)]


@pytest.mark.parametrize("name", ["plain", "empty", "one", "table"])
def test_what_an_index_can_be(tmp_path, name):
    theirs, ours = (errors(module, tmp_path / "file.h5", [(name, index) for index in INDEXES]) for module in MODULES)
    for (*index, right), (*_, found) in zip(theirs, ours, strict=True):
        assert found == right or isinstance(right, Exception) and isinstance(found, Exception), index


FILTERS = """
import torchhdf5.h5py as ours
ours.install()
import h5py
from h5py import h5z
filters = h5py.filters
assert h5py.__file__ == ours.__file__
assert filters.h5z is h5z and "gzip" in filters.encode and "szip" in filters.decode
assert filters.DEFAULT_GZIP == 4 and filters.guess_chunk((1000, 1000), (None, None), 8) == SHAPE
assert dict(filters.Gzip(0)) == {"compression": h5z.FILTER_DEFLATE, "compression_opts": (0,)}
"""


def test_the_filters_of_h5py(tmp_path):

    program = FILTERS.replace("SHAPE", repr(guess_chunk((1000, 1000), (None, None), 8)))
    done = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, cwd=tmp_path)
    assert done.returncode == 0, done.stderr
