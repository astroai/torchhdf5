"""Files that another program overwrites while somebody reads them. What comes out is one of the versions."""

import contextlib
import shutil
import subprocess
import sys
import time

import h5py
import numpy as np
import pytest
import torch

import torchhdf5 as h5
from systems import not_on_windows

# Writes one file after the other over the first one, each with a single call, and sometimes takes a break.
WRITER = """
import os, random, sys, time
versions = [open(path, "rb").read() for path in sys.argv[2:]]
file = os.open(sys.argv[1], os.O_WRONLY)
print("go", flush=True)
while True:
    for version in versions:
        assert os.pwrite(file, version, 0) == len(version)
        time.sleep(random.choice([0, 0, 0.001, 0.003, 0.03]))
"""
SHAPE = (6000, 1000)
told = not_on_windows("Windows only tells that a file has changed when the other program closes it")


@contextlib.contextmanager
def being_overwritten(path, versions):
    command = [sys.executable, "-I", "-c", WRITER, str(path), *map(str, versions)]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as writer:
        try:
            assert writer.stdout.readline().strip() == b"go"
            yield
        finally:
            writer.kill()


@pytest.fixture(scope="module")
def versions(tmp_path_factory):
    folder = tmp_path_factory.mktemp("versions")
    for number in (1, 2):
        numbers = torch.full(SHAPE, number, dtype=torch.float32)
        with h5.Writer(folder / f"{number}.h5") as file:
            file.write("flat", numbers)
            file.write("chunks", numbers, chunks=(100, 1000))
            for i in range(20):
                file.write(f"weights/{i}", numbers[:300])
    return [folder / "1.h5", folder / "2.h5"]


READS = {
    "the ends": lambda file, name: [file[name][[0, 5, 2000, 5998]]],
    "a part": lambda file, name: [file[name][100:5900]],
    "one row": lambda file, name: [file[name][3000]],
    "weights": lambda file, name: list(file["weights"].load().values()),
}


@told
@pytest.mark.parametrize("stays_open", [False, True])
@pytest.mark.parametrize(("what", "name"), [(what, name) for what in READS for name in ("flat", "chunks")][:-1])
def test_long_writes(versions, tmp_path, what, name, stays_open):
    path = tmp_path / "file.h5"
    path.write_bytes(versions[0].read_bytes())
    open_one = h5.File(path) if stays_open else None
    answers = set()
    with being_overwritten(path, versions):
        begin = time.monotonic()
        while (spent := time.monotonic() - begin) < 1 or (len(answers) < 2 and spent < 20):
            found = READS[what](open_one or h5.File(path), name)
            answers.add(tuple(torch.cat([one.flatten() for one in found]).unique().tolist()))
    assert answers == {(1.0,), (2.0,)}


def change(path, copy, libver):
    """A file with many names, and the same one after h5py has changed all sorts of things in it."""
    with h5py.File(path, "w", libver=libver) as file:
        for group in ("few", "many/of them"):
            for i in range(5 if group == "few" else 150):
                file.create_dataset(f"{group}/name {i:03}", data=np.full(20, i))
        file["few"].attrs.update({"version": 1, "text": "one", **{f"number {i}": 1 for i in range(12)}})
        file["longer"] = np.full((3, 1000), 1)
        file["texts"] = ["one"] * 2000
        file["other"] = np.full(100, 1)
        for i in range(6):
            file[f"both/{i}"] = np.full((100, 1000), 1)
    shutil.copy(path, copy)
    with h5py.File(copy, "r+", libver=libver) as file:
        for i in range(0, 150, 7):
            file.move(f"many/of them/name {i:03}", f"many/of them/new {i}")
        for i in range(60):
            file[f"many/of them/more {i}"] = np.full(20, 1000 + i)
        file["few/one more"] = file["few/name 000"]
        file["few"].attrs.update({"version": 2, "text": "two", **{f"number {i}": 2 for i in range(12)}})
        for one in file["both"].values():
            one[...] = 2
        for name, new in {"longer": np.full((5, 1000), 2), "texts": ["two"] * 2000, "other": np.full(7, 2.5)}.items():
            del file[name]
            file[name] = new


def plain(thing):
    if isinstance(thing, torch.Tensor):
        return tuple(thing.shape), tuple(thing.flatten().tolist())
    if isinstance(thing, dict):
        return tuple((name, plain(value)) for name, value in thing.items())
    return tuple(thing) if isinstance(thing, list) else thing


def numbers_of(tensors):
    return [number for tensor in tensors for number in tensor.unique().tolist()]


LOOKS = {
    "names": lambda file: file["many/of them"].keys(),
    "walk": lambda file: [(name, getattr(thing, "shape", None)) for name, thing in file.walk(all_names=True)],
    "items": lambda file: [name for name, _ in file["few"].items()],
    "attributes": lambda file: dict(file["few"].attrs.items()),
    "shape": lambda file: file["longer"].shape,
    "texts": lambda file: file["texts"][:],
    "everything": lambda file: file.load(),
    "some": lambda file: file.load(["texts", "few", "longer", "other"]),
    "samples": lambda file: numbers_of(h5.Samples({name: file[f"both/{name}"] for name in file["both"]})[:].values()),
    "joined": lambda file: numbers_of([h5.join([file[f"both/{name}"] for name in file["both"]])[:]]),
    "joined texts": lambda file: list(set(h5.join([file["texts"], file["texts"]])[:])),
}


@told
@pytest.mark.parametrize("stays_open", [False, True])
@pytest.mark.parametrize("libver", ["earliest", "latest"])
def test_other_structures(tmp_path, libver, stays_open):
    versions = [tmp_path / "1.h5", tmp_path / "2.h5"]
    change(*versions, libver)
    right = {what: [plain(look(h5.File(version))) for version in versions] for what, look in LOOKS.items()}
    assert all(one != other for one, other in right.values())
    path = tmp_path / "file.h5"
    shutil.copy(versions[0], path)
    open_one = h5.File(path) if stays_open else None
    seen = {what: set() for what in LOOKS}
    with being_overwritten(path, versions):
        begin = time.monotonic()
        while (spent := time.monotonic() - begin) < 2 or (min(map(len, seen.values())) < 2 and spent < 40):
            for what, look in LOOKS.items():
                answer = plain(look(open_one or h5.File(path)))
                assert answer in right[what], what
                seen[what].add(right[what].index(answer))
    assert all(found == {0, 1} for found in seen.values())


def test_a_dataset_that_is_replaced(tmp_path):
    versions = [tmp_path / "1.h5", tmp_path / "2.h5"]
    change(*versions, "earliest")
    path = tmp_path / "file.h5"
    shutil.copy(versions[0], path)
    file = h5.File(path)
    longer, other, group, texts = file["longer"], file["other"], file["few"], file["texts"]
    moved, attributes = file["many/of them/name 007"], group.attrs
    assert longer[:].eq(1).all() and other[:].eq(1).all() and moved[0] == 7 and attributes["version"] == 1
    path.write_bytes(versions[1].read_bytes())
    # The name counts, and not the place, where there may be anything now. The shape stays the same.
    assert longer.shape == (3, 1000) and longer[:].eq(2).all() and longer[2, 5:9].tolist() == [2] * 4
    assert file["longer"].shape == (5, 1000) and file["longer"][:].eq(2).all()
    assert set(texts[:]) == {"two"}
    assert group.keys()[-1] == "one more" and attributes["version"] == 2 == group.attrs["version"]
    with pytest.raises(OSError, match=r"something else of /other\. Open it again"):
        other[:]
    with pytest.raises(OSError, match="removed /many/of them/name 007"):
        moved[:]
    assert file["other"][:].tolist() == [2.5] * 7
    # A new file with other structures from the beginning.
    with h5py.File(path, "w", libver="latest") as new:
        new["longer"] = np.full((3, 1000), 3)
    assert longer[:].eq(3).all() and file.keys() == ["longer"]
    # And one where all addresses mean something else.
    with h5py.File(path, "w", userblock_size=512) as new:
        new["longer"] = np.full((3, 1000), 4)
    for look in (lambda: longer[:], file.keys, lambda: file["longer"]):
        with pytest.raises(OSError, match="a new file into this one. Open it again"):
            look()
    assert h5.load(path)["longer"].eq(4).all()


# Texts of any length are not among them, because HDF5 writes these and what leads to them at different times.
GROWS = """
import sys
import h5py
import numpy as np
path, is_swmr = sys.argv[1], sys.argv[2] == "True"
file = h5py.File(path, "w", libver="latest" if is_swmr else "earliest")
rows = file.create_dataset("log/rows", (0, 50), maxshape=(None, 50), chunks=(100, 50), dtype="i8")
steps = file.create_dataset("log/steps", (0,), maxshape=(None,), chunks=(64,), dtype="i8")
names = file.create_dataset("log/names", (0,), maxshape=(None,), chunks=(64,), dtype="S8")
if is_swmr:
    file.swmr_mode = True
count = 0
while True:
    new = np.arange(count, count + 10)
    for dataset in rows, steps, names:
        dataset.resize(count + 10, axis=0)
    rows[count:], steps[count:], names[count:] = new[:, None], new, new.astype("S")
    file.flush()
    if count == 1000:
        print("go", flush=True)
    count += 10
"""


@pytest.mark.parametrize("stays_open", [False, True])
@pytest.mark.parametrize(
    "is_swmr", [pytest.param(False, marks=not_on_windows("h5py lets nobody read the file there")), True]
)
def test_a_file_that_grows_all_the_time(tmp_path, is_swmr, stays_open):
    path = tmp_path / "file.h5"
    options = {"while_written": True}
    command = [sys.executable, "-I", "-c", GROWS, str(path), str(is_swmr)]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as writer:
        try:
            assert writer.stdout.readline().strip() == b"go"
            open_one = h5.File(path, **options) if stays_open else None
            lengths, begin, late = [], time.monotonic(), 0

            def is_right(found, start=0):
                """Without SWMR, a program that has to wait at the wrong moment can leave a length without the last rows."""
                nonlocal late
                found = found.reshape(len(found), -1)
                wrong = found.ne(torch.arange(start, start + len(found))[:, None]).any(1)
                if is_swmr or not wrong.any():
                    return not wrong.any()
                late += 1
                return not found[int(wrong.nonzero()[0]) :].any()

            def look():
                file = open_one or h5.File(path, **options)
                assert file["log"].keys() == ["names", "rows", "steps"]
                rows = file["log/rows"]
                assert is_right(rows[-20:], len(rows) - 20)
                batch = h5.Samples(one=rows, other=rows, window=3)[[900, 5, 40]]
                assert all(found[:, 0, 0].tolist() == [900, 5, 40] for found in batch.values())
                return file["log"].load()

            while time.monotonic() - begin < 1.5 or len(lengths) < 3:
                try:
                    log = look()
                except OSError as error:
                    # Or an index that leads to a part of it which is not there yet.
                    if is_swmr or "damaged" not in str(error):
                        raise
                    late += 1
                    continue
                there = [name for name in log["names"] if name or is_swmr]
                assert log["names"] == [*map(str, range(len(there))), *[""] * (len(log["names"]) - len(there))]
                late += len(there) < len(log.pop("names"))
                for name, found in log.items():
                    assert is_right(found), name
                lengths.append(len(log["steps"]))
        finally:
            writer.kill()
    assert lengths[0] < lengths[-1] and lengths == sorted(lengths)
    assert late <= 1 + len(lengths) // 20


@told
def test_a_file_that_never_rests(tmp_path, monkeypatch):
    versions = [tmp_path / "1.h5", tmp_path / "2.h5"]
    change(*versions, "earliest")
    right = [plain(h5.load(version)) for version in versions]
    path = tmp_path / "file.h5"
    shutil.copy(versions[0], path)
    monkeypatch.setattr(sys.modules[__name__], "WRITER", WRITER.replace("time.sleep", ""))
    with being_overwritten(path, versions):
        for _ in range(2):
            try:
                assert plain(h5.load(path)) in right
            except OSError as error:
                assert "all the time" in str(error) or "damaged" in str(error)


@told
def test_models_and_checkpoints(tmp_path):
    versions, models = [tmp_path / "1.h5", tmp_path / "2.h5"], []
    for number, version in enumerate(versions, 1):
        model = torch.nn.Sequential(*[torch.nn.Linear(100, 100) for _ in range(20)])
        for weight in model.parameters():
            torch.nn.init.constant_(weight, number)
        extra = {"step": number, "names": ("a",) * number, f"only {number}": [number, None]}
        h5.save(version, {"extra": extra, "model": model.state_dict()})
        models.append(model)
    path = tmp_path / "file.h5"
    shutil.copy(versions[0], path)
    new, seen, begin = models[0], set(), time.monotonic()
    with being_overwritten(path, versions):
        while time.monotonic() - begin < 1.5 or len(seen) < 2:
            h5.load_model(new, path, group="model")
            (number,) = {number for weight in new.parameters() for number in weight.unique().tolist()}
            found = h5.load(path)
            step = found["extra"]["step"]
            assert found["extra"] == {"step": step, "names": ("a",) * step, f"only {step}": [step, None]}
            assert all(weight.eq(step).all() for weight in found["model"].values())
            seen.add(number)
    assert seen == {1, 2}
