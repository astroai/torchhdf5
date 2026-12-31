"""Files that another program changes while somebody reads them. What comes out is one of the versions."""

import contextlib
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

import torchhdf5 as h5
from systems import IS_REPLACED, not_on_windows

# Writes one file after the other over the first one, each with a single call, or puts it there. Sometimes it takes a break. If the reader has
# not seen all versions after some seconds, the computer is busy, and the breaks get longer and longer.
WRITER = """
import os, random, sys, time
path, is_replaced = sys.argv[1], sys.argv[2] == "True"
versions = [open(path, "rb").read() for path in sys.argv[3:]]
file = os.open(path, os.O_WRONLY)
print("go", flush=True)
begin = time.monotonic()
while True:
    for version in versions:
        if is_replaced:
            with open(path + ".new", "wb") as new:
                new.write(version)
            os.replace(path + ".new", path)
        else:
            assert os.pwrite(file, version, 0) == len(version)
        spent = time.monotonic() - begin
        time.sleep(random.choice([0, 0, 0.001, 0.003, 0.03]) * max(1, 10 * (spent - 5)))
"""
SHAPE = (6000, 1000)
told = not_on_windows("Windows only tells that a file has changed when the other program closes it")


@contextlib.contextmanager
def being_overwritten(path, versions):
    command = [sys.executable, "-I", "-c", WRITER, str(path), str(IS_REPLACED), *map(str, versions)]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as writer:
        try:
            assert writer.stdout.readline().strip() == b"go"
            yield
            assert writer.poll() is None
        finally:
            writer.kill()


def answer_of(look):
    """What `look` returns, or None if the file has changed so often for two seconds that nobody can say what is in it.

    That is right if the other program leaves less time than it takes to read the file, as on a computer that has much to do
    or with a disk behind a network.
    """
    try:
        return look()
    except OSError as error:
        if "changes the file all the time" not in str(error):
            raise
        return None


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
    "with gaps": lambda file, name: [file[name][:, 5:300]],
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
    answers, right = set(), {(1.0,)} if IS_REPLACED and stays_open else {(1.0,), (2.0,)}
    with being_overwritten(path, versions):
        begin = time.monotonic()
        while (spent := time.monotonic() - begin) < 1 or (answers != right and spent < 40):
            found = answer_of(lambda: READS[what](open_one or h5.File(path), name))
            if found is None:
                continue
            answers.add(tuple(torch.cat([one.flatten() for one in found]).unique().tolist()))
    assert answers == right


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
    seen, all_there_are = {what: set() for what in LOOKS}, {0} if IS_REPLACED and stays_open else {0, 1}
    with being_overwritten(path, versions):
        begin = time.monotonic()
        while (spent := time.monotonic() - begin) < 2 or (
            min(map(len, seen.values())) < len(all_there_are) and spent < 60
        ):
            for what, look in LOOKS.items():
                answer = answer_of(lambda look=look: plain(look(open_one or h5.File(path))))
                if answer is not None:
                    assert answer in right[what], what
                    seen[what].add(right[what].index(answer))
    assert all(found == all_there_are for found in seen.values())


def matrix_of(group, dice):
    """A sparse matrix, with as many numbers as any other of these."""
    ends = np.sort(dice.integers(0, 40_000, 2001))
    ends[[0, -1]] = 0, 40_000
    group.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0", "shape": [2000, 50]})
    group["data"], group["indptr"] = dice.random(40_000, "f4"), ends
    group["indices"] = dice.integers(0, 50, 40_000)


def write_parts(path, number):
    """What one can only read in several steps. Two of these files have other numbers everywhere."""
    dice = np.random.default_rng(number)
    with h5py.File(path, "w") as file:
        for name, scale in (("temperature", number), ("pressure", 10 * number)):
            file.create_dataset(name, data=dice.integers(-99, 99, (5000, 20), dtype="i2"), chunks=(50, 20))
            file[name].attrs.update({"scale_factor": scale / 4, "add_offset": scale, "_FillValue": np.int16(number)})
        matrix_of(file.create_group("cells/X"), dice)
        file["cells"].attrs.update({"encoding-type": "anndata", "encoding-version": "0.1.0"})
        for i in range(30):
            file[f"matlab/variable{i}"] = np.full((9, 1), number)
            file[f"matlab/variable{i}"].attrs["MATLAB_class"] = np.bytes_("double")
        for i in range(20):
            file[f"keras/layer{i}/layer{i}/kernel:0"] = np.full((9, 9), number, "f4")
            file[f"keras/layer{i}/layer{i}/bias:0"] = np.full(9, number, "f4")


def weights_of(path):
    model = torch.nn.ModuleDict({f"layer{i}": torch.nn.Linear(9, 9) for i in range(20)})
    h5.load_keras(model, path, lambda name: name and f"keras/{name}", strict=False)
    return list(model.state_dict().values())


def beside(file):
    return Path(file.filename).with_name("1.h5")


STEPS = {
    "decoded": lambda file: h5.Decoded(file["temperature"]),
    "joined": lambda file: h5.Decoded(h5.join([file["temperature"], file["pressure"]])),
    # Only the first one changes. Two files are never of the same version.
    "joined by name": lambda file: h5.Decoded(h5.join([file.filename, beside(file)], "temperature")),
    "samples": lambda file: h5.Samples(a=h5.Decoded(file["temperature"]), b=h5.Decoded(file["pressure"])),
    "sparse": lambda file: h5.SparseRows(file["cells/X"]),
    "sparse samples": lambda file: h5.Samples(cells=h5.SparseRows(file["cells/X"])),
    "anndata": lambda file: lambda _: h5.load_anndata(file.filename, ["cells"])["cells"]["X"].to_dense(),
    "matlab": lambda file: lambda _: list(h5.load_matlab(file.filename, "matlab").values()),
    "keras": lambda file: lambda _: weights_of(file.filename),
}


def bytes_of(answer):
    parts = answer.values() if isinstance(answer, dict) else answer if isinstance(answer, list) else [answer]
    return b"".join(part.numpy().tobytes() for part in parts)


@told
@pytest.mark.parametrize("what", STEPS)
def test_what_belongs_together(tmp_path, what):
    """The numbers of one version never come with the scale, the rows or the other parts of the other one."""
    versions = [tmp_path / "1.h5", tmp_path / "2.h5"]
    for number, version in enumerate(versions, 1):
        write_parts(version, number)
    ask = lambda thing: bytes_of(thing(None) if callable(thing) else thing[:])  # noqa: E731
    right = [ask(STEPS[what](h5.File(version))) for version in versions]
    assert right[0] != right[1]
    path = tmp_path / "file.h5"
    shutil.copy(versions[0], path)
    file = h5.File(path)
    # Somebody has it since the first version.
    kept, found = STEPS[what](file), set()
    assert ask(kept) == right[0]
    with being_overwritten(path, versions):
        begin = time.monotonic()
        while (spent := time.monotonic() - begin) < 1.5 or (len(found) < 2 and spent < 40):
            for thing in (kept, None):
                answer = answer_of(lambda thing=thing: ask(thing or STEPS[what](h5.File(path))))
                if answer is not None:
                    found.add(right.index(answer))
    assert found == {0, 1}


def test_a_name_that_leads_to_another_dataset(tmp_path):
    """This is what somebody sees who has a dataset with a scale, or a sparse matrix, for a long time."""
    path = tmp_path / "a.h5"
    write_parts(path, 1)
    with h5py.File(path, "r+") as file:
        matrix_of(file.create_group("cells/Y"), np.random.default_rng(5))
    file = h5.File(path)
    kept = [h5.Decoded(file["temperature"]), h5.SparseRows(file["cells/X"])]
    kept += [pickle.loads(pickle.dumps(one)) for one in kept]
    joined = h5.Decoded(h5.join([path, path], "temperature"))
    before = [one[:].nan_to_num(77) for one in kept]
    assert torch.equal(joined[:].nan_to_num(77), before[0].repeat(2, 1))
    with h5.File(path, "r+") as other:
        for one, two in (("temperature", "pressure"), ("cells/X", "cells/Y")):
            other.move(one, "for a moment")
            other.move(two, one)
            other.move("for a moment", two)
    file = h5.File(path)
    after = [h5.Decoded(file["temperature"])[:].nan_to_num(77), h5.SparseRows(file["cells/X"])[:]]
    for one, old, new in zip(kept, before, after * 2):
        assert not torch.equal(new, old) and torch.equal(one[:].nan_to_num(77), new)
    assert torch.equal(joined[:].nan_to_num(77), after[0].repeat(2, 1)) and joined.dtype == "float32"
    # And if only the note changes, also in this program.
    for mode in ("r", "r+"):
        with h5.File(path, mode) as file:
            kept = h5.Decoded(file["pressure"])
            old = kept[7:9]
            with contextlib.nullcontext(file) if mode == "r+" else h5.File(path, "r+") as other:
                other["pressure"].attrs["scale_factor"] = other["pressure"].attrs["scale_factor"] * 3
                other["pressure"].attrs["add_offset"] = 0.0
            new = kept[7:9]
            assert torch.equal(new, h5.Decoded(file["pressure"])[7:9]) and not torch.equal(new, old)
    # Other columns are something else.
    rows = h5.SparseRows(h5.File(path)["cells/X"])
    with h5py.File(path, "r+") as other:
        other["cells/X"].attrs["shape"] = [2000, 60]
    with pytest.raises(OSError, match="something else of /cells/X. Open it again"):
        rows[0]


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


CUT = """
import os, sys
import numpy as np, torchhdf5 as h5

file = h5.File(sys.argv[1], library="numpy")
data = file["data"]
key = np.s_[:, 3:40]
# The system shows all of the file from the third time on.
for _ in range(5):
    assert np.array_equal(data[key], np.arange(4_000_000).reshape(4000, 1000)[key])
changed = os.open(sys.argv[1], os.O_WRONLY)
os.pwrite(changed, np.full(4_000_000, 7, "<i4").tobytes(), int(sys.argv[2]))
assert (data[key] == 7).all()
os.ftruncate(changed, 8_000_000)
try:
    print("read", data[key].sum())
except (OSError, ValueError):
    print("done")
"""


@told
def test_a_file_that_is_shown_and_cut_off(tmp_path):
    path = tmp_path / "file.h5"
    with h5py.File(path, "w") as file:
        file["data"] = np.arange(4_000_000, dtype="i4").reshape(4000, 1000)
        start = file["data"].id.get_offset()
    done = subprocess.run(
        [sys.executable, "-c", CUT, str(path), str(start)], capture_output=True, text=True, check=False
    )
    assert done.stdout == "done\n", done.stderr[-2000:]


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
            lengths, begin = [], time.monotonic()
            # When the file was written last before each look that came too early. The other program can stand still at the
            # wrong moment for as long as the computer likes, and all looks meanwhile count as one.
            late = set()

            def is_right(found, start=0):
                """Without SWMR, a program that has to wait at the wrong moment can leave a length without the last rows."""
                found = found.reshape(len(found), -1)
                wrong = found.ne(torch.arange(start, start + len(found))[:, None]).any(1)
                if is_swmr or not wrong.any():
                    return not wrong.any()
                late.add(path.stat().st_mtime_ns)
                return not found[int(wrong.nonzero()[0]) :].any()

            def look():
                file = open_one or h5.File(path, **options)
                assert file["log"].keys() == ["names", "rows", "steps"]
                rows = file["log/rows"]
                assert is_right(rows[-20:], len(rows) - 20)
                batch = h5.Samples(one=rows, other=rows, window=3)[[900, 5, 40]]
                assert all(found[:, 0, 0].tolist() == [900, 5, 40] for found in batch.values())
                return file["log"].load()

            while (spent := time.monotonic() - begin) < 1.5 or (len(lengths) < 3 and spent < 60):
                try:
                    log = look() if is_swmr else answer_of(look)
                except OSError as error:
                    # Or an index that leads to a part of it which is not there yet.
                    if is_swmr or "damaged" not in str(error):
                        raise
                    late.add(path.stat().st_mtime_ns)
                    continue
                if log is None:
                    continue
                there = [name for name in log["names"] if name or is_swmr]
                assert log["names"] == [*map(str, range(len(there))), *[""] * (len(log["names"]) - len(there))]
                if len(there) < len(log.pop("names")):
                    late.add(path.stat().st_mtime_ns)
                for name, found in log.items():
                    assert is_right(found), name
                lengths.append(len(log["steps"]))
        finally:
            writer.kill()
    assert lengths[0] < lengths[-1] and lengths == sorted(lengths)
    assert len(late) <= 1 + len(lengths) // 20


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
        while (spent := time.monotonic() - begin) < 1.5 or (len(seen) < 2 and spent < 40):
            if answer_of(lambda: h5.load_model(new, path, group="model")) is None:
                continue
            (number,) = {number for weight in new.parameters() for number in weight.unique().tolist()}
            found = answer_of(lambda: h5.load(path))
            if found is None:
                continue
            step = found["extra"]["step"]
            assert found["extra"] == {"step": step, "names": ("a",) * step, f"only {step}": [step, None]}
            assert all(weight.eq(step).all() for weight in found["model"].values())
            seen.add(number)
    assert seen == {1, 2}
