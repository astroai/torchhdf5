"""Files that change. `edits.py` has the random ones."""

import ctypes
import multiprocessing
import os
import pickle
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  so that h5py knows more filters
import numpy as np
import pytest
import torch

import edits
import torchhdf5 as h5
from systems import STARTS


@pytest.fixture
def path(tmp_path):
    return tmp_path / "some.h5"


def both(tmp_path, change, start=None):
    """What h5py finds in two files, of which h5py and torchhdf5 have changed one each."""
    found = []
    for module in (h5py, h5):
        path = tmp_path / f"{module.__name__}.h5"
        with h5py.File(path, "w") as file:
            if start:
                start(file)
        with module.File(path, "r+") as file:
            change(file)
        with h5py.File(path) as file:
            found.append(edits.contents(file))
    return found


@pytest.mark.parametrize("part", range(4))
def test_random_changes(part, tmp_path):
    for seed in range(20 * part, 20 * part + 20):
        edits.same_edits(seed, 25, tmp_path)


@pytest.mark.parametrize("part", [8192, 10_007, 65536, 300_001, "split"])
def test_random_changes_of_files_in_parts(part, tmp_path):
    for seed in range(15):
        edits.same_edits(1000 * (7 if part == "split" else part) + seed, 20, tmp_path, part=part)


def files_of_others():
    """Files in the source code of the HDF5 library, if TORCHHDF5_HDF_GROUP names a folder that has it."""
    folder = os.environ.get("TORCHHDF5_HDF_GROUP")
    files = sorted(Path(folder).glob("**/*.h5")) if folder else []
    # The HDF5 library itself crashes with the damaged ones and the references, and makes gigabytes of a few. What zfp
    # leaves of a number depends on how often a chunk is packed, and NumPy has no bfloat16. With other seeds, there are wrong
    # numbers where a chunk has had no gzip, and gets as many bytes with it: the HDF5 library does not say so then. And it
    # cannot change a file that has its list of free parts behind its end.
    known = (
        "h5clear_fsm_persist_user_less",
        "bad_",
        "h5repack_attr_refs",
        "h5diff_hyper",
        "tbigdims",
        "h5ex_d_zfp",
        "tbfloat16",
    )
    return [path for path in files if not path.name.startswith(known) and path.stat().st_size < 3_000_000]


@pytest.mark.parametrize("path", files_of_others(), ids=lambda path: path.stem)
def test_the_same_edits_of_files_of_others(tmp_path, path):
    """Some are from programs of twenty years ago."""
    start = tmp_path / "start.h5"
    shutil.copyfile(path, start)
    try:
        with h5py.File(start) as file:
            edits.contents(file)
    except (KeyError, MemoryError, OSError, RuntimeError, TypeError, ValueError) as error:
        pytest.skip(f"h5py cannot read it: {error}")
    try:
        h5.File(start, "r+").close()
    except NotImplementedError as error:
        pytest.skip(str(error))
    for seed in range(2):
        edits.same_edits(seed, 12, tmp_path, start)


@pytest.mark.skipif(sys.platform != "linux" or not shutil.which("cc"), reason="needs LD_PRELOAD and a compiler")
@pytest.mark.parametrize("first", [0, 10])
def test_killed_programs(first):
    program = [sys.executable, edits.__file__, "kill", str(first), "10", "6"]
    done = subprocess.run(program, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def test_damaged_files(tmp_path):
    for seed in range(20):
        edits.damaged_edits(seed, 6, tmp_path)


def test_modes(path):
    with pytest.raises(FileNotFoundError):
        h5.File(path, "r+")
    with h5.File(path, "a") as file:
        assert file.mode == "r+" and file
        file["x"] = torch.arange(3)
    assert not file
    with pytest.raises(FileExistsError):
        h5.File(path, "x")
    with pytest.raises(FileExistsError):
        h5.File(path, "w-")
    with h5.File(path, "a") as file:
        assert list(file) == ["x"]
    with h5.File(path, "w") as file:
        assert list(file) == []
    with h5.File(path, "r") as file:
        assert file.mode == "r"
        with pytest.raises(ValueError, match='"r\\+"'):
            file["y"] = 1
    with pytest.raises(ValueError):
        h5.File(path, "rw")


def test_nothing_changes_after_close(path):
    file = h5.File(path, "w")
    file["x"] = torch.arange(3)
    x, group = file["x"], file.create_group("g")
    file.close()
    file.close()
    changes = [
        lambda: x[...],
        lambda: x.__setitem__(0, 1),
        lambda: file["x"],
        lambda: group.create_group("h"),
        lambda: x.attrs.__setitem__("a", 1),
        lambda: list(file),
    ]
    for change in changes:
        with pytest.raises(ValueError, match="closed"):
            change()


def test_elements(tmp_path):
    def start(file):
        file["x"] = np.arange(60, dtype="i4").reshape(6, 10)
        file.create_dataset("packed", data=np.arange(600.0).reshape(20, 30), chunks=(7, 8), compression="gzip")
        file.create_dataset("words", data=["a", "bb", "ccc"], dtype=h5py.string_dtype())
        file["one"] = 1.5

    def change(file):
        x = file["x"]
        x[0] = 7
        x[1:3, ::2] = np.arange(5)
        x[5, [1, 4, 8]] = [1, 2, 3]
        x[4, 4] = -1
        file["packed"][3:12, 5:20] = np.ones((9, 15), "f4")
        file["packed"][..., 29] = 0
        file["words"][1] = "something longer"
        file["words"][2] = ""
        file["one"][()] = 2.5
        file["one"].attrs["unit"] = "m"

    theirs, ours = both(tmp_path, change, start)
    edits.compare(theirs, ours)


def test_tensors(path):
    with h5.File(path, "w") as file:
        x = file.create_dataset("x", (4, 5), torch.float32, chunks=(2, 5))
        x[1] = torch.arange(5)
        x[2:, 1:3] = torch.tensor([[1.5, 2.5], [3.5, 4.5]], dtype=torch.float64)
        assert x[1].tolist() == [0, 1, 2, 3, 4]
        half = file.create_dataset("half", data=torch.ones(3, dtype=torch.bfloat16))
        half[1] = 0.5
        assert half[...].dtype == torch.bfloat16 and half[...].tolist() == [1, 0.5, 1]
    with h5py.File(path) as file:
        assert file["x"][2:, 1:3].tolist() == [[1.5, 2.5], [3.5, 4.5]]


def test_numbers_that_do_not_fit(path):
    with h5.File(path, "w") as file:
        file["x"] = torch.zeros(3, dtype=torch.uint8)
        for value in (300, -1, torch.tensor([1, 2, 256])):
            with pytest.raises(ValueError):
                file["x"][...] = value
        for shape in ((2,), (4,), (3, 3)):
            with pytest.raises(ValueError):
                file["x"][...] = torch.zeros(shape, dtype=torch.uint8)
        with pytest.raises((IndexError, ValueError)):
            file["x"][5] = 1
        with pytest.raises(ValueError):
            file["x"].resize(5, 0)
        assert file["x"][...].tolist() == [0, 0, 0]
        flags = file.create_dataset("flags", (3,), bool, fillvalue=1)
        flags[1] = 0
        with pytest.raises(ValueError):
            flags[1] = 2
        assert flags[...].tolist() == [True, False, True]


def test_rows_come_one_by_one(path):
    with h5.File(path, "w") as file:
        rows = file.create_dataset("rows", (0, 3), "f4", maxshape=(None, 3), chunks=(64, 3), compression="zstd")
        for i in range(500):
            rows.resize(i + 1, axis=0)
            rows[i] = torch.full((3,), float(i))
            if i % 100 == 0:
                assert rows[i].tolist() == [i] * 3 and len(rows) == i + 1
        rows.append(torch.full((4, 3), -1.0))
    size = path.stat().st_size
    with h5py.File(path) as file:
        assert file["rows"][:500, 1].tolist() == list(range(500))
        assert file["rows"][500:].tolist() == [[-1] * 3] * 4
    # A chunk is written once, when it is full, and not once for each of its rows.
    assert size < 30_000
    with h5.File(path, "a") as file:
        file.append("new", torch.arange(3), compression="lz4")
        file.append("new", torch.arange(3))
    with h5py.File(path) as file:
        assert file["new"][...].tolist() == [0, 1, 2] * 2


def test_tables(path):
    rows = np.zeros(4, [("time", "f8"), ("place", "f4", (3,)), ("name", "S5")])
    rows["time"] = range(4)
    with h5.File(path, "w") as file:
        table = file.create_dataset("table", data=rows, maxshape=(None,))
        table["time"] = torch.arange(4) * 10.0
        table[1:3, "place"] = torch.ones(2, 3)
        table[0] = (5.5, [1, 2, 3], "abc")
        table.append({"time": torch.tensor([9.0]), "place": torch.zeros(1, 3), "name": ["last"]})
    with h5py.File(path) as file:
        table = file["table"][...]
    assert table["time"].tolist() == [5.5, 10, 20, 30, 9]
    assert table["place"].tolist() == [[1, 2, 3], [1, 1, 1], [1, 1, 1], [0, 0, 0], [0, 0, 0]]
    assert table["name"].tolist() == [b"abc", b"", b"", b"", b"last"]


def test_groups(tmp_path):
    def change(module):
        def work(file):
            group = file.create_group("a/b")
            group["x"] = np.arange(3)
            file["again"] = group["x"]
            file["soft"] = module.SoftLink("/a/b/x")
            file["far"] = module.ExternalLink("other.h5", "/y")
            file.require_group("a").attrs["n"] = 1
            file.require_dataset("a/b/x", (3,), group["x"].dtype)
            file.move("a/b", "c/d")
            file.create_group("gone/deeper")["y"] = 1.0
            del file["gone"]
            file["c/d"].attrs.update({"p": 1, "q": "text"})
            del file["c/d"].attrs["p"]

        return work

    found = []
    for module in (h5py, h5):
        path = tmp_path / "file.h5"
        with module.File(path, "w") as file:
            change(module)(file)
        with h5py.File(path) as file:
            found.append(edits.contents(file))
    edits.compare(*found)


def test_order(path):
    with h5.File(path, "w", track_order=True) as file:
        for name in ("z", "a", "m/z", "m/a"):
            file[name] = 1
        plain = file.create_group("plain")
        plain["z"], plain["a"] = 1, 2
        for name in ("z", "a"):
            file.attrs[name] = 1
    with h5py.File(path) as file:
        assert list(file) == ["z", "a", "m", "plain"]
        assert (list(file["m"]), list(file["plain"]), list(file.attrs)) == (["z", "a"], ["a", "z"], ["z", "a"])


def test_deleted_objects(path):
    with h5.File(path, "w") as file:
        file["x"], file["y"] = torch.arange(3), torch.arange(4)
        x, y = file["x"], file["y"]
        file["other name"] = y
        del file["x"], file["y"]
        assert y[...].tolist() == [0, 1, 2, 3]
        with pytest.raises(OSError, match="deleted"):
            x[...]
        with pytest.raises(KeyError):
            del file["x"]


def test_room_is_used_again(path):
    with h5.File(path, "w") as file:
        for _ in range(50):
            file["x"] = torch.rand(100_000)
            del file["x"]
        file["x"] = torch.rand(100_000)
    assert path.stat().st_size < 1_500_000


def test_an_error_in_the_middle(path):
    """All that was changed before is in the file."""
    with pytest.raises(ZeroDivisionError), h5.File(path, "w") as file:
        file["x"] = torch.arange(3)
        raise ZeroDivisionError
    with h5py.File(path) as file:
        assert file["x"][...].tolist() == [0, 1, 2]


def test_a_program_that_never_closes(path):
    program = f"import torchhdf5 as h5; file = h5.File({str(path)!r}, 'w'); file['x'] = [1, 2, 3]"
    subprocess.run([sys.executable, "-c", program], check=True)
    with h5py.File(path) as file:
        assert file["x"][...].tolist() == [1, 2, 3]


def test_flush_shows_it_to_others(path):
    with h5.File(path, "w") as file:
        file["x"] = torch.arange(3)
        file.flush()
        with h5.File(path) as other:
            assert other["x"][...].tolist() == [0, 1, 2]


def read_in_a_child(dataset, queue):
    try:
        dataset[0] = 1
    except ValueError as error:
        queue.put((dataset[...].tolist(), str(error)))


@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
@pytest.mark.parametrize("way", STARTS)
def test_other_processes_only_read(way, path):
    context = multiprocessing.get_context(way)
    queue = context.Queue()
    with h5.File(path, "w") as file:
        file.create_dataset("x", data=torch.arange(9), chunks=(4,), compression="gzip")
        file["x"][5] = 50
        child = context.Process(target=read_in_a_child, args=(file["x"], queue))
        child.start()
        values, error = queue.get(timeout=60)
        child.join()
        assert values == [0, 1, 2, 3, 4, 50, 6, 7, 8] and ("process" in error or "open to read" in error)
        file["x"][0] = 7
    with h5py.File(path) as file:
        assert file["x"][...].tolist() == [7, 1, 2, 3, 4, 50, 6, 7, 8]


def test_pickle(path):
    with h5.File(path, "w") as file:
        file["x"] = torch.arange(3)
        copy = pickle.loads(pickle.dumps(file["x"]))
        assert copy.file.mode == "r" and copy[...].tolist() == [0, 1, 2]


def test_threads(path):
    """Some threads change a file, and others read it. Nobody sees half a change."""
    size = (64, 64)
    with h5.File(path, "w") as file:
        file.create_dataset("rows", (0, 8), "i8", maxshape=(None, 8), chunks=(16, 8), compression="gzip")
        file.create_dataset("same", size, "i4", chunks=(16, 16), compression="lz4")
        file.create_dataset("flat", (1000,), "i4")
        errors = []

        def add(i):
            rows = file["rows"]
            rows.append(torch.arange(len(rows), len(rows) + i % 7 + 1)[:, None].expand(-1, 8))

        def fill(i):
            file["same"][...] = torch.full(size, i, dtype=torch.int32)
            file["flat"][...] = torch.full((1000,), i, dtype=torch.int32)

        def names(i):
            file[f"g{i % 5}/n{i % 13}"] = torch.arange(i)
            del file[f"g{i % 5}/n{i % 13}"]

        def look(_):
            rows = file["rows"][...]
            assert (rows == torch.arange(len(rows))[:, None]).all()

        def look_at_all(_):
            found = file.load(["same", "flat"])
            assert len(found["same"].unique()) == 1 == len(found["flat"].unique())

        def repeat(work):
            try:
                for i in range(100):
                    if errors:
                        break
                    work(i)
            except BaseException as error:
                errors.append(error)

        threads = [threading.Thread(target=repeat, args=(w,)) for w in (add, fill, names, look, look_at_all, look)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(120)
            assert not thread.is_alive()
        if errors:
            raise errors[0]


def test_a_file_that_is_no_hdf5(path):
    path.write_bytes(b"something else" * 100)
    for mode in ("r+", "a"):
        with pytest.raises((OSError, ValueError)):
            h5.File(path, mode)
    assert path.read_bytes() == b"something else" * 100
    assert os.listdir(Path(path).parent) == ["some.h5"]


def test_references(path):
    with h5.File(path, "w") as file:
        file["g/x"], file["y"] = torch.arange(3), torch.arange(4)
        places = [file["g"].ref, None, file["y"].ref]
        file["places"] = places
        file.create_dataset("grid", (2, 2), h5.Reference)[0, 1] = file["g/x"].ref
        file["g"].attrs["other"] = file["y"].ref
        file["g"].attrs["lists"] = file["places"]
        file.create_dataset("lists", data=[[file["y"].ref], [], places], dtype=list[h5.Reference])
        table = file.create_dataset("table", (2,), {"place": h5.Reference, "count": "int32"})
        table[1] = (file["y"].ref, 5)
        assert file[file["places"][2]][...].tolist() == [0, 1, 2, 3]
        assert file["places"][1] is None
        with h5.File(path.with_name("other.h5"), "w") as other:
            for wrong in (file["y"].ref, [file["y"].ref], [[file["y"].ref]]):
                with pytest.raises(ValueError, match="another file"):
                    other["place"] = wrong
        with h5.Writer(path.with_name("third.h5")) as writer, pytest.raises(ValueError, match="another file"):
            writer["place"] = file["y"].ref
    with h5py.File(path) as file:
        group, nothing, y = file["places"][...]
        assert file[group] == file["g"] and not nothing and file[y] == file["y"]
        assert file[file["grid"][0, 1]] == file["g/x"] and not file["grid"][1, 1]
        assert file[file["g"].attrs["other"]] == file["y"]
        assert [len(places) for places in file["lists"]] == [1, 0, 3]
        assert file[file["lists"][2][0]] == file["g"]
        assert file[file["table"][1]["place"]] == file["y"] and file["table"][1]["count"] == 5


def test_references_to_what_is_gone(path):
    with h5.File(path, "w") as file:
        file["x"], file["y"] = torch.arange(3), torch.arange(4)
        gone, there = file["x"].ref, file["y"].ref
        file.move("y", "z")
        del file["x"]
        assert file[there][...].tolist() == [0, 1, 2, 3]
        with pytest.raises(OSError, match="object"):
            file[gone]


def test_types_with_names(path):
    table = np.dtype([("a", "<f4"), ("b", "<i2")])
    with h5.File(path, "w") as file:
        file["number"], file["g/table"] = torch.float32, table
        file["number"].attrs["unit"] = "m"
        file.create_dataset("x", (3,), file["number"])
        file.create_dataset("y", (3,), file["g/table"])
        file["x"].attrs.create("limits", [1, 2], dtype=file["number"])
        file["again"] = file["number"]
        file.copy("number", "copy")
        kind = file["g/table"]
        assert (kind.name, kind.parent.name, kind.dtype) == ("/g/table", "/g", {"a": torch.float32, "b": torch.int16})
        assert [name for name, thing in file.walk() if isinstance(thing, h5.Datatype)] == ["again", "copy", "g/table"]
        assert file[kind.ref].dtype == kind.dtype
        # Whoever wants all values does not want types.
        assert set(file.load()) == {"g", "x", "y"}
    with h5.File(path) as file:
        assert pickle.loads(pickle.dumps(file["number"])).attrs["unit"] == "m"
        with h5.File(path.with_name("other.h5"), "w") as other:
            file.copy("g", other)
            assert other["g/table"].dtype == kind.dtype
    with h5py.File(path) as file:
        assert (file["number"].dtype, file["g/table"].dtype) == (np.dtype("f4"), table)
        places = [h5py.h5o.get_info(file[name].id).addr for name in ("number", "again", "copy")]
        assert places[0] == places[1] != places[2]
        assert file["copy"].attrs["unit"] == "m"
        assert (file["x"].dtype, file["y"].dtype) == (np.dtype("f4"), table)
        assert file["x"].attrs["limits"].dtype == np.dtype("f4")


def test_bytes_in_front(path):
    with h5.File(path, "w", userblock_size=1024) as file:
        file["x"] = torch.arange(1000)
        file.create_dataset("g/zipped", data=torch.arange(10000), compression="gzip")
        assert file.userblock_size == 1024
    with open(path, "r+b") as file:
        file.write(b"something else")
    with h5.File(path, "r+") as file:
        assert file.userblock_size == 1024
        file["x"][5], file["y"] = -1, file["g/zipped"].ref
    with h5py.File(path) as file:
        assert file.userblock_size == 1024
        assert file["x"][5] == -1 and file[file["y"][()]][-1] == 9999
    assert path.read_bytes().startswith(b"something else")
    for wrong in (100, 513, 1536):
        with pytest.raises(ValueError, match="power of 2"):
            h5.File(path, "w", userblock_size=wrong)


@pytest.mark.parametrize("kind", ["text", "chunks", "group"])
def test_many_small_things(tmp_path, kind):
    """They do not need much more room than h5py takes for them."""

    def add(file, i):
        if kind == "text":
            file.create_dataset(f"{i}", data="hello")
        elif kind == "chunks":
            file.create_dataset(f"{i}", data=np.arange(10.0), chunks=(5,), compression="gzip")
        else:
            file.create_dataset(f"{i}/x", data=np.arange(10.0))
            file[f"{i}"].attrs["name"] = "hello"

    sizes = []
    for module in (h5py, h5):
        with module.File(tmp_path / module.__name__, "w") as file:
            for i in range(300):
                add(file, i)
        sizes.append((tmp_path / module.__name__).stat().st_size)
        with h5py.File(tmp_path / module.__name__) as file:
            assert len(file) == 300
            if kind == "text":
                assert {thing[()] for thing in file.values()} == {b"hello"}
    assert sizes[1] < 1.05 * sizes[0]


def scales(file):
    """What h5py knows about the axes of the datasets of a file."""
    found = {}
    for name, dataset in file.items():
        axes = [(axis.label, [(name, scale.name) for name, scale in axis.items()]) for axis in dataset.dims]
        users = dataset.attrs.get("REFERENCE_LIST", [])
        found[name] = (h5py.h5ds.is_scale(dataset.id), axes, sorted((file[place].name, axis) for place, axis in users))
    return found


def test_scales(tmp_path):
    def change(file):
        for name, length in (("x", 3), ("y", 4), ("other", 4), ("late", 3)):
            file[name] = np.arange(length)
        for name in ("data", "more"):
            file[name] = np.zeros((3, 4))
            file[name].dims[0].label = "wide"
            file[name].dims[1].label = "höhe"
        file["x"].make_scale("place")
        file["y"].make_scale()
        file["other"].make_scale("other")
        assert file["x"].is_scale and not file["data"].is_scale
        for name in ("data", "more"):
            file[name].dims[0].attach_scale(file["x"])
            file[name].dims[1].attach_scale(file["y"])
            file[name].dims[1].attach_scale(file["other"])
        file["data"].dims[0].attach_scale(file["late"])
        file["more"].dims[1].detach_scale(file["other"])
        file["more"].dims[0].detach_scale(file["x"])
        file["more"].dims[1].detach_scale(file["y"])
        assert file["data"].dims[1]["other"][...].tolist() == [0, 1, 2, 3]
        assert list(file["data"].dims[0].keys()) == ["place", ""]

    found = []
    for module in (h5py, h5):
        path = tmp_path / "some.h5"
        with module.File(path, "w") as file:
            change(file)
        with h5py.File(path) as file:
            found.append((scales(file), sorted(file["x"].attrs), sorted(file["more"].attrs)))
            # h5py goes on with it.
        with h5py.File(path, "r+") as file:
            file["more"].dims[1].attach_scale(file["y"])
            file["data"].dims[1].detach_scale(file["other"])
            found[-1] += (scales(file),)
    for theirs, ours in zip(*found):
        assert ours == theirs
    with h5.File(path, "r+") as file:
        # Twice is once.
        file["data"].dims[0].attach_scale(file["x"])
        assert len(file["data"].dims[0]) == 2 and len(file["x"].attrs["REFERENCE_LIST"]["dimension"]) == 1
        for wrong in (file["x"], file["data"]):
            with pytest.raises(ValueError):
                wrong.dims[0].attach_scale(file["data"])
        with pytest.raises(IndexError):
            file["data"].dims[2].attach_scale(file["x"])
        with pytest.raises(ValueError):
            file["data"].make_scale()


def write_all_kinds(file):
    """Something of everything that a copy has to bring along."""
    group = file.create_group("some", track_order=True)
    group.attrs["title"] = "a long text"
    group["numbers"] = np.arange(24.0).reshape(4, 6)
    group.create_dataset(
        "packed", data=np.arange(5000).reshape(100, 50), chunks=(9, 7), compression="gzip", shuffle=True
    )
    group.create_dataset("grows", (3, 4), "i2", maxshape=(None, 4), chunks=(2, 4), fillvalue=7)[1] = 5
    group.create_dataset(
        "words", data=["a", "", "ccc"] * 30, dtype=h5py.string_dtype(), chunks=(11,), compression="gzip"
    )
    group.create_dataset("late", (5,), "f4", fillvalue=2.5)
    lists = np.empty(4, object)
    lists[:] = [np.arange(i, dtype="i4") for i in range(4)]
    group.create_dataset("lists", data=lists, dtype=h5py.vlen_dtype("i4"))
    nested = file.create_dataset("some/table", (3,), [("name", h5py.string_dtype()), ("place", h5py.ref_dtype)])
    nested[1] = ("one", group["numbers"].ref)
    group["deep/er/x"] = 1
    group["again"] = group["numbers"]
    group["loop"] = group
    group["deep/up"] = group["deep"]
    group["path"] = h5py.SoftLink("/some/numbers")
    group["nowhere"] = h5py.SoftLink("/some/none")
    group["far"] = h5py.ExternalLink("far.h5", "/x")
    group["kind"] = np.dtype("f4")
    group.create_dataset("typed", data=np.ones(3, "f4"), dtype=group["kind"])
    group["x"] = np.arange(6)
    group["x"].make_scale("x")
    group["numbers"].dims[1].attach_scale(group["x"])
    file["outside"] = 1
    places = group.create_dataset("places", (4,), h5py.ref_dtype, chunks=(2,), compression="gzip")
    places[:3] = np.array([group.ref, file["outside"].ref, group["x"].ref], h5py.ref_dtype)
    many = group.create_group("many")
    for i in range(300):
        many[f"m{i}"] = i
        many.attrs[f"m{i}"] = i


def follow(group, has_references):
    """Everything in a group. What references lead to has its path there, or nothing if it is somewhere else."""
    found = {}

    def address(thing):
        return h5py.h5o.get_info(thing.id).addr

    # An object with several names gets the first one.
    names = {address(group): "."}
    group.visititems(lambda name, thing: names.setdefault(address(thing), name) and None)

    def value(x):
        if isinstance(x, h5py.Reference):
            return names.get(address(group.file[x])) if x and has_references else None
        if isinstance(x, np.ndarray) and x.dtype.kind == "O":
            return [value(one) for one in x]
        if isinstance(x, (np.ndarray, np.void)) and x.dtype.names:
            return [value(x[name]) for name in x.dtype.names]
        return x.tolist() if hasattr(x, "tolist") else x

    def visit(name, thing):
        found[name] = {name: value(x) for name, x in thing.attrs.items()}
        if isinstance(thing, h5py.Dataset):
            found[name][""] = (value(thing[()]), thing.shape, thing.maxshape, thing.chunks, str(thing.dtype))
            found[name]["names"] = h5py.h5o.get_info(thing.id).rc
            found[name]["filters"] = (thing.compression, thing.shuffle, value(thing.fillvalue))
        elif isinstance(thing, h5py.Group):
            links = {name: thing.get(name, getlink=True) for name in thing}
            found[name][""] = [(name, type(link).__name__, vars(link)) for name, link in links.items()]

    group.visititems(visit)
    return found


@pytest.mark.parametrize("version", ["earliest", "latest"])
def test_copies_to_another_file(version, tmp_path):
    with h5py.File(tmp_path / "far.h5", "w") as file:
        file["x"] = [1, 2]
    with h5py.File(tmp_path / "start.h5", "w", libver=version) as file:
        write_all_kinds(file)
    options = [{}, {"shallow": True}, {"expand_soft": True}, {"expand_external": True}, {"without_attrs": True}]
    for i, more in enumerate(options):
        with h5py.File(tmp_path / "start.h5") as start, h5py.File(tmp_path / f"theirs{i}.h5", "w") as end:
            start.copy("some", end, name="other", **more)
        for mode in ("r", "r+"):
            with (
                h5.File(tmp_path / "start.h5", mode) as start,
                h5.File(tmp_path / f"ours{i}{mode}.h5", "w") as end,
            ):
                start.copy(start["some"], end, name="other", **more)
            with h5py.File(tmp_path / f"ours{i}{mode}.h5") as ours, h5py.File(tmp_path / f"theirs{i}.h5") as theirs:
                # The HDF5 library lets some references lead to where something else is in the new file.
                same_things(follow(ours["other"], False), follow(theirs["other"], False))
                if not more:
                    with h5py.File(tmp_path / "start.h5") as start:
                        same_things(follow(ours["other"], True), follow(start["some"], True))


def same_things(ours, theirs):
    assert list(ours) == list(theirs)
    for name in theirs:
        assert ours[name] == theirs[name], name


@pytest.mark.parametrize("start", ["ours", "theirs", "theirs, latest"])
@pytest.mark.parametrize("kind", ["ordered", "to other files"])
def test_groups_with_many_links(tmp_path, kind, start):
    path, dice = tmp_path / "file.h5", np.random.default_rng(1)
    is_ordered = kind == "ordered"
    names = [f"n{number}{'x' * long}" for number, long in zip(dice.permutation(9000), dice.integers(0, 90, 9000))]
    links = {name: h5py.ExternalLink("other.h5", f"/{name}") for name in names}
    if is_ordered:
        links = {name: h5py.SoftLink(f"/{name}") if len(name) % 2 else links[name] for name in names}

    def add(library, group, some):
        for name in some:
            link = links[name]
            is_soft = isinstance(link, h5py.SoftLink)
            group[name] = library.SoftLink(link.path) if is_soft else library.ExternalLink(link.filename, link.path)

    def check(some):
        for library in (h5py, h5):
            with library.File(path) as file:
                group = file["group"]
                assert list(group) == (some if is_ordered else sorted(some))
                for name in [*some[:50], *some[-50:]]:
                    link = group.get(name, getlink=True)
                    assert type(link).__name__ == type(links[name]).__name__
                    assert link.path == links[name].path
                assert "nothing" not in group

    library, options = (h5, {}) if start == "ours" else (h5py, {"libver": "latest" if "latest" in start else None})
    with library.File(path, "w", **options) as file:
        add(library, file.create_group("group", track_order=is_ordered), names[:300])
    check(names[:300])
    with h5.File(path, "r+") as file:
        add(h5, file["group"], names[300:8000])
        with pytest.raises(ValueError, match="already"):
            file["group"][names[4000]] = 1
    check(names[:8000])
    gone = {names[i] for i in dice.permutation(8000)[:3000].tolist()}
    rest = [name for name in names[:8000] if name not in gone]
    with h5.File(path, "r+") as file:
        for name in gone:
            del file["group"][name]
        with pytest.raises(KeyError):
            del file["group"][names[8500]]
    check(rest)
    # The HDF5 library goes on, and then we do so.
    with h5py.File(path, "r+") as file:
        add(h5py, file["group"], names[8000:8400])
        for name in rest[:100]:
            del file["group"][name]
    rest = [*rest[100:], *names[8000:8400]]
    check(rest)
    with h5.File(path, "r+") as file:
        add(h5, file["group"], names[8400:])
        file.copy("group", "copy")
        for name in [*rest, *names[8400:-5]]:
            del file["group"][name]
    check(names[-5:])
    with h5py.File(path) as file:
        assert len(file["copy"]) == len(rest) + 600
    # What is gone leaves room for others.
    size = path.stat().st_size
    with h5.File(path, "r+") as file:
        for _ in range(5):
            add(h5, file["group"], names[:1000])
            for name in names[:1000]:
                del file["group"][name]
    assert path.stat().st_size < size + 200_000


@pytest.mark.parametrize("most", [(20, 6), (None, 6), (None, None)])
@pytest.mark.parametrize("chunks", [(20, 6), (7, 4)])
def test_shorter_with_plain_edges(tmp_path, most, chunks):
    """Chunks at the edge can be without filters. If a shorter dataset has such a chunk where a packed one was, only the bytes
    of the packed one are free, and not those behind them."""
    library = edits.h5py_library()
    if library is None:
        pytest.skip("there is no library of h5py to call")
    path = tmp_path / "x.h5"
    with h5py.File(path, "w", libver="latest") as file:
        plan = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        plan.set_chunk(chunks)
        plan.set_deflate(9)
        assert library.H5Pset_chunk_opts(ctypes.c_int64(plan.id), ctypes.c_uint(2)) >= 0
        space = h5py.h5s.create_simple(
            (20, 6), tuple(h5py.h5s.UNLIMITED if length is None else length for length in most)
        )
        packed = h5py.Dataset(h5py.h5d.create(file.id, b"packed", h5py.h5t.NATIVE_INT64, space, plan))
        packed[()] = numbers = np.arange(120).reshape(20, 6)
        for i in range(30):
            file[f"others/{i}"] = np.full(40, i)
    with h5.File(path, "r+", library="numpy") as file:
        file["packed"].resize((20, 3))
        file["packed"].resize((9, 3))
        # These come to where something was.
        for i in range(60):
            file[f"new/{i}"] = np.full(20, 1000 + i)
    with h5py.File(path) as file:
        np.testing.assert_array_equal(file["packed"][()], numbers[:9, :3])
        for i in range(30):
            np.testing.assert_array_equal(file[f"others/{i}"][()], np.full(40, i))
        for i in range(60):
            np.testing.assert_array_equal(file[f"new/{i}"][()], np.full(20, 1000 + i))


@pytest.mark.parametrize("waits", [False, True])
@pytest.mark.parametrize("most", [(100, 100), (None, 100), (None, None)])
@pytest.mark.parametrize("shapes", [[(63, 8)], [(54, 8), (55, 9)], [(30, 8)], [(63, 2), (90, 10)], [(41, 3)]])
def test_other_shapes_with_plain_edges(tmp_path, shapes, most, waits):
    """The dataset only says that chunks at the edge have no filters, and not which ones. With a new shape, others are there."""
    library = edits.h5py_library()
    if library is None:
        pytest.skip("there is no library of h5py to call")
    theirs, ours = tmp_path / "theirs.h5", tmp_path / "ours.h5"
    with h5py.File(theirs, "w", libver="latest") as file:
        plan = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        plan.set_chunk((27, 4))
        plan.set_deflate(4)
        plan.set_fletcher32()
        assert library.H5Pset_chunk_opts(ctypes.c_int64(plan.id), ctypes.c_uint(2)) >= 0
        limits = tuple(h5py.h5s.UNLIMITED if length is None else length for length in most)
        space = h5py.h5s.create_simple((40, 3), limits)
        x = h5py.Dataset(h5py.h5d.create(file.id, b"x", h5py.h5t.NATIVE_DOUBLE, space, plan))
        x[()] = np.arange(120).reshape(40, 3)
    shutil.copy(theirs, ours)
    with h5py.File(theirs, "r+") as a, h5.File(ours, "r+", "numpy") as b:
        for shape in shapes:
            for file in (a, b):
                if waits:
                    file["x"][29:32, 1] = -5.0
                file["x"].resize(shape)
                file["x"][20:40:3, -1] = 7.0
            np.testing.assert_array_equal(b["x"][()], a["x"][()])
        right = a["x"][()]
    with h5py.File(ours, "r+") as file:
        np.testing.assert_array_equal(file["x"][()], right)
        file["x"].resize((95, 11))
        file["x"][90:] = 3
        np.testing.assert_array_equal(file["x"][: len(right), : right.shape[1]][:90], right[:90])
    assert h5.File(ours, library="numpy")["x"][90:].tolist() == [[3.0] * 11] * 5


@pytest.mark.parametrize("half", [5, 64])
@pytest.mark.parametrize("version", [1, 2, 3])
def test_other_sizes_of_nodes(tmp_path, version, half):
    """A program can say how many chunks or links a node has. Only then, a superblock has version 1."""
    libraries = list(Path(h5py.__file__).parents[1].glob("h5py.libs/*hdf5-*"))
    if not libraries:
        pytest.skip("there is no library of h5py to call")
    library = ctypes.CDLL(str(libraries[0]))
    made, access = h5py.h5p.create(h5py.h5p.FILE_CREATE), h5py.h5p.create(h5py.h5p.FILE_ACCESS)
    assert library.H5Pset_istore_k(ctypes.c_int64(made.id), ctypes.c_uint(half)) >= 0
    assert library.H5Pset_sym_k(ctypes.c_int64(made.id), ctypes.c_uint(half - 1), ctypes.c_uint(half - 2)) >= 0
    lowest = [h5py.h5f.LIBVER_EARLIEST, h5py.h5f.LIBVER_V18, h5py.h5f.LIBVER_V110][version - 1]
    access.set_libver_bounds(lowest, h5py.h5f.LIBVER_LATEST)
    path = tmp_path / "a.h5"
    numbers = np.arange(10_000).reshape(100, 100)
    with h5py.File(h5py.h5f.create(bytes(path), h5py.h5f.ACC_EXCL, made, access)) as file:
        file["plain"] = numbers
        file.create_dataset("chunks", data=numbers, chunks=(3, 3))
        for i in range(200):
            file[f"links/{i}"] = i
    assert path.read_bytes()[8] == version
    with h5.File(path, "r+") as file:
        file["more"] = numbers
        file.create_dataset("more chunks", data=numbers, chunks=(3, 3), maxshape=(None, 100))
        file["chunks"][50:] = 7
        for i in range(0, 200, 3):
            del file[f"links/{i}"]
        for i in range(200, 300):
            file[f"links/{i}"] = i
            file[f"other links/{i}"] = i
    links = {str(i) for i in range(300) if i >= 200 or i % 3}
    with h5py.File(path, "r+") as file:
        assert (file["chunks"][:50] == numbers[:50]).all() and (file["chunks"][50:] == 7).all()
        assert all((file[name][...] == numbers).all() for name in ("plain", "more", "more chunks"))
        assert set(file["links"]) == links and all(file["links"][name][()] == int(name) for name in links)
        assert set(file["other links"]) == {str(i) for i in range(200, 300)}
        file["more chunks"].resize(150, axis=0)
        file["more chunks"][100:] = 9
        file["other links/x"] = 1
    with h5.File(path) as file:
        assert (file["more chunks"][100:] == 9).all() and (file["more chunks"][:100].numpy() == numbers).all()
        assert set(file["links"]) == links and len(file["other links"]) == 101


@pytest.mark.parametrize("kind", ["table", "addresses"])
def test_files_that_stay_as_they_are(tmp_path, kind):
    path, copy = tmp_path / "a.h5", tmp_path / "b.h5"
    library, made = edits.h5py_library(), h5py.h5p.create(h5py.h5p.FILE_CREATE)
    number = ctypes.c_int64(made.id)
    if library is None:
        pytest.skip("the HDF5 library of h5py is somewhere else")
    elif kind == "table":
        assert library.H5Pset_shared_mesg_nindexes(number, 1) >= 0
        assert library.H5Pset_shared_mesg_index(number, 0, 0x182A, 20) >= 0
    else:
        assert library.H5Pset_sizes(number, ctypes.c_size_t(4), ctypes.c_size_t(4)) >= 0
    with h5py.File(h5py.h5f.create(str(path).encode(), fcpl=made)) as file:
        for i in range(5):
            file[f"group/{i}"] = np.arange(100)
            file[f"group/{i}"].attrs["what"] = "the same text for all of them"
        del file["group/3"]
    before = path.read_bytes()
    with pytest.raises(NotImplementedError, match="can be changed|cannot be changed yet"):
        h5.File(path, "r+")
    assert path.read_bytes() == before
    with h5.File(path) as old, h5.File(copy, "w") as new:
        if kind == "addresses":
            for i in range(5):
                if i != 3:
                    new[f"group/{i}"] = old[f"group/{i}"][...]
                    new[f"group/{i}"].attrs.update(old[f"group/{i}"].attrs)
        else:
            old.copy("group", new)
    with h5.File(copy, "r+") as file:
        file["group/3"] = file["group/2"][:50]
        file["group/1"][5] = -1
    with h5py.File(copy) as file:
        assert file["group/3"].shape == (50,) and file["group/1"][5] == -1
        assert (file["group/4"][...] == np.arange(100)).all()
        assert file["group/4"].attrs["what"] == "the same text for all of them"


def test_a_tree_above_nothing(tmp_path):
    """The tree of an empty group has one level. If a damaged file says that it has more, nothing can be put into it."""
    path = tmp_path / "a.h5"
    with h5py.File(path, "w", libver="earliest"):
        pass
    healthy = path.read_bytes()
    at = healthy.index(b"TREE\0\0") + 5
    path.write_bytes(healthy[:at] + b"\1" + healthy[at + 1 :])
    with h5.File(path, "r+") as file:
        for _ in range(2):
            with pytest.raises(OSError, match="above nothing"):
                file.create_group("new")
            assert list(file) == []
    assert h5.File(path).keys() == []


@pytest.mark.parametrize("compression", [None, "gzip"])
def test_a_damaged_dataset_keeps_its_shape(tmp_path, compression):
    """A resize that fails has done nothing."""
    path = tmp_path / "a.h5"
    with h5py.File(path, "w", libver="earliest") as file:
        x = file.create_dataset("x", data=np.arange(100), chunks=(10,), maxshape=(200,), compression=compression)
        chunk = x.id.get_chunk_info(5)
    healthy = path.read_bytes()
    if compression:
        damaged = healthy[: chunk.byte_offset] + bytes(chunk.size) + healthy[chunk.byte_offset + chunk.size :]
    else:
        place = chunk.byte_offset.to_bytes(8, "little")
        assert healthy.count(place) == 1
        damaged = healthy.replace(place, (1 << 40).to_bytes(8, "little"))
    path.write_bytes(damaged)
    with h5.File(path, "r+") as file:
        for _ in range(2):
            with pytest.raises(OSError):
                file["x"].resize(55, axis=0)
            assert file["x"].shape == (100,) and file["x"][:50].tolist() == list(range(50))
        file["x"][60] = -1
        file["x"].resize(50, axis=0)
        file["x"].resize(70, axis=0)
    with h5py.File(path) as file:
        assert file["x"][...].tolist() == [*range(50), *[0] * 20]


def test_elements_where_the_superblock_is(tmp_path):
    """No healthy file has them there. Whoever changed them would destroy the file."""
    path = tmp_path / "a.h5"
    with h5py.File(path, "w", libver="earliest") as file:
        file["a"] = np.arange(1000)
        file["b"] = np.arange(10)
        place = file["a"].id.get_offset()
    healthy = path.read_bytes()
    where, bytes_of_a = place.to_bytes(8, "little"), (8000).to_bytes(8, "little")
    assert healthy.count(where + bytes_of_a) == 1
    for address in 0, 88:
        before = healthy.replace(where + bytes_of_a, address.to_bytes(8, "little") + bytes_of_a)
        path.write_bytes(before)
        with h5.File(path, "r+") as file:
            with pytest.raises(OSError, match="superblock"):
                file["a"][...]
            with pytest.raises(OSError, match="superblock"):
                file["a"][:5] = 7
            assert file["b"][3] == 3
        assert path.read_bytes() == before


def test_bytes_behind_the_end(tmp_path):
    """Nobody knows whose they are, so they stay. If a damaged file says that it ends too early, they are its own."""
    path = tmp_path / "a.h5"
    with h5py.File(path, "w") as file:
        file["one"] = np.arange(1000)
    length = path.stat().st_size
    with path.open("ab") as file:
        file.write(b"somebody" * 100)
    with h5.File(path, "r+"):
        pass
    assert path.read_bytes()[length:] == b"somebody" * 100
    with h5.File(path, "r+") as file:
        file["two"] = np.arange(5000)
    assert path.read_bytes()[length:][:800] == b"somebody" * 100
    with h5py.File(path) as file:
        assert (file["one"][...] == np.arange(1000)).all() and (file["two"][...] == np.arange(5000)).all()
    with path.open("r+b") as file:
        file.seek(40)
        file.write((900).to_bytes(8, "little"))
    with h5.File(path, "r+") as file:
        file["three"] = np.arange(5000)
    with h5py.File(path) as file:
        assert (file["one"][...] == np.arange(1000)).all() and (file["two"][...] == np.arange(5000)).all()
        assert (file["three"][...] == np.arange(5000)).all()
