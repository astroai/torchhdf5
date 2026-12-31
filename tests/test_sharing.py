"""Files that several programs have open at the same time."""

import ctypes
import json
import os
import pickle
import subprocess
import sys
import time

import h5py
import numpy as np
import pytest
import torch

import torchhdf5 as h5
import torchhdf5.h5py as ours_h5py

MODULES = {"h5py": h5py, "ours": ours_h5py}
IS_WINE = sys.platform == "win32" and hasattr(ctypes.windll.ntdll, "wine_get_version")
# On Windows, the HDF5 library locks the bytes themselves: nobody can write to a file that it reads, and nobody can read one
# that it changes. Wine locks them too, but does not stop anybody.
IS_STRICT = sys.platform == "win32" and not IS_WINE

# Another program, which does what each line of its input says.
OTHER = """
import json, sys
if sys.argv[1] == "ours":
    import torchhdf5.h5py as h5py
else:
    import h5py
file = None
for line in sys.stdin:
    what, *arguments = json.loads(line)
    try:
        if what == "open":
            file = h5py.File(arguments[0], **arguments[1])
        elif what == "share":
            file.swmr_mode = True
        elif what == "write":
            file["x"][...] = arguments[0]
            file.flush()
        elif file:
            file.close()
        print("done", flush=True)
    except Exception as error:
        print(type(error).__name__, flush=True)
"""


class Other:
    def __init__(self, module):
        self.module = module
        program = [sys.executable, "-c", OTHER, module]
        self.process = subprocess.Popen(program, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def __call__(self, *what):
        print(json.dumps(what), file=self.process.stdin, flush=True)
        return self.process.stdout.readline().strip()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.process.kill()
        self.process.communicate()


@pytest.fixture(scope="module", params=MODULES)
def other(request):
    with Other(request.param) as other:
        yield other


@pytest.fixture(autouse=True)
def usual(monkeypatch):
    monkeypatch.delenv("HDF5_USE_FILE_LOCKING", raising=False)


def make(path, **options):
    with h5py.File(path, "w", **options) as file:
        file["x"] = np.arange(3)
    return path


WAYS = {
    "r": {"mode": "r"},
    "r+": {"mode": "r+"},
    "r, no lock": {"mode": "r", "locking": False},
    "r+, no lock": {"mode": "r+", "locking": False},
    "r, lock": {"mode": "r", "locking": True},
    "swmr": {"mode": "r", "swmr": True},
    "a": {"mode": "a"},
    "w": {"mode": "w"},
}
# What another program can do while one has the file open in a way, for old files. In new ones, whoever changes them leaves
# a mark, and then only those who follow the changes can open them. Ours leaves it only if it lets others follow.
FINE = {
    "r": {"r", "r, no lock", "r+, no lock", "r, lock", "swmr"},
    "r+": {"r, no lock", "r+, no lock"},
    "r, no lock": set(WAYS),
    "r+, no lock": set(WAYS),
}
MARKED = {"r+": set(), "r+, no lock": {"w"}}
TEXTS = "unable to lock file", "already open for write", "not already open for SWMR"
if IS_STRICT:
    TEXTS += "error message = 'Permission denied'", "locked a portion of the file"


def follow(module, path):
    """Opens a file to which another program writes, and lets it go on."""
    options = {"locking": False} if IS_STRICT and module is h5py else {}
    return module.File(path, "r", swmr=True, **options)


@pytest.mark.parametrize("module", MODULES)
@pytest.mark.parametrize("version", ["earliest", "latest"])
@pytest.mark.parametrize("first", FINE)
def test_who_can_open_a_file(tmp_path, other, module, version, first):
    found = set()
    for number, (name, second) in enumerate(WAYS.items()):
        path = make(tmp_path / f"{number}.h5", libver=version)
        assert other("open", str(path), WAYS[first]) == "done"
        try:
            MODULES[module].File(path, **second).close()
            found.add(name)
        except OSError as error:
            assert any(text in str(error) for text in TEXTS)
        assert other("close") == "done"
    has_mark = version == "latest" and other.module == "h5py" and first in MARKED
    fine = (MARKED if has_mark else FINE)[first]
    if IS_STRICT and other.module == "h5py" and first in ("r", "r+"):
        # h5py writes to a file as soon as it is open to change it, and ours when there is a change.
        fine = {way for way in fine if first == "r" and (module, way) != ("h5py", "r+, no lock")}
    assert found == fine


def rows_of(count):
    return np.arange(2 * count, dtype="f4").reshape(count, 2)


# A program that adds rows all the time, and writes how many there are when it has closed the file.
GROWS = """
import sys, time
import numpy as np
if sys.argv[1] == "ours":
    import torchhdf5.h5py as h5py
else:
    import h5py
file = h5py.File(sys.argv[2], "w", libver="latest")
plain = file.create_dataset("plain", (0,), maxshape=(None,), chunks=(100,), dtype="i8")
packed = file.create_dataset("packed", (0, 7), maxshape=(None, 7), chunks=(33, 7), dtype="f4", compression="gzip")
file.swmr_mode = True
print("go", flush=True)
count, end, dice = 0, time.monotonic() + 1.5, np.random.default_rng(1)
while time.monotonic() < end:
    new = np.arange(count, count + dice.integers(1, 60))
    count += len(new)
    plain.resize((count,))
    plain[new[0] :] = new
    packed.resize((count, 7))
    packed[new[0] :] = new[:, None] * np.ones(7)
    file.flush()
file.close()
print(count)
"""


@pytest.mark.parametrize(("writer", "reader"), [("ours", "ours"), ("ours", "h5py"), ("h5py", "ours")])
def test_a_file_that_grows_while_others_read_it(tmp_path, writer, reader):
    path, lengths = tmp_path / "file.h5", [0]
    command = [sys.executable, "-c", GROWS, writer, str(path)]
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
        assert process.stdout.readline() == "go\n"
        with follow(MODULES[reader], path) as file:
            plain, packed = file["plain"], file["packed"]
            while process.poll() is None:
                for dataset, width in (plain, 1), (packed, 7):
                    dataset.refresh()
                    count = len(dataset)
                    start = max(0, count - 300)
                    # All rows that are there have their numbers.
                    assert (dataset[start:].reshape(count - start, width).T == np.arange(start, count)).all()
                    if dataset is plain:
                        lengths.append(count)
        count = int(process.stdout.read())
    assert lengths == sorted(lengths) and len(set(lengths)) > 3 and lengths[-1] <= count
    for module in MODULES.values():
        # The mark is gone, and nothing is missing.
        with module.File(path, "r+") as file:
            assert file["plain"][...].tolist() == list(range(count)) == file["packed"][:, 6].tolist()


# A program that never takes a break. It adds rows to a dataset beside many others, and writes over a picture.
BUSY = """
import sys
import numpy as np
if sys.argv[1] == "ours":
    import torchhdf5.h5py as h5py
else:
    import h5py
file = h5py.File(sys.argv[2], "w", libver="latest")
for i in range(400):
    file[f"still/{i}"] = np.full(i, i)
file["still/texts"] = [f"text {i}" for i in range(100)]
rows = file.create_dataset("rows", (0, 7), maxshape=(None, 7), chunks=(100, 7), dtype="f4", compression="lzf")
picture = file.create_dataset("picture", data=np.zeros((300, 300), "i4"))
file.swmr_mode = True
print("go", flush=True)
for number in range(1, 10**9):
    rows.resize((10 * number, 7))
    rows[-10:] = np.arange(10 * number - 10, 10 * number)[:, None] * np.ones(7)
    # In one step. With a single number, h5py writes each row on its own, and the file can have some of both.
    picture[...] = np.full((300, 300), number)
    file.flush()
"""


@pytest.mark.skipif(IS_WINE, reason="Wine needs 0.3 ms to say which file is open, and each look asks that")
def test_nobody_waits_for_new_rows(tmp_path):
    """On older systems and on the disks of a cluster, the times of a file do not show each write to it. Whoever trusts only
    them waits a hundred times longer for new rows than h5py."""
    path, times = tmp_path / "file.h5", {name: [] for name in MODULES}
    with subprocess.Popen([sys.executable, "-c", BUSY, "h5py", str(path)], stdout=subprocess.PIPE) as process:
        try:
            assert process.stdout.readline().strip() == b"go"
            datasets = {name: follow(module, path)["rows"] for name, module in MODULES.items()}
            # In turns, so that both have the same computer. Each has seen three new lengths at least.
            begin, seen = time.monotonic(), {name: set() for name in MODULES}
            while (spent := time.monotonic() - begin) < 2 or (min(map(len, seen.values())) < 3 and spent < 60):
                for name, rows in datasets.items():
                    end = time.monotonic() + 0.1
                    while (start_of_look := time.monotonic()) < end:
                        rows.refresh()
                        count = len(rows)
                        start = max(0, count - 5)
                        assert (rows[start:, 6] == np.arange(start, count)).all()
                        seen[name].add(count)
                        times[name].append(time.monotonic() - start_of_look)
        finally:
            process.kill()
    some = {name: np.quantile(found, [0, 0.5, 0.9, 1]) for name, found in times.items()}
    assert len(times["ours"]) > len(times["h5py"]) / 10, some


@pytest.mark.skipif(sys.platform != "linux", reason="other systems do not say where a file has holes")
@pytest.mark.parametrize("compression", [None, "lzf"])
def test_no_holes_where_others_read(tmp_path, compression):
    """Whoever writes to a part of a page in a hole waits for the server that has the file, and all who read it wait as
    well."""
    path, count = tmp_path / "file.h5", 0
    with ours_h5py.File(path, "w", libver="latest") as file, open(path, "rb") as raw:
        options = {"maxshape": (None, 7), "chunks": (100, 7), "dtype": "f8", "compression": compression}
        rows = file.create_dataset("rows", (0, 7), **options)
        images = file.create_dataset("images", (0, 60, 60), maxshape=(None, 60, 60), chunks=(1, 60, 60), dtype="f8")
        file.swmr_mode = True
        for _ in range(500):
            count += 7
            rows.resize((count, 7))
            rows[-7:] = np.random.default_rng(count).random((7, 7))
            if count % 5 == 0:
                images.resize(len(images) + 1, axis=0)
                images[-1] = count
            file.flush()
            assert os.lseek(raw.fileno(), 0, os.SEEK_HOLE) == os.fstat(raw.fileno()).st_size


@pytest.mark.parametrize("writer", MODULES)
def test_a_program_that_never_takes_a_break(tmp_path, writer):
    """Nobody waits for a moment without a write. Here every look takes longer than the time between two of them."""
    path, lengths, pictures = tmp_path / "file.h5", [], []
    still = {f"still/{i}": (i,) for i in range(400)} | {"still/texts": (100,), "picture": (300, 300)}
    with subprocess.Popen([sys.executable, "-c", BUSY, writer, str(path)], stdout=subprocess.PIPE) as process:
        try:
            assert process.stdout.readline().strip() == b"go"
            file = h5.File(path, while_written=True, library="numpy")
            begin = time.monotonic()
            # Where each read takes a while, a few looks are enough.
            while len(lengths) < 40 and (time.monotonic() - begin < 10 or len(lengths) < 6):
                shapes = {name: thing.shape for name, thing in file.walk() if isinstance(thing, h5.Dataset)}
                (count, width) = shapes.pop("rows")
                assert width == 7 and shapes == still
                lengths.append(count)
                rows = file["rows"]
                assert (rows[-500:].T == np.arange(max(0, len(rows) - 500), len(rows))).all()
                found = file.load(["rows", "still"])
                assert (found["rows"].T == np.arange(len(found["rows"]))).all() and len(found["rows"]) >= len(rows)
                assert found["still"]["texts"][-1] == "text 99" and len(found["still"]) == 401
                lengths.append(len(found["rows"]))
            # A program that writes over old numbers can do it quicker than anybody can read them.
            for _ in range(200 if process.poll() is None else 0):
                try:
                    numbers = np.unique(file["picture"][:])
                except OSError as error:
                    assert "all the time" in str(error)
                    break
                # Only Linux lets others wait for the end of a write. Elsewhere, if the program has to wait in the middle of one,
                # there is nothing but half a picture for a while, and nobody can know.
                assert len(numbers) == 1 or (sys.platform != "linux" and len(numbers) == 2)
                pictures.append(numbers[-1])
        finally:
            process.kill()
    assert lengths == sorted(lengths) and len(set(lengths)) > 3 and pictures == sorted(pictures)


@pytest.mark.parametrize("reader", MODULES)
@pytest.mark.parametrize("most", [(None, 2), (None, None), (200, 2)])
def test_readers_that_stay(tmp_path, reader, most):
    """What they know of the file stays right, whatever changes. The same dataset can be open several times."""
    path, datasets = tmp_path / "file.h5", []
    with ours_h5py.File(path, "w", libver="latest") as file:
        rows = file.create_dataset("rows", (0, 2), maxshape=most, chunks=(8, 2), dtype="f4", compression="gzip")
        file.swmr_mode = True
        for count in range(5, 105, 10):
            rows.resize((count, 2))
            rows[...] = rows_of(count) + count
            file.flush()
            datasets.append(follow(MODULES[reader], path)["rows"])
            for dataset in datasets:
                dataset.refresh()
                assert np.array_equal(dataset[...], rows_of(count) + count)


@pytest.mark.parametrize("version", ["earliest", "v108", ("earliest", "v108"), None])
def test_old_files_have_no_followers(tmp_path, version):
    for module in MODULES.values():
        with module.File(tmp_path / "file.h5", "w", libver=version) as file:
            with pytest.raises(RuntimeError):
                file.swmr_mode = True
            assert not file.swmr_mode


@pytest.mark.parametrize("version", ["v110", "v112", "latest", ("v110", "latest")])
def test_new_files_have_a_mark_for_who_changes_them(tmp_path, version):
    for module in MODULES.values():
        path = tmp_path / "file.h5"
        with module.File(path, "w", libver=version) as file:
            file["x"] = 1
            file.swmr_mode = True
            head = path.read_bytes()[:12]
            assert (head[8], head[11] & 0b101) == (3, 0b101)
            with pytest.raises(ValueError):
                file.swmr_mode = False
        assert path.read_bytes()[11] == 0
    with h5.File(path, "w") as file:
        file["x"] = 1
    assert path.read_bytes()[8] < 3


def test_a_program_that_was_killed_leaves_its_mark(tmp_path):
    path = tmp_path / "file.h5"
    with Other("ours") as other:
        assert other("open", str(path), {"mode": "w", "libver": "latest"}) == "done"
        assert other("share") == "done"
    for module in MODULES.values():
        with pytest.raises(OSError, match="already open for write"):
            module.File(path)
        with module.File(path, swmr=True) as file:
            assert list(file) == []
    with pytest.raises(OSError, match="while_written=True"):
        h5.File(path)
    assert h5.File(path, while_written=True).keys() == []
    # Whoever knows that nobody has it open can go on with it.
    with h5.File(path, "r+", while_written=True) as file:
        assert file.keys() == []
    with h5py.File(path, "r+") as file:
        assert list(file) == []


def test_a_file_that_another_program_changes(tmp_path, other):
    path = make(tmp_path / "file.h5")
    assert other("open", str(path), {"mode": "r+"}) == "done"
    is_shut = IS_STRICT and other.module == "h5py"
    with pytest.raises(BlockingIOError, match="Windows lets nobody read it" if is_shut else "while_written=True"):
        h5.File(path)
    with pytest.raises(BlockingIOError):
        h5.load(path)
    with pytest.raises(BlockingIOError):
        h5.File(path, "r+")
    if is_shut:
        for options in ({"while_written": True}, {"locking": False}):
            with pytest.raises(PermissionError):
                h5.File(path, **options)
        assert other("write", 7) == "done" == other("close")
        assert h5.File(path)["x"][...].tolist() == [7, 7, 7]
        return
    follower = h5.File(path, while_written=True)["x"]
    for options in ({"while_written": True}, {"locking": False}):
        assert h5.File(path, **options)["x"][...].tolist() == [0, 1, 2]
    assert other("write", 7) == "done"
    assert follower[...].tolist() == [7, 7, 7]
    assert other("close") == "done"
    assert h5.File(path)["x"][...].tolist() == [7, 7, 7]


def test_the_environment_can_turn_locks_off(tmp_path, other, monkeypatch):
    path = make(tmp_path / "file.h5")
    assert other("open", str(path), {"mode": "r+"}) == "done"
    for value, is_open in {"FALSE": True, "0": True, "TRUE": False, "1": False}.items():
        monkeypatch.setenv("HDF5_USE_FILE_LOCKING", value)
        if is_open and not (IS_STRICT and other.module == "h5py"):
            assert h5.File(path)["x"][...].tolist() == [0, 1, 2]
        else:
            with pytest.raises(PermissionError if is_open else BlockingIOError):
                h5.File(path)
    assert other("close") == "done"


@pytest.mark.skipif(not IS_STRICT, reason="other systems let everybody write to what somebody has locked")
def test_windows_stops_who_writes_while_h5py_reads(tmp_path):
    """Nothing is lost by that: the writer goes on where it was as soon as nobody has the lock."""
    path = tmp_path / "file.h5"
    with ours_h5py.File(path, "w", libver="latest") as file:
        rows = file.create_dataset("rows", data=np.arange(3))
        file.swmr_mode = True
        with h5py.File(path, "r", swmr=True) as reader:
            with pytest.raises(OSError, match="os error 33"):
                rows[...] = 5
                file.flush()
            assert reader["rows"][...].tolist() == [0, 1, 2]
        rows[...] = 7
        file.flush()
        with follow(h5py, path) as reader:
            assert reader["rows"][...].tolist() == [7, 7, 7]
    with h5py.File(path) as file:
        assert file["rows"][...].tolist() == [7, 7, 7]


def test_who_reads_does_not_stop_who_writes(tmp_path, other):
    path = make(tmp_path / "file.h5")
    file = h5.File(path)
    assert other("open", str(path), {"mode": "r+"}) == "done"
    assert other("write", 5) == "done" == other("close")
    assert file["x"][...].tolist() == [5, 5, 5]


def test_one_program_with_both(tmp_path):
    """Whoever changes a file can read it at the same time, also in another process."""
    path = make(tmp_path / "file.h5")
    with h5.File(path, "r+") as file:
        file["x"][1] = 9
        file.flush()
        assert h5.File(path)["x"][...].tolist() == [0, 9, 2]
        with pytest.raises(OSError, match="this one has it open"):
            h5.File(path, "r+", locking=False)
        for thing in (file, file["x"]):
            assert pickle.loads(pickle.dumps(thing)).file.mode == "r"
        loader = torch.utils.data.DataLoader(file["x"], num_workers=1, multiprocessing_context="spawn")
        assert [batch.tolist() for batch in loader] == [[0], [9], [2]]


def test_files_that_get_shorter(tmp_path):
    path = tmp_path / "file.h5"
    with h5.File(path, "w") as file:
        file["long"], file["short"] = np.arange(200_000), np.arange(9)
    reader = h5.File(path)
    before, short = os.path.getsize(path), reader["short"]
    with h5.File(path, "r+") as file:
        del file["long"]
        file["next"] = np.arange(1000)
    assert os.path.getsize(path) < before
    for _ in range(2):
        assert short[...].tolist() == list(range(9))
        assert reader["next"][...].tolist() == list(range(1000))


def test_nobody_sees_a_length_without_the_numbers(tmp_path):
    """A program that is killed, or one that looks, finds the last rows that somebody has written completely."""
    path = tmp_path / "file.h5"
    with h5.File(path, "w") as file:
        rows = file.create_dataset("rows", (0, 2), "f4", maxshape=(None, 2), chunks=(8, 2))
        rows.append(torch.ones(20, 2))
        file.flush()
        rows.append(torch.ones(20, 2))
        rows.resize((50, 2))
        assert rows.shape == (50, 2) and len(file["rows"]) == 50
        follower = h5.File(path)["rows"]
        with h5py.File(path, "r", locking=False) as other:
            assert other["rows"].shape == (20, 2)
        file.flush()
        with h5py.File(path, "r", locking=False) as other:
            assert other["rows"][:, 0].tolist() == [1] * 40 + [0] * 10
        assert follower.file["rows"].shape == (50, 2)


@pytest.mark.parametrize("seed", range(16))
def test_two_libraries_in_turns(tmp_path, seed):
    """Both change the same dataset, in a file that others could read meanwhile. An array gets the same changes."""
    path, dice = tmp_path / "file.h5", np.random.default_rng(seed)
    axes = 1 + seed % 3
    limit = (4000, 70, 16)[axes - 1]
    options = {"chunks": tuple(map(int, dice.integers(1, 4, axes))), "fillvalue": int(dice.integers(3)), "dtype": "i4"}
    options["maxshape"] = (None,) * axes if seed % 5 else (limit,) * axes
    if seed % 2:
        options["compression"] = "gzip"
    right = np.full(tuple(map(int, dice.integers(limit, size=axes))), options["fillvalue"], "i4")
    with [ours_h5py, h5py][int(seed % 4 == 3)].File(path, "w", libver="latest") as file:
        file.create_dataset("x", right.shape, **options)
    for step in range(8):
        with [ours_h5py, h5py][step % 3 // 2].File(path, "r+", libver="latest") as file:
            dataset = file["x"]
            if step == 4:
                file.swmr_mode = True
            for _ in range(4):
                shape, axis = list(right.shape), int(dice.integers(axes))
                shape[axis] = min(limit, shape[axis] + int(dice.integers(1 + limit // 4)))
                if step % 4 == 1:
                    shape[axis] = int(dice.integers(limit))
                dataset.resize(shape)
                longer = np.full(shape, options["fillvalue"], "i4")
                same = tuple(map(slice, np.minimum(shape, right.shape)))
                longer[same] = right[same]
                right = longer
                part = tuple(slice(*sorted(dice.integers(0, length + 1, 2))) for length in shape)
                right[part] = dice.integers(100, size=right[part].shape)
                dataset[part] = right[part]
                if dice.random() < 0.3:
                    file.flush()
                    assert np.array_equal(dataset[...], right)
        for module in MODULES.values():
            with module.File(path) as file:
                assert np.array_equal(file["x"][...], right)
