"""Datasets whose elements are in files without any format, as detectors write them."""

import contextlib
import multiprocessing
import os
import random
import time

import h5py
import numpy as np
import pytest
import torch

import torchhdf5 as h5
from systems import has_links
from test_changing import answer_of, being_overwritten, told


@pytest.fixture
def here(tmp_path, monkeypatch):
    """The HDF5 library looks for such files where the program is."""
    monkeypatch.chdir(tmp_path)
    return tmp_path


def images(folder, count, header=100):
    """One file for each image, with something in front of it."""
    data = np.random.default_rng(0).integers(0, 1 << 16, (count, 6, 7)).astype(">u2")
    for i, image in enumerate(data):
        (folder / f"image_{i:03}.raw").write_bytes(b"x" * header + image.tobytes())
    return data, [(f"image_{i:03}.raw", header, data[0].nbytes) for i in range(count)]


def test_files_of_a_detector(here):
    data, parts = images(here, 200)
    with h5.File("all.h5", "w", "numpy") as file:
        dataset = file.create_dataset("images", data.shape, ">u2", external=parts)
        assert dataset.external == parts
        assert (dataset[...] == data).all()
        dice = random.Random(0)
        for _ in range(100):
            i, j = dice.randrange(200), dice.randrange(6)
            assert (dataset[i, j:] == data[i, j:]).all()
        some = np.sort(np.random.default_rng(0).choice(200, 50, replace=False))
        assert (dataset[some, 2:4, ::3] == data[some, 2:4, ::3]).all()
        # Nothing has changed them.
        assert (here / "image_007.raw").read_bytes()[:100] == b"x" * 100
        dataset[7, 1] = 5
        data[7, 1] = 5
    with h5py.File("all.h5") as file:
        assert file["images"].external == parts
        assert (file["images"][()] == data).all()
    image = h5.load("all.h5", group="images")[13]
    assert torch.equal(image, torch.from_numpy(data[13].astype("u2")))


@pytest.mark.parametrize("maxshape", [None, (None, 3)])
def test_new_files(here, maxshape):
    data = np.arange(30, dtype="f4").reshape(10, 3)
    parts = [("one.raw", 8, 50), (here / "two.raw", 0, None)]
    if maxshape is None:
        parts[1] = ("two.raw", 2, 70)
    with h5.File("some.h5", "w") as file:
        dataset = file.create_dataset("a", data=torch.from_numpy(data), external=parts, maxshape=maxshape)
        assert dataset.external == [(str(name), start, size) for name, start, size in parts]
        assert dataset.chunks is None and not dataset.is_virtual
        assert torch.equal(dataset[...], torch.from_numpy(data))
    assert (here / "one.raw").read_bytes() == bytes(8) + data.tobytes()[:50]
    assert (here / "two.raw").read_bytes() == bytes(parts[1][1]) + data.tobytes()[50:]
    with h5py.File("some.h5") as file:
        assert (file["a"][()] == data).all()


def test_the_same_changes_as_h5py(tmp_path, monkeypatch):
    """Parts that end anywhere, and changes of any elements."""
    for seed in range(25):
        files = []
        for library in (h5py, h5):
            folder = tmp_path / f"{seed}-{library.__name__}"
            folder.mkdir()
            monkeypatch.chdir(folder)
            dice, numbers = random.Random(seed), np.random.default_rng(seed)
            dtype = dice.choice(["i4", ">f8", "u1", [("a", "u1"), ("b", ">f4")]])
            shape = (dice.randrange(1, 30), dice.randrange(1, 9), dice.randrange(1, 5))
            left, parts = int(np.prod(shape)) * np.dtype(dtype).itemsize, []
            while left > 0:
                size = dice.randrange(1, left + 20)
                parts.append((f"{dice.randrange(3)}.raw", 1000 * len(parts), size))
                left -= size
            files.append({})
            with library.File("some.h5", "w") as file:
                dataset = file.create_dataset("a", shape, dtype, external=parts)
                # Each file has to be there for h5py to read them.
                dataset[...] = np.zeros(shape, dtype)
                for _ in range(12):
                    axes = []
                    for length in shape:
                        start = dice.randrange(length)
                        axes.append(slice(start, dice.randrange(start, length) + 1, dice.randrange(1, 4)))
                    if dice.random() < 0.3:
                        axes[0] = np.sort(numbers.choice(shape[0], dice.randrange(shape[0]) + 1, replace=False))
                    new = numbers.integers(0, 200, np.empty(shape, "u1")[tuple(axes)].shape)
                    if isinstance(dtype, list):
                        new = np.rec.fromarrays([new, new + 0.5], dtype=dtype).view(np.ndarray)
                    dataset[tuple(axes)] = new.astype(dtype)
                values = dataset[()]
                if library is h5 and isinstance(values, dict):
                    values = np.rec.fromarrays([values["a"].numpy(), values["b"].numpy()], dtype=dtype)
                files[-1]["values"] = np.asarray(values).astype(dtype).tobytes()
            for name in sorted(os.listdir()):
                if name.endswith(".raw"):
                    files[-1][name] = (folder / name).read_bytes()
        assert files[0] == files[1], seed


def test_files_that_are_missing_or_too_short(here):
    data = np.arange(40, dtype="i4").reshape(10, 4)
    parts = [("a.raw", 0, 80), ("b.raw", 0, None)]
    with h5.File("some.h5", "w") as file:
        file.create_dataset("a", data=data, external=parts)
    os.rename("b.raw", "other")
    with h5.File("some.h5", library="numpy") as file:
        # Only what somebody wants has to be there.
        assert (file["a"][:5] == data[:5]).all()
        with pytest.raises(FileNotFoundError, match=r"b\.raw"):
            file["a"][4:6]
        # Another program is still writing it.
        (here / "b.raw").write_bytes(data[5:7].tobytes())
        assert (file["a"][:7] == data[:7]).all()
        with pytest.raises(OSError, match=r"b\.raw with the data is shorter"):
            file["a"][...]
        with open("b.raw", "ab") as raw:
            raw.write(data[7:].tobytes())
        assert (file["a"][...] == data).all()
        # And now it makes another one. On Windows, it cannot take the name of one that is open.
        (here / "new").write_bytes((data[5:] * 2).tobytes())
        if os.name == "nt":
            file.close()
            file = h5.File("some.h5", library="numpy")
        os.replace("new", "b.raw")
        assert (file["a"][5:] == data[5:] * 2).all()
    os.truncate("a.raw", 30)
    with h5.File("some.h5", library="numpy", fill_missing=True) as file, h5py.File("some.h5") as other:
        assert (file["a"][...] == other["a"][()]).all()
        assert (file["a"][2:5] == 0).all()


def test_longer_and_shorter(here):
    with h5.File("some.h5", "w", "numpy") as file:
        dataset = file.create_dataset("a", (2, 3), "i2", maxshape=(None, 3), external="a.raw", fillvalue=7)
        dataset[...] = 1
        dataset.append(np.full((3, 3), 2, "i2"))
        assert dataset.shape == (5, 3)
        dataset.resize((4, 3))
        assert dataset[...].tolist() == [[1] * 3] * 2 + [[2] * 3] * 2
        with pytest.raises(ValueError, match=r"maxshape|longer|limit"):
            dataset.resize((4, 4))
        fixed = file.create_dataset("b", (2, 3), "i2", maxshape=(4, 3), external=[("b.raw", 0, 24)])
        fixed.resize((4, 3))
        fixed[3] = 9
        with pytest.raises(ValueError):
            fixed.resize((5, 3))
    # The file stays as long as it was.
    assert os.path.getsize("a.raw") == 30
    with h5py.File("some.h5") as file:
        assert file["a"].shape == (4, 3)
        assert file["a"][()].tolist() == [[1] * 3] * 2 + [[2] * 3] * 2
        assert file["b"][()].tolist() == [[0] * 3] * 3 + [[9] * 3]


def test_what_is_not_possible(here):
    end = [("a.raw", 0, None)]
    with h5.File("some.h5", "w") as file:
        for options in [
            {"external": end, "chunks": (2, 2)},
            {"external": end, "compression": "gzip"},
            {"external": end, "fletcher32": True},
            {"external": [*end, ("b.raw", 0, 100)]},
            {"external": [("a.raw", 0, 47)]},
            {"external": [("a.raw", 0, 100)], "maxshape": (None, 4)},
            {"external": end, "maxshape": (3, None)},
            {"external": [("", 0, 100)]},
        ]:
            with pytest.raises(ValueError):
                file.create_dataset("a", (3, 4), "i4", **options)
        for external in ["a.raw"], [("a.raw", 0)], [("a.raw", 0, "x")], [("a.raw", -1, 9)], 5:
            with pytest.raises(TypeError):
                file.create_dataset("a", (3, 4), "i4", external=external)
        with pytest.raises(FileNotFoundError):
            file.create_dataset("a", data=np.arange(3), external="nowhere/a.raw")
        # Nothing is left of all that.
        assert file.keys() == [] and os.listdir() == ["some.h5"]
        assert file.create_dataset("a", (3, 4), "i4", external=[]).external is None


def test_only_files_that_may_be_used(tmp_path):
    """A file from somebody else cannot write to any other file, and nobody writes to one that only has the same name."""
    (tmp_path / "in").mkdir()
    (tmp_path / "out").mkdir()
    secret, path = tmp_path / "out/a.raw", tmp_path / "in/some.h5"
    secret.write_bytes(b"secret!!")
    with h5.File(path, "w", "numpy") as file:
        for name in secret, "../out/a.raw", tmp_path / "out/new.raw":
            with pytest.raises(PermissionError):
                file.create_dataset("a", (8,), "u1", external=name)
    with h5.File(path, "r+", "numpy", other_files="anywhere") as file:
        assert bytes(file.create_dataset("a", (8,), "u1", external=secret)[...]) == b"secret!!"
        file.create_dataset("b", (8,), "u1", external=tmp_path / "in/b.raw")[...] = 1
    with h5.File(path, "r+", "numpy") as file:
        with pytest.raises(PermissionError):
            file["a"][...]
        with pytest.raises(PermissionError):
            file["a"][...] = 0
    with h5.File(path, "r+", "numpy", efile_prefix=tmp_path / "out") as file:
        assert bytes(file["a"][...]) == b"secret!!"
    # A link that leads out of the folder to nothing yet.
    if has_links(tmp_path):
        (tmp_path / "in/link.raw").symlink_to("../out/new.raw")
        with h5.File(path, "r+", "numpy") as file, pytest.raises(PermissionError):
            file.create_dataset("c", (8,), "u1", external="link.raw")
        os.remove(tmp_path / "in/link.raw")
    if os.name == "nt":
        # Only to look for it would tell the other computer who the user is.
        with h5py.File(tmp_path / "in/far.h5", "w") as file:
            file["x"] = h5py.ExternalLink("//nobody/data/x.h5", "/")
        with pytest.raises(PermissionError, match="outside of its folder"):
            h5.File(tmp_path / "in/far.h5")["x"]
    assert secret.read_bytes() == b"secret!!" and not (tmp_path / "out/new.raw").exists()
    with h5.File(path, "r+", "numpy", other_files="never") as file:
        for name in "a", "b":
            with pytest.raises(PermissionError):
                file[name][...]
    # Somebody has moved all of it, and the other file is there under its name.
    os.rename(tmp_path / "in", tmp_path / "moved")
    with h5.File(tmp_path / "moved/some.h5", "r+", "numpy") as file:
        assert (file["b"][...] == 1).all()
        with pytest.raises(FileNotFoundError, match="Nothing is written"):
            file["b"][...] = 2


def test_copies(here):
    data = np.arange(12)
    with h5.File("some.h5", "w", "numpy") as file:
        file.create_dataset("a", data=data, external=[("a.raw", 0, 50), ("b.raw", 3, None)])
        file.create_dataset("texts", data=["a", "bcd"], external="texts.raw")
        assert file["texts"][...] == ["a", "bcd"]
        file.copy("a", "b")
        file["b"][3] = 77
        assert file["a"][3] == 77
        with h5.File("other.h5", "w", "numpy") as other:
            other.copy(file["a"], "c")
            assert (other["c"][...] == file["a"][...]).all()
            with pytest.raises(NotImplementedError):
                other.copy(file["texts"], "texts")
        del file["a"]
        assert (file["b"][4:] == data[4:]).all()
    with h5py.File("other.h5") as file:
        assert file["c"].external == [("a.raw", 0, 50), ("b.raw", 3, h5py.h5f.UNLIMITED)]
        assert file["c"][3] == 77


def total(path, folder, results):
    with h5.File(path, library="numpy", efile_prefix=folder, virtual_prefix=folder) as file:
        results.put((int(file["a"][...].sum()), int(file["v"][...].sum())))


def test_other_folders(tmp_path, monkeypatch):
    """The prefixes of the HDF5 library."""
    (tmp_path / "raw").mkdir()
    data = np.arange(10, dtype="i8")
    (tmp_path / "raw/a.raw").write_bytes(data.tobytes())
    with h5py.File(tmp_path / "raw/part.h5", "w") as file:
        file["x"] = data
    path = tmp_path / "some.h5"
    with h5py.File(path, "w") as file:
        file.create_dataset("a", (10,), "i8", external="a.raw")
        layout = h5py.VirtualLayout((10,), "i8")
        layout[:] = h5py.VirtualSource("part.h5", "x", (10,))
        file.create_virtual_dataset("v", layout)
    with h5.File(path) as file:
        for name in "a", "v":
            with pytest.raises(FileNotFoundError):
                file[name][...]
    for folder in tmp_path / "raw", "${ORIGIN}/raw":
        with h5.File(path, efile_prefix=folder, virtual_prefix=folder) as file:
            assert file["a"][...].tolist() == file["v"][...].tolist() == data.tolist()
    # Another process finds them as well.
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    process = context.Process(target=total, args=(path, tmp_path / "raw", results))
    process.start()
    assert results.get(timeout=60) == (45, 45)
    process.join()
    monkeypatch.setenv("HDF5_EXTFILE_PREFIX", str(tmp_path / "raw"))
    monkeypatch.setenv("HDF5_VDS_PREFIX", "${ORIGIN}/raw")
    with h5.File(path) as file:
        assert file["a"][...].tolist() == file["v"][...].tolist() == data.tolist()


@told
def test_while_another_program_writes(tmp_path):
    """The numbers are those of one version of the file."""
    shape = (3000, 1000)
    versions = [tmp_path / str(i) for i in (1, 2)]
    for i, version in enumerate(versions):
        version.write_bytes(np.full(shape, i + 1, "f4").tobytes())
    raw = tmp_path / "a.raw"
    raw.write_bytes(versions[0].read_bytes())
    with h5.File(tmp_path / "some.h5", "w", "numpy") as file:
        dataset = file.create_dataset("a", shape, "f4", external=raw)
        with being_overwritten(raw, versions):
            found, count, begin = set(), 0, time.monotonic()
            while count < 30 and time.monotonic() - begin < 40:
                numbers = answer_of(lambda: dataset[...])
                if numbers is not None:
                    found.add(tuple(np.unique(numbers)))
                    count += 1
    assert found and found <= {(1.0,), (2.0,)}


def what_happens(library, folder):
    """The same calls, and what comes out: values, names of errors, and files."""
    log = []

    def note(work):
        try:
            made = work()
            log.append(made.tolist() if hasattr(made, "tolist") else made)
        except Exception as error:
            # The HDF5 library has one kind of error for all files that it cannot open.
            log.append("OSError" if isinstance(error, OSError) else type(error).__name__)

    end = library.h5f.UNLIMITED
    (folder / "work").mkdir()
    (folder / "raw").mkdir()
    with contextlib.chdir(folder / "work"), library.File(folder / "some.h5", "w") as file:

        def make(name, shape=(4, 3), dtype="i4", **options):
            return file.create_dataset(name, shape, dtype, **options)

        one = make("one", external=[("a.raw", 4, 24), ("b.raw", 0, end)])
        note(lambda: sorted(os.listdir()))
        note(lambda: one[()])
        one[1, 1] = 5
        note(lambda: sorted(os.listdir()))
        note(lambda: one[:2])
        note(lambda: one[()])
        note(
            lambda: (
                one.external,
                one.chunks,
                one.id.get_storage_size(),
                one.id.get_space_status(),
                one.id.get_offset(),
            )
        )
        plist = one.id.get_create_plist()
        note(lambda: (plist.get_layout(), plist.get_external_count(), plist.get_external(1), plist.get_fill_time()))
        two = make("two", external="c.raw", fillvalue=7)
        two[0] = 1
        note(lambda: two[()])
        note(lambda: make("s1", external=[("d.raw", 0, 24)]))
        note(lambda: make("s2", external=[("d.raw", 0, 48)], maxshape=(8, 3)))
        note(lambda: make("s3", external=[("d.raw", 0, end), ("e.raw", 0, 48)]))
        note(lambda: make("s4", external="d.raw", maxshape=(4, None)))
        note(lambda: make("s5", external="d.raw", chunks=(2, 3)))
        note(lambda: make("s6", external="d.raw", chunks=True))
        note(lambda: make("s7", external="d.raw", compression="gzip"))
        note(lambda: make("s8", external=[("d.raw", -1, 48)]))
        note(lambda: make("s9", external=[("d.raw", 0, -1)]))
        note(lambda: make("s10", external=[]).external)
        note(lambda: make("s11", (), external="d.raw").external)
        note(lambda: file.create_dataset("s12", data=5, external="d.raw").external)
        note(lambda: file.create_dataset("s13", data=library.Empty("f"), external="d.raw").external)
        note(lambda: make("s14", data=np.ones((4, 3)), external="/nowhere/d.raw"))
        note(lambda: make("s15", external=[("", 0, 48)]))
        note(lambda: make("s16", (0, 3), external="d.raw", maxshape=(None, 3)).resize((2, 3)))
        note(lambda: make("s17", external=[("f.raw", 0, 24), ("f.raw", 24, 24)], data=np.arange(12).reshape(4, 3))[()])
        # In another folder.
        three = make("three", external="g.raw", efile_prefix="${ORIGIN}/raw")
        three[()] = np.arange(12).reshape(4, 3)
        note(lambda: three[()])
        note(lambda: three.id.get_access_plist().get_efile_prefix().endswith(b"/raw"))
        note(lambda: sorted(os.listdir(folder / "raw")))
        file.copy("three", "four")
        note(lambda: file["four"].external)
        note(lambda: file.require_dataset("four", (4, 3), "i4", efile_prefix=str(folder / "raw"))[()])
        dapl = library.h5p.create(library.h5p.DATASET_ACCESS)
        dapl.set_efile_prefix(os.fsencode(folder / "raw"))
        note(lambda: library.Dataset(library.h5d.open(file.id, b"four", dapl))[()])
        dcpl = library.h5p.create(library.h5p.DATASET_CREATE)
        dcpl.set_external(b"g.raw", 12, end)
        space = library.h5s.create_simple((3, 3))
        low = library.h5d.create(file.id, b"five", library.h5t.NATIVE_INT32, space, dcpl, dapl=dapl)
        note(lambda: library.Dataset(low)[()])
    with contextlib.chdir(folder), library.File(folder / "some.h5") as file:
        note(lambda: file["one"][()])
        note(lambda: file["one"].external)
    return log


def test_the_module_like_h5py(tmp_path):
    from torchhdf5 import h5py as ours

    found = []
    for library in (h5py, ours):
        folder = tmp_path / library.__name__
        folder.mkdir()
        found.append(what_happens(library, folder))
    for i, (theirs, mine) in enumerate(zip(*found, strict=True)):
        assert mine == theirs, i
