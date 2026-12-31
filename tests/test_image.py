"""Files whose structures are in an image of the cache of the HDF5 library, and not where they belong."""

import ctypes
import shutil

import h5py
import numpy as np
import pytest

import edits
import files
import torchhdf5 as h5
import torchhdf5.h5py as ours_h5py

library = edits.h5py_library()
pytestmark = pytest.mark.skipif(library is None, reason="needs the HDF5 library of h5py's wheel")


class Config(ctypes.Structure):
    """What `H5Pset_mdc_image_config` wants."""

    _fields_ = [
        ("version", ctypes.c_int),
        ("is_wanted", ctypes.c_bool),
        ("has_size", ctypes.c_bool),
        ("age", ctypes.c_int),
    ]


def with_image(path, change, is_new=True, block=0):
    """h5py makes or changes a file, and leaves its cache in it."""
    access, create = (h5py.h5p.create(kind) for kind in (h5py.h5p.FILE_ACCESS, h5py.h5p.FILE_CREATE))
    access.set_libver_bounds(h5py.h5f.LIBVER_LATEST, h5py.h5f.LIBVER_LATEST)
    create.set_userblock(block)
    config = Config(1, True, False, -1)
    assert library.H5Pset_mdc_image_config(ctypes.c_int64(access.id), ctypes.byref(config)) >= 0
    name = str(path).encode()
    if is_new:
        file = h5py.h5f.create(name, h5py.h5f.ACC_TRUNC, fcpl=create, fapl=access)
    else:
        file = h5py.h5f.open(name, h5py.h5f.ACC_RDWR, fapl=access)
    with h5py.File(file) as file:
        change(file)
    assert path.read_bytes().count(b"MDCI") == 1


def fill(file):
    dice = np.random.default_rng(0)
    file["x"] = np.arange(100.0)
    file.create_dataset("packed", data=files.numbers(dice, (100, 40), "i4"), chunks=(7, 9), compression="gzip")
    file.create_dataset("tree", data=np.arange(4000).reshape(100, 40), chunks=(7, 9), maxshape=(None, None))
    file.create_dataset("longer", data=np.arange(777), chunks=(10,), maxshape=(None,))
    file.create_dataset("words", data=["one", "two" * 400], dtype=h5py.string_dtype())
    file.create_group("a/b").attrs["about"] = np.arange(700)
    for i in range(60):
        file["a"][f"number {i}"] = i


def look(file):
    file.visititems(lambda _, thing: thing[()] if isinstance(thing, h5py.Dataset) else None)
    file["new"] = 1


def everything(path, library="numpy"):
    with h5.File(path, library=library) as file:
        names = []
        file.visit(names.append)
        things = [(name, file[name]) for name in sorted(names)]
        value = [
            (name, dict(thing.attrs), None if isinstance(thing, h5.Group) else thing[()]) for name, thing in things
        ]
        return repr(value)


@pytest.mark.parametrize("block", [0, 512])
@pytest.mark.parametrize("is_new", [True, False])
def test_files_with_an_image(tmp_path, is_new, block):
    path, plain = tmp_path / "x.h5", tmp_path / "plain.h5"
    with h5py.File(plain, "w", libver="latest") as file:
        fill(file)
    if is_new:
        with_image(path, fill, block=block)
    else:
        with h5py.File(path, "w", libver="latest", userblock_size=block) as file:
            fill(file)
        with_image(path, look, is_new=False)
        with h5py.File(plain, "r+", libver="latest") as file:
            look(file)
    assert everything(path) == everything(plain)
    with ours_h5py.File(path) as file:
        assert file["x"][5] == 5 and file["packed"].compression == "gzip"


def test_what_a_file_with_an_image_cannot_do(tmp_path):
    path = tmp_path / "x.h5"
    with_image(path, fill)
    whole = path.read_bytes()
    with pytest.raises(NotImplementedError, match="image of a cache"):
        h5.File(path, "r+")
    assert path.read_bytes() == whole
    start = whole.index(b"MDCI")
    for at in (4, 14, 300, 9000):
        damaged = bytearray(whole)
        damaged[start + at] ^= 1
        (tmp_path / "damaged.h5").write_bytes(damaged)
        with pytest.raises(OSError, match="checksum"):
            h5.File(tmp_path / "damaged.h5")


def test_the_library_puts_the_structures_where_they_belong(tmp_path):
    """That is what it does when it changes such a file. A reader who has it open cannot go on with the image."""

    def little(file):
        file["x"] = np.arange(100.0)
        file["y"] = 3

    path = tmp_path / "x.h5"
    with_image(path, little)
    with h5.File(path) as file:
        assert file["x"][99] == 99
        with h5py.File(path, "r+", locking=False) as theirs:
            theirs["x"][:] = 1
            theirs["z"] = 5
        with pytest.raises(OSError, match="Open it again"):
            file["x"][...]
    assert sorted(h5.load(path)) == ["x", "y", "z"]
    with h5.File(path, "r+") as file:
        file["w"] = 5
    with h5py.File(path) as file:
        assert file["w"][()] == 5 and file["x"][99] == 1


def test_copies(tmp_path):
    path = tmp_path / "x.h5"
    with_image(path, fill)
    with h5.File(path) as file, h5.File(tmp_path / "copy.h5", "w") as copy:
        for name in file:
            file.copy(name, copy)
    with h5py.File(tmp_path / "plain.h5", "w") as file:
        fill(file)
    assert everything(tmp_path / "copy.h5") == everything(tmp_path / "plain.h5")
    shutil.copy(path, tmp_path / "again.h5")
    assert everything(tmp_path / "again.h5") == everything(path)
