"""Damaged files give an error or some answer. They never stop the program, and never take much memory.

The fuzzer in fuzz/ goes further: `cargo +nightly fuzz run file`.
"""

import os
import random
import resource
from pathlib import Path

import h5py
import numpy as np
import pytest

import torchhdf5 as h5
from files import filters


def read_all(source):
    """Reads whatever is there. Other exceptions than these are faults of the library."""
    expected = (OSError, ValueError, TypeError, NotImplementedError, MemoryError, KeyError, IndexError)
    try:
        objects = [("/", file := h5.File(source, "numpy", other_files="never", while_written=True)), *file.walk()]
    except expected:
        return 0
    count = 0
    for _, thing in objects:
        try:
            thing.attrs.items()
        except expected:
            pass
        if isinstance(thing, h5.Dataset):
            try:
                if thing.nbytes < 1 << 24:
                    thing[...]
                    count += 1
                elif thing.ndim:
                    thing[0]
            except expected:
                pass
    return count


@pytest.fixture(scope="module")
def memory():
    """No test may take more than this in addition to what is there now."""
    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    yield
    assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before < 1 << 20


def small(path, version):
    data = np.cumsum(np.random.default_rng(0).integers(-3, 4, 600)).astype("<i4").reshape(30, 20)
    with h5py.File(path, "w", libver=version) as file:
        for name, options in filters():
            if "blosc_" not in name or name == "blosc_zstd_2":
                file.create_dataset(name, data=data, chunks=(8, 9), maxshape=(None, 20), **dict(options))
        file["texts"] = ["a", "bcd", "ef"] * 5
        file["texts"].attrs["unit"] = "m"
        file["table"] = np.zeros(9, [("x", "f4"), ("y", [("z", "S3"), ("w", "u2", (2,))])])
        lists = file.create_dataset("lists", (4,), h5py.vlen_dtype("i2"))
        lists[0], lists[2] = [1, 2, 3], [4]
        file["group/reference"] = file["table"].ref
        for i in range(12):
            file.attrs[f"attribute {i}"] = np.arange(i)
        layout = h5py.VirtualLayout((2, 30, 20), "i4")
        layout[0] = h5py.VirtualSource(file["lzf"])
        layout[1] = h5py.VirtualSource(file["gzip"])
        file.create_virtual_dataset("virtual", layout)
    return path.read_bytes()


@pytest.mark.parametrize("version", ["earliest", "latest"])
def test_changed_bytes(tmp_path, version, memory):
    data = small(tmp_path / "file.h5", version)
    path = tmp_path / "damaged.h5"
    dice = random.Random(0)
    whole = 0
    for _ in range(400):
        damaged = bytearray(data)
        for _ in range(dice.choice([1, 1, 3, 20])):
            at = dice.randrange(len(damaged))
            damaged[at] = dice.choice([0, 1, 0x7F, 0x80, 0xFF, dice.randrange(256)])
        path.write_bytes(damaged)
        whole += read_all(path)
    assert whole


@pytest.mark.parametrize("version", ["earliest", "latest"])
def test_missing_bytes(tmp_path, version, memory):
    data = small(tmp_path / "file.h5", version)
    path = tmp_path / "damaged.h5"
    for end in range(0, len(data), len(data) // 50):
        path.write_bytes(data[:end])
        assert read_all(path) == 0
        path.write_bytes(data[:end] + bytes(len(data) - end))
        read_all(path)


def test_files_of_the_hdf_group(memory):
    folder = os.environ.get("TORCHHDF5_HDF_GROUP")
    if not folder:
        pytest.skip("TORCHHDF5_HDF_GROUP names no folder")
    files = list(Path(folder).rglob("*.h5"))
    assert sum(read_all(path) for path in files) > 1000
