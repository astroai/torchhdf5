"""Damaged files give an error or some answer. They never stop the program, and never take much memory.

The fuzzer in fuzz/ goes further: `cargo +nightly fuzz run file`.
"""

import os
import random
from pathlib import Path

import h5py
import numpy as np
import pytest

import torchhdf5 as h5
from files import filters
from systems import most_memory


def read_all(source):
    """Reads whatever is there. Other exceptions than these are faults of the library."""
    expected = (OSError, ValueError, TypeError, NotImplementedError, MemoryError, KeyError, IndexError)
    try:
        objects = [
            ("/", file := h5.File(source, library="numpy", other_files="never", while_written=True)),
            *file.walk(),
        ]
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
    before = most_memory()
    yield
    assert most_memory() - before < 1 << 30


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
        file.create_dataset("raw", (30, 20), "i4", external=[("a.raw", 5, 99), ("b.raw", 0, h5py.h5f.UNLIMITED)])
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


def change(path, old, new, times=1):
    data = path.read_bytes()
    assert data.count(old) == times and len(old) == len(new)
    path.write_bytes(data.replace(old, new))


def test_numbers_that_cannot_be(tmp_path):
    """What h5py refuses must not become other numbers."""
    path = tmp_path / "file.h5"
    with h5py.File(path, "w") as file:
        file["x"] = np.arange(5.0)
    assert h5.File(path)["x"][1] == 1
    # Where the exponent begins, how long it is, and the same for the mantissa. Then the first two overlap.
    change(path, bytes([52, 11, 0, 52]), bytes([50, 11, 0, 52]))
    with pytest.raises(OSError, match="same bits"):
        h5.File(path)["x"]


def test_members_in_the_same_place(tmp_path):
    path = tmp_path / "file.h5"
    with h5py.File(path, "w") as file:
        file["x"] = np.zeros(3, [("first", "f8"), ("second", "f8")])
    change(path, b"second\0\0\x08\0\0\0", b"second\0\0\x04\0\0\0")
    with pytest.raises(OSError, match="same bytes"):
        h5.File(path)["x"]


def test_numbers_of_many_bytes(tmp_path):
    path = tmp_path / "file.h5"
    with h5py.File(path, "w") as file:
        file.create_dataset("x", (2,), "f8")
    # The class, three bytes of flags, and the size.
    change(path, b"\x11\x20\x3f\x00\x08\x00", b"\x11\x20\x3f\x00\x08\x80")
    for dtype in (None, "float64"):
        with pytest.raises(NotImplementedError, match="32776 bytes"):
            h5.File(path)["x"].read(dtype=dtype)


def test_places_of_chunks_that_cannot_be(tmp_path):
    path = tmp_path / "file.h5"
    with h5py.File(path, "w") as file:
        file.create_dataset("x", data=np.arange(300, dtype="u2"), chunks=(77,))
    assert h5.File(path)["x"][...].sum() == 300 * 299 // 2
    change(path, (154).to_bytes(8, "little") + bytes(8), (155).to_bytes(8, "little") + bytes(8), 2)
    with pytest.raises(OSError, match="impossible place"):
        h5.File(path)["x"][...]


def test_groups_that_are_none(tmp_path):
    path = tmp_path / "file.h5"
    with h5py.File(path, "w") as file:
        file["one"], file["two"] = 1, 2
    data = path.read_bytes()
    for old, new, why in [
        (b"one\0", b"zne\0", "order"),
        (b"one\0", b"\0ne\0", "no name"),
        (b"SNOD\1", b"SNOD\2", "version"),
    ]:
        path.write_bytes(data)
        change(path, old, new)
        with pytest.raises(OSError, match=why):
            list(h5.File(path))
    # A name that is outside of the list of names, or in front of it if nobody looks at the size of a number.
    entry = data.index(b"SNOD") + 8
    for place in 2**64 - 8, 2**64 - 1, 2**63, 1 << 20:
        path.write_bytes(data[:entry] + place.to_bytes(8, "little") + data[entry + 8 :])
        with pytest.raises(OSError, match="a name is not where it should be"):
            list(h5.File(path))
    # The root has the message about its links at the end of its header.
    path.write_bytes(data)
    start = int.from_bytes(data[64:72], "little")
    message = data.index(b"\x11\0\x10\0", start)
    path.write_bytes(data[:message] + bytes(4) + data[message + 4 :])
    with pytest.raises(OSError, match="neither"):
        list(h5.File(path))


def test_texts_with_a_zero(tmp_path):
    """A text ends there, as it does for HDF5."""
    path = tmp_path / "file.h5"
    with h5py.File(path, "w") as file:
        file["texts"] = ["lang", "kurz"]
        file["texts"].attrs["unit"] = "meter"
    change(path, b"lang", b"lan\0")
    change(path, b"meter", b"m\0ter")
    with h5py.File(path) as file:
        expected = file["texts"].asstr()[...].tolist(), file["texts"].attrs["unit"]
    texts = h5.File(path)["texts"]
    assert (texts[...], texts.attrs["unit"]) == expected == (["lan", "kurz"], "m")


def test_two_datasets_with_the_same_chunk(tmp_path):
    path = tmp_path / "file.h5"
    with h5py.File(path, "w") as file:
        a = file.create_dataset("a", data=np.arange(100), chunks=(100,), compression="gzip")
        b = file.create_dataset("b", data=np.arange(50), chunks=(50,), compression="gzip")
        places = [data.id.get_chunk_info(0).byte_offset.to_bytes(8, "little") for data in (a, b)]
    change(path, *places[::-1])
    file = h5.File(path)
    assert file["a"][99] == 99
    with pytest.raises(OSError):
        file["b"][...]


@pytest.mark.parametrize("options", [{}, {"compression": "gzip"}])
def test_one_number_for_more_elements_than_there_can_be(tmp_path, options):
    """HDF5 lets a dataset be that long, and so can a damaged file."""
    path = tmp_path / "file.h5"
    with h5py.File(path, "w") as file:
        file.create_dataset("long", (2**56,), "i4", chunks=(3,), maxshape=(None,), **options)
    size = path.stat().st_size
    with h5.File(path, "r+") as file:
        with pytest.raises(MemoryError, match="chunks"):
            file["long"][:] = 3
        file["long"][5] = 7
    with h5py.File(path) as file:
        assert file["long"][3:7].tolist() == [0, 0, 7, 0]
    assert path.stat().st_size < size + 10_000
