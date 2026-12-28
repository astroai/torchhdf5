"""What few programs use directly, and libraries such as h5netcdf, AnnData and hdf5plugin do."""

import platform
import subprocess
import sys

import h5py
import numpy as np
import pytest

import torchhdf5
import torchhdf5.h5py as ours_h5py

BOTH = (h5py, ours_h5py)


def scaled(dice):
    """An array for the filter "scaleoffset", and what to ask for."""
    dtype = np.dtype(str(dice.choice(["i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8", ">i4", ">f8"])))
    shape = tuple(int(length) for length in dice.integers(1, 30, dice.integers(1, 3)))
    if dtype.kind == "f":
        array = dice.normal(0, 10.0 ** dice.integers(-3, 6), shape) + 10.0 ** dice.integers(-2, 5)
        return array.astype(dtype), int(dice.integers(0, 6))
    info = np.iinfo(dtype)
    bits = int(dice.integers(1, info.bits + 1))
    numbers = dice.integers(0, 2**bits - 1, shape, "u8", endpoint=True).astype(object) + info.min
    return np.array(numbers.tolist(), dtype).reshape(shape), int(dice.choice([0, 0, info.bits // 2]))


@pytest.mark.parametrize("seed", range(60))
def test_scaleoffset(tmp_path, seed):
    dice = np.random.default_rng(seed)
    array, scale = scaled(dice)
    options = {"chunks": tuple(int(dice.integers(1, length + 1)) for length in array.shape), "scaleoffset": scale}
    if dice.random() < 0.5:
        options["fillvalue"] = array.flat[dice.integers(array.size)]
    if dice.random() < 0.3:
        options["compression"] = "gzip"
    theirs, ours = tmp_path / "theirs.h5", tmp_path / "ours.h5"
    with h5py.File(theirs, "w") as file:
        file.create_dataset("x", data=array, **options)
    with torchhdf5.File(ours, "w", "numpy") as file:
        file.create_dataset("x", data=array, dtype=array.dtype, **options)
    with h5py.File(theirs) as right, h5py.File(ours) as file:
        about, wanted = file["x"].id.get_create_plist(), right["x"].id.get_create_plist()
        assert about.get_filter(0) == wanted.get_filter(0)
        found = file["x"][()]
        if array.dtype.kind != "f":
            # No whole number gets lost, not even where h5py gets fewer bits than it needs.
            assert np.array_equal(found, array)
        elif platform.machine() in ("x86_64", "AMD64"):
            assert np.array_equal(found, right["x"][()])
        else:
            # On ARM, h5py multiplies and adds in one step, so its last digit can be another one.
            assert (abs(found - right["x"][()]) <= np.maximum(np.spacing(abs(array)), 10.0**-scale)).all()
        with torchhdf5.File(ours, library="numpy") as again:
            assert np.array_equal(again["x"][()], file["x"][()])


def test_numbers_that_have_no_scale(tmp_path):
    array = np.array([1.5, np.nan, 3, np.inf, 5, 6.25])
    with torchhdf5.File(tmp_path / "file.h5", "w", "numpy") as file:
        file.create_dataset("x", data=array, chunks=(2,), scaleoffset=2)
        assert np.array_equal(file["x"][()], array, equal_nan=True)
        with pytest.raises(ValueError, match="scaleoffset"):
            file.create_dataset("y", data=array, scaleoffset=True)


def test_types_with_names(tmp_path):
    """netCDF needs that datasets and attributes share a type that has a name."""

    def program(h5, path):
        def names():
            with h5py.File(path) as file:
                counts = {name: h5py.h5o.get_info(file[name].id).rc for name in ("number", "row") if name in file}
                datasets = [name for name in file if isinstance(file[name], h5py.Dataset)]
                kinds = {name: file[name].id.get_type().committed() for name in datasets}
                values = [file[name][()].tolist() for name in datasets]
                return counts, kinds, values, {name: np.asarray(value).tolist() for name, value in file.attrs.items()}

        with h5.File(path, "w") as file:
            file["number"], file["row"] = np.dtype("f4"), np.dtype([("a", "i4"), ("b", "f8")])
            file.create_dataset("x", (4,), file["number"])
            file.create_dataset("y", data=np.zeros(3, file["row"].dtype), dtype=file["row"])
            file.create_dataset("z", (4,), file["number"], chunks=(2,), compression="gzip")
            file.attrs.create("a", 1.5, dtype=file["number"])
            file["x"].attrs.create("b", [1.5, 2], dtype=file["number"])
        yield names()
        steps = [
            lambda file: file.__delitem__("z"),
            lambda file: file.attrs.__setitem__("a", 3),
            lambda file: file["x"].attrs.__delitem__("b"),
            lambda file: file.__delitem__("number"),
            lambda file: (file.__delitem__("y"), file["x"].__setitem__(slice(1, None), 5)),
        ]
        for step in steps:
            with h5.File(path, "a") as file:
                step(file)
            yield names()

    right, ours = (list(program(h5, tmp_path / f"{h5.__name__}.h5")) for h5 in BOTH)
    assert ours == right


def test_when_the_fill_value_is_written(tmp_path):
    path = tmp_path / "file.h5"
    times = {"never": h5py.h5d.FILL_TIME_NEVER, "alloc": h5py.h5d.FILL_TIME_ALLOC, "ifset": h5py.h5d.FILL_TIME_IFSET}
    with h5py.File(path, "w") as file:
        for name, time in times.items():
            file.create_dataset(f"chunks {name}", (20,), "f4", chunks=(5,), fillvalue=4, fill_time=name)[6] = 1
            about = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            about.set_fill_value(np.array(4, "f4"))
            about.set_fill_time(time)
            half = h5py.h5s.create_simple((20,))
            half.select_hyperslab((0,), (1,), block=(10,))
            about.set_virtual(half, b".", b"chunks alloc", half)
            space = h5py.h5s.create_simple((20,))
            h5py.h5d.create(file.id, f"parts {name}".encode(), h5py.h5t.NATIVE_FLOAT, space, about)
    with h5py.File(path) as right, ours_h5py.File(path) as file, torchhdf5.File(path) as tensors:
        for name in right:
            assert file[name].fillvalue == right[name].fillvalue == 4
            assert file[name][()].tolist() == right[name][()].tolist() == tensors[name][()].tolist()


def test_direct_chunks(tmp_path):
    """Chunks that somebody else has packed, as hdf5plugin's users do."""
    array = np.arange(60, dtype="i4").reshape(6, 10)
    with h5py.File(tmp_path / "theirs.h5", "w") as file:
        theirs = file.create_dataset("x", data=array, chunks=(4, 5), compression="gzip", shuffle=True)
        packed = {place.chunk_offset: theirs.id.read_direct_chunk(place.chunk_offset) for place in chunks_of(theirs)}
    for library in ("numpy", "torch"):
        path = tmp_path / f"{library}.h5"
        with torchhdf5.File(path, "w", library) as file:
            ours = file.create_dataset("x", (6, 10), "i4", chunks=(4, 5), compression="gzip", shuffle=True)
            for offset, (mask, data) in packed.items():
                ours.write_direct_chunk(offset, data, mask)
                assert ours.read_direct_chunk(offset) == (mask, data)
            assert ours[()].tolist() == array.tolist()
            # The second filter did not run on this one.
            plain = np.full((4, 5), 7, "<i4")
            ours.write_direct_chunk((0, 5), shuffled(plain), 0b10)
            changed = array.copy()
            changed[:4, 5:] = 7
            assert ours[()].tolist() == changed.tolist()
            with pytest.raises(ValueError, match="chunk"):
                ours.write_direct_chunk((1, 5), b"")
            with pytest.raises(ValueError, match="chunk"):
                ours.write_direct_chunk((60, 5), b"")
        with h5py.File(path) as file:
            assert file["x"][()].tolist() == changed.tolist()


def chunks_of(dataset):
    return [dataset.id.get_chunk_info(number) for number in range(dataset.id.get_num_chunks())]


def shuffled(array):
    return np.frombuffer(array.tobytes(), "u1").reshape(-1, array.itemsize).T.tobytes()


@pytest.mark.parametrize("ordered", [False, True])
def test_long_attributes(tmp_path, ordered):
    """More than 64 KB, of which AnnData has some. They are in a heap, and then all others are there too."""
    long, words = np.arange(30_000.0), [f"column {i}" for i in range(9000)]
    path = tmp_path / "file.h5"
    known = {}

    def check():
        for h5 in BOTH:
            with h5.File(path) as file:
                assert list(file["x"].attrs) == (list(known) if ordered else sorted(known))
                for name, value in known.items():
                    assert np.array_equal(file["x"].attrs[name], value)

    def change(h5, **new):
        with h5.File(path, "a", libver="latest") as file:
            for name, value in new.items():
                if value is None:
                    del file["x"].attrs[name]
                    del known[name]
                else:
                    file["x"].attrs[name] = value
                    # In h5py's files, an attribute that changes becomes the last one.
                    if h5 is h5py:
                        known.pop(name, None)
                    known[name] = value
        check()

    with ours_h5py.File(path, "w") as file:
        file.create_dataset("x", data=1, track_order=ordered)
    change(ours_h5py, b=1, a=2)
    change(ours_h5py, long=long, words=words, short=3)
    change(h5py, other=4, **{f"n{i}": i for i in range(40)})
    change(ours_h5py, long=long[::-1], b=None, n7=None, after=5)
    change(h5py, long=None, more=long)
    change(ours_h5py, words=None, more=None, last=6)
    assert path.stat().st_size < 1_500_000


def test_long_attributes_at_once(tmp_path):
    attributes = {"b": [1.5, 2.5], "long": np.arange(20_000), "a": "text"}
    with torchhdf5.Writer(tmp_path / "file.h5") as file:
        file["x"] = np.ones(3)
        file.set_attrs("x", attributes)
        file.set_attrs("/", attributes)
    for h5 in (*BOTH, torchhdf5):
        with h5.File(tmp_path / "file.h5") as file:
            for place in (file, file["x"]):
                assert list(place.attrs) == list(attributes)
                assert np.array_equal(place.attrs["long"], attributes["long"]) and place.attrs["a"] == "text"


@pytest.mark.parametrize("mode", ["a", "r+", "w"])
def test_empty_files(tmp_path, mode):
    """A file without a single byte can become an HDF5 file. It stays the same one for all who have it open."""
    for i, h5 in enumerate((*BOTH, torchhdf5)):
        path = tmp_path / str(i)
        with open(path, "w+b") as open_already:
            with pytest.raises(OSError):
                h5.File(path, "r")
            with h5.File(path, mode) as file:
                file["x"] = [1, 2, 3]
            assert open_already.read(4) == b"\x89HDF"
            with h5py.File(path) as file:
                assert file["x"][()].tolist() == [1, 2, 3]


def test_a_virtual_dataset_of_low_level_functions(tmp_path):
    """As pyfive, h5netcdf and older programs make them."""

    def program(h5, path):
        with h5.File(path, "w") as file:
            file["a"], file["b"] = np.arange(4), np.arange(4) * 10
            about = h5.h5p.create(h5.h5p.DATASET_CREATE)
            about.set_fill_value(np.array(-1))
            for row, name in enumerate((b"a", b"b")):
                space, part = h5.h5s.create_simple((3, 5)), h5.h5s.create_simple((4,))
                space.select_hyperslab((row, 0), (1, 1), block=(1, 4))
                about.set_virtual(space, b".", name, part)
            h5.h5d.create(file.id, b"all", h5.h5t.NATIVE_INT64, h5.h5s.create_simple((3, 5)), about)
        with h5py.File(path) as file:
            return file["all"][()].tolist(), [tuple(source)[1:3] for source in file["all"].virtual_sources()]

    right, ours = (program(h5, tmp_path / f"{h5.__name__}.h5") for h5 in BOTH)
    assert ours == right and right[0][1] == [0, 10, 20, 30, -1]


def test_types_of_numpy(tmp_path):
    """Only a logical type knows what h5py notes in a dtype."""
    for h5 in BOTH:
        colour = h5.enum_dtype({"RED": 0, "BLUE": 4}, basetype="u1")
        classes = [
            [h5.h5t.py_create(dtype, logical=logical).get_class() for logical in (False, True)]
            for dtype in (colour, h5.string_dtype(), h5.vlen_dtype("i4"), h5.ref_dtype, "f4", "?")
        ]
        assert classes == [[0, 8], [5, 3], [5, 9], [5, 7], [1, 1], [8, 8]]


INSTALL = """
import torchhdf5.h5py
torchhdf5.h5py.install()
import h5py, importlib, sys
from h5py._hl.dataset import Dataset
from h5py import h5t, _objects
import h5py.h5d as low
assert h5py.__spec__.name == h5py.__name__ == "h5py" and importlib.import_module("h5py.h5s") is h5py.h5s
assert h5py.File.__module__ == "h5py._hl.files" and low is h5py.h5d
torchhdf5.h5py.install()
assert all("torchhdf5" in str(getattr(sys.modules[name], "__file__", "torchhdf5")) for name in ("h5py", "h5py.h5t"))
with h5py.File(sys.argv[1], "w") as file:
    file["x"] = [1, 2]
import torch, torchhdf5
assert isinstance(torchhdf5.File(sys.argv[1])["x"][:], torch.Tensor)
"""


def test_in_the_place_of_h5py(tmp_path):
    subprocess.run([sys.executable, "-c", INSTALL, tmp_path / "file.h5"], check=True)
    with pytest.raises(RuntimeError, match="imported already"):
        ours_h5py.install()
