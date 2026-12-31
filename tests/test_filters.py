"""New files with all kinds of filters: those of torchhdf5, those of plugins, and those that somebody writes in Python."""

import os
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
import pytest
import torch

import files
import torchhdf5
import torchhdf5.h5py as ours_h5py

PLUGINS = Path(hdf5plugin.__file__).parent / "plugins"


def described(dataset):
    """What a dataset of h5py says about its filters, without the flags."""
    plist = dataset.id.get_create_plist()
    return [plist.get_filter(i)[0:1] + plist.get_filter(i)[2:] for i in range(plist.get_nfilters())]


def written_by_both(folder, array, **options):
    """Writes an array with h5py and with torchhdf5, and compares what each of them reads."""
    found = []
    for name, library in ("theirs", h5py), ("ours", ours_h5py):
        path = folder / f"{name}.h5"
        with library.File(path, "w") as file:
            file.create_dataset("x", data=array, **options)
        with h5py.File(path) as file:
            theirs, about = file["x"][()], described(file["x"])
            size = file["x"].id.get_storage_size()
        with ours_h5py.File(path) as file:
            assert described(file["x"]) == about
            assert file["x"][()].tobytes() == theirs.tobytes()
        found.append((theirs, about, size))
    (theirs, about, size), (ours, our_about, our_size) = found
    assert about == our_about
    assert theirs.tobytes() == ours.tobytes()
    return theirs, size, our_size


def some_array(dice, axes):
    """Numbers, texts or bytes of a random shape, and a shape for chunks. Some have many repetitions, and some have none."""
    chunk = tuple(int(length) for length in dice.integers(1, [9000, 160, 40, 14][axes - 1], axes))
    shape = tuple(int(length * dice.uniform(0.4, 2.3)) + 1 for length in chunk)
    dtype = np.dtype(str(dice.choice(["<f4", "<f8", "<i2", "u1", "<i8", ">f4", ">i2", "<f2", "S7", "V3"])))
    count = int(np.prod(shape))
    match dice.integers(4):
        case 0:
            array = np.frombuffer(dice.bytes(count * dtype.itemsize), dtype)
        case 1:
            array = np.zeros(count, dtype)
        case 2:
            array = np.frombuffer((np.arange(count * dtype.itemsize) // 9 % 251).astype("u1").tobytes(), dtype)
        case _:
            array = np.frombuffer(dice.integers(0, 3, count * dtype.itemsize).astype("u1").tobytes(), dtype)
    return array.reshape(shape), tuple(map(min, chunk, shape))


def some_filter(dice):
    match dice.integers(6):
        case 0:
            return hdf5plugin.Bitshuffle(nelems=int(dice.choice([0, 8, 64, 1024, 8192])), cname="lz4")
        case 1:
            return hdf5plugin.Bitshuffle(
                nelems=int(dice.choice([0, 8, 1024])), cname="zstd", clevel=int(dice.integers(1, 12))
            )
        case 2:
            return hdf5plugin.Bitshuffle(cname="none")
        case 3:
            codec = str(dice.choice(["blosclz", "lz4", "lz4hc", "snappy", "zlib", "zstd"]))
            return hdf5plugin.Blosc(cname=codec, clevel=int(dice.integers(0, 10)), shuffle=int(dice.integers(0, 3)))
        case 4:
            return hdf5plugin.Zstd(int(dice.integers(-30, 23)))
        case _:
            return hdf5plugin.BZip2(int(dice.integers(1, 10)))


@pytest.mark.parametrize("seed", range(60))
def test_blosc_bitshuffle_bzip2_and_zstd(tmp_path, seed):
    dice = np.random.default_rng(seed)
    array, chunks = some_array(dice, int(dice.integers(1, 4)))
    more = {name: True for name in ("shuffle", "fletcher32") if dice.random() < 0.25}
    back, *_ = written_by_both(tmp_path, array, chunks=chunks, **some_filter(dice), **more)
    assert back.tobytes() == array.tobytes()


@pytest.mark.parametrize("seed", range(40))
def test_blosc2(tmp_path, seed):
    # Its blocks have several axes, and those at the end of a chunk are longer than what is left there.
    dice = np.random.default_rng(seed)
    array, chunks = some_array(dice, int(dice.integers(1, 5)))
    codec = str(dice.choice(["blosclz", "lz4", "lz4hc", "zlib", "zstd"]))
    packed = hdf5plugin.Blosc2(cname=codec, clevel=int(dice.integers(0, 10)), filters=int(dice.integers(0, 4)))
    more = {"fletcher32": True} if dice.random() < 0.25 else {}
    back, *_ = written_by_both(tmp_path, array, chunks=chunks, **packed, **more)
    assert back.tobytes() == array.tobytes()


@pytest.mark.skipif("szip" not in h5py.filters.encode, reason="this h5py cannot write szip")
@pytest.mark.parametrize("seed", range(40))
def test_szip(tmp_path, seed):
    """Both write the same chunks, or torchhdf5 has some bytes less at the end."""
    dice = np.random.default_rng(seed)
    kind = "i1 u1 ? <i2 >i2 <u2 <f2 <i4 >u4 <f4 >f4 <f8 >i8".split()[seed % 13]
    shape = tuple(dice.integers(16, 200, 2).tolist())
    numbers = files.numbers(dice, shape, kind)
    slow = np.cumsum(dice.integers(-2, 3, shape), axis=1).astype(kind)
    rare = np.where(dice.random(shape) < 0.01, numbers, 0).astype(kind)
    chunks = tuple(int(dice.integers(6, length + 1)) for length in shape)
    options = str(dice.choice(["nn", "ec"])), 2 * int(dice.integers(1, 17))
    packed = {"chunks": chunks, "compression": "szip", "compression_opts": options, "dtype": np.dtype(kind)}
    names = tmp_path / "theirs.h5", tmp_path / "ours.h5", tmp_path / "like.h5"
    arrays = {"numbers": numbers, "slow": slow, "rare": rare, "zeros": np.zeros(shape, kind)}
    for library, name in zip((h5py, torchhdf5, ours_h5py), names, strict=True):
        with library.File(name, "w") as file:
            for key, array in arrays.items():
                file.create_dataset(key, data=array, **packed)
    with h5py.File(names[0]) as theirs, h5py.File(names[1]) as ours, h5py.File(names[2]) as like:
        for key, array in arrays.items():
            np.testing.assert_array_equal(ours[key][()], array)
            plans = [file[key].id.get_create_plist().get_filter(0) for file in (theirs, ours, like)]
            assert plans[0] == plans[1] == plans[2]
            for part in theirs[key].iter_chunks():
                place = tuple(axis.start for axis in part)
                chunks = [file[key].id.read_direct_chunk(place) for file in (theirs, ours, like)]
                assert chunks[1] == chunks[2] and chunks[1][0] == 0
                # The HDF5 library leaves szip out where it makes a chunk longer.
                assert chunks[0][0] or 0 <= len(chunks[0][1]) - len(chunks[1][1]) <= 4
    with torchhdf5.File(names[1], library="numpy") as file:
        for key, array in arrays.items():
            np.testing.assert_array_equal(file[key][()], array)


@pytest.mark.parametrize("number", [32022, 32023, 32032])
@pytest.mark.parametrize("before", [(), ("shuffle",), ("fletcher32",)])
def test_rounded_numbers(tmp_path, number, before):
    """Filters that round numbers leave nothing to undo. The HDF5 library does not know them here, so a test packs chunks."""
    array = np.round(np.random.default_rng(1).normal(size=(6, 500)).astype("<f4") * 64) / 64
    path = tmp_path / "x.h5"
    with h5py.File(path, "w") as file:
        for name in "packed", "plain":
            plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            plist.set_chunk((2, 500))
            plist.set_filter(number, h5py.h5z.FLAG_OPTIONAL, (3, 4, 0, 0, 0))
            if name == "packed":
                if "shuffle" in before:
                    plist.set_shuffle()
                plist.set_deflate(5)
                if "fletcher32" in before:
                    plist.set_fletcher32()
            space = h5py.h5s.create_simple(array.shape)
            dataset = h5py.Dataset(h5py.h5d.create(file.id, name.encode(), h5py.h5t.IEEE_F32LE, space, plist))
            with h5py.File(tmp_path / "other.h5", "w") as other:
                options = {name: True for name in before} | {"compression": 5} if name == "packed" else {}
                twin = other.create_dataset(name, data=array, chunks=(2, 500), **options)
                for i in range(0, 6, 2):
                    mask, chunk = twin.id.read_direct_chunk((i, 0))
                    assert mask == 0
                    dataset.id.write_direct_chunk((i, 0), chunk)
    with torchhdf5.File(path) as file:
        for name in "packed", "plain":
            assert file[name][()].numpy().tobytes() == array.tobytes()
            assert file[name][3, 7:90].numpy().tobytes() == array[3, 7:90].tobytes()
        assert file["packed"].compression == "gzip" and file["plain"].compression is None
    # Nothing rounds what is new, and the chunk says so.
    with torchhdf5.File(path, "r+") as file:
        file["packed"][2, 7] = np.pi
    array[2, 7] = np.pi
    with torchhdf5.File(path) as file, h5py.File(path) as theirs:
        assert file["packed"][()].numpy().tobytes() == array.tobytes()
        chunks = theirs["packed"].id
        assert [chunks.get_chunk_info(i).filter_mask for i in range(3)] == [0, 1, 0]


def test_wrong_options_of_szip(tmp_path):
    with torchhdf5.File(tmp_path / "x.h5", "w") as file, ours_h5py.File(tmp_path / "y.h5", "w") as like:
        for options in ("nn", 0), ("nn", 7), ("ec", 34), ("no", 8), ("nn", 8, 1), 5, "nn":
            with pytest.raises((ValueError, TypeError)):
                file.create_dataset("x", data=np.zeros(1000), compression="szip", compression_opts=options)
            with pytest.raises((ValueError, TypeError)):
                like.create_dataset("x", data=np.zeros(1000), compression="szip", compression_opts=options)
        with pytest.raises(ValueError, match="less than a block"):
            file.create_dataset("x", data=np.zeros((10, 3)), chunks=(2, 3), compression="szip")
        with pytest.raises(ValueError, match="only packs numbers"):
            file.create_dataset("x", data=["a", "b"], compression="szip")
        assert not file.keys() and not like.keys()


def test_szip_and_numbers_of_three_bytes(tmp_path):
    """The library reads them as if they had four. What is left at the end of a chunk then is no number."""
    kind = h5py.h5t.STD_U32LE.copy()
    kind.set_precision(24)
    kind.set_size(3)
    with h5py.File(tmp_path / "x.h5", "w") as file:
        for count in 100, 101:
            plan = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            plan.set_chunk((count,))
            # Not every h5py has szip. The options say that differences were packed, and that bits come highest first.
            plan.set_filter(h5py.h5z.FILTER_SZIP, h5py.h5z.FLAG_OPTIONAL, (169, 8, 24, count))
            space = h5py.h5s.create_simple((count,))
            dataset = h5py.h5d.create(file.id, str(count).encode(), kind, space, plan)
            # In front of a chunk is how many bytes come out of it.
            dataset.write_direct_chunk((0,), struct.pack("<I", 3 * count) + b"\xff" * 300)
    with torchhdf5.File(tmp_path / "x.h5") as file:
        assert len(file["100"][()]) == 100
        with pytest.raises(OSError, match="a part of a number"):
            file["101"][()]


@pytest.mark.parametrize("dtype", ["f4", "f8", "i4"])
@pytest.mark.parametrize(
    "packed",
    [
        hdf5plugin.Zfp(rate=9),
        hdf5plugin.Zfp(accuracy=0.01),
        hdf5plugin.Zfp(reversible=True),
        hdf5plugin.SZ(absolute=0.01),
        hdf5plugin.SZ3(absolute=0.01),
        hdf5plugin.Sperr(rate=10),
    ],
    ids=["zfp rate", "zfp accuracy", "zfp exact", "sz", "sz3", "sperr"],
)
def test_plugins(tmp_path, packed, dtype):
    x, y = np.ogrid[:60, :90]
    array = (np.sin(x / 9) * np.cos(y / 7) * 1000).astype(dtype)
    if packed.filter_id == hdf5plugin.SPERR_ID and dtype == "i4":
        # It would take whole numbers for floats, and make other numbers of them. The process with h5py can even crash.
        with ours_h5py.File(tmp_path / "x.h5", "w") as file:
            with pytest.raises(ValueError, match="cannot work with chunks of this type"):
                file.create_dataset("x", data=array, chunks=(30, 45), **packed)
        return
    _, size, our_size = written_by_both(tmp_path, array, chunks=(30, 45), **packed)
    assert size == our_size < array.nbytes


@pytest.mark.parametrize("name", ["blosc", "blosc-zstd", "blosc-zlib", "blosc-snappy", "blosc-blosclz", "bzip2"])
def test_names(tmp_path, name):
    tensor = torch.arange(50_000).reshape(100, 500)
    for level in None, 2:
        torchhdf5.save(tmp_path / "x.h5", {"x": tensor}, compression=name, level=level, replace=True)
        with h5py.File(tmp_path / "x.h5") as file:
            assert (file["x"][()] == tensor.numpy()).all()
            assert file["x"].id.get_storage_size() < tensor.nbytes / 2
    with pytest.raises(ValueError, match="level"):
        torchhdf5.save(tmp_path / "x.h5", {"x": tensor}, compression=name, level=99, replace=True)


def test_wrong_options(tmp_path):
    with torchhdf5.File(tmp_path / "x.h5", "w") as file:
        for number, options in (
            (32001, (0, 0, 0, 0, 5, 7)),
            (32001, (0, 0, 0, 0, 5, 1, 9)),
            (32008, (7,)),
            (32008, (0, 9)),
            (307, (0,)),
        ):
            with pytest.raises(ValueError):
                file.create_dataset("x", data=np.zeros(1000), compression=number, compression_opts=options)
        assert file.keys() == []


# --- Filters in Python ---


@pytest.fixture
def number():
    """A number that no filter has. Whatever a test registers for it is gone afterwards."""
    yield 300
    torchhdf5.forget_filter(300)


def test_own_filter(tmp_path, number):
    calls = []

    def prepare(options, dtype, chunks):
        calls.append((options, dtype, chunks))
        return [*options, len(chunks), -1]

    def decode(data, options, size):
        assert type(data) is bytes and options == (5, 2, 2**32 - 1) and size == 4 * 7 * 10
        return zlib.decompress(data)

    def encode(data, options):
        assert type(data) is bytes and options[0] == 5
        return zlib.compress(data, options[0])

    array = np.arange(20 * 30, dtype="<f4").reshape(20, 30)
    path = tmp_path / "x.h5"
    torchhdf5.register_filter(number, decode, encode, prepare=prepare, name="mine")
    with torchhdf5.File(path, "w", library="numpy") as file:
        file.create_dataset("x", data=array, chunks=(7, 10), compression=number, compression_opts=5)
        file.create_dataset("y", data=array, chunks=(7, 10), compression="mine", compression_opts=5)
        assert calls == [((5,), "<f4", (7, 10))] * 2
        assert (file["x"][:] == array).all()
        file["x"][3:5] = -1
    array[3:5] = -1
    with torchhdf5.File(path, library="numpy") as file:
        assert (file["x"][:] == array).all()
        assert (file["x"][2:9, 4] == array[2:9, 4]).all()
    with h5py.File(path) as file:
        assert described(file["x"]) == described(file["y"]) == [(number, (5, 2, 2**32 - 1), b"mine")]
        with pytest.raises(OSError):
            file["x"][()]
    assert torchhdf5.forget_filter(number)
    assert not torchhdf5.forget_filter(number)
    with (
        torchhdf5.File(path, library="numpy") as file,
        pytest.raises(NotImplementedError, match="mine.*register_filter"),
    ):
        file["x"][:]


def test_own_filter_that_fails(tmp_path, number):
    array = np.arange(1000)

    def fails(*_):
        raise KeyError("what I looked for")

    with pytest.raises(TypeError):
        torchhdf5.register_filter(number)
    torchhdf5.register_filter(number, None, fails)
    with torchhdf5.File(tmp_path / "x.h5", "w") as file:
        with pytest.raises(OSError, match=r"filter 300.*what I looked for"):
            file.create_dataset("x", data=array, compression=number)
    # A filter that cannot make a chunk smaller leaves it as it is.
    torchhdf5.register_filter(number, fails, lambda data, options: None)
    torchhdf5.save(tmp_path / "x.h5", {"x": array}, compression=number, replace=True)
    assert (torchhdf5.load(tmp_path / "x.h5")["x"].numpy() == array).all()
    torchhdf5.register_filter(number, fails, lambda data, options: data[:-1])
    torchhdf5.save(tmp_path / "x.h5", {"x": array}, compression=number, replace=True)
    with pytest.raises(OSError, match="what I looked for"):
        torchhdf5.load(tmp_path / "x.h5")
    for answer in b"", b"short", bytes(9000), None, 5:
        torchhdf5.register_filter(number, lambda data, options, size, answer=answer: answer, None)
        with pytest.raises(OSError):
            torchhdf5.load(tmp_path / "x.h5")
    with pytest.raises(NotImplementedError):
        torchhdf5.save(tmp_path / "y.h5", {"x": array}, compression=number)
    for wrong in lambda *_: ["one"], lambda *_: 7, lambda *_: [2**32], fails:
        torchhdf5.register_filter(number, None, lambda data, options: data, prepare=wrong)
        with pytest.raises(ValueError, match="filter 300"):
            torchhdf5.save(tmp_path / "y.h5", {"x": array}, compression=number)


def test_own_filter_on_many_threads(tmp_path, number):
    array = np.random.default_rng(0).integers(0, 9, (400, 5000))
    torchhdf5.register_filter(number, lambda data, *_: zlib.decompress(data), lambda data, _: zlib.compress(data, 1))
    with torchhdf5.File(tmp_path / "x.h5", "w", threads=4) as file:
        file.create_dataset("x", data=array, chunks=(3, 700), compression=number, shuffle=True, fletcher32=True)
    with torchhdf5.File(tmp_path / "x.h5", library="numpy", threads=4) as file:
        assert (file["x"][:] == array).all()


def test_own_filter_does_not_take_the_place_of_others(tmp_path):
    def fails(*_):
        raise AssertionError("torchhdf5 has this one")

    array = np.arange(10_000)
    torchhdf5.register_filter(32001, fails, fails)
    try:
        torchhdf5.save(tmp_path / "x.h5", {"x": array}, compression="blosc")
        assert (torchhdf5.load(tmp_path / "x.h5")["x"].numpy() == array).all()
    finally:
        torchhdf5.forget_filter(32001)


# --- Finding plugins ---


def run(code, path, **variables):
    """The last line that a new process prints, or the last one of its error."""
    code = f"import sys\nimport torchhdf5\npath = {str(path)!r}\n{code}"
    done = subprocess.run([sys.executable, "-c", code], env={**os.environ, **variables}, capture_output=True, text=True)
    # Some plugins say something too, and that can come at the very end.
    said = [line for line in done.stdout.splitlines() if line.strip() and not line.startswith("sz3.config")]
    return (said or done.stderr.strip().splitlines())[-1]


READ = "print(torchhdf5.load(path)['x'].sum().item(), 'numpy' in sys.modules, 'h5py' in sys.modules)"


def test_plugins_are_found(tmp_path):
    path = tmp_path / "x.h5"
    with h5py.File(path, "w") as file:
        file.create_dataset("x", data=np.ones((50, 50), "f4"), **hdf5plugin.SZ3(absolute=0.01))
    assert "import hdf5plugin" in run(READ, path)
    assert run("import hdf5plugin\n" + READ, path) == "2500.0 True True"
    # Reading needs neither NumPy nor h5py.
    (plugin,) = PLUGINS.glob("libh5sz3.*")
    numpy = run("import torch\nprint('numpy' in sys.modules)", path)
    assert run(f"torchhdf5.load_filters({str(plugin)!r})\n{READ}", path) == f"2500.0 {numpy} False"
    assert run(READ, path, HDF5_PLUGIN_PATH=str(PLUGINS)) == f"2500.0 {numpy} False"
    assert "import hdf5plugin" in run(READ, path, HDF5_PLUGIN_PATH=str(PLUGINS), HDF5_PLUGIN_PRELOAD="::")
    # New datasets need the HDF5 library, and h5py has one. It is not imported either.
    write = "torchhdf5.save(path, {'x': torchhdf5.load(path)['x']}, compression=32024, chunks=True, replace=True)\n"
    assert run(write + READ, path, HDF5_PLUGIN_PATH=str(PLUGINS)) == f"2500.0 {numpy} False"


def test_load_filters(tmp_path):
    (tmp_path / "libnothing.so").write_bytes(b"no library")
    (tmp_path / "text.txt").write_bytes(b"no library")
    assert torchhdf5.load_filters(tmp_path) == {}
    with pytest.raises(OSError):
        torchhdf5.load_filters(tmp_path / "libnothing.so")
    code = f"print(len(torchhdf5.load_filters({str(PLUGINS)!r})), torchhdf5.forget_filter(32024))"
    assert run(code, "") == f"{len(list(PLUGINS.iterdir()))} True"
    with pytest.raises(ValueError, match="no filter"):
        torchhdf5.load_filters(torchhdf5._native.__file__)


def test_a_filter_that_no_chunk_uses(tmp_path):
    """What nobody has done with these bytes needs no undoing. PyTables has such files."""
    path = tmp_path / "x.h5"
    made = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    made.set_chunk((4,))
    made.set_filter(32768, h5py.h5z.FLAG_OPTIONAL, tuple(range(40)))
    with h5py.File(path, "w") as file:
        x = h5py.h5d.create(file.id, b"x", h5py.h5t.NATIVE_INT32, h5py.h5s.create_simple((12,)), made)
        x.write_direct_chunk((0,), np.arange(4, dtype="i4").tobytes(), 1)
        x.write_direct_chunk((4,), np.arange(4, 8, dtype="i4").tobytes(), 0)
    with torchhdf5.File(path) as file:
        assert file["x"][:4].tolist() == [0, 1, 2, 3] and file["x"][8:].tolist() == [0] * 4
        for part in slice(4, 8), slice(3, 5), slice(None):
            with pytest.raises(NotImplementedError, match="number 32768"):
                file["x"][part]


def test_functions_of_h5py():
    h5z = ours_h5py.h5z
    assert Path(h5z.__file__) == Path(h5py.h5z.__file__)
    # That of Windows has no szip, which is number 4. Here, it is always there.
    for number in 0, 1, 2, *([4] if "szip" in h5py.filters.decode else []), 299, 307, 32001, 32013, 32024:
        assert h5z.filter_avail(number) == h5py.h5z.filter_avail(number), number
    assert h5z.get_filter_info(307) == h5z.get_filter_info(32013) == 3
    assert h5z.get_filter_info(5) == h5z.FILTER_CONFIG_DECODE_ENABLED
    for library in h5z, h5py.h5z:
        with pytest.raises(RuntimeError):
            library.get_filter_info(299)
        with pytest.raises(RuntimeError):
            library.unregister_filter(299)
