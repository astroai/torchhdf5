"""What comes back: tensors of each library, their types, and everything else that a program wants from them."""

import io
import multiprocessing
import os
import pickle
import subprocess
import sys
import threading
import time
from array import array

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

import torchhdf5 as h5
from files import write
from systems import STARTS


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    path = tmp_path_factory.mktemp("tensors") / "file.h5"
    with h5py.File(path, "w") as file:
        dice = np.random.default_rng(0)
        file.create_dataset(
            "images", data=dice.integers(0, 255, (100, 28, 30), "u1"), chunks=(8, 28, 30), compression="lzf"
        )
        file.create_dataset("cube", data=dice.normal(size=(40, 50, 60)).astype(">f4"), chunks=(7, 9, 11), shuffle=True)
        file["flat"] = dice.normal(size=(300, 7))
        file["labels"] = np.arange(100) % 10
        file["names"] = [f"name {i}" for i in range(100)]
        file["scalar"] = 2.5
        table = np.zeros(50, [("x", "f4"), ("inner", [("a", "i4"), ("b", "u1", (3,))]), ("name", "S4")])
        table["x"], table["inner"]["a"], table["name"] = np.arange(50), -np.arange(50), [b"%d" % i for i in range(50)]
        file["table"] = table
        pairs = np.zeros((20, 3), [("r", "i4"), ("i", "i4")])
        pairs["r"], pairs["i"] = dice.integers(-99, 99, (20, 3)), dice.integers(-99, 99, (20, 3))
        file["pairs"] = pairs
        lists = file.create_dataset("lists", (10,), h5py.vlen_dtype("f4"))
        for i in range(10):
            lists[i] = np.arange(i % 4)
        colors = h5py.enum_dtype({"RED": 0, "BLUE": 42}, "i1")
        file.create_dataset("colors", data=np.array([0, 42, 0]), dtype=colors)
        file["group"] = h5py.SoftLink("/")
        file.attrs["unit"] = "m"
    return path


def same(tensor, array):
    if isinstance(tensor, torch.Tensor):
        tensor = (
            tensor.view(torch.uint8).numpy().view(array.dtype) if tensor.dtype == torch.bfloat16 else tensor.numpy()
        )
    tensor = np.asarray(tensor)
    assert (tensor.shape, tensor.dtype) == (array.shape, array.dtype.newbyteorder("="))
    np.testing.assert_array_equal(tensor, array)


def plain(thing):
    if isinstance(thing, dict):
        return {name: plain(part) for name, part in thing.items()}
    if isinstance(thing, torch.Tensor):
        return thing.tolist()
    return thing if isinstance(thing, str) else [*map(plain, thing)]


@pytest.mark.parametrize("library", ["torch", "jax"])
def test_types(tmp_path, library):
    path = write(tmp_path / "file.h5", "types", "latest")
    with h5py.File(path) as truth, h5.File(path, library=library) as file:
        for name, dataset in file["chunked"].items():
            wanted = truth["chunked"][name][...]
            narrow = {"int64": "int32", "uint64": "uint32", "float64": "float32", "complex128": "complex64"}
            if library == "jax" and wanted.dtype.name in narrow:
                # JAX has no 64 bits unless it was told so. Numbers never lose some of them in silence.
                with pytest.raises((TypeError, ValueError), match="64"):
                    dataset[...]
                with jax.enable_x64(True):
                    same(dataset[...], wanted)
                if wanted.dtype.kind == "f":
                    same(dataset.read(dtype="float32"), wanted.astype("f4"))
                continue
            tensor = dataset[...]
            assert isinstance(tensor, torch.Tensor if library == "torch" else jax.Array)
            assert tensor.dtype == dataset.dtype
            same(tensor, wanted)


def test_shapes(path):
    file = h5.File(path)
    assert file["scalar"][()].shape == () and file["scalar"][()].item() == 2.5
    cube, truth = file["cube"], h5py.File(path)["cube"][...]
    assert (cube.shape, cube.ndim, cube.size, cube.nbytes, cube.chunks, len(cube)) == (
        (40, 50, 60),
        3,
        120_000,
        480_000,
        (7, 9, 11),
        40,
    )
    for key in [
        3,
        -1,
        (2, 3, 4),
        (..., 5),
        (slice(3, 30, 4), ..., 2),
        slice(10, 2),
        (1, slice(None, None, 7)),
        ...,
        (),
    ]:
        same(cube[key], truth[key])
    mask = np.arange(50) % 3 == 0
    for rows in ([5, 2, 2, 39], (np.array([1, 3])), torch.tensor([-1, 0], dtype=torch.int16), range(0, 9, 3), [], [7]):
        same(cube[rows, 4:8], truth[np.asarray(rows, dtype=int), 4:8])
    for choice in (mask, torch.from_numpy(mask), mask.tolist(), jnp.asarray(mask)):
        same(cube[:, choice, 0], truth[:, mask, 0])


def gzip_file(path, steps, data, chunk):
    """Writes chunks with these filters in this order. Some chunks are missing, and one was written without filters."""
    properties = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    properties.set_chunk(chunk)
    for step in steps:
        {"shuffle": properties.set_shuffle, "sum": properties.set_fletcher32}.get(
            step, lambda: properties.set_deflate(4)
        )()
    with h5py.File(path, "w") as file:
        space = h5py.h5s.create_simple(data.shape)
        dataset = h5py.Dataset(h5py.h5d.create(file.id, b"x", h5py.h5t.py_create(data.dtype), space, properties))
        dataset[: chunk[0] * 9] = data[: chunk[0] * 9]
        dataset[chunk[0] * 10 :] = data[chunk[0] * 10 :]
        plain = data[chunk[0] : 2 * chunk[0], : chunk[1]]
        dataset.id.write_direct_chunk((chunk[0], 0), plain.tobytes(), filter_mask=(1 << len(steps)) - 1)
    data[chunk[0] * 9 : chunk[0] * 10] = 0


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize("steps", ["gzip", "shuffle gzip", "shuffle gzip sum", "sum gzip", "shuffle sum gzip sum"])
def test_many_chunks_with_gzip(tmp_path, steps, threads):
    """Each thread unpacks several of them at the same time."""
    data = np.random.default_rng(0).normal(size=(330, 150)).cumsum(0).round(2)
    gzip_file(tmp_path / "x.h5", steps.split(), data, (16, 25))
    dataset = h5.File(tmp_path / "x.h5")["x"]
    rows = np.random.default_rng(1).integers(0, 330, 100)
    for _ in range(2):
        same(dataset.read(threads=threads), data)
        same(dataset.read((slice(5, 320, 3), slice(7, None)), threads=threads), data[5:320:3, 7:])
        same(dataset.read(rows, threads=threads), data[rows])
    # All of a chunk is next to each other in the tensor.
    gzip_file(tmp_path / "y.h5", steps.split(), data := data[:320, :25].copy(), (4, 25))
    same(h5.File(tmp_path / "y.h5")["x"].read(threads=threads), data)


@pytest.mark.parametrize("steps", ["gzip", "shuffle gzip", "gzip sum"])
def test_one_damaged_chunk_with_gzip(tmp_path, steps):
    data = np.random.default_rng(0).normal(size=(320, 50)).round(2)
    gzip_file(tmp_path / "x.h5", steps.split(), data, (8, 25))
    with h5py.File(tmp_path / "x.h5") as file:
        places = [file["x"].id.get_chunk_info(i) for i in (4, 40, 77)]
    whole = (tmp_path / "x.h5").read_bytes()
    for place in places:
        for at in (0, 40, place.size // 2, place.size - 2):
            changed = bytearray(whole)
            changed[place.byte_offset + at] ^= 0x55
            with pytest.raises(OSError, match="damaged"):
                h5.File(bytes(changed))["x"].read(threads=1)
    same(h5.File(whole)["x"].read(threads=1), data)


def test_wrong_indexes(path):
    file = h5.File(path)
    cube = file["cube"]
    for key in [
        40,
        -41,
        [3, 40],
        (0, 0, 0, 0),
        (..., ...),
        ([1], [2]),
        [True, False],
        (0, torch.zeros(2, 2, dtype=int)),
    ]:
        with pytest.raises(IndexError):
            cube[key]
    for key in [1.5, None, True, [1.5], slice(1.5), {}, torch.tensor([0.5])]:
        with pytest.raises(TypeError):
            cube[key]
    with pytest.raises(ValueError, match="step"):
        cube[::-1]
    for name in ["x", 3.0, "cube/x", ""]:
        with pytest.raises((KeyError, TypeError)):
            file[name]
    with pytest.raises(KeyError, match="nothing"):
        file["table"]["nothing"]
    with pytest.raises(TypeError):
        len(file["scalar"])
    assert file.get("nothing") is None and "nothing" not in file and "group/cube" in file


def test_other_types(path):
    file = h5.File(path)
    truth = h5py.File(path)
    images, wanted = file["images"], truth["images"][...]
    same(images.read(slice(0, 9), dtype=torch.float32), wanted[:9].astype("f4"))
    same(images.read(dtype="int64"), wanted.astype("i8"))
    half = images.read(4, dtype=torch.bfloat16)
    assert (
        half.dtype == torch.bfloat16
        and (half.float().numpy() == torch.from_numpy(wanted[4]).bfloat16().float().numpy()).all()
    )
    same(file["flat"].read(dtype="float32"), truth["flat"][...].astype("f4"))
    same(file["flat"].read(dtype=np.float16), truth["flat"][...].astype("f2"))
    with pytest.raises(ValueError, match="int8"):
        images.read(dtype="int8")
    with pytest.raises(ValueError):
        file["flat"].read(dtype="int32")
    with pytest.raises(ValueError):
        file["names"].read(dtype="int32")
    with pytest.raises(TypeError, match="no type"):
        images.read(dtype="int3")


@pytest.mark.parametrize("threads", [None, 1, 3])
def test_into_a_tensor(path, threads):
    truth = h5py.File(path)["cube"][...].astype("f4")
    cube = h5.File(path)["cube"]
    out = torch.zeros(20, 50, 60)
    assert cube.read(slice(5, 25), out=out, threads=threads) is out
    same(out, truth[5:25])
    wide = torch.zeros(20, 50, 60, dtype=torch.float64)
    same(cube.read(slice(5, 25), out=wide, threads=threads), truth[5:25].astype("f8"))
    array = np.zeros((40, 50), "f4")
    cube.read((..., 7), out=array)
    same(array, truth[..., 7])
    for wrong in (torch.zeros(3), torch.zeros(20, 60, 50), torch.zeros(20, 50, 60, dtype=torch.int32)):
        with pytest.raises(ValueError):
            cube.read(slice(5, 25), out=wrong)
    with pytest.raises((ValueError, TypeError)):
        cube.read(slice(5, 25), out=torch.zeros(60, 50, 20).T)
    # Nobody would see the numbers in a tensor of which PyTorch gives away a copy.
    with pytest.raises((ValueError, TypeError)):
        cube.read(slice(5, 25), out=torch._neg_view(torch.zeros(20, 50, 60)))
    with pytest.raises((ValueError, TypeError)):
        cube.read(slice(5, 25), out=jnp.zeros((20, 50, 60)))


def test_boxes(path):
    file, truth = h5.File(path), h5py.File(path)
    cube = truth["cube"][...]
    starts = np.random.default_rng(1).integers(0, [30, 40, 50], (25, 3))
    boxes = file["cube"].crops(starts, (10, 9, 8))
    same(boxes, np.stack([cube[a : a + 10, b : b + 9, c : c + 8] for a, b, c in starts]))
    # Fewer sizes than starts: the first ones are single rows. Fewer starts than axes: the last ones are whole.
    same(file["cube"].crops(starts, (9, 8)), np.stack([cube[a, b : b + 9, c : c + 8] for a, b, c in starts]))
    same(
        file["cube"].crops(starts[:, :2].tolist(), (4, 5)), np.stack([cube[a : a + 4, b : b + 5] for a, b, _ in starts])
    )
    out = torch.zeros(25, 9, 8, dtype=torch.float64)
    assert file["cube"].crops(torch.from_numpy(starts), (9, 8), out=out) is out
    with pytest.raises(IndexError):
        file["cube"].crops([[35, 0, 0]], (10, 9, 8))
    with pytest.raises(ValueError):
        file["cube"].crops([[0, 0]], (10, 9, 8))
    assert file["cube"].crops(np.zeros((0, 3), int), (2, 2, 2)).shape == (0, 2, 2, 2)
    with pytest.raises(ValueError):
        file["cube"].crops(np.zeros((3, 0), int), ())


@pytest.mark.parametrize("threads", [1, 3])
def test_many_pieces_of_a_table(tmp_path, threads):
    """Pieces in any order, with rows in common, as the windows of a batch are."""
    values = np.random.default_rng(0).integers(0, 200, (30_000, 7), dtype="i2").astype(">i2")
    with h5py.File(tmp_path / "file.h5", "w") as file:
        file["flat"] = values
        file.create_dataset("chunks", data=values, chunks=(1000, 5))
        file.create_dataset("packed", data=values, chunks=(1000, 7), compression="gzip")
        file["narrow"] = values[:, 0]
    values = values.astype("i2")
    file, dice = h5.File(tmp_path / "file.h5"), np.random.default_rng(1)
    with pytest.raises(IndexError, match="a box from 29990 on with the length 11 leaves axis 0"):
        file["flat"].crops([3, 29_990], (11,))
    with pytest.raises(IndexError, match="a box from -1 on"):
        file["flat"].crops([-1], (11,))
    assert file["flat"].crops([3, 30_000], (0,)).shape == (2, 0, 7)
    assert file["flat"].crops(torch.tensor([], dtype=torch.int64), (4,)).shape == (0, 4, 7)
    for length in (1, 16, 3000):
        starts = dice.integers(0, len(values) - length + 1, 100_000 // length)
        for name in file:
            whole = values[:, 0] if name == "narrow" else values
            expected = np.stack([whole[start : start + length] for start in starts])
            for given in (starts, starts.tolist(), starts[:, None], array("q", starts.tolist())):
                assert np.array_equal(file[name].crops(given, (length,), threads=threads), expected)
            found = file[name].crops(starts, (length,), dtype="float32", threads=threads)
            assert found.dtype == torch.float32 and np.array_equal(found, expected)
        for name in "flat", "packed":
            parts = h5.join([file[name], file["flat"], file["chunks"]])
            across = np.concatenate([starts[:50] + len(values), 2 * len(values) - np.arange(1, min(length, 40) + 1)])
            expected = [np.concatenate([values] * 3)[start : start + length] for start in across]
            assert np.array_equal(parts.crops(across, (length,), threads=threads), expected)
        rows = np.stack([values[start : start + length, 2:6] for start in starts])
        both = np.stack([starts, np.full(len(starts), 2)], 1)
        assert np.array_equal(file["flat"].crops(both, (length, 4), threads=threads), rows)
        columns = np.stack([values[start : start + length, 3] for start in starts])
        assert np.array_equal(file["flat"].read((slice(None), 3))[starts[:, None] + np.arange(length)], columns)


def test_ranges(path):
    file, truth = h5.File(path), h5py.File(path)
    rng = np.random.default_rng(2)
    for name in ("flat", "images", "cube", "table", "names", "lists"):
        whole = truth[name][...]
        starts = rng.integers(0, len(whole) + 1, 12)
        stops = np.minimum(starts + rng.integers(0, 9, 12), len(whole))
        found = file[name].ranges(starts, torch.from_numpy(stops))
        assert isinstance(found, h5.Ragged) and len(found) == 12
        assert np.diff(found.offsets).tolist() == (stops - starts).tolist()
        for ours, start, stop in zip(found, starts, stops, strict=True):
            if isinstance(ours, torch.Tensor):
                same(ours, whole[start:stop])
            assert plain(ours) == plain(file[name][int(start) : int(stop)])
    # Those that follow each other, all of it, and nothing.
    cube, images = truth["cube"][...], truth["images"][...]
    ends = [0, 3, 3, 17, len(cube)]
    rows = file["cube"].ranges(ends[:-1], ends[1:], dtype="float32", threads=2)
    same(rows.values, cube.astype("f4"))
    assert rows.offsets.tolist() == ends and [len(row) for row in rows] == np.diff(ends).tolist()
    assert list(file["cube"].ranges([], [])) == [] and file["cube"].ranges([5], [5]).values.shape == (
        0,
        *cube.shape[1:],
    )
    out = torch.zeros(5, *images.shape[1:], dtype=torch.uint8)
    rows = file["images"].ranges([9, 0], [11, 3], out=out)
    assert rows.values is out
    same(out, images[[9, 10, 0, 1, 2]])
    name = file["table"].fields[0]
    same(file["table"].ranges([2], [4], field=name)[0], truth["table"][name][2:4])
    rows = h5.File(path, library="jax")["images"].ranges([1, 4], [2, 6])
    assert isinstance(rows.values, jnp.ndarray) and [row.shape[0] for row in rows] == [1, 2]
    for starts, stops, error in (([3], [2], IndexError), ([-1], [2], IndexError), ([0], [len(cube) + 1], IndexError)):
        with pytest.raises(error):
            file["cube"].ranges(starts, stops)
    with pytest.raises(ValueError):
        file["cube"].ranges([1, 2], [3])
    with pytest.raises((TypeError, ValueError)):
        file["cube"].ranges([[1]], torch.zeros(1, 1, dtype=torch.int64))


def test_tables(path):
    table = h5.File(path)["table"]
    assert table.fields == ["x", "inner", "name"]
    rows = table[[3, 1]]
    assert rows["x"].tolist() == [3, 1] and rows["inner"]["a"].tolist() == [-3, -1] and rows["name"] == ["3", "1"]
    assert rows["inner"]["b"].shape == (2, 3)
    assert (
        table["x"].shape == (50,)
        and table["inner", 4]["a"].item() == -4
        and table["inner/a", :3].tolist() == [0, -1, -2]
    )
    assert list(table[["x", "name"]]) == ["x", "name"] and table["name", 7] == "7"
    pairs = h5.File(path)["pairs"]
    wanted = h5py.File(path)["pairs"][...]
    same(pairs.read(dtype="complex64"), (wanted["r"] + 1j * wanted["i"]).astype("c8"))
    out = torch.zeros(20, 3, dtype=torch.complex128)
    pairs.read(out=out)
    same(out, wanted["r"] + 1j * wanted["i"])


def test_lists_and_names(path):
    file = h5.File(path)
    lists = file["lists"][...]
    assert (
        isinstance(lists, h5.Ragged)
        and len(lists) == 10
        and lists[-1].tolist() == [0]
        and lists[3].tolist() == [0, 1, 2]
    )
    assert [len(entry) for entry in lists] == [i % 4 for i in range(10)]
    assert lists.to_nested().shape[0] == 10 and file["lists"][3].tolist() == [0, 1, 2]
    with pytest.raises(IndexError):
        lists[10]
    assert file["names"][[99, 0]] == ["name 99", "name 0"] and file["names"][5] == "name 5"
    assert file["colors"].labels == {"RED": 0, "BLUE": 42} and file["colors"][...].tolist() == [0, 42, 0]
    assert file.attrs["unit"] == "m" and dict(file.attrs.items()) == {"unit": "m"} and "x" not in file.attrs


def test_names_that_are_not_utf8(tmp_path):
    path = tmp_path / "names.h5"
    for version in ("earliest", "latest"):
        with h5py.File(path, "w", libver=version) as file:
            group = file.create_group(b"gr\xfcn")
            group[b"gro\xdf"] = 5
            group.attrs.create(b"l\xe4nge", 3)
            file["grün"] = 6
        file = h5.File(path)
        names = [name for name, _ in file.walk()]
        assert sorted(names) == ["grün", "gr\ufffdn", "gr\ufffdn/gro\ufffd"]
        assert file["gr\ufffdn/gro\ufffd"][...] == 5 and file["grün"][...] == 6
        assert file["gr\ufffdn"].attrs["l\ufffdnge"] == 3
        assert "gr\ufffd" not in file


def test_every_row(path):
    file, truth = h5.File(path), h5py.File(path)
    for name in ("images", "flat", "names"):
        rows = list(file[name])
        assert len(rows) == len(truth[name])
        if name != "names":
            same(torch.stack(rows), truth[name][...])


def test_loaders(path):
    file, truth = h5.File(path), h5py.File(path)
    samples = h5.Samples(image=file["images"], label=file["labels"], name=file["names"], dtypes={"image": "float32"})
    assert len(samples) == 100
    for workers, start in ((0, None), *((2, start) for start in STARTS)):
        loader = torch.utils.data.DataLoader(
            samples, batch_size=16, shuffle=True, num_workers=workers, multiprocessing_context=start
        )
        seen = {}
        for batch in loader:
            for image, label, name in zip(batch["image"], batch["label"], batch["name"]):
                i = int(name.split()[1])
                seen[i] = label.item()
                same(image, truth["images"][i].astype("f4"))
        assert seen == {i: i % 10 for i in range(100)}
    whole = torch.utils.data.DataLoader(samples, sampler=[[1, 5], [7, 2]], batch_size=None)
    assert [batch["label"].tolist() for batch in whole] == [[1, 5], [7, 2]]
    with pytest.raises(ValueError, match="length"):
        h5.Samples(a=file["images"], b=file["flat"])


def read_all(objects):
    return [None if not isinstance(o, h5.Dataset) or o.fields else str(o[...]) for o in objects]


def test_pickles_processes_and_threads(path):
    file = h5.File(path)
    objects = [file, file["cube"], file["names"], file["group/images"]]
    again = pickle.loads(pickle.dumps(objects))
    assert read_all(again) == read_all(objects)
    for start in STARTS:
        with multiprocessing.get_context(start).Pool(2) as pool:
            assert pool.map(read_all, [objects] * 3) == [read_all(objects)] * 3
    truth, wrong = h5py.File(path)["cube"][...], []

    def work(seed):
        dice = np.random.default_rng(seed)
        for _ in range(50):
            rows = dice.integers(0, 40, 5)
            if not np.array_equal(file["cube"][rows].numpy(), truth[rows]):
                wrong.append(rows)

    threads = [threading.Thread(target=work, args=(seed,)) for seed in range(8)]
    [thread.start() for thread in threads]
    [thread.join() for thread in threads]
    assert not wrong


class Counted(io.BytesIO):
    """A file that counts how often somebody reads from it."""

    count = 0

    def reads(self, work):
        """How many reads this took."""
        before = self.count
        work()
        return self.count - before

    def read(self, *size):
        self.count += 1
        return super().read(*size)


COLD = """
import os, sys
import h5py, numpy as np, torchhdf5 as h5
path, name, threads = sys.argv[1], sys.argv[2], int(sys.argv[3])
truth = h5py.File(path)[name]
for key in [slice(None), slice(100, -100), slice(None, None, 7)]:
    with open(path, "rb") as file:
        os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    found = h5.File(path, library="numpy")[name].read(key, threads=threads)
    expected = truth[key]
    assert found.dtype == expected.dtype.newbyteorder("=") and np.array_equal(found, expected), key
"""


@pytest.mark.skipif(not hasattr(os, "posix_fadvise"), reason="only Linux can forget a file")
def test_files_that_are_not_in_memory(tmp_path):
    """The first large read of each process goes past the page cache, so each of them needs its own."""
    path, data = tmp_path / "file.h5", np.random.default_rng(0).normal(size=(2000, 1000)).round(2)
    with h5py.File(path, "w", userblock_size=512) as file:
        file["odd"] = np.zeros(77, "i1")
        file["plain"] = data
        file["long"] = np.arange(5e6).reshape(5000, 1000)
        file["swapped"] = data.astype(">f4")
        file.create_dataset("chunks", data=data, chunks=(100, 1000))
        file.create_dataset("gzip", data=data, chunks=(16, 500), compression="gzip", shuffle=True)
        file.create_dataset("rows", data=data, chunks=(4, 1000), compression="gzip", compression_opts=1)
        file.create_dataset("lzf", data=data, chunks=(64, 300), compression="lzf", fletcher32=True)
        file.flush()
        os.fsync(file.id.get_vfd_handle())
    for threads in "13":
        runs = {
            name: subprocess.Popen([sys.executable, "-c", COLD, path, name, threads], stderr=subprocess.PIPE)
            for name in ("plain", "long", "swapped", "chunks", "gzip", "rows", "lzf")
        }
        for name, run in runs.items():
            assert run.wait() == 0, (name, threads, run.stderr.read())


def test_decoded_chunks_stay(tmp_path):
    # Smaller chunks could come together with the structures.
    truth = np.random.default_rng(0).integers(0, 255, (40, 256, 260), "u1")
    with h5py.File(tmp_path / "file.h5", "w") as file:
        file.create_dataset("images", data=truth, chunks=(8, 256, 260), compression="lzf")
    source = Counted((tmp_path / "file.h5").read_bytes())
    images = h5.File(source)["images"]
    try:
        # A part of a chunk keeps it for the other parts, also after its last use.
        same(images[3], truth[3])
        assert source.reads(lambda: same(images[4:7], truth[4:7])) == 0
        assert source.reads(lambda: same(images[8], truth[8])) > 0
        # Whole chunks stay when they are read again.
        assert source.reads(lambda: same(images[16:32], truth[16:32])) > 0
        assert source.reads(lambda: same(images[16:32], truth[16:32])) > 0
        assert source.reads(lambda: same(images[16:32], truth[16:32])) == 0
        # The limit holds for what is there already.
        h5.keep_unpacked(0)
        for _ in range(2):
            assert source.reads(lambda: same(images[3], truth[3])) > 0
        h5.keep_unpacked(1 << 28)
        images = h5.File(source, cache=False)["images"]
        for _ in range(3):
            assert source.reads(lambda: same(images[3], truth[3])) > 0
    finally:
        h5.keep_unpacked(1 << 28)


def test_files_that_python_reads(path):
    import fsspec

    truth = h5py.File(path)
    fsspec.filesystem("memory").pipe("/far/file.h5", path.read_bytes())
    sources = [
        io.BytesIO(path.read_bytes()),
        path.open("rb"),
        "memory://far/file.h5",
        fsspec.open("memory://far/file.h5"),
        fsspec.open("memory://far/file.h5").open(),
        path.as_uri(),
        memoryview(path.read_bytes()),
    ]
    for source in sources:
        file = h5.File(source)
        same(file["cube"][[3, 1], 5:9], truth["cube"][[1, 3], 5:9][::-1])
        same(file["images"][...], truth["images"][...])
        assert file["names"][3] == "name 3" and file.attrs["unit"] == "m"
        # From several threads at once, if it takes a while.
        everything = file.load()
        assert list(everything) == [name for name, _ in file.walk()]
        same(everything["images"], truth["images"][...])
    again = pickle.loads(pickle.dumps(h5.File("memory://far/file.h5")["flat"]))
    same(again[...], truth["flat"][...])
    pieces = h5.join(["memory://far/file.h5", path, path.as_uri()], "flat")
    same(pieces[...], np.concatenate([truth["flat"][...]] * 3))
    with pytest.raises(FileNotFoundError):
        h5.File("memory://far/nothing.h5")
    with pytest.raises(TypeError, match="open for reading"):
        h5.File(3)
    with path.open() as text, pytest.raises(TypeError, match="mode 'rb'"):
        h5.File(text)


class Server:
    """Bytes that are far away. It counts the questions, and can lose a part of each answer."""

    def __init__(self, data, lost=0):
        self.data, self.size, self.lost, self.count, self.sent = data, len(data), lost, 0, 0

    def read_many(self, ranges):
        self.count += 1
        self.sent += sum(stop - start for start, stop in ranges)
        return [self.data[start:stop] for start, stop in ranges][: len(ranges) - self.lost]


def test_questions_to_a_server(tmp_path, path):
    # What came with the structures is not asked for again.
    with h5py.File(tmp_path / "small.h5", "w") as file:
        file["plain"] = np.arange(1000)
        file.create_dataset("gzip", data=np.arange(1000), chunks=(100,), compression="gzip")
    server = Server((tmp_path / "small.h5").read_bytes())
    file = h5.File(server)
    for name in ("plain", "gzip", "plain"):
        same(file[name][5:995], np.arange(5, 995))
    assert server.count == 1
    # Here only the ends came, and all of it is right.
    with h5py.File(tmp_path / "large.h5", "w") as file:
        file["first"], file["long"], file["last"] = 1.5, np.arange(200_000), np.arange(100)
    server = Server((tmp_path / "large.h5").read_bytes())
    file, count = h5.File(server), server.count
    same(file["long"][...], np.arange(200_000))
    same(file["long"][30_000:35_000], np.arange(30_000, 35_000))
    same(file["last"][...], np.arange(100))
    assert file["first"][()] == 1.5 and count == 1 and server.count <= 4
    with pytest.raises(OSError, match="fewer bytes"):
        h5.File(Server(path.read_bytes(), lost=1))["cube"][...]
    # Many small datasets take one question.
    with h5py.File(tmp_path / "many.h5", "w") as file:
        for i in range(100):
            file[f"{i:02}"] = np.full(10_000, i)
    server = Server((tmp_path / "many.h5").read_bytes())
    file = h5.File(server)
    before, arrays = server.count, file.load()
    assert server.count - before <= 6 and len(arrays) == 100
    for i in range(100):
        same(arrays[f"{i:02}"], np.full(10_000, i))


def test_a_server_sends_what_is_needed(tmp_path):
    data = np.random.default_rng(0).integers(0, 9, (300, 40_000), "i4")
    with h5py.File(tmp_path / "file.h5", "w") as file:
        file["plain"], file["line"] = data, data.ravel()
        file.create_dataset("chunks", data=data, chunks=(100, 40_000))
        file.create_dataset("gzip", data=data, chunks=(10, 10_000), compression="gzip", compression_opts=1)
    server = Server((tmp_path / "file.h5").read_bytes())
    file = h5.File(server, cache=False)
    for name, key, most in [
        # Elements that are far from each other come alone, also those of a slice with steps,
        ("plain", np.s_[:, 7], 300 * 4),
        ("chunks", np.s_[:, 7], 300 * 4),
        ("line", np.s_[5::30_000], 400 * 4),
        ("plain", np.s_[[200, 3, 7], 100:200], 3 * 400),
        # and those that are not, together with what is between them.
        ("line", np.s_[1000:2000:3], 4000),
        ("chunks", np.s_[7, ::2], 40_000 * 4),
        ("gzip", np.s_[20:30, 5:7], 40_000),
        ("gzip", np.s_[...], len(server.data)),
        ("plain", np.s_[...], data.nbytes),
    ]:
        expected = data.ravel()[key] if name == "line" else data[key]
        file[name]
        server.sent = 0
        same(file[name][key], expected)
        # An index of the chunks can come first.
        assert server.sent <= most + (0 if name in ("plain", "line") else 1 << 20), (name, key, server.sent)


def test_wrong_files(tmp_path, path):
    with pytest.raises(FileNotFoundError):
        h5.File(tmp_path / "nothing.h5")
    with pytest.raises(OSError):
        h5.File(tmp_path)
    others = {
        b"This is no HDF5 file. " * 100: ": its signature is missing",
        b"": "because it is empty",
        # It is fine, and nobody should think that it is damaged.
        b"CDF\x02" + bytes(1000): "but an older netCDF file",
        b"PK\x03\x04" + bytes(1000): "but a ZIP archive",
        b"version https://git-lfs.github.com/spec/v1\n": "git lfs pull",
    }
    for data, text in others.items():
        (tmp_path / "other.h5").write_bytes(data)
        with pytest.raises(OSError, match=f"other.h5: this is not an HDF5 file.*{text}"):
            h5.File(tmp_path / "other.h5")
    data = path.read_bytes()
    (tmp_path / "half.h5").write_bytes(data[: len(data) // 2])
    with pytest.raises(OSError, match="missing"):
        h5.File(tmp_path / "half.h5")
    with pytest.raises(ValueError, match="tensorflow"):
        h5.File(path, library="tensorflow")


def test_a_file_that_is_being_written(tmp_path):
    path = tmp_path / "file.h5"
    with h5py.File(path, "w", libver="latest") as file:
        dataset = file.create_dataset("x", (0,), "i4", chunks=(10,), maxshape=(None,))
        file.swmr_mode = True
        for end in (10, 25):
            dataset.resize((end,))
            dataset[...] = np.arange(end)
            dataset.flush()
            with pytest.raises(OSError, match="write"):
                h5.File(path)
            assert h5.File(path, while_written=True)["x"][...].tolist() == list(range(end))
    assert h5.File(path)["x"].shape == (25,)


def test_what_is_open_while_it_grows(tmp_path):
    """Each answer is right for the shape that the dataset had when it was opened."""
    path = tmp_path / "file.h5"
    with h5py.File(path, "w", libver="latest") as file:
        dataset = file.create_dataset("x", (40,), "i4", chunks=(10,), maxshape=(None,), compression="gzip")
        dataset[...] = np.arange(40)
        file.swmr_mode = True
        dataset.flush()
        first = h5.File(path, while_written=True)["x"]
        assert first[...].tolist() == list(range(40))
        for end in range(50, 3000, 50):
            dataset.resize((end,))
            dataset[...] = np.arange(end) + end
            dataset.flush()
            assert first[5:].tolist() == list(range(end + 5, end + 40))


def test_without_numpy(path):
    code = """
import sys
sys.modules["numpy"] = None
import torch, torchhdf5 as h5
file = h5.File(sys.argv[1])
assert file["cube"][[3, 1], 5:9].shape == (2, 4, 60)
assert file["images"].read(slice(0, 4), dtype=torch.float32).dtype == torch.float32
assert file["images"].crops([[0, 1, 2]], (5, 5)).shape == (1, 5, 5)
assert file["cube"][torch.tensor([1, 2])].shape == (2, 50, 60)
assert file["names"][:2] == ["name 0", "name 1"] and file.attrs["unit"] == "m"
out = torch.zeros(300, 7, dtype=torch.float64)
file["flat"].read(out=out)
assert len(h5.Samples(a=file["images"])[3]) == 1
assert h5.File(sys.argv[1], library=None)["cube"][0].shape == (50, 60)
"""
    subprocess.run([sys.executable, "-W", "ignore", "-c", code, str(path)], check=True)


def test_times_are_the_whole_numbers_in_the_file(tmp_path):
    with h5py.File(tmp_path / "times.h5", "w") as file:
        for name, kind, numbers in (
            ("seconds", h5py.h5t.UNIX_D32LE, np.array([0, -5, 1_700_000_000], "<i4")),
            ("both", h5py.h5t.UNIX_D64BE, np.array([0, 5 << 32 | 999_999, 1_700_000_000 << 32 | 7], ">i8")),
        ):
            dataset = h5py.h5d.create(file.id, name.encode(), kind, h5py.h5s.create_simple((3,)))
            dataset.write(h5py.h5s.ALL, h5py.h5s.ALL, numbers, mtype=kind)
    with h5.File(tmp_path / "times.h5") as file:
        assert file["seconds"][...].tolist() == [0, -5, 1_700_000_000]
        assert file["seconds"].dtype == torch.int32
        assert file["both"][...].tolist() == [0, 5 << 32 | 999_999, 1_700_000_000 << 32 | 7]


@pytest.mark.parametrize("kind", ["<f4", ">i2", "u1", "?"])
def test_lists_of_all_lengths(tmp_path, kind):
    dice = np.random.default_rng(0)
    lengths = [0, 3, 100_000, 4096, 1, 0, 70_000, 16_384, 200_001, *dice.integers(0, 90, 3000)]
    lists = [dice.integers(0, 2 if kind == "?" else 99, length).astype(kind) for length in lengths]
    with h5py.File(tmp_path / "lists.h5", "w") as file:
        # They are compared with what was written, because h5py reads them wrong if the highest byte comes first.
        dataset = file.create_dataset("x", (len(lists),), h5py.vlen_dtype(np.dtype(kind)), chunks=(500,))
        for i, numbers in enumerate(lists):
            dataset[i] = numbers
    with h5.File(tmp_path / "lists.h5") as file:
        for threads in (1, 4):
            ragged = file["x"].read(threads=threads)
            assert len(ragged) == len(lists)
            assert all(np.array_equal(ours.numpy(), numbers) for ours, numbers in zip(ragged, lists, strict=True))
        # Whatever the order is, and with holes between them.
        for some in ([6, 2, 1500, 0], dice.permutation(len(lists)), np.arange(0, len(lists), 40)):
            found = file["x"][torch.as_tensor(some)]
            assert all(np.array_equal(ours.numpy(), lists[i]) for ours, i in zip(found, some, strict=True))


def forget(path):
    """The next one who reads this file needs the disk."""
    if hasattr(os, "posix_fadvise"):
        with open(path, "rb") as file:
            os.fsync(file.fileno())
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


@pytest.mark.parametrize("is_cold", [False, True])
@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("size", [300, 30_000, 400_000])
def test_many_datasets_in_one_piece(tmp_path, threads, size, is_cold):
    """Threads share the bytes of all of them, and cut the long ones. Other datasets lie between them."""
    path = tmp_path / "many.h5"
    again = (lambda: forget(path)) if is_cold else (lambda: None)
    random, truth = np.random.default_rng(1), {}
    types = ["f4", ">f4", "i2", ">i8", "u1", "f8", "c8", "?", ("f4", (2, 3))]
    with h5py.File(path, "w") as file:
        for i in range(120):
            count = int(random.integers(1, size)) * (30 if i == 50 else 1)
            values = np.zeros(count, types[i % len(types)])
            values[:] = random.integers(0, 100, values.shape)
            if i % 10 == 3:
                file.create_dataset(f"packed{i}", data=values, compression="lzf")
            elif i % 10 == 7:
                file[f"text{i}"] = "x" * 1000
            else:
                file[f"{i}"] = values
        file["nothing"] = np.zeros((0, 3))
        file["same"] = file["0"]
        file["table"] = np.zeros(5000, [("a", "i4"), ("b", "f8")])
        for name in file:
            truth[name] = file[name][()]
    # As long as a file is this new, nobody knows whether it changes, and it is read more carefully.
    time.sleep(0.05)
    file = h5.File(path)
    for names in (None, list(truth)):
        again()
        found = (file if names is None else h5.File(path)).load(names, threads=threads)
        for name, values in truth.items():
            if name.startswith("text"):
                assert found[name] == values.decode()
            elif name == "table":
                same(found[name]["b"], values["b"])
            else:
                same(found[name], values.astype(values.dtype.newbyteorder("=")))
    numbers = {name: values for name, values in truth.items() if not name.startswith("t")}
    out = {name: torch.full(values.shape, 1, dtype=file[name].dtype) for name, values in numbers.items()}
    again()
    file.load(out=out, threads=threads)
    for name, values in numbers.items():
        same(out[name], values.astype(values.dtype.newbyteorder("=")))
    wide = {name: torch.ones(values.shape, dtype=torch.float64) for name, values in numbers.items() if "5" in name}
    wide = {name: tensor for name, tensor in wide.items() if not file[name].dtype.is_complex}
    again()
    file.load(out=wide, threads=threads)
    for name, values in wide.items():
        same(values, numbers[name].astype("f8"))


def test_more_datasets_than_one_read_can_fill(tmp_path):
    """Linux fills up to 1024 places in memory at once."""
    path, tensors = tmp_path / "file.h5", {f"{i:04}": torch.randn(300 + i % 7) for i in range(3000)}
    h5.save(path, tensors)
    time.sleep(0.05)
    file, out = h5.File(path), {name: torch.zeros_like(tensor) for name, tensor in tensors.items()}
    for threads in (1, 4):
        forget(path)
        file.load(out=out, threads=threads)
        assert all(torch.equal(out[name], tensor) for name, tensor in tensors.items())
        [tensor.zero_() for tensor in out.values()]
