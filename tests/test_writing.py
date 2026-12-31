"""Files that this library writes, read by h5py and by this library."""

import io
import os
import random
import subprocess
import sys
import time

import h5py
import hdf5plugin  # noqa: F401
import jax
import numpy as np
import pytest
import torch

import torchhdf5 as h5
from compare import compare
from systems import has_links, not_on_windows

WAYS = [
    {},
    {"chunks": True},
    {"compression": "gzip"},
    {"compression": "gzip", "level": 9, "shuffle": False},
    {"compression": "zstd"},
    {"compression": "lz4"},
    {"chunks": 3, "shuffle": True},
    {"checksum": True},
    {"compression": "gzip", "checksum": True, "chunks": 2},
]


def same(path):
    """This library and h5py find the same in it, and no error."""
    assert [found for found in compare(path) if "NumPy has no bfloat16" not in found] == []


def test_types(tmp_path):
    path = tmp_path / "file.h5"
    dice = np.random.default_rng(0)
    tensors = {}
    for name in "bool uint8 int8 uint16 int16 uint32 int32 uint64 int64 float16 bfloat16 float32 float64".split():
        tensors[name] = torch.from_numpy(dice.integers(0, 100, (7, 5, 9))).to(getattr(torch, name))
    for name in ("complex64", "complex128"):
        tensors[name] = torch.randn(7, 5, 9, dtype=getattr(torch, name))
    with h5.Writer(path) as file:
        for i, how in enumerate(WAYS):
            file.write(f"way {i}", tensors, **how)
    ours = h5.File(path)
    with h5py.File(path) as theirs:
        for i, how in enumerate(WAYS):
            for name, tensor in tensors.items():
                read = ours[f"way {i}/{name}"]
                assert torch.equal(read[...], tensor) and read.dtype == tensor.dtype
                expected = tensor.float() if name == "bfloat16" else tensor
                data = theirs[f"way {i}/{name}"]
                np.testing.assert_array_equal(data[...], expected.numpy())
                assert data.dtype == expected.numpy().dtype
                assert (data.chunks is None) == (how == {})
    same(path)


def test_shapes(tmp_path):
    """Chunks of any shape, also those that do not fill the last ones."""
    path = tmp_path / "file.h5"
    dice = random.Random(0)
    arrays = {}
    with h5.Writer(path, threads=3) as file:
        for i in range(150):
            shape = [dice.randrange(1, 12) for _ in range(dice.randrange(1, 5))]
            arrays[str(i)] = np.random.default_rng(i).integers(0, 9, shape).astype(dice.choice(["i2", "f8", "u1"]))
            chunks = tuple(dice.randrange(1, 14) for _ in shape)
            file.write(str(i), arrays[str(i)], chunks=chunks, compression=dice.choice([None, "gzip", "lz4", "zstd"]))
        for name, shape in {"scalar": (), "none": (0,), "nothing": (3, 0, 2)}.items():
            arrays[name] = np.ones(shape)
            file.write(name, arrays[name], compression="gzip")
    with h5py.File(path) as file:
        for name, array in arrays.items():
            np.testing.assert_array_equal(file[name][()], array)
    same(path)


def test_memory_of_every_kind(tmp_path):
    path = tmp_path / "file.h5"
    whole = np.arange(120.0).reshape(4, 5, 6)
    things = {
        "jax": jax.numpy.asarray(whole, "float32"),
        "every other": whole[::2, ::-1, 1:4],
        "fortran": np.asfortranarray(whole),
        "another order": whole.astype(">f4"),
        "turned": torch.from_numpy(whole).permute(2, 0, 1),
        "gradients": torch.from_numpy(whole).requires_grad_(),
        "parameter": torch.nn.Parameter(torch.from_numpy(whole)),
        "parameter that stays": torch.nn.Parameter(torch.from_numpy(whole)[1], requires_grad=False),
        "derived class": torch.from_numpy(whole)[2].as_subclass(type("Derived", (torch.Tensor,), {})),
        # PyTorch only remembers that the signs are different.
        "conjugate": torch.complex(torch.ones(3), torch.ones(3)).conj(),
        "imaginary part": torch.complex(torch.ones(3), torch.ones(3)).conj().imag,
        "negative": torch._neg_view(torch.arange(3)),
        "read only": np.broadcast_to(np.float32(5), (3, 3)),
        "one number": np.float32(1.5),
        "array of the library": h5.File,
    }
    with h5.Writer(tmp_path / "first.h5") as file:
        file["x"] = whole
    things["array of the library"] = h5.File(tmp_path / "first.h5", library=None)["x"][...]
    h5.save(path, things)
    with h5py.File(path) as file:
        for name, thing in things.items():
            if isinstance(thing, torch.Tensor):
                thing = thing.detach().resolve_conj().resolve_neg().numpy()
            elif isinstance(thing, h5.Array):
                thing = whole
            np.testing.assert_array_equal(file[name][()], thing)


def test_plain_values(tmp_path):
    path = tmp_path / "file.h5"
    values = {
        "whole": 5,
        "large": 2**64 - 1,
        "float": 1.5,
        "yes": True,
        "complex": 1 + 2j,
        "text": "Größe",
        "empty": "",
        "texts": ["a", "", "bcd"],
        "square": [["a", "b"], ["c", "dddd"]],
        "uneven": ["x" * 5000, *["y"] * 50, ""],
        "numbers": [[1, 2], [3, 4]],
        "mixed": [1, 2.5],
        "from numpy": np.array(["one", "zwei"]),
        "scalars": [np.int64(3), np.int64(4)],
        "floats of numpy": [np.float64(0.5), np.float32(1.5)],
        "texts of numpy": [np.str_("a"), np.str_("bc")],
        "tensors": [torch.tensor(3.5), torch.tensor(4.5)],
        "nothing": None,
    }
    h5.save(path, {"data": values}, attrs=values)
    file = h5.File(path)
    expected = values | {"from numpy": ["one", "zwei"], "scalars": [3, 4], "tensors": [3.5, 4.5]}
    expected |= {"floats of numpy": [0.5, 1.5], "texts of numpy": ["a", "bc"]}
    assert file.attrs.items()[1:] == list(expected.items())
    for name, value in expected.items():
        read = file["data"][name][...]
        assert (read.tolist() if isinstance(read, torch.Tensor) else read) == value, name
    assert repr(h5.load(path)["data"]) == repr(expected | {"tensors": values["tensors"]})
    with h5py.File(path) as theirs:
        assert theirs.attrs["text"] == "Größe" and theirs.attrs["texts"].tolist() == ["a", "", "bcd"]
        assert theirs["data/uneven"].asstr()[()].tolist() == values["uneven"]
        assert theirs["data/texts"].asstr()[()].tolist() == values["texts"]
    same(path)


def test_lists_of_numpy(tmp_path):
    path = tmp_path / "file.h5"
    lists = {
        "floats": [[np.float64(0.5)], [np.float32(1.5)]],
        "with one of python": [[2, np.float64(0.5)], [np.int8(3), 4]],
        "texts": [[np.str_("a")], ["bc"]],
        "one": [np.bool_(True), False],
    }
    with h5.Writer(path) as file:
        for name, value in lists.items():
            file.write(name, value)
    file = h5.File(path)
    for name, value in lists.items():
        found = file[name][...]
        assert (found.tolist() if isinstance(found, torch.Tensor) else found) == np.array(value).tolist(), name


def test_the_same_memory(tmp_path):
    """Two names for one tensor are one dataset, and another view of its memory is another dataset."""
    path, whole = tmp_path / "file.h5", torch.arange(24.0).reshape(4, 6)
    pairs = torch.view_as_complex(torch.arange(24.0).reshape(12, 2))
    same = [
        {"whole": whole, "again": whole[:], "without gradients": torch.nn.Parameter(whole)},
        {"turned": whole.T, "turned again": whole.T},
        {"other shape": whole.reshape(6, 4), "other shape again": whole.reshape(6, 4)},
        {"first rows": whole[:2]},
        {"other type": whole.view(torch.int32)},
        {"pairs": pairs, "pairs again": pairs},
        {"conjugate": pairs.conj(), "conjugate again": pairs.conj()},
        {"nothing": whole[:0]},
        {"nothing again": whole[:0]},
    ]
    data = {name: value for group in same for name, value in group.items()}
    # Those that belong together are not next to each other.
    data = dict(sorted(data.items(), key=lambda item: (item[0].endswith("again"), item[0])))
    h5.save(path, data)
    with h5py.File(path) as file:
        places = {}
        for name in data:
            places.setdefault(h5py.h5o.get_info(file[name].id).addr, set()).add(name)
    assert sorted(map(sorted, places.values())) == sorted(map(sorted, same))
    for name, found in h5.load(path).items():
        assert torch.equal(found, data[name].detach().resolve_conj()), name


def test_load(tmp_path):
    """What was saved comes back, and it is the same as one dataset after the other."""
    path = tmp_path / "file.h5"
    data = {
        "deep": {"er": {"x": torch.arange(5), "nothing": None}, "empty": {}},
        "name": "text",
        "names": ["a", "b"],
        "many": {f"{i}": torch.full((i,), float(i)) for i in range(300)},
        "large": torch.arange(1_000_000),
        "more": {"large": torch.rand(500, 700), "one": torch.tensor(2)},
    }
    h5.save(path, data)

    def check(found, expected):
        if isinstance(expected, dict):
            assert list(found) == list(expected)
            for name in expected:
                check(found[name], expected[name])
        elif isinstance(expected, torch.Tensor):
            assert torch.equal(found, expected) and found.dtype == expected.dtype
        else:
            assert found == expected

    check(h5.load(path), data)
    check(h5.load(path, threads=1), data)
    file = h5.File(path)
    check(file["deep"].load(), data["deep"])

    class Slow(io.BytesIO):
        """Python has to give its lock to the threads that wait for this."""

        def read(self, size=-1):
            time.sleep(0.001)
            return super().read(size)

    check(h5.load(Slow(path.read_bytes())), data)
    found = h5.File(path, library="jax")["many"].load()
    assert isinstance(found["7"], jax.Array) and found["7"].shape == (7,)
    order = [name for name, _ in file.walk()]
    assert [name for name in order if "/" not in name] == sorted(data) and order == sorted(order)
    with h5py.File(path, "r+") as theirs:
        theirs["again"] = theirs["deep"]
        theirs["deep/er/up"] = theirs["/"]
        theirs["link"] = h5py.SoftLink("/large")
    found = h5.load(path)
    assert "link" not in found and "up" not in found["deep"]["er"]
    with pytest.raises(FileNotFoundError):
        h5.load(tmp_path / "nowhere.h5")


def test_lists_of_different_lengths(tmp_path):
    path, again = tmp_path / "file.h5", tmp_path / "again.h5"
    lists = [np.arange(n, dtype="f4") for n in (3, 0, 40_000, 1)]
    with h5py.File(path, "w") as file:
        data = file.create_dataset("lists", (4,), h5py.vlen_dtype("f4"))
        for i, some in enumerate(lists):
            data[i] = some
    ragged = h5.File(path)["lists"][...]
    many = h5.Ragged(torch.arange(200_000), torch.arange(200_001), (200_000,))
    with h5.Writer(again) as file:
        file["lists"] = ragged
        file.write("many", many, compression="gzip")
    with h5py.File(again) as file:
        assert all(np.array_equal(one, other) for one, other in zip(file["lists"][()], lists, strict=True))
        assert [some.tolist() for some in file["many"][199_990:]] == [[i] for i in range(199_990, 200_000)]
    assert torch.equal(h5.File(again)["many"][...].values, many.values)


@pytest.mark.parametrize("how", WAYS)
def test_rows_that_come_later(tmp_path, how):
    path = tmp_path / "file.h5"
    dice = random.Random(1)
    batches = [torch.randint(0, 99, (dice.choice([0, 1, 2, 7, 40]), 11, 3), dtype=torch.int16) for _ in range(60)]
    with h5.Writer(path) as file:
        for i, batch in enumerate(batches):
            file.append("group/rows", batch, **how)
            file.append("names", [f"{i} {j}" for j in range(len(batch))], **how)
            file.append("one by one", torch.tensor([i]), chunks=7)
        file.set_attrs("group/rows", {"unit": "s"})
    expected = torch.cat(batches)
    assert torch.equal(h5.File(path)["group/rows"][...], expected)
    with h5py.File(path) as file:
        assert file["group/rows"].maxshape == (None, 11, 3) and file["group/rows"].attrs["unit"] == "s"
        np.testing.assert_array_equal(file["group/rows"][...], expected.numpy())
        assert file["one by one"][...].tolist() == list(range(60))
        assert file["names"].asstr()[...].tolist() == [f"{i} {j}" for i, b in enumerate(batches) for j in range(len(b))]
    same(path)


def test_many_names_and_chunks(tmp_path):
    """More links than a list has, and an index with several levels."""
    path = tmp_path / "file.h5"
    names = [f"name {i * 7919 % 5000}" for i in range(5000)]
    with h5.Writer(path) as file:
        file.group("empty", {"a": 1})
        for i, name in enumerate(names):
            file[f"many/{name}"] = i
        for i in range(1024):
            file[f"listed/{1024 - i}"] = i
        file.write("chunks", torch.arange(300_000).reshape(-1, 3), chunks=(5, 2))
    ours = h5.File(path)
    assert list(ours["many"]) == sorted(names) and list(ours["listed"]) == [str(1024 - i) for i in range(1024)]
    assert all(ours["many"][name][...] == i for i, name in enumerate(names))
    assert torch.equal(ours["chunks"][...], torch.arange(300_000).reshape(-1, 3))
    with h5py.File(path) as file:
        assert list(file["many"]) == sorted(names) and len(file["listed"]) == 1024 and len(file["empty"]) == 0
        assert all(file["many"][name][()] == i for i, name in enumerate(names))
        assert file["listed/1"][()] == 1023 and file["empty"].attrs["a"] == 1
        np.testing.assert_array_equal(file["chunks"][...], np.arange(300_000).reshape(-1, 3))


@pytest.mark.parametrize("threads", [1, 4])
def test_long_arrays(tmp_path, threads):
    """Those from 8 MB on can go past the page cache, in whole pages, and what is next to them does not."""
    random = torch.Generator().manual_seed(0)
    arrays = {
        f"n{n}": torch.randint(0, 256, (n,), dtype=torch.uint8, generator=random) for n in (9_000_001, 5, 8 << 20)
    }
    arrays["part"] = arrays["n9000001"][3:-7]
    with h5.Writer(tmp_path / "file.h5", threads=threads) as file:
        for name, array in arrays.items():
            file.write(name, array)
    with h5py.File(tmp_path / "file.h5") as file:
        for name, array in arrays.items():
            assert np.array_equal(file[name][...], array.numpy()), name


def test_that_h5py_can_go_on(tmp_path):
    """The library of the HDF Group finds everything where it needs it to change the file."""
    path = tmp_path / "file.h5"
    with h5.Writer(path) as file:
        file.append("rows", torch.arange(3000).reshape(1000, 3), chunks=(2, 3), compression="gzip")
        file.write("fixed", torch.arange(5000), chunks=10)
        for i in range(2000):
            file[f"many/{i}"] = i
            if i < 20:
                file[f"few/{i}"] = i
        file.set_attrs("rows", {f"a{i}": i for i in range(7)})
    with h5py.File(path, "r+") as file:
        rows = file["rows"]
        rows.resize(5000, axis=0)
        rows[1000:] = np.arange(3000, 15000).reshape(4000, 3)
        rows[10:12] = 0
        for i in range(30):
            rows.attrs[f"b{i}"] = i
            file.attrs[f"c{i}"] = [i]
        file["fixed"][::7] = -1
        for group in ("many", "few", "/"):
            for i in range(300):
                file[group][f"new {i}"] = i
        for i in range(0, 2000, 3):
            del file[f"many/{i}"]
        del file["few/5"]
    expected = np.arange(15000).reshape(5000, 3)
    expected[10:12] = 0
    file = h5.File(path)
    np.testing.assert_array_equal(file["rows"][...].numpy(), expected)
    assert dict(file["rows"].attrs.items()) == {f"a{i}": i for i in range(7)} | {f"b{i}": i for i in range(30)}
    assert len(file["many"]) == 2000 - 667 + 300 and len(file["few"]) == 319 and file["many/1"][...] == 1
    assert (file["fixed"][...][::7] == -1).all()
    same(path)


def test_a_file_that_nobody_wants(tmp_path):
    path = tmp_path / "file.h5"
    with pytest.raises(RuntimeError, match="stop"), h5.Writer(path) as file:
        file["x"] = torch.ones(5)
        raise RuntimeError("stop")
    assert os.listdir(tmp_path) == []
    file = h5.Writer(path)
    file["x"] = 1
    assert not path.exists() and len(os.listdir(tmp_path)) == 1
    del file
    assert os.listdir(tmp_path) == []
    h5.save(path, {"x": 1})
    before = path.read_bytes()
    with pytest.raises(OSError, match="exists"):
        h5.Writer(path)
    # Another program can be quicker.
    path.unlink()
    file = h5.Writer(path)
    path.write_bytes(before)
    with pytest.raises(OSError, match="exists"):
        file.close()
    with h5.Writer(path, replace=True) as file:
        file["x"] = 2
        assert h5.File(path)["x"][...] == 1
    assert h5.File(path)["x"][...] == 2 and os.listdir(tmp_path) == ["file.h5"]
    with pytest.raises(FileNotFoundError):
        h5.Writer(tmp_path / "nowhere" / "file.h5")
    with pytest.raises(IsADirectoryError):
        h5.Writer(tmp_path, replace=True)


def test_a_link_to_a_file_stays(tmp_path):
    if not has_links(tmp_path):
        pytest.skip("nobody may make a link here")
    (tmp_path / "folder").mkdir()
    h5.save(tmp_path / "folder/real.h5", {"x": 1})
    (tmp_path / "link.h5").symlink_to("folder/real.h5")
    h5.save(tmp_path / "link.h5", {"x": 2}, replace=True)
    assert (tmp_path / "link.h5").is_symlink() and h5.load(tmp_path / "folder/real.h5") == {"x": 2}
    assert os.listdir(tmp_path / "folder") == ["real.h5"]


@not_on_windows("its files have no such permissions")
def test_a_private_file_stays_private(tmp_path):
    path = tmp_path / "file.h5"
    for mode in (0o600, 0o664):
        h5.save(path, {"x": 1}, replace=True)
        path.chmod(mode)
        with h5.Writer(path, replace=True) as file:
            file["x"] = 2
            # Nobody else can read the new one before it is complete either.
            [part] = set(tmp_path.iterdir()) - {path}
            assert part.stat().st_mode & 0o777 == mode
        assert path.stat().st_mode & 0o777 == mode and h5.load(path) == {"x": 2}


@not_on_windows("it has no limit for the length of a file")
def test_a_full_disk(tmp_path):
    """After an error in the middle of a dataset, the file never gets its name."""
    program = """
import resource, signal, sys, torch, torchhdf5 as h5
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
for calls, write in [
    (4, lambda file: file.append("x", torch.rand(100_000), chunks=1000)),
    (1, lambda file: file.write("x", torch.rand(3_000_000))),
]:
    file = h5.Writer(sys.argv[1])
    errors = 0
    for _ in range(calls):
        try:
            write(file)
        except OSError:
            errors += 1
    assert errors == (calls + 1) // 2, errors
    try:
        file.close()
    except OSError as error:
        assert "not complete" in str(error)
    else:
        raise AssertionError("it is complete")
"""
    subprocess.run([sys.executable, "-c", program, tmp_path / "file.h5"], check=True)
    assert os.listdir(tmp_path) == []


def test_the_same_bytes(tmp_path):
    """Nothing in a file depends on the time, or on which thread was first."""
    for i in range(3):
        with h5.Writer(tmp_path / str(i), threads=[1, 4, None][i]) as file:
            file.write("x", torch.arange(1_000_000) % 1000, compression="zstd", chunks=5000)
    assert len({(tmp_path / str(i)).read_bytes() for i in range(3)}) == 1


def test_checksums(tmp_path):
    path = tmp_path / "file.h5"
    data = torch.randint(0, 255, (10, 1001), dtype=torch.uint8)
    h5.save(path, {"x": data}, checksum=True, chunks=1)
    with h5py.File(path) as file:
        assert file["x"].fletcher32
        place = file["x"].id.get_chunk_info(3).byte_offset
        np.testing.assert_array_equal(file["x"][...], data.numpy())
    bytes = bytearray(path.read_bytes())
    bytes[place + 500] ^= 1
    path.write_bytes(bytes)
    dataset = h5.File(path)["x"]
    assert torch.equal(dataset[:3], data[:3])
    with pytest.raises(OSError, match="checksum"):
        dataset[3]
    with h5py.File(path) as file, pytest.raises(OSError, match="filter returned failure|Fletcher32"):
        file["x"][3]


def test_wrong_calls(tmp_path):
    path = tmp_path / "file.h5"
    file = h5.Writer(path)
    file["group/x"] = torch.ones(4, 3)
    file.append("rows", torch.ones(4, 3))
    wrong = [
        (ValueError, "already", lambda: file.write("group/x", 1)),
        (ValueError, "already", lambda: file.write("group", 1)),
        (ValueError, "through a dataset", lambda: file.write("group/x/y", 1)),
        (ValueError, "no name", lambda: file.write("a\0b", 1)),
        (ValueError, "no name", lambda: file.write("", 1)),
        (ValueError, "zero in it", lambda: file.write("a", "b\0c")),
        (ValueError, "do not fit", lambda: file.write("a", torch.ones(4, 3), chunks=(2,))),
        (ValueError, "do not fit", lambda: file.write("a", torch.ones(4, 3), chunks=(2, 0))),
        (ValueError, "no compression", lambda: file.write("a", torch.ones(4), compression="zip")),
        (ValueError, "level", lambda: file.write("a", torch.ones(4), compression="gzip", level=10)),
        (ValueError, "level", lambda: file.write("a", torch.ones(4), compression="zstd", level=99)),
        (ValueError, "level", lambda: file.write("a", torch.ones(4), level=3)),
        (ValueError, "different lengths", lambda: file.write("a", [[1], [1, 2]])),
        (ValueError, "different lengths", lambda: file.write("a", [1, [2]])),
        (ValueError, "different shapes", lambda: file.write("a", [torch.ones(2), torch.ones(3)])),
        (TypeError, "different types", lambda: file.write("a", [torch.ones(2), torch.ones(2, dtype=int)])),
        (ValueError, "no text", lambda: file.write("a", [b"\xff\xd8"])),
        (TypeError, "int and str", lambda: file.write("a", [1, "b"])),
        (TypeError, None, lambda: file.write("a", object())),
        (TypeError, "no name", lambda: file.write("a", {1: 2})),
        (ValueError, "do not fit rows", lambda: file.append("rows", torch.ones(4, 2))),
        (ValueError, "text cannot be written", lambda: file.append("rows", [["a", "b", "c"]])),
        (ValueError, "cannot grow", lambda: file.append("group/x", torch.ones(4, 3))),
        (ValueError, "is a group", lambda: file.append("group", torch.ones(4, 3))),
        (ValueError, "axis", lambda: file.append("a", torch.tensor(1))),
        (ValueError, "no nothing", lambda: file.set_attrs("nothing", {"a": 1})),
        (TypeError, "dtype", lambda: file.write("b", shape=(3,))),
        (ValueError, "cannot be limited", lambda: file.write("b", torch.ones(4), maxshape=(3,))),
        (ValueError, "cannot be limited", lambda: file.write("b", torch.ones(4), maxshape=(None, 3))),
        (ValueError, "do not fill", lambda: file.write("b", torch.ones(4), shape=(3,))),
        (ValueError, "losing", lambda: file.write("b", torch.tensor([1.5]), dtype="int32")),
        (NotImplementedError, "same size", lambda: file.write("b", ["b"], dtype=str, fillvalue="c")),
        (ValueError, "no dataset nothing", lambda: file.link("b", "nothing")),
        (ValueError, "column", lambda: file.write("b", {}, table=True)),
        (ValueError, "the column b has", lambda: file.write("b", {"a": [1, 2], "b": [1]}, table=True)),
        (ValueError, "64 KB", lambda: file.set_attrs("/", {"a" * 70_000: 1})),
    ]
    for error, text, call in wrong:
        with pytest.raises(error, match=text):
            call()
    file.close()
    file.close()
    with pytest.raises(ValueError, match="closed"):
        file["y"] = 1
    assert "closed" in repr(file)
    assert sorted(name for name, _ in h5.File(path).walk()) == ["a", "group", "group/x", "rows"]


def test_tables(tmp_path):
    """A dict of columns is a table where one is asked for, and h5py sees what it would have written itself."""
    path = tmp_path / "file.h5"
    columns = {
        "id": torch.arange(5, dtype=torch.uint8),
        "place": torch.rand(5, 3),
        "name": ["a", "bcd", "", "é", "f"],
        "inner": {"yes": torch.tensor([True, False] * 2 + [True]), "z": torch.rand(5) * 1j},
        "list": h5.Ragged.of([torch.arange(n, dtype=torch.int16) for n in (3, 0, 1, 5, 2)]),
    }
    record = np.zeros((2, 3), [("a", ">i4"), ("v", "f4", (2, 2)), ("s", "S3"), ("in", [("x", "f8"), ("y", "?")])])
    record["a"], record["v"], record["s"], record["in"]["x"] = 7, np.random.rand(2, 3, 2, 2), b"ab", 0.5
    with h5.Writer(path) as file:
        file.write("table", columns, table=True)
        file.write("packed", columns, table=True, compression="zstd", chunks=2)
        file.write("record", record, compression="gzip")
        file.write("one", {"a": 1, "b": "text"}, table=True)
        file.set_attrs("record", {"like": record[0, 0], "row": record[0]})
        for start in range(0, 5, 2):
            rows = {"id": columns["id"][start : start + 2], "name": columns["name"][start : start + 2]}
            file.append("rows", rows, chunks=3)
    with h5py.File(path) as file:
        for name in ["table", "packed"]:
            table = file[name][()]
            assert table.dtype.names == tuple(columns)
            assert (table["id"] == columns["id"].numpy()).all()
            assert (table["place"] == columns["place"].numpy()).all()
            assert [text.decode() for text in table["name"]] == columns["name"]
            assert (table["inner"]["z"] == columns["inner"]["z"].numpy()).all()
            assert table["inner"]["yes"].tolist() == columns["inner"]["yes"].tolist()
            assert [part.tolist() for part in table["list"]] == [part.tolist() for part in columns["list"]]
        assert (file["record"][()] == record).all()
        assert file["record"].attrs["like"] == record[0, 0]
        assert (file["record"].attrs["row"] == record[0]).all()
        assert file["one"][()].tolist() == (1, b"text")
        assert file["rows"].shape == (5,)
        assert file["rows"]["id"].tolist() == list(range(5))
        assert [text.decode() for text in file["rows"]["name"]] == columns["name"]
    with h5.File(path) as file:
        assert file["table"].read("id").tolist() == list(range(5))
        assert file["packed"][()]["inner"]["z"].equal(columns["inner"]["z"])
    same(path)


def test_lists_of_bytes_and_tensors(tmp_path):
    """JPEG images are lists of bytes, and nobody should have to know how to lay them out."""
    path = tmp_path / "file.h5"
    images = [b"\xff\xd8\0" * n for n in (5, 1, 0, 700)]
    tensors = [torch.rand(n, dtype=torch.float64) for n in (2, 0, 9)]
    with h5.Writer(path) as file:
        file["images"] = h5.Ragged.of(images)
        file.write("packed", h5.Ragged.of(images), compression="gzip", chunks=3)
        file["tensors"] = h5.Ragged.of(tensors)
        file["arrays"] = h5.Ragged.of([tensor.numpy() for tensor in tensors])
        file["words"] = h5.Ragged.of([["a", "bc"], [], ["def"]])
        file["numbers"] = h5.Ragged.of([[1, 2], [3]])
        file["stack"] = [torch.ones(3), torch.zeros(3)]
        file["deep"] = [[np.ones((2, 1), "i2")] * 3] * 4
        file.write("known", [[1.0], [2.0, 3.0]], dtype=list[torch.float32])
        file.write("typed", [np.arange(3), np.arange(1)], dtype=h5py.vlen_dtype("u1"))
        lists = np.empty((2, 2), h5py.vlen_dtype("i4"))
        lists[:] = [[np.arange(3, dtype="i4"), np.arange(1, dtype="i4")]] * 2
        file["objects"] = lists
        for part in range(0, 4, 2):
            file.append("rows", h5.Ragged.of(images[part : part + 2]))
    with h5py.File(path) as file:
        for name in ["images", "packed", "rows"]:
            assert [image.tobytes() for image in file[name]] == images
        assert file["tensors"].dtype.metadata["vlen"] == np.float64
        for name in ["tensors", "arrays"]:
            assert [part.tolist() for part in file[name]] == [part.tolist() for part in tensors]
        assert [part.tolist() for part in file["words"]] == [[b"a", b"bc"], [], [b"def"]]
        assert [part.tolist() for part in file["numbers"]] == [[1, 2], [3]]
        assert file["stack"][()].tolist() == [[1, 1, 1], [0, 0, 0]]
        assert (file["deep"].shape, file["deep"].dtype) == ((4, 3, 2, 1), "i2")
        assert file["known"].dtype.metadata["vlen"] == np.float32
        assert file["typed"].dtype.metadata["vlen"] == np.uint8
        assert file["typed"][0].tolist() == [0, 1, 2]
        assert file["objects"].shape == (2, 2)
        assert file["objects"][1, 0].tolist() == [0, 1, 2]
    assert [bytes(image) for image in h5.File(path)["images"][()]] == images
    some = h5.Ragged.of(images)[1:3]
    assert (len(some), [bytes(image) for image in some]) == (2, images[1:3])
    with pytest.raises(ValueError, match="one axis"):
        h5.Ragged.of([torch.ones(2, 2)])
    with pytest.raises(TypeError, match="different types"):
        h5.Ragged.of([torch.ones(2), torch.ones(2).int()])


def test_types_that_are_asked_for(tmp_path):
    path = tmp_path / "file.h5"
    record = np.dtype([("a", "i4"), ("v", "f4", (3,))])
    labels = h5py.enum_dtype({"cat": 0, "dog": 5}, "u1")
    types = {
        "half": ("float16", "f2"),
        "of torch": (torch.int16, "i2"),
        "of numpy": (np.dtype("u2"), "u2"),
        "short": ("<f4", "f4"),
        "python": (float, "f8"),
        "table": ([("a", "int32"), ("v", torch.float32, (3,))], record),
        "names": ({"a": "int32", "b": bool}, [("a", "i4"), ("b", "?")]),
        "record": (record, record),
        "text": ("S7", "S7"),
        "labels": (labels, "u1"),
    }
    with h5.Writer(path) as file:
        for name, (dtype, _) in types.items():
            file.write(name, shape=(2, 3), dtype=dtype)
        file.write("long", shape=4, dtype=str)
        file.write("lists", shape=(4,), dtype=list[np.int8])
        file.write("rounded", torch.tensor([1.1, 2.0]), dtype="float16")
        file.write("whole", torch.tensor([1, 200]), dtype="uint8")
        file.write("reshaped", torch.arange(6), shape=(2, 3))
        file.write("named", np.array([0, 5], labels))
        file.write("columns", {"v": torch.ones(2, 3), "a": [1, 2]}, table=True, dtype=record)
        file.write("fixed", ["a", "bc"], dtype="S4")
    with h5py.File(path) as file:
        for name, (_, dtype) in types.items():
            assert (file[name].dtype, file[name].shape) == (np.dtype(dtype), (2, 3)), name
            assert not file[name][()].tobytes().strip(b"\0"), name
        assert h5py.check_enum_dtype(file["labels"].dtype) == {"cat": 0, "dog": 5}
        assert h5py.check_enum_dtype(file["named"].dtype) == {"cat": 0, "dog": 5}
        assert file["named"][()].tolist() == [0, 5]
        assert h5py.check_string_dtype(file["long"].dtype).length is None
        assert file["long"][()].tolist() == [b""] * 4
        assert [len(part) for part in file["lists"]] == [0] * 4
        assert file["rounded"][()].tolist() == np.array([1.1, 2.0], "f2").tolist()
        assert (file["whole"].dtype, file["whole"][()].tolist()) == ("u1", [1, 200])
        assert file["reshaped"][()].tolist() == [[0, 1, 2], [3, 4, 5]]
        assert file["columns"].dtype == record
        assert file["columns"]["a"].tolist() == [1, 2]
        assert (file["fixed"].dtype, file["fixed"][()].tolist()) == ("S4", [b"a", b"bc"])
    same(path)


def test_datasets_to_fill_later(tmp_path):
    """HDF5 programs often make empty datasets first, and h5py has to be able to go on with these."""
    path = tmp_path / "file.h5"
    with h5.Writer(path) as file:
        file.write("grows", shape=(0, 3), dtype="float32", maxshape=(None, 3), compression="gzip")
        file.append("grows", torch.ones(2, 3))
        file.append("grows", torch.zeros(1, 3, dtype=int))
        file.write("flat", shape=(100, 100, 100), dtype="float64", fillvalue=1.5)
        file.write("chunks", shape=(5, 5), dtype="int16", fillvalue=-1, chunks=(2, 2), maxshape=(10, None))
        file.write("limited", torch.arange(4), maxshape=6)
        file.append("limited", [4, 5])
        with pytest.raises(ValueError, match="cannot get longer than 6"):
            file.append("limited", [6])
        file.write("table", shape=3, dtype=[("a", "int32"), ("b", "S2")], fillvalue={"a": 7, "b": "x"})
        file.write("filled", torch.ones(3), fillvalue=np.float64(2), compression="lzf", maxshape=(None,))
        file.write("empty", torch.ones(0, 4), maxshape=(None, 4))
        file.write("nothing", torch.ones(0, 4))
    assert path.stat().st_size < 100_000
    with h5py.File(path, "r+") as file:
        assert file["grows"][()].tolist() == [[1, 1, 1], [1, 1, 1], [0, 0, 0]]
        assert (file["grows"].maxshape, file["grows"].compression) == ((None, 3), "gzip")
        assert (file["flat"].fillvalue, file["flat"][99, 99, 99], file["flat"].chunks) == (1.5, 1.5, None)
        assert (file["chunks"][()] == -1).all()
        assert (file["chunks"].maxshape, file["chunks"].chunks) == ((10, None), (2, 2))
        assert (file["limited"][()].tolist(), file["limited"].maxshape) == (list(range(6)), (6,))
        assert file["table"][()].tolist() == [(7, b"x")] * 3
        assert (file["filled"].compression, file["filled"][()].tolist()) == ("lzf", [1, 1, 1])
        assert (file["empty"].maxshape, file["nothing"].maxshape) == ((None, 4), (0, 4))
        file["filled"].resize((5,))
        file["chunks"].resize((7, 9))
        file["chunks"][6] = 3
        file["flat"][1, 2, 3] = 4
        file["empty"].resize((2, 4))
    with h5.File(path) as file:
        assert file["filled"][()].tolist() == [1, 1, 1, 2, 2]
        assert file["chunks"][5:, 4:].tolist() == [[-1] * 5, [3] * 5]
        assert file["flat"][1, 2, 2:5].tolist() == [1.5, 4, 1.5]
        assert file["empty"][()].tolist() == [[0] * 4] * 2


@pytest.mark.parametrize("many", [False, True])
def test_links(tmp_path, many):
    path = tmp_path / "file.h5"
    with h5.Writer(tmp_path / "other.h5") as file:
        file["deep/x"] = [1, 2, 3]
    with h5.Writer(path) as file:
        file["group/x"] = [4, 5]
        file.link("same", "group/x")
        file.link("soft", "/group/x", soft=True)
        file.link("nowhere", "missing", soft=True)
        if many:
            for i in range(3000):
                file.link(f"many/{i}", f"/group/{'x' * (i % 9 + 1)}", soft=True)
        else:
            file.link("outside", "deep/x", file="other.h5")
        with pytest.raises(ValueError, match="already"):
            file["nowhere"] = 1
        with pytest.raises(ValueError, match="link"):
            file["soft/y"] = 1
    with h5py.File(path) as file:
        assert file["same"] == file["group/x"]
        assert file["soft"][()].tolist() == [4, 5]
        assert file.get("nowhere", getlink=True).path == "missing"
        if many:
            assert file["many/0"][()].tolist() == file["many/2997"][()].tolist() == [4, 5]
            assert file.get("many/2999", getlink=True).path == "/group/" + "x" * 3
            assert len(file["many"]) == 3000
        else:
            assert file["outside"][()].tolist() == [1, 2, 3]
            assert file.get("outside", getlink=True).filename == "other.h5"
    with h5.File(path) as file:
        assert file["soft"][()].tolist() == [4, 5]
        if not many:
            assert file["outside"][()].tolist() == [1, 2, 3]


def test_nothing(tmp_path):
    """An array of texts without any text is not one of numbers, and nothing can be written wherever there is no place."""
    path = tmp_path / "a.h5"
    table = np.dtype([("a", "i4"), ("name", "S5")])
    with h5.File(path, "w") as file:
        for name, empty in {
            "bytes": np.empty(0, "S5"),
            "text": np.empty((0, 3), "U5"),
            "any": np.empty(0, object),
        }.items():
            file[name] = empty
        file.create_dataset("later", data=np.empty(0, "U1"), maxshape=(None,))
        file["later"].append(["a", "a longer text"])
        file["later"].append([])
        file["table"], file["numbers"] = np.zeros(3, table), torch.arange(3)
        for name in ("table", "numbers", "later"):
            file[name][:0] = []
        file["later"][:0] = np.empty(0, "S3")
        file["table"][:0] = np.empty(0, table)
        file["table"][:0] = {"a": [], "name": []}
        with pytest.raises(ValueError, match="missing"):
            file["table"][:0] = {"a": [], "text": []}
        with pytest.raises(ValueError, match="numbers cannot be written where the file has text"):
            file["later"][:1] = [1.5]
    with h5py.File(path) as file:
        for name, shape in {"bytes": (0,), "text": (0, 3), "any": (0,)}.items():
            assert h5py.check_string_dtype(file[name].dtype) and file[name].shape == shape
        assert file["later"][...].tolist() == [b"a", b"a longer text"] and file["numbers"][...].tolist() == [0, 1, 2]
        assert file["table"].shape == (3,)
