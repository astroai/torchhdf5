"""Many files as one dataset, windows, samples of their own shape, and whole epochs, against h5py and plain loops."""

import pickle
import resource
import subprocess
import sys

import h5py
import numpy as np
import pytest
import torch

import torchhdf5 as h5

NAMES = ("g/x", "label", "text", "short", "list", "table")
ROWS = [0, 12, 7, 0, 1, 33, 20, 5]


@pytest.fixture(scope="module")
def shards(tmp_path_factory):
    """Files with all kinds of datasets, and what is in all of them together."""
    folder = tmp_path_factory.mktemp("shards")
    dice, truth, paths = np.random.default_rng(1), {name: [] for name in NAMES}, []
    for i, n in enumerate(ROWS):
        values = {
            "g/x": dice.integers(0, 255, (n, 8, 6, 3), dtype="u1"),
            "label": dice.integers(0, 1000, n),
            "text": [f"{i}/{k}ü" for k in range(n)],
            "short": [f"{i}/{k}" for k in range(n)],
            "list": [dice.integers(0, 9, dice.integers(0, 5)).tolist() for _ in range(n)],
            "table": np.zeros(n, dtype=[("a", "i2"), ("b", "f4", (2,)), ("c", "S3")]),
        }
        values["table"]["b"][:, 1], values["table"]["c"] = values["label"] / 7, b"xy"
        with h5py.File(folder / f"{i}.h5", "w") as file:
            file.create_dataset("g/x", data=values["g/x"], maxshape=(None, 8, 6, 3), chunks=(5, 8, 6, 3), compression=4)
            file["label"], file["table"], file["number"] = values["label"], values["table"], i
            file.create_dataset("text", data=values["text"], dtype=h5py.string_dtype())
            file.create_dataset("short", data=np.array(values["short"], dtype=f"S{4 + i % 3}"))
            lists = file.create_dataset("list", (n,), dtype=h5py.vlen_dtype("i4"))
            for k, one in enumerate(values["list"]):
                lists[k] = one
            file["label"].attrs["unit"] = "m"
        paths.append(str(folder / f"{i}.h5"))
        [truth[name].append(value) for name, value in values.items()]
    whole = {
        name: sum(parts, []) if isinstance(parts[0], list) else np.concatenate(parts) for name, parts in truth.items()
    }
    return paths, whole


@pytest.mark.parametrize("kind", ["paths", "open", "pickled"])
def test_many_files_are_one(shards, kind):
    paths, truth = shards
    if kind == "open":
        files = [h5.File(path) for path in paths]
        joined = {name: h5.join([file[name] for file in files]) for name in NAMES}
    else:
        joined = {name: h5.join(paths, name) for name in NAMES}
    if kind == "pickled":
        joined = pickle.loads(pickle.dumps(joined))
    n, dice = sum(ROWS), np.random.default_rng(2)
    image, label, text, short, lists, table = joined.values()
    assert image.shape == (n, 8, 6, 3) and image.parts == ROWS and image.chunks == (5, 8, 6, 3) and image.name is None
    assert label.attrs["unit"] == "m" and len(label) == n and "8 parts" in repr(label)
    assert text[...] == truth["text"] and short[...] == truth["short"]
    for threads in (1, 4):
        for _ in range(40):
            rows = dice.integers(-n, n, dice.integers(0, 30)).tolist()
            assert np.array_equal(image.read(rows, threads=threads), truth["g/x"][rows])
            assert label[rows].tolist() == truth["label"][rows].tolist()
            assert text[rows] == [truth["text"][i] for i in rows] and short[rows] == [truth["short"][i] for i in rows]
            assert [one.tolist() for one in lists[rows]] == [truth["list"][i] for i in rows]
            both = table[rows]
            assert np.array_equal(both["b"], truth["table"]["b"][rows]) and both["c"] == ["xy"] * len(rows)
            a, b = sorted(dice.integers(0, n, 2).tolist())
            step = int(dice.integers(1, 40))
            assert np.array_equal(image.read((slice(a, b, step), slice(1, 7, 2), 3)), truth["g/x"][a:b:step, 1:7:2, 3])
            assert np.array_equal(image[a:b:step, [4, 2, 2]], truth["g/x"][a:b:step][:, [4, 2, 2]])
            assert text[a:b:step] == truth["text"][a:b:step]
            assert np.array_equal(table["b", a:b], truth["table"]["b"][a:b])
            i = int(dice.integers(0, n))
            assert np.array_equal(image[i], truth["g/x"][i]) and text[i] == truth["text"][i]
            assert lists[i].tolist() == truth["list"][i]
            starts = dice.integers(0, n - 9, 5)
            crops = image.crops([[int(start), 2] for start in starts], (9, 3), dtype="float32")
            assert np.array_equal(crops, [truth["g/x"][start : start + 9, 2:5] for start in starts])
            pieces = label.ranges(starts, starts + 4)
            assert pieces.values.tolist() == np.concatenate([truth["label"][s : s + 4] for s in starts]).tolist()
            out = torch.zeros(len(rows), 8, 6, 3, dtype=torch.float32)
            image.read(rows, out=out)
            assert np.array_equal(out, truth["g/x"][rows])
    assert np.array_equal(torch.stack(list(image)), truth["g/x"])


def test_what_cannot_be_one(tmp_path, shards):
    paths, _ = shards
    others = {
        "shape": np.zeros((3, 8, 6, 4), "u1"),
        "type": np.zeros((3, 8, 6, 3), "i1"),
        "one": 5,
        "none": h5py.Empty("u1"),
    }
    with h5py.File(tmp_path / "other.h5", "w") as file:
        for name, value in others.items():
            file[name] = value
        file.create_dataset("enum", data=[0, 1], dtype=h5py.enum_dtype({"a": 0, "b": 1}))
        file.create_dataset("other", data=[0, 1], dtype=h5py.enum_dtype({"b": 0, "a": 1}))
    file, image = h5.File(tmp_path / "other.h5"), h5.File(paths[1])["g/x"]
    for name in others:
        with pytest.raises(ValueError, match="dataset 1 in .*other.h5 does not fit the first one"):
            h5.join([image, file[name]])
    with pytest.raises(ValueError, match="type"):
        h5.join([file["enum"], file["other"]])
    with pytest.raises(FileNotFoundError, match=r"1.h5: there is no dataset nothing"):
        h5.join(paths[1:], "nothing")
    with pytest.raises(FileNotFoundError):
        h5.join([*paths, "/nowhere.h5"], "label")
    for wrong in ([], "x.h5", 3, [3]):
        with pytest.raises((TypeError, ValueError)):
            h5.join(wrong, None if wrong == [] else "x")
    with pytest.raises(TypeError, match="join takes"):
        h5.join([image], "x")


def test_a_file_that_changes_later(tmp_path):
    for i in range(80):
        h5.save(tmp_path / f"{i}.h5", {"x": torch.full((3,), i)})
    joined = h5.join([tmp_path / f"{i}.h5" for i in range(80)], "x")
    h5.save(tmp_path / "79.h5", {"x": torch.full((3,), 1000)}, replace=True)
    assert joined[-1] == 1000
    (tmp_path / "77.h5").unlink()
    with pytest.raises(FileNotFoundError, match=r"77.h5"):
        joined[77 * 3]
    h5.save(tmp_path / "78.h5", {"x": torch.full((4,), 78)}, replace=True)
    with pytest.raises(OSError, match=r"78.h5 has changed"):
        joined[70 * 3 :: 8]


MANY = """
import sys, resource, torch, torchhdf5 as h5
resource.setrlimit(resource.RLIMIT_NOFILE, (200, 200))
paths = [f"{sys.argv[1]}/{i}.h5" for i in range(400)]
x, y = h5.join(paths, "x"), h5.join(paths, "y")
assert x[...].tolist() == [i for i in range(400) for _ in range(2)]
rows = torch.randperm(800)[:300]
assert torch.equal(x[rows], rows // 2) and y[rows] == [str(int(i) // 2) for i in rows]
assert [int(one["x"][0]) for one in h5.Each(paths)[:]] == list(range(400))
"""


def test_more_files_than_may_be_open(tmp_path):
    for i in range(400):
        h5.save(tmp_path / f"{i}.h5", {"x": torch.full((2,), i), "y": [str(i)] * 2})
    subprocess.run([sys.executable, "-c", MANY, tmp_path], check=True)
    assert resource.getrlimit(resource.RLIMIT_NOFILE)[0] != 200


@pytest.fixture
def episodes(tmp_path):
    lengths = [5, 12, 3, 20, 1, 9, 8]
    with h5py.File(tmp_path / "file.h5", "w") as file:
        for i, n in enumerate(lengths):
            file[f"data/demo_{i}/action"] = np.arange(n) + 100 * i
            file[f"data/demo_{i}/obs/x"] = np.arange(2 * n).reshape(n, 2) + 1000 * i
            file[f"data/demo_{i}/text"] = [f"{i}.{k}" for k in range(n)]
        file["all"] = np.concatenate([np.arange(n) + 100 * i for i, n in enumerate(lengths)])
    return lengths, h5.File(tmp_path / "file.h5")["data"], tmp_path / "file.h5"


@pytest.mark.parametrize("pad", [False, True])
@pytest.mark.parametrize(("window", "stride"), [(4, 1), (4, 3), (1, 1), (3, 5), (9, 2)])
def test_windows(episodes, window, stride, pad):
    lengths, group, path = episodes
    expected = []
    for i, n in enumerate(lengths):
        for start in range(0, n, stride):
            if start + window <= n or pad:
                expected.append([100 * i + min(k, n - 1) for k in range(start, start + window)])
    parts = [group[name] for name in group]
    options = {"window": window, "stride": stride, "pad": pad}
    samples = h5.Samples(
        action=[one["action"] for one in parts], x=[one["obs/x"] for one in parts], text=[one["text"] for one in parts],
        **options,
    )  # fmt: skip
    assert len(samples) == len(expected)
    assert [samples[i]["action"].tolist() for i in range(len(samples))] == expected
    batch = samples[:]
    assert batch["action"].tolist() == expected and batch["x"].shape == (len(expected), window, 2)
    assert batch["x"][:, :, 0].tolist() == [[10 * (k - k % 100) + 2 * (k % 100) for k in one] for one in expected]
    assert batch["text"] == [[f"{k // 100}.{k % 100}" for k in one] for one in expected]
    assert [one["action"].tolist() for one in samples.__getitems__([1, 0, -1])] == [expected[i] for i in (1, 0, -1)]
    with pytest.raises(IndexError):
        samples[len(samples)]
    batch = pickle.loads(pickle.dumps(samples))[torch.tensor([-1, 0])]
    assert batch["action"].tolist() == [expected[-1], expected[0]]
    flat = h5.Samples({"action": h5.File(path)["all"]}, ends=np.cumsum(lengths), **options)
    assert flat[:]["action"].tolist() == expected
    for shuffle in (True, False):
        seen = [one for batch in samples.batches(3, shuffle=shuffle, buffer=300) for one in batch["action"].tolist()]
        assert (sorted(seen) if shuffle else seen) == expected


def test_wrong_windows(episodes):
    _, group, _ = episodes
    parts = [group[name]["action"] for name in group]
    for options in ({"stride": 2}, {"pad": True}, {"window": 0}, {"window": 2, "ends": [5, 3]}):
        with pytest.raises(ValueError):
            h5.Samples(a=parts, **options)
    with pytest.raises(ValueError, match="parts of b and a"):
        h5.Samples(a=parts, b=parts[::-1], window=2)


def test_samples_of_different_shapes(tmp_path):
    values = {f"P{i}": torch.arange(i * 4.0).reshape(i, 4) for i in range(1, 9)}
    h5.save(tmp_path / "file.h5", {"set": values, "label": torch.arange(8), "pair": {"a": {"x": 1}, "b": {"x": 2}}})
    file = h5.File(tmp_path / "file.h5")
    each = h5.Each(file["set"])
    assert len(each) == 8 and torch.equal(each[2], values["P3"])
    assert [one.shape[0] for one in each[torch.tensor([7, 0, 0])]] == [8, 1, 1]
    assert each.read(3, dtype="int32").dtype == torch.int32
    assert [one["x"].item() for one in h5.Each(file, ["pair/b", "pair/a"])[:]] == [2, 1]
    samples = h5.Samples(x=each, label=file["label"], dtypes={"x": torch.float64})
    loader = torch.utils.data.DataLoader(samples, 3, shuffle=True, num_workers=2, collate_fn=list)
    seen = [sample for batch in loader for sample in batch]
    assert len(seen) == 8
    for sample in seen:
        assert torch.equal(sample["x"], values[f"P{sample['label'] + 1}"].double())
    batches = list(samples.batches(3))
    assert sorted(int(i) for batch in batches for i in batch["label"]) == list(range(8))
    assert all(len(one) == i + 1 for batch in batches for one, i in zip(batch["x"], batch["label"].tolist()))

    for i, value in enumerate(values.values()):
        h5.save(tmp_path / f"{i}.h5", {"slide": value, "label": i})
    paths = [tmp_path / f"{i}.h5" for i in range(8)]
    assert torch.equal(h5.Each(paths, "slide")[-1], values["P8"])
    assert h5.Each(paths, transform=lambda one: one["label"].item())[2:5] == [2, 3, 4]
    assert h5.Each(paths, "label", library=None)[1].dtype == "int64"
    with pytest.raises(FileNotFoundError, match="there is no"):
        h5.Each(paths, "nothing")[0]
    with pytest.raises(TypeError):
        h5.Each(str(paths[0]))
    with pytest.raises(TypeError):
        h5.Each(file, library="numpy")


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    path = tmp_path_factory.mktemp("packed") / "file.h5"
    with h5py.File(path, "w") as file:
        rows = np.arange(5003)
        file.create_dataset("x", data=np.repeat(rows, 50).reshape(-1, 50), chunks=(128, 20), compression="gzip")
        file["y"], file["text"] = rows, [str(i) for i in rows]
        lists = file.create_dataset("list", (5003,), dtype=h5py.vlen_dtype("i4"))
        for i in rows:
            lists[i] = [i] * (i % 3)
    return h5.File(path)


def numbers(batches):
    """The samples of each batch, all parts of which have to belong together."""
    found = []
    for batch in batches:
        rows = batch["y"].tolist()
        assert (batch["x"] == batch["y"][:, None]).all() and batch["text"] == [str(i) for i in rows]
        assert [one.tolist() for one in batch["list"]] == [[i] * (i % 3) for i in rows]
        found.append(rows)
    return found


def test_epochs(packed):
    samples = h5.Samples({name: packed[name] for name in packed})
    for buffer in (1, 300_000, 1 << 30):
        batches = samples.batches(64, seed=3, buffer=buffer)
        found = numbers(batches)
        assert len(found) == len(batches) == 79 and {len(one) for one in found} == {64, 5003 % 64}
        assert sorted(sum(found, [])) == list(range(5003)) and found[0] != sorted(found[0])
        assert numbers(batches) == found == numbers(samples.batches(64, seed=3, buffer=buffer))
        assert numbers(samples.batches(64, seed=4, buffer=buffer)) != found
        rest = samples.batches(64, seed=3, buffer=buffer, start=50)
        assert numbers(rest) == found[50:] and len(rest) == 29
        assert numbers(samples.batches(64, seed=3, buffer=buffer, start=80)) == []
        full = numbers(samples.batches(64, seed=3, buffer=buffer, drop_last=True))
        assert {len(one) for one in full} == {64} and len({i for one in full for i in one}) == 78 * 64
        in_order = numbers(samples.batches(64, shuffle=False, buffer=buffer))
        assert sum(in_order, []) == list(range(5003))
    # Rows of the same chunk are far from each other.
    chunks = [len({i // 128 for i in one}) for one in numbers(samples.batches(64, buffer=1 << 30))[:-1]]
    assert min(chunks) > 20
    half = h5.Samples(y=packed["y"], transform=lambda batch: batch["y"].sum())
    assert sum(half.batches(100)) == sum(range(5003))
    with pytest.raises(ValueError):
        samples.batches(0)
    stopped = iter(samples.batches(64))
    next(stopped)
    stopped.close()


def test_epochs_of_several_processes(packed):
    samples = h5.Samples({name: packed[name] for name in packed})
    for shuffle in (True, False):
        options = {"seed": 5, "buffer": 400_000, "shuffle": shuffle}
        shares = [samples.batches(32, share=(rank, 3), **options) for rank in range(3)]
        assert {len(share) for share in shares} == {5003 // 3 // 32}
        seen = [i for share in shares for one in numbers(share) for i in one]
        assert len(seen) == len(set(seen)) == 5003 // 3 // 32 * 32 * 3

    def load(workers, start):
        batches = samples.batches(64, seed=1, start=start, buffer=400_000)
        return numbers(torch.utils.data.DataLoader(batches, batch_size=None, num_workers=workers))

    for workers in (2, 3):
        found = load(workers, 0)
        assert len(found) == 79 and sorted(sum(found, [])) == list(range(5003))
        assert load(workers, 31) == found[31:]


def test_only_some_samples(packed, episodes):
    samples = h5.Samples({name: packed[name] for name in packed})
    dice = np.random.default_rng(0)
    order = dice.permutation(5003)
    valid, train = samples.only(torch.from_numpy(order[:1000].copy())), samples.only(order[1000:])
    assert (len(valid), len(train), len(samples)) == (1000, 4003, 5003)
    assert valid[:]["y"].tolist() == sorted(order[:1000].tolist())
    for part, expected in ((valid, np.sort(order[:1000])), (train, np.sort(order[1000:]))):
        for options in {"seed": 1}, {"shuffle": False}, {"buffer": 300_000}:
            batches = part.batches(64, **options)
            found = numbers(batches)
            assert len(found) == len(batches) and sorted(sum(found, [])) == expected.tolist()
        shares = [i for rank in range(2) for one in numbers(part.batches(32, share=(rank, 2))) for i in one]
        assert len(shares) == len(set(shares)) == len(expected) // 64 * 64 and set(shares) <= set(expected.tolist())
        some = dice.integers(-len(part), len(part), 20)
        assert part[some]["y"].tolist() == expected[some].tolist()
        assert part[-1]["y"] == expected[-1] and part[5:50:7]["y"].tolist() == expected[5:50:7].tolist()
        assert [int(one["y"]) for one in part.__getitems__([3, 1])] == [expected[3], expected[1]]
        with pytest.raises(IndexError):
            part[len(part)]
    loader = torch.utils.data.DataLoader(train.batches(64), batch_size=None, num_workers=2)
    assert sorted(sum(numbers(loader), [])) == np.sort(order[1000:]).tolist()
    # All ways to say which.
    odd = [i % 2 == 1 for i in range(5003)]
    for some in slice(1, None, 2), odd, np.array(odd), torch.tensor(odd), range(1, 5003, 2), slice(5001, None, -2):
        found = samples.only(some)
        assert found[:3]["y"].tolist() == [1, 3, 5] and len(found) == 2501
        again = found.only(slice(10, 20)).only([-1, 0])
        assert again[:]["y"].tolist() == [21, 39] and again[torch.tensor([False, True])]["y"].tolist() == [39]
    assert samples.only([])[:]["y"].tolist() == [] and list(samples.only([]).batches(4)) == []
    assert samples.only([0, 1])[:]["y"].tolist() == [0, 1]
    for wrong in [5003], [-5004], [True, False], np.ones(4, bool):
        with pytest.raises(IndexError):
            samples.only(wrong)
    # Windows.
    _, group, _ = episodes
    windows = h5.Samples(a=[group[name]["action"] for name in group], window=4, pad=True)
    some = windows.only([50, 3, 7])
    assert some[:]["a"].tolist() == [windows[i]["a"].tolist() for i in (3, 7, 50)]
    seen = [one for batch in some.batches(2, shuffle=False) for one in batch["a"].tolist()]
    assert seen == some[:]["a"].tolist()
