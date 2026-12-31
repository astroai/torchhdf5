"""Tensors on a GPU. On a computer without one, a stand-in takes its place that is as slow as it may be."""

import contextlib
import itertools
import pickle
import threading
import time

import jax
import numpy as np
import pytest
import torch

import torchhdf5 as h5
from systems import IS_REPLACED, not_on_windows
from test_changing import answer_of


class StandIn:
    """What PyTorch has for a GPU, as far as we use it.

    A copy that nobody has to wait for is only made when somebody waits for an event that comes after it. Until then the
    numbers are wrong, and what is written to the pinned memory too early changes them.
    """

    def __init__(self):
        self.lock, self.waiting, self.done, self.brought, self.small = threading.RLock(), [], 0, 0, 0
        empty, to = torch.empty, torch.Tensor.to
        gpu = self

        class Tensor(torch.Tensor):
            def copy_(self, other, non_blocking=False):
                if not non_blocking:
                    return super().copy_(other)
                assert gpu.on.stream == "for copies"
                with gpu.lock:
                    gpu.waiting.append((self.as_subclass(torch.Tensor), other))
                return self

            @property
            def device(self):
                return torch.device("cuda", 0)

            def record_stream(self, stream):
                assert stream == "of the caller"

        class Event:
            until = 0

            def record(self, stream):
                assert stream == "for copies"
                with gpu.lock:
                    self.until = gpu.done + len(gpu.waiting)

            def synchronize(self):
                with gpu.lock:
                    while gpu.done < self.until:
                        to, other = gpu.waiting.pop(0)
                        to.copy_(other)
                        gpu.done += 1

        def make(*shape, device=None, pin_memory=False, **others):
            made = empty(*shape, **others)
            if not str(device).startswith("cuda"):
                return made
            assert gpu.on.stream == "for copies"
            gpu.brought += 1
            made.view(-1).view(torch.uint8).fill_(1)
            return made.as_subclass(Tensor)

        def move(tensor, device):
            assert device == torch.device("cuda") or device == torch.device("cuda", 0)
            gpu.small += 1
            return to(tensor, "cpu", copy=True).as_subclass(Tensor)

        @contextlib.contextmanager
        def on_stream(stream):
            assert stream == "for copies" and not hasattr(self.on, "stream")
            self.on.stream = stream
            yield
            del self.on.stream

        self.empty, self.Event, self.stream, self.on, self.to = make, Event, on_stream, threading.local(), move


@pytest.fixture
def gpu(monkeypatch):
    if torch.cuda.is_available():
        yield None
        return
    gpu = StandIn()
    monkeypatch.setattr(torch, "empty", gpu.empty)
    monkeypatch.setattr(torch.Tensor, "to", gpu.to)
    monkeypatch.setattr(torch.cuda, "Event", gpu.Event)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: "of the caller")
    monkeypatch.setattr(torch.cuda, "Stream", lambda device: "for copies")
    monkeypatch.setattr(torch.cuda, "stream", gpu.stream)
    h5._native._give_back()
    yield gpu
    h5._native._give_back()


def on_cpu(there):
    return there.cpu() if torch.cuda.is_available() else there.as_subclass(torch.Tensor)


def same(there, here):
    if isinstance(here, dict):
        assert list(there) == list(here)
        for name in here:
            same(there[name], here[name])
    elif isinstance(here, torch.Tensor):
        assert there.device.type == "cuda" and here.device.type == "cpu"
        there = on_cpu(there)
        assert there.dtype == here.dtype and torch.equal(there, here)
    elif isinstance(here, h5.Ragged):
        same(there.values, here.values)
        same(there.offsets, here.offsets)
    else:
        assert there == here


@pytest.fixture(scope="module")
def path(tmp_path_factory):
    """Datasets that are larger than a piece for the GPU, and others that are not worth one."""
    path = tmp_path_factory.mktemp("device") / "data.h5"
    noise = torch.Generator().manual_seed(1)
    large = torch.randint(-3000, 3000, (2600, 700, 5), dtype=torch.int16, generator=noise)
    with h5.Writer(path) as file:
        file.write("flat", large)
        file.write("chunks", large, chunks=(300, 100, 5))
        file.write("gzip", large, chunks=(64, 700, 5), compression="gzip", level=1)
        file.write("floats", torch.rand(700, 900, generator=noise))
        file.write("small", torch.arange(1000))
        file.write("one", torch.tensor(2.5, dtype=torch.float64))
        file.write("texts", ["one", "two"])
        file.write("lists", h5.Ragged(torch.arange(4), torch.tensor([0, 3, 3, 4])))
        file.write("empty", torch.ones(0, 3))
    return path


@pytest.mark.parametrize("threads", [1, 3])
def test_selections(gpu, path, threads):
    here, there = h5.File(path), h5.File(path, device="cuda")
    everything = slice(None)
    rows = torch.randperm(2600)[:900]
    for name in ("flat", "chunks", "gzip"):
        for key in [everything, slice(3, 2500), slice(1, 2600, 2), (everything, slice(10, 690)), rows, 7, (7, 3, 2)]:
            wanted = here[name].read(key, threads=threads)
            same(there[name].read(key, threads=threads), wanted)
        same(there[name].read(dtype="float32", threads=threads), here[name].read(dtype="float32"))
        same(there[name].crops([[4, 5], [2000, 60]], (300, 600)), here[name].crops([[4, 5], [2000, 60]], (300, 600)))
    for name in ("floats", "small", "one", "texts", "lists", "empty"):
        same(there[name][...], here[name][...])
    if gpu:
        assert gpu.brought and gpu.small and not gpu.waiting


def test_a_large_file_comes_in_pieces(gpu, path):
    """There is never much more than some chunks in the memory of this computer."""
    there = h5.File(path, device="cuda", cache=False)
    here = h5.File(path)
    same(there["gzip"].read(threads=1), here["gzip"][...])


def test_whole_files(gpu, path, tmp_path):
    same(h5.File(path, device="cuda").load(), h5.File(path).load())
    same(h5.File(path, device="cuda:0").load(["gzip", "small"]), h5.File(path).load(["gzip", "small"]))
    tree = {"model": {"a": torch.rand(1200, 1000), "b": torch.arange(5)}, "steps": 7, "rates": [0.5, 0.25], "name": "x"}
    tree["again"] = tree["model"]["a"]
    h5.save(tmp_path / "tree.h5", tree)
    loaded = h5.load(tmp_path / "tree.h5", device="cuda")
    same(loaded, tree)
    assert loaded["again"] is loaded["model"]["a"]
    same(h5.load(tmp_path / "tree.h5", group="model/a", device="cuda"), tree["model"]["a"])


def test_models(gpu, tmp_path):
    model = torch.nn.Sequential(torch.nn.Linear(600, 700), torch.nn.BatchNorm1d(700), torch.nn.Linear(700, 3))
    h5.save_model(model, tmp_path / "model.h5")
    with torch.device("meta"):
        new = torch.nn.Sequential(torch.nn.Linear(600, 700), torch.nn.BatchNorm1d(700), torch.nn.Linear(700, 3))
    h5.load_model(new, tmp_path / "model.h5", device="cuda")
    for name, tensor in model.state_dict().items():
        there = new.get_parameter(name) if "running" not in name and "num" not in name else new.get_buffer(name)
        assert there.device.type == "cuda" or gpu
        assert torch.equal(there.detach().cpu().as_subclass(torch.Tensor), tensor)
    if torch.cuda.is_available():
        new = new.double()
        h5.load_model(new, tmp_path / "model.h5")
        assert all(
            torch.equal(new.state_dict()[name].cpu(), tensor) for name, tensor in model.double().state_dict().items()
        )


def test_samples_and_joined_datasets(gpu, path):
    here, there = h5.File(path), h5.File(path, device="cuda")
    samples = h5.Samples(image=there["gzip"], number=there["chunks"])
    batches = list(samples.batches(100, seed=3))
    expected = list(h5.Samples(image=here["gzip"], number=here["chunks"]).batches(100, seed=3))
    for batch, one in zip(batches, expected, strict=True):
        same(batch, one)
    both = h5.join([path, path], "gzip", device="cuda")
    same(both[2000:3000], torch.cat([here["gzip"][2000:], here["gzip"][:400]]))
    each = h5.Each([path, path], "floats", device="cuda")
    same(each[1], here["floats"][...])


def test_other_processes_get_the_same_device(path):
    file = h5.File(path, device="cuda:1")
    for thing in (file, file["flat"], h5.join([path], "flat", device="cuda:1")):
        source, *others = thing.__reduce__()[1]
        assert ("torch", "cuda:1") in others
    assert pickle.loads(pickle.dumps(h5.File(path, device="cpu")))["one"][()].device.type == "cpu"


def test_which_devices_there_are(path):
    with pytest.raises(TypeError, match="tensors of PyTorch and arrays of JAX"):
        h5.File(path, library="numpy", device="cuda")
    with pytest.raises(RuntimeError):
        h5.File(path, device="somewhere")
    assert h5.File(path, device="cpu")["flat"][0].device.type == "cpu"
    assert h5.File(path, device="meta")["small"][...].device.type == "meta"


def same_in_jax(there, here, device):
    if isinstance(here, dict):
        assert list(there) == list(here)
        for name in here:
            same_in_jax(there[name], here[name], device)
    elif isinstance(here, jax.Array):
        assert there.devices() == {device} and there.dtype == here.dtype and np.array_equal(there, here)
    elif isinstance(here, h5.Ragged):
        same_in_jax(there.values, here.values, device)
        same_in_jax(there.offsets, here.offsets, device)
    else:
        assert there == here


@jax.enable_x64(True)
def test_devices_of_jax(path, tmp_path):
    """Names, devices and shardings of JAX, for single datasets, whole files, samples, and in other processes."""
    second, names = jax.devices()[1], ["flat", "chunks", "gzip", "floats", "texts", "lists", "empty"]
    here = h5.File(path, library="jax")
    for device in ("cpu:1", second, jax.sharding.make_single_device_sharding(second)):
        there = h5.File(path, library="jax", device=device)
        for name in names:
            same_in_jax(there[name][...], here[name][...], second)
        same_in_jax(there["gzip"][[5, 2, 2000], 3:50], here["gzip"][[5, 2, 2000], 3:50], second)
        same_in_jax(there["gzip"].crops([[4, 5]], (30, 60)), here["gzip"].crops([[4, 5]], (30, 60)), second)
        same_in_jax(there["flat"].ranges([1, 9], [4, 11]), here["flat"].ranges([1, 9], [4, 11]), second)
        same_in_jax(there.load(names), here.load(names), second)
    there = h5.File(path, library="jax", device=second)
    same_in_jax(pickle.loads(pickle.dumps(there))["flat"][...], here["flat"][...], second)
    batches = [h5.Samples(image=file["gzip"], number=file["chunks"]).batches(900, seed=3) for file in (there, here)]
    for batch, wanted in zip(*batches, strict=True):
        same_in_jax(batch, wanted, second)
    both = [h5.join([path, path], "gzip", library="jax", device=device)[2000:3000] for device in ("cpu:1", None)]
    same_in_jax(*both, second)

    rows = jax.sharding.NamedSharding(jax.make_mesh((2,), ("rows",)), jax.sharding.PartitionSpec("rows"))
    spread = h5.File(path, library="jax", device=rows)
    parts = spread["gzip"][:]
    assert parts.sharding == rows and np.array_equal(parts, here["gzip"][:])
    with pytest.raises(TypeError, match="only known in this process"):
        pickle.dumps(spread)
    # What is on another device, or on several, can be written too, and say where to read.
    with h5.File(tmp_path / "back.h5", "w") as file:
        file["second"], file["parts"] = there["gzip"][:], parts
        assert (file["second"][:] == file["parts"][:]).all()
    wanted = jax.device_put(jax.numpy.array([7, 3]), second)
    assert (here["flat"][wanted] == here["flat"][[7, 3]]).all()


def test_what_jax_does_not_have(path):
    """Nothing is made shorter without a word, and nobody has to read all of it to hear that."""
    file = h5.File(path, library="jax")
    with pytest.raises(TypeError, match="jax_enable_x64"):
        file["one"][()]
    assert file["one"].read(dtype="float32") == 2.5
    with pytest.raises(ValueError, match="there is no device cpu:7"):
        h5.File(path, library="jax", device="cpu:7")
    with pytest.raises(TypeError, match="a device of JAX is a name"):
        h5.File(path, library="jax", device=3)


def test_dlpack_says_where_tensors_are(gpu, path):
    assert h5.File(path)["flat"].__dlpack_device__() == (1, 0)
    assert h5.File(path, device="cuda")["flat"].__dlpack_device__()[0] in (2, 10)
    assert h5.File(path, library="jax", device="cpu:1")["flat"].__dlpack_device__()[0] == 1


@not_on_windows("Windows only tells that a file has changed when the other program closes it")
def test_a_file_that_changes_meanwhile(gpu, tmp_path):
    path, versions = tmp_path / "now.h5", []
    for number in (1, 2):
        with h5.Writer(path, replace=True) as file:
            file.write("flat", torch.full((3000, 1000), number, dtype=torch.float32))
            file.write("chunks", torch.full((3000, 1000), number, dtype=torch.float32), chunks=(50, 1000))
            for i in range(20 * number):
                file.write(f"group/{number} {i}", torch.full((10,), number))
        versions.append(path.read_bytes())
    is_done = threading.Event()

    begin = time.monotonic()

    def write():
        with open(path, "r+b", buffering=0) as file:
            for i in itertools.cycle(range(8)):
                if IS_REPLACED:
                    (tmp_path / "new.h5").write_bytes(versions[i % 2])
                    (tmp_path / "new.h5").replace(path)
                else:
                    file.seek(0)
                    file.write(versions[i % 2])
                # A computer with much to do needs longer breaks.
                if is_done.wait(0.001 * i * max(1, 10 * (time.monotonic() - begin - 5))):
                    return

    def look():
        with h5.File(path, device="cuda") as file:
            numbers = {tuple(on_cpu(file[name][:]).unique().tolist()) for name in ("flat", "chunks")}
            return numbers, file.load()

    writer = threading.Thread(target=write)
    writer.start()
    try:
        found, loaded = set(), set()
        while (spent := time.monotonic() - begin) < 2 or ((len(found) < 2 or len(loaded) < 2) and spent < 60):
            answer = answer_of(look)
            if answer is None:
                continue
            numbers, everything = answer
            found |= numbers
            values = [everything["flat"], everything["chunks"], *everything["group"].values()]
            values = {number for tensor in values for number in on_cpu(tensor).unique().tolist()}
            loaded.add((*values, *{name[0] for name in everything["group"]}, len(everything["group"])))
    finally:
        is_done.set()
        writer.join()
    assert found == {(1,), (2,)} and loaded == {(1, "1", 20), (2, "2", 40)}
