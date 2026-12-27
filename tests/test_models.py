"""Checkpoints and models of PyTorch, against what PyTorch itself does."""

import copy
import json
import math
import random

import h5py
import numpy as np
import pytest
import torch
from torch import nn
from torch.optim import lr_scheduler

import torchhdf5 as h5
from torchhdf5._whole import NOTES


def same(one, other, path="data"):
    """Everything has the same value, type and order."""
    if isinstance(one, torch.Tensor):
        assert isinstance(other, torch.Tensor), path
        assert (one.dtype, one.shape, one.layout) == (other.dtype, other.shape, other.layout), path
        one, other = (
            tensor.detach().to_dense() if tensor.layout != torch.strided else tensor for tensor in (one, other)
        )
        one, other = (tensor.detach().resolve_conj().resolve_neg().contiguous().reshape(-1) for tensor in (one, other))
        assert torch.equal(one.view(torch.uint8), other.view(torch.uint8)), path
    elif isinstance(one, dict):
        assert isinstance(other, dict) and list(one) == list(other), path
        assert list(map(type, one)) == list(map(type, other)), path
        for key in one:
            same(one[key], other[key], f"{path}/{key}")
    else:
        assert type(one) is type(other), path
        if isinstance(one, (list, tuple)):
            assert len(one) == len(other), path
            for number, (first, second) in enumerate(zip(one, other)):
                same(first, second, f"{path}/{number}")
        else:
            assert one == other or one != one and other != other, path


THINGS = {
    "lists": [[1, 2], [3, 4]],
    "tuples in a list": [(1, 2), (3, 4)],
    "lists in a tuple": ((1.0, 2.0), [3.0, 4.0]),
    "empty lists": [[], []],
    "texts": [["x", "y"], ["z", ""]],
    "tuples of texts": (("x",), ("y",)),
    "whole numbers and floats": [1, 2.5, 3],
    "betas": (0, 0.999),
    "bools": [True, False],
    "a number and a bool": [1, True],
    "large": [2**63, 2**64, -(2**70), [2**63, 1]],
    "strange": [float("nan"), math.inf, 1 + 2j],
    "bytes": [b"\xff\x00a", b""],
    "dice of Python": random.Random(3).getstate(),
    "dice of PyTorch": torch.get_rng_state(),
    "keys that are no names": {".": 1, "": 2, "..": 3, "a.": 4, None: 5, 2.5: 6, True: 7},
    "slashes": {"a/b": torch.ones(2), "c": 1},
    "slashes twice": {"a/b": torch.ones(2), "a": {"c": 1}},
    "numbers": {1: torch.ones(2), 2: {3: torch.ones(3)}},
    "many texts": {str(i): i for i in range(1500, 0, -1)},
    "many numbers": {i: i for i in range(1500, 0, -1)},
    "sizes": [torch.Size([]), torch.Size([3])],
    "nothing": [None, [], (), {}, "", [None]],
    "types": [torch.bfloat16, torch.device("cuda:1")],
    "losses": [torch.tensor(1.5), torch.tensor(2.5)],
    "floats of 8 bits": [torch.ones(2, 3).to(torch.float8_e5m2), torch.tensor(1.0).to(torch.float8_e4m3fn)],
    "no rows": torch.zeros(0, 3, dtype=torch.int8),
    "a view": torch.arange(12).reshape(3, 4).T,
    "conjugated": torch.tensor([1 + 2j]).conj(),
    "sparse": [
        torch.eye(3).to_sparse(),
        torch.eye(3).to_sparse_csr(),
        torch.eye(3).to_sparse_csc(),
        torch.eye(4).to_sparse_bsr((2, 2)),
    ],
    "ü€😀": "ü€😀",
}


@pytest.mark.filterwarnings("ignore:Sparse")
def test_everything_comes_back(tmp_path):
    path = tmp_path / "file.h5"
    h5.save(path, THINGS)
    same(THINGS, h5.load(path))
    for name, value in THINGS.items():
        same(value, h5.load(path, group=name), name)
    same(THINGS["numbers"][2], h5.load(path, group="/numbers/2/"))
    same(THINGS, h5.load(path, device="cpu"))


def test_what_has_no_place(tmp_path):
    path = tmp_path / "file.h5"
    named = torch.return_types.max((torch.ones(1), torch.zeros(1)))
    for value in [object(), len, {("a", 1): 2}, [1, {2}], named, torch.ones(2, device="meta")]:
        with pytest.raises(TypeError, match="^deep/x"):
            h5.save(path, {"deep": {"x": value}})
        assert not path.exists()
    with pytest.raises(TypeError, match="dict"):
        h5.save(path, [1, 2])


def test_strange_notes(tmp_path):
    """A file from somebody else gives an error at worst, and leads to nothing in PyTorch but types."""
    notes = [
        {"x": "dtype"},
        {"x": {"view": "load"}},
        {"x": "new"},
        {"y": "int"},
        {"x/y": "int"},
        {"x": {"sparse": "x"}},
    ]
    for note in [*notes, {"x": {"keys": [1]}}, {"x": {"levels": ["list"] * 5}}]:
        with h5.Writer(tmp_path / "file.h5", replace=True) as file:
            file["x"] = "load"
            file.set_attrs("/", {NOTES: json.dumps(note)})
        with pytest.raises((ValueError, KeyError, TypeError, AttributeError)):
            h5.load(tmp_path / "file.h5")


OPTIMIZERS = "SGD AdamW NAdam RAdam Adamax Adagrad Adadelta Adafactor RMSprop Rprop ASGD LBFGS"


def small():
    return nn.Sequential(nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8), nn.Flatten(), nn.Linear(8, 4))


@pytest.mark.parametrize("name", OPTIMIZERS.split())
def test_go_on_from_a_checkpoint(tmp_path, name):
    """What is trained after a break is the same as without one."""
    data = torch.randn(4, 2, 3, 3, 3)

    def train(model, optimizer, batches):
        for batch in batches:

            def loss(batch=batch):
                optimizer.zero_grad()
                loss = model(batch).square().sum()
                loss.backward()
                return loss

            optimizer.step(loss)

    model = small()
    optimizer = getattr(torch.optim, name)(model.parameters())
    train(model, optimizer, data[:2])
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": 2}
    h5.save(tmp_path / "file.h5", state)
    same(state, h5.load(tmp_path / "file.h5"))
    train(model, optimizer, data[2:])

    other = small()
    h5.load_model(other, tmp_path / "file.h5", group="model")
    optimizer = getattr(torch.optim, name)(other.parameters())
    optimizer.load_state_dict(h5.load(tmp_path / "file.h5", group="optimizer"))
    train(other, optimizer, data[2:])
    same(dict(model.state_dict()), dict(other.state_dict()))


def test_schedulers(tmp_path):
    optimizer = torch.optim.SGD(small().parameters(), 0.1)
    states = {
        "one": lr_scheduler.OneCycleLR(optimizer, 0.1, 100),
        "steps": lr_scheduler.MultiStepLR(optimizer, [3, 5]),
        "cosine": lr_scheduler.CosineAnnealingLR(optimizer, 5),
        "function": lr_scheduler.LambdaLR(optimizer, lambda epoch: 1.0),
        "plateau": lr_scheduler.ReduceLROnPlateau(optimizer),
        "chain": lr_scheduler.SequentialLR(
            optimizer, [lr_scheduler.ConstantLR(optimizer), lr_scheduler.ExponentialLR(optimizer, 0.9)], [3]
        ),
        "scaler": torch.amp.GradScaler("cpu"),
    }
    states = {name: scheduler.state_dict() for name, scheduler in states.items()}
    h5.save(tmp_path / "file.h5", states)
    same(states, h5.load(tmp_path / "file.h5"))


class Net(nn.Module):
    """The embedding is the last layer too."""

    def __init__(self):
        super().__init__()
        self.first = nn.Embedding(50, 16)
        self.body = nn.Sequential(nn.Conv2d(1, 16, 3), nn.BatchNorm2d(16))
        self.last = nn.Linear(16, 50, bias=False)
        self.last.weight = self.first.weight
        self.register_buffer("numbers", torch.arange(3))
        self.register_buffer("not saved", torch.ones(2), persistent=False)


@pytest.fixture
def net(tmp_path):
    net = Net()
    net.body(torch.randn(2, 1, 9, 9))
    h5.save_model(net, tmp_path / "net.h5")
    return net


def test_a_model(tmp_path, net):
    path, state = tmp_path / "net.h5", dict(net.state_dict())
    with h5py.File(path) as file:
        assert sorted(file) == sorted(state)
        assert file["last.weight"] == file["first.weight"]
        assert np.array_equal(file["body.0.weight"][()], state["body.0.weight"].numpy())
    assert path.stat().st_size < 1.6 * sum(tensor.nbytes for tensor in state.values())
    loaded = h5.load(path)
    assert loaded["last.weight"] is loaded["first.weight"]
    same(dict(sorted(state.items())), dict(sorted(loaded.items())))

    other = Net()
    weight, place = other.first.weight, other.first.weight.data_ptr()
    answer = h5.load_model(other, path)
    assert (answer.missing_keys, answer.unexpected_keys) == ([], [])
    assert other.first.weight is other.last.weight is weight and weight.data_ptr() == place
    same(state, dict(other.state_dict()))


def test_models_of_other_kinds(tmp_path, net):
    path, state = tmp_path / "net.h5", dict(net.state_dict())
    with torch.device("meta"):
        empty = Net()
    h5.load_model(empty, path)
    assert empty.first.weight is empty.last.weight and empty.first.weight.requires_grad
    same(state, dict(empty.state_dict()))

    half = Net().half()
    h5.load_model(half, path)
    assert torch.equal(half.first.weight, net.first.weight.half())

    last = Net().to(memory_format=torch.channels_last)
    h5.load_model(last, path)
    same(state, dict(last.state_dict()))

    lazy = nn.Sequential(nn.LazyLinear(3))
    known = nn.Sequential(nn.Linear(5, 3))
    h5.save_model(known, tmp_path / "known.h5")
    h5.load_model(lazy, tmp_path / "known.h5")
    same(dict(known.state_dict()), dict(lazy.state_dict()))


def test_weights_that_do_not_fit(tmp_path, net):
    """The same answers and errors as with load_state_dict."""
    path, state = tmp_path / "net.h5", net.state_dict()
    other = nn.Sequential(nn.Linear(2, 2))
    answers = [h5.load_model(other, path, strict=False), other.load_state_dict(state, strict=False)]
    assert answers[0].missing_keys == answers[1].missing_keys
    assert sorted(answers[0].unexpected_keys) == sorted(answers[1].unexpected_keys)
    with pytest.raises(RuntimeError, match="Missing key"):
        h5.load_model(other, path)
    h5.save(path, dict(state) | {"first.weight": torch.ones(3, 3)}, replace=True)
    with pytest.raises(RuntimeError, match=r"size mismatch for first.weight.*\[3, 3\]"):
        h5.load_model(Net(), path)
    with pytest.raises(ValueError, match="dataset"):
        h5.load_model(Net(), path, group="numbers")


def test_weights_in_groups(tmp_path, net):
    """Other programs make groups of the parts of a name."""
    with h5py.File(tmp_path / "file.h5", "w") as file:
        for name, tensor in net.state_dict().items():
            file["some/where/" + name.replace(".", "/")] = tensor.numpy()
    other = Net()
    h5.load_model(other, tmp_path / "file.h5", group="some/where")
    same(dict(net.state_dict()), dict(other.state_dict()))


class Extra(nn.Linear):
    def get_extra_state(self):
        return {"one": 1, "tensor": torch.ones(2), "tuple": (1, 2)}

    def set_extra_state(self, state):
        self.got = state


def test_more_than_tensors(tmp_path):
    models = [nn.Sequential(Extra(2, 2), nn.Linear(2, 2)) for _ in range(2)]
    h5.save_model(models[0], tmp_path / "file.h5")
    h5.load_model(models[1], tmp_path / "file.h5")
    same(models[0][0].get_extra_state(), models[1][0].got)
    same(dict(models[0][1].state_dict()), dict(models[1][1].state_dict()))


def test_many_names(tmp_path):
    model = nn.ModuleDict({f"layer{i}": nn.Linear(3, 3) for i in range(1500)})
    other = copy.deepcopy(model)
    for weight in other.parameters():
        nn.init.zeros_(weight)
    h5.save_model(model, tmp_path / "file.h5", compression="gzip")
    h5.load_model(other, tmp_path / "file.h5")
    same(dict(model.state_dict()), dict(other.state_dict()))
    same(dict(model.state_dict()), h5.load(tmp_path / "file.h5"))


def test_some_datasets(tmp_path):
    path = tmp_path / "file.h5"
    values = {f"{i % 7}/{i}": torch.full((i % 5 + 1, 3), float(i)) for i in range(400)}
    with h5py.File(path, "w") as file:
        for name, value in values.items():
            file[name] = value.numpy()
        file["other"] = file["3/3"]
        file["text"] = "text"
    file = h5.File(path)
    names = list(values)[::-3] + ["other", "3/3", "3/3"]
    found = file.load(names)
    assert list(found) == list(dict.fromkeys(names))
    assert all(torch.equal(tensor, values.get(name, values["3/3"])) for name, tensor in found.items())
    assert file["3"].load(["3"])["3"].tolist() == values["3/3"].tolist()
    out = {name: torch.zeros(values[name].shape, dtype=torch.float64) for name in list(values)[5:80]}
    assert file.load(out=out) is out
    assert all(torch.equal(tensor, values[name].double()) for name, tensor in out.items())
    with pytest.raises(KeyError, match="nothing"):
        file.load(["other", "nothing"])
    assert len(file.load(["3"])["3"]) == 57
    with pytest.raises(TypeError, match="3 is no dataset"):
        file.load(out={"3": torch.zeros(2)})
    with pytest.raises(ValueError, match="3/3: out has the shape"):
        file.load(out={"3/3": torch.zeros(2)})
    with pytest.raises(ValueError, match="C order"):
        file.load(out={"3/3": torch.zeros(3, 4).T})
    with pytest.raises(TypeError):
        file.load(["3/3"], out={"3/3": torch.zeros(4, 3)})
    paths = [path for path, _ in file.walk(all_names=True)]
    assert len(paths) == len(file.walk()) + 1 and {"other", "3/3"} <= set(paths)


def test_two_names(tmp_path):
    with h5.Writer(tmp_path / "file.h5") as file:
        file["late/one"] = torch.arange(5)
        file.link("early/other", "late/one")
        file["plain"] = 1
        with pytest.raises(ValueError, match="there is no dataset late in"):
            file.link("x", "late")
        with pytest.raises(ValueError, match="already"):
            file.link("plain", "late/one")
    with h5py.File(tmp_path / "file.h5", "r+") as file:
        assert file["early/other"] == file["late/one"]
        assert h5py.h5o.get_info(file["late/one"].id).rc == 2
        # The library counts the names when it takes one away.
        del file["late/one"]
        assert file["early/other"][()].tolist() == [0, 1, 2, 3, 4]


def test_names_keep_their_order(tmp_path):
    """Also those that lead to the same tensor, wherever its other names are."""
    a, b, c = torch.rand(3), torch.rand(4), torch.rand(5)
    tree = {"z": {"y": a, "x": b, "w": a, "v": c}, "b": a, "a": {"c": c, "b": b, "a": torch.rand(2)}}
    h5.save(tmp_path / "tree.h5", tree)
    loaded = h5.load(tmp_path / "tree.h5")
    same(tree, loaded)
    assert [list(loaded), list(loaded["z"]), list(loaded["a"])] == [list("zba"), list("yxwv"), list("cba")]
    assert loaded["z"]["w"] is loaded["b"] is loaded["z"]["y"]
