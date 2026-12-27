"""Weights of Keras, in all of its formats, in layers of PyTorch: both have to compute the same."""

import os

import numpy as np
import pytest
import torch
from torch import nn

import torchhdf5 as h5

os.environ["KERAS_BACKEND"] = "torch"
keras = pytest.importorskip("keras")
layers = keras.layers

LAYERS = {
    "dense": (lambda: layers.Dense(3), (5,), lambda: nn.Linear(5, 3)),
    "no bias": (lambda: layers.Dense(3, use_bias=False), (5,), lambda: nn.Linear(5, 3, bias=False)),
    "conv1d": (lambda: layers.Conv1D(4, 3), (9, 2), lambda: nn.Conv1d(2, 4, 3)),
    "conv2d": (lambda: layers.Conv2D(4, (3, 2), strides=2), (9, 9, 2), lambda: nn.Conv2d(2, 4, (3, 2), 2)),
    "conv3d": (lambda: layers.Conv3D(4, 2), (5, 5, 5, 2), lambda: nn.Conv3d(2, 4, 2)),
    "groups": (lambda: layers.Conv2D(6, 3, groups=2), (9, 9, 4), lambda: nn.Conv2d(4, 6, 3, groups=2)),
    "depthwise": (
        lambda: layers.DepthwiseConv2D(3, depth_multiplier=2),
        (9, 9, 4),
        lambda: nn.Conv2d(4, 8, 3, groups=4),
    ),
    "transposed": (lambda: layers.Conv2DTranspose(4, 3), (6, 6, 2), lambda: nn.ConvTranspose2d(2, 4, 3)),
    "batches": (lambda: layers.BatchNormalization(), (7, 7, 3), lambda: nn.BatchNorm2d(3, eps=1e-3)),
    "layers": (lambda: layers.LayerNormalization(), (6, 5), lambda: nn.LayerNorm(5, eps=1e-3)),
    "groups of channels": (lambda: layers.GroupNormalization(2), (6, 6, 4), lambda: nn.GroupNorm(2, 4, eps=1e-3)),
    "prelu": (lambda: layers.PReLU(shared_axes=[1]), (6, 4), lambda: nn.PReLU(4)),
    "embedding": (lambda: layers.Embedding(10, 4), (6,), lambda: nn.Embedding(10, 4)),
    "lstm": (lambda: layers.LSTM(4, return_sequences=True), (6, 3), lambda: nn.LSTM(3, 4, batch_first=True)),
    "gru": (lambda: layers.GRU(4, return_sequences=True), (6, 3), lambda: nn.GRU(3, 4, batch_first=True)),
    "simple": (lambda: layers.SimpleRNN(4, return_sequences=True), (6, 3), lambda: nn.RNN(3, 4, batch_first=True)),
    "both ways": (
        lambda: layers.Bidirectional(layers.LSTM(4, return_sequences=True)),
        (6, 3),
        lambda: nn.LSTM(3, 4, batch_first=True, bidirectional=True),
    ),
    "both ways gru": (
        lambda: layers.Bidirectional(layers.GRU(4, return_sequences=True)),
        (6, 3),
        lambda: nn.GRU(3, 4, batch_first=True, bidirectional=True),
    ),
}


def answer(module, value):
    """What a module of PyTorch makes of a value whose last axis has the channels, as Keras has them."""
    is_image = isinstance(module, (nn.modules.conv._ConvNd, nn.modules.batchnorm._NormBase, nn.GroupNorm, nn.PReLU))
    if is_image:
        value = value.movedim(-1, 1)
    value = module(value)
    value = value[0] if isinstance(value, tuple) else value
    return value.movedim(1, -1) if is_image else value


def shake(model):
    """Other weights than those at the beginning, which are zeros and ones for many layers."""
    dice = np.random.default_rng(0)
    model.set_weights([dice.uniform(0.1, 0.9, one.shape).astype("f4") for one in model.get_weights()])


@pytest.mark.parametrize("name", LAYERS)
@pytest.mark.parametrize("ending", [".weights.h5", ".h5", ".keras"])
@pytest.mark.filterwarnings("ignore")
def test_layers(tmp_path, name, ending):
    layer, shape, module = LAYERS[name]
    given = keras.Input(shape, dtype="int32" if name == "embedding" else None)
    model = keras.Model(given, layer()(given))
    shake(model)
    path = tmp_path / f"model{ending}"
    (model.save_weights if ending == ".weights.h5" else model.save)(path)
    ours = nn.ModuleDict({"only": module()}).eval()
    answers = h5.load_keras(ours, path, {"only": next(iter(h5.keras_layers(path))).split("/")[0]})
    assert answers.missing_keys == answers.unexpected_keys == []
    value = torch.randint(0, 10, (2, *shape)) if name == "embedding" else torch.rand(2, *shape)
    expected = model(value, training=False)
    assert torch.allclose(answer(ours["only"], value), expected, atol=1e-5), name


@pytest.mark.parametrize("ending", [".weights.h5", ".h5"])
@pytest.mark.filterwarnings("ignore")
def test_attention(tmp_path, ending):
    given = keras.Input((6, 8))
    model = keras.Model(given, layers.MultiHeadAttention(2, 4)(given, given))
    shake(model)
    path = tmp_path / f"model{ending}"
    (model.save_weights if ending == ".weights.h5" else model.save)(path)
    ours = nn.ModuleDict({"multi_head_attention": nn.MultiheadAttention(8, 2, batch_first=True)}).eval()
    h5.load_keras(ours, path, {"multi_head_attention": next(iter(h5.keras_layers(path))).split("/")[0]})
    value = torch.rand(3, 6, 8)
    ours = ours["multi_head_attention"](value, value, value)[0]
    assert torch.allclose(ours, model(value), atol=1e-5)


class Net(nn.Module):
    def __init__(self, width=4):
        super().__init__()
        self.first = nn.Conv2d(3, width, 3)
        self.norm = nn.BatchNorm2d(width, eps=1e-3)
        self.body = nn.Sequential(nn.ReLU(), nn.Conv2d(width, width, 3, bias=False))
        self.last = nn.Linear(width, 2)

    def forward(self, value):
        return self.last(self.body(self.norm(self.first(value))).mean((2, 3)))


@pytest.fixture(scope="module")
def net(tmp_path_factory):
    model = keras.Sequential(
        [
            layers.Input((9, 9, 3)),
            layers.Conv2D(4, 3, name="first"),
            layers.BatchNormalization(name="norm"),
            layers.ReLU(),
            layers.Conv2D(4, 3, use_bias=False, name="second"),
            layers.GlobalAveragePooling2D(),
            layers.Dropout(0.5),
            layers.Dense(2, name="last"),
        ]
    )
    shake(model)
    model.compile("adam", "mse")
    model.fit(np.random.rand(8, 9, 9, 3), np.random.rand(8, 2), verbose=0)
    folder = tmp_path_factory.mktemp("net")
    model.save(folder / "net.h5"), model.save(folder / "net.keras"), model.save_weights(folder / "net.weights.h5")
    return model, folder


@pytest.mark.filterwarnings("ignore")
def test_a_model(net):
    model, folder = net
    value = torch.rand(5, 9, 9, 3)
    expected = model(value, training=False)
    own = ["first", "norm", "body.1", "last"]
    for name in ("net.h5", "net.keras"):
        found = h5.keras_layers(folder / name)
        assert len(found) == 4 and [len(weights) for weights in found.values()] == [2, 4, 1, 2]
        ours = Net().eval()
        h5.load_keras(ours, folder / name, dict(zip(own, found)))
        assert torch.allclose(ours(value.movedim(-1, 1)), expected, atol=1e-5)
    ours = Net().eval()
    h5.load_keras(ours, folder / "net.h5", {"body.1": "second"})
    assert torch.allclose(ours(value.movedim(-1, 1)), expected, atol=1e-5)
    names = {"first": "conv2d", "norm": "batch_normalization", "body.1": "conv2d_1", "last": "dense"}
    assert sorted(h5.keras_layers(folder / "net.weights.h5")) == sorted(names.values())
    ours = Net().eval()
    h5.load_keras(ours, folder / "net.weights.h5", names.get)
    assert torch.allclose(ours(value.movedim(-1, 1)), expected, atol=1e-5)


def test_what_does_not_fit(net):
    _, folder = net
    path, ours = folder / "net.h5", Net()
    before = [weight.clone() for weight in ours.parameters()]
    with pytest.raises(
        RuntimeError, match=r"nothing for body.1.weight. And the model has no place for .*second/kernel"
    ):
        h5.load_keras(ours, path)
    with pytest.raises(KeyError, match="third"):
        h5.load_keras(ours, path, {"body.1": "third"})
    with pytest.raises(RuntimeError, match=r"first.weight has the shape \(5, 3, 3, 3\)"):
        h5.load_keras(Net(5), path, {"body.1": "second"})
    with pytest.raises(RuntimeError, match="first.weight"):
        h5.load_keras(ours, path, {"body.1": "second", "first": "last", "last": "first"})
    assert all(map(torch.equal, ours.parameters(), before))
    answer = h5.load_keras(ours, path, strict=False)
    assert answer.missing_keys == ["body.1.weight"] and len(answer.unexpected_keys) == 1
    with torch.device("meta"), pytest.raises(RuntimeError, match="to_empty"):
        h5.load_keras(Net(), path, {"body.1": "second"})


def test_names_of_other_programs(tmp_path):
    """As the models of Hugging Face for TensorFlow have them."""
    dense, table = torch.rand(4, 6), torch.rand(9, 4)
    start = "bert/tf_bert_model/bert/encoder/layer_._"
    tree = {f"{start}{i}/output/dense": {"kernel:0": dense + i, "bias:0": torch.rand(6)} for i in range(12)}
    tree["bert/tf_bert_model/bert/shared"] = {"weight:0": table}
    with h5.Writer(tmp_path / "tf_model.h5") as file:
        for group, weights in tree.items():
            for name, weight in weights.items():
                file[f"{group}/{name}"] = weight
        file.set_attrs("/", {"layer_names": ["bert"]})
    model = nn.Module()
    model.shared, model.encoder = nn.Embedding(9, 4), nn.Module()
    model.encoder.layer = nn.ModuleList(
        nn.ModuleDict({"output": nn.ModuleDict({"dense": nn.Linear(4, 6)})}) for _ in range(12)
    )
    model.head = nn.Linear(4, 9, bias=False)
    model.head.weight = model.shared.weight
    h5.load_keras(model, tmp_path / "tf_model.h5")
    assert torch.equal(model.head.weight, table)
    for i, layer in enumerate(model.encoder.layer):
        assert torch.equal(layer["output"]["dense"].weight.T, dense + i)
    places = [f"bert/encoder/layer/{i}/output/dense" for i in range(12)]
    assert list(h5.keras_layers(tmp_path / "tf_model.h5")) == [*places, "bert/shared"]
    with pytest.raises(RuntimeError, match="can be each of these layers"):
        h5.load_keras(nn.ModuleDict({"dense": nn.Linear(4, 6)}), tmp_path / "tf_model.h5")
