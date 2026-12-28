"""Weights that Keras has written, into a model of PyTorch with the same layers."""

import json
import os
import re
import zipfile
from itertools import groupby

from ._native import Dataset, File, _steadily

# What a file has beside the weights of layers.
OTHERS = {"optimizer", "optimizer_weights", "metrics", "seed_generator", "compile_metrics", "loss_tracker"}
# In which order Keras numbers the weights of a layer. Files of Keras 3 have nothing but these numbers.
KERNEL, NORM, CELL = ("kernel", "bias"), ("gamma", "beta"), ("kernel", "recurrent_kernel", "bias")


def load_keras(model, path, names=None, *, strict=True, threads=None, **options):
    """Reads weights that Keras has written into a model of PyTorch, and turns their axes the way that PyTorch has them.

    `path` is a `.weights.h5`, `.h5` or `.keras` file of any version of Keras, or a `tf_model.h5` of Hugging Face. The
    model has the same layers as the one of Keras. A module gets the layer whose name is the same, or ends with it:
    "encoder.layer.0.dense" is the layer "bert/encoder/layer_._0/dense". `names` says it for all others, as a dict with
    the names of modules and of layers, or a function that makes one of the other. `keras_layers` lists the layers.

    It knows dense and convolutional layers, also transposed, grouped and depthwise ones, the normalizations of batches,
    layers and groups, embeddings, attention, PReLU, and LSTM, GRU and simple recurrent layers, also in both directions.
    The weights of other modules have to have the same names and shapes in both.

    With `strict`, it is an error if a weight of the model is missing, or one of the file is left over. The answer lists
    both. Nothing is written to the model before all shapes are checked. `options` are those of `File`.

    Not everything that a layer does is in its weights. Unless somebody has changed that, `eps` is 0.001 in Keras for
    normalizations, and 0.00001 in PyTorch, and with a stride of 2, "same" adds zeros only behind an image of even size.
    """
    import torch

    file, order = opened(path, options)
    planned = None

    def work():
        nonlocal planned
        planned = plan_for(torch, model, Layers(file, order), names, strict)
        return file.load(planned[-1], threads=threads)

    values = _steadily([file], work)
    plan, missing, left, _ = planned
    ready = {}
    for key, (own, sources, change) in plan.items():
        value = change(*(values[source] for source in sources))
        if value.shape != own.shape:
            shapes = ", ".join(f"{source} {tuple(values[source].shape)}" for source in sources)
            raise RuntimeError(f"{key} has the shape {tuple(own.shape)}, and that does not fit {shapes}")
        ready[key] = value
    if any(own.is_meta for own, *_ in plan.values()):
        raise RuntimeError("the model has no memory yet. Call model.to_empty(device=...) before")
    with torch.no_grad():
        for key, value in ready.items():
            plan[key][0].copy_(value)
    return torch.nn.modules.module._IncompatibleKeys(missing, left)


def plan_for(torch, model, layers, names, strict):
    """For each weight of a model its tensor, which datasets it gets, and what makes the weight of them. Then the weights that
    nothing is there for, the datasets that have no place, and all that are needed."""
    find = names if callable(names) else (names or {}).get
    plan, missing, known, done = {}, [], set(), set()
    for name, module in model.named_modules():
        if any(name.startswith(above + ".") for above in done):
            continue
        wanted = {
            f"{name}.{key}".lstrip("."): own
            for key, own in [*module._parameters.items(), *module._buffers.items()]
            if own is not None and key not in module._non_persistent_buffers_set and key != "num_batches_tracked"
        }
        is_attention = isinstance(module, torch.nn.MultiheadAttention)
        if not wanted:
            continue
        layer = layers.find(find(name) or name, is_given=bool(find(name)))
        if layer is None:
            missing += [key for key, own in wanted.items() if id(own) not in known]
            continue
        if is_attention:
            done.add(name)
        for key, (sources, change) in converter(torch, module, layer, name).items():
            own = getattr(module, key) if "." not in key else module.get_parameter(key)
            wanted.pop(full := f"{name}.{key}".lstrip("."), None)
            known.add(id(own))
            plan[full] = (own, sources, change)
        missing += [key for key, own in wanted.items() if id(own) not in known]
    missing = [key for key in missing if id(dict(model.state_dict(keep_vars=True)).get(key)) not in known]
    used = {source for _, sources, _ in plan.values() for source in sources}
    left = [path for path in layers.paths if path not in used]
    if strict and (missing or left):
        lines = [f"the file has nothing for {', '.join(missing)}"] if missing else []
        lines += [f"the model has no place for {', '.join(left)}"] if left else []
        raise RuntimeError(". And ".join(lines) + ". `names` can say which layer a module gets")
    return plan, missing, left, sorted(used)


def keras_layers(path, **options):
    """The layers with weights in a file of Keras, each with the shapes of its weights.

    They come in the order of the model, if the file knows it, and otherwise those of the same kind come in their order.
    So the names of two models that have the same layers can be put together:

    >>> names = dict(zip(["conv1", "conv2", "fc"], h5.keras_layers("model.weights.h5")))
    >>> h5.load_keras(model, "model.weights.h5", names)
    """
    file, order = opened(path, options)
    layers = _steadily([file], lambda: Layers(file, order))
    found = {}
    for place, weight, path in layers.weights:
        found.setdefault("/".join(place), {})[weight] = layers.shapes[path]
    return found


def opened(path, options):
    """The file with the weights, and the names of the layers in the order of the model, if that is there."""
    if not isinstance(path, (str, os.PathLike)) or not zipfile.is_zipfile(path):
        return File(path, **options), []
    with zipfile.ZipFile(path) as archive:
        config = json.loads(archive.read("config.json"))["config"]
        order, seen = [], {}
        for layer in config.get("layers", ()):
            # Keras names them by their class, and counts those of the same class.
            name = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", re.sub(r"\W+", "", layer["class_name"]))
            name = re.sub(r"([a-z])([A-Z])", r"\1_\2", name).lower()
            seen[name] = seen.get(name, -1) + 1
            order.append(f"{name}_{seen[name]}" if seen[name] else name)
        return File(archive.read("model.weights.h5"), **options), order


class Layers:
    """What a file has for each layer. A layer is known by the names of all layers that it is in, and its own."""

    def __init__(self, file, order):
        root = file["model_weights"] if "model_weights" in file else file
        first = "model_weights/" if "model_weights" in file else ""
        found = {path: one for path, one in root.walk() if isinstance(one, Dataset)}
        self.shapes = {first + path: one.shape for path, one in found.items()}
        # Keras 3 writes numbers in place of the names of weights.
        self.is_numbered = any(re.search(r"(^|/)vars/\d+$", path) for path in found)
        paths = [path.split("/") for path in found if not OTHERS.intersection(path.split("/"))]
        places = [self._place(self._once(names)) for *names, _ in paths]
        weights = [names[-1].split(":")[0] for names in paths]
        if len(set(zip(places, weights))) != len(paths):
            places = [self._place(names) for *names, _ in paths]
        self.weights = [(*one, first + "/".join(names)) for *one, names in zip(places, weights, paths)]
        order = {name: i for i, name in enumerate(order or root.attrs.get("layer_names") or [])}
        natural = lambda text: [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text)]  # noqa: E731

        def key(entry):
            place, weight, path = entry
            top = path[len(first) :].removeprefix("layers/" if self.is_numbered else "").split("/")[0]
            return order.get(top, len(order)), [natural(f"a{name}") for name in place], weight

        self.weights.sort(key=key)
        self.paths = [path for *_, path in self.weights]

    def _place(self, names):
        if self.is_numbered:
            names = [name.lstrip("_") for name in names if name not in ("layers", "vars", "cell")]
        else:
            # TensorFlow allows no dot in some names, and has "_._" for it.
            names = [part for name in names for part in name.replace("_._", ".").split(".")]
        return tuple(name for name, _ in groupby(names) if not name.endswith("_cell"))

    def _once(self, names):
        """Older files have the name of a layer twice, and in between that of the model or nothing."""
        if self.is_numbered or not names:
            return names
        return names[len(names) - 1 - names[::-1].index(names[0]) :]

    def find(self, name, is_given):
        """The layer with this name, or the only one whose name ends with it."""
        wanted = self._place(re.split(r"[./]", name)) if name else ()
        places = {place[:i] for place, *_ in self.weights for i in range(1, len(place) + 1)}
        found = [place for place in places if place == wanted] or [
            place for place in places if wanted and place[-len(wanted) :] == wanted
        ]
        if len(found) > 1:
            several = ", ".join(sorted("/".join(place) for place in found))
            raise RuntimeError(f"{name} can be each of these layers: {several}. `names` can say which one")
        if not found:
            if is_given:
                raise KeyError(f"there is no layer {name}")
            return None
        inside = [
            (place[len(found[0]) :], weight, path)
            for place, weight, path in self.weights
            if place[: len(found[0])] == found[0]
        ]
        return Layer("/".join(found[0]), inside, self)


class Layer:
    def __init__(self, name, weights, layers):
        self.name, self.weights, self.layers = name, weights, layers

    def inside(self, word):
        """The part of the layer whose name has this word."""
        weights = [(place[1:], weight, path) for place, weight, path in self.weights if place and word in place[0]]
        if not weights:
            raise RuntimeError(f"the layer {self.name} has no part for the {word}")
        return Layer(f"{self.name}/{word}", weights, self.layers)

    def named(self, *order, least=1):
        """The paths of its own weights by their names, which have this order in files that only have numbers."""
        own = {weight: path for place, weight, path in self.weights if not place}
        if self.layers.is_numbered:
            if not least <= len(own) <= len(order):
                text = f"the layer {self.name} has {len(own)} weights, and nobody can know which of {order} they are"
                raise RuntimeError(text)
            return {name: own[str(i)] for i, name in enumerate(order) if str(i) in own}
        return own

    def shape(self, path):
        return self.layers.shapes[path]


def converter(torch, module, layer, name):
    """For each weight of a module, which ones of the file it is made of, and how."""
    nn = torch.nn
    same = lambda value: value  # noqa: E731
    if isinstance(module, nn.MultiheadAttention):
        return attention(torch, module, layer)
    if isinstance(module, nn.RNNBase):
        return recurrent(torch, module, layer)
    if isinstance(module, (nn.Linear, nn.modules.conv._ConvNd)):
        own = layer.named(*KERNEL)
        kernel = next((own[key] for key in ("kernel", "depthwise_kernel", "pointwise_kernel") if key in own), None)
        change = lambda value: turned(module, value)  # noqa: E731
        if kernel is None:
            kernel, change = own.get("weight"), same
    elif isinstance(module, (nn.modules.batchnorm._NormBase, nn.LayerNorm, nn.GroupNorm, nn.RMSNorm)):
        if keeps := isinstance(module, nn.modules.batchnorm._NormBase) and module.running_mean is not None:
            own = layer.named(*NORM, "moving_mean", "moving_variance", least=4)
        else:
            own = layer.named(*NORM, least=1 if getattr(module, "bias", None) is None else 2)
        found = {"weight": own.get("gamma") or own.get("weight"), "bias": own.get("beta") or own.get("bias")}
        if keeps:
            found |= {"running_mean": own.get("moving_mean"), "running_var": own.get("moving_variance")}
        has = lambda key: getattr(module, key, None) is not None  # noqa: E731
        return {
            key: ([path], lambda value, key=key: flat(value, getattr(module, key)))
            for key, path in found.items()
            if path and has(key)
        }
    elif isinstance(module, nn.Embedding):
        own, change = layer.named("embeddings"), same
        kernel = own.get("embeddings") or own.get("weight")
    elif isinstance(module, nn.PReLU):
        own, change = layer.named("alpha"), lambda value: flat(value, module.weight)
        kernel = own.get("alpha")
    else:
        keys = [key for key, one in [*module._parameters.items(), *module._buffers.items()] if one is not None]
        if layer.layers.is_numbered:
            # Nobody can say which is which.
            raise RuntimeError(f"{name} is a {type(module).__name__}, and the file has only numbers for its weights")
        own = layer.named()
        return {
            key: ([own[key]], lambda value, key=key: flat(value, getattr(module, key))) for key in keys if key in own
        }
    found = {"weight": ([kernel], change)} if kernel else {}
    if "bias" in own and getattr(module, "bias", None) is not None:
        found["bias"] = ([own["bias"]], lambda value: flat(value, module.bias))
    return found


def flat(value, own):
    """The same numbers without axes of length 1, or with some, if that is the only difference."""
    long = lambda shape: [length for length in shape if length != 1]  # noqa: E731
    return value.reshape(own.shape) if long(value.shape) == long(own.shape) else value


def turned(module, kernel):
    """Keras has the axes of the image first, then the channels that go in, and those that come out last."""
    if not hasattr(module, "kernel_size"):
        if kernel.ndim > 2:
            # The kernels of attention have an axis for the heads.
            is_in = kernel.shape[0] == module.in_features
            kernel = kernel.flatten(1) if is_in else kernel.flatten(0, -2)
        return kernel.T if kernel.ndim == 2 else kernel
    space = range(kernel.ndim - 2)
    value = kernel.permute(-1, -2, *space)
    if value.shape != module.weight.shape and module.groups == module.in_channels:
        # A depthwise layer has the channels that come out of each one on an axis of their own.
        value = kernel.permute(-2, -1, *space).flatten(0, 1).unsqueeze(1)
    return value


def attention(torch, module, layer):
    if module._qkv_same_embed_dim is False or module.bias_k is not None:
        raise RuntimeError("attention with sizes or biases of its own for keys and values is not known yet")
    parts = [layer.inside(word).named(*KERNEL) for word in ("query", "key", "value", "output")]
    size = module.embed_dim
    into = lambda *kernels: torch.cat([kernel.reshape(size, -1).T for kernel in kernels])  # noqa: E731
    found = {
        "in_proj_weight": ([part["kernel"] for part in parts[:3]], into),
        "out_proj.weight": ([parts[3]["kernel"]], lambda kernel: kernel.reshape(-1, size).T),
    }
    if module.in_proj_bias is not None and all("bias" in part for part in parts):
        found["in_proj_bias"] = (
            [part["bias"] for part in parts[:3]],
            lambda *all: torch.cat([one.reshape(-1) for one in all]),
        )
        found["out_proj.bias"] = ([parts[3]["bias"]], lambda bias: bias)
    return found


def recurrent(torch, module, layer):
    if module.num_layers != 1 or getattr(module, "proj_size", 0):
        raise RuntimeError("Keras has each recurrent layer on its own, so the module has to have one layer too")
    is_gru = isinstance(module, torch.nn.GRU)

    def order(value):
        """PyTorch has the gates of a GRU in another order: that for the reset first, and then that for the update."""
        if not is_gru:
            return value
        update, reset, new = value.chunk(3)
        return torch.cat([reset, update, new])

    def biases(bias):
        if is_gru:
            if bias.ndim != 2:
                raise RuntimeError(f"{layer.name} was made with reset_after=False, which PyTorch does not have")
            return [order(one) for one in bias]
        # PyTorch adds two of them.
        return [bias, torch.zeros_like(bias)]

    found = {}
    for suffix, part in (("", "forward"), ("_reverse", "backward"))[: 1 + module.bidirectional]:
        own = (layer.inside(part) if module.bidirectional else layer).named(*CELL, least=2)
        found[f"weight_ih_l0{suffix}"] = ([own["kernel"]], lambda value: order(value.T))
        found[f"weight_hh_l0{suffix}"] = ([own["recurrent_kernel"]], lambda value: order(value.T))
        if module.bias and "bias" in own:
            found[f"bias_ih_l0{suffix}"] = ([own["bias"]], lambda value: biases(value)[0])
            found[f"bias_hh_l0{suffix}"] = ([own["bias"]], lambda value: biases(value)[1])
    return found
