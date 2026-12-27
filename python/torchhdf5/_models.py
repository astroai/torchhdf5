"""Models of PyTorch: their weights in a file, and back into a model."""

import json

from ._native import Dataset, File, _steadily
from ._whole import NOTES, read_all, save

# Weights that do not go right into the model take no more bytes than this next to it, apart from larger ones.
AT_ONCE = 256 << 20


def save_model(model, path, *, attrs=None, replace=False, threads=None, **how):
    """Writes what `model.state_dict()` has, each tensor under its name, such as "layer4.1.conv2.weight".

    Weights with two names, such as those of an embedding that is the last layer too, are in the file once, and both
    names lead to them. `attrs`, `replace`, `threads` and `how` are those of `save`.
    """
    save(path, model.state_dict(), attrs=attrs, replace=replace, threads=threads, **how)


def load_model(model, path, *, group=None, strict=True, threads=None, **options):
    """Reads weights into a model, as `model.load_state_dict(state, strict=strict)` does, and gives the same answer.

    They go from the file right into the memory of the model, so there is no second copy of them on the way. `group` is
    the group of the file that has them, for example "model" in a checkpoint. Weights that are in groups, such as
    "layer4/1/conv2/weight", are found too. Each weight stays on the device where the model has it. A model that was made
    on the device "meta" gets its memory here, on the `device` among the `options`, which are those of `File`.
    """
    import torch

    state = model.state_dict()
    ties = tied(torch, model)
    place = (group or "").strip("/")
    with File(path, **options) as file:
        names, found = _steadily([file], lambda: weights(torch, file, place, state, threads))
    # The model has these numbers already, so PyTorch does nothing with them but look at their names.
    found.update((name, state[name]) for name in names if name not in found)
    is_empty = any(isinstance(own, torch.Tensor) and own.is_meta for own in state.values())
    answer = model.load_state_dict({name: found[name] for name in found}, strict=strict, assign=is_empty)
    if is_empty:
        for (module, name), *others in ties:
            for other, its_name in others:
                setattr(other, its_name, getattr(module, name))
    return answer


def weights(torch, file, group, state, threads):
    """Reads what it can right into the memory of the model. The answer is where the file has each weight, and all others."""
    source = file[group] if group else file
    if isinstance(source, Dataset):
        raise ValueError(f"{group} is a dataset, and not a group with weights")
    names, special = names_in(file, source, group, state)
    found = {name: read_all(file, f"{group}/{place}".strip("/")) for name, place in special.items()}
    inside, through, rest = {}, {}, {}
    for name, (place, dataset) in names.items():
        own = state.get(name)
        if not fits(torch, own, dataset):
            rest[name] = place
        elif own.device.type == "cpu" and own.dtype == dataset.dtype and own.is_contiguous():
            inside[place] = own
        else:
            through.setdefault(own.device, {})[name] = (place, dataset.nbytes)
    source.load(out=inside, threads=threads)
    for device, names_there in through.items():
        there = source._on(device)
        for some in batches(names_there):
            for name, tensor in zip(some, read(there, some.values(), threads)):
                state[name].copy_(tensor)
    found.update(zip(rest, read(source, rest.values(), threads)))
    return names, found


def names_in(file, source, group, state):
    """Where the file has the weights of each name, and where it has what is more than a tensor."""
    notes, keys = json.loads(file.attrs.get(NOTES) or "{}"), {}
    special = {}
    for path, note in notes.items():
        if path == group:
            if isinstance(note, dict):
                keys = dict(zip(note.get("names", ()), note.get("keys", ())))
        elif not group or path.startswith(group + "/"):
            place = path[len(group) + bool(group) :].split("/")[0]
            special[keys.get(place, place)] = place
    inside, names = set(special.values()), {}
    for place, dataset in source.walk(all_names=True):
        if isinstance(dataset, Dataset) and place.split("/")[0] not in inside:
            name = keys.get(place, place)
            names[name if name in state else name.replace("/", ".")] = (place, dataset)
    return names, special


def fits(torch, own, dataset):
    if not isinstance(own, torch.Tensor) or torch.nn.parameter.is_lazy(own) or own.is_meta:
        return False
    if own.layout != torch.strided or not isinstance(dataset.dtype, torch.dtype):
        return False
    return dataset.shape is not None and tuple(own.shape) == dataset.shape


def batches(names):
    some, size = {}, 0
    for name, (place, bytes) in names.items():
        if some and size + bytes > AT_ONCE:
            yield some
            some, size = {}, 0
        some[name] = place
        size += bytes
    if some:
        yield some


def read(source, places, threads):
    return source.load(list(places), threads=threads).values()


def tied(torch, model):
    """Where the model has the same weights in several places."""
    places = {}
    for module in model.modules():
        for name, own in module.named_parameters(recurse=False, remove_duplicate=False):
            places.setdefault(id(own), []).append((module, name))
    return [some for some in places.values() if len(some) > 1]
