"""The low-level functions about the axes of datasets."""

from ._objects import owner_of, path_of


def set_scale(dset, dimname=b""):
    owner_of(dset).make_scale(path_of(dimname))


def is_scale(dset):
    return owner_of(dset).is_scale


def attach_scale(dset, dscale, idx):
    owner_of(dset).dims[idx].attach_scale(owner_of(dscale))


def is_attached(dset, dscale, idx):
    return owner_of(dscale) in owner_of(dset).dims[idx].values()


def detach_scale(dset, dscale, idx):
    owner_of(dset).dims[idx].detach_scale(owner_of(dscale))


def get_num_scales(dset, dim):
    return len(owner_of(dset).dims[dim])


def set_label(dset, idx, label):
    owner_of(dset).dims[idx].label = path_of(label)


def get_label(dset, idx):
    return owner_of(dset).dims[idx].label.encode()


def get_scale_name(dscale):
    name = owner_of(dscale).attrs.get("NAME", b"")
    return name.encode() if isinstance(name, str) else bytes(name)


def iterate(dset, dim, func, startidx=0):
    """Calls a function with each scale of an axis, until it gives something else than None."""
    for scale in owner_of(dset).dims[dim].values()[startidx:]:
        answer = func(scale.id)
        if answer is not None:
            return answer
    return None
