"""The low-level functions about identifiers."""

from ._objects import ObjectInFile

INVALID_HID = BADID = -1
FILE, GROUP, DATATYPE, DATASPACE, DATASET, _, ATTR = range(1, 8)
GENPROP_CLS, GENPROP_LST = 10, 11


def get_type(obj):
    """What an identifier stands for, as one of these numbers."""
    from . import h5a, h5d, h5f, h5g, h5p, h5s, h5t

    kinds = {h5f.FileID: FILE, h5g.GroupID: GROUP, h5t.TypeID: DATATYPE, h5s.SpaceID: DATASPACE, h5d.DatasetID: DATASET}
    kinds |= {h5a.AttrID: ATTR, h5p.PropClassID: GENPROP_CLS, h5p.PropInstanceID: GENPROP_LST}
    return next((number for kind, number in kinds.items() if isinstance(obj, kind)), BADID)


def get_name(obj):
    """The path of an object, or None if it has none."""
    if not isinstance(obj, ObjectInFile) or obj._owner is None:
        return None
    # That of a file is its first group here.
    name = obj._owner.name
    return None if name is None else name.encode("utf-8", "surrogateescape")


def get_file_id(obj):
    owner = obj._manager._parent if hasattr(obj, "_manager") else obj._owner
    return owner.file.id


def get_ref(obj):
    return 1 if obj.valid else 0


def inc_ref(obj):
    """Nothing is counted here. An object is there as long as its file is open."""


dec_ref = inc_ref
