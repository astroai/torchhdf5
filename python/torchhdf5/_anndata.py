"""Files of AnnData, which are those of single cells: `.h5ad`. The parts of MuData are the same."""

import json

from ._native import Dataset, File, _steadily
from ._ragged import Ragged
from ._sparse import layout, sparse
from ._tables import Table, categories


def load_anndata(path, names=None, *, library="torch", **options):
    """What AnnData has written into a file, as a dict: `X`, `obs`, `var`, `layers`, `obsm` and so on.

    `names` says which parts you want, for example `["obs", "layers/counts"]`, and one name gives that part without a dict.
    To train with a matrix that does not fit into memory, take `SparseRows` or `Samples`.

    The tables `obs` and `var` are of the class `Table`, whose `index` has the names of the cells and genes. A sparse matrix
    is one of PyTorch (CSR or CSC), a `BCOO` of JAX, or one of SciPy with `library="numpy"`. Categories are `Categories`, and
    numbers of which some are missing become floats with NaN. All versions of AnnData since 0.5 are known.

    `library` is "torch", "jax" or "numpy", and the other `options` are those of `File`.
    """
    if library not in ("torch", "jax", "numpy"):
        raise ValueError('library is "torch", "jax" or "numpy"')

    def work():
        try:
            if isinstance(names, str):
                return element(file[names])
            return {name: element(file[name]) for name in (file if names is None else names)}
        except (AttributeError, IndexError, TypeError) as error:
            raise OSError(f"this is not what AnnData writes: {error!r}") from error

    with File(path, library=library, **options) as file:
        found = _steadily([file], work)
    if names is None and (old := [name for name in found if name.startswith("raw.")]):  # until version 0.7
        found["raw"] = {name.removeprefix("raw."): found.pop(name) for name in old}
    return found


def element(thing):
    """Something that AnnData has written."""
    about = thing.attrs
    kind = about.get("encoding-type", "")
    if isinstance(thing, Dataset):
        if thing.dtype and isinstance(thing.dtype, dict) and thing.name in ("/obs", "/var", "/raw.var"):
            return old_table(thing)
        return None if kind == "null" else single(thing[()])
    if kind in ("csr_matrix", "csc_matrix") or "h5sparse_format" in about:
        by_rows, shape = layout(thing)
        inside, ends = (thing[name]._plain().read(dtype="int64") for name in ("indices", "indptr"))
        return sparse(thing["data"][...], inside, ends, shape, by_rows=by_rows)
    if kind == "dataframe":
        return table(thing)
    if kind == "categorical":
        return categories(thing["codes"][...], thing["categories"][...], bool(about.get("ordered", False)))
    if kind.startswith("nullable-"):
        return with_missing(thing["values"][...], thing["mask"][...])
    if kind == "awkward-array":
        return lists(thing, json.loads(about["form"]), int(about["length"]))
    if kind == "dict" and about.get("encoding-version") == "0.2.0":
        return {name: element(thing[key]) for name, key in numbered(thing, "keys", "dict:keys", "item")}
    return {name: element(thing[name]) for name in thing}


def single(value):
    """A number for a tensor without axes, and everything else as it is."""
    return value.item() if getattr(value, "ndim", None) == 0 else value


def numbered(group, names, attribute, prefix):
    """The names in a group of the newest kind, and which numbers they have in the file."""
    found = group.attrs.get(attribute)
    found = group[names][...] if found is None else found
    return [(name, f"{prefix}_{i}") for i, name in enumerate(found)]


def table(group):
    about = group.attrs
    if about.get("encoding-version") == "0.3.0":
        columns = numbered(group, "columns", "df:columns", "column")
        index = columns.pop(int(about["df:index"])) if "df:index" in about else None
        rows = int(about["df:shape"][0])
    else:
        columns = [(name, name) for name in about["column-order"]] if len(about["column-order"]) else []
        key = about["_index"]
        index, rows = (None if key == "_index" else key, key), None
    found = {name: column(group, key) for name, key in columns}
    if index is None:
        return Table(found, rows=rows)
    return Table(found, column(group, index[1]), index_name=index[0] or None)


def column(group, key):
    found = element(group[key])
    # Until version 0.7, the categories were elsewhere, and a reference in the column leads there.
    names = group[key].attrs.get("categories")
    if names is None:
        return found
    names = group.file[names] if not isinstance(names, str) else group[names]
    return categories(found, names[...], bool(names.attrs.get("ordered", False)))


def with_missing(values, is_missing):
    if isinstance(values, list):
        return [None if gone else text for text, gone in zip(values, is_missing.tolist(), strict=True)]
    if not is_missing.any():
        return values
    if hasattr(values, "permute"):
        found = values.double().masked_fill(is_missing, float("nan"))
    else:
        if hasattr(values, "at"):
            import jax.numpy as library
        else:
            import numpy as library
        found = library.where(is_missing, float("nan"), values)
    most = max(abs(int(value)) for value in (values.max(), values.min()))
    if most > (1 << 24 if "32" in str(found.dtype) else 1 << 53):
        raise ValueError(
            "some of these numbers are missing, and others are too large for a float. Read the file with File"
        )
    return found


def lists(group, form, length):
    """Lists of different lengths, which AnnData has as arrays of the package Awkward. `form` says what is inside of what."""
    kind, key, inside = form["class"], form.get("form_key"), form.get("content")
    if kind == "NumpyArray":
        return group[f"{key}-data"][:length] if length else group[f"{key}-data"][:0]
    if kind == "ListOffsetArray":
        offsets = group[f"{key}-offsets"][: length + 1]
        values = lists(group, inside, int(offsets[-1]))
        if (form.get("parameters") or {}).get("__array__") in ("string", "bytestring"):
            offsets, whole = offsets.tolist(), bytes(values.tolist())
            return [whole[start:end].decode(errors="surrogateescape") for start, end in zip(offsets, offsets[1:])]
        return Ragged(values, offsets)
    if kind == "RegularArray":
        values = lists(group, inside, length * form["size"])
        if hasattr(values, "reshape"):
            return values.reshape(length, form["size"], *values.shape[1:])
        return [values[i * form["size"] : (i + 1) * form["size"]] for i in range(length)]
    if kind == "RecordArray":
        names = form.get("fields") or range(len(form["contents"]))
        return {name: lists(group, one, length) for name, one in zip(names, form["contents"])}
    if kind == "UnmaskedArray":
        return lists(group, inside, length)
    if kind == "IndexedOptionArray":
        index = group[f"{key}-index"][:length]
        values = lists(group, inside, max(index.tolist(), default=-1) + 1)
        if isinstance(values, (list, Ragged)):
            return [None if i < 0 else values[i] for i in index.tolist()]
        if not isinstance(values, dict) and len(values):
            return with_missing(values[index.clip(0)], index < 0)
    raise NotImplementedError(f"{group.name} has a {kind} of the package Awkward")


def old_table(dataset):
    """A table of the time before version 0.7: a dataset with a record for each row, the first part of which is its name."""
    found = dataset[...]
    first = next(iter(found))
    index, more = found.pop(first), dataset.file.get("uns", {})
    for name in found:
        if f"{name}_categories" in more:
            found[name] = categories(found[name], more[f"{name}_categories"][...], False)
    return Table(found, index, index_name=None if first == "index" else first)
