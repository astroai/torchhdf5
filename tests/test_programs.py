"""Files of other programs: MATLAB, pandas, AnnData, 10x Genomics and netCDF.

Each kind has some files that are made here by hand, and is compared with the library that others use for it, if that is
installed: `pip install '.[programs]'`.
"""

import io
import json
import pickle
import random
import tarfile
import warnings
from datetime import date, datetime, timedelta
from importlib.util import find_spec

import h5py
import numpy as np
import pytest
import torch

import torchhdf5 as h5
from real import PACKED, paths
from torchhdf5._frames import unpickled

LIBRARIES = ["torch", "numpy", "jax"]


def plain(value):
    """Whatever a reader gives as lists, dicts, texts and numbers of Python, with None for what is missing."""
    if isinstance(value, h5.Table):
        return {name: plain(column) for name, column in value.items()}
    if isinstance(value, dict):
        return {name: plain(one) for name, one in value.items()}
    if isinstance(value, h5.Ragged):
        return [plain(one) for one in value]
    if hasattr(value, "to_dense") or hasattr(value, "todense"):
        value = value.to_dense() if hasattr(value, "to_dense") else value.todense()
    value = value.tolist() if hasattr(value, "tolist") else value
    if isinstance(value, (list, tuple)):
        return [plain(one) for one in value]
    return None if value is None or value != value else value


# Sparse matrices.


@pytest.fixture(scope="module")
def sparse(tmp_path_factory):
    """Rows of very different lengths, three of them empty, as AnnData, older AnnData, and 10x Genomics have them."""
    dice = np.random.default_rng(3)
    whole = np.where(dice.random((200, 31)) < dice.random((200, 1)) ** 3, dice.integers(1, 90, (200, 31)), 0)
    whole[[0, 77, 199]] = 0
    ends = np.concatenate([[0], np.cumsum((whole > 0).sum(1))])
    values, places = whole[whole > 0], np.nonzero(whole)[1]
    path = tmp_path_factory.mktemp("sparse") / "cells.h5"
    with h5py.File(path, "w") as file:
        for name, kind, chunks in (("new", "f4", (64,)), ("old", "f8", None), ("10x", "i4", (100,))):
            group = file.create_group(name)
            group.create_dataset("data", data=values.astype(kind), chunks=chunks, compression=chunks and "gzip")
            group.create_dataset("indices", data=places.astype("i4" if name == "new" else "i8"), chunks=chunks)
            group["indptr"] = ends
        file["new"].attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0", "shape": whole.shape})
        file["old"].attrs.update({"h5sparse_format": "csr", "h5sparse_shape": whole.shape})
        file["10x/shape"] = np.array(whole.shape[::-1], dtype="i4")
        columns = file.create_group("columns")
        columns.attrs.update({"encoding-type": "csc_matrix", "shape": whole.shape[::-1]})
        for name in ("data", "indices", "indptr"):
            columns[name] = file["old"][name]
        file["label"] = np.arange(200)
    return path, whole


@pytest.mark.parametrize("name", ["new", "old", "10x"])
@pytest.mark.parametrize("library", LIBRARIES)
def test_rows_of_a_sparse_matrix(sparse, name, library):
    path, whole = sparse
    if library == "jax":
        pytest.importorskip("jax")
    rows = h5.SparseRows(h5.File(path, library=library)[name])
    assert rows.shape == whole.shape and len(rows) == 200
    some = [5, 199, 0, 5, -1]
    keys = [slice(None), slice(3, 90), slice(9, 2), slice(150, 3, -7), some, np.array(some), whole[:, 0] > 0, [], 7, -3]
    for key in keys:
        found = np.asarray(rows.read(key, dtype="float32"))
        assert found.dtype == "f4" and np.array_equal(
            found, whole[key if not isinstance(key, list) or key else slice(0)]
        )
    if name != "old" or library != "jax":
        assert np.array_equal(np.asarray(rows[2:9]), whole[2:9])
    columns = [30, 2, 9, 0]
    some = h5.SparseRows(h5.File(path, library=library)[name], columns=columns)
    assert some.shape == (200, 4) and np.array_equal(np.asarray(some.read(dtype="float32")), whole[:, columns])
    assert "SparseRows" in repr(rows)
    if library == "torch" or pytest.importorskip("scipy"):
        assert plain(rows.sparse([4, 0, 9], dtype="float32")) == whole[[4, 0, 9]].tolist()
        with pytest.raises(ValueError, match="all columns"):
            some.sparse()


def test_a_gpu_gets_the_same_rows(sparse):
    """What it does there, but in the memory of this computer."""
    path, whole = sparse
    for columns in (None, [4, 0, 30]):
        rows = h5.SparseRows(h5.File(path)["new"], columns=columns)
        ends = rows._known.ends
        found = rows._spread_there(rows._known, ends[3:50], ends[4:51], "float64", torch.device("cpu"))
        assert np.array_equal(found.numpy(), whole[3:50] if columns is None else whole[3:50][:, columns])


@pytest.mark.parametrize("name", ["new", "old", "10x"])
def test_training_with_a_sparse_matrix(sparse, name):
    path, whole = sparse
    file = h5.File(path)
    samples = h5.Samples(counts=h5.SparseRows(file[name]), label=file["label"], dtypes={"counts": "float32"})
    for buffer in (1 << 28, 5000):
        batches = list(samples.batches(16, seed=4, buffer=buffer))
        numbers = torch.cat([batch["label"] for batch in batches])
        assert sorted(numbers.tolist()) == list(range(200)) and numbers.tolist() != list(range(200))
        assert np.array_equal(torch.cat([batch["counts"] for batch in batches]).numpy(), whole[numbers.numpy()])
    spans = samples.datasets["counts"]._spans(10)
    assert [start for start, _ in spans] == [0, *(end for _, end in spans[:-1])] and spans[-1][1] == 200
    loader = torch.utils.data.DataLoader(samples, batch_size=50, num_workers=2, multiprocessing_context="spawn")
    assert np.array_equal(torch.cat([batch["counts"] for batch in loader]).numpy(), whole)


def test_sparse_matrices_that_cannot_be(sparse, tmp_path):
    file = h5.File(sparse[0])
    with pytest.raises(ValueError, match=r"column lie next to each other in /columns, not those of a row"):
        h5.SparseRows(file["columns"])
    with pytest.raises(ValueError, match="not all that a sparse matrix needs"):
        h5.SparseRows(file)
    for columns in ([31], [3, 3], [-32]):
        with pytest.raises(IndexError):
            h5.SparseRows(file["new"], columns=columns)
    rows = h5.SparseRows(file["new"])
    for key in (200, -201, [1, 200]):
        with pytest.raises(IndexError):
            rows[key]
    kinds = {"places": ([1.0, 2.0], [0, 9], [0, 1, 2]), "ends": ([1.0], [0], [0, 2, 1]), "more": ([1.0], [0], [0, 1])}
    for name, (values, places, ends) in kinds.items():
        with h5py.File(tmp_path / f"{name}.h5", "w") as damaged:
            damaged.attrs.update({"encoding-type": "csr_matrix", "shape": [2, 3]})
            damaged["data"], damaged["indices"], damaged["indptr"] = values, places, ends
        with pytest.raises((OSError, IndexError)):
            h5.SparseRows(h5.File(tmp_path / f"{name}.h5"))[:]


# AnnData.


def test_anndata_by_hand(tmp_path):
    with h5py.File(tmp_path / "a.h5ad", "w") as file:
        file.attrs.update({"encoding-type": "anndata", "encoding-version": "0.1.0"})
        file["X"] = np.arange(6, dtype="f4").reshape(3, 2)
        obs = file.create_group("obs")
        obs.attrs.update({"encoding-type": "dataframe", "encoding-version": "0.2.0", "_index": "cell"})
        obs.attrs["column-order"] = ["kind", "count", "note"]
        obs["cell"] = ["a", "b", "c"]
        for name, about, parts in (
            (
                "kind",
                {"encoding-type": "categorical", "ordered": True},
                {"codes": [1, -1, 0], "categories": ["B", "T"]},
            ),
            ("count", {"encoding-type": "nullable-integer"}, {"values": [7, 8, 9], "mask": [False, True, False]}),
            (
                "note",
                {"encoding-type": "nullable-string-array"},
                {"values": ["x", "", "z"], "mask": [False, True, False]},
            ),
        ):
            obs.create_group(name).attrs.update(about)
            for part, values in parts.items():
                obs[name][part] = (
                    np.array(values) if part != "categories" and not isinstance(values[0], str) else values
                )
        var = file.create_group("var")
        var.attrs.update({"encoding-type": "dataframe", "encoding-version": "0.3.0", "df:shape": [2, 1]})
        var["columns"], var["column_0"] = ["a/b"], [True, False]
        uns = file.create_group("uns")
        uns["title"], uns["number"], uns["nothing"] = "text", 5, h5py.Empty("f4")
        uns["nothing"].attrs["encoding-type"] = "null"
        lists = uns.create_group("lists")
        number = {"class": "NumpyArray", "primitive": "int64", "form_key": "node2"}
        form = {"class": "ListOffsetArray", "form_key": "node1", "content": number}
        lists.attrs.update({"encoding-type": "awkward-array", "length": 2, "form": json.dumps(form)})
        lists["node1-offsets"], lists["node2-data"] = [0, 3, 4], [1, 2, 3, 4]
    found = h5.load_anndata(tmp_path / "a.h5ad")
    assert plain(found["X"]) == [[0, 1], [2, 3], [4, 5]]
    obs = found["obs"]
    assert (obs.index, obs.index_name, obs.rows) == (["a", "b", "c"], "cell", 3)
    assert plain(obs) == {"kind": ["T", None, "B"], "count": [7, None, 9], "note": ["x", None, "z"]}
    assert obs["kind"].is_ordered and obs["kind"][0] == "T" and obs["kind"][1:].tolist() == [None, "B"]
    assert (found["var"].index, found["var"].rows, plain(found["var"])) == (None, 2, {"a/b": [True, False]})
    assert plain(found["uns"]) == {"title": "text", "number": 5, "nothing": None, "lists": [[1, 2, 3], [4]]}
    assert plain(h5.load_anndata(tmp_path / "a.h5ad", "obs/kind")) == ["T", None, "B"]
    assert list(h5.load_anndata(tmp_path / "a.h5ad", ["var", "X"])) == ["var", "X"]
    assert obs.tensor("count", dtype="float64").shape == (3, 1)
    with pytest.raises(TypeError, match="'note' has no numbers"):
        obs.tensor("count", "note")


def test_sparse_matrices_of_anndata(sparse):
    path, whole = sparse
    for library in LIBRARIES if find_spec("scipy") else ["torch"]:
        for name in ("new", "columns"):
            if name == "new" or library != "jax":  # which has no float64 without a setting
                found = h5.load_anndata(path, name, library=library)
                assert plain(found) == (whole if name == "new" else whole.T).tolist()
    # PyTorch wants the numbers of a row in order, and AnnData does not.
    with h5py.File(path.with_name("mixed.h5"), "w") as file:
        file.attrs.update({"encoding-type": "csc_matrix", "shape": [3, 2]})
        file["data"], file["indices"], file["indptr"] = [1.0, 2.0, 3.0, 4.0], [2, 0, 1, 1], [0, 2, 4]
        file["m"] = file["/"]
    found = h5.load_anndata(path.with_name("mixed.h5"), "m")
    assert found.layout == torch.sparse_csc and found.to_dense().tolist() == [[2, 0], [0, 7], [1, 0]]


def of_anndata(value):
    """What AnnData gives, as `plain` has it."""
    import pandas as pd

    if isinstance(value, pd.DataFrame):
        return {name: of_anndata(value[name]) for name in value.columns}
    if isinstance(value, (pd.Series, pd.Index, pd.api.extensions.ExtensionArray)):
        return [None if one is pd.NA else plain(one) for one in list(value)]
    if isinstance(value, np.ndarray) and value.dtype.names:
        return {name: plain(value[name]) for name in value.dtype.names}
    if hasattr(value, "toarray"):
        return value.toarray().tolist()
    return {name: of_anndata(one) for name, one in value.items() if name} if hasattr(value, "items") else plain(value)


@pytest.mark.parametrize("compression", [None, "gzip"])
def test_anndata_against_anndata(tmp_path, compression):
    anndata, pd = pytest.importorskip("anndata"), pytest.importorskip("pandas")
    from scipy import sparse as scipy

    dice = np.random.default_rng(5)
    names = [f"cell {i}" for i in range(40)]
    obs = {
        "kind": pd.Categorical(dice.choice(["B", "T", "NK"], 40)),
        "size": pd.Categorical(dice.choice(["s", "m", "l"], 40), categories=["s", "m", "l"], ordered=True),
        "number": dice.integers(0, 9, 40),
        "float": dice.random(40),
        "flag": dice.random(40) < 0.5,
        "some": pd.array([None if i % 3 else i for i in range(40)], dtype="Int64"),
        "text": [f"ü{i}" for i in range(40)],
    }
    counts = scipy.random(40, 25, 0.2, "csr", rng=dice, dtype="f4")
    made = anndata.AnnData(counts, obs=pd.DataFrame(obs, index=names))
    made.layers["columns"], made.layers["whole"] = counts.tocsc(), counts.toarray()
    made.obsm["pca"], made.varm["load"] = dice.random((40, 3)), dice.random((25, 2))
    made.uns.update({"text": "a", "deep": {"list": np.arange(4), "table": pd.DataFrame({"x": [1.5, 2]})}, "number": 3})
    made.raw = made
    path = tmp_path / "a.h5ad"
    made.write_h5ad(path, compression=compression)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found, truth = h5.load_anndata(path), anndata.read_h5ad(path)
    for name in ("X", "obs", "var", "obsm", "varm", "layers", "uns"):
        assert plain(found[name]) == of_anndata(getattr(truth, name)), name
    assert found["obs"].index == names and plain(found["raw"]["X"]) == truth.raw.X.toarray().tolist()
    assert found["obs"]["size"].is_ordered and not found["obs"]["kind"].is_ordered


# pandas.


def frames(pd):
    """Tables of all kinds that pandas can write, and how."""
    rows, index = 5, pd.date_range("2024-01-01 00:00:00.5", periods=5, freq="36h")
    mixed = pd.DataFrame(
        {
            "a": np.arange(rows),
            "b": np.arange(rows) / 3,
            "c": np.arange(rows, dtype="f4"),
            "flag": np.arange(rows) % 2 == 0,
            "text": ["x", "yy", None, "zzz", ""],
            "when": index,
            "long": pd.to_timedelta([5, 1, 90000, 3, -1], unit="s"),
            "zone": index.tz_localize("Europe/Paris"),
            "kind": pd.Categorical(["u", "v", None, "u", "w"]),
        }
    )
    objects = pd.DataFrame({"a": ["x", None, "zz"], "b": [1, "two", 2.5], "c": [None, None, "q"]}, dtype=object)
    several = pd.MultiIndex.from_tuples([("a", 1), ("a", 2), ("b", 1)], names=["letter", "number"])
    one = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    yield "numbers", mixed[["a", "b", "c", "flag", "when", "long"]], "fixed"
    yield "text", mixed[["a", "text"]], "fixed"
    yield "objects", objects, "fixed"
    yield "no rows", objects[:0], "fixed"
    yield "no numbers", one[:0], "fixed"
    yield "series", mixed["b"], "fixed"
    yield "columns", one.set_axis(pd.MultiIndex.from_tuples([("p", 1)]), axis=1), "fixed"
    yield "all", mixed, "table"
    yield "series as a table", mixed["b"], "table"
    for how in ("fixed", "table"):
        yield f"{how}/names are numbers", pd.DataFrame(np.arange(12).reshape(4, 3)), how
        yield f"{how}/several names", one.set_index(several), how
        yield f"{how}/times", mixed[["a"]].set_index(index.rename("time")), how
        yield f"{how}/zone", mixed[["a"]].set_index(index.tz_localize("Asia/Tokyo")), how
        yield f"{how}/texts", one.set_index(pd.Index(["é", "b", "c"], name="who")), how
        yield f"{how}/floats", one.set_index(pd.Index([0.5, 1.5, 2.5])), how


@pytest.fixture(scope="module")
def pandas_file(tmp_path_factory):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("tables")
    path, all_of_them = tmp_path_factory.mktemp("pandas") / "all.h5", {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pd.HDFStore(path, "w") as store:
            for name, table, how in frames(pd):
                store.put(name, table, format=how, data_columns=["a", "text"] if name == "all" else None)
                all_of_them[name] = table
    return path, all_of_them


def of_pandas(column):
    """A column or an index of pandas, as `plain` has it."""
    import pandas as pd

    found = []
    for value in column:
        value = value.to_pydatetime(warn=False) if isinstance(value, pd.Timestamp) else value
        value = value.to_pytimedelta() if isinstance(value, pd.Timedelta) else value
        found.append(None if value is pd.NaT or value is pd.NA else plain(value))
    return found


def test_tables_of_pandas(pandas_file):
    import pandas as pd

    path, all_of_them = pandas_file
    for library in ("torch", "numpy"):
        for name, truth in all_of_them.items():
            found = h5.load_frame(path, name, library=library)
            truth = truth.to_frame() if isinstance(truth, pd.Series) else truth
            assert list(found) == list(truth.columns) and found.rows == len(truth), name
            for column in truth.columns:
                assert plain(found[column]) == of_pandas(truth[column]), (name, column)
            if isinstance(truth.index, pd.MultiIndex):
                assert plain(found.index) == {n: of_pandas(truth.index.get_level_values(n)) for n in truth.index.names}
            else:
                assert plain(found.index) == of_pandas(truth.index), name
                assert found.index_name == truth.index.name


def test_parts_of_tables_of_pandas(pandas_file):
    path, all_of_them = pandas_file
    for name, columns in (
        ("all", ["kind", "a"]),
        ("numbers", ["flag", "b"]),
        ("objects", ["c", "a"]),
        ("text", ["text"]),
        ("table/several names", None),
        ("series", None),
    ):
        found, truth = h5.load_frame(path, name, columns=columns, rows=slice(1, 3)), all_of_them[name].iloc[1:3]
        truth = (
            truth.to_frame() if columns is None and truth.ndim == 1 else truth if columns is None else truth[columns]
        )
        assert plain(found) == {column: of_pandas(truth[column]) for column in truth.columns}
        assert found.rows == 2
    with pytest.raises(ValueError, match=r"no column 'q'. There are \['a', 'text'\]"):
        h5.load_frame(path, "text", columns=["q"])
    with pytest.raises(ValueError, match="which one of these tables"):
        h5.load_frame(path)
    numbers = h5.load_frame(path, "numbers")
    assert numbers.tensor("a", "c", "b").tolist() == [[i, i, torch.tensor(i / 3).item()] for i in range(5)]
    with pytest.raises(TypeError, match="'when' has no numbers"):
        numbers.tensor()


def test_pickles_run_nothing(tmp_path):
    """A pickle can call any function of Python. Ours only knows what pandas needs."""

    class Bad:
        def __reduce__(self):
            return open, (str(tmp_path / "written"), "w")

    for protocol in range(pickle.HIGHEST_PROTOCOL + 1):
        unpickled(pickle.dumps(Bad(), protocol))
        unpickled(pickle.dumps([Bad(), {"a": Bad()}], protocol))
        for value in ([1, "a", None], {"a": (1.5, True)}, "text", b"bytes"):
            assert unpickled(pickle.dumps(value, protocol)) == value
        array = np.array([["a", None], [1, 2.5]], dtype=object)
        assert unpickled(pickle.dumps(array, protocol)).tolist() == ["a", None, 1, 2.5]
        assert unpickled(pickle.dumps(np.float32(0.5), protocol)) == 0.5
    assert not list(tmp_path.iterdir())
    # A pickle that says it has an object of 4 GB, and one that is cut off.
    for damaged in (b"\x80\x04r\xff\xff\xff\x7f.", b"\x80\x05\x8e" + b"\xff" * 7 + b"\x00.", b"(lp0\n."):
        unpickled(damaged)


def test_the_real_table_of_pandas():
    path = next((path for path in paths() if path.name == "toptag.h5"), None)
    if path is None:
        pytest.skip("TORCHHDF5_DATA names no folder with it")
    pytest.importorskip("hdf5plugin")
    found = h5.load_frame(path, rows=slice(1000, 3000))
    with h5py.File(path) as file:
        table = file["table/table"][1000:3000]
    assert found.rows == 2000 and np.array_equal(found.index, table["index"])
    names = [name for name in found if name not in ("ttv", "is_signal_new")]
    assert np.array_equal(found.tensor(*names).numpy(), table["values_block_0"])


# netCDF.


def test_notes_of_netcdf(tmp_path):
    raw = np.array([[-5, 0, 7], [100, -999, 300]], dtype="i2")
    with h5py.File(tmp_path / "a.nc", "w") as file:
        for name, about, values in (
            ("packed", {"scale_factor": 0.01, "add_offset": 10.0, "_FillValue": np.int16(-999)}, raw),
            ("one", {"scale_factor": [np.float32(0.5)], "missing_value": np.array([7, 100], dtype="i2")}, raw),
            ("range", {"valid_range": np.array([0, 200], dtype="i2")}, raw),
            ("floats", {"valid_max": 20.0, "scale_factor": 0.1}, raw),
            ("other", {"_Unsigned": "true", "_FillValue": np.int8(-1), "scale_factor": 2.0}, raw.astype("i1")),
            ("large", {"scale_factor": 1e-3}, raw.astype("i4")),
            ("same", {"units": "m"}, raw),
        ):
            file.create_dataset(name, data=values, chunks=(1, 2), compression="gzip").attrs.update(about)
        file.create_dataset("nothing", (3,), dtype="f4", fillvalue=9.969209968386869e36)[1] = 2.5
        file["time"] = np.array([0, 36, 1_000_000], dtype="i4")
        file["time"].attrs["units"] = "hours since 1900-01-01 06:00:0.0"
        file["letters"] = np.array([list("ab\0"), list("xyz")], dtype="S1")
        file["text"] = ["a", "b"]
    file = h5.File(tmp_path / "a.nc")
    truth = {
        "packed": [[9.95, 10, 10.07], [11, None, 13]],
        "one": [[-2.5, 0, None], [None, -499.5, 150]],
        "range": [[None, 0, 7], [100, None, None]],
        "floats": [[-0.5, 0, 0.7], [10, -99.9, None]],
        "other": [[502, 0, 14], [200, 50, 88]],
        "large": [[-0.005, 0, 0.007], [0.1, -0.999, 0.3]],
        "nothing": [None, 2.5, None],
    }
    for name, values in truth.items():
        found, kind = h5.Decoded(file[name]), torch.float64 if name == "large" else torch.float32
        values = torch.tensor([[float("nan") if n is None else n for n in np.atleast_1d(row)] for row in values])
        assert found[...].dtype == kind and str(kind).endswith(found.dtype)
        assert torch.allclose(found[...].double(), values.double().reshape(found.shape), equal_nan=True, rtol=1e-6), (
            name
        )
    packed = h5.Decoded(file["packed"], "float64")
    assert packed[0, 2].item() == 7 * 0.01 + 10 and packed[..., [0, 2]].shape == (2, 2) and len(packed) == 2
    assert packed.crops([[0, 1], [1, 0]], (1, 2))[0].tolist() == [[10.0, 7 * 0.01 + 10]]
    assert packed.nbytes == 48 and "Decoded /packed" in repr(packed)
    assert torch.equal(h5.Decoded(file["same"])[...], torch.from_numpy(raw))
    assert h5.Decoded(file["letters"])[...] == ["ab", "xyz"] and h5.Decoded(file["text"])[1] == "b"
    begin = datetime(1900, 1, 1, 6)
    times = h5.Decoded(file["time"])[...]
    assert times.tolist() == [begin, begin + timedelta(hours=36), begin + timedelta(hours=10**6)]
    samples = h5.Samples(packed=h5.Decoded(file["packed"]), same=file["same"])
    assert sum(len(batch["packed"]) for batch in samples.batches(1)) == 2


@pytest.mark.parametrize(
    ("units", "begin"),
    [
        ("days since 1970-01-01", datetime(1970, 1, 1)),
        ("Hours since 2000-2-3 4:05", datetime(2000, 2, 3, 4, 5)),
        ("seconds since 2000-02-03T04:05:06Z", datetime(2000, 2, 3, 4, 5, 6)),
        ("msec since 2000-02-03 04:05:06.25 -6:00", datetime(2000, 2, 3, 10, 5, 6, 250000)),
        ("minutes since 1990-01-01 00:00:00 +0530", datetime(1989, 12, 31, 18, 30)),
        ("days since 0001-01-01", None),
        ("months since 2000-01-01", None),
        ("days since 2000-13-01", None),
        ("m s-1", None),
        ("days", None),
    ],
)
def test_units_of_time(tmp_path, units, begin):
    with h5py.File(tmp_path / "a.nc", "w") as file:
        file["t"], file["other"] = [0.5, 1.25], [1.0]
        file["t"].attrs["units"] = file["other"].attrs["units"] = units
        file["other"].attrs["calendar"] = "noleap"
    file = h5.File(tmp_path / "a.nc")
    found = h5.Decoded(file["t"])[...]
    if begin is None:
        assert torch.equal(found, file["t"][...])
    else:
        assert found.begin == begin and found.tolist()[0] > begin
    assert h5.Decoded(file["other"])[...].tolist() == [1]


def test_many_files_with_notes_of_their_own(tmp_path):
    """Programs that pack the pressure of each month as well as they can write another scale into each file."""
    dice, truth, times = np.random.default_rng(9), [], []
    for i, rows in enumerate((5, 0, 7, 1, 4)):
        raw = dice.integers(-9, 9, (rows, 3), dtype="i2")
        scale, offset, missing = 0.5 + i, 10.0 * i, i - 5
        truth.append(np.where(raw == missing, np.nan, raw * scale + offset))
        times += [datetime(2024, 1 + i, 1) + timedelta(hours=hour) for hour in range(rows)]
        with h5py.File(tmp_path / f"{i}.nc", "w") as file:
            file["x"], file["same"], file["t"] = raw, raw, np.arange(rows) * (1 if i % 2 else 60)
            file["x"].attrs.update({"scale_factor": scale, "add_offset": offset, "_FillValue": np.int16(missing)})
            file["same"].attrs["scale_factor"] = 2.0
            file["t"].attrs["units"] = f"{'hours' if i % 2 else 'minutes'} since 2024-{1 + i:02}-01"
            file["sign"] = raw
            file["sign"].attrs["_Unsigned"] = "true" if i == 2 else "false"
    truth, paths = np.concatenate(truth), [tmp_path / f"{i}.nc" for i in range(5)]
    nested = h5.join([h5.join(paths[:2], "x"), *(h5.File(path)["x"] for path in paths[2:4]), h5.join(paths[4:], "x")])
    for joined in (h5.join(paths, "x"), nested):
        found = pickle.loads(pickle.dumps(h5.Decoded(joined, "float64")))
        assert found.dtype == "float64" and len(found) == 17
        some = [16, 0, 5, 4, 5, -1, 12]
        keys = [..., (), slice(None), slice(3, 14), slice(2, 2), slice(1, None, 4), 11, -17, some]
        keys += [np.array(some), np.arange(17) % 3 == 0, (slice(4, 13), 1), (some, slice(0, 2)), (..., 2), (6, 1), []]
        for key in keys:
            wanted = truth[key] if not isinstance(key, list) or key else truth[:0]
            assert np.array_equal(found[key].numpy(), wanted, equal_nan=True), key
        boxes = found.crops([[3, 0], [9, 1], [0, 0]], (6, 2)).numpy()
        assert np.array_equal(boxes, np.stack([truth[3:9, :2], truth[9:15, 1:], truth[:6, :2]]), equal_nan=True)
        assert np.array_equal(found.crops([3, 11], (4,)).numpy(), np.stack([truth[3:7], truth[11:15]]), equal_nan=True)
        samples = h5.Samples(x=found, window=3)
        assert np.array_equal(samples[[1, 14]]["x"].numpy(), np.stack([truth[1:4], truth[14:17]]), equal_nan=True)
    assert h5.Decoded(h5.join(paths, "t"))[...].tolist() == times
    assert h5.Decoded(h5.join(paths, "same"))._about.ends is None
    with pytest.raises(ValueError, match="numbers have a sign, and in others not"):
        h5.Decoded(h5.join(paths, "sign"))


def test_netcdf_against_its_library(tmp_path):
    netcdf = pytest.importorskip("netCDF4")
    dice, made = np.random.default_rng(6), []
    with netcdf.Dataset(tmp_path / "a.nc", "w") as file:
        file.createDimension("x", 50)
        for kind in ("i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"):
            for about in (
                {},
                {"scale_factor": 0.25, "add_offset": -3.0},
                {"missing_value": np.array([5, 9], dtype=kind)},
                {"valid_min": np.array(3, dtype=kind), "scale_factor": np.float32(-1.5)},
                {"_Unsigned": "true", "valid_range": np.array([1, 100], dtype=kind)},
            ):
                fill = np.array(7, dtype=kind) if len(made) % 2 else None
                one = file.createVariable(f"v{len(made)}", kind, ("x",), fill_value=fill, zlib=len(made) % 3 == 0)
                one.setncatts(about)
                one.set_auto_maskandscale(False)
                # The library fills what nobody writes.
                one[: 30 if fill is None else 50] = dice.integers(0, 12, 30 if fill is None else 50).astype(kind)
                made.append(one.name)
    file = h5.File(tmp_path / "a.nc")
    with netcdf.Dataset(tmp_path / "a.nc") as other:
        for name in made:
            found, truth = h5.Decoded(file[name], "float64")[...], other[name][...]
            kind = other[name].dtype.kind
            if name in ("v0", "v5"):  # that library masks nothing in single bytes without a word about it
                truth = np.ma.masked_array(truth, False)
            truth = np.ma.filled(truth.astype("f8"), np.nan)
            assert np.allclose(found.double().numpy(), truth, rtol=1e-6, equal_nan=True), (name, kind, file[name].attrs)


def test_real_files_of_netcdf():
    netcdf = pytest.importorskip("netCDF4")
    files = [path for path in paths() if path.suffix == ".nc"]
    if not files:
        pytest.skip("TORCHHDF5_DATA names no folder with them")
    for path in files:
        file = h5.File(path)
        with netcdf.Dataset(path) as other:
            for name, truth in other.variables.items():
                if truth.dtype is str or truth.dtype.kind == "S":
                    continue
                found = h5.Decoded(file[name], "float64")
                found = (found if found._about.times is None else found.dataset)[...]
                truth = np.ma.filled(np.ma.asarray(truth[...], dtype="f8"), np.nan)
                scale = max(1e-30, np.nanmax(np.abs(truth), initial=0))
                assert np.allclose(found.double() / scale, truth / scale, rtol=0, atol=1e-6, equal_nan=True), name


# MATLAB.


@pytest.fixture(scope="module")
def matlab_file(tmp_path_factory):
    """What MATLAB writes for its plain types."""
    path = tmp_path_factory.mktemp("matlab") / "a.mat"
    with h5py.File(path, "w", userblock_size=512) as file:

        def put(where, name, kind, values, **about):
            values = np.asarray(values)
            one = where.create_dataset(name, data=values.T if values.ndim > 1 else values)
            one.attrs["MATLAB_class"] = np.bytes_(kind)
            one.attrs.update({f"MATLAB_{key}": value for key, value in about.items()})
            return one.ref

        def text(where, name, *lines):
            letters = np.array([[ord(letter) for letter in line] for line in lines], dtype="u2")
            return put(where, name, "char", letters, int_decode=np.int32(2))

        refs = file.create_group("#refs#")
        put(file, "matrix", "double", np.arange(6.0).reshape(2, 3))
        put(file, "cube", "int16", np.arange(24, dtype="i2").reshape(2, 3, 4))
        put(file, "flag", "logical", np.array([[1, 0]], dtype="u1"), int_decode=np.int32(1))
        put(file, "number", "single", np.array([[2.5]], dtype="f4"))
        put(file, "complex", "double", np.array([[(1.0, 2.0)]], dtype=[("real", "f8"), ("imag", "f8")]))
        put(file, "empty", "double", np.array([0, 3], dtype="u8"), empty=np.uint8(1))
        put(file, "no_text", "char", np.array([0, 0], dtype="u8"), empty=np.uint8(1))
        text(file, "text", "héllo")
        text(file, "lines", "ab", "cd")
        cells = [put(refs, "a", "double", [[1.0, 2.0]]), text(refs, "b", "x")]
        put(file, "cell", "cell", np.array([cells], dtype=h5py.ref_dtype))
        put(file, "cells", "cell", np.array([cells, cells[::-1]], dtype=h5py.ref_dtype))
        struct = file.create_group("struct")
        struct.attrs["MATLAB_class"] = np.bytes_("struct")
        names = np.empty(2, dtype=object)
        names[:] = [np.array(list("name"), dtype="S1"), np.array(list("a"), dtype="S1")]
        struct.attrs.create("MATLAB_fields", names, dtype=h5py.vlen_dtype("S1"))
        put(struct, "a", "double", [[7.0]])
        text(struct, "name", "me")
        many = file.create_group("structs")
        many.attrs["MATLAB_class"] = np.bytes_("struct")
        many.create_dataset("a", data=np.array([cells], dtype=h5py.ref_dtype).T)
        sparse = file.create_group("sparse")
        sparse.attrs.update({"MATLAB_class": np.bytes_("double"), "MATLAB_sparse": np.uint64(3)})
        sparse["data"], sparse["ir"], sparse["jc"] = (
            [1.0, 2.0, 3.0],
            np.array([0, 2, 1], "u8"),
            np.array([0, 2, 3], "u8"),
        )
        function = file.create_group("function")
        function.attrs.update({"MATLAB_class": np.bytes_("function_handle"), "MATLAB_object_decode": np.int32(1)})
        text(function, "function_handle/function", "sf%0@(x)x+1")
    with open(path, "r+b") as file:
        file.write(b"MATLAB 7.3 MAT-file".ljust(124) + b"\0\2IM")
    return path


@pytest.mark.parametrize("library", LIBRARIES)
def test_variables_of_matlab(matlab_file, library):
    if library == "jax":
        pytest.importorskip("jax")
    names = None
    if library == "jax":  # it has no float64 without a setting
        names = ["cube", "flag", "number", "text", "lines", "no_text", "function"]
    elif library == "numpy" and not find_spec("scipy"):
        names = ["matrix", "cube", "complex", "empty", "cells", "struct", "structs"]
    found = h5.load_matlab(matlab_file, names, library=library)
    truth = {
        "matrix": [[0, 1, 2], [3, 4, 5]],
        "cube": np.arange(24).reshape(2, 3, 4).tolist(),
        "flag": [[True, False]],
        "number": [[2.5]],
        "complex": [[1 + 2j]],
        "empty": [],
        "no_text": "",
        "text": "héllo",
        "lines": ["ab", "cd"],
        "cell": [[[1, 2]], "x"],
        "cells": [[[[1, 2]], "x"], ["x", [[1, 2]]]],
        "struct": {"name": "me", "a": [[7]]},
        "structs": [{"a": [[1, 2]]}, {"a": "x"}],
        "sparse": [[1, 0], [0, 3], [2, 0]],
        "function": "@(x)x+1",
    }
    assert {name: plain(value) for name, value in found.items()} == {
        name: truth[name] for name in names or sorted(truth)
    }
    assert "int16" in str(found["cube"].dtype) and tuple(found["cube"].shape) == (2, 3, 4)
    if names is None:
        assert tuple(found["empty"].shape) == (0, 3) and list(found["struct"]) == ["name", "a"]


def test_variables_of_matlab_without_axes_of_length_one(matlab_file):
    found = h5.load_matlab(matlab_file, ["number", "cell", "struct", "flag", "matrix"], squeeze=True)
    assert found["number"] == 2.5 and isinstance(found["number"], float) and found["struct"] == {"name": "me", "a": 7}
    assert plain(found["cell"]) == [[1, 2], "x"] and found["flag"].tolist() == [True, False]
    assert found["matrix"].shape == (2, 3)
    assert h5.load_matlab(matlab_file, "struct/name") == "me"


def test_older_files_of_matlab(tmp_path):
    (tmp_path / "old.mat").write_bytes(b"MATLAB 5.0 MAT-file".ljust(200))
    with pytest.raises(OSError, match=r"saved without -v7.3, which scipy.io.loadmat"):
        h5.load_matlab(tmp_path / "old.mat")


@pytest.fixture(scope="module")
def files_of_matlab():
    """Files from MATLAB itself, which are the tests of the package mat-io."""
    path = next((path for path in paths(PACKED)), None)
    if path is None:
        pytest.skip("TORCHHDF5_DATA names no folder with them")
    found = {}
    with tarfile.open(path) as archive:
        for part in archive:
            if part.name.endswith("_v73.mat"):
                name = part.name.rpartition("/")[2].removeprefix("test_").removesuffix("_v73.mat")
                found[name] = archive.extractfile(part).read()
    return found


def test_objects_of_matlab(files_of_matlab):
    def load(file, name):
        return h5.load_matlab(io.BytesIO(files_of_matlab[file]), name)

    table = load("tables", "table_time")
    assert isinstance(table, h5.Table)
    assert load("time", "dt_tz").tolist()[0].isoformat() == "2025-04-01T12:00:00-04:00"
    assert load("maps", "map_char_keys").keys() == {"a", "b"}
    assert plain(load("maps", "dict_numeric_keys")) == {1: "apple", 2: "banana", 3: "cherry"}
    assert plain(load("maps", "dict_empty")) == {}
    ordered = load("tables", "cat_ordered")
    assert ordered.is_ordered and ordered.names == ["small", "medium", "large"]
    assert plain(load("tables", "cat_missing")) == ["cat", None, "dog", "mouse"]
    names = load("tables", "timetable_multi_col")
    assert plain(names) == {"data2": [[1, 4], [2, 5], [3, 6]]} and isinstance(names.index, h5.Times)
    added = load("dynamic", "obj")
    assert (added.kind, plain(added)) == ("TestClasses.BasicDynamic", {"Name": "Example", "DynamicData": [[42]]})
    foreign = load("type_systems", "javatype")
    assert isinstance(foreign, h5.MatlabObject) and foreign.kind.startswith("java")


# These come in another form than from mat-io, and the test above looks at some of them.
OTHER = ("dict_", "cat_", "cdur_", "javatype", "handletype", "obj", "dt_tz", "table_name_clash", "table_multi_col_data")
OTHER += ("table_with_objects", "timetable_multi_col")


def parts(value):
    """Everything in it in order, but not which lists are in which."""
    if isinstance(value, dict):
        for name, one in value.items():
            yield str(name)
            yield from parts(one)
    elif isinstance(value, list):
        for one in value:
            yield from parts(one)
    elif value != "":
        yield value.replace(tzinfo=None) if isinstance(value, datetime) else value


def of_matio(value):
    """What mat-io gives, as `plain` has it."""
    import pandas as pd

    if value is None:
        return []
    if hasattr(value, "_name_"):
        return value.name
    if type(value).__name__ == "MatlabOpaque":
        return of_matio(value.properties)
    if isinstance(value, pd.DataFrame):
        return {name: [of_matio(one) for one in value[name]] for name in value.columns}
    if hasattr(value, "toarray"):
        return value.toarray().tolist()
    if hasattr(value, "items"):
        return {name: of_matio(one) for name, one in value.items()}
    if isinstance(value, np.ndarray) and value.dtype.names:
        return [{name: of_matio(one[name]) for name in value.dtype.names} for one in value.ravel()]
    if isinstance(value, np.ndarray):
        return [of_matio(one) for one in value.ravel()]
    if isinstance(value, (np.datetime64, np.timedelta64)):
        value = pd.NaT if np.isnat(value) else value.astype(f"{value.dtype.kind}8[us]").item()
    if isinstance(value, (pd.Timestamp, pd.Timedelta)):
        return of_pandas([value])[0]
    return None if value is pd.NA or value is pd.NaT else plain(value)


def test_matlab_against_matio(files_of_matlab, tmp_path):
    matio = pytest.importorskip("matio")
    count = 0
    for file, content in files_of_matlab.items():
        path = tmp_path / f"{file}.mat"
        path.write_bytes(content)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            truth, found = matio.load_from_mat(path), h5.load_matlab(path)
        for name in found:
            if name.startswith(OTHER) or type(truth[name]).__name__ == "MatlabFunction":
                continue
            assert list(parts(plain(found[name]))) == list(parts(of_matio(truth[name]))), (file, name)
            count += 1
    assert count > 100


# All of them.


def test_damage(tmp_path, sparse, matlab_file, request):
    """Any file gives an error or an answer, and no surprise."""
    jobs = [(matlab_file, h5.load_matlab), (sparse[0], lambda path: h5.load_anndata(path, ["new", "old", "10x"]))]
    try:
        path, tables = request.getfixturevalue("pandas_file")
        jobs.append((path, lambda path: [h5.load_frame(path, name) for name in tables]))
    except pytest.skip.Exception:
        pass
    dice = random.Random(8)
    for path, load in jobs:
        content = path.read_bytes()
        used = [at for at in range(0, len(content), 64) if any(content[at : at + 64])]
        for _ in range(150):
            damaged = bytearray(content)
            for _ in range(dice.choice([1, 4, 30])):
                at = min(dice.choice(used) + dice.randrange(64), len(content) - 1)
                damaged[at] = dice.randrange(256)
            try:
                load(io.BytesIO(damaged))
            except (OSError, ValueError, KeyError, NotImplementedError, MemoryError):
                pass


def test_what_columns_can_be():
    table = h5.Table({"a": torch.arange(3), "b": torch.rand(3, 2)}, ["x", "y", "z"])
    assert table.tensor().shape == (3, 3) and table.rows == 3 and repr(table) == "<Table of 3 rows: a, b>"
    assert table.tensor("a", dtype=torch.float16).dtype == torch.float16
    assert h5.Table().rows == 0
    with pytest.raises(ValueError, match="two columns with the name 'a'"):
        h5.Table([("a", [1]), ("a", [2])])
    kinds = h5.Categories(torch.tensor([1, 0, -1]), ["u", "v"])
    assert (len(kinds), kinds[0], kinds[2], kinds.tolist()) == (3, "v", None, ["v", "u", None])
    assert repr(kinds) == "<Categories: 3 entries with 2 names>"
    times = h5.Times(torch.tensor([1.5, float("nan")]), "D", zone="Europe/Paris")
    assert times.tolist()[1] is None and times.tolist()[0].isoformat() == "1970-01-02T13:00:00+01:00"
    assert times[0].tolist().date() == date(1970, 1, 2) and len(times) == 2
    assert repr(times) == "<Times: 2 times since 1970-01-01 00:00:00 in D, Europe/Paris>"
    assert h5.Times(torch.tensor([-1]), "ms", begin=None).tolist() == [timedelta(milliseconds=-1)]
