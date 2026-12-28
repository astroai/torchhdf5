# Files of other programs

MATLAB, pandas, AnnData and netCDF use HDF5, but each of them has its own way to put tables, texts or units into it. These
functions know them. They need neither these programs nor their packages.

| Files | | What you get |
| --- | --- | --- |
| MATLAB, saved with `-v7.3` | `h5.load_matlab(path)` | a dict of all variables |
| pandas, `DataFrame.to_hdf` | `h5.load_frame(path)` | a table |
| AnnData, `.h5ad` | `h5.load_anndata(path)` | a dict of `X`, `obs`, `var` and so on |
| AnnData and 10x Genomics, for training | `h5.SparseRows(group)` | any rows of a sparse matrix |
| netCDF-4, and others with CF attributes | `h5.Decoded(dataset)` | real units, NaN for what is missing, and times |

All of them take `library="jax"` or `"numpy"` as well, those that take a path as their own argument, and the others from the
`File`.

## Tables

A `Table` is a dict of columns. Numbers are tensors and texts are lists. Two more kinds are there because tensors have no such
types:

```python
import torch
import torchhdf5 as h5

table = h5.Table(
    {
        "age": torch.tensor([31, 40, 25]),
        "weight": torch.tensor([60.5, 80.0, 71.0]),
        "group": h5.Categories(torch.tensor([1, 0, 1]), ["ill", "well"]),
        "visit": h5.Times(torch.tensor([19000, 19002, 19002]), "D"),
    },
    index=["a", "b", "c"],
)
table.tensor("age", "weight")  # tensor([[31.0000, 60.5000], [40.0000, 80.0000], [25.0000, 71.0000]])

table["group"].codes  # tensor([1, 0, 1])
table["group"].tolist()  # ['well', 'ill', 'well']
table["visit"][0].tolist().isoformat()  # '2022-01-08T00:00:00'
table.index, table.rows  # (['a', 'b', 'c'], 3)
```

`Categories` have a number for each entry, which can be the label for a classifier, and -1 stands for a missing one. `Times`
have the numbers of the file, and say in which unit they are, since when they count, and in which time zone the program wants
to show them.

## MATLAB

```python no-run
data = h5.load_matlab("experiment.mat")
data["signal"]  # a matrix as in MATLAB, with the same axes
data["subject"]["name"]  # a struct is a dict, a cell array a list, and text a str
data["trials"].tensor("start", "stop")  # a table

h5.load_matlab("experiment.mat", "subject/age")  # only that
h5.load_matlab("experiment.mat", squeeze=True)  # 5 in place of tensor([[5.]])
```

The file has the axes the other way round, and that is turned back without a copy. Objects of the classes `table`, `timetable`,
`string`, `categorical`, `datetime`, `duration`, `containers.Map` and `dictionary` become what Python has for them. MATLAB does
not say how it saves these, so this uses what [others have found out](https://github.com/foreverallama/matio). Any other
object is a `MatlabObject`, a dict of its properties. Older files, saved without `-v7.3`, are no HDF5 files. SciPy reads them.

A large array does not have to be read at once: `h5.File("experiment.mat")["signal"]` is a dataset as any other, with the axes
as in the file.

## pandas

```python no-run
table = h5.load_frame("results.h5")
table = h5.load_frame("store.h5", "runs/first", columns=["energy", "time"], rows=slice(0, 1000))
features, label = table.tensor("energy", "time"), table["label"]
```

This reads both formats of pandas, `"fixed"` and `"table"`, with an index of several levels, categories, times and time zones.

pandas puts texts into pickles, and to open a pickle can run any program that somebody has hidden in it. `load_frame` takes
only texts and numbers from them, and never runs anything.

## AnnData and 10x Genomics

```python no-run
cells = h5.load_anndata("cells.h5ad")
cells["X"]  # a sparse matrix of PyTorch, or a tensor
cells["obs"]["cell_type"].codes  # the labels
cells["var"].index  # the names of the genes

h5.load_anndata("cells.h5ad", "layers/counts")  # only that
```

It reads what all versions of AnnData since 0.5 have written, and the parts of files of MuData too.

If a matrix is too large for the memory, `SparseRows` reads any of its rows. The answer has a 0 where the file has nothing,
which is what a model wants. Here is a small file that is arranged like those of 10x Genomics, and an epoch of training:

```python
counts = torch.poisson(torch.full((1000, 50), 0.2))
rows, genes = counts.nonzero(as_tuple=True)
matrix = {
    "data": counts[rows, genes].int(),
    "indices": genes,
    "indptr": torch.cat([torch.zeros(1, dtype=torch.int64), (counts > 0).sum(1).cumsum(0)]),
    "shape": torch.tensor([50, 1000]),
}
h5.save("cells.h5", {"matrix": matrix, "label": torch.arange(1000) % 4}, compression="gzip")

file = h5.File("cells.h5")
cells = h5.SparseRows(file["matrix"])
cells.shape  # (1000, 50)
torch.equal(cells.read([7, 900, 3], dtype="float32"), counts[[7, 900, 3]])  # True

samples = h5.Samples(counts=cells, label=file["label"], dtypes={"counts": "float32"})
for batch in samples.batches(64, seed=0):
    batch["counts"], batch["label"]

some_genes = h5.SparseRows(file["matrix"], columns=[4, 17, 30])
some_genes[:10].shape  # (10, 3)
cells.sparse([7, 900]).layout == torch.sparse_csr  # True
```

A GPU gets only the numbers that are not 0, and makes the rows there. If the file has the numbers of a gene next to each other,
not those of a cell (`csc_matrix`), single cells take as long as all of them, and `SparseRows` says so.

## netCDF

A netCDF-4 file is an HDF5 file, and `h5.File` opens it. Its [axes](reading.md#tables-texts-and-lists) are there as `dims`. But
many of these files have whole numbers in place of temperatures or pressures, and attributes that say what they stand for:

```python
with h5.File("sea.nc", "w") as file:
    file["sst"] = torch.tensor([[1825, 1830, -999], [1790, 1795, 1801]], dtype=torch.int16)
    file["sst"].attrs.update({"scale_factor": 0.01, "_FillValue": -999, "units": "Celsius"})
    file["time"] = torch.tensor([0, 24])
    file["time"].attrs["units"] = "hours since 2024-01-01"

file = h5.File("sea.nc")
sst = h5.Decoded(file["sst"])
sst[0]  # tensor([18.2500, 18.3000, nan])
sst.dtype, sst.shape  # ('float32', (2, 3))
h5.Decoded(file["time"])[1].tolist().isoformat()  # '2024-01-02T00:00:00'

samples = h5.Samples(sst=sst, window=2)
samples[0]["sst"].shape  # (2, 3)
```

It knows `scale_factor`, `add_offset`, `_FillValue`, `missing_value`, `valid_range`, `valid_min`, `valid_max`, `_Unsigned` and the
number that the netCDF library writes where nobody has written anything. A value is calculated with 64 bits and then rounded once.
Whole numbers of one or two bytes become `float32`, and longer ones `float64`, unless you say
`h5.Decoded(dataset, "float32")`. A calendar that Python does not have, such as one without leap years, leaves the numbers of the
times as they are.

Many programs choose a scale for each file, so that the same number means something else in the next one. `h5.join` puts the
numbers together as they are, and its attributes are those of the first file. `h5.Decoded(h5.join(paths, "sst"))` looks at the
notes of every file, and uses each for its own rows.
