# All classes and functions

This page is made from the package by `python docs/reference.py`. `help(h5.File)` shows the same.

## Files

### `h5.File`

```python
File(
    source: Any,
    mode: Literal['r', 'r+', 'a', 'w', 'w-', 'x']='r',
    library: Library='torch',
    *,
    device: Any=None,
    cache: bool=True,
    other_files: Literal['folder', 'anywhere', 'never']='folder',
    fill_missing: bool=False,
    while_written: bool=False,
    threads: int | None=None,
    userblock_size: int=0,
    memb_size: int | None=None,
    **options: Any,
)
```

An HDF5 file.

`source` is a path, an address such as "s3://bucket/data.h5", the bytes of a file, or an object that is open for
reading. `library` says what tensors are made: "torch", "jax", "numpy", or None for arrays that any library can take.
`device` is where those of PyTorch or JAX are, such as "cuda", or one of `jax.devices()`, or a sharding.

With the `mode` "r", the file stays as it is. "r+" can change it, "w" makes an empty file, also if there is one with
this name, "x" or "w-" makes one if there is none, and "a" makes one or changes the one that is there. Each change is
a single step for the file: a program that ends too early leaves it as it was before a change or after it. Rows that
share a chunk are in memory until `flush`, `close` or the end of the program. One program at a time can change a file,
and `threads` says how many of its threads pack chunks.

With `cache`, decoded chunks stay in memory for whoever wants another part of them. `keep_unpacked` says how many bytes
those of all files may take. `other_files` says which files this one may lead to:
those in its "folder", those "anywhere", or "never" any. With `fill_missing`, data in files that are missing has the
fill value, and otherwise it is an error. `efile_prefix` is a folder where files without any format are looked for
first, and `virtual_prefix` one for the files of virtual datasets.

It is an error to read a file that another program has open to write, because what is in it may be incomplete. With
`while_written` it can be read. h5py calls this `swmr`, which works as well. `locking=False` does not ask whether anybody
has the file open. With `libver="latest"`, others can read a new file while it changes, see `share`.

`fs_strategy`, `fs_persist`, `fs_threshold` and `fs_page_size` say how a new file uses its room, as in h5py, and
`alignment_threshold`, `alignment_interval` and `meta_block_size` where new things go. Other choices of h5py, such as
`rdcc_nbytes`, change nothing here.

A file can be in several parts of `memb_size` bytes. Then `source` has a place for their numbers, such as
"data-%05d.h5". With `driver="split"`, the numbers are in a file of their own: "data" is then in "data-m.h5" and "data-r.h5".
`meta_ext` and `raw_ext` change these ends. To read both, the path of the first one is enough.

- **`filename: str | None`**  
  The path, or None if the file is only in memory.
- **`mode: str`**  
  "r" if the file is open to be read, and "r+" if it can change.
- **`userblock_size: int`**  
  So many bytes are in front of it, with which everybody can do what they want.
- **`flush() -> None`**  
  Writes what is in memory to the file, so that other programs see it.
- **`share() -> None`**  
  Lets other programs read the file while it changes (SWMR), also those with the HDF5 library. They see what was written before the last `flush`. The file has to be made with `libver="latest"`.
- **`close() -> None`**  
  Writes what is in memory to the file, and closes it. After that, neither it nor its datasets can be used, and other programs can change it. Tensors that it has given out stay as they are.

### `h5.Group`

A group of datasets and of other groups. It is used like a dict.

- **`name: str | None`**  
  The path of the group, or None if no name leads to it.
- **`file: File`**  
  The file that it is in.
- **`parent: Group`**  
  The group that it is in. For the first group of a file, that is this one itself.
- **`attrs: Attributes`**  
  What is noted about the group, like a dict. See `Attributes`.
- **`ref: Reference`**  
  The place of this group, which can be an element or an attribute somewhere else in the file.
- **`keys() -> list[str]`**  
  The names of what is in it: in the order in which they were given, if the file knows it, and otherwise sorted.
- **`values() -> list[Group | Dataset | Datatype | None]`**  
  What is in it. A link that leads nowhere is None.
- **`items() -> list[tuple[str, Group | Dataset | Datatype | None]]`**  
  The names, each with what it leads to.
- **`get(path: str, default: Any=None, getclass: bool=False, getlink: bool=False) -> Any`**  
  `group[path]`, or `default` if there is nothing. With `getclass`, it is the class of the object. With `getlink`, it is how the name leads there: `HardLink`, `SoftLink` or `ExternalLink`.
- **`visit(work: Callable[[str], Any]) -> Any`**  
  Calls a function with the path of everything below this group, until it returns something else than None, which is the answer. A group comes before what is in it, and otherwise the names are in order. See `walk` for the rest.
- **`visititems(work: Callable[[str, Any], Any]) -> Any`**  
  Does what `visit` does, for a function that also gets the group or the dataset itself.
- **`links() -> dict[str, str | tuple[str, str]]`**  
  Where the links that lead elsewhere lead: a path for each of their names, or a file and a path in it.
- **`walk(*, all_names: bool=False) -> list[tuple[str, Group | Dataset | Datatype]]`**  
  The paths of all groups and datasets below this one, each with its object: a group before what is in it, and otherwise by name, as for `visititems`. Links to other places are not followed. An object with several names comes with the first of them. With `all_names`, a dataset also comes with the others.
- **`load(paths: Sequence[str] | None=None, *, out: dict[str, Any] | None=None, threads: int | None=None) -> dict[str, Any]`**  
  Everything that `walk` finds, in memory: a dict for each group, with what `dataset[...]` is for each dataset. Many small datasets are read at the same time. A dataset with several names is the same tensor under each of them.
- **`create_group(name: str, track_order: bool | None=None) -> Group`**  
  Makes a group, and those that it is in. With `track_order`, it knows in which order its names were given. If that is false, it does not know that of its attributes either.
- **`require_group(name: str) -> Group`**  
  The group with this name, which is made if it is not there.
- **`create_dataset(name: str, shape: Shape | None=None, dtype: Any=None, data: Any=None, *, chunks: Chunks=None, maxshape: int | Sequence[int | None] | None=None, compression: Codec=None, compression_opts: Any=None, shuffle: bool | None=None, fletcher32: bool | None=None, fillvalue: Any=None, attrs: dict[str, Any] | None=None, track_order: bool | None=None, **options: Any) -> Dataset`**  
  Makes a dataset, with the arguments of h5py: from `data`, or with a `shape` and a `dtype`, full of `fillvalue`.
- **`create_virtual_dataset(name: str, layout: VirtualLayout | Dataset, fillvalue: Any=None, track_order: bool | None=None) -> Dataset`**  
  Makes a dataset whose elements are in other ones, as a `VirtualLayout` says. It also takes a dataset that `join` has made. What has no part has the `fillvalue`.
- **`build_virtual_dataset(name: str, shape: Shape, dtype: Any=None, maxshape: int | Sequence[int | None] | None=None, fillvalue: Any=None) -> AbstractContextManager[VirtualLayout]`**  
  Makes a virtual dataset with a `with` block, which gives the `VirtualLayout` that is to be filled.
- **`require_dataset(name: str, shape: Shape, dtype: Any, exact: bool=False, **options: Any) -> Dataset`**  
  The dataset with this name, which is made if it is not there. If it is, it has to have this shape, and a type to which this one can be converted, or exactly this type with `exact`.
- **`write(name: str, data: Any=None, *, compression: Codec=None, level: int | Sequence[int] | None=None, chunks: Chunks=None, shuffle: bool | None=None, checksum: bool=False, attrs: dict[str, Any] | None=None, table: bool=False, dtype: Any=None, shape: Shape | None=None, maxshape: int | Sequence[int | None] | None=None, fillvalue: Any=None) -> None`**  
  Writes a tensor, a number, a text, lists of them, or a dict of all these, which becomes a group. The arguments are those of `Writer.write`.
- **`append(name: str, data: Any, *, compression: Codec=None, level: int | Sequence[int] | None=None, chunks: Chunks=None, shuffle: bool | None=None, checksum: bool=False, dtype: Any=None) -> None`**  
  Adds rows at the end of a dataset. If it is not there, it is made, and these are its first rows. The arguments are those of `Writer.append`.
- **`update(self, values: Mapping[str, Any] | Iterable[tuple[str, Any]] | None=None, /, **named: Any) -> None`**  
  Does `group[name] = value` for all of these. They can be whatever a dict can be made of.
- **`clear() -> None`**  
  Removes everything that is in this group.
- **`move(source: str, dest: str) -> None`**  
  Gives something another name, which can be in another group.
- **`copy(source: str | Group | Dataset | Datatype, dest: str | Group, name: str | None=None, shallow: bool=False, expand_soft: bool=False, expand_external: bool=False, expand_refs: bool=False, without_attrs: bool=False) -> None`**  
  Copies a dataset or a group with everything in it. `source` is a path in this group, or something in any file. `dest` is a path in this group, or another group, which can be in another file. Then the copy has the same name there, or this `name`. Chunks are copied as they are, without unpacking.

### `h5.Dataset`

Numbers, texts or lists in a file. Nothing is read before somebody asks for it: `dataset[0:10]` reads a tensor.

An index has numbers, slices, an ellipsis and one list of numbers in any order, or a tensor of them, or one of bool.
If the elements have several parts, the tensors come as a dict, and a name in the index reads only that part. A list of
names reads these parts as a dict, even if it has only one name.

- **`name: str | None`**  
  The path of the dataset, or None if no name leads to it.
- **`attrs: Attributes`**  
  What is noted about the dataset, like a dict. See `Attributes`.
- **`file: File`**  
  The file that it is in.
- **`parent: Group`**  
  The group that it is in.
- **`shape: tuple[int, ...] | None`**  
  The length of each axis. It is None if the file says that the dataset has no elements at all, not even one.
- **`maxshape: tuple[int | None, ...] | None`**  
  How long each axis can get, or None if there is no limit.
- **`ndim: int`**  
  How many axes it has.
- **`size: int`**  
  How many elements it has.
- **`nbytes: int`**  
  How many bytes the elements take in memory.
- **`dtype: Any`**  
  The type of the tensors that it makes, as their library has it. For elements with several parts, it is a dict.
- **`chunks: tuple[int, ...] | None`**  
  The shape of the pieces in which the file has it, or None if it is in one piece.
- **`parts: list[int] | None`**  
  How many rows it has of each dataset, if `join` has made it of several. Otherwise it is None.
- **`filters: list[tuple[str, list[int]]]`**  
  The filters of the chunks, each with its parameters.
- **`filter_ids: list[int]`**  
  The numbers of the filters, as the HDF Group gives them out.
- **`compression: str | None`**  
  The name of the filter that makes the chunks smaller, such as "gzip", or None.
- **`compression_opts: int | tuple[int, ...] | None`**  
  The level of "gzip", or the parameters of another filter that makes the chunks smaller. None if it has none.
- **`shuffle: bool`**  
  Whether the bytes of the numbers are sorted before they are compressed.
- **`fletcher32: bool`**  
  Whether each chunk has a checksum.
- **`fillvalue: Any`**  
  The value of elements that nobody has written, as a plain value of Python.
- **`dims: Axes`**  
  The names of the axes, and the datasets that say what is where along them. See `Axes`.
- **`fields: list[str]`**  
  The names of the parts of an element. It is empty if an element is one number, text or list.
- **`labels: dict[str, int] | None`**  
  What the numbers mean, if they have names in the file.
- **`external: list[tuple[str, int, int | None]] | None`**  
  The parts of files without any format that have its elements, one after the other: the path of each, its first byte there, and how many bytes there are, or None for all that come. It is None for any other dataset.
- **`is_virtual: bool`**  
  Whether its elements are in other datasets.
- **`virtual_sources() -> list[Any]`**  
  The parts of a virtual dataset, each with an index for the place that it has here (`vspace`), the name of its file, the name of a dataset in it, and an index for its elements there (`src_space`).
- **`ref: Reference`**  
  The place of this dataset, which can be an element or an attribute somewhere else in the file.
- **`is_scale: bool`**  
  Whether it is such a dataset.
- **`make_scale(name: str='') -> None`**  
  Makes this dataset one that says what is where along an axis of others, such as times or wavelengths.
- **`len() -> int`**  
  The same as `len(dataset)`.
- **`astype(dtype: Any) -> Dataset`**  
  The same dataset, but its tensors have this type. `read` says what happens to the numbers.
- **`asstr(encoding: str | None=None, errors: str='strict') -> Dataset`**  
  The dataset itself, because text always comes as `str`. Bytes that are no UTF-8 are in it as Python's "surrogateescape" has them.
- **`iter_chunks(sel: Any=None) -> Iterator[tuple[slice, ...]]`**  
  The parts of the dataset that are packed together: an index for each chunk, or for each one that `sel` touches.
- **`write_direct(source: Any, source_sel: Any=None, dest_sel: Any=None) -> None`**  
  Writes an array or a tensor. `source_sel` is an index for `source`, and `dest_sel` one for the dataset.
- **`resize(size: Shape, axis: int | None=None) -> None`**  
  Gives the dataset another shape, or another length for one `axis`. New elements have the fill value. It has to have a `maxshape` that allows this.
- **`append(data: Any) -> None`**  
  Adds rows at the end of the first axis.
- **`read_direct_chunk(offset: Shape) -> tuple[int, bytes]`**  
  The chunk that begins at `offset`, packed as it is in the file, and a number with a bit for each filter that it was written without. It is a `KeyError` if the file does not have it.
- **`write_direct_chunk(offset: Shape, data: Any, filter_mask: int=0) -> None`**  
  Writes the chunk that begins at `offset`. `data` are its bytes, which are packed already as the filters of the dataset would do it. `filter_mask` has a bit for each filter that was left out.
- **`read_direct(dest: Any, source_sel: Any=None, dest_sel: Any=None) -> None`**  
  Reads into an array or a tensor. `source_sel` is an index for the dataset, and `dest_sel` one for `dest`.
- **`refresh() -> None`**  
  Looks at the file again. If another program has made the dataset longer meanwhile, `shape` says so from now on.
- **`flush() -> None`**  
  Writes what is in memory to the file, so that other programs see it.
- **`read(key: Index | tuple[Index, ...] | str | list[str]=None, *, dtype: Any=None, out: Any=None, threads: int | None=None) -> Any`**  
  Reads what an index says, with more choices.
- **`crops(starts: Any, shape: Sequence[int], *, field: str | None=None, dtype: Any=None, out: Any=None, threads: int | None=None) -> Any`**  
  Many boxes of the same shape, for example random crops of images, as one tensor with a new first axis.
- **`ranges(starts: Any, stops: Any, *, field: str | None=None, dtype: Any=None, out: Any=None, threads: int | None=None) -> Ragged`**  
  Pieces of different lengths along the first axis, as `Ragged`: all `values` in one tensor, and the `offsets` between the pieces.
- **`__getitems__(numbers: Sequence[int]) -> list[Any]`**  
  A sample for each of these numbers, for a `DataLoader` of PyTorch. All of them are read at once.
- **`__array__(dtype: Any=None, copy: bool | None=None) -> Any`**  
  For `numpy.asarray`.

### `h5.Attributes`

The attributes of a group or a dataset, as plain values of Python. It is used like a dict.

- **`keys() -> list[str]`**  
  The names of all of them.
- **`values() -> list[Any]`**  
  The values of all of them.
- **`items() -> list[tuple[str, Any]]`**  
  The names, each with its value.
- **`get(name: str, default: Any=None) -> Any`**  
  `attrs[name]`, or `default` if there is no such attribute.
- **`create(name: str, data: Any, shape: Shape | None=None, dtype: Any=None) -> None`**  
  Writes an attribute with a type and a shape.
- **`modify(name: str, value: Any) -> None`**  
  The same as `attrs[name] = value`.
- **`update(self, values: Mapping[str, Any] | Iterable[tuple[str, Any]] | None=None, /, **named: Any) -> None`**  
  Does `attrs[name] = value` for all of these. They can be whatever a dict can be made of, also other attributes.
- **`pop(name: str, *default: Any) -> Any`**  
  Removes an attribute, and the answer is its value.

### `h5.Writer`

```python
Writer(path: Any, *, replace: bool=False, threads: int | None=None)
```

A new HDF5 file. It gets its name when it is closed without an error. Until then, nobody sees anything of it, and a
file that has this name already stays as it is.

```python
with h5.Writer("data.h5") as file:
    file["labels"] = labels
    file.write("images", images, compression="gzip", attrs={"units": "counts"})
    for batch in batches:
        file.append("features", batch, compression="zstd")
```

- **`write(name: str, data: Any=None, *, compression: Codec=None, level: int | Sequence[int] | None=None, chunks: Chunks=None, shuffle: bool | None=None, checksum: bool=False, attrs: dict[str, Any] | None=None, table: bool=False, dtype: Any=None, shape: Shape | None=None, maxshape: int | Sequence[int | None] | None=None, fillvalue: Any=None) -> None`**  
  Writes a tensor, a number, a text, lists of them, or a dict of all these, which becomes a group. With `table`, a dict becomes one dataset, whose elements have a part for each name. A structured array of NumPy does so in any case.
- **`append(name: str, data: Any, *, compression: Codec=None, level: int | Sequence[int] | None=None, chunks: Chunks=None, shuffle: bool | None=None, checksum: bool=False, dtype: Any=None) -> None`**  
  Adds rows at the end of a dataset. The first call makes it, and says how it is packed. An empty list has no type, so it adds nothing. A dict adds rows to a table.
- **`group(name: str, attrs: dict[str, Any] | None=None) -> None`**  
  Makes an empty group, unless there is one.
- **`link(name: str, target: str, *, soft: bool=False, file: str | PathLike[str] | None=None) -> None`**  
  Gives a dataset one more name. Both names lead to the same numbers, which are in the file once. With `soft`, the name leads to the path, whatever is there and even if nothing is. With `file`, the path is one in another file.
- **`create_virtual_dataset(name: str, layout: VirtualLayout | Dataset, fillvalue: Any=None) -> None`**  
  Makes a dataset whose elements are in other ones, as a `VirtualLayout` says. It also takes a dataset that `join` has made. What has no part has the `fillvalue`.
- **`set_attrs(name: str, attrs: dict[str, Any]) -> None`**  
  Gives attributes to a dataset or a group. The name of the file itself is "/".
- **`close() -> None`**  
  Completes the file and gives it its name.
- **`discard() -> None`**  
  Throws away what was written. It does nothing after `close`.

### `h5.is_hdf5`

```python
is_hdf5(path)
```

Whether there is an HDF5 file at a path. Nothing else about it is looked at.

## Whole files, models and checkpoints

### `h5.load`

```python
load(path, library='torch', *, group=None, threads=None, **options)
```

Everything in a file, in memory: dicts for its groups, and in them tensors, texts and so on.

What `save` has written comes back as it was. `group` is a path in the file, for a part of it: a group, or a single
dataset. `library` and `options` are those of `File`, such as `device="cuda"`.
`file.load()` and `file["group"].load()` do the same for open files, without a look at what `save` has noted.

### `h5.save`

```python
save(path, data, *, attrs=None, replace=False, threads=None, **how)
```

Writes a dict of tensors, texts, numbers, lists and other dicts, which become groups.

That can be a whole checkpoint, such as `{"model": model.state_dict(), "optimizer": optimizer.state_dict()}`. `load`
gives all of it back as it was, with tensors for all arrays. No code comes along, unlike with pickle: an object of any
other class is an error.

`how` is what `Writer.write` takes, and goes for all tensors: `compression`, `level`, `chunks`, `shuffle` and
`checksum`.
Unless `replace` is true, there must be no file with this name. The file is there when it is complete.

### `h5.load_model`

```python
load_model(model, path, *, group=None, strict=True, threads=None, **options)
```

Reads weights into a model, as `model.load_state_dict(state, strict=strict)` does, and gives the same answer.

They go from the file right into the memory of the model, so there is no second copy of them on the way. `group` is
the group of the file that has them, for example "model" in a checkpoint. Weights that are in groups, such as
"layer4/1/conv2/weight", are found too. Each weight stays on the device where the model has it. A model that was made
on the device "meta" gets its memory here, on the `device` among the `options`, which are those of `File`.

### `h5.save_model`

```python
save_model(model, path, *, attrs=None, replace=False, threads=None, **how)
```

Writes what `model.state_dict()` has, each tensor under its name, such as "layer4.1.conv2.weight".

Weights with two names, such as those of an embedding that is the last layer too, are in the file once, and both
names lead to them. `attrs`, `replace`, `threads` and `how` are those of `save`.

### `h5.load_keras`

```python
load_keras(model, path, names=None, *, strict=True, threads=None, **options)
```

Reads weights that Keras has written into a model of PyTorch, and turns their axes the way that PyTorch has them.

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

### `h5.keras_layers`

```python
keras_layers(path, **options)
```

The layers with weights in a file of Keras, each with the shapes of its weights.

They come in the order of the model, if the file knows it, and otherwise those of the same kind come in their order.
So the names of two models that have the same layers can be put together:

```python
>>> names = dict(zip(["conv1", "conv2", "fc"], h5.keras_layers("model.weights.h5")))
>>> h5.load_keras(model, "model.weights.h5", names)
```

## Many files, and training

### `h5.join`

```python
join(
    sources: Iterable[Dataset] | Iterable[Any],
    name: str | None=None,
    library: Library='torch',
    *,
    device: Any=None,
    cache: bool=True,
    other_files: Literal['folder', 'anywhere', 'never']='folder',
    fill_missing: bool=False,
    while_written: bool=False,
) -> Dataset
```

Datasets one after the other on their first axis, as if they were one. All of them have the same type, and the same
length on all other axes.

`sources` are datasets, or paths of files that all have a dataset with this `name`. Files are opened when something of
them is wanted, so there can be more of them than a process may have open. `library` and the other choices are those
of `File`. The attributes are those of the first dataset, and `parts` says how many rows each of them has. If each file
has its own notes about what its numbers stand for, `Decoded` of the answer uses all of them.

```python
images = h5.join(sorted(glob.glob("train-*.h5")), "images")
images[[70_000, 3, 12_345]]
```

### `h5.Samples`

```python
Samples(
    datasets=None,
    /,
    *,
    window=None,
    stride=1,
    ends=None,
    pad=False,
    dtypes=None,
    transform=None,
    **named,
)
```

Several datasets with the same first axis: sample `i` is a dict with row `i` of each.

```python
>>> samples = Samples(image=file["images"], label=file["labels"])
>>> loader = torch.utils.data.DataLoader(samples, batch_size=64, shuffle=True, num_workers=4)
```

A list of numbers gives a whole batch, which is read at once. The loader above asks for its batches that way. If the
file is compressed, `batches` is much quicker, because it reads what is packed together at the same time:

```python
>>> for batch in samples.batches(64, shuffle=True, seed=epoch): ...
```

A list of datasets stands for all of their rows, one dataset after the other. `join` does that for many files.

With `window`, a sample is so many rows in a row, for example some seconds of a recording or a piece of a text. The
next one begins `stride` rows later. No window goes from one dataset of a list to the next one. If all recordings are
in one dataset, `ends` says before which rows they end. With `pad`, windows also begin close to the end of a
recording, and repeat its last row as often as necessary.

`dtypes` says which of them become another type, for example `{"image": "float32"}`. `transform` is called with each
dict, which is one sample or a batch, just as somebody has asked for it.

- **`only(samples)`**  
  The same with only some samples, for example those for training. `samples` is a slice, a list of numbers, or True or False for each one. They stay in the order of the file.
- **`batches(size, **options)`**  
  All samples once, in batches, for one epoch. See `Batches` for the options.

### `h5.Batches`

```python
Batches(
    samples,
    size,
    *,
    shuffle=True,
    seed=0,
    drop_last=False,
    start=0,
    share=(0, 1),
    buffer=268435456,
)
```

All samples once, in batches: each is what `samples[numbers]` gives.

A file is packed in chunks of many rows. To read 64 random rows, 64 chunks have to be unpacked, and nearly all of that
is thrown away. So this takes random chunks, as many as fit into half of the `buffer`, reads all of their rows at once
and in random order, and hands them out in batches. Meanwhile it reads the next ones. So rows that are close to each
other in the file come closer to each other than by pure chance. If that matters, such as with a file that is sorted by
its labels, take a larger `buffer`, which is in bytes.

`seed` is a number that says in which order they come, so take another one for each epoch. Without `shuffle`, they
come in the order of the file. With `drop_last`, the last batch is left out if it is not full. `start` leaves out so
many batches at the beginning, to go on after a break with the same seed.

`share` is for several processes that train one model: `(rank, world_size)`. All of them get the same number of
batches, and no sample comes twice.

If the `transform` of the samples takes long, a loader can do this in several processes. Then each of them reads chunks
of its own:

```python
>>> loader = torch.utils.data.DataLoader(samples.batches(64), batch_size=None, num_workers=4)
```

### `h5.Each`

```python
Each(source, name=None, *, transform=None, library='torch', **options)
```

One dataset for each sample, or one group. They can have different shapes.

```python
>>> Each(file["proteins"])                      # sample i is what has name i in this group
>>> Each(file, ["train/a", "train/b"])          # these datasets or groups
>>> Each(sorted(glob.glob("*.h5")), "features")  # this dataset or group of each file
>>> Each(sorted(glob.glob("*.h5")))             # all of each file
```

A dataset is a tensor, and a group is a dict with everything in it. A list of numbers gives a list, and all of it is
read at once. Files are opened when a sample of them is wanted, and then closed again. `library` and the other
`options` are those of `File`, for such files.

- **`read(key, *, dtype=None, threads=None)`**  
  One sample for a number, or a list of them for a slice or some numbers.

## Files of other programs

### `h5.load_matlab`

```python
load_matlab(path, names=None, *, library='torch', squeeze=False, **options)
```

Variables of a file that MATLAB has saved with `-v7.3`, as a dict. `names` says which ones you want, if not all, and
one name gives that variable without a dict. A name can be a path to a field, such as `"recording/signal"`.

- Numbers are tensors with the axes as in MATLAB. There, each number is a matrix, so 5 is `tensor([[5.]])`. With
  `squeeze=True`, axes of length 1 go away, and what has only one element is a number.
- Text is a `str`, or a list of them if it has several rows. An array of the class `string` is a list too.
- A cell array is a list, and a struct a dict. A matrix of them is a list of rows.
- A sparse matrix is one of the library, a `table` or a `timetable` is a `Table`, `categorical` is `Categories`,
  `datetime` and `duration` are `Times`, and a `containers.Map` or a `dictionary` is a dict.
- Any other object is a `MatlabObject` with its properties, and a function is its text.

`library` is "torch", "jax" or "numpy", and the other `options` are those of `File`.

### `h5.load_frame`

```python
load_frame(
    path,
    name=None,
    *,
    columns=None,
    rows=slice(None, None, None),
    library='torch',
    **options,
)
```

A table that pandas has written with `DataFrame.to_hdf` or `HDFStore`, as a `Table`. `name` is its name in the file,
which only a file with several tables needs. `columns` is a list of the columns that you want, and `rows` a slice.

Columns of numbers are tensors, those with text are lists, and the others are `Categories` or `Times`. A `Series` is a
table with one column. Both formats of pandas are there, "fixed" and "table". Pandas keeps text in the format "fixed",
and some names, as pickles, which can run any program when Python opens them. Here, they only give texts and numbers, and
anything else in them is an error.

`library` is "torch", "jax" or "numpy", and the other `options` are those of `File`.

### `h5.load_anndata`

```python
load_anndata(path, names=None, *, library='torch', **options)
```

What AnnData has written into a file, as a dict: `X`, `obs`, `var`, `layers`, `obsm` and so on.

`names` says which parts you want, for example `["obs", "layers/counts"]`, and one name gives that part without a dict.
To train with a matrix that does not fit into memory, take `SparseRows` or `Samples`.

The tables `obs` and `var` are of the class `Table`, whose `index` has the names of the cells and genes. A sparse matrix
is one of PyTorch (CSR or CSC), a `BCOO` of JAX, or one of SciPy with `library="numpy"`. Categories are `Categories`, and
numbers of which some are missing become floats with NaN. All versions of AnnData since 0.5 are known.

`library` is "torch", "jax" or "numpy", and the other `options` are those of `File`.

### `h5.SparseRows`

```python
SparseRows(matrix, *, columns=None)
```

The rows of a sparse matrix in a file, for example the cells of AnnData or of 10x Genomics. Nothing is read before
you ask for some of them, and they come as whole rows, with a 0 wherever the file has nothing.

```python
>>> cells = h5.SparseRows(file["X"])
>>> cells[0:32]                             # a tensor with a column for each gene
>>> cells.read([7, 3, 9], dtype="float32")
>>> samples = h5.Samples(counts=cells, label=file["obs/cell_type/codes"], dtypes={"counts": "float32"})
```

`matrix` is a group with the datasets `data`, `indices` and `indptr`, in which the numbers of a row lie next to each
other. `columns` is a list of columns if you do not want all of them.

- **`shape`**  
  The number of rows and columns.
- **`dtype`**  
  The type of the numbers in the file.
- **`nbytes`**  
  How much memory all rows would need.
- **`read(rows=slice(None, None, None), dtype=None)`**  
  Some rows: a number, a slice, or a list of numbers in any order. `dtype` is the type of the tensor.
- **`sparse(rows=slice(None, None, None), dtype=None)`**  
  The same as a sparse matrix of the library, which has all columns: CSR for PyTorch.

### `h5.Decoded`

```python
Decoded(dataset, dtype=None)
```

A dataset with what its numbers stand for. Many files have whole numbers in place of temperatures or pressures, and
note next to them how to change them back. Nothing is read before you ask for a part of it.

```python
>>> sst = h5.Decoded(file["sst"])
>>> sst[0, :10]                       # degrees, with NaN over land
>>> samples = h5.Samples(sst=sst, window=8)
```

These notes are attributes, as netCDF and the CF conventions have them: `scale_factor`, `add_offset`, `_FillValue`,
`missing_value`, `valid_range`, `valid_min`, `valid_max` and `_Unsigned`. The answer is `float32` for whole numbers of
one or two bytes and for `float32`, and `float64` for all others. `dtype` says that you want another one of these two.
A dataset without any of these notes gives what it gives without this class.

If `units` is something like "hours since 1970-01-01", the numbers come as `Times`. Texts of single characters come as
whole texts.

With datasets of many files that `join` has put together, each part has the notes of its own file. If another program
changes the notes while the file is open, they count from the next call on.

- **`dtype`**  
  The type of the numbers that come.
- **`shape`**
- **`ndim`**
- **`nbytes`**  
  How much memory all of it would need.
- **`read(key=Ellipsis, dtype=None)`**  
  A part of it, as `Dataset.read` takes it.
- **`crops(starts, shape, *, dtype=None)`**  
  Boxes of the same shape, as `Dataset.crops` takes them.

## Kinds of values

### `h5.Ragged`

```python
Ragged(values, offsets, shape=None)
```

List `i` has the entries of `values` from `offsets[i]` to `offsets[i + 1]`.

`values` is a tensor, or a list or dict of what the lists have. `shape` says how the lists are arranged: mostly it is
one axis with their number.

- **`to_nested()`**  
  The lists as a nested tensor of PyTorch, without a copy.

### `h5.Table`

```python
Table(columns=(), index=None, *, index_name=None, rows=None)
```

Columns of the same length by their names: tensors, lists of texts, `Categories` or `Times`.

`index` says what the rows are called, like a column, or is None. If rows have several names, it is a dict of columns.
`index_name` is its name, if it has one.

- **`tensor(*names, dtype='float32')`**  
  Some columns of numbers side by side, or all of them: a tensor with a row for each row of the table.

### `h5.Categories`

```python
Categories(codes, names, is_ordered=False)
```

Texts or numbers of which many are the same. `names[codes[i]]` is entry `i`, which is missing if the code is -1.

`codes` is a tensor, and can be the labels for a classifier. `is_ordered` says whether the names have an order, such
as small, medium and large.

- **`tolist()`**  
  The name of each entry.

### `h5.Times`

```python
Times(values, unit, begin=datetime.datetime(1970, 1, 1, 0, 0), zone=None)
```

Points in time, or lengths of time.

`values` is a tensor of numbers as the file has them, and `unit` says what they count: "ns", "us", "ms", "s", "min", "h" or "D".
They begin at `begin`, a `datetime`, which is None for lengths of time. `zone` is the name of a time zone, or
None if the file does not say it.

- **`tolist()`**  
  Each of them as a `datetime` or `timedelta`, to the microsecond, or as None if it is missing.

### `h5.MatlabObject`

```python
MatlabObject(kind, properties=())
```

An object of a class of MATLAB for which there is nothing in Python: its properties by their names.

`kind` is the name of the class.

### `h5.Reference`

The place of an object of a file, which some datasets and attributes have. `file[reference]` opens it.

- **`address: int`**  
  Where the object is in the file.
- **`region: list[tuple[slice, ...]] | None`**  
  The part of the dataset that is meant, as a list of boxes. Each of them is an index for the dataset. None stands for all of it.
- **`open() -> Group | Dataset | Datatype`**  
  The object to which it leads.

### `h5.Array`

Numbers in memory that any library can take over without a copy, with DLPack or with the buffer protocol.

- **`shape: tuple[int, ...]`**
- **`dtype: str`**
- **`nbytes: int`**
- **`address: int`**  
  Where the numbers begin.

## Links, axes and virtual datasets

### `h5.SoftLink`

```python
SoftLink(path: str)
```

A name that leads to another path of the same file. There may be nothing at that path.

- **`path: str`**

### `h5.ExternalLink`

```python
ExternalLink(filename: str | PathLike[str], path: str)
```

A name that leads to a path in another file.

- **`filename: str`**
- **`path: str`**

### `h5.HardLink`

```python
HardLink()
```

The name of an object of the same file. An object can have several of them.

### `h5.Axes`

```python
Axes(dataset)
```

The axes of a dataset. `dataset.dims[0]` is the first one.

```python
>>> spectra.dims[1].label
'wavelength'
>>> spectra.dims[1][0][...]          # the first dataset that belongs to this axis
```

- **`create_scale(scale, name='')`**  
  The same as `scale.make_scale(name)`.

### `h5.Axis`

```python
Axis(dataset, axis)
```

One axis. Its scales are datasets that say what is where along it, such as times or wavelengths. They come by their
number or their name.

- **`label`**
- **`attach_scale(scale)`**  
  Says that a dataset of the same file has what is where along this axis.
- **`detach_scale(scale)`**  
  Takes that back.
- **`values()`**  
  The datasets that belong to this axis.
- **`items()`**  
  Their names, each with the dataset.
- **`keys()`**  
  The names that they got from `make_scale`.

### `h5.VirtualLayout`

```python
VirtualLayout(
    shape: Shape,
    dtype: Any=None,
    maxshape: int | Sequence[int | None] | None=None,
    filename: Any=None,
)
```

What is where in a virtual dataset, which `create_virtual_dataset` makes of it.

```python
layout = h5.VirtualLayout((8, 1000), "float32")
for i in range(8):
    layout[i] = h5.VirtualSource(f"run-{i}.h5", "signal", shape=(1000,))
file.create_virtual_dataset("signals", layout)
```

Each place gets a `VirtualSource`, or a dataset. `dtype` is what the numbers become when somebody reads them, and that of
the first dataset if there is none. `maxshape` says how long each axis can get, where None is no limit.

- **`shape: tuple[int, ...]`**
- **`maxshape: tuple[int | None, ...] | None`**
- **`dtype: Any`**

### `h5.VirtualSource`

```python
VirtualSource(
    path_or_dataset: str | PathLike[str] | Dataset,
    name: str | None=None,
    shape: Shape | None=None,
    dtype: Any=None,
    maxshape: int | Sequence[int | None] | None=None,
)
```

The elements of a dataset, or some of them, for a part of a virtual dataset.

This is a dataset, or the path of a file with the `name` and the `shape` of a dataset in it. The file does not have to be
there yet. A path that is not a whole one begins in the folder of the file with the virtual dataset. An index selects
some elements, which is possible once.

With `h5.UNLIMITED` as the end of a slice, the part is as long as the dataset is when somebody reads it. A `%b` in the path
or in the name is a number, which counts the steps of such a slice: each of them is in a dataset of its own.

- **`path: str`**  
  The path of the file.
- **`name: str`**
- **`shape: tuple[int, ...]`**  
  The shape of what is selected.
- **`maxshape: tuple[int | None, ...]`**
- **`dtype: Any`**

## Filters

### `h5.register_filter`

```python
register_filter(number, decode=None, encode=None, *, prepare=None, name=None)
```

Teaches this process the filter with a number, which stands in the files that use it.

`decode(data, options, size)` gets the bytes of a chunk, the numbers that the dataset has for the filter, and how many
bytes the elements of the chunk need, and it returns those bytes. `encode(data, options)` is the way back. If it returns
None, the chunk stays as it is. Without one of them, there is only reading or only writing.

New datasets get the filter with `compression=number, compression_opts=options`, or with `compression=name`.
`prepare(options, dtype, chunks)` returns the options that the dataset gets, for filters that want to know something about
the elements. The type is what NumPy calls it, such as "<f4".

The functions can run on several threads at once. What torchhdf5 can read or write itself, it still does itself.

### `h5.forget_filter`

```python
forget_filter(number)
```

Forgets a filter that somebody registered or loaded. The answer is whether there was one.

### `h5.load_filters`

```python
load_filters(path)
```

Loads filters that were written in C for the HDF5 library: one file, or all of a folder. Returns their numbers and names.

Nobody has to call it for a folder in `HDF5_PLUGIN_PATH`, or for the package hdf5plugin once it is imported. Their filters
are loaded when something needs them.

## Settings

### `h5.keep_unpacked`

```python
keep_unpacked(bytes: int) -> None
```

Keeps no more than so many bytes of decoded chunks, for whoever wants another part of them. That is for all files
together, and 256 MB if nobody says something else. 0 gives all of them back.

### `h5.UNLIMITED`

The end of a slice of an axis without end, for virtual datasets.
