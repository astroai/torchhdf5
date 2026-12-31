//! Datasets, which are used like arrays.

use super::*;
use crate::error::{damaged, unsupported};
use crate::packed::{self, Meaning, Note};
use crate::seal::Notes;
use crate::sparse;
use crate::values::Values;

/// Numbers, texts or lists in a file. Nothing is read before somebody asks for it: `dataset[0:10]` reads a tensor.
///
/// An index has numbers, slices, an ellipsis and one list of numbers in any order, or a tensor of them, or one of bool.
/// If the elements have several parts, the tensors come as a dict, and a name in the index reads only that part. A list of
/// names reads these parts as a dict, even if it has only one name.
#[pyclass(name = "Dataset", module = "torchhdf5", frozen)]
pub struct PyDataset {
    pub home: Arc<Home>,
    /// As it was when somebody opened it.
    pub dataset: Dataset,
    /// As it was at the last `refresh`.
    pub newer: Lock<Option<Dataset>>,
    pub way: Way,
    /// The type of its tensors, if somebody has asked for another one than that of the file.
    pub dtype: Option<DType>,
}

/// How many rows there are, their attributes, and the value of what nobody has written.
type Noted<'py> = (u64, Bound<'py, PyDict>, Bound<'py, PyAny>);

#[pymethods]
impl PyDataset {
    /// The path of the dataset, or None if no name leads to it.
    #[getter]
    fn name(&self, py: Python<'_>) -> PyResult<Option<String>> {
        Ok(self.way.name(py)?.map(Cow::into_owned))
    }

    /// What is noted about the dataset, like a dict. See `Attributes`.
    #[getter]
    fn attrs(&self) -> PyAttributes {
        PyAttributes { home: self.home.clone(), attributes: self.now().attributes() }
    }

    /// The length of each axis. It is None if the file says that the dataset has no elements at all, not even one.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let about = self.now().about;
        let space = &about.space;
        if space.is_null { Ok(None) } else { PyTuple::new(py, &space.shape).map(Some) }
    }

    /// How long each axis can get, or None if there is no limit.
    #[getter]
    fn maxshape<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let about = self.now().about;
        let space = &about.space;
        if space.is_null { Ok(None) } else { PyTuple::new(py, &space.most).map(Some) }
    }

    /// The file that it is in.
    #[getter]
    fn file(&self, py: Python<'_>) -> PyResult<Py<PyFile>> {
        self.home.open(py, &self.way)
    }

    /// The group that it is in.
    #[getter]
    fn parent(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        parent(py, &self.home, &self.way)
    }

    /// How many axes it has.
    #[getter]
    fn ndim(&self) -> usize {
        self.now().about.shape().len()
    }

    /// How many elements it has.
    #[getter]
    fn size(&self) -> u64 {
        self.now().about.space.count()
    }

    /// How many bytes the elements take in memory.
    #[getter]
    fn nbytes(&self) -> u64 {
        self.size() * self.now().about.datatype.size as u64
    }

    /// The type of the tensors that it makes, as their library has it. For elements with several parts, it is a dict.
    #[getter]
    pub fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        dtype_of(py, &self.now().about.columns, self.dtype, self.home.goal.library())
    }

    /// The shape of the pieces in which the file has it, or None if it is in one piece.
    #[getter]
    fn chunks<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        self.now().about.chunks().map(|shape| PyTuple::new(py, shape)).transpose()
    }

    /// How many rows it has of each dataset, if `join` has made it of several. Otherwise it is None.
    #[getter]
    fn parts(&self) -> Option<Vec<u64>> {
        self.now().lengths()
    }

    /// All rows in pieces of about so many, which begin and end where chunks do.
    fn _spans(&self, rows: u64) -> Vec<(u64, u64)> {
        self.now().spans(rows).into_iter().map(|span| (span.start, span.end)).collect()
    }

    /// The filters of the chunks, each with its parameters.
    #[getter]
    fn filters(&self) -> Vec<(String, Vec<u32>)> {
        self.now().about.pipeline.0.iter().map(|filter| (filter.title(), filter.params.clone())).collect()
    }

    /// The numbers of the filters, as the HDF Group gives them out.
    #[getter]
    fn filter_ids(&self) -> Vec<u16> {
        self.now().about.pipeline.0.iter().map(|filter| filter.id).collect()
    }

    /// The name of the filter that makes the chunks smaller, such as "gzip", or None.
    #[getter]
    fn compression(&self) -> Option<String> {
        self.codec().map(|filter| filter.title())
    }

    /// The level of "gzip", or the parameters of another filter that makes the chunks smaller. None if it has none.
    #[getter]
    fn compression_opts<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let Some(filter) = self.codec() else { return Ok(None) };
        Ok(match (&filter.title()[..], &filter.params[..]) {
            ("lzf", _) | (_, []) => None,
            // Its fast levels are negative.
            ("zstd", [level]) => Some((*level as i32).into_pyobject(py)?.into_any()),
            (_, [one]) => Some(one.into_pyobject(py)?.into_any()),
            (_, all) => Some(PyTuple::new(py, all)?.into_any()),
        })
    }

    /// Whether the bytes of the numbers are sorted before they are compressed.
    #[getter]
    fn shuffle(&self) -> bool {
        self.has_filter("shuffle")
    }

    /// Whether each chunk has a checksum.
    #[getter]
    fn fletcher32(&self) -> bool {
        self.has_filter("fletcher32")
    }

    /// The value of elements that nobody has written, as a plain value of Python.
    #[getter]
    fn fillvalue(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let dataset = self.now();
        let parts = away(py, || dataset.fill_value())?;
        let refer = |pointer| Reference::new(&self.home, &dataset.file, pointer);
        Ok(plain(py, parts, &refer)?.unbind())
    }

    /// The names of the parts of an element. It is empty if an element is one number, text or list.
    #[getter]
    fn fields(&self) -> Vec<String> {
        names_of(&self.now().about.columns)
    }

    /// What the numbers mean, if they have names in the file.
    #[getter]
    fn labels<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let about = self.now().about;
        let columns = &about.columns;
        let one = |labels: &[(String, i64)]| {
            let dict = PyDict::new(py);
            labels.iter().try_for_each(|(name, number)| dict.set_item(name, number))?;
            PyResult::Ok(dict.into_any())
        };
        give::nest(py, columns.iter().map(|column| Ok((column.names.clone(), one(&column.labels)?))))
    }

    /// The parts of files without any format that have its elements, one after the other: the path of each, its first byte
    /// there, and how many bytes there are, or None for all that come. It is None for any other dataset.
    #[getter]
    fn external(&self) -> Option<Vec<(String, u64, Option<u64>)>> {
        let parts = &self.now().about.raw;
        let all = parts.iter().map(|part| (part.name.clone(), part.start, part.bytes));
        (!parts.is_empty()).then(|| all.collect())
    }

    /// Whether its elements are in other datasets.
    #[getter]
    fn is_virtual(&self) -> bool {
        self.now().about.is_virtual()
    }

    /// The parts of a virtual dataset, each with an index for the place that it has here (`vspace`), the name of its file, the
    /// name of a dataset in it, and an index for its elements there (`src_space`).
    fn virtual_sources<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        virtuals::sources(py, &self.now())
    }

    fn __len__(&self) -> PyResult<usize> {
        match self.now().about.shape().first() {
            Some(&length) => Ok(length as usize),
            None => Err(PyTypeError::new_err("a dataset without axes has no length")),
        }
    }

    /// The same as `len(dataset)`.
    fn len(&self) -> PyResult<usize> {
        self.__len__()
    }

    /// A dataset is something as long as its file is open, also if it has no elements.
    fn __bool__(&self) -> bool {
        !self.now().file.is_closed()
    }

    /// The same dataset, but its tensors have this type. `read` says what happens to the numbers.
    pub fn astype(&self, dtype: &Bound<'_, PyAny>) -> PyResult<PyDataset> {
        let dtype = Some(give::dtype_of(dtype)?);
        Ok(PyDataset { dtype, ..PyDataset::new(self.home.clone(), self.now(), self.way.clone()) })
    }

    /// The dataset itself, because text always comes as `str`. Bytes that are no UTF-8 are in it as Python's
    /// "surrogateescape" has them.
    #[pyo3(signature = (encoding=None, errors="strict"))]
    fn asstr<'py>(slf: Bound<'py, Self>, encoding: Option<&str>, errors: &str) -> PyResult<Bound<'py, Self>> {
        let _ = errors;
        let is_text = |column: &Column| matches!(column.item, Item::Text(_) | Item::LongText);
        if !slf.get().now().about.columns.iter().all(is_text) {
            return Err(PyTypeError::new_err("this dataset has no text"));
        }
        if let Some(encoding) = encoding
            && !matches!(&encoding.to_ascii_lowercase()[..], "utf-8" | "utf8" | "ascii")
        {
            return Err(PyValueError::new_err(format!("text comes as UTF-8, not as {encoding}")));
        }
        Ok(slf)
    }

    /// Looks at the file again. If another program has made the dataset longer meanwhile, `shape` says so from now on.
    fn refresh(&self, py: Python<'_>) -> PyResult<()> {
        let new = away(py, || self.now().refreshed())?;
        *self.newer.lock() = Some(new);
        Ok(())
    }

    /// Writes what is in memory to the file, so that other programs see it.
    fn flush(&self, py: Python<'_>) -> PyResult<()> {
        away(py, || self.dataset.file.flush())
    }

    /// Changes elements: `dataset[10:20] = tensor`. A single value counts for all of them, and otherwise the shapes have to
    /// fit as in NumPy. Numbers that the dataset cannot have are an error, and floats are rounded.
    fn __setitem__(slf: &Bound<'_, Self>, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
        if has_wide_mask(key)? {
            slf.py().import("torchhdf5._samples")?.call_method1("write_masked", (slf, key, value))?;
            return Ok(());
        }
        change::write(slf.get(), key, value)
    }

    /// Gives the dataset another shape, or another length for one `axis`. New elements have the fill value. It has to have
    /// a `maxshape` that allows this.
    #[pyo3(signature = (size, axis=None))]
    fn resize(&self, py: Python<'_>, size: &Bound<'_, PyAny>, axis: Option<usize>) -> PyResult<()> {
        let now = self.now();
        let shape = match axis {
            None => axes(size)?,
            Some(axis) => {
                let mut shape = now.about.shape().to_vec();
                let axes = shape.len();
                let length = shape.get_mut(axis);
                *length.ok_or_else(|| PyValueError::new_err(format!("axis {axis} of a dataset with {axes}")))? =
                    size.extract()?;
                shape
            }
        };
        away(py, || now.resize(&shape))
    }

    /// The chunk that begins at `offset`, packed as it is in the file, and a number with a bit for each filter that it was
    /// written without. It is a `KeyError` if the file does not have it.
    fn read_direct_chunk<'py>(
        &self,
        py: Python<'py>,
        offset: &Bound<'_, PyAny>,
    ) -> PyResult<(u32, Bound<'py, PyBytes>)> {
        let (now, start) = (self.now(), axes::<u64>(offset)?);
        match away(py, || now.packed(&start))? {
            Some((mask, bytes)) => Ok((mask, PyBytes::new(py, &bytes))),
            None => Err(PyKeyError::new_err(format!("nobody has written the chunk that begins at {start:?}"))),
        }
    }

    /// Writes the chunk that begins at `offset`. `data` are its bytes, which are packed already as the filters of the dataset
    /// would do it. `filter_mask` has a bit for each filter that was left out.
    #[pyo3(signature = (offset, data, filter_mask=0))]
    fn write_direct_chunk(
        &self,
        py: Python<'_>,
        offset: &Bound<'_, PyAny>,
        data: &Bound<'_, PyAny>,
        filter_mask: u32,
    ) -> PyResult<()> {
        let (now, start) = (self.now(), axes::<u64>(offset)?);
        let data = match data.cast::<PyBytes>() {
            Ok(bytes) => bytes.clone(),
            Err(_) => PyMemoryView::from(data)?.call_method0("tobytes")?.cast_into()?,
        };
        let bytes = data.as_bytes();
        away(py, || now.put_packed(&start, filter_mask, bytes))
    }

    /// Adds rows at the end of the first axis.
    fn append(&self, data: &Bound<'_, PyAny>) -> PyResult<()> {
        let now = self.now();
        let is_list = matches!(&now.about.columns[..], [column] if matches!(column.item, Item::List(_)));
        let value = if is_list { Value::like(data, &change::a_list())? } else { Value::of(data)? };
        value.check_home(Some(&now.file))?;
        away(data.py(), || value.with(|data, shape| now.append(&data, shape)))
    }

    /// Writes an array or a tensor. `source_sel` is an index for `source`, and `dest_sel` one for the dataset.
    #[pyo3(signature = (source, source_sel=None, dest_sel=None))]
    fn write_direct(
        slf: &Bound<'_, Self>,
        source: &Bound<'_, PyAny>,
        source_sel: Option<&Bound<'_, PyAny>>,
        dest_sel: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let part = source_sel.map(|part| source.get_item(part)).transpose()?;
        let everything = PyTuple::empty(slf.py());
        Self::__setitem__(slf, dest_sel.unwrap_or(everything.as_any()), part.as_ref().unwrap_or(source))
    }

    /// Reads into an array or a tensor. `source_sel` is an index for the dataset, and `dest_sel` one for `dest`.
    #[pyo3(signature = (dest, source_sel=None, dest_sel=None))]
    fn read_direct(
        slf: &Bound<'_, Self>,
        dest: &Bound<'_, PyAny>,
        source_sel: Option<&Bound<'_, PyAny>>,
        dest_sel: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let part = dest_sel.map(|part| dest.get_item(part)).transpose()?;
        Self::read(slf, source_sel, None, Some(part.as_ref().unwrap_or(dest)), None).map(|_| ())
    }

    /// The parts of the dataset that are packed together: an index for each chunk, or for each one that `sel` touches.
    #[pyo3(signature = (sel=None))]
    fn iter_chunks<'py>(slf: &Bound<'py, Self>, sel: Option<&Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
        slf.py().import("torchhdf5._samples")?.call_method1("chunks", (slf, sel))
    }

    /// The names of the axes, and the datasets that say what is where along them. See `Axes`.
    #[getter]
    fn dims<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        slf.py().import("torchhdf5._axes")?.getattr("Axes")?.call1((slf,))
    }

    /// Makes this dataset one that says what is where along an axis of others, such as times or wavelengths.
    #[pyo3(signature = (name=""))]
    fn make_scale(&self, py: Python<'_>, name: &str) -> PyResult<()> {
        away(py, || self.now().make_scale(Some(name)))
    }

    /// Whether it is such a dataset.
    #[getter]
    fn is_scale(&self, py: Python<'_>) -> PyResult<bool> {
        away(py, || self.now().is_scale())
    }

    fn _set_label(&self, py: Python<'_>, axis: usize, label: &str) -> PyResult<()> {
        away(py, || self.now().set_label(axis, label))
    }

    fn _attach_scale(&self, py: Python<'_>, axis: usize, scale: &PyDataset) -> PyResult<()> {
        away(py, || self.now().attach_scale(axis, &scale.now()))
    }

    fn _detach_scale(&self, py: Python<'_>, axis: usize, scale: &PyDataset) -> PyResult<()> {
        away(py, || self.now().detach_scale(axis, &scale.now()))
    }

    /// The place of this dataset, which can be an element or an attribute somewhere else in the file.
    #[getter(r#ref)]
    fn reference(&self) -> Reference {
        let now = self.now();
        Reference::new(&self.home, &now.file, Pointer { address: now.about.address, region: None })
    }

    /// For `torch.from_dlpack` and others: all of it, as a tensor.
    #[pyo3(signature = (**options))]
    fn __dlpack__(slf: &Bound<'_, Self>, options: Option<&Bound<'_, PyDict>>) -> PyResult<Py<PyAny>> {
        let whole = Self::read(slf, None, None, None, None)?;
        Ok(whole.bind(slf.py()).call_method("__dlpack__", (), options)?.unbind())
    }

    fn __dlpack_device__(&self, py: Python<'_>) -> PyResult<(i32, i32)> {
        dlpack_device(py, &self.home.goal)
    }

    fn __getitem__(slf: &Bound<'_, Self>, key: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        Self::read(slf, Some(key), None, None, None)
    }

    /// A sample for each of these numbers, for a `DataLoader` of PyTorch. All of them are read at once.
    fn __getitems__(slf: &Bound<'_, Self>, numbers: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        let batch = Self::__getitem__(slf, numbers)?;
        Ok(slf.py().import("torchhdf5._samples")?.call_method1("split", (batch,))?.unbind())
    }

    fn __iter__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        slf.py().import("torchhdf5._samples")?.call_method1("each", (slf,))
    }

    /// Reads what an index says, with more choices.
    ///
    /// `dtype` is the type of the tensor. Floats are rounded to it, and whole numbers that do not fit are an error.
    /// `out` is a tensor to write into, which has the right shape. `threads` is how many threads work, or None for as
    /// many as there are processors.
    #[pyo3(signature = (key=None, *, dtype=None, out=None, threads=None))]
    pub fn read(
        slf: &Bound<'_, Self>,
        key: Option<&Bound<'_, PyAny>>,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        threads: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let (py, dataset) = (slf.py(), slf.get().now());
        let everything = PyTuple::empty(py);
        let key = key.unwrap_or(everything.as_any());
        if has_wide_mask(key)? {
            if out.is_some() {
                return Err(PyTypeError::new_err("a mask for several axes cannot read into a tensor"));
            }
            let choices = [("dtype", dtype.cloned().into_pyobject(py)?), ("threads", threads.into_pyobject(py)?)];
            let choices = choices.into_py_dict(py)?;
            return Ok(py.import("torchhdf5._samples")?.call_method("masked", (slf, key), Some(&choices))?.unbind());
        }
        let selection = select(key, dataset.about.shape())?;
        slf.get().load(py, &dataset, selection, dtype.map(give::dtype_of).transpose()?, out, threads)
    }

    /// Many boxes of the same shape, for example random crops of images, as one tensor with a new first axis.
    ///
    /// `starts` has a row for each box, with the first element on the first axes of the dataset. `shape` is how long the
    /// box is on the last of these axes. The others are gone in the result. Of axes behind them, all is read. If a box has
    /// a start on the first axis only, `starts` can also be a plain list of these numbers.
    ///
    /// ```python
    /// dataset.crops([[12, 0, 100], [7, 50, 30]], (64, 64))  # of images 12 and 7
    /// ```
    #[pyo3(signature = (starts, shape, *, field=None, dtype=None, out=None, threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn crops(
        &self,
        py: Python<'_>,
        starts: &Bound<'_, PyAny>,
        shape: Vec<usize>,
        field: Option<String>,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        threads: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let dataset = self.now();
        let mut selection = crops(starts, &shape, dataset.about.shape())?;
        selection.fields.extend(field);
        self.load(py, &dataset, selection, dtype.map(give::dtype_of).transpose()?, out, threads)
    }

    /// Pieces of different lengths along the first axis, as `Ragged`: all `values` in one tensor, and the `offsets` between
    /// the pieces.
    ///
    /// That is how sparse matrices, texts as numbers, or the events of many sources lie in a file: next to each other, with
    /// a list that says where each one begins.
    ///
    /// ```python
    /// ends = file["matrix/indptr"][...]
    /// rows = file["matrix/data"].ranges(ends[:-1][batch], ends[1:][batch])
    /// ```
    #[pyo3(signature = (starts, stops, *, field=None, dtype=None, out=None, threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn ranges(
        &self,
        py: Python<'_>,
        starts: &Bound<'_, PyAny>,
        stops: &Bound<'_, PyAny>,
        field: Option<String>,
        dtype: Option<&Bound<'_, PyAny>>,
        out: Option<&Bound<'_, PyAny>>,
        threads: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let dataset = self.now();
        let (mut selection, offsets) = ranges(starts, stops, dataset.about.shape())?;
        selection.fields.extend(field);
        let values = self.load(py, &dataset, selection, dtype.map(give::dtype_of).transpose()?, out, threads)?;
        let shape = vec![offsets.len() - 1];
        Ok(give::ragged(&mut Delivery::new(py, &self.home.goal), values.into_bound(py), &offsets, shape)?.unbind())
    }

    /// Whole rows of a sparse matrix that has its numbers here, and in `places` their columns. See [`sparse::spread`].
    #[pyo3(signature = (places, starts, stops, columns, kept, dtype))]
    #[allow(clippy::too_many_arguments)]
    fn _spread(
        &self,
        py: Python<'_>,
        places: &Bound<'_, Self>,
        starts: &Bound<'_, PyAny>,
        stops: &Bound<'_, PyAny>,
        columns: usize,
        kept: Option<(Vec<i64>, usize)>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let (dataset, places) = (self.now(), places.get().now());
        if places.about.shape() != dataset.about.shape() {
            damaged("the numbers of a sparse matrix, and their places, are not equally many")?;
        }
        let (selection, offsets) = ranges(starts, stops, dataset.about.shape())?;
        let dtype = dtype.map(give::dtype_of).transpose()?.or(self.dtype);
        let width = kept.as_ref().map_or(columns, |(_, width)| *width);
        let bytes = (offsets.len() - 1).saturating_mul(width).saturating_mul(dtype.map_or(8, DType::size));
        let threads = give::is_worker(py, bytes).then_some(1);
        let numbers = |dataset: &Dataset, dtype| {
            let parts = dataset.load(&selection.requests, &selection.shape, &[Ask { column: 0, dtype }], threads)?;
            match parts.into_iter().next().map(|part| part.values) {
                Some(Values::Numbers(array)) => Ok(array),
                _ => damaged("a sparse matrix has something that is no number"),
            }
        };
        let rows = away(py, || {
            let (values, places) = (numbers(&dataset, dtype)?, numbers(&places, Some(DType::Int64))?);
            let kept = kept.as_ref().map(|(new, width)| (&new[..], *width));
            sparse::spread(&values, &places, &offsets, columns, kept, threads)
        })?;
        let mut to = Delivery::new(py, &self.home.goal);
        let rows = to.give(rows)?.unbind();
        to.finish()?;
        Ok(rows)
    }

    /// The same dataset for whoever makes something of its attributes of these names, and what is in them. To read it is an
    /// error with the text `OTHER_NOTES` if they are not the same any more.
    ///
    /// The second part is a list with the number of rows, the attributes, and the value of what nobody has written. If `join`
    /// has made the dataset of others, that is one entry for each of them.
    fn _sealed<'py>(&self, py: Python<'py>, names: Vec<String>) -> PyResult<(PyDataset, Vec<Noted<'py>>)> {
        let (dataset, names) = (self.now(), Arc::from(names));
        let (sealed, notes) = away(py, || dataset.sealed(&names))?;
        let refer = |pointer| Reference::new(&self.home, &dataset.file, pointer);
        let values = |notes: Notes| {
            let attributes = PyDict::new(py);
            for (name, parts) in notes.attributes {
                attributes.set_item(name, plain(py, parts, &refer)?)?;
            }
            PyResult::Ok((notes.rows, attributes, plain(py, notes.fill, &refer)?))
        };
        let notes = notes.into_iter().map(values).collect::<PyResult<_>>()?;
        Ok((PyDataset { dtype: self.dtype, ..PyDataset::new(self.home.clone(), sealed, self.way.clone()) }, notes))
    }

    /// Another number for each version of the file, and None if a change could go unnoticed at the moment.
    fn _version(&self) -> Option<u64> {
        self.dataset.file.store.lasting()
    }

    /// What the numbers at `key` stand for, or those of the boxes that begin at `starts`.
    ///
    /// Each of `notes` has the scale and the offset, which numbers mean that there is nothing, and the least and the
    /// largest that are right. The first of `parts` says about how many rows of the answer that is, and which of `notes` they
    /// have. For boxes, these are the rows of all boxes. If there are no `parts`, all rows have the first one.
    #[pyo3(signature = (notes, parts, other_sign, dtype, key, starts, shape))]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn _unpack(
        &self,
        py: Python<'_>,
        notes: Vec<(f64, f64, Vec<Bound<'_, PyAny>>, Option<Bound<'_, PyAny>>, Option<Bound<'_, PyAny>>)>,
        parts: Vec<(usize, usize)>,
        other_sign: bool,
        dtype: &Bound<'_, PyAny>,
        key: &Bound<'_, PyAny>,
        starts: Option<&Bound<'_, PyAny>>,
        shape: Vec<usize>,
    ) -> PyResult<Py<PyAny>> {
        let note = |number: &Bound<'_, PyAny>| match number.extract() {
            Ok(number) => PyResult::Ok(Note::Whole(number)),
            Err(_) => Ok(Note::Float(number.extract()?)),
        };
        let meanings = notes.iter().map(|(scale, offset, missing, least, most)| {
            PyResult::Ok(Meaning {
                scale: *scale,
                offset: *offset,
                missing: missing.iter().map(note).collect::<PyResult<_>>()?,
                least: least.as_ref().map(note).transpose()?,
                most: most.as_ref().map(note).transpose()?,
            })
        });
        let meanings: Vec<Meaning> = meanings.collect::<PyResult<_>>()?;
        let (dataset, dtype) = (self.now(), give::dtype_of(dtype)?);
        let selection = match starts {
            Some(starts) => crops(starts, &shape, dataset.about.shape())?,
            None => select(key, dataset.about.shape())?,
        };
        let bytes = selection.shape.iter().fold(dtype.size(), |all, &length| all.saturating_mul(length));
        let threads = give::is_worker(py, bytes).then_some(1);
        let found = away(py, || {
            let ask = Ask { column: 0, dtype: None };
            let found = dataset.load(&selection.requests, &selection.shape, &[ask], threads)?;
            let Some(Values::Numbers(raw)) = found.into_iter().next().map(|part| part.values) else {
                return unsupported("a scale for something that is no number");
            };
            let kind = if other_sign { packed::other_sign(raw.dtype()) } else { raw.dtype() };
            let (rows, count) =
                (parts.iter().map(|part| part.0).sum::<usize>(), selection.shape.iter().product::<usize>());
            let wrong = || Error::Argument("these parts do not fit the rows".into());
            // How many elements a row has.
            let width = count.checked_div(rows).unwrap_or(0);
            let of_part = |&(rows, i): &(usize, usize)| Ok((rows * width, meanings.get(i).ok_or_else(wrong)?));
            let parts = match (&parts[..], &meanings[..]) {
                ([], [first, ..]) => vec![(count, first)],
                _ => parts.iter().map(of_part).collect::<Result<_, _>>()?,
            };
            packed::unpack(&raw.with_dtype(kind)?, &parts, dtype, threads)
        })?;
        let mut to = Delivery::new(py, &self.home.goal);
        let found = to.give(found)?.unbind();
        to.finish()?;
        Ok(found)
    }

    /// For `numpy.asarray`.
    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__(&self, py: Python<'_>, dtype: Option<&Bound<'_, PyAny>>, copy: Option<bool>) -> PyResult<Py<PyAny>> {
        let _ = copy;
        Self::read(&Bound::new(py, self.for_library(py, Library::NumPy))?, None, dtype, None, None)
    }

    /// The device of its tensors of PyTorch, or None if that is the memory of this computer.
    #[getter]
    fn _device<'py>(&self, py: Python<'py>) -> Option<&Bound<'py, PyAny>> {
        self.home.goal.device(py).filter(|_| self.home.goal.library() == Library::PyTorch)
    }

    /// The same dataset with arrays that belong to no library, as if the file was open with `library=None`.
    fn _plain(&self, py: Python<'_>) -> Self {
        self.for_library(py, Library::Nobody)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Reopen<'py>> {
        let again = reduce(py, &self.home, &self.now().file, &self.way)?;
        let Some(dtype) = self.dtype else { return Ok(again) };
        let own = PyDataset { dtype: None, ..PyDataset::new(self.home.clone(), self.now(), self.way.clone()) };
        let function = py.import("torchhdf5._native")?.getattr("_astype")?;
        Ok((function, (own, dtype.name()).into_pyobject(py)?))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let name = match (self.way.name(py)?, self.parts()) {
            (Some(name), _) => name.into_owned(),
            (None, Some(parts)) => format!("of {} parts", parts.len()),
            (None, None) => "without a name".into(),
        };
        let shape = self.shape(py)?.map_or_else(|| Ok("None".into()), |shape| shape.repr()?.extract::<String>())?;
        Ok(format!("<Dataset {name}: shape {shape}, {}>", self.dtype(py)?.str()?))
    }
}

/// The names of the parts of an element.
pub fn names_of(columns: &[Column]) -> Vec<String> {
    let mut names: Vec<String> = columns.iter().filter_map(|column| column.names.first().cloned()).collect();
    names.dedup();
    names
}

impl PyDataset {
    pub fn new(home: Arc<Home>, dataset: Dataset, way: Way) -> Self {
        Self { home, dataset, newer: Lock::default(), way, dtype: None }
    }

    fn for_library(&self, py: Python<'_>, library: Library) -> Self {
        let Home { options, file, .. } = &*self.home;
        let home = Home { source: py.None(), goal: library.into(), options: options.clone(), file: file.clone() };
        Self { dtype: self.dtype, ..Self::new(Arc::new(home), self.now(), self.way.clone()) }
    }

    fn codec(&self) -> Option<Filter> {
        let about = self.now().about;
        let is_codec = |filter: &&Filter| {
            !Filter::is_rounding(filter.id) && !matches!(&filter.title()[..], "shuffle" | "fletcher32")
        };
        about.pipeline.0.iter().find(is_codec).cloned()
    }

    fn has_filter(&self, name: &str) -> bool {
        self.now().about.pipeline.0.iter().any(|filter| filter.title() == name)
    }

    /// The dataset as it was when somebody asked for it last.
    pub fn now(&self) -> Dataset {
        let known = self.newer.lock().clone().unwrap_or_else(|| self.dataset.clone());
        if !known.file.can_change() || known.is_current() {
            return known;
        }
        // Whoever changes the file may wait for Python.
        match Python::attach(|py| py.detach(|| known.refreshed())) {
            Ok(new) => {
                *self.newer.lock() = Some(new.clone());
                new
            }
            // What asks for its elements says what is wrong.
            Err(_) => known,
        }
    }

    /// The columns that somebody wants, and whether that is one part with a name, which then comes without the dict.
    pub fn asks(
        columns: &[Column],
        fields: &[String],
        is_table: bool,
        dtype: Option<DType>,
    ) -> PyResult<(Vec<Ask>, usize)> {
        let all = |column| Ask { column, dtype };
        if fields.is_empty() {
            return Ok(((0..columns.len()).map(all).collect(), 0));
        }
        let mut asks = vec![];
        for field in fields {
            let path: Vec<&str> = field.split('/').collect();
            let before = asks.len();
            asks.extend(
                (0..columns.len())
                    .filter(|&i| {
                        let names = &columns[i].names;
                        names.first() == Some(field)
                            || names.len() >= path.len() && names.iter().zip(&path).all(|(a, b)| a == b)
                    })
                    .map(all),
            );
            if asks.len() == before {
                let text = format!("the elements have no part {field:?}, but {:?}", names_of(columns));
                return Err(PyKeyError::new_err(text));
            }
        }
        let depth = match fields {
            _ if is_table => 0,
            [field] if columns[asks[0].column].names.first() == Some(field) => 1,
            [field] => field.split('/').count(),
            _ => 0,
        };
        Ok((asks, depth))
    }

    fn load(
        &self,
        py: Python<'_>,
        dataset: &Dataset,
        selection: Selection,
        dtype: Option<DType>,
        out: Option<&Bound<'_, PyAny>>,
        threads: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let Selection { requests, shape, fields, is_table } = selection;
        let dtype = dtype.or(self.dtype);
        let about = &dataset.about;
        if about.space.is_null {
            return Ok(py.None());
        }
        let bytes = shape.iter().fold(about.datatype.size, |all, &length| all.saturating_mul(length));
        let threads = threads.or_else(|| give::is_worker(py, bytes).then_some(1));
        // Pairs of whole numbers can become complex numbers, if somebody wants that.
        let into = out.map(|out| PyResult::Ok(View::of(out)?.dtype())).transpose()?;
        let complex = dtype.or(into).filter(|dtype| matches!(dtype, DType::Complex64 | DType::Complex128));
        let complex = complex.filter(|_| fields.is_empty() && about.is_pair());
        let (asks, depth) = match (complex, dtype) {
            (Some(_), _) => (vec![], 0),
            (None, dtype) => Self::asks(&about.columns, &fields, is_table, dtype)?,
        };
        if let Some(out) = out {
            return Self::fill(py, dataset, &requests, &shape, &asks, complex, out, threads);
        }
        check(py, &self.home.goal, &about.columns, &asks)?;
        let mut to = Delivery::new(py, &self.home.goal);
        let found = if let Some(dtype) = complex {
            to.give(away(py, || dataset.load_pairs(&requests, &shape, dtype, threads))?)?
        } else if let [ask] = asks[..]
            && about.columns[ask.column].names.len() == depth
            && let Some(there) = to.bring(dataset, &requests, &shape, &asks, threads)?
        {
            there
        } else {
            let mut parts = away(py, || dataset.load(&requests, &shape, &asks, threads))?;
            parts.iter_mut().for_each(|part| drop(part.names.drain(..depth)));
            let refer = |pointer| Reference::new(&self.home, &dataset.file, pointer);
            give(&mut to, parts, shape.is_empty(), &refer)?
        };
        to.finish()?;
        Ok(found.unbind())
    }

    #[allow(clippy::too_many_arguments)]
    fn fill(
        py: Python<'_>,
        dataset: &Dataset,
        requests: &[Request],
        shape: &[usize],
        asks: &[Ask],
        complex: Option<DType>,
        out: &Bound<'_, PyAny>,
        threads: Option<usize>,
    ) -> PyResult<Py<PyAny>> {
        let mut view = View::of(out)?;
        let mut whole = shape.to_vec();
        if let [ask] = asks {
            whole.extend(dataset.about.columns[ask.column].shape());
        } else if complex.is_none() {
            return Err(PyValueError::new_err(
                "the elements have several parts. Name one of them to read into a tensor",
            ));
        }
        if view.shape() != whole {
            let text = format!("out has the shape {:?}, and what is read has {whole:?}", view.shape());
            return Err(PyValueError::new_err(text));
        }
        let wanted = complex.or_else(|| asks.first().and_then(|ask| ask.dtype));
        if view.is_swapped() || wanted.is_some_and(|dtype| dtype != view.dtype()) {
            return Err(PyValueError::new_err(format!("out has numbers of another type: {}", view.dtype().name())));
        }
        let dtype = view.dtype();
        away(py, || match asks {
            [ask] => dataset.load_into(view.bytes_mut()?, requests, Ask { dtype: Some(dtype), ..*ask }, threads),
            _ => dataset.load_pairs_into(view.bytes_mut()?, requests, dtype, threads),
        })?;
        Ok(out.clone().unbind())
    }
}

/// The type of the tensors that elements with these columns become, or that they become with another `dtype`.
pub fn dtype_of<'py>(
    py: Python<'py>,
    columns: &[Column],
    dtype: Option<DType>,
    library: Library,
) -> PyResult<Bound<'py, PyAny>> {
    let one = |item: &Item| match item {
        Item::Number(number) => match dtype.map_or_else(|| number.dtype(), Ok) {
            Ok(dtype) => give::dtype(py, dtype, library),
            Err(_) => Ok(PyString::new(py, &format!("{} bytes", number.bytes())).into_any()),
        },
        Item::Text(_) | Item::LongText => Ok(PyString::new(py, "text").into_any()),
        Item::List(_) => Ok(PyString::new(py, "list").into_any()),
        Item::Reference(_) => Ok(PyString::new(py, "reference").into_any()),
    };
    give::nest(py, columns.iter().map(|column| Ok((column.names.clone(), one(&column.item)?))))
}
