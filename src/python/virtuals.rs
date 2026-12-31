//! Virtual datasets, as h5py has them: a plan of what is where, and the datasets that have it.

use pyo3::sync::PyOnceLock;
use pyo3::types::PyEllipsis;

use super::how::{New, Place as Goes};
use super::*;
use crate::virtuals::{Mapping, Selection as Chosen};
use crate::{Axis, SourceFile, Span, Type, VirtualSource};

/// The end of a slice of an axis without end.
pub const UNLIMITED: u64 = u64::MAX;

/// The elements of a dataset, or some of them, for a part of a virtual dataset.
///
/// This is a dataset, or the path of a file with the `name` and the `shape` of a dataset in it. The file does not have to be
/// there yet. A path that is not a whole one begins in the folder of the file with the virtual dataset. An index selects
/// some elements, which is possible once.
///
/// With `h5.UNLIMITED` as the end of a slice, the part is as long as the dataset is when somebody reads it. A `%b` in the path
/// or in the name is a number, which counts the steps of such a slice: each of them is in a dataset of its own.
#[pyclass(name = "VirtualSource", module = "torchhdf5", frozen)]
pub struct PySource {
    file: SourceFile,
    #[pyo3(get)]
    name: String,
    lengths: Vec<u64>,
    kind: Option<Type>,
    #[pyo3(get)]
    dtype: Option<Py<PyAny>>,
    #[pyo3(get)]
    maxshape: Vec<Option<u64>>,
    /// What an index has selected, unless that is all, and its shape.
    chosen: Option<(Option<Vec<Span>>, Vec<usize>)>,
}

#[pymethods]
impl PySource {
    #[new]
    #[pyo3(signature = (path_or_dataset, name=None, shape=None, dtype=None, maxshape=None))]
    fn new(
        path_or_dataset: &Bound<'_, PyAny>,
        name: Option<String>,
        shape: Option<&Bound<'_, PyAny>>,
        dtype: Option<Bound<'_, PyAny>>,
        maxshape: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        if let Ok(dataset) = path_or_dataset.cast::<PyDataset>() {
            if name.is_some() || shape.is_some() || dtype.is_some() || maxshape.is_some() {
                return Err(PyTypeError::new_err("a dataset has a name, a shape and a type already"));
            }
            return Self::of(dataset);
        }
        let (Some(name), Some(shape)) = (name, shape) else {
            return Err(PyTypeError::new_err("the path of a file needs the name and the shape of a dataset in it"));
        };
        let lengths = axes(shape)?;
        let path = path_or_dataset.extract::<PathBuf>()?.to_string_lossy().into_owned();
        Ok(Self {
            file: SourceFile::Named(path),
            name,
            kind: dtype.as_ref().map(kind_of).transpose()?,
            dtype: dtype.map(Bound::unbind),
            maxshape: maxshape.map_or_else(|| Ok(lengths.iter().copied().map(Some).collect()), axes)?,
            lengths,
            chosen: None,
        })
    }

    /// The path of the file.
    #[getter]
    fn path(&self) -> String {
        match &self.file {
            SourceFile::Named(name) => name.clone(),
            SourceFile::Known(path) => path.to_string_lossy().into_owned(),
        }
    }

    /// The shape of what is selected.
    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        match &self.chosen {
            Some((_, shape)) => PyTuple::new(py, shape),
            None => PyTuple::new(py, &self.lengths),
        }
    }

    fn __getitem__(&self, key: &Bound<'_, PyAny>) -> PyResult<Self> {
        if self.chosen.is_some() {
            return Err(PyValueError::new_err("something is selected already. Use one index for all"));
        }
        let py = key.py();
        let (spans, shape) = choose(key, &self.lengths)?;
        let is_all = key.is_instance_of::<PyEllipsis>();
        Ok(Self {
            file: self.file.clone(),
            name: self.name.clone(),
            lengths: self.lengths.clone(),
            kind: self.kind.clone(),
            dtype: self.dtype.as_ref().map(|dtype| dtype.clone_ref(py)),
            maxshape: self.maxshape.clone(),
            chosen: Some(((!is_all).then_some(spans), shape)),
        })
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!("<VirtualSource {:?} of {:?}, shape {}>", self.name, self.path(), self.shape(py)?))
    }
}

impl PySource {
    fn of(dataset: &Bound<'_, PyDataset>) -> PyResult<Self> {
        let this = dataset.get();
        let (Some(path), Some(name), now) =
            (this.way.file(&this.home).path(), this.way.name(dataset.py())?, this.now())
        else {
            let text = "a part of a virtual dataset has to be a dataset with a name, in a file that has a path";
            return Err(PyValueError::new_err(text));
        };
        Ok(Self {
            file: SourceFile::Known(path.into()),
            name: name.into(),
            lengths: now.about.shape().to_vec(),
            kind: Some(now.kind()?),
            dtype: Some(this.dtype(dataset.py())?.unbind()),
            maxshape: now.about.space.most.clone(),
            chosen: None,
        })
    }
}

/// What an index selects on each axis, and its shape.
fn choose(key: &Bound<'_, PyAny>, lengths: &[u64]) -> PyResult<(Vec<Span>, Vec<usize>)> {
    let Selection { requests, shape, fields, .. } = select(key, lengths)?;
    let [request] = &requests[..] else { return Err(PyTypeError::new_err("this index has too many parts")) };
    if !fields.is_empty() {
        return Err(PyTypeError::new_err("a part of a virtual dataset has whole elements"));
    }
    let mut spans: Vec<Span> = request.axes.iter().map(|axis| Span { axis: axis.clone(), is_endless: false }).collect();
    let picks = match key.cast::<PyTuple>() {
        Ok(picks) => picks.iter().collect(),
        Err(_) => vec![key.clone()],
    };
    let mut gap = 0;
    for (i, pick) in picks.iter().enumerate() {
        if pick.is_instance_of::<PyEllipsis>() {
            gap = lengths.len() + 1 - picks.len();
        }
        let Ok(slice) = pick.cast::<PySlice>() else { continue };
        if slice.getattr("stop")?.extract::<u64>().is_ok_and(|stop| stop == UNLIMITED) {
            let number = |name, usual| match slice.getattr(name)? {
                number if number.is_none() => Ok(usual),
                number => number.extract::<u64>(),
            };
            let axis = if gap > 0 { i + gap - 1 } else { i };
            let Axis::Range { count, .. } = spans[axis].axis else { continue };
            let (start, step) = (number("start", 0)?, number("step", 1)?);
            spans[axis] = Span { axis: Axis::Range { start, step, count }, is_endless: true };
        }
    }
    Ok((spans, shape))
}

/// What is where in a virtual dataset, which `create_virtual_dataset` makes of it.
///
/// ```python
/// layout = h5.VirtualLayout((8, 1000), "float32")
/// for i in range(8):
///     layout[i] = h5.VirtualSource(f"run-{i}.h5", "signal", shape=(1000,))
/// file.create_virtual_dataset("signals", layout)
/// ```
///
/// Each place gets a `VirtualSource`, or a dataset. `dtype` is what the numbers become when somebody reads them, and that of
/// the first dataset if there is none. `maxshape` says how long each axis can get, where None is no limit.
#[pyclass(name = "VirtualLayout", module = "torchhdf5", frozen)]
pub struct PyLayout {
    lengths: Vec<u64>,
    #[pyo3(get)]
    dtype: Option<Py<PyAny>>,
    kind: Lock<Option<Type>>,
    most: Option<Vec<Option<usize>>>,
    parts: Lock<Vec<VirtualSource>>,
}

#[pymethods]
impl PyLayout {
    #[new]
    #[pyo3(signature = (shape, dtype=None, maxshape=None, filename=None))]
    fn new(
        shape: &Bound<'_, PyAny>,
        dtype: Option<Bound<'_, PyAny>>,
        maxshape: Option<&Bound<'_, PyAny>>,
        filename: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        // h5py wants to know the file early. Here it is enough to know it when the dataset is made.
        let _ = filename;
        Ok(Self {
            lengths: axes(shape)?,
            kind: Lock::new(dtype.as_ref().map(kind_of).transpose()?),
            dtype: dtype.map(Bound::unbind),
            most: maxshape.map(axes).transpose()?,
            parts: Lock::new(vec![]),
        })
    }

    #[getter]
    fn shape<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        PyTuple::new(py, &self.lengths)
    }

    #[getter]
    fn maxshape<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        self.most.as_ref().map(|most| PyTuple::new(py, most)).transpose()
    }

    fn __setitem__(&self, key: &Bound<'_, PyAny>, source: &Bound<'_, PyAny>) -> PyResult<()> {
        let made;
        let source = match (source.cast::<PySource>(), source.cast::<PyDataset>()) {
            (Ok(source), _) => source.get(),
            (_, Ok(dataset)) => {
                made = PySource::of(dataset)?;
                &made
            }
            _ => return Err(PyTypeError::new_err("a part of a virtual dataset is a VirtualSource or a dataset")),
        };
        let part = VirtualSource {
            file: source.file.clone(),
            path: source.name.clone(),
            here: choose(key, &self.lengths)?.0,
            shape: source.lengths.clone(),
            there: source.chosen.as_ref().and_then(|(spans, _)| spans.clone()),
        };
        part.check()?;
        if let Some(kind) = &source.kind {
            self.kind.lock().get_or_insert_with(|| kind.clone());
        }
        self.parts.lock().push(part);
        Ok(())
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!("<VirtualLayout, shape {}, {} parts>", self.shape(py)?, self.parts.lock().len()))
    }
}

/// The datasets that `join` has put one after the other, as a plan for a file.
fn joined(dataset: &Bound<'_, PyDataset>) -> PyResult<PyLayout> {
    let (this, now) = (dataset.get(), dataset.get().now());
    let (Way::Joined(sources), Some(lengths)) = (&this.way, now.lengths()) else {
        return Err(PyTypeError::new_err("a virtual dataset is made of a VirtualLayout, or of what join has made"));
    };
    let (sources, name) = &**sources;
    let whole = |start: u64, length: u64| Span {
        axis: Axis::Range { start, step: 1, count: length as usize },
        is_endless: false,
    };
    let (mut parts, mut start) = (vec![], 0);
    for (source, &length) in sources.iter().zip(&lengths) {
        let (file, path) = match (source.bind(dataset.py()).cast::<PyDataset>(), name) {
            (Ok(source), _) => {
                let PySource { file, name, .. } = PySource::of(source)?;
                (file, name)
            }
            (Err(_), Some(name)) => (SourceFile::Known(source.extract(dataset.py())?), name.clone()),
            (Err(_), None) => return Err(PyTypeError::new_err("nobody knows the name of a dataset")),
        };
        let inner = &now.about.shape()[1..];
        let here = std::iter::once(whole(start, length)).chain(inner.iter().map(|&length| whole(0, length))).collect();
        parts.push(VirtualSource { file, path, here, shape: [&[length], inner].concat(), there: None });
        start += length;
    }
    Ok(PyLayout {
        lengths: now.about.shape().to_vec(),
        dtype: None,
        kind: Lock::new(Some(now.kind()?)),
        most: None,
        parts: Lock::new(parts),
    })
}

/// Makes a virtual dataset in a file.
pub fn make(
    to: &impl Goes,
    name: &str,
    layout: &Bound<'_, PyAny>,
    fill: Option<Bound<'_, PyAny>>,
    forgets_order: bool,
) -> PyResult<()> {
    let py = layout.py();
    let made;
    let layout = match (layout.cast::<PyLayout>(), layout.cast::<PyDataset>()) {
        (Ok(layout), _) => layout.get(),
        (_, Ok(dataset)) => {
            made = joined(dataset)?;
            &made
        }
        _ => return Err(PyTypeError::new_err("a virtual dataset needs a VirtualLayout")),
    };
    let Some(kind) = layout.kind.lock().clone() else {
        return Err(PyTypeError::new_err("a virtual dataset needs a dtype, or a part that has one"));
    };
    let shape: Vec<usize> = layout.lengths.iter().map(|&length| length as usize).collect();
    let mut packing = How { most: layout.most.clone(), fill, forgets_order, ..How::default() }.packing(kind, &shape)?;
    packing.parts = Some(layout.parts.lock().clone());
    to.dataset(py, name, &New { value: None, shape: &shape, packing: &packing, is_append: false })
}

/// What `build_virtual_dataset` gives to a `with` block.
#[pyclass(module = "torchhdf5", frozen)]
pub struct Building {
    group: Py<PyAny>,
    name: String,
    layout: Py<PyLayout>,
    fill: Option<Py<PyAny>>,
}

impl Building {
    pub fn new(
        group: &Bound<'_, PyAny>,
        name: String,
        shape: &Bound<'_, PyAny>,
        dtype: Option<Bound<'_, PyAny>>,
        maxshape: Option<&Bound<'_, PyAny>>,
        fill: Option<Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let layout = Py::new(group.py(), PyLayout::new(shape, dtype, maxshape, None)?)?;
        Ok(Self { group: group.clone().unbind(), name, layout, fill: fill.map(Bound::unbind) })
    }
}

#[pymethods]
impl Building {
    fn __enter__(&self, py: Python<'_>) -> Py<PyLayout> {
        self.layout.clone_ref(py)
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        kind: &Bound<'_, PyAny>,
        _error: &Bound<'_, PyAny>,
        _trace: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        if kind.is_none() {
            let fill = self.fill.as_ref().map(|fill| fill.clone_ref(py));
            self.group.call_method1(py, "create_virtual_dataset", (&self.name, self.layout.clone_ref(py), fill))?;
        }
        Ok(())
    }
}

/// The parts of a virtual dataset, with the names that h5py gives them.
pub fn sources<'py>(py: Python<'py>, dataset: &Dataset) -> PyResult<Vec<Bound<'py, PyAny>>> {
    static CLASS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    if !dataset.about.is_virtual() {
        return Err(PyValueError::new_err("this is no virtual dataset"));
    }
    let class = CLASS.get_or_try_init(py, || {
        let names = ["vspace", "file_name", "dset_name", "src_space"];
        PyResult::Ok(py.import("collections")?.call_method1("namedtuple", ("VDSmap", names))?.unbind())
    })?;
    let one = |Mapping { file, path, source, here }: Mapping| {
        class.bind(py).call1((index(py, &here)?, file, path, index(py, &source)?))
    };
    away(py, || dataset.mappings())?.into_iter().map(one).collect()
}

/// An index that selects the same elements, or a list with one for each block if they have no single one.
fn index<'py>(py: Python<'py>, chosen: &Chosen) -> PyResult<Bound<'py, PyAny>> {
    let slabs = match chosen {
        Chosen::All => return Ok(PyEllipsis::get(py).to_owned().into_any()),
        Chosen::Nothing => return Ok(PyTuple::new(py, [PySlice::new(py, 0, 0, 1)])?.into_any()),
        Chosen::Slabs(slabs) => slabs,
        Chosen::Blocks(blocks) => {
            let side = |&(start, len): &(u64, u64)| PySlice::new(py, start as isize, (start + len) as isize, 1);
            let one = |block: &crate::virtuals::Block| PyTuple::new(py, block.iter().map(side));
            return Ok(PyList::new(py, blocks.iter().map(one).collect::<PyResult<Vec<_>>>()?)?.into_any());
        }
    };
    let slice = py.get_type::<PySlice>();
    let one = |slab: &crate::virtuals::Slab| match slab.steps() {
        Some((start, stop, step)) => slice.call1((start, stop.unwrap_or(UNLIMITED), step)),
        None => slab.elements().map_or_else(
            || Err(Error::Unsupported("an index for blocks without end".into()).into()),
            |elements| Ok(PyList::new(py, elements)?.into_any()),
        ),
    };
    Ok(PyTuple::new(py, slabs.iter().map(one).collect::<PyResult<Vec<_>>>()?)?.into_any())
}
