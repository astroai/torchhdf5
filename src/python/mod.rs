//! The classes for Python. A module of any wheel can have them, with [`register`].

mod give;
mod goal;
mod links;
mod mix;
mod select;
mod value;
mod windows;
mod writer;

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;

use bolide_base::DType;
use bolide_base::lock::Lock;
use bolide_base::python::{Library, View};
use bolide_base::{recent, steady};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyBytes, PyDict, PyIterator, PyList, PySlice, PyString, PyTuple};

use crate::columns::{Column, Item};
use crate::error::Error;
use crate::file::{Again, Found};
use crate::filters::Filter;
use crate::join::{Piece, for_files};
use crate::store::{Place, Remote, Store};
use crate::values::{Part, Pointer, load_many_into};
use crate::virtuals::boxes;
use crate::{Ask, Attributes, Dataset, File, Group, Object, Options, Others, Request, Target, load_many, whole};
use give::{give, plain};
use goal::{Delivery, Goal};
use links::{ExternalLink, HardLink, SoftLink};
use select::{Selection, crops, has_wide_mask, ranges, select};

/// Adds everything to a module.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?;
    module.add_class::<PyGroup>()?;
    module.add_class::<PyFile>()?;
    module.add_class::<PyDataset>()?;
    module.add_class::<PyAttributes>()?;
    module.add_class::<Reference>()?;
    module.add_class::<HardLink>()?;
    module.add_class::<SoftLink>()?;
    module.add_class::<ExternalLink>()?;
    module.add_class::<windows::Windows>()?;
    module.add_class::<writer::PyWriter>()?;
    module.add_function(wrap_pyfunction!(keep_unpacked, module)?)?;
    module.add_function(wrap_pyfunction!(_give_back, module)?)?;
    module.add_function(wrap_pyfunction!(join, module)?)?;
    module.add_function(wrap_pyfunction!(_join, module)?)?;
    module.add_function(wrap_pyfunction!(_load_files, module)?)?;
    module.add_function(wrap_pyfunction!(_shuffle, module)?)?;
    module.add_function(wrap_pyfunction!(_steadily, module)?)?;
    module.add_function(wrap_pyfunction!(_open, module)?)?;
    module.add_function(wrap_pyfunction!(_astype, module)?)?;
    module.add_function(wrap_pyfunction!(is_hdf5, module)?)
}

/// How a file was opened, so that another process can open it again.
struct Home {
    source: Py<PyAny>,
    goal: Goal,
    options: Options,
    file: Arc<File>,
}

/// How to come to an object again.
#[derive(Clone)]
enum Way {
    Name(String),
    Address(u64),
    /// The datasets or the paths of which `join` has made it, and the name of the dataset in these files.
    Joined(Arc<(Vec<Py<PyAny>>, Option<String>)>),
}

impl Way {
    fn name(&self) -> Option<&str> {
        match self {
            Way::Name(name) => Some(name),
            Way::Address(_) | Way::Joined(_) => None,
        }
    }

    fn join(&self, path: &str) -> Way {
        match self {
            _ if path.starts_with('/') => Way::Name(path.into()),
            Way::Name(name) => Way::Name(format!("{}/{}", name.trim_end_matches('/'), path.trim_end_matches('/'))),
            Way::Address(_) | Way::Joined(_) => self.clone(),
        }
    }
}

/// Bytes that come from an object of Python, which knows its `size` and has a function `read_many`.
struct PyRemote {
    object: Py<PyAny>,
    size: u64,
}

fn python_error(error: PyErr) -> Error {
    Error::File(format!("reading from afar failed: {error}"))
}

impl bolide_base::Source for PyRemote {
    fn size(&self) -> u64 {
        self.size
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> crate::Result<()> {
        let bytes = self.read_many(std::slice::from_ref(&(at..at + out.len() as u64)))?;
        match bytes.first() {
            Some(bytes) if bytes.len() == out.len() => {
                out.copy_from_slice(bytes);
                Ok(())
            }
            _ => Err(Error::File("the source has sent fewer bytes than it should".into())),
        }
    }
}

impl Remote for PyRemote {
    fn read_many(&self, ranges: &[std::ops::Range<u64>]) -> crate::Result<Vec<Vec<u8>>> {
        let ranges: Vec<(u64, u64)> = ranges.iter().map(|range| (range.start, range.end)).collect();
        Python::attach(|py| {
            let answer = self.object.bind(py).call_method1("read_many", (ranges,))?;
            let parts = answer.try_iter()?.map(|part| {
                let part = part?;
                match part.cast::<PyBytes>() {
                    Ok(bytes) => Ok(bytes.as_bytes().to_vec()),
                    Err(_) => Ok(View::of(&part)?.bytes()?.to_vec()),
                }
            });
            parts.collect::<PyResult<_>>()
        })
        .map_err(python_error)
    }
}

/// The bytes of an object of Python, for as long as it exists.
struct Kept(View);

impl AsRef<[u8]> for Kept {
    fn as_ref(&self) -> &[u8] {
        self.0.bytes().unwrap_or(&[])
    }
}

fn open_file(source: &Bound<'_, PyAny>, options: &Options) -> PyResult<Arc<File>> {
    let py = source.py();
    if let Ok(path) = source.extract::<PathBuf>()
        && !path.to_string_lossy().contains("://")
    {
        return Ok(py.detach(|| File::open(path, options.clone()))?);
    }
    let place = if source.hasattr("read_many")? {
        let size = source.getattr("size")?.extract()?;
        Place::Far(Arc::new(PyRemote { object: source.clone().unbind(), size }))
    } else if source.is_instance_of::<PyString>() || source.hasattr("read")? {
        let far = py.import("torchhdf5._remote")?.call_method1("far", (source,))?;
        return open_file(&far, options);
    } else {
        let view = View::of(source).map_err(|_| {
            PyTypeError::new_err("a file is a path, an address, bytes, or an object that is open for reading")
        })?;
        view.bytes()?;
        Place::Near(Arc::new(bolide_base::file::Bytes(Arc::new(Kept(view)))))
    };
    Ok(py.detach(|| File::new(place, None, options.clone()))?)
}

fn others_of(name: &str) -> PyResult<Others> {
    match name {
        "never" => Ok(Others::Never),
        "folder" => Ok(Others::Folder),
        "anywhere" => Ok(Others::Anywhere),
        _ => Err(PyValueError::new_err(format!("other_files is \"never\", \"folder\" or \"anywhere\", not {name:?}"))),
    }
}

/// A group of datasets and of other groups. It is used like a dict.
#[pyclass(name = "Group", module = "torchhdf5", frozen, subclass)]
struct PyGroup {
    home: Arc<Home>,
    group: Group,
    way: Way,
}

/// An HDF5 file that is open for reading.
///
/// `source` is a path, an address such as "s3://bucket/data.h5", the bytes of a file, or an object that is open for
/// reading. `mode` is "r". `library` says what tensors are made: "torch", "jax", "numpy", or None for arrays that any library can take.
/// `device` is where those of PyTorch are, such as "cuda".
///
/// With `cache`, decoded chunks stay in memory for whoever wants another part of them. `keep_unpacked` says how many bytes
/// those of all files may take. `other_files` says which files this one may lead to:
/// those in its "folder", those "anywhere", or "never" any. With `fill_missing`, data in files that are missing has the
/// fill value, and otherwise it is an error. With `while_written`, a file that another program is writing can be read.
/// h5py calls this `swmr`, which works as well. Its other choices, such as `rdcc_nbytes`, change nothing here.
#[pyclass(name = "File", module = "torchhdf5", frozen, extends = PyGroup)]
struct PyFile;

impl PyFile {
    fn of(group: PyGroup) -> PyClassInitializer<PyFile> {
        PyClassInitializer::from(group).add_subclass(PyFile)
    }
}

#[pymethods]
impl PyFile {
    #[new]
    #[pyo3(signature = (source, mode="r", library=Library::PyTorch, *, device=None, cache=true, other_files="folder",
                        fill_missing=false, while_written=false, **options))]
    #[expect(clippy::too_many_arguments)]
    fn new(
        source: Bound<'_, PyAny>,
        mode: &str,
        library: Library,
        device: Option<Bound<'_, PyAny>>,
        #[pyo3(from_py_with = is_true)] cache: bool,
        other_files: &str,
        fill_missing: bool,
        while_written: bool,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<PyFile>> {
        check_mode(mode)?;
        let while_written = while_written || options.map_or(Ok(false), of_h5py)?;
        let goal = Goal::new(library, device)?;
        let options = Options { cache, others: others_of(other_files)?, fill_missing, while_written };
        let file = open_file(&source, &options)?;
        let group = file.root();
        let home = Arc::new(Home { source: source.unbind(), goal, options, file });
        Ok(PyFile::of(PyGroup { home, group, way: Way::Name("/".into()) }))
    }

    /// The path, or None if the file is only in memory.
    #[getter]
    fn filename(this: PyRef<'_, Self>) -> Option<String> {
        this.as_super().home.file.path().map(|path| path.to_string_lossy().into_owned())
    }

    /// "r", because this file is open for reading.
    #[getter]
    fn mode(&self) -> &str {
        "r"
    }

    /// Does nothing: a file that is open for reading has nothing to write.
    fn flush(&self) {}

    /// Does nothing: a file has nothing to finish, and closes when neither it nor any of its datasets is used any more.
    fn close(&self) {}

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __exit__(&self, _kind: Py<PyAny>, _error: Py<PyAny>, _trace: Py<PyAny>) {}
}

fn check_mode(mode: &str) -> PyResult<()> {
    match mode {
        "r" => Ok(()),
        "torch" | "jax" | "numpy" => {
            Err(PyValueError::new_err(format!("{mode:?} is no mode. File(path, library={mode:?}) makes such tensors")))
        }
        _ => Err(PyValueError::new_err(format!("mode is \"r\", not {mode:?}"))),
    }
}

/// The choices of h5py that say how it works, and not what comes out. The answer is whether another program may be
/// writing the file.
fn of_h5py(options: &Bound<'_, PyDict>) -> PyResult<bool> {
    const TUNING: [&str; 15] = [
        "libver",
        "rdcc_nslots",
        "rdcc_nbytes",
        "rdcc_w0",
        "locking",
        "track_order",
        "track_times",
        "page_buf_size",
        "min_meta_keep",
        "min_raw_keep",
        "alignment_threshold",
        "alignment_interval",
        "meta_block_size",
        "userblock_size",
        "driver",
    ];
    let mut while_written = false;
    for (name, value) in options {
        let name: String = name.extract()?;
        match &name[..] {
            "swmr" => while_written = value.is_truthy()?,
            name if TUNING.contains(&name) => {}
            _ => return Err(PyTypeError::new_err(format!("File has no argument {name:?}"))),
        }
    }
    Ok(while_written)
}

/// Whether there is an HDF5 file at a path. Nothing else about it is looked at.
#[pyfunction]
fn is_hdf5(py: Python<'_>, path: PathBuf) -> bool {
    py.detach(|| crate::store::has_signature(&path))
}

/// Whether an object counts as true, as with `if` in Python.
fn is_true(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    object.is_truthy()
}

/// Keeps no more than so many bytes of decoded chunks, for whoever wants another part of them. That is for all files
/// together, and 256 MB if nobody says something else. 0 gives all of them back.
#[pyfunction]
fn keep_unpacked(bytes: usize) {
    recent::limit(bytes);
}

/// Gives back what is kept for the next call that brings something to a GPU.
#[pyfunction]
fn _give_back() {
    bolide_base::python::gpu::give_back();
}

/// Puts the numbers of an `array` into a random order, which is always the same one for a seed.
#[pyfunction]
fn _shuffle(py: Python<'_>, numbers: PyBuffer<i64>, seed: u64) -> PyResult<()> {
    let mut mixed = numbers.to_vec(py)?;
    mix::shuffle(&mut mixed, seed);
    numbers.copy_from_slice(py, &mixed)
}

/// The answer of `work`, which reads several of these groups and datasets. All of it is of one version of each file: if
/// another program writes to one of them meanwhile, `work` is called again.
#[pyfunction]
fn _steadily(py: Python<'_>, sources: Vec<Bound<'_, PyAny>>, work: Py<PyAny>) -> PyResult<Py<PyAny>> {
    let datasets: Vec<Dataset> =
        sources.iter().filter_map(|source| Some(source.cast::<PyDataset>().ok()?.get().now())).collect();
    let mut stores: Vec<&Store> = datasets.iter().flat_map(Dataset::stores).collect();
    for source in &sources {
        if let Ok(group) = source.cast::<PyGroup>() {
            stores.push(&group.get().group.file.store);
        }
    }
    let mut tries = 0;
    let work = || {
        tries += 1;
        Ok((tries, Python::attach(|py| work.call0(py))))
    };
    // What cannot be compared counts as another answer each time.
    let print = |(tries, made): &(u64, PyResult<Py<PyAny>>)| {
        let made = made.as_ref().ok();
        made.and_then(|made| Python::attach(|py| print_of(made.bind(py)))).unwrap_or(*tries)
    };
    py.detach(|| Store::look_at_all(&stores, work, print))?.1
}

/// A number for some values that two different ones hardly ever share. None for all that is not in memory, or that comes
/// from no file.
fn print_of(made: &Bound<'_, PyAny>) -> Option<u64> {
    if let Ok(dict) = made.cast::<PyDict>() {
        return print_of(dict.items().as_any());
    }
    if let Ok(items) = made.cast::<PyList>() {
        let prints: Option<Vec<u64>> = items.iter().map(|item| print_of(&item)).collect();
        return Some(steady::print(&prints?));
    }
    if let Ok(items) = made.cast::<PyTuple>() {
        return print_of(items.to_list().as_any());
    }
    if let Ok(text) = made.cast::<PyString>() {
        return Some(steady::print(text.to_str().ok()?));
    }
    if let Ok(view) = View::of(made) {
        return Some(steady::print(&(view.shape(), view.bytes().ok()?)));
    }
    // Lists of different lengths.
    let part = |name| print_of(&made.getattr(name).ok()?);
    Some(steady::print(&[part("values")?, part("offsets")?]))
}

/// How a file was opened, for another process.
type Choices = (bool, u8, bool, bool);
/// The library and the device of its tensors.
type Aim<'py> = (Library, Option<Bound<'py, PyAny>>);

fn choices(options: &Options) -> Choices {
    let &Options { cache, others, fill_missing, while_written } = options;
    (cache, others as u8, fill_missing, while_written)
}

fn options_of((cache, others, fill_missing, while_written): Choices) -> Options {
    let others = [Others::Never, Others::Folder, Others::Anywhere][usize::from(others.min(2))];
    Options { cache, others, fill_missing, while_written }
}

/// Opens an object of a file again.
#[pyfunction]
fn _open(source: Bound<'_, PyAny>, aim: Aim<'_>, options: Choices, way: Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
    let py = source.py();
    let goal = Goal::new(aim.0, aim.1)?;
    let options = options_of(options);
    let file = open_file(&source, &options)?;
    let home = Arc::new(Home { source: source.unbind(), goal, options, file });
    let (object, way) = match way.extract::<u64>() {
        Ok(address) => (py.detach(|| home.file.at(address))?, Way::Address(address)),
        Err(_) => {
            let name: String = way.extract()?;
            let object = py.detach(|| home.file.root().get(&name))?;
            (object.ok_or_else(|| PyKeyError::new_err(name.clone()))?, Way::Name(name))
        }
    };
    if way.name() == Some("/") {
        let group = PyGroup { group: home.file.root(), home, way };
        return Ok(Py::new(py, PyFile::of(group))?.into_any());
    }
    wrap(py, home, object, way)
}

/// What to call to get an object again in another process.
type Reopen<'py> = (Bound<'py, PyAny>, Bound<'py, PyTuple>);

fn reduce<'py>(py: Python<'py>, home: &Home, file: &Arc<File>, way: &Way) -> PyResult<Reopen<'py>> {
    let aim = home.goal.names(py)?;
    let module = py.import("torchhdf5._native")?;
    let choices = choices(&home.options);
    let way = match way {
        Way::Joined(sources) => {
            let (sources, name) = &**sources;
            let sources: Vec<_> = sources.iter().map(|source| source.clone_ref(py)).collect();
            return Ok((module.getattr("_join")?, (sources, name, aim, choices).into_pyobject(py)?));
        }
        Way::Name(name) => name.into_pyobject(py)?.into_any().unbind(),
        Way::Address(address) if Arc::ptr_eq(file, &home.file) => address.into_pyobject(py)?.into_any().unbind(),
        Way::Address(_) => return Err(PyTypeError::new_err("only what a name leads to can go to another process")),
    };
    Ok((module.getattr("_open")?, (home.source.clone_ref(py), aim, choices, way).into_pyobject(py)?))
}

impl Home {
    /// The file itself.
    fn open(self: &Arc<Self>, py: Python<'_>) -> PyResult<Py<PyFile>> {
        let group = PyGroup { home: self.clone(), group: self.file.root(), way: Way::Name("/".into()) };
        Py::new(py, PyFile::of(group))
    }
}

/// The group of what a name has led to.
fn parent(py: Python<'_>, home: &Arc<Home>, way: &Way) -> PyResult<Py<PyAny>> {
    let Some(name) = way.name() else {
        return Err(PyValueError::new_err("only what a name leads to is in a group"));
    };
    match name.trim_end_matches('/').rsplit_once('/') {
        None | Some(("", _)) => Ok(home.open(py)?.into_any()),
        Some((path, _)) => {
            let object = py.detach(|| home.file.root().get(path))?;
            let object = object.ok_or_else(|| PyKeyError::new_err(path.to_string()))?;
            wrap(py, home.clone(), object, Way::Name(path.into()))
        }
    }
}

/// The same dataset with another type of its tensors, in another process.
#[pyfunction]
fn _astype(dataset: &Bound<'_, PyDataset>, dtype: &str) -> PyResult<PyDataset> {
    dataset.get().astype(PyString::new(dataset.py(), dtype).as_any())
}

fn wrap(py: Python<'_>, home: Arc<Home>, object: Object, way: Way) -> PyResult<Py<PyAny>> {
    match object {
        Object::Group(group) => Ok(Py::new(py, PyGroup { home, group, way })?.into_any()),
        Object::Dataset(dataset) => Ok(Py::new(py, PyDataset::new(home, dataset, way))?.into_any()),
        Object::Datatype => {
            Err(PyTypeError::new_err("this is a datatype with a name, which has no data. Datasets of this type have"))
        }
    }
}

#[pymethods]
impl PyGroup {
    /// The path of the group, or None if a reference has led to it.
    #[getter]
    fn name(&self) -> Option<&str> {
        self.way.name()
    }

    #[getter]
    fn attrs(&self) -> PyAttributes {
        PyAttributes { home: self.home.clone(), attributes: self.group.attributes() }
    }

    /// The file that it is in.
    #[getter]
    fn file(&self, py: Python<'_>) -> PyResult<Py<PyFile>> {
        self.home.open(py)
    }

    /// The group that it is in. For the first group of a file, that is this one itself.
    #[getter]
    fn parent(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        parent(py, &self.home, &self.way)
    }

    /// The names of what is in it.
    fn keys(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        Ok(py.detach(|| self.group.names())?)
    }

    fn values(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        Ok(self.items(py)?.into_iter().map(|(_, object)| object).collect())
    }

    fn items(&self, py: Python<'_>) -> PyResult<Vec<(String, Py<PyAny>)>> {
        let item = |(name, object): (String, Option<Object>)| {
            let object = object.ok_or_else(|| PyKeyError::new_err(name.clone()))?;
            let object = wrap(py, self.home.clone(), object, self.way.join(&name))?;
            Ok((name, object))
        };
        py.detach(|| self.group.entries())?.into_iter().map(item).collect()
    }

    /// The group or the dataset at a path, or what a reference leads to.
    fn __getitem__(&self, py: Python<'_>, path: &Bound<'_, PyAny>) -> PyResult<Py<PyAny>> {
        match path.cast::<Reference>() {
            Ok(reference) => reference.get().open(py),
            Err(_) => self.item(py, path.extract()?),
        }
    }

    /// The same, or `default` if there is nothing. With `getclass`, it is the class of the object. With `getlink`, it is
    /// how the name leads there: `HardLink`, `SoftLink` or `ExternalLink`.
    #[pyo3(signature = (path, default=None, getclass=false, getlink=false))]
    fn get<'py>(
        &self,
        py: Python<'py>,
        path: &str,
        default: Option<Bound<'py, PyAny>>,
        getclass: bool,
        getlink: bool,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let found = if getlink { self.link(py, path)? } else { self.find(py, path)? };
        match found {
            Some(found) if getclass => Ok(Some(found.get_type().into_any())),
            Some(found) => Ok(Some(found)),
            None => Ok(default),
        }
    }

    fn __contains__(&self, py: Python<'_>, path: &str) -> PyResult<bool> {
        Ok(py.detach(|| self.group.get(path))?.is_some())
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.keys(py)?.len())
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        PyList::new(py, self.keys(py)?)?.try_iter()
    }

    /// A group is something, also if there is nothing in it.
    fn __bool__(&self) -> bool {
        true
    }

    /// Calls a function with the path of everything below this group, until it returns something else than None, which is
    /// the answer. A group comes before what is in it, and otherwise the names are in order. See `walk` for the rest.
    fn visit<'py>(&self, py: Python<'py>, work: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
        for (path, _) in self.in_order(py)? {
            let answer = work.call1((path,))?;
            if !answer.is_none() {
                return Ok(Some(answer));
            }
        }
        Ok(None)
    }

    /// The same for a function that also gets the group or the dataset itself.
    fn visititems<'py>(&self, py: Python<'py>, work: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyAny>>> {
        for (path, object) in self.in_order(py)? {
            let way = self.way.join(&path);
            let answer = work.call1((path, wrap(py, self.home.clone(), object, way)?))?;
            if !answer.is_none() {
                return Ok(Some(answer));
            }
        }
        Ok(None)
    }

    /// Where the links that lead elsewhere lead: a path for each of their names, or a file and a path in it.
    fn links<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let links = PyDict::new(py);
        for link in py.detach(|| self.group.links())? {
            let name = crate::cursor::text(&link.name);
            match link.target {
                Target::Path(path) => links.set_item(name, path)?,
                Target::Other { file, path } => links.set_item(name, (file, path))?,
                Target::Object(_) | Target::Unknown(_) => {}
            }
        }
        Ok(links)
    }

    /// The paths of all groups and datasets below this one, each with its object, and those closer to it first. Links to
    /// other places are not followed. An object with several names comes once, or with `all_names` once for each name of a
    /// dataset.
    #[pyo3(signature = (*, all_names=false))]
    fn walk(&self, py: Python<'_>, all_names: bool) -> PyResult<Vec<(String, Py<PyAny>)>> {
        let (mut found, others) = py.detach(|| self.group.walk_all())?;
        if all_names && !others.is_empty() {
            let datasets = found.iter().filter_map(|(_, object)| match object {
                Object::Dataset(dataset) => Some((dataset.about.address, dataset.clone())),
                _ => None,
            });
            let datasets: HashMap<u64, Dataset> = datasets.collect();
            let others =
                others.into_iter().filter_map(|again| Some((again.path, datasets.get(&again.address)?.clone())));
            found.extend(others.map(|(path, dataset)| (path, Object::Dataset(dataset))));
        }
        let objects = found.into_iter().filter(|(_, object)| !matches!(object, Object::Datatype));
        objects
            .map(|(path, object)| {
                let (way, object) = (self.way.join(&path), self.group.named(&path, object));
                Ok((path, wrap(py, self.home.clone(), object, way)?))
            })
            .collect()
    }

    /// Everything that `walk` finds, in memory: a dict for each group, with what `dataset[...]` is for each dataset.
    /// Many small datasets are read at the same time. A dataset with several names is the same tensor under each of them.
    ///
    /// With a list of paths, only these datasets and groups come, in a dict with the paths. `out` is such a dict with
    /// tensors, and each dataset is read into its tensor.
    #[pyo3(signature = (paths=None, *, out=None, threads=None))]
    fn load<'py>(
        &self,
        py: Python<'py>,
        paths: Option<Vec<String>>,
        out: Option<Bound<'py, PyDict>>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        match (paths, out) {
            (Some(_), Some(_)) => Err(PyTypeError::new_err("out has the paths already")),
            (None, Some(out)) => self.load_into(py, out, threads),
            (Some(paths), None) => {
                let want = |path: &String| self.want(Some(path.clone()));
                let whole = PyDict::new(py);
                let things = load_whole(py, &paths.iter().map(want).collect::<Vec<_>>(), threads)?;
                for (path, thing) in paths.into_iter().zip(things) {
                    whole.set_item(path, thing)?;
                }
                Ok(whole)
            }
            (None, None) => {
                let whole = load_whole(py, &[self.want(None)], threads)?;
                Ok(whole[0].clone().cast_into()?)
            }
        }
    }

    /// The same group, with tensors on another device.
    fn _on(&self, py: Python<'_>, device: Bound<'_, PyAny>) -> PyResult<PyGroup> {
        let Home { source, goal, options, file } = &*self.home;
        let goal = Goal::new(goal.library, Some(device))?;
        let home = Home { source: source.clone_ref(py), goal, options: options.clone(), file: file.clone() };
        Ok(PyGroup { home: Arc::new(home), group: self.group.clone(), way: self.way.clone() })
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Reopen<'py>> {
        reduce(py, &self.home, &self.group.file, &self.way)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> PyResult<String> {
        let this = slf.get();
        let file = this.home.file.path().map_or("in memory".into(), |path| path.display().to_string());
        let class = slf.get_type().name()?;
        let count = this.__len__(slf.py())?;
        Ok(match this.way.name() {
            Some("/") => format!("<{class} {file}: {count} names>"),
            name => format!("<{class} {}: {count} names>", name.unwrap_or("without a name")),
        })
    }
}

/// How many threads read these.
fn threads_for(py: Python<'_>, datasets: &[Dataset], threads: Option<usize>) -> Option<usize> {
    let bytes = datasets.iter().map(|dataset| dataset.about.bytes()).fold(0, u64::saturating_add);
    threads.or_else(|| give::is_worker(py, bytes as usize).then_some(1))
}

/// What `load` should bring: all of a group, or what is at a path in it.
struct Wanted {
    home: Arc<Home>,
    group: Group,
    path: Option<String>,
    /// The file, for a message about one of many.
    place: Option<PathBuf>,
}

impl Wanted {
    fn find(&self) -> Result<Option<Object>, Error> {
        let Some(path) = &self.path else { return Ok(Some(Object::Group(self.group.clone()))) };
        self.group.get(path).map_err(|error| match &self.place {
            Some(place) => error.at(place.display()),
            None => error,
        })
    }

    fn is_not(&self, is_datatype: bool) -> PyErr {
        let path = self.path.clone().unwrap_or_default();
        if is_datatype {
            return PyTypeError::new_err(format!("{path} is no dataset and no group"));
        }
        match &self.place {
            Some(place) => Error::Missing(format!("{}: there is no {path}", place.display())).into(),
            None => PyKeyError::new_err(path),
        }
    }
}

/// What several [`Wanted`] lead to.
#[derive(Hash)]
struct Everything {
    objects: Vec<Object>,
    /// For each of them, what is in it if it is a group.
    inside: Vec<Found>,
    /// All datasets of all of them, and the number of the [`Wanted`] to which each belongs.
    datasets: Vec<Dataset>,
    owners: Vec<usize>,
}

impl Everything {
    /// If there is nothing at a path, the answer is the number of this one, and whether there is a datatype.
    fn find(all: &[Wanted]) -> Result<Result<Self, (usize, bool)>, Error> {
        let find = |i: usize| all[i].find();
        let is_one_file = all.iter().all(|one| Arc::ptr_eq(&one.group.file, &all[0].group.file));
        let found = if is_one_file { all[0].group.file.each(all.len(), find) } else { for_files(all.len(), find) };
        let mut objects = vec![];
        for (i, object) in found?.into_iter().enumerate() {
            match object {
                Some(object @ (Object::Group(_) | Object::Dataset(_))) => objects.push(object),
                other => return Ok(Err((i, other.is_some()))),
            }
        }
        let walk = |i: usize| match &objects[i] {
            Object::Group(group) => group.walk_all(),
            _ => Ok(<_>::default()),
        };
        let inside: Vec<Found> = for_files(objects.len(), walk)?;
        let (mut datasets, mut owners) = (vec![], vec![]);
        for (i, (object, (found, _))) in objects.iter().zip(&inside).enumerate() {
            for object in std::iter::once(object).chain(found.iter().map(|one| &one.1)) {
                if let Object::Dataset(dataset) = object {
                    datasets.push(dataset.clone());
                    owners.push(i);
                }
            }
        }
        Ok(Ok(Self { objects, inside, datasets, owners }))
    }

    /// If all of this is the same as `before`, but some datasets are longer now, they stay as long as they were. So a program
    /// that adds rows all the time does not change what is wanted of the file.
    fn no_longer_than(mut self, before: Option<&(u64, Vec<Dataset>)>) -> Self {
        if let Some((print, datasets)) = before
            && *print == steady::print(&self)
            && self.datasets.iter().zip(datasets).all(|(now, before)| now.about.has_all_of(&before.about))
        {
            self.datasets.clone_from(datasets);
        }
        self
    }
}

/// Everything that belongs to these objects, in memory: what `dataset[...]` is for a dataset, and a dict for a group.
/// Many small datasets are read at the same time. All that comes from one file is of the same version of it.
fn load_whole<'py>(py: Python<'py>, wanted: &[Wanted], threads: Option<usize>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let Some(first) = wanted.first() else { return Ok(vec![]) };
    let stores: Vec<_> = wanted.iter().map(|one| &one.group.file.store).collect();
    let mut brought = None;
    if first.home.goal.has_device() {
        let bring = || {
            Ok(py.detach(|| Everything::find(wanted))?.map(|all| {
                let values = bring_all(py, wanted, &all, threads);
                (all, values)
            }))
        };
        brought = Store::look_once(&stores, bring).transpose()?;
    }
    // Where there is no GPU. If the file has changed meanwhile, everything comes into the memory of this computer first.
    let found = match brought {
        Some(brought) => brought,
        None => {
            let mut before = None;
            let load = || {
                let all = match Everything::find(wanted)? {
                    Ok(all) => all.no_longer_than(before.as_ref()),
                    Err(missing) => return Ok(Err(missing)),
                };
                // The first look does not need it.
                if stores.iter().any(|store| store.lasting().is_none()) {
                    before = Some((steady::print(&all), all.datasets.clone()));
                }
                let threads = Python::attach(|py| threads_for(py, &all.datasets, threads));
                let parts = load_many(&all.datasets, threads)?;
                Ok(Ok((all, parts)))
            };
            py.detach(|| Store::look_at_all(&stores, load, steady::print))?.map(|(all, parts)| {
                let values = give_all(py, wanted, &all, parts);
                (all, values)
            })
        }
    };
    let (Everything { objects, inside, .. }, values) =
        found.map_err(|(i, is_datatype)| wanted[i].is_not(is_datatype))?;
    let mut values = values?.into_iter();
    let mut next = || values.next().ok_or_else(|| PyErr::from(Error::Internal("a dataset is missing".into())));
    let mut answers = vec![];
    for (object, (found, others)) in objects.iter().zip(inside) {
        if let Object::Dataset(_) = object {
            answers.push(next()?);
            continue;
        }
        let whole = PyDict::new(py);
        let mut groups = HashMap::from([(String::new(), whole.clone())]);
        // Only a damaged file has a slash in a name.
        let place = |groups: &HashMap<String, Bound<'py, PyDict>>, path: &str| match path.rsplit_once('/') {
            Some((group, name)) if groups.contains_key(group) => (groups[group].clone(), name.to_string()),
            _ => (whole.clone(), path.to_string()),
        };
        let mut known = HashMap::new();
        let mut later = others.iter().peekable();
        for (i, (path, object)) in found.into_iter().enumerate() {
            // The other names get their places in the order of the file, before their values are known.
            while let Some(again) = later.next_if(|again| again.before <= i) {
                let (group, name) = place(&groups, &again.path);
                group.set_item(name, py.None())?;
            }
            let (group, name) = place(&groups, &path);
            match object {
                Object::Datatype => {}
                Object::Group(_) => {
                    let dict = PyDict::new(py);
                    group.set_item(name, &dict)?;
                    groups.insert(path, dict);
                }
                Object::Dataset(dataset) => {
                    let value = next()?;
                    group.set_item(name, &value)?;
                    if !others.is_empty() {
                        known.insert(dataset.about.address, value);
                    }
                }
            }
        }
        for again in &others {
            let (group, name) = place(&groups, &again.path);
            if let Some(value) = known.get(&again.address) {
                group.set_item(name, value)?;
            } else if group.contains(&name)? {
                group.del_item(name)?;
            }
        }
        answers.push(whole.into_any());
    }
    Ok(answers)
}

/// Datasets for a GPU come into the memory of this computer up to so many bytes at a time.
const AT_ONCE: u64 = 256 << 20;

/// What was read of all datasets, as tensors.
fn give_all<'py>(
    py: Python<'py>,
    wanted: &[Wanted],
    all: &Everything,
    parts: Vec<Vec<Part>>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let to = wanted[0].home.goal.begin(py);
    let numbers = 0..all.datasets.len();
    let values = numbers.zip(parts).map(|(i, parts)| give_one(&to, wanted, all, i, parts)).collect::<PyResult<_>>()?;
    to.finish()?;
    Ok(values)
}

fn give_one<'py>(
    to: &Delivery<'py>,
    wanted: &[Wanted],
    all: &Everything,
    i: usize,
    parts: Vec<Part>,
) -> PyResult<Bound<'py, PyAny>> {
    let dataset = &all.datasets[i];
    let refer = |pointer| Reference::new(&wanted[all.owners[i]].home, &dataset.file, pointer);
    match dataset.about.space.is_null {
        true => Ok(to.py.None().into_bound(to.py)),
        false => give(to, parts, dataset.about.shape().is_empty(), &refer),
    }
}

/// All datasets for a GPU: the large ones while they are read, and the others in groups.
fn bring_all<'py>(
    py: Python<'py>,
    wanted: &[Wanted],
    all: &Everything,
    threads: Option<usize>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let datasets = &all.datasets;
    let threads = threads_for(py, datasets, threads);
    let to = wanted[0].home.goal.begin(py);
    let mut answers: Vec<Option<Bound<'py, PyAny>>> = vec![None; datasets.len()];
    let load = |numbers: Range<usize>, answers: &mut [Option<Bound<'py, PyAny>>]| {
        let numbers: Vec<usize> = numbers.filter(|&i| answers[i].is_none()).collect();
        let some: Vec<Dataset> = numbers.iter().map(|&i| datasets[i].clone()).collect();
        for (i, parts) in numbers.into_iter().zip(py.detach(|| load_many(&some, threads))?) {
            answers[i] = Some(give_one(&to, wanted, all, i, parts)?);
        }
        PyResult::Ok(())
    };
    let (mut start, mut bytes) = (0, 0);
    for (i, dataset) in datasets.iter().enumerate() {
        let shape: Vec<usize> = dataset.about.shape().iter().map(|&length| length as usize).collect();
        if dataset.about.is_plain() {
            let ask = Ask { column: 0, dtype: None };
            answers[i] = to.bring(dataset, &[whole(dataset.about.shape())], &shape, &[ask], threads)?;
        }
        let own = if answers[i].is_some() { 0 } else { dataset.about.bytes() };
        if bytes > 0 && bytes + own > AT_ONCE {
            load(start..i, &mut answers)?;
            (start, bytes) = (i, 0);
        }
        bytes += own;
    }
    load(start..datasets.len(), &mut answers)?;
    to.finish()?;
    answers.into_iter().map(|one| one.ok_or_else(|| Error::Internal("a dataset is missing".into()).into())).collect()
}

/// So many files are open at the same time, at most.
const FILES: usize = 64;

/// The same dataset or group of many files, all of it in memory, as a list.
#[pyfunction]
#[pyo3(signature = (paths, name, library, *, device=None, cache=true, other_files="folder", fill_missing=false,
                    while_written=false, threads=None))]
#[allow(clippy::too_many_arguments)]
fn _load_files<'py>(
    py: Python<'py>,
    paths: Vec<Bound<'py, PyAny>>,
    name: &str,
    library: Library,
    device: Option<Bound<'py, PyAny>>,
    cache: bool,
    other_files: &str,
    fill_missing: bool,
    while_written: bool,
    threads: Option<usize>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let options = Options { cache, others: others_of(other_files)?, fill_missing, while_written };
    let mut answers = vec![];
    for paths in paths.chunks(FILES) {
        let places = paths.iter().map(|path| path.extract::<PathBuf>()).collect::<PyResult<Vec<_>>>()?;
        let open = |i: usize| File::open(&places[i], options.clone()).map(Some);
        let files = py.detach(|| for_files(places.len(), open))?;
        let mut wanted = vec![];
        for ((file, path), place) in files.into_iter().flatten().zip(paths).zip(places) {
            let (goal, options, group) = (Goal::new(library, device.clone())?, options.clone(), file.root());
            let home = Arc::new(Home { source: path.clone().unbind(), goal, options, file });
            let path = (!name.trim_matches('/').is_empty()).then(|| name.to_string());
            wanted.push(Wanted { home, group, path, place: Some(place) });
        }
        answers.extend(load_whole(py, &wanted, threads)?);
    }
    Ok(answers)
}

/// Datasets one after the other on their first axis, as if they were one. All of them have the same type, and the same
/// length on all other axes.
///
/// `sources` are datasets, or paths of files that all have a dataset with this `name`. Files are opened when something of
/// them is wanted, so there can be more of them than a process may have open. `library` and the other choices are those
/// of `File`. The attributes are those of the first dataset, and `parts` says how many rows each of them has.
///
/// ```python
/// images = h5.join(sorted(glob.glob("train-*.h5")), "images")
/// images[[70_000, 3, 12_345]]
/// ```
#[pyfunction]
#[pyo3(signature = (sources, name=None, library=Library::PyTorch, *, device=None, cache=true, other_files="folder",
                    fill_missing=false, while_written=false))]
#[allow(clippy::too_many_arguments)]
fn join(
    py: Python<'_>,
    sources: Bound<'_, PyAny>,
    name: Option<String>,
    library: Library,
    device: Option<Bound<'_, PyAny>>,
    cache: bool,
    other_files: &str,
    fill_missing: bool,
    while_written: bool,
) -> PyResult<PyDataset> {
    let options = Options { cache, others: others_of(other_files)?, fill_missing, while_written };
    let sources: Vec<Bound<'_, PyAny>> = match sources.try_iter() {
        Ok(all) if !sources.is_instance_of::<PyString>() => all.collect::<PyResult<_>>()?,
        _ => return Err(PyTypeError::new_err(SOURCES)),
    };
    join_all(py, &sources, name, Goal::new(library, device)?, options)
}

const SOURCES: &str = "join takes a list of datasets, or a list of paths and the name of a dataset";

/// Joins the same datasets again, in another process.
#[pyfunction]
fn _join(
    py: Python<'_>,
    sources: Vec<Bound<'_, PyAny>>,
    name: Option<String>,
    aim: Aim<'_>,
    options: Choices,
) -> PyResult<PyDataset> {
    join_all(py, &sources, name, Goal::new(aim.0, aim.1)?, options_of(options))
}

fn join_all(
    py: Python<'_>,
    sources: &[Bound<'_, PyAny>],
    name: Option<String>,
    goal: Goal,
    options: Options,
) -> PyResult<PyDataset> {
    let (mut pieces, mut home) = (vec![], None);
    let (label, choices) = (name.as_deref().map(Arc::<str>::from), Arc::new(options.clone()));
    for source in sources {
        match (source.cast::<PyDataset>(), &label) {
            (Ok(dataset), None) => {
                home.get_or_insert_with(|| dataset.get().home.clone());
                pieces.push(Piece::Open(dataset.get().now()));
            }
            (Err(_), Some(name)) => match source.extract::<PathBuf>() {
                Ok(path) if !path.to_string_lossy().contains("://") => {
                    pieces.push(Piece::Closed { path, name: name.clone(), options: choices.clone() });
                }
                _ => {
                    let file = open_file(source, &options)?;
                    match py.detach(|| file.root().get(name))? {
                        Some(Object::Dataset(dataset)) => pieces.push(Piece::Open(dataset)),
                        _ => return Err(PyKeyError::new_err(name.to_string())),
                    }
                }
            },
            _ => return Err(PyTypeError::new_err(SOURCES)),
        }
    }
    let dataset = py.detach(|| Dataset::join(pieces))?;
    let home = home.unwrap_or_else(|| Arc::new(Home { source: py.None(), goal, options, file: dataset.file.clone() }));
    let sources = sources.iter().map(|source| source.clone().unbind()).collect();
    Ok(PyDataset::new(home, dataset, Way::Joined(Arc::new((sources, name)))))
}

impl PyGroup {
    /// What is below this group: each group before what is in it, and otherwise by name.
    fn in_order(&self, py: Python<'_>) -> PyResult<Vec<(String, Object)>> {
        let (mut found, others) = py.detach(|| self.group.walk_all())?;
        found.retain(|(_, object)| !matches!(object, Object::Datatype));
        // A dataset with several names comes with the first one of them in this order.
        let mut first: HashMap<u64, String> = HashMap::new();
        for Again { path, address, .. } in others {
            match first.entry(address) {
                Entry::Occupied(mut known) if path.split('/').lt(known.get().split('/')) => _ = known.insert(path),
                Entry::Occupied(_) => {}
                Entry::Vacant(place) => _ = place.insert(path),
            }
        }
        for (path, object) in &mut found {
            if let Object::Dataset(dataset) = object
                && let Some(other) = first.remove(&dataset.about.address)
                && other.split('/').lt(path.split('/'))
            {
                *path = other;
            }
        }
        found.sort_by(|(one, _), (other, _)| one.split('/').cmp(other.split('/')));
        Ok(found.into_iter().map(|(path, object)| (path.clone(), self.group.named(&path, object))).collect())
    }

    fn want(&self, path: Option<String>) -> Wanted {
        Wanted { home: self.home.clone(), group: self.group.clone(), path, place: None }
    }

    /// The objects at some paths.
    fn objects(&self, py: Python<'_>, paths: &[String]) -> PyResult<Vec<Object>> {
        let file = &self.group.file;
        let find = || file.each(paths.len(), |i| self.group.get(&paths[i]));
        let found = py.detach(|| file.store.look(find))?;
        let object = |(object, path): (Option<Object>, &String)| match object {
            Some(Object::Datatype) => Err(PyTypeError::new_err(format!("{path} is no dataset and no group"))),
            Some(object) => Ok(object),
            None => Err(PyKeyError::new_err(path.clone())),
        };
        found.into_iter().zip(paths).map(object).collect()
    }

    fn load_into<'py>(
        &self,
        py: Python<'py>,
        out: Bound<'py, PyDict>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let paths = out.keys().extract::<Vec<String>>()?;
        let dataset = |(object, path): (Object, &String)| match object {
            Object::Dataset(dataset) => Ok(dataset),
            _ => Err(PyTypeError::new_err(format!("{path} is no dataset"))),
        };
        let objects = self.objects(py, &paths)?.into_iter().zip(&paths);
        let datasets = objects.map(dataset).collect::<PyResult<Vec<_>>>()?;
        let mut views = out.values().iter().map(|out| View::of(&out)).collect::<PyResult<Vec<_>>>()?;
        let mut places = vec![];
        for ((path, dataset), view) in paths.iter().zip(&datasets).zip(&mut views) {
            let at = |text: String| PyValueError::new_err(format!("{path}: {text}"));
            let about = &dataset.about;
            let [column] = &about.columns[..] else { return Err(at("the elements have several parts".into())) };
            let whole: Vec<usize> = about.shape().iter().map(|&length| length as usize).chain(column.shape()).collect();
            if about.space.is_null || view.shape() != whole {
                return Err(at(format!("out has the shape {:?}, and the dataset has {whole:?}", view.shape())));
            }
            if view.is_swapped() {
                return Err(at("out has numbers in the other order of bytes".into()));
            }
            let ask = Ask { column: 0, dtype: Some(view.dtype()) };
            places.push((view.bytes_mut().map_err(|error| at(error.to_string()))?, ask));
        }
        let threads = threads_for(py, &datasets, threads);
        py.detach(|| load_many_into(&datasets, places, threads))?;
        Ok(out)
    }

    fn item(&self, py: Python<'_>, path: &str) -> PyResult<Py<PyAny>> {
        Ok(self.find(py, path)?.ok_or_else(|| PyKeyError::new_err(path.to_string()))?.unbind())
    }

    fn find<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        let object = py.detach(|| self.group.get(path))?;
        object.map(|object| Ok(wrap(py, self.home.clone(), object, self.way.join(path))?.into_bound(py))).transpose()
    }

    /// The link with this path. The names in front of the last one lead to its group.
    fn link<'py>(&self, py: Python<'py>, path: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
        match py.detach(|| self.group.target(path))? {
            None => Ok(None),
            Some(Target::Object(_) | Target::Unknown(_)) => Ok(Some(Bound::new(py, HardLink)?.into_any())),
            Some(Target::Path(path)) => Ok(Some(Bound::new(py, SoftLink { path })?.into_any())),
            Some(Target::Other { file: filename, path }) => {
                Ok(Some(Bound::new(py, ExternalLink { filename, path })?.into_any()))
            }
        }
    }
}

/// The attributes of a group or a dataset, as plain values of Python. It is used like a dict.
#[pyclass(name = "Attributes", module = "torchhdf5", frozen, mapping)]
struct PyAttributes {
    home: Arc<Home>,
    attributes: Attributes,
}

#[pymethods]
impl PyAttributes {
    fn keys(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        Ok(py.detach(|| self.attributes.names())?)
    }

    fn values(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        Ok(self.items(py)?.into_iter().map(|(_, value)| value).collect())
    }

    fn items(&self, py: Python<'_>) -> PyResult<Vec<(String, Py<PyAny>)>> {
        let all = py.detach(|| self.attributes.load())?;
        all.into_iter().map(|(name, parts)| Ok((name, self.value(py, parts)?))).collect()
    }

    fn __getitem__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.find(py, name)?.ok_or_else(|| PyKeyError::new_err(name.to_string()))
    }

    #[pyo3(signature = (name, default=None))]
    fn get(&self, py: Python<'_>, name: &str, default: Option<Py<PyAny>>) -> PyResult<Option<Py<PyAny>>> {
        Ok(self.find(py, name)?.or(default))
    }

    fn __contains__(&self, py: Python<'_>, name: &str) -> PyResult<bool> {
        Ok(self.keys(py)?.iter().any(|known| known == name))
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.keys(py)?.len())
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        PyList::new(py, self.keys(py)?)?.try_iter()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let text = |(name, value): (String, Py<PyAny>)| Ok(format!("{name:?}: {}", value.bind(py).repr()?));
        let items = self.items(py)?.into_iter().map(text).collect::<PyResult<Vec<_>>>()?;
        Ok(format!("{{{}}}", items.join(", ")))
    }
}

impl PyAttributes {
    fn find(&self, py: Python<'_>, name: &str) -> PyResult<Option<Py<PyAny>>> {
        let found = py.detach(|| self.attributes.get(name))?;
        found.map(|parts| self.value(py, parts)).transpose()
    }

    fn value(&self, py: Python<'_>, parts: Vec<Part>) -> PyResult<Py<PyAny>> {
        let refer = |pointer| Reference::new(&self.home, &self.attributes.file, pointer);
        Ok(plain(py, parts, &refer)?.unbind())
    }
}

/// The place of an object of a file, which some datasets and attributes have. `file[reference]` opens it.
#[pyclass(name = "Reference", module = "torchhdf5", frozen)]
struct Reference {
    home: Arc<Home>,
    file: Arc<File>,
    pointer: Pointer,
}

impl Reference {
    fn new(home: &Arc<Home>, file: &Arc<File>, pointer: Pointer) -> Self {
        Self { home: home.clone(), file: file.clone(), pointer }
    }
}

#[pymethods]
impl Reference {
    /// The object to which it leads.
    fn open(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let object = py.detach(|| self.file.at(self.address()))?;
        wrap(py, self.home.clone(), object, Way::Address(self.address()))
    }

    /// Where the object is in the file.
    #[getter]
    fn address(&self) -> u64 {
        self.pointer.address
    }

    /// The part of the dataset that is meant, as a list of boxes. Each of them is an index for the dataset. None stands
    /// for all of it.
    #[getter]
    fn region<'py>(&self, py: Python<'py>) -> PyResult<Option<Vec<Bound<'py, PyTuple>>>> {
        let Some(region) = &self.pointer.region else { return Ok(None) };
        let Some(boxes) = boxes(region)? else { return Ok(None) };
        let slice = |side: std::ops::Range<u64>| PySlice::new(py, side.start as isize, side.end as isize, 1);
        boxes.into_iter().map(|sides| PyTuple::new(py, sides.into_iter().map(slice))).collect::<PyResult<_>>().map(Some)
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other.cast::<Reference>().is_ok_and(|other| {
            let other = other.get();
            other.pointer == self.pointer && Arc::ptr_eq(&other.file, &self.file)
        })
    }

    fn __hash__(&self) -> u64 {
        self.address()
    }

    fn __repr__(&self) -> String {
        let part = if self.pointer.region.is_some() { "a part of " } else { "" };
        format!("<Reference to {part}{:#x}>", self.address())
    }
}

/// Numbers, texts or lists in a file. Nothing is read before somebody asks for it: `dataset[0:10]` reads a tensor.
///
/// An index has numbers, slices, an ellipsis and one list of numbers in any order, or a tensor of them, or one of bool.
/// If the elements have several parts, the tensors come as a dict, and a name in the index reads only that part.
#[pyclass(name = "Dataset", module = "torchhdf5", frozen)]
struct PyDataset {
    home: Arc<Home>,
    /// As it was when somebody opened it.
    dataset: Dataset,
    /// As it was at the last `refresh`.
    newer: Lock<Option<Dataset>>,
    way: Way,
    /// The type of its tensors, if somebody has asked for another one than that of the file.
    dtype: Option<DType>,
}

#[pymethods]
impl PyDataset {
    /// The path of the dataset, or None if a reference has led to it.
    #[getter]
    fn name(&self) -> Option<&str> {
        self.way.name()
    }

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
        self.home.open(py)
    }

    /// The group that it is in.
    #[getter]
    fn parent(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        parent(py, &self.home, &self.way)
    }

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
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let about = self.now().about;
        let columns = &about.columns;
        let one = |item: &Item| match item {
            Item::Number(number) => match self.dtype.map_or_else(|| number.dtype(), Ok) {
                Ok(dtype) => give::dtype(py, dtype, self.home.goal.library),
                Err(_) => Ok(PyString::new(py, &format!("{} bytes", number.bytes())).into_any()),
            },
            Item::Text(_) | Item::LongText => Ok(PyString::new(py, "text").into_any()),
            Item::List(_) => Ok(PyString::new(py, "list").into_any()),
            Item::Reference(_) => Ok(PyString::new(py, "reference").into_any()),
        };
        give::nest(py, columns.iter().map(|column| Ok((column.names.clone(), one(&column.item)?))))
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
        let parts = py.detach(|| dataset.fill_value())?;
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

    /// Whether its elements are in other datasets.
    #[getter]
    fn is_virtual(&self) -> bool {
        self.now().about.is_virtual()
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

    /// A dataset is something, also if it has no elements.
    fn __bool__(&self) -> bool {
        true
    }

    /// The same dataset, but its tensors have this type. `read` says what happens to the numbers.
    fn astype(&self, dtype: &Bound<'_, PyAny>) -> PyResult<PyDataset> {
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
        let new = py.detach(|| self.now().refreshed())?;
        *self.newer.lock() = Some(new);
        Ok(())
    }

    /// Does nothing: a file that is open for reading has nothing to write.
    fn flush(&self) {}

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

    /// For `torch.from_dlpack` and others: all of it, as a tensor.
    #[pyo3(signature = (**options))]
    fn __dlpack__(slf: &Bound<'_, Self>, options: Option<&Bound<'_, PyDict>>) -> PyResult<Py<PyAny>> {
        let whole = Self::read(slf, None, None, None, None)?;
        Ok(whole.bind(slf.py()).call_method("__dlpack__", (), options)?.unbind())
    }

    fn __dlpack_device__(&self, py: Python<'_>) -> PyResult<(i32, i32)> {
        self.home.goal.dlpack_device(py)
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
    fn read(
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
        Ok(give::ragged(&self.home.goal.begin(py), values.into_bound(py), &offsets, shape)?.unbind())
    }

    /// For `numpy.asarray`.
    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__(&self, py: Python<'_>, dtype: Option<&Bound<'_, PyAny>>, copy: Option<bool>) -> PyResult<Py<PyAny>> {
        let _ = copy;
        let Home { options, file, .. } = &*self.home;
        let home =
            Home { source: py.None(), goal: Library::NumPy.into(), options: options.clone(), file: file.clone() };
        let this = PyDataset { dtype: self.dtype, ..PyDataset::new(Arc::new(home), self.now(), self.way.clone()) };
        Self::read(&Bound::new(py, this)?, None, dtype, None, None)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Reopen<'py>> {
        let again = reduce(py, &self.home, &self.now().file, &self.way)?;
        let Some(dtype) = self.dtype else { return Ok(again) };
        let own = PyDataset { dtype: None, ..PyDataset::new(self.home.clone(), self.now(), self.way.clone()) };
        let function = py.import("torchhdf5._native")?.getattr("_astype")?;
        Ok((function, (own, dtype.name()).into_pyobject(py)?))
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let name = match (self.way.name(), self.parts()) {
            (Some(name), _) => name.to_string(),
            (None, Some(parts)) => format!("of {} parts", parts.len()),
            (None, None) => "without a name".into(),
        };
        let shape = self.shape(py)?.map_or_else(|| Ok("None".into()), |shape| shape.repr()?.extract::<String>())?;
        Ok(format!("<Dataset {name}: shape {shape}, {}>", self.dtype(py)?.str()?))
    }
}

/// The names of the parts of an element.
fn names_of(columns: &[Column]) -> Vec<String> {
    let mut names: Vec<String> = columns.iter().filter_map(|column| column.names.first().cloned()).collect();
    names.dedup();
    names
}

impl PyDataset {
    fn new(home: Arc<Home>, dataset: Dataset, way: Way) -> Self {
        Self { home, dataset, newer: Lock::default(), way, dtype: None }
    }

    fn codec(&self) -> Option<Filter> {
        let about = self.now().about;
        about.pipeline.0.iter().find(|filter| !matches!(&filter.title()[..], "shuffle" | "fletcher32")).cloned()
    }

    fn has_filter(&self, name: &str) -> bool {
        self.now().about.pipeline.0.iter().any(|filter| filter.title() == name)
    }

    /// The dataset as it was when somebody asked for it last.
    fn now(&self) -> Dataset {
        self.newer.lock().clone().unwrap_or_else(|| self.dataset.clone())
    }

    /// The columns that somebody wants, and whether that is one part with a name, which then comes without the dict.
    fn asks(columns: &[Column], fields: &[String], dtype: Option<DType>) -> PyResult<(Vec<Ask>, usize)> {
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
        let Selection { requests, shape, fields } = selection;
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
            (None, dtype) => Self::asks(&about.columns, &fields, dtype)?,
        };
        if let Some(out) = out {
            return Self::fill(py, dataset, &requests, &shape, &asks, complex, out, threads);
        }
        let to = self.home.goal.begin(py);
        let found = if let Some(dtype) = complex {
            to.give(py.detach(|| dataset.load_pairs(&requests, &shape, dtype, threads))?)?
        } else if let [ask] = asks[..]
            && about.columns[ask.column].names.len() == depth
            && let Some(there) = to.bring(dataset, &requests, &shape, &asks, threads)?
        {
            there
        } else {
            let mut parts = py.detach(|| dataset.load(&requests, &shape, &asks, threads))?;
            parts.iter_mut().for_each(|part| drop(part.names.drain(..depth)));
            let refer = |pointer| Reference::new(&self.home, &dataset.file, pointer);
            give(&to, parts, shape.is_empty(), &refer)?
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
        py.detach(|| match asks {
            [ask] => dataset.load_into(view.bytes_mut()?, requests, Ask { dtype: Some(dtype), ..*ask }, threads),
            _ => dataset.load_pairs_into(view.bytes_mut()?, requests, dtype, threads),
        })?;
        Ok(out.clone().unbind())
    }
}
