//! The classes for Python. A module of any wheel can have them, with [`register`].

mod attributes;
mod change;
mod dataset;
mod datatype;
mod file;
mod filter;
mod give;
mod goal;
mod group;
mod how;
mod join;
mod links;
mod load;
mod mix;
mod raw;
mod select;
mod value;
mod virtuals;
mod windows;
mod writer;

use std::borrow::Cow;
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bolide_base::DType;
use bolide_base::lock::Lock;
use bolide_base::python::{Library, View};
use bolide_base::{recent, steady};
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::{PyFileExistsError, PyKeyError, PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyBytes, PyDict, PyIterator, PyList, PyMemoryView, PySlice, PyString, PyTuple};

use self::how::folders_of;
use crate::columns::{Column, Item};
use crate::error::Error;
use crate::file::Folders;
use crate::file::{Again, Found};
use crate::filters::Filter;
use crate::join::{Piece, for_files};
use crate::look;
use crate::store::{Place, Remote, Store};
use crate::values::{Part, Pointer, load_many_into};
use crate::virtuals::boxes;
use crate::{
    Ask, Attributes, Copying, Dataset, File, Group, NamedType, NewFile, Object, Options, Order, Others, Request,
    Target, load_many, whole,
};
use attributes::{PyAttributes, Reference};
use dataset::PyDataset;
use datatype::PyDatatype;
use file::PyFile;
use give::{give, plain};
use goal::{Delivery, Goal};
use group::PyGroup;
use how::{How, axes, codec};
use links::{ExternalLink, HardLink, SoftLink};
use load::{Wanted, load_whole, threads_for};
use select::{Selection, crops, has_wide_mask, ranges, select};
use value::{Value, kind_of, known_kind};

/// Adds everything to a module.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    bolide_base::python::register(module)?;
    module.add_class::<PyGroup>()?;
    module.add_class::<PyFile>()?;
    module.add_class::<PyDataset>()?;
    module.add_class::<PyDatatype>()?;
    module.add_class::<PyAttributes>()?;
    module.add_class::<Reference>()?;
    module.add_class::<HardLink>()?;
    module.add_class::<SoftLink>()?;
    module.add_class::<ExternalLink>()?;
    module.add_class::<virtuals::PySource>()?;
    module.add_class::<virtuals::PyLayout>()?;
    module.add("UNLIMITED", virtuals::UNLIMITED)?;
    module.add("OTHER_NOTES", crate::seal::OTHER_NOTES)?;
    module.add_class::<windows::Windows>()?;
    module.add_class::<writer::PyWriter>()?;
    module.add_function(wrap_pyfunction!(keep_unpacked, module)?)?;
    module.add_function(wrap_pyfunction!(_give_back, module)?)?;
    module.add_function(wrap_pyfunction!(join::join, module)?)?;
    module.add_function(wrap_pyfunction!(join::_join, module)?)?;
    module.add_function(wrap_pyfunction!(load::_load_files, module)?)?;
    module.add_function(wrap_pyfunction!(load::_load_noted, module)?)?;
    module.add_function(wrap_pyfunction!(_shuffle, module)?)?;
    module.add_function(wrap_pyfunction!(_steadily, module)?)?;
    module.add_function(wrap_pyfunction!(_open, module)?)?;
    module.add_function(wrap_pyfunction!(_astype, module)?)?;
    module.add_function(wrap_pyfunction!(is_hdf5, module)?)?;
    module.add_class::<raw::PyRaw>()?;
    module.add_function(wrap_pyfunction!(raw::_type_of, module)?)?;
    module.add_function(wrap_pyfunction!(raw::_elements, module)?)?;
    module.add_function(wrap_pyfunction!(raw::_fill_of, module)?)?;
    module.add_function(wrap_pyfunction!(raw::_attribute, module)?)?;
    module.add_function(wrap_pyfunction!(raw::_reference, module)?)?;
    module.add_function(wrap_pyfunction!(raw::_to_heap, module)?)?;
    module.add_function(wrap_pyfunction!(raw::_region, module)?)?;
    module.add_function(wrap_pyfunction!(raw::_forget_name, module)?)?;
    module.add_function(wrap_pyfunction!(raw::_keep_unchanged, module)?)?;
    module.add_function(wrap_pyfunction!(raw::_have_order, module)?)?;
    module.add_function(wrap_pyfunction!(raw::_elsewhere, module)?)?;
    module.add_function(wrap_pyfunction!(raw::_look_in, module)?)?;
    module.add_function(wrap_pyfunction!(raw::_name_type, module)?)?;
    module.add_function(wrap_pyfunction!(raw::_stored, module)?)?;
    module.add_function(wrap_pyfunction!(raw::_describe, module)?)?;
    module.add_function(wrap_pyfunction!(raw::_named_type, module)?)?;
    module.add_function(wrap_pyfunction!(filter::_register_filter, module)?)?;
    module.add_function(wrap_pyfunction!(filter::_search_filters, module)?)?;
    module.add_function(wrap_pyfunction!(filter::_knows_filter, module)?)?;
    let flush = wrap_pyfunction!(_flush_all, module)?;
    let py = module.py();
    py.import("atexit")?.call_method1("register", (&flush,))?;
    // A child has the same files, and would not see what is only in the memory of its parent.
    if let Some(register) = py.import("os")?.getattr_opt("register_at_fork")? {
        register.call((), Some(&[("before", &flush)].into_py_dict(py)?))?;
    }
    module.add_function(flush)
}

/// Writes what is in memory to all files that are open to be changed.
#[pyfunction]
fn _flush_all(py: Python<'_>) -> PyResult<()> {
    Ok(py.detach(File::flush_all)?)
}

/// How a file was opened, so that another process can open it again.
pub struct Home {
    source: Py<PyAny>,
    goal: Goal,
    options: Options,
    file: Arc<File>,
}

/// How to come to an object again.
#[derive(Clone)]
pub enum Way {
    /// The path from the first group of the file that was opened. It can lead through links to other files.
    Name(String),
    Trail(Arc<Trail>),
    /// The datasets or the paths of which `join` has made it, and the name of the dataset in these files.
    Joined(Arc<(Vec<Py<PyAny>>, Option<String>)>),
}

/// The way from an object to which a reference has led, or from the first group of another file, to which a link has led.
pub struct Trail {
    file: Arc<File>,
    /// Where the object is. None stands for the first group of the file.
    start: Option<u64>,
    /// The path from there. It is empty for the object itself.
    path: String,
}

impl Trail {
    fn name(&self) -> crate::Result<Option<String>> {
        let Some(address) = self.start else { return Ok(Some(self.path.clone())) };
        let start = self.file.name_of(address)?;
        Ok(start.map(|start| if self.path.is_empty() { start } else { joined(&start, &self.path) }))
    }

    fn open(&self) -> crate::Result<Option<Object>> {
        match self.start {
            None => self.file.root().get(&self.path),
            Some(address) => match (self.file.at(address)?, &*self.path) {
                (object, "") => Ok(Some(object)),
                (Object::Group(group), path) => group.get(path),
                _ => Ok(None),
            },
        }
    }
}

fn joined(start: &str, path: &str) -> String {
    format!("{}/{}", start.trim_end_matches('/'), path.trim_end_matches('/'))
}

impl Way {
    /// The way to an object of this file by its address.
    pub fn at(file: &Arc<File>, address: u64) -> Self {
        Way::Trail(Arc::new(Trail { file: file.clone(), start: Some(address), path: String::new() }))
    }

    /// The way from the first group of this file, if `home` is what was opened.
    fn from_root(home: &Home, file: &Arc<File>, path: &str) -> Self {
        if Arc::ptr_eq(file, &home.file) {
            return Way::Name(path.into());
        }
        Way::Trail(Arc::new(Trail { file: file.clone(), start: None, path: path.into() }))
    }

    /// The path of the object. For something to which a reference has led, the file says which one it has.
    fn name(&self, py: Python<'_>) -> PyResult<Option<Cow<'_, str>>> {
        Ok(match self {
            Way::Name(name) => Some(name.into()),
            Way::Trail(trail) => py.detach(|| trail.name())?.map(Cow::Owned),
            Way::Joined(_) => None,
        })
    }

    /// The file where the path starts.
    fn file<'a>(&'a self, home: &'a Home) -> &'a Arc<File> {
        match self {
            Way::Trail(trail) => &trail.file,
            _ => &home.file,
        }
    }

    /// The way to what has this path in a group of this file, to which this way leads.
    fn join(&self, home: &Home, file: &Arc<File>, path: &str) -> Self {
        match self {
            _ if path.starts_with('/') => Self::from_root(home, file, path),
            Way::Name(name) => Way::Name(joined(name, path)),
            Way::Trail(trail) => {
                let path = if trail.path.is_empty() { path.into() } else { joined(&trail.path, path) };
                Way::Trail(Arc::new(Trail { file: trail.file.clone(), start: trail.start, path }))
            }
            Way::Joined(_) => self.clone(),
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
        return py.detach(|| File::open(&path, options.clone())).map_err(|error| of_system(&path, error));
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

/// What went wrong with a file, as Python says it: if the system has a number for it, the error has it too.
pub fn of_system(path: &Path, error: Error) -> PyErr {
    let raised =
        |number: i32, text: &str| PyOSError::new_err((number, text.to_string(), path.as_os_str().to_os_string()));
    let text = error.text();
    if path.is_dir() {
        return raised(libc::EISDIR, "Is a directory");
    }
    let number = text.strip_suffix(')').and_then(|text| text.rsplit_once(" (os error "));
    if let Some((text, number)) = number
        && let Ok(number) = number.parse()
    {
        // Windows has numbers of its own, for which Python finds the usual ones. A file that is in use has one from here.
        #[cfg(windows)]
        if number != libc::EAGAIN {
            let text = text.rsplit_once(": ").map_or(text, |(_, text)| text).to_string();
            return PyOSError::new_err((0, text, path.as_os_str().to_os_string(), number));
        }
        return raised(number, text.rsplit_once(": ").map_or(text, |(_, text)| text));
    }
    error.into()
}

fn others_of(name: &str) -> PyResult<Others> {
    match name {
        "never" => Ok(Others::Never),
        "folder" => Ok(Others::Folder),
        "anywhere" => Ok(Others::Anywhere),
        _ => Err(PyValueError::new_err(format!("other_files is \"never\", \"folder\" or \"anywhere\", not {name:?}"))),
    }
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
        let work = || Python::attach(|py| work.call0(py));
        // The first look is not compared with others.
        let is_later = stores.iter().any(|store| store.lasting().is_none());
        let (made, heard) = if is_later { look::listen(work) } else { (work(), None) };
        Ok((made, heard.unwrap_or(tries)))
    };
    // If there is no number for the answer, there is one for everything that it was made of. What cannot be compared at all
    // counts as another answer each time.
    let print = |(made, heard): &(PyResult<Py<PyAny>>, u64)| {
        let made = made.as_ref().ok();
        made.and_then(|made| Python::attach(|py| print_of(made.bind(py)))).unwrap_or(*heard)
    };
    py.detach(|| Store::look_at_all(&stores, work, print))?.0
}

/// A number for some values that two different ones hardly ever share. None for all that is not in memory, or that is more
/// than numbers and texts.
fn print_of(made: &Bound<'_, PyAny>) -> Option<u64> {
    // Classes that are more than a dict have other things in them too.
    if let Ok(dict) = made.cast_exact::<PyDict>() {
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
type Choices = (bool, u8, bool, bool, bool, (Option<PathBuf>, Option<PathBuf>));
/// What `_open` gets of a way: the address where it starts, if that is not the first group, and the path from there.
type Steps = (Option<u64>, String);
/// The library and the device of its tensors.
type Aim<'py> = (Library, Option<Bound<'py, PyAny>>);

fn choices(options: &Options) -> Choices {
    let Options { cache, others, fill_missing, while_written, locks, folders } = options.clone();
    (cache, others as u8, fill_missing, while_written, locks, (folders.raw, folders.virtuals))
}

fn options_of((cache, others, fill_missing, while_written, locks, (raw, virtuals)): Choices) -> Options {
    let others = [Others::Never, Others::Folder, Others::Anywhere][usize::from(others.min(2))];
    Options { cache, others, fill_missing, while_written, locks, folders: Folders { raw, virtuals } }
}

/// Opens an object of a file again.
#[pyfunction]
fn _open(source: Bound<'_, PyAny>, aim: Aim<'_>, options: Choices, way: Steps) -> PyResult<Py<PyAny>> {
    let py = source.py();
    let goal = Goal::new(aim.0, aim.1)?;
    let options = options_of(options);
    let file = open_file(&source, &options)?;
    let home = Arc::new(Home { source: source.unbind(), goal, options, file });
    let (start, path) = way;
    if start.is_none() && path == "/" {
        return Ok(home.open(py, &Way::Name("/".into()))?.into_any());
    }
    let trail = Trail { file: home.file.clone(), start, path };
    let object = py.detach(|| trail.open())?.ok_or_else(|| PyKeyError::new_err(trail.path.clone()))?;
    let way = if start.is_none() { Way::Name(trail.path) } else { Way::Trail(Arc::new(trail)) };
    wrap(py, home, object, way)
}

/// What `track_order` of h5py means.
fn order_of(track_order: Option<bool>) -> Order {
    track_order.map_or(Order::default(), |order| Order { links: order, attributes: order })
}

/// What to call to get an object again in another process.
type Reopen<'py> = (Bound<'py, PyAny>, Bound<'py, PyTuple>);

fn reduce<'py>(py: Python<'py>, home: &Home, file: &Arc<File>, way: &Way) -> PyResult<Reopen<'py>> {
    let aim = home.goal.names(py)?;
    let module = py.import("torchhdf5._native")?;
    let mut choices = choices(&home.options);
    // If this process changes the file, it still does so while the other one reads it.
    choices.3 |= file.can_change();
    py.detach(|| file.flush())?;
    let steps: Steps = match way {
        Way::Joined(sources) => {
            let (sources, name) = &**sources;
            let sources: Vec<_> = sources.iter().map(|source| source.clone_ref(py)).collect();
            return Ok((module.getattr("_join")?, (sources, name, aim, choices).into_pyobject(py)?));
        }
        Way::Name(name) => (None, name.clone()),
        Way::Trail(trail) => (trail.start, trail.path.clone()),
    };
    // The other process can be in another folder.
    let own = way.file(home);
    let source = match own.whole_path() {
        Some(path) => path.into_pyobject(py)?.into_any().unbind(),
        None if Arc::ptr_eq(own, &home.file) => home.source.clone_ref(py),
        None => return Err(PyTypeError::new_err("only what is in a file with a path can go to another process")),
    };
    Ok((module.getattr("_open")?, (source, aim, choices, steps).into_pyobject(py)?))
}

impl Home {
    /// The file to which a way leads. It is another one behind a link to another file.
    fn open(self: &Arc<Self>, py: Python<'_>, way: &Way) -> PyResult<Py<PyFile>> {
        let file = way.file(self);
        let group = PyGroup { home: self.clone(), group: file.root(), way: Way::from_root(self, file, "/") };
        Py::new(py, PyFile::of(group))
    }
}

/// The group of what a name has led to.
fn parent(py: Python<'_>, home: &Arc<Home>, way: &Way) -> PyResult<Py<PyAny>> {
    let Some(name) = way.name(py)? else {
        return Err(PyValueError::new_err("only what a name leads to is in a group"));
    };
    let file = way.file(home);
    let path = match name.trim_end_matches('/').rsplit_once('/') {
        None | Some(("", _)) => return Ok(home.open(py, way)?.into_any()),
        Some((path, _)) => path,
    };
    let object = py.detach(|| file.root().get(path))?.ok_or_else(|| PyKeyError::new_err(path.to_string()))?;
    wrap(py, home.clone(), object, Way::from_root(home, file, path))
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
        Object::Datatype(named) => Ok(Py::new(py, PyDatatype { home, named, way })?.into_any()),
    }
}
