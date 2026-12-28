//! Elements as a file has them, and the messages about their types, for `torchhdf5.h5py`. It makes arrays of NumPy of them,
//! with all details of the types.

use super::*;
use crate::change::claim;
use crate::raw::{InHeap, Raw};
use crate::virtuals::new::region;
use crate::{Datatype, Type};

/// The bytes of elements, for whatever takes data. `data` has them one after the other, and there are as many as the
/// `shape` says, each with `size` bytes.
#[pyclass(name = "_Raw", module = "torchhdf5", frozen)]
pub struct PyRaw {
    pub data: Py<PyAny>,
    pub size: usize,
    pub shape: Vec<usize>,
}

#[pymethods]
impl PyRaw {
    #[new]
    fn new(data: Py<PyAny>, size: usize, shape: Vec<usize>) -> Self {
        Self { data, size, shape }
    }
}

/// The message about the type of a dataset.
#[pyfunction]
pub fn _type_of<'py>(py: Python<'py>, dataset: &Bound<'py, PyDataset>) -> PyResult<Bound<'py, PyBytes>> {
    let dataset = dataset.get().now();
    Ok(PyBytes::new(py, &py.detach(|| dataset.kind())?.message()))
}

/// The type with a name that a dataset has, or its attribute with this name. It is None if their type has no name.
#[pyfunction]
#[pyo3(signature = (attributes, name=None))]
pub fn _named_type(py: Python<'_>, attributes: &Bound<'_, PyAttributes>, name: Option<&str>) -> PyResult<Py<PyAny>> {
    let own = attributes.get();
    let (home, file) = (own.home.clone(), &own.attributes.file);
    let found = py.detach(|| {
        let address = own.attributes.named_type(name)?;
        address.map(|address| Ok::<_, Error>((address, file.at(address)?))).transpose()
    })?;
    found.map_or_else(|| Ok(py.None()), |(address, object)| wrap(py, home, object, Way::at(file, address)))
}

/// Selected elements: the shape of the selection, the bytes, and what the heaps of the file have for them.
#[pyfunction]
#[pyo3(signature = (dataset, key, threads=None))]
pub fn _elements<'py>(
    py: Python<'py>,
    dataset: &Bound<'py, PyDataset>,
    key: &Bound<'py, PyAny>,
    threads: Option<usize>,
) -> PyResult<(Vec<usize>, Bound<'py, PyAny>, Bound<'py, PyList>)> {
    let own = dataset.get();
    let now = own.now();
    let Selection { requests, shape, .. } = select(key, now.about.shape())?;
    let count = shape.iter().product();
    let raw = py.detach(|| now.load_raw(&requests, count, threads))?;
    let refer = |pointer| Reference::new(&own.home, &now.file, pointer);
    let (bytes, heaps) = give_raw(py, raw, &refer)?;
    Ok((shape, bytes, heaps))
}

/// The bytes that elements have which nobody has written, and what the heaps have for them. It is None for zeros.
#[pyfunction]
pub fn _fill_of<'py>(
    py: Python<'py>,
    dataset: &Bound<'py, PyDataset>,
) -> PyResult<Option<(Bound<'py, PyAny>, Bound<'py, PyList>)>> {
    let own = dataset.get();
    let now = own.now();
    let refer = |pointer| Reference::new(&own.home, &now.file, pointer);
    py.detach(|| now.fill_raw())?.map(|raw| give_raw(py, raw, &refer)).transpose()
}

/// A reference to some elements of a dataset. None stands for no element.
#[pyfunction]
pub fn _region(dataset: &Bound<'_, PyDataset>, key: &Bound<'_, PyAny>) -> PyResult<Reference> {
    let own = dataset.get();
    let now = own.now();
    let shape = now.about.shape();
    let requests = if key.is_none() { vec![] } else { select(key, shape)?.requests };
    let region = region(&requests, shape)?;
    let pointer = Pointer { address: now.about.address, region: Some(region.into()) };
    Ok(Reference::new(&own.home, &now.file, pointer))
}

/// Takes the name of an object away, which stays where it is.
#[pyfunction]
pub fn _forget_name(py: Python<'_>, group: &Bound<'_, PyGroup>, name: &str) -> PyResult<Py<PyAny>> {
    let own = group.get();
    let object = py.detach(|| own.group.forget_name(name))?;
    let address = match &object {
        Object::Group(group) => group.address,
        Object::Dataset(dataset) => dataset.about.address,
        Object::Datatype(named) => named.address,
    };
    wrap(py, own.home.clone(), object, Way::at(&own.group.file, address))
}

/// The path of the file that an object is in, and its address there, if a link to another file has led to it. Otherwise it is
/// None.
#[pyfunction]
pub fn _elsewhere(object: &Bound<'_, PyAny>) -> Option<(Option<PathBuf>, u64)> {
    let (home, file, address) = if let Ok(dataset) = object.cast::<PyDataset>() {
        let own = dataset.get();
        (&own.home, &own.dataset.file, own.dataset.about.address)
    } else if let Ok(group) = object.cast::<PyGroup>() {
        (&group.get().home, &group.get().group.file, group.get().group.address)
    } else {
        let own = object.cast::<PyDatatype>().ok()?.get();
        (&own.home, &own.named.file, own.named.address)
    };
    (!Arc::ptr_eq(&home.file, file)).then(|| (file.path().map(Path::to_path_buf), address))
}

/// The same dataset, whose other files are looked for in these folders first. That counts for as long as its file is open.
#[pyfunction]
pub fn _look_in(
    py: Python<'_>,
    dataset: &Bound<'_, PyDataset>,
    raw: Option<PathBuf>,
    virtuals: Option<PathBuf>,
) -> PyResult<Py<PyAny>> {
    let own = dataset.get();
    let dataset = &own.dataset;
    let folders = super::how::folders_of(raw, virtuals);
    let object = py.detach(|| {
        let address = dataset.now()?.about.address;
        dataset.file.look_in(address, &folders);
        dataset.file.at(address)
    })?;
    wrap(py, own.home.clone(), object, own.way.clone())
}

/// Where the chunks of a dataset are in its file: the first element of each, the filters that were left out, its first byte
/// and how many there are.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn _stored<'py>(
    py: Python<'py>,
    dataset: &Bound<'py, PyDataset>,
) -> PyResult<Vec<(Bound<'py, PyTuple>, u32, u64, u64)>> {
    let now = dataset.get().now();
    let all = py.detach(|| now.stored())?;
    all.into_iter().map(|one| Ok((PyTuple::new(py, one.start)?, one.mask, one.at, one.len))).collect()
}

/// Gives a name to a type, of which this is the message.
#[pyfunction]
pub fn _name_type(py: Python<'_>, group: &Bound<'_, PyGroup>, name: &str, message: &[u8]) -> PyResult<()> {
    let (group, kind) = (&group.get().group, kind_of_message(message)?);
    py.detach(|| group.make_type(name, &kind, Order { links: false, attributes: false }))?;
    Ok(())
}

/// Whether an object knows in which order its attributes were made.
#[pyfunction]
pub fn _have_order(py: Python<'_>, attributes: &Bound<'_, PyAttributes>) -> PyResult<bool> {
    let attributes = &attributes.get().attributes;
    Ok(py.detach(|| attributes.have_order())?)
}

/// An attribute: the message about its type, its shape or None, its bytes, and what the heaps of the file have for them.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn _attribute<'py>(
    py: Python<'py>,
    attributes: &Bound<'py, PyAttributes>,
    name: &str,
) -> PyResult<Option<(Bound<'py, PyBytes>, Option<Vec<u64>>, Bound<'py, PyAny>, Bound<'py, PyList>)>> {
    let own = attributes.get();
    let Some(raw) = py.detach(|| own.attributes.raw(name))? else { return Ok(None) };
    let refer = |pointer| Reference::new(&own.home, &own.attributes.file, pointer);
    let (bytes, heaps) = give_raw(py, raw.elements, &refer)?;
    Ok(Some((PyBytes::new(py, &raw.kind), raw.shape, bytes, heaps)))
}

/// The place of an object that has this address.
#[pyfunction]
pub fn _reference(group: &Bound<'_, PyGroup>, address: u64) -> Reference {
    let group = group.get();
    Reference::new(&group.home, &group.group.file, Pointer { address, region: None })
}

/// What a file writes about the object at this address: how many hard links lead to it, when it has changed, and
/// the kind, the flags and the bytes of each message.
#[pyfunction]
#[allow(clippy::type_complexity)]
pub fn _describe<'py>(
    py: Python<'py>,
    group: &Bound<'py, PyGroup>,
    address: u64,
) -> PyResult<(u32, Option<u32>, Vec<(u16, u8, Bound<'py, PyBytes>)>)> {
    let file = &group.get().group.file;
    let found = py.detach(|| file.describe(address))?;
    let message = |(kind, flags, data): (u16, u8, Vec<u8>)| (kind, flags, PyBytes::new(py, &data));
    Ok((found.names, found.time, found.messages.into_iter().map(message).collect()))
}

/// Puts lists into the heap of a file that can change. Each is some bytes, for elements of so many of them. The answer has
/// 16 bytes for each list, which lead to it.
#[pyfunction]
pub fn _to_heap<'py>(
    py: Python<'py>,
    group: &Bound<'py, PyGroup>,
    lists: Vec<Bound<'py, PyBytes>>,
    size: usize,
) -> PyResult<Bound<'py, PyBytes>> {
    let lists: Vec<&[u8]> = lists.iter().map(|list| list.as_bytes()).collect();
    let file = &group.get().group.file;
    let slots = py.detach(|| file.put_lists(&lists, size))?;
    Ok(PyBytes::new(py, &slots))
}

fn give_raw<'py>(
    py: Python<'py>,
    raw: Raw,
    refer: &dyn Fn(Pointer) -> Reference,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyList>)> {
    let one = |heap: InHeap| {
        Ok(match heap {
            InHeap::Texts(texts) => PyList::new(py, texts.iter().map(|text| PyBytes::new(py, text)))?.into_any(),
            InHeap::Lists { offsets, values } => {
                let (bytes, heaps) = give_raw(py, values, refer)?;
                PyTuple::new(py, [PyList::new(py, offsets)?.into_any(), bytes, heaps.into_any()])?.into_any()
            }
            InHeap::Regions(all) => PyList::new(
                py,
                all.into_iter()
                    .map(|pointer| pointer.map(|pointer| Bound::new(py, refer(pointer))).transpose())
                    .collect::<PyResult<Vec<_>>>()?,
            )?
            .into_any(),
        })
    };
    let heaps = raw.heaps.into_iter().map(one).collect::<PyResult<Vec<_>>>()?;
    Ok((raw.bytes.into_python(py, Library::NumPy)?, PyList::new(py, heaps)?))
}

/// What a message about a type says, for a dataset or an attribute that gets it.
pub fn kind_of_message(message: &[u8]) -> PyResult<Type> {
    let size = Datatype::parse(message)?.size;
    Ok(Type::Known(message.to_vec(), size))
}

/// A file that other programs cannot change for as long as this exists.
#[pyclass(name = "Lock", module = "torchhdf5._native", frozen)]
pub struct PyLock(#[expect(dead_code, reason = "the system has the lock until it is closed")] std::fs::File);

/// Keeps other programs from changing a file. It is an error if one does so now, and None if there are no locks.
#[pyfunction]
pub fn _keep_unchanged(py: Python<'_>, path: PathBuf) -> PyResult<Option<PyLock>> {
    let kept = py.detach(|| claim::keep(&path)).map_err(|error| of_system(&path, error))?;
    Ok(kept.map(PyLock))
}
