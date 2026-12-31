//! Types that have a name of their own in a file.

use super::dataset::dtype_of;
use super::*;
use crate::Datatype;

/// A type with a name of its own in a file, for all datasets that have it. `group[name] = dtype` makes one, and it can be the
/// `dtype` of new datasets.
#[pyclass(name = "Datatype", module = "torchhdf5", frozen)]
pub struct PyDatatype {
    pub home: Arc<Home>,
    pub named: NamedType,
    pub way: Way,
}

#[pymethods]
impl PyDatatype {
    /// The path of the type, or None if no name leads to it.
    #[getter]
    fn name(&self, py: Python<'_>) -> PyResult<Option<String>> {
        Ok(self.way.name(py)?.map(Cow::into_owned))
    }

    /// What is noted about the type, like a dict. See `Attributes`.
    #[getter]
    fn attrs(&self) -> PyAttributes {
        PyAttributes { home: self.home.clone(), attributes: self.named.attributes() }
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

    /// What leads to it from a dataset or an attribute.
    #[getter]
    #[pyo3(name = "ref")]
    fn reference(&self) -> Reference {
        let pointer = Pointer { address: self.named.address, region: None };
        Reference::new(&self.home, &self.named.file, pointer)
    }

    /// The type of the tensors that datasets of this type make. For elements with several parts, it is a dict.
    #[getter]
    fn dtype<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let columns = Column::of(&Datatype::parse(&self.named.message)?)?;
        dtype_of(py, &columns, None, self.home.goal.library())
    }

    #[getter]
    fn _message<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.named.message)
    }

    fn __reduce__<'py>(&self, py: Python<'py>) -> PyResult<Reopen<'py>> {
        reduce(py, &self.home, &self.named.file, &self.way)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let name = self.way.name(py)?.unwrap_or("without a name".into());
        Ok(format!("<Datatype {name}: {}>", self.dtype(py)?.str()?))
    }
}
