//! How a name can lead to something.

use pyo3::prelude::*;

/// The name of an object of the same file. An object can have several of them.
#[pyclass(module = "torchhdf5", frozen, eq)]
#[derive(PartialEq)]
pub struct HardLink;

#[pymethods]
impl HardLink {
    #[new]
    fn new() -> Self {
        Self
    }

    fn __repr__(&self) -> &str {
        "<HardLink>"
    }
}

/// A name that leads to another path of the same file. There may be nothing at that path.
#[pyclass(module = "torchhdf5", frozen, eq, get_all)]
#[derive(PartialEq)]
pub struct SoftLink {
    pub path: String,
}

#[pymethods]
impl SoftLink {
    #[new]
    fn new(path: String) -> Self {
        Self { path }
    }

    fn __repr__(&self) -> String {
        format!("<SoftLink to {:?}>", self.path)
    }
}

/// A name that leads to a path in another file.
#[pyclass(module = "torchhdf5", frozen, eq, get_all)]
#[derive(PartialEq)]
pub struct ExternalLink {
    pub filename: String,
    pub path: String,
}

#[pymethods]
impl ExternalLink {
    #[new]
    fn new(filename: &Bound<'_, PyAny>, path: String) -> PyResult<Self> {
        let filename = filename.py().import("os")?.call_method1("fspath", (filename,))?.extract()?;
        Ok(Self { filename, path })
    }

    fn __repr__(&self) -> String {
        format!("<ExternalLink to {:?} in {:?}>", self.path, self.filename)
    }
}
