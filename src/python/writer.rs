//! New files, written from Python.

use std::path::PathBuf;

use bolide_base::lock::Lock;
use bolide_far::python::away;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::file::check_new;
use super::how::{How, New, Place, axes, codec};
use super::value::{Value, kind_of};
use super::{of_system, virtuals};
use crate::Writer;

/// A new HDF5 file. It gets its name when it is closed without an error. Until then, nobody sees anything of it, and a
/// file that has this name already stays as it is.
///
/// ```python
/// with h5.Writer("data.h5") as file:
///     file["labels"] = labels
///     file.write("images", images, compression="gzip", attrs={"units": "counts"})
///     for batch in batches:
///         file.append("features", batch, compression="zstd")
/// ```
#[pyclass(name = "Writer", module = "torchhdf5", frozen)]
pub struct PyWriter {
    path: PathBuf,
    /// None if it is closed.
    writer: Lock<Option<Writer>>,
}

#[pymethods]
impl PyWriter {
    /// With `replace`, another file with this name goes away when this one is complete. `threads` is how many of them
    /// pack chunks, and all processors if there is no number.
    #[new]
    #[pyo3(signature = (path, *, replace=false, threads=None))]
    fn new(path: PathBuf, replace: bool, threads: Option<usize>) -> PyResult<Self> {
        let path = std::path::absolute(path)?;
        if !replace {
            check_new(&path)?;
        }
        let writer = Writer::create(&path, replace, threads).map_err(|error| of_system(&path, error))?;
        Ok(Self { path, writer: Lock::new(Some(writer)) })
    }

    /// Writes a tensor, a number, a text, lists of them, or a dict of all these, which becomes a group. With `table`, a dict
    /// becomes one dataset, whose elements have a part for each name. A structured array of NumPy does so in any case.
    ///
    /// `compression` is "gzip", "zstd", "lz4", "lzf", "bzip2", "bitshuffle", "bitshuffle-zstd", "blosc", "blosc-zstd",
    /// "blosc-zlib" or "blosc-snappy", and most of them have a `level`. It can also be the name or the number of a filter
    /// that somebody registered, with a list of options as its level, or an object of the package hdf5plugin.
    ///
    /// `chunks` is a shape, the number of rows, or True for a shape that suits most uses. `shuffle` sorts the bytes of
    /// numbers before they are compressed, which gzip, zstd, lz4 and lzf do unless it is False. With `checksum`, a chunk
    /// that has changed on a disk is an error for everybody who reads it.
    ///
    /// `dtype` is what the file has, if that is not the type of the data. `maxshape` says how long each axis can get, where
    /// None is no limit, and then `append` adds rows. Without `data`, a `shape` and a `dtype` make a dataset full of
    /// `fillvalue`, which needs no room.
    #[pyo3(signature = (
        name, data=None, *, compression=None, level=None, chunks=None, shuffle=None, checksum=false, attrs=None,
        table=false, dtype=None, shape=None, maxshape=None, fillvalue=None,
    ))]
    #[expect(clippy::too_many_arguments)]
    fn write<'py>(
        &self,
        py: Python<'py>,
        name: &str,
        data: Option<&Bound<'py, PyAny>>,
        compression: Option<&Bound<'_, PyAny>>,
        level: Option<&Bound<'_, PyAny>>,
        chunks: Option<Bound<'py, PyAny>>,
        shuffle: Option<bool>,
        checksum: bool,
        attrs: Option<&Bound<'py, PyDict>>,
        table: bool,
        dtype: Option<&Bound<'py, PyAny>>,
        shape: Option<Bound<'py, PyAny>>,
        maxshape: Option<Bound<'py, PyAny>>,
        fillvalue: Option<Bound<'py, PyAny>>,
    ) -> PyResult<()> {
        let shape = shape.map(|shape| axes(&shape)).transpose()?;
        let how = How {
            codec: codec(compression, level)?,
            chunks,
            shuffle,
            checksum,
            is_table: table,
            kind: dtype.map(kind_of).transpose()?,
            most: maxshape.map(|most| axes(&most)).transpose()?,
            fill: fillvalue,
            ..How::default()
        };
        match (data, shape) {
            (None, Some(shape)) => how.declare(self, py, name, &shape)?,
            (Some(data), shape) => how.put(self, name, data, shape)?,
            (None, None) => how.put(self, name, py.None().bind(py), None)?,
        }
        attrs.map_or(Ok(()), |attrs| self.set_attrs(name, attrs))
    }

    /// Adds rows at the end of a dataset. The first call makes it, and says how it is packed. An empty list has no type,
    /// so it adds nothing. A dict adds rows to a table.
    #[pyo3(signature = (
        name, data, *, compression=None, level=None, chunks=None, shuffle=None, checksum=false, dtype=None,
    ))]
    #[expect(clippy::too_many_arguments)]
    fn append(
        &self,
        name: &str,
        data: &Bound<'_, PyAny>,
        compression: Option<&Bound<'_, PyAny>>,
        level: Option<&Bound<'_, PyAny>>,
        chunks: Option<Bound<'_, PyAny>>,
        shuffle: Option<bool>,
        checksum: bool,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let codec = codec(compression, level)?;
        let kind = dtype.map(kind_of).transpose()?;
        let how = How { codec, chunks, shuffle, checksum, is_table: true, kind, ..How::default() };
        how.append(self, name, data)
    }

    fn __setitem__(&self, name: &str, data: &Bound<'_, PyAny>) -> PyResult<()> {
        How::default().put(self, name, data, None)
    }

    /// Makes an empty group, unless there is one.
    #[pyo3(signature = (name, attrs=None))]
    fn group(&self, py: Python<'_>, name: &str, attrs: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        self.with(py, |writer| writer.group(name))?;
        attrs.map_or(Ok(()), |attrs| self.set_attrs(name, attrs))
    }

    /// Gives a dataset one more name. Both names lead to the same numbers, which are in the file once. With `soft`, the name
    /// leads to the path, whatever is there and even if nothing is. With `file`, the path is one in another file.
    #[pyo3(signature = (name, target, *, soft=false, file=None))]
    fn link(&self, py: Python<'_>, name: &str, target: &str, soft: bool, file: Option<PathBuf>) -> PyResult<()> {
        self.with(py, |writer| match file {
            Some(file) => writer.link_to_file(name, &file.to_string_lossy(), target),
            None if soft => writer.link_to_path(name, target),
            None => writer.link(name, target),
        })
    }

    /// Makes a dataset whose elements are in other ones, as a `VirtualLayout` says. It also takes a dataset that `join` has
    /// made. What has no part has the `fillvalue`.
    #[pyo3(signature = (name, layout, fillvalue=None))]
    fn create_virtual_dataset(
        &self,
        name: &str,
        layout: &Bound<'_, PyAny>,
        fillvalue: Option<Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        virtuals::make(self, name, layout, fillvalue, false)
    }

    /// Gives attributes to a dataset or a group. The name of the file itself is "/".
    fn set_attrs(&self, name: &str, attrs: &Bound<'_, PyDict>) -> PyResult<()> {
        for (key, value) in attrs {
            let (key, value) = (key.extract::<String>()?, Value::of(&value)?);
            value.check_home(None)?;
            self.with(attrs.py(), |writer| value.with(|data, shape| writer.attribute(name, &key, data, shape)))?;
        }
        Ok(())
    }

    /// Completes the file and gives it its name.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        away(py, || self.writer.lock().take().map_or(Ok(()), Writer::finish))
    }

    /// Throws away what was written. It does nothing after `close`.
    fn discard(&self, py: Python<'_>) {
        py.detach(|| drop(self.writer.lock().take()));
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __exit__(
        &self,
        py: Python<'_>,
        kind: &Bound<'_, PyAny>,
        _error: &Bound<'_, PyAny>,
        _trace: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        if kind.is_none() {
            return self.close(py);
        }
        self.discard(py);
        Ok(())
    }

    fn __repr__(&self, py: Python<'_>) -> String {
        let state = if py.detach(|| self.writer.lock().is_some()) { "" } else { ", closed" };
        format!("<Writer {:?}{state}>", self.path)
    }
}

impl PyWriter {
    /// Python goes on while this works.
    fn with<T: Send>(&self, py: Python<'_>, work: impl FnOnce(&mut Writer) -> crate::Result<T> + Send) -> PyResult<T> {
        py.detach(|| self.writer.lock().as_mut().map(work))
            .ok_or_else(|| PyValueError::new_err("this file is closed"))?
            .map_err(PyErr::from)
    }
}

impl Place for PyWriter {
    const HAS_LONG_TEXTS: bool = false;

    fn group(&self, py: Python<'_>, name: &str) -> PyResult<()> {
        self.with(py, |writer| writer.group(name))
    }

    fn dataset(&self, py: Python<'_>, name: &str, new: &New<'_>) -> PyResult<()> {
        let New { value, shape, packing, is_append } = new;
        value.map_or(Ok(()), |value| value.check_home(None))?;
        self.with(py, |writer| match value {
            Some(value) => value.with(|data, _| match is_append {
                true => writer.append(name, data, shape, packing),
                false => writer.write(name, data, shape, packing),
            }),
            None => writer.declare(name, shape, packing),
        })
    }
}
