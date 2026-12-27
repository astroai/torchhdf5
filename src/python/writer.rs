//! New files, written from Python.

use std::path::PathBuf;

use bolide_base::lock::Lock;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};

use super::value::{Value, kind_of, known_kind};
use crate::{Codec, Packing, Split, Type, Writer};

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
        let writer = Writer::create(&path, replace, threads)?;
        Ok(Self { path, writer: Lock::new(Some(writer)) })
    }

    /// Writes a tensor, a number, a text, lists of them, or a dict of all these, which becomes a group. With `table`, a dict
    /// becomes one dataset, whose elements have a part for each name. A structured array of NumPy does so in any case.
    ///
    /// `compression` is "gzip", "zstd", "lz4" or "lzf". `chunks` is a shape, the number of rows, or True for a shape that
    /// suits most uses. `shuffle` sorts the bytes of numbers before they are compressed, which it does unless it is False.
    /// With `checksum`, a chunk that has changed on a disk is an error for everybody who reads it.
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
        compression: Option<&str>,
        level: Option<i32>,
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
        };
        match (data, shape) {
            (None, Some(shape)) => {
                let Some(kind) = how.kind.clone() else {
                    return Err(PyTypeError::new_err("a dataset without data needs a dtype"));
                };
                let packing = how.packing(kind, &shape)?;
                self.with(py, |writer| writer.declare(name, &shape, &packing))?;
            }
            (data, shape) => {
                let data = data.cloned().unwrap_or_else(|| py.None().into_bound(py));
                self.put(name, &data, shape, &how, false)?;
            }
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
        compression: Option<&str>,
        level: Option<i32>,
        chunks: Option<Bound<'_, PyAny>>,
        shuffle: Option<bool>,
        checksum: bool,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let codec = codec(compression, level)?;
        let kind = dtype.map(kind_of).transpose()?;
        let how = How { codec, chunks, shuffle, checksum, is_table: true, kind, most: None, fill: None };
        self.put(name, data, None, &how, true)
    }

    fn __setitem__(&self, name: &str, data: &Bound<'_, PyAny>) -> PyResult<()> {
        self.put(name, data, None, &How::default(), false)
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

    /// Gives attributes to a dataset or a group. The name of the file itself is "/".
    fn set_attrs(&self, name: &str, attrs: &Bound<'_, PyDict>) -> PyResult<()> {
        for (key, value) in attrs {
            let (key, value) = (key.extract::<String>()?, Value::of(&value)?);
            self.with(attrs.py(), |writer| value.with(|data, shape| writer.attribute(name, &key, data, shape)))?;
        }
        Ok(())
    }

    /// Completes the file and gives it its name.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        Ok(py.detach(|| self.writer.lock().take().map_or(Ok(()), Writer::finish))?)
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

/// How somebody wants a dataset to be stored.
#[derive(Default)]
struct How<'py> {
    codec: Option<Codec>,
    chunks: Option<Bound<'py, PyAny>>,
    shuffle: Option<bool>,
    checksum: bool,
    /// Whether a dict is a table, and not a group.
    is_table: bool,
    kind: Option<Type>,
    most: Option<Vec<Option<usize>>>,
    fill: Option<Bound<'py, PyAny>>,
}

impl How<'_> {
    fn packing(&self, kind: Type, shape: &[usize]) -> PyResult<Packing> {
        let split = match &self.chunks {
            None => Split::IfNeeded,
            Some(chunks) => match (chunks.cast::<PyBool>(), chunks.extract::<usize>()) {
                (Ok(chunks), _) => {
                    if chunks.is_true() {
                        Split::Usual
                    } else {
                        Split::IfNeeded
                    }
                }
                (_, Ok(rows)) => Split::Into(std::iter::once(rows).chain(shape.iter().skip(1).copied()).collect()),
                _ => Split::Into(chunks.extract()?),
            },
        };
        let fill = match &self.fill {
            Some(fill) => Some(Value::like(fill, &kind)?.with(|data, _| kind.fill(data))?),
            None => None,
        };
        let most = self.most.as_ref().map(|most| most.iter().map(|most| most.map(|most| most as u64)).collect());
        let (codec, shuffle, checksum) = (self.codec, self.shuffle, self.checksum);
        Ok(Packing { codec, split, shuffle, checksum, most, kind: Some(kind), fill })
    }
}

/// A shape, which can be a single number. Its axes can be None where that means something.
fn axes<T: for<'a, 'py> FromPyObject<'a, 'py, Error = PyErr>>(shape: &Bound<'_, PyAny>) -> PyResult<Vec<T>> {
    match shape.extract::<T>() {
        Ok(length) if !shape.is_none() => Ok(vec![length]),
        _ => shape.try_iter()?.map(|length| length?.extract()).collect(),
    }
}

fn codec(name: Option<&str>, level: Option<i32>) -> PyResult<Option<Codec>> {
    let wrong = |most: i32| PyValueError::new_err(format!("the level goes from 0 to {most}"));
    match name {
        None if level.is_some() => Err(PyValueError::new_err("a level needs the name of a compression")),
        None => Ok(None),
        Some("gzip") => {
            let level = u8::try_from(level.unwrap_or(4)).ok().filter(|&level| level <= 9);
            Ok(Some(Codec::Gzip(level.ok_or_else(|| wrong(9))?)))
        }
        Some("zstd") => Ok(Some(Codec::Zstd(level.unwrap_or(3)))),
        Some("lz4") if level.is_some() => Err(PyValueError::new_err("lz4 has no levels")),
        Some("lz4") => Ok(Some(Codec::Lz4)),
        Some("lzf") if level.is_some() => Err(PyValueError::new_err("lzf has no levels")),
        Some("lzf") => Ok(Some(Codec::Lzf)),
        Some(name) => {
            let text = format!("there is no compression {name:?} for new files, only gzip, zstd, lz4 and lzf");
            Err(PyValueError::new_err(text))
        }
    }
}

impl PyWriter {
    /// Python goes on while this works.
    fn with<T: Send>(&self, py: Python<'_>, work: impl FnOnce(&mut Writer) -> crate::Result<T> + Send) -> PyResult<T> {
        py.detach(|| self.writer.lock().as_mut().map(work))
            .ok_or_else(|| PyValueError::new_err("this file is closed"))?
            .map_err(PyErr::from)
    }

    fn put(
        &self,
        name: &str,
        data: &Bound<'_, PyAny>,
        shape: Option<Vec<usize>>,
        how: &How<'_>,
        is_append: bool,
    ) -> PyResult<()> {
        let py = data.py();
        if !how.is_table
            && let Ok(parts) = data.cast::<PyDict>()
        {
            self.with(py, |writer| writer.group(name))?;
            for (key, part) in parts {
                let Ok(key) = key.extract::<String>() else {
                    return Err(PyTypeError::new_err(format!("{key} is no name for a dataset")));
                };
                self.put(&format!("{name}/{key}"), &part, None, how, false)?;
            }
            return Ok(());
        }
        if is_append && data.cast::<PyList>().is_ok_and(|list| list.is_empty()) {
            return Ok(());
        }
        let known = how.kind.clone().map_or_else(|| known_kind(data), |kind| Ok(Some(kind)))?;
        let value = known.as_ref().map_or_else(|| Value::of(data), |kind| Value::like(data, kind))?;
        let shape = shape.unwrap_or_else(|| value.shape().to_vec());
        let kind = match known {
            Some(kind) => kind,
            None => value.with(|data, _| data.kind(is_append || how.most.is_some()))?,
        };
        let packing = how.packing(kind, &shape)?;
        self.with(py, |writer| {
            value.with(|data, _| match is_append {
                true => writer.append(name, data, &shape, &packing),
                false => writer.write(name, data, &shape, &packing),
            })
        })
    }
}
