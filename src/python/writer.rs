//! New files, written from Python.

use std::path::PathBuf;

use bolide_base::DType;
use bolide_base::lock::Lock;
use bolide_base::python::View;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyComplex, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

use crate::convert::swap;
use crate::error::argument;
use crate::{Codec, Data, Packing, Split, Writer};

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

    /// Writes a tensor, a number, a text, lists of them, or a dict of all these, which becomes a group.
    ///
    /// `compression` is "gzip", "zstd" or "lz4". `chunks` is a shape, the number of rows, or True for a shape that suits
    /// most uses. `shuffle` sorts the bytes of numbers before they are compressed, which it does unless it is False.
    /// With `checksum`, a chunk that has changed on a disk is an error for everybody who reads it.
    #[pyo3(signature = (name, data, *, compression=None, level=None, chunks=None, shuffle=None, checksum=false, attrs=None))]
    #[expect(clippy::too_many_arguments)]
    fn write(
        &self,
        name: &str,
        data: &Bound<'_, PyAny>,
        compression: Option<&str>,
        level: Option<i32>,
        chunks: Option<Bound<'_, PyAny>>,
        shuffle: Option<bool>,
        checksum: bool,
        attrs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<()> {
        let codec = codec(compression, level)?;
        self.put(name, data, &How { codec, chunks, shuffle, checksum }, false)?;
        attrs.map_or(Ok(()), |attrs| self.set_attrs(name, attrs))
    }

    /// Adds rows at the end of a dataset. The first call makes it, and says how it is packed. An empty list has no type,
    /// so it adds nothing.
    #[pyo3(signature = (name, data, *, compression=None, level=None, chunks=None, shuffle=None, checksum=false))]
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
    ) -> PyResult<()> {
        let codec = codec(compression, level)?;
        self.put(name, data, &How { codec, chunks, shuffle, checksum }, true)
    }

    fn __setitem__(&self, name: &str, data: &Bound<'_, PyAny>) -> PyResult<()> {
        self.put(name, data, &How::default(), false)
    }

    /// Makes an empty group, unless there is one.
    #[pyo3(signature = (name, attrs=None))]
    fn group(&self, py: Python<'_>, name: &str, attrs: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        self.with(py, |writer| writer.group(name))?;
        attrs.map_or(Ok(()), |attrs| self.set_attrs(name, attrs))
    }

    /// Gives a dataset one more name. Both names lead to the same numbers, which are in the file once.
    fn link(&self, py: Python<'_>, name: &str, target: &str) -> PyResult<()> {
        self.with(py, |writer| writer.link(name, target))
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
}

impl How<'_> {
    fn packing(&self, shape: &[usize]) -> PyResult<Packing> {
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
        Ok(Packing { codec: self.codec, split, shuffle: self.shuffle, checksum: self.checksum })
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
        Some(name) => {
            let text = format!("there is no compression {name:?} for new files, only \"gzip\", \"zstd\" and \"lz4\"");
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

    fn put(&self, name: &str, data: &Bound<'_, PyAny>, how: &How<'_>, is_append: bool) -> PyResult<()> {
        let py = data.py();
        if let Ok(parts) = data.cast::<PyDict>() {
            if is_append {
                return Err(PyTypeError::new_err("append the parts of a dict one by one"));
            }
            self.with(py, |writer| writer.group(name))?;
            for (key, part) in parts {
                let Ok(key) = key.extract::<String>() else {
                    return Err(PyTypeError::new_err(format!("{key} is no name for a dataset")));
                };
                self.put(&format!("{name}/{key}"), &part, how, false)?;
            }
            return Ok(());
        }
        if is_append && data.cast::<PyList>().is_ok_and(|list| list.is_empty()) {
            return Ok(());
        }
        let value = Value::of(data)?;
        let packing = how.packing(value.shape())?;
        self.with(py, |writer| {
            value.with(|data, shape| match is_append {
                true => writer.append(name, data, shape, &packing),
                false => writer.write(name, data, shape, &packing),
            })
        })
    }
}

/// Something from Python, in a form that a file can have.
enum Value {
    /// The memory of a tensor.
    View(View),
    Numbers {
        dtype: DType,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    },
    Texts {
        shape: Vec<usize>,
        texts: Vec<String>,
    },
    Lists {
        shape: Vec<usize>,
        offsets: Vec<i64>,
        values: Box<Value>,
    },
    Nothing,
}

impl Value {
    fn of(object: &Bound<'_, PyAny>) -> PyResult<Self> {
        if object.is_none() {
            return Ok(Value::Nothing);
        }
        let is_plain = object.is_instance_of::<PyString>()
            || object.is_instance_of::<PyBytes>()
            || object.is_exact_instance_of::<PyBool>()
            || object.is_exact_instance_of::<PyInt>()
            || object.is_exact_instance_of::<PyFloat>()
            || object.is_exact_instance_of::<PyComplex>()
            || object.is_instance_of::<PyList>()
            || object.is_instance_of::<PyTuple>();
        if is_plain {
            return Self::of_plain(object);
        }
        if object.get_type().name()? == "Ragged" {
            let offsets = Self::of(&object.getattr("offsets")?)?;
            let shape = object.getattr("shape")?.extract()?;
            let values = Self::of(&object.getattr("values")?)?.into();
            return Ok(Value::Lists { shape, offsets: offsets.whole()?, values });
        }
        // Tensors of PyTorch that take part in gradients, or are on a GPU, cannot hand over their memory.
        let object = &if object.hasattr("detach")? {
            object.call_method0("detach")?.call_method0("cpu")?
        } else {
            object.clone()
        };
        let view = match View::of(object) {
            Ok(view) => view,
            // Arrays of texts have no memory that others understand.
            Err(error) => match object.getattr("dtype").and_then(|dtype| dtype.getattr("kind")?.extract::<String>()) {
                Ok(kind) if matches!(&kind[..], "U" | "S" | "O" | "T") => {
                    return Self::of_plain(&object.call_method0("tolist")?);
                }
                _ => return Err(error),
            },
        };
        if view.is_contiguous() && !view.is_swapped() {
            return Ok(Value::View(view));
        }
        let dtype = view.dtype();
        let mut bytes = vec![0; view.shape().iter().product::<usize>() * dtype.size()];
        view.copy_to(&mut bytes);
        if view.is_swapped() {
            swap(dtype.unit(), &mut bytes);
        }
        Ok(Value::Numbers { dtype, shape: view.shape().to_vec(), bytes })
    }

    /// Numbers and texts of Python, and lists of them.
    fn of_plain(object: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (mut shape, mut leaves) = (vec![], vec![]);
        flatten(object, 0, &mut shape, &mut leaves)?;
        let py = object.py();
        let numbers =
            |dtype: DType, bytes: Vec<Vec<u8>>| Value::Numbers { dtype, shape: shape.clone(), bytes: bytes.concat() };
        let all = |is: fn(&Bound<'_, PyAny>) -> bool| leaves.iter().all(is);
        if !leaves.is_empty() && all(|leaf| leaf.is_instance_of::<PyString>() || leaf.is_instance_of::<PyBytes>()) {
            let text = |leaf: &Bound<'_, PyAny>| match leaf.cast::<PyBytes>() {
                Ok(bytes) => match std::str::from_utf8(bytes.as_bytes()) {
                    Ok(text) => Ok(text.to_owned()),
                    Err(_) => Err(PyValueError::new_err("these bytes are no text in UTF-8")),
                },
                Err(_) => leaf.extract(),
            };
            return Ok(Value::Texts { texts: leaves.iter().map(text).collect::<PyResult<_>>()?, shape });
        }
        if !leaves.is_empty() && all(|leaf| leaf.is_instance_of::<PyBool>()) {
            let bytes = leaves.iter().map(|leaf| Ok(vec![leaf.is_truthy()?.into()]));
            return Ok(numbers(DType::Bool, bytes.collect::<PyResult<_>>()?));
        }
        if !leaves.is_empty() && all(|leaf| leaf.is_instance_of::<PyInt>() && !leaf.is_instance_of::<PyBool>()) {
            let small = leaves.iter().map(|leaf| Ok(leaf.extract::<i64>()?.to_le_bytes().to_vec()));
            return match small.collect::<PyResult<_>>() {
                Ok(bytes) => Ok(numbers(DType::Int64, bytes)),
                // From 2^63 on, there is still a type for them if none is negative.
                Err(error) if error.is_instance_of::<pyo3::exceptions::PyOverflowError>(py) => {
                    let large = leaves.iter().map(|leaf| Ok(leaf.extract::<u64>()?.to_le_bytes().to_vec()));
                    Ok(numbers(DType::UInt64, large.collect::<PyResult<_>>()?))
                }
                Err(error) => Err(error),
            };
        }
        if all(|leaf| {
            (leaf.is_instance_of::<PyInt>() || leaf.is_instance_of::<PyFloat>()) && !leaf.is_instance_of::<PyBool>()
        }) {
            let bytes = leaves.iter().map(|leaf| Ok(leaf.extract::<f64>()?.to_le_bytes().to_vec()));
            return Ok(numbers(DType::Float64, bytes.collect::<PyResult<_>>()?));
        }
        if all(|leaf| leaf.is_instance_of::<PyComplex>()) {
            let bytes = leaves.iter().map(|leaf| {
                let number = leaf.cast::<PyComplex>()?;
                Ok([number.real().to_le_bytes(), number.imag().to_le_bytes()].concat())
            });
            return Ok(numbers(DType::Complex128, bytes.collect::<PyResult<_>>()?));
        }
        let kind =
            leaves.iter().map(|leaf| leaf.get_type().name()?.extract::<String>()).collect::<PyResult<Vec<_>>>()?;
        let kinds: std::collections::BTreeSet<_> = kind.into_iter().collect();
        let kinds = kinds.into_iter().collect::<Vec<_>>().join(" and ");
        Err(PyTypeError::new_err(format!("HDF5 has no place for a list of {kinds}. Tensors go into one with stack")))
    }

    fn shape(&self) -> &[usize] {
        match self {
            Value::View(view) => view.shape(),
            Value::Numbers { shape, .. } | Value::Texts { shape, .. } | Value::Lists { shape, .. } => shape,
            Value::Nothing => &[],
        }
    }

    /// The bytes of numbers, if it has some.
    fn numbers(&self) -> Option<(DType, &[u8])> {
        match self {
            Value::View(view) => Some((view.dtype(), view.bytes().ok()?)),
            Value::Numbers { dtype, bytes, .. } => Some((*dtype, bytes)),
            _ => None,
        }
    }

    /// Offsets, which JAX has with 32 bits.
    fn whole(&self) -> PyResult<Vec<i64>> {
        match self.numbers() {
            Some((DType::Int64, bytes)) => {
                Ok(bytes.as_chunks().0.iter().map(|number| i64::from_le_bytes(*number)).collect())
            }
            Some((DType::Int32, bytes)) => {
                Ok(bytes.as_chunks().0.iter().map(|number| i32::from_le_bytes(*number).into()).collect())
            }
            _ => Err(PyTypeError::new_err("the offsets of lists have to be int64 or int32")),
        }
    }

    fn with<T>(&self, work: impl FnOnce(Data<'_>, &[usize]) -> crate::Result<T>) -> crate::Result<T> {
        if let Some((dtype, bytes)) = self.numbers() {
            return work(Data::Numbers(dtype, bytes), self.shape());
        }
        match self {
            Value::Texts { shape, texts } => {
                let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
                work(Data::Texts(&texts), shape)
            }
            Value::Lists { shape, offsets, values } => match values.numbers() {
                Some((dtype, bytes)) => work(Data::Lists { offsets, dtype, bytes }, shape),
                None => argument("lists of any length can only have numbers in them"),
            },
            _ => work(Data::Nothing, &[]),
        }
    }
}

/// Collects what is in lists of lists, which all have the same length on each level.
fn flatten<'py>(
    object: &Bound<'py, PyAny>,
    level: usize,
    shape: &mut Vec<usize>,
    leaves: &mut Vec<Bound<'py, PyAny>>,
) -> PyResult<()> {
    let uneven = || PyValueError::new_err("these lists have different lengths. Ragged can hold them");
    let is_list = object.is_instance_of::<PyList>() || object.is_instance_of::<PyTuple>();
    if !is_list {
        if level < shape.len() {
            return Err(uneven());
        }
        // Numbers of NumPy, and tensors with one number.
        let is_number = object.hasattr("item")? && object.getattr("shape")?.len()? == 0;
        leaves.push(if is_number { object.call_method0("item")? } else { object.clone() });
        return Ok(());
    }
    let length = object.len()?;
    match shape.get(level) {
        Some(&known) if known != length => return Err(uneven()),
        Some(_) => {}
        None if level > 32 || !leaves.is_empty() => return Err(uneven()),
        None => shape.push(length),
    }
    object.try_iter()?.try_for_each(|part| flatten(&part?, level + 1, shape, leaves))
}
