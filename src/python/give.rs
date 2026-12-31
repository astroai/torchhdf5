//! What was read, as objects of Python.

use bolide_base::python::Library;
use bolide_base::{Array, DType, Element};
use pyo3::exceptions::{PyMemoryError, PyTypeError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBytes, PyDict, PyList, PySlice, PyString};

use super::Reference;
use super::goal::Delivery;
use crate::error::has_room_for;
use crate::values::{Part, Pointer, Values};

/// Below this, asking costs more than a second thread is worth.
const LARGE: usize = 256 << 10;

/// Whether this process is one of several that load data for PyTorch. Each of them has a processor to itself at best.
pub fn is_worker(py: Python<'_>, bytes: usize) -> bool {
    static ASK: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    if bytes < LARGE {
        return false;
    }
    let find = || {
        let modules = py.import("sys")?.getattr("modules")?;
        PyResult::Ok(modules.get_item("torch.utils.data")?.getattr("get_worker_info")?.unbind())
    };
    let ask = ASK.get_or_try_init(py, find);
    ask.and_then(|ask| Ok(!ask.bind(py).call0()?.is_none())).unwrap_or(false)
}

/// The name of a type, from the type itself: of PyTorch, of NumPy or of JAX, or the name.
pub fn dtype_of(object: &Bound<'_, PyAny>) -> PyResult<DType> {
    let name = if let Ok(name) = object.extract::<String>() {
        name
    } else if let Ok(name) = object.getattr("name").and_then(|name| name.extract::<String>()) {
        name
    } else if let Ok(name) = object.getattr("dtype").and_then(|dtype| dtype.getattr("name")?.extract::<String>()) {
        name
    } else if let Ok(name) = object.getattr("__name__").and_then(|name| name.extract::<String>()) {
        name
    } else {
        object.str()?.extract()?
    };
    let name = match name.rsplit('.').next().unwrap_or_default() {
        "float" => "float64",
        "int" => "int64",
        "complex" => "complex128",
        "half" => "float16",
        // The short names of NumPy. The numbers in memory are always in the order of the machine.
        name => match name.trim_start_matches(['<', '=', '|']) {
            "?" | "b1" => "bool",
            "i1" => "int8",
            "u1" => "uint8",
            "i2" => "int16",
            "u2" => "uint16",
            "i4" => "int32",
            "u4" => "uint32",
            "i8" => "int64",
            "u8" => "uint64",
            "e" | "f2" => "float16",
            "f" | "f4" => "float32",
            "d" | "f8" => "float64",
            "c8" => "complex64",
            "c16" => "complex128",
            name => name,
        },
    };
    DType::named(name).ok_or_else(|| PyTypeError::new_err(format!("there is no type of numbers {name:?}")))
}

/// A type as a library has it.
pub fn dtype<'py>(py: Python<'py>, dtype: DType, library: Library) -> PyResult<Bound<'py, PyAny>> {
    match library {
        Library::Nobody => Ok(PyString::new(py, dtype.name()).into_any()),
        Library::PyTorch => py.import("torch")?.getattr(dtype.name()),
        Library::Jax => py.import("jax.numpy")?.getattr("dtype")?.call1((dtype.name(),)),
        Library::NumPy => py.import("numpy")?.getattr("dtype")?.call1((dtype.name(),)),
    }
}

/// Puts things into dicts by the names of the parts that they belong to. What has no name stands for itself.
pub fn nest<'py>(
    py: Python<'py>,
    things: impl Iterator<Item = PyResult<(Vec<String>, Bound<'py, PyAny>)>>,
) -> PyResult<Bound<'py, PyAny>> {
    let whole = PyDict::new(py);
    for thing in things {
        let (names, thing) = thing?;
        let Some((last, path)) = names.split_last() else { return Ok(thing) };
        let mut place = whole.clone();
        for name in path {
            place = match place.get_item(name)? {
                Some(known) => known.cast_into()?,
                None => {
                    let new = PyDict::new(py);
                    place.set_item(name, &new)?;
                    new
                }
            };
        }
        place.set_item(last, thing)?;
    }
    Ok(whole.into_any())
}

/// Tensors of a library, lists of texts, and so on. If `is_one`, a list stands for itself, not for one of many.
pub fn give<'py>(
    to: &mut Delivery<'py>,
    parts: Vec<Part>,
    is_one: bool,
    refer: &dyn Fn(Pointer) -> Reference,
) -> PyResult<Bound<'py, PyAny>> {
    let py = to.py;
    let one = |part: Part| {
        let thing = match part.values {
            Values::Numbers(array) => to.give(array)?,
            Values::Texts(texts) => shaped(py, texts.iter().map(|bytes| text(py, bytes)), &part.shape)?,
            Values::References(references) => {
                shaped(py, references.into_iter().map(|pointer| reference(py, pointer, refer)), &part.shape)?
            }
            Values::Lists { offsets, values } => {
                let values = give(to, values, false, refer)?;
                if is_one && part.shape.is_empty() { values } else { ragged(to, values, &offsets, part.shape)? }
            }
        };
        Ok((part.names, thing))
    };
    nest(py, parts.into_iter().map(one))
}

/// Lists that lie next to each other in `values`.
pub fn ragged<'py>(
    to: &mut Delivery<'py>,
    values: Bound<'py, PyAny>,
    offsets: &[i64],
    shape: Vec<usize>,
) -> PyResult<Bound<'py, PyAny>> {
    // JAX would make 32 bits of 64 anyway, and complain about it.
    let small: Option<Vec<i32>> = offsets.iter().map(|&offset| i32::try_from(offset).ok()).collect();
    let offsets = match small {
        Some(small) if to.library == Library::Jax => Array::of(&small, &[small.len()])?,
        _ => Array::of(offsets, &[offsets.len()])?,
    };
    let offsets = to.give(offsets)?;
    to.py.import("torchhdf5._ragged")?.getattr("Ragged")?.call1((values, offsets, shape))
}

/// The same as plain values of Python: numbers, texts, and lists of them. None stands for nothing.
pub fn plain<'py>(
    py: Python<'py>,
    parts: Vec<Part>,
    refer: &dyn Fn(Pointer) -> Reference,
) -> PyResult<Bound<'py, PyAny>> {
    if parts.is_empty() {
        return Ok(py.None().into_bound(py));
    }
    let one = |part: Part| {
        let thing = match part.values {
            Values::Numbers(array) => numbers(py, &array)?,
            Values::Texts(texts) => shaped(py, texts.iter().map(|bytes| text(py, bytes)), &part.shape)?,
            Values::References(references) => {
                shaped(py, references.into_iter().map(|pointer| reference(py, pointer, refer)), &part.shape)?
            }
            Values::Lists { offsets, values } => {
                let values = plain(py, values, refer)?;
                let lists = offsets.windows(2).map(|ends| cut(&values, ends[0] as isize, ends[1] as isize));
                shaped(py, lists, &part.shape)?
            }
        };
        Ok((part.names, thing))
    };
    nest(py, parts.into_iter().map(one))
}

/// Some elements of a list, or of the lists for the parts of the elements.
fn cut<'py>(values: &Bound<'py, PyAny>, start: isize, end: isize) -> PyResult<Bound<'py, PyAny>> {
    let py = values.py();
    let Ok(parts) = values.cast::<PyDict>() else { return values.get_item(PySlice::new(py, start, end, 1)) };
    let new = PyDict::new(py);
    for (name, values) in parts {
        new.set_item(name, cut(&values, start, end)?)?;
    }
    Ok(new.into_any())
}

fn reference<'py>(
    py: Python<'py>,
    pointer: Option<Pointer>,
    refer: &dyn Fn(Pointer) -> Reference,
) -> PyResult<Bound<'py, PyAny>> {
    match pointer {
        Some(pointer) => Ok(Bound::new(py, refer(pointer))?.into_any()),
        None => Ok(py.None().into_bound(py)),
    }
}

/// Bytes that are not UTF-8 stay in the text as Python does it, so that nothing is lost.
fn text<'py>(py: Python<'py>, bytes: &[u8]) -> PyResult<Bound<'py, PyAny>> {
    match std::str::from_utf8(bytes) {
        Ok(text) => Ok(PyString::new(py, text).into_any()),
        Err(_) => PyBytes::new(py, bytes).call_method1("decode", ("utf-8", "surrogateescape")),
    }
}

/// Lists inside of lists, or the thing itself if there are no axes.
fn shaped<'py>(
    py: Python<'py>,
    mut things: impl Iterator<Item = PyResult<Bound<'py, PyAny>>>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    fn build<'py>(
        py: Python<'py>,
        things: &mut dyn Iterator<Item = PyResult<Bound<'py, PyAny>>>,
        shape: &[usize],
    ) -> PyResult<Bound<'py, PyAny>> {
        let Some((&length, inner)) = shape.split_first() else {
            return things.next().unwrap_or_else(|| Ok(py.None().into_bound(py)));
        };
        let things = (0..length).map(|_| build(py, things, inner)).collect::<PyResult<Vec<_>>>()?;
        Ok(PyList::new(py, things)?.into_any())
    }
    // Python has no error for a list or text that finds no memory, but stops the program. A damaged file can ask for that.
    let count = shape.iter().fold(1, |all: usize, axis| all.saturating_mul(*axis));
    if count > 1 << 20 && !has_room_for::<[usize; 8]>(count) {
        return Err(PyMemoryError::new_err(format!("there is no room for a list of {count} things")));
    }
    build(py, &mut things, shape)
}

fn numbers<'py>(py: Python<'py>, array: &Array) -> PyResult<Bound<'py, PyAny>> {
    fn list<'py, T: Element, N: IntoPyObject<'py>>(
        py: Python<'py>,
        array: &Array,
        value: impl Fn(T) -> N,
    ) -> PyResult<Bound<'py, PyAny>> {
        let things = array.numbers::<T>().iter().map(|&number| value(number).into_bound_py_any(py));
        shaped(py, things, array.shape())
    }
    use pyo3::IntoPyObjectExt;
    match array.dtype() {
        DType::Bool => shaped(py, array.bytes().iter().map(|&byte| (byte != 0).into_bound_py_any(py)), array.shape()),
        DType::UInt8 => list(py, array, |number: u8| number),
        DType::Int8 => list(py, array, |number: i8| number),
        DType::UInt16 => list(py, array, |number: u16| number),
        DType::Int16 => list(py, array, |number: i16| number),
        DType::UInt32 => list(py, array, |number: u32| number),
        DType::Int32 => list(py, array, |number: i32| number),
        DType::UInt64 => list(py, array, |number: u64| number),
        DType::Int64 => list(py, array, |number: i64| number),
        DType::Float32 => list(py, array, |number: f32| number),
        DType::Float64 => list(py, array, |number: f64| number),
        DType::Float16 | DType::BFloat16 => {
            let wide = crate::convert::widen_all(array)?;
            shaped(py, wide.into_iter().map(|number| number.into_bound_py_any(py)), array.shape())
        }
        DType::Complex64 => list(py, array, |[real, imaginary]: [f32; 2]| {
            pyo3::types::PyComplex::from_doubles(py, real.into(), imaginary.into())
        }),
        DType::Complex128 => {
            list(py, array, |[real, imaginary]: [f64; 2]| pyo3::types::PyComplex::from_doubles(py, real, imaginary))
        }
    }
}
