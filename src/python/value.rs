//! Things from Python, in a form that a file can have.

use std::sync::Arc;

use bolide_base::DType;
use bolide_base::python::View;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyBytes, PyComplex, PyDict, PyFloat, PyInt, PyList, PyMapping, PyString, PyTuple, PyType};

use super::attributes::Reference;
use super::dataset::PyDataset;
use super::datatype::PyDatatype;
use super::give::dtype_of;
use super::raw::{PyRaw, kind_of_message};
use crate::convert::swap;
use crate::{Data, Field, File, Type};

/// What a type means for a file. It is one of PyTorch, of JAX or of NumPy, with parts or without, or its name. `str` is text of
/// any length, `"S8"` is text in 8 bytes, `list[torch.uint8]` are lists of any length, and pairs of names and types are a table.
/// The types that h5py makes for lists, for text and for numbers with names are known as well. A dataset stands for the type
/// that it has, and so does a type with a name in a file.
pub fn kind_of(dtype: &Bound<'_, PyAny>) -> PyResult<Type> {
    let py = dtype.py();
    if dtype.is(py.get_type::<PyString>()) {
        return Ok(Type::LongText);
    }
    if dtype.is(py.get_type::<Reference>()) {
        return Ok(Type::Reference);
    }
    if let Ok(dataset) = dtype.cast::<PyDataset>() {
        return Ok(dataset.get().now().kind()?);
    }
    if let Ok(named) = dtype.cast::<PyDatatype>() {
        let named = &named.get().named;
        return Ok(Type::Named(named.clone(), kind_of_message(&named.message)?.size()));
    }
    if let Ok(message) = dtype.cast::<PyBytes>() {
        return kind_of_message(message.as_bytes());
    }
    if let Ok(name) = dtype.extract::<String>() {
        let name = name.trim_start_matches('|');
        if let Some(Ok(size @ 1..)) = name.strip_prefix('S').map(str::parse) {
            return Ok(Type::Text(size));
        }
        // The last two are what a dataset of ours says.
        match name {
            "str" | "text" => return Ok(Type::LongText),
            "reference" => return Ok(Type::Reference),
            _ => {}
        }
        if name.starts_with('>') {
            return kind_of(&py.import("numpy")?.call_method1("dtype", (name,))?);
        }
        return Ok(Type::Number(dtype_of(dtype)?));
    }
    if let Ok(parts) = dtype.cast::<PyDict>() {
        return table(parts.iter().map(|(name, kind)| Ok((name.extract()?, vec![], kind))));
    }
    if let Ok(parts) = dtype.cast::<PyList>() {
        return table(parts.iter().map(|part| {
            let shape = if part.len()? > 2 { part.get_item(2)? } else { PyTuple::empty(py).into_any() };
            let shape = shape.extract::<usize>().map(|length| vec![length]).or_else(|_| shape.extract())?;
            Ok((part.get_item(0)?.extract()?, shape, part.get_item(1)?))
        }));
    }
    if !dtype.is_instance_of::<PyType>()
        && let Ok(origin) = dtype.getattr("__origin__")
        && origin.is(py.get_type::<PyList>())
    {
        return Ok(Type::List(kind_of(&dtype.getattr("__args__")?.get_item(0)?)?.into()));
    }
    let known = |name: &str| match dtype.getattr("metadata") {
        Ok(metadata) if !metadata.is_none() => metadata.call_method1("get", (name,)),
        _ => Ok(py.None().into_bound(py)),
    };
    let lists = known("vlen")?;
    if !lists.is_none() {
        let is_text = lists.is(py.get_type::<PyString>()) || lists.is(py.get_type::<PyBytes>());
        return if is_text { Ok(Type::LongText) } else { Ok(Type::List(kind_of(&lists)?.into())) };
    }
    let labels = known("enum")?;
    if !labels.is_none() {
        let labels = labels.cast::<PyMapping>()?.items()?.extract()?;
        return Ok(Type::Labels(dtype_of(dtype)?, labels));
    }
    let reference = known("ref")?;
    if !reference.is_none() {
        let name = reference.getattr("__name__")?.extract::<String>()?;
        if name == "Reference" {
            return Ok(Type::Reference);
        }
        return Err(PyTypeError::new_err(format!("{name} cannot be written")));
    }
    if let Ok(names) = dtype.getattr("names")
        && !names.is_none()
    {
        let fields = dtype.getattr("fields")?;
        return table(names.try_iter()?.map(|name| {
            let name = name?;
            let part = fields.get_item(&name)?.get_item(0)?;
            Ok((name.extract()?, part.getattr("shape")?.extract()?, part.getattr("base")?))
        }));
    }
    match dtype.getattr("kind").and_then(|kind| kind.extract::<String>()).as_deref() {
        Ok("S") => Ok(Type::Text(dtype.getattr("itemsize")?.extract::<u32>()?.max(1))),
        Ok("U" | "T") => Ok(Type::LongText),
        Ok("O") => {
            Err(PyTypeError::new_err("the type of any object says nothing to a file. str is text of any length"))
        }
        // Somebody wants the large end of each number first.
        Ok("i" | "u" | "f") if dtype.getattr("byteorder")?.extract::<String>()? == ">" => {
            let kind = Type::Number(dtype_of(&dtype.call_method1("newbyteorder", ("=",))?)?);
            let mut message = kind.message();
            message[1] |= 1;
            Ok(Type::Known(message, kind.size()))
        }
        _ => Ok(Type::Number(dtype_of(dtype)?)),
    }
}

/// `parts` has the name, the axes and the type of each.
fn table<'py>(parts: impl Iterator<Item = PyResult<(String, Vec<usize>, Bound<'py, PyAny>)>>) -> PyResult<Type> {
    let part = |part: PyResult<(String, Vec<usize>, Bound<'py, PyAny>)>| {
        let (name, shape, kind) = part?;
        Ok((name, shape, kind_of(&kind)?))
    };
    match parts.map(part).collect::<PyResult<Vec<_>>>()? {
        parts if parts.is_empty() => Err(PyTypeError::new_err("a table needs a column")),
        parts => Ok(Type::Table(parts)),
    }
}

/// Whether this is a tensor or a parameter of PyTorch, and not of a class that somebody derived from them. PyTorch is not
/// loaded for this question.
///
/// Models have thousands of them, and everything else that data can be takes longer to rule out than it takes to write
/// a small tensor.
fn is_tensor(object: &Bound<'_, PyAny>) -> bool {
    static MODULES: PyOnceLock<Py<PyDict>> = PyOnceLock::new();
    static TYPES: PyOnceLock<[Py<PyAny>; 2]> = PyOnceLock::new();
    let py = object.py();
    let find = || {
        let modules = || PyResult::Ok(py.import("sys")?.getattr("modules")?.cast_into::<PyDict>()?.unbind());
        let modules = MODULES.get_or_try_init(py, modules)?.bind(py);
        let Some(torch) = modules.get_item(intern!(py, "torch"))? else { return Ok(None) };
        PyResult::Ok(Some([torch.getattr("Tensor")?.unbind(), torch.getattr("nn")?.getattr("Parameter")?.unbind()]))
    };
    // While PyTorch is not there, or not all of it, this is asked again.
    let types = match TYPES.get(py) {
        Some(types) => types,
        None => match find() {
            Ok(Some(types)) => TYPES.get_or_init(py, || types),
            _ => return false,
        },
    };
    types.iter().any(|kind| object.get_type().is(kind))
}

/// Whether this is a number, a text, a reference or a list of Python.
fn is_plain(object: &Bound<'_, PyAny>) -> bool {
    object.is_exact_instance_of::<PyInt>()
        || object.is_exact_instance_of::<PyFloat>()
        || object.is_exact_instance_of::<PyBool>()
        || object.is_exact_instance_of::<PyComplex>()
        || object.is_instance_of::<PyString>()
        || object.is_instance_of::<PyBytes>()
        || object.is_instance_of::<PyList>()
        || object.is_instance_of::<PyTuple>()
        || object.is_instance_of::<Reference>()
}

/// What `dtype` of an object has with this name, if both are there.
fn of_dtype<'py>(object: &Bound<'py, PyAny>, name: &Bound<'py, PyString>) -> Option<Bound<'py, PyAny>> {
    object.getattr_opt(intern!(object.py(), "dtype")).ok()??.getattr_opt(name).ok()?
}

/// The type of an array of NumPy whose numbers have names, or that has lists or references in it, as h5py makes them.
pub fn known_kind(object: &Bound<'_, PyAny>) -> PyResult<Option<Type>> {
    let py = object.py();
    if is_tensor(object) || is_plain(object) {
        return Ok(None);
    }
    let has_more = |notes: Bound<'_, PyAny>| !notes.is_none() && notes.is_instance_of::<PyMapping>();
    if of_dtype(object, intern!(py, "metadata")).is_some_and(has_more) || object.get_type().name()? == "Empty" {
        return kind_of(&object.getattr(intern!(py, "dtype"))?).map(Some);
    }
    Ok(None)
}

/// Something from Python, in a form that a file can have.
pub enum Value {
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
    /// A part for each name, with the axes that it has in an element.
    Table {
        shape: Vec<usize>,
        parts: Vec<(String, Vec<usize>, Value)>,
    },
    /// The places of objects in a file. None leads nowhere.
    References {
        shape: Vec<usize>,
        places: Vec<Option<u64>>,
        file: Arc<File>,
    },
    /// The bytes of elements, each with so many of them.
    Raw {
        shape: Vec<usize>,
        size: usize,
        bytes: View,
    },
    Nothing,
}

impl Value {
    pub fn of(object: &Bound<'_, PyAny>) -> PyResult<Self> {
        if is_tensor(object) {
            let py = object.py();
            // Then it can hand over its memory, and these two methods would make new tensors of the same memory.
            let is_true = |name| object.getattr_opt(name)?.map_or(Ok(false), |answer| answer.is_truthy());
            if is_true(intern!(py, "is_cpu"))? && !is_true(intern!(py, "requires_grad"))? {
                return Ok(Self::of_view(View::of(object)?));
            }
            return Ok(Self::of_view(View::of(&object.call_method0("detach")?.call_method0("cpu")?)?));
        }
        if is_plain(object) {
            return Self::of_plain(object);
        }
        if let Ok(raw) = object.cast::<PyRaw>() {
            let PyRaw { data, size, shape } = raw.get();
            return Ok(Value::Raw { shape: shape.clone(), size: *size, bytes: View::of(data.bind(object.py()))? });
        }
        let class = object.get_type().name()?;
        if object.is_none() || class == "Empty" {
            return Ok(Value::Nothing);
        }
        if let Ok(dataset) = object.cast::<PyDataset>() {
            let everything = PyTuple::empty(object.py());
            return Self::of(PyDataset::read(dataset, Some(everything.as_any()), None, None, None)?.bind(object.py()));
        }
        if let Ok(parts) = object.cast::<PyDict>() {
            let parts = parts.iter().map(|(name, part)| Ok((name.extract()?, Self::of(&part)?)));
            let parts = parts.collect::<PyResult<Vec<(String, Value)>>>()?;
            // The rows are what all parts have. An element of a single row has numbers without axes.
            let rows = if parts.iter().any(|(_, part)| part.shape().is_empty()) { 0 } else { 1 };
            let Some(shape) = parts.first().map(|(_, part)| part.shape()[..rows].to_vec()) else {
                return Err(PyValueError::new_err("a table needs a column"));
            };
            return Self::table(shape, parts);
        }
        let names = of_dtype(object, intern!(object.py(), "names"));
        if let Some(names) = names.as_ref().filter(|names| !names.is_none()) {
            let part = |name: PyResult<Bound<'_, PyAny>>| {
                let name = name?;
                Ok((name.extract()?, Self::of(&object.get_item(name)?)?))
            };
            let parts = names.try_iter()?.map(part).collect::<PyResult<_>>()?;
            return Self::table(object.getattr("shape")?.extract()?, parts);
        }
        if class == "Ragged" {
            let offsets = Self::of(&object.getattr("offsets")?)?;
            let shape = object.getattr("shape")?.extract()?;
            let values = Self::of(&object.getattr("values")?)?.into();
            return Ok(Value::Lists { shape, offsets: offsets.whole()?, values });
        }
        // Tensors of PyTorch that take part in gradients, or are on a GPU, cannot hand over their memory. An array of NumPy
        // or JAX is known by its dtype, where numbers can have names.
        let object = &if names.is_none() && object.hasattr("detach")? {
            object.call_method0("detach")?.call_method0("cpu")?
        } else {
            object.clone()
        };
        let view = match View::of(object) {
            Ok(view) => view,
            // Arrays of texts have no memory that others understand.
            Err(error) => match object.getattr("dtype").and_then(|dtype| dtype.getattr("kind")?.extract::<String>()) {
                Ok(kind) if matches!(&kind[..], "U" | "S" | "O" | "T") => {
                    let shape: Vec<usize> = object.getattr("shape")?.extract()?;
                    if shape.contains(&0) {
                        return Ok(Value::Texts { shape, texts: vec![] });
                    }
                    return Self::of_plain(&object.call_method0("tolist")?);
                }
                _ => return Err(error),
            },
        };
        Ok(Self::of_view(view))
    }

    /// The numbers one after the other, and with the lowest byte first. They are copied only if they are not so yet.
    fn of_view(view: View) -> Self {
        if view.is_contiguous() && !view.is_swapped() {
            return Value::View(view);
        }
        let dtype = view.dtype();
        let mut bytes = vec![0; view.shape().iter().product::<usize>() * dtype.size()];
        view.copy_to(&mut bytes);
        if view.is_swapped() {
            swap(dtype.unit(), &mut bytes);
        }
        Value::Numbers { dtype, shape: view.shape().to_vec(), bytes }
    }

    /// The same for a dataset that has a type already, which says what a list of lists is.
    pub fn like(object: &Bound<'_, PyAny>, kind: &Type) -> PyResult<Self> {
        if !matches!(kind, Type::List(_))
            || object.is_none()
            || object.is_instance_of::<PyRaw>()
            || object.get_type().name()? == "Ragged"
        {
            return Self::of(object);
        }
        if let Some(lists) = Self::lists_of_references(object)? {
            return Ok(lists);
        }
        let of = object.py().import("torchhdf5")?.getattr("Ragged")?.getattr("of")?;
        if !object.hasattr("dtype")? {
            return Self::of(&of.call1((object,))?);
        }
        let shape: Vec<usize> = object.getattr("shape")?.extract()?;
        let mut value = Self::of(&of.call1((object.call_method1("reshape", (-1,))?.call_method0("tolist")?,))?)?;
        if let Value::Lists { shape: known, .. } = &mut value {
            *known = shape;
        }
        Ok(value)
    }

    /// Lists of references, if there is one in them. None is a list without any.
    fn lists_of_references(object: &Bound<'_, PyAny>) -> PyResult<Option<Self>> {
        let object = if object.hasattr("tolist")? { object.call_method0("tolist")? } else { object.clone() };
        let Ok(rows) = object.cast::<PyList>() else { return Ok(None) };
        let (mut leaves, mut offsets) = (vec![], vec![0]);
        for row in rows {
            if row.is_instance_of::<PyList>() || row.is_instance_of::<PyTuple>() {
                leaves.extend(row.try_iter()?.collect::<PyResult<Vec<_>>>()?);
            } else if !row.is_none() {
                return Ok(None);
            }
            offsets.push(leaves.len() as i64);
        }
        let lists = |values: Value| Value::Lists { shape: vec![rows.len()], offsets, values: values.into() };
        Ok(Self::references(vec![leaves.len()], &leaves)?.map(lists))
    }

    /// The same for places of objects, if all of these are references or None.
    fn references(shape: Vec<usize>, leaves: &[Bound<'_, PyAny>]) -> PyResult<Option<Self>> {
        let Some(first) = leaves.iter().find_map(|leaf| leaf.cast::<Reference>().ok()) else { return Ok(None) };
        let file = first.get().file.clone();
        let place = |leaf: &Bound<'_, PyAny>| {
            if leaf.is_none() {
                return Ok(None);
            }
            let Ok(reference) = leaf.cast::<Reference>() else {
                return Err(PyTypeError::new_err("a list with references can only have others, and None"));
            };
            let reference = reference.get();
            if !Arc::ptr_eq(&reference.file, &file) {
                return Err(PyValueError::new_err("these references are from different files"));
            }
            if reference.pointer.region.is_some() {
                return Err(PyValueError::new_err("a reference to a part of a dataset cannot be written"));
            }
            Ok(Some(reference.pointer.address))
        };
        let places = leaves.iter().map(place).collect::<PyResult<_>>()?;
        Ok(Some(Value::References { shape, places, file }))
    }

    /// References only mean something in the file from which they are.
    pub fn check_home(&self, home: Option<&Arc<File>>) -> PyResult<()> {
        match self {
            Value::References { file, .. } if home.is_none_or(|home| !Arc::ptr_eq(home, file)) => {
                Err(PyValueError::new_err("this reference leads to something in another file"))
            }
            Value::Lists { values, .. } => values.check_home(home),
            Value::Table { parts, .. } => parts.iter().try_for_each(|(_, _, part)| part.check_home(home)),
            _ => Ok(()),
        }
    }

    /// Parts that all have these axes in front of their own.
    fn table(shape: Vec<usize>, parts: Vec<(String, Value)>) -> PyResult<Self> {
        let part = |(name, part): (String, Value)| match part.shape().strip_prefix(&shape[..]) {
            Some(own) => Ok((name, own.to_vec(), part)),
            None => {
                let text = format!("the column {name} has the shape {:?}, and the table has {shape:?}", part.shape());
                Err(PyValueError::new_err(text))
            }
        };
        let parts = parts.into_iter().map(part).collect::<PyResult<_>>()?;
        Ok(Value::Table { shape, parts })
    }

    /// Numbers and texts of Python, and lists of them.
    fn of_plain(object: &Bound<'_, PyAny>) -> PyResult<Self> {
        let (mut shape, mut leaves) = (vec![], vec![]);
        flatten(object, 0, &mut shape, &mut leaves)?;
        let py = object.py();
        /// The bytes of all numbers, one after the other.
        fn bytes<'py, T, const N: usize>(
            leaves: &[Bound<'py, PyAny>],
            of: impl Fn(&Bound<'py, PyAny>) -> PyResult<[T; N]>,
        ) -> PyResult<Vec<T>> {
            Ok(leaves.iter().map(of).collect::<PyResult<Vec<_>>>()?.into_flattened())
        }
        let numbers = |dtype: DType, bytes: Vec<u8>| Value::Numbers { dtype, shape: shape.clone(), bytes };
        let all = |is: fn(&Bound<'_, PyAny>) -> bool| leaves.iter().all(is);
        if !leaves.is_empty() && all(|leaf| leaf.is_instance_of::<PyString>() || leaf.is_instance_of::<PyBytes>()) {
            let text = |leaf: &Bound<'_, PyAny>| match leaf.cast::<PyBytes>() {
                Ok(bytes) => match std::str::from_utf8(bytes.as_bytes()) {
                    Ok(text) => Ok(text.to_owned()),
                    Err(_) => {
                        let text = "these bytes are no text. torchhdf5.Ragged.of has room for lists of bytes";
                        Err(PyValueError::new_err(text))
                    }
                },
                Err(_) => leaf.extract(),
            };
            return Ok(Value::Texts { texts: leaves.iter().map(text).collect::<PyResult<_>>()?, shape });
        }
        if !leaves.is_empty() && all(|leaf| leaf.is_instance_of::<PyBool>()) {
            return Ok(numbers(DType::Bool, bytes(&leaves, |leaf| Ok([leaf.is_truthy()?.into()]))?));
        }
        if !leaves.is_empty() && all(|leaf| leaf.is_instance_of::<PyInt>() && !leaf.is_instance_of::<PyBool>()) {
            return match bytes(&leaves, |leaf| Ok(leaf.extract::<i64>()?.to_le_bytes())) {
                Ok(bytes) => Ok(numbers(DType::Int64, bytes)),
                // From 2^63 on, there is still a type for them if none is negative.
                Err(error) if error.is_instance_of::<pyo3::exceptions::PyOverflowError>(py) => {
                    Ok(numbers(DType::UInt64, bytes(&leaves, |leaf| Ok(leaf.extract::<u64>()?.to_le_bytes()))?))
                }
                Err(error) => Err(error),
            };
        }
        if all(|leaf| {
            (leaf.is_instance_of::<PyInt>() || leaf.is_instance_of::<PyFloat>()) && !leaf.is_instance_of::<PyBool>()
        }) {
            return Ok(numbers(DType::Float64, bytes(&leaves, |leaf| Ok(leaf.extract::<f64>()?.to_le_bytes()))?));
        }
        if all(|leaf| leaf.is_instance_of::<PyComplex>()) {
            let parts = bytes(&leaves, |leaf| {
                let number = leaf.cast::<PyComplex>()?;
                Ok([number.real().to_le_bytes(), number.imag().to_le_bytes()])
            });
            return Ok(numbers(DType::Complex128, parts?.into_flattened()));
        }
        if let Some(references) = Self::references(shape.clone(), &leaves)? {
            return Ok(references);
        }
        if !leaves.is_empty() && all(|leaf| leaf.hasattr("dtype").unwrap_or(false)) {
            return Self::stacked(shape, &leaves);
        }
        let kind =
            leaves.iter().map(|leaf| leaf.get_type().name()?.extract::<String>()).collect::<PyResult<Vec<_>>>()?;
        let kinds: std::collections::BTreeSet<_> = kind.into_iter().collect();
        let kinds = kinds.into_iter().collect::<Vec<_>>().join(" and ");
        Err(PyTypeError::new_err(format!("HDF5 has no place for a list of {kinds}")))
    }

    /// Tensors with the same shape, one after the other.
    fn stacked(mut shape: Vec<usize>, tensors: &[Bound<'_, PyAny>]) -> PyResult<Self> {
        let (mut bytes, mut first) = (vec![], None);
        for tensor in tensors {
            let value = Self::of(tensor)?;
            let Some((dtype, part)) = value.numbers() else {
                return Err(PyTypeError::new_err("only tensors with numbers can be in a list"));
            };
            let (known, form) = first.get_or_insert_with(|| {
                bytes.reserve_exact(part.len() * tensors.len());
                (dtype, value.shape().to_vec())
            });
            if form[..] != *value.shape() {
                let text = "these tensors have different shapes. torchhdf5.Ragged.of has room for lists of any length";
                return Err(PyValueError::new_err(text));
            }
            if *known != dtype {
                return Err(PyTypeError::new_err("these tensors have different types"));
            }
            bytes.extend_from_slice(part);
        }
        let Some((dtype, form)) = first else { return Err(PyValueError::new_err("there is no tensor")) };
        shape.extend(form);
        Ok(Value::Numbers { dtype, shape, bytes })
    }

    pub fn shape(&self) -> &[usize] {
        match self {
            Value::View(view) => view.shape(),
            Value::Numbers { shape, .. }
            | Value::Texts { shape, .. }
            | Value::Lists { shape, .. }
            | Value::References { shape, .. }
            | Value::Table { shape, .. } => shape,
            Value::Raw { shape, .. } => shape,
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

    pub fn with<T>(&self, work: impl FnOnce(Data<'_>, &[usize]) -> T) -> T {
        let (mut work, mut done) = (Some(work), None);
        self.data(&mut |data| done = work.take().map(|work| work(data, self.shape())));
        done.expect("data calls this once")
    }

    fn data(&self, work: &mut dyn FnMut(Data<'_>)) {
        if let Some((dtype, bytes)) = self.numbers() {
            return work(Data::Numbers(dtype, bytes));
        }
        match self {
            Value::Texts { texts, .. } => {
                work(Data::Texts(&texts.iter().map(String::as_str).collect::<Vec<_>>()));
            }
            Value::Lists { offsets, values, .. } => {
                values.data(&mut |values| work(Data::Lists { offsets, values: &values }));
            }
            Value::Table { parts, .. } => fields(parts, &[], &mut |fields| work(Data::Table(fields))),
            Value::References { places, .. } => work(Data::References(places)),
            // Without its bytes, the number of elements is wrong, which is an error.
            Value::Raw { size, bytes, .. } => work(Data::Raw(*size, bytes.bytes().unwrap_or(&[]))),
            _ => work(Data::Nothing),
        }
    }
}

/// Calls `work` with the fields that are there already, and one for each of these parts.
fn fields(parts: &[(String, Vec<usize>, Value)], done: &[Field<'_>], work: &mut dyn FnMut(&[Field<'_>])) {
    let Some(((name, shape, value), rest)) = parts.split_first() else { return work(done) };
    value.data(&mut |data| {
        let mut done = done.to_vec();
        done.push(Field { name, shape, data });
        fields(rest, &done, work);
    });
}

/// Collects what is in lists of lists, which all have the same length on each level.
fn flatten<'py>(
    object: &Bound<'py, PyAny>,
    level: usize,
    shape: &mut Vec<usize>,
    leaves: &mut Vec<Bound<'py, PyAny>>,
) -> PyResult<()> {
    let uneven = || PyValueError::new_err("these lists have different lengths. torchhdf5.Ragged.of has room for them");
    let is_list = object.is_instance_of::<PyList>() || object.is_instance_of::<PyTuple>();
    if !is_list {
        if level < shape.len() {
            return Err(uneven());
        }
        // Numbers of NumPy, and tensors with one number.
        let is_number = !is_plain(object) && object.hasattr("item")? && object.getattr("shape")?.len()? == 0;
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
