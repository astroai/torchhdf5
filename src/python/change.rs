//! What changes a file: new things in a group, and other elements in a dataset.

use super::how::{New, Place};
use super::raw::PyRaw;
use super::*;
use crate::columns::Item;
use crate::{About, Axis, Datatype, Type};

impl Place for PyGroup {
    const HAS_LONG_TEXTS: bool = true;

    fn group(&self, py: Python<'_>, name: &str) -> PyResult<()> {
        away(py, || self.group.make_group(name, Order::default()))?;
        Ok(())
    }

    fn dataset(&self, py: Python<'_>, name: &str, new: &New<'_>) -> PyResult<()> {
        let &New { value, shape, packing, is_append } = new;
        value.map_or(Ok(()), |value| value.check_home(Some(&self.group.file)))?;
        let mut packing = packing.clone();
        if is_append {
            match away(py, || self.group.get(name))? {
                Some(Object::Dataset(dataset)) => {
                    let append = || value.map_or(Ok(()), |value| value.with(|data, _| dataset.append(&data, shape)));
                    return away(py, append);
                }
                Some(_) => return Err(PyTypeError::new_err(format!("{name} is no dataset"))),
                None => {}
            }
            let rest = shape.iter().skip(1).map(|&length| Some(length as u64));
            packing.most = Some(std::iter::once(None).chain(rest).collect());
        }
        away(py, || match value {
            Some(value) => value.with(|data, _| self.group.make_dataset(name, Some(data), shape, &packing)),
            None => self.group.make_dataset(name, None, shape, &packing),
        })?;
        Ok(())
    }
}

impl PyGroup {
    /// Gives a name to something: to another object of the file, to a path, or to new data.
    pub fn set(&self, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        let py = value.py();
        let object = if let Ok(dataset) = value.cast::<PyDataset>() {
            let dataset = &dataset.get().dataset;
            Some((&dataset.file, dataset.about.address))
        } else if let Ok(group) = value.cast::<PyGroup>() {
            Some((&group.get().group.file, group.get().group.address))
        } else if let Ok(named) = value.cast::<PyDatatype>() {
            Some((&named.get().named.file, named.get().named.address))
        } else {
            None
        };
        let target = if let Some((file, address)) = object {
            if !Arc::ptr_eq(file, &self.group.file) {
                let text = "this belongs to another file. copy brings it here, and ExternalLink leads there";
                return Err(PyValueError::new_err(text));
            }
            Target::Object(address)
        } else if let Ok(link) = value.cast::<SoftLink>() {
            Target::Path(link.get().path.clone())
        } else if let Ok(link) = value.cast::<ExternalLink>() {
            Target::Other { file: link.get().filename.clone(), path: link.get().path.clone() }
        } else if is_dtype(value)? {
            let kind = kind_of(value)?;
            away(py, || self.group.make_type(name, &kind, Order::default()))?;
            return Ok(());
        } else {
            return How::default().put(self, name, value, None);
        };
        away(py, || self.group.make_link(name, &target))
    }
}

/// The elements of a dataset that somebody wants to change, and those that they become.
pub fn write(dataset: &PyDataset, key: &Bound<'_, PyAny>, value: &Bound<'_, PyAny>) -> PyResult<()> {
    let py = key.py();
    let now = dataset.now();
    let Selection { mut requests, shape, fields, .. } = select(key, now.about.shape())?;
    let columns = &now.about.columns;
    let field = match &fields[..] {
        [] => None,
        [field] => Some(&field[..]),
        _ => return Err(PyValueError::new_err("only one part of the elements can be written at a time")),
    };
    let half;
    let own: Vec<&Column> = match field {
        None => columns.iter().collect(),
        Some(name) => match (PyDataset::asks(columns, &fields, false, None), now.about.datatype.part(name)) {
            (Ok((asks, _)), _) => asks.iter().map(|ask| &columns[ask.column]).collect(),
            // The real or the imaginary part of complex numbers, which are one column.
            (Err(_), Some((_, part))) => {
                half = Column::of(part)?;
                half.iter().collect()
            }
            (Err(error), None) => return Err(error),
        },
    };
    let depth = field.map_or(0, |field| own.first().map_or(1, |column| depth_of(column, field)));
    let is_raw = value.is_instance_of::<PyRaw>();
    let row = if is_raw { None } else { rows_of(value, &own, depth)? };
    let value = row.as_ref().unwrap_or(value);
    let (each, is_list): (Vec<usize>, _) = match &own[..] {
        [column] if column.names.len() == depth && !is_raw => {
            (column.shape().collect(), matches!(column.item, Item::List(_)))
        }
        _ => (vec![], false),
    };
    let value = match is_list {
        // A single element is one list.
        true if shape.is_empty() => Value::like(PyList::new(py, [value])?.as_any(), &a_list())?,
        true => Value::like(value, &a_list())?,
        false => Value::of(value)?,
    };
    value.check_home(Some(&now.file))?;
    let given = value.shape().strip_suffix(&each[..]);
    let Some(steps) = given.and_then(|given| steps(given, &shape)) else {
        let text = format!("values with the shape {:?} do not fit {:?}", value.shape(), [shape, each].concat());
        return Err(PyValueError::new_err(text));
    };
    for request in &mut requests {
        spread(request, &shape, &steps);
        away(py, || value.with(|data, _| now.write(request, &data, field)))?;
    }
    Ok(())
}

/// Whether this is a type of PyTorch or of NumPy, and nothing that has one.
fn is_dtype(value: &Bound<'_, PyAny>) -> PyResult<bool> {
    let class = value.get_type();
    Ok(class.name()?.to_cow()?.ends_with("dtype") || class.name()?.to_cow()?.ends_with("DType"))
}

/// Lists of something, for [`Value::like`], which only has to know that.
pub fn a_list() -> Type {
    Type::List(Type::Reference.into())
}

/// Whether numbers of this type can be in a dataset, or are what it has if that is wanted. If not, the answer says why.
pub fn check_type(about: &About, kind: &Type, is_exact: bool) -> Result<(), String> {
    let known = &about.datatype;
    let wanted = Datatype::parse(&kind.message()).map_err(|error| error.to_string())?;
    if *known == wanted {
        return Ok(());
    }
    let dtype = |column: &Column| column.dtype().ok();
    let (columns, others) = (&about.columns, Column::of(&wanted).map_err(|error| error.to_string())?);
    let can_convert = columns.len() == others.len()
        && columns.iter().zip(&others).all(|(one, other)| match (dtype(one), dtype(other)) {
            (Some(one), Some(other)) => fits(other, one),
            _ => one.item == other.item,
        });
    if is_exact || !can_convert { Err("has elements of another type".into()) } else { Ok(()) }
}

/// Whether every number of a type is one of another type as well, as NumPy sees it.
fn fits(one: DType, other: DType) -> bool {
    /// Whether it has a fraction, and one below zero, how many digits, and how many bytes.
    fn form(dtype: DType) -> (bool, bool, usize) {
        let bits = 8 * dtype.unit();
        match dtype {
            DType::Bool => (false, false, 1),
            DType::UInt8 | DType::UInt16 | DType::UInt32 | DType::UInt64 => (false, false, bits),
            DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 => (false, true, bits - 1),
            DType::BFloat16 => (true, true, 8),
            DType::Float16 => (true, true, 11),
            DType::Float32 | DType::Complex64 => (true, true, 24),
            DType::Float64 | DType::Complex128 => (true, true, 53),
        }
    }
    let is_complex = |dtype| matches!(dtype, DType::Complex64 | DType::Complex128);
    let ((is_float, is_signed, digits), (to_float, to_signed, room)) = (form(one), form(other));
    one == other
        || (to_float || !is_float)
            && (to_signed || !is_signed)
            && (digits <= room || !is_float && other.unit() == 8 && to_float)
            && (is_complex(other) || !is_complex(one))
            && (one, other) != (DType::BFloat16, DType::Float16)
}

/// How many names a part of the elements has.
fn depth_of(column: &Column, field: &str) -> usize {
    if column.names.first().is_some_and(|name| name == field) { 1 } else { field.split('/').count() }
}

/// A tuple with a value for each part of an element, or a list of them, as a dict with a column for each part.
fn rows_of<'py>(value: &Bound<'py, PyAny>, own: &[&Column], depth: usize) -> PyResult<Option<Bound<'py, PyAny>>> {
    let mut names: Vec<&str> = own.iter().filter_map(|column| Some(&column.names.get(depth)?[..])).collect();
    names.dedup();
    if names.is_empty() {
        return Ok(None);
    }
    let py = value.py();
    let columns = PyDict::new(py);
    let wrong = || PyValueError::new_err(format!("a row needs a value for each of {names:?}"));
    if let Ok(row) = value.cast::<PyTuple>() {
        if row.len() != names.len() {
            return Err(wrong());
        }
        names.iter().zip(row).try_for_each(|(name, value)| columns.set_item(name, value))?;
        return Ok(Some(columns.into_any()));
    }
    let Ok(rows) = value.cast::<PyList>() else { return Ok(None) };
    if rows.is_empty() || !rows.iter().all(|row| row.is_instance_of::<PyTuple>()) {
        return Ok(None);
    }
    if !rows.iter().all(|row| row.len().is_ok_and(|len| len == names.len())) {
        return Err(wrong());
    }
    for (i, name) in names.iter().enumerate() {
        let column = rows.iter().map(|row| row.get_item(i)).collect::<PyResult<Vec<_>>>()?;
        columns.set_item(name, column)?;
    }
    Ok(Some(columns.into_any()))
}

/// How far the next value is on each axis of a selection, if values with this shape fill it. That is 0 for an axis on which
/// one value counts for all. None if they do not fit.
fn steps(given: &[usize], wanted: &[usize]) -> Option<Vec<usize>> {
    let extra = given.len().saturating_sub(wanted.len());
    if given[..extra].iter().any(|&length| length != 1) {
        return None;
    }
    let given = &given[extra..];
    let mut steps = vec![0; wanted.len()];
    let mut step = 1;
    for (axis, &length) in given.iter().enumerate().rev() {
        let axis = wanted.len() - given.len() + axis;
        match length {
            _ if length == wanted[axis] => steps[axis] = step,
            1 => {}
            _ => return None,
        }
        step *= length;
    }
    Some(steps)
}

/// Gives these steps to the axes of a request that a selection still has. A single number in an index takes one away.
fn spread(request: &mut Request, shape: &[usize], steps: &[usize]) {
    let mut left = shape.iter().zip(steps).rev().peekable();
    let counts: Vec<usize> = request.axes.iter().map(Axis::count).collect();
    for (axis, count) in counts.into_iter().enumerate().rev() {
        request.steps[axis] = match left.next_if(|(length, _)| **length == count) {
            Some((_, &step)) => step,
            None => 0,
        };
    }
}
