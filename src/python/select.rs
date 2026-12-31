//! What an index of Python selects.

use bolide_base::DType;
use bolide_base::python::index::{self, Pick, Span};
use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyInt, PyList, PySlice, PyString, PyTuple};

use crate::{Axis, Request};

pub struct Selection {
    pub requests: Vec<Request>,
    /// Of the tensor, without the axes that an element itself has.
    pub shape: Vec<usize>,
    /// Parts of the elements. If there are none, all are wanted.
    pub fields: Vec<String>,
    /// Whether the parts come in a dict, as those of a list do even if it has one name.
    pub is_table: bool,
}

pub fn select<'py>(key: &Bound<'py, PyAny>, lengths: &[u64]) -> PyResult<Selection> {
    let mut fields = vec![];
    // What is no name of a part. A list of names stands for these parts.
    let mut others = None;
    let mut is_table = false;
    let is_name = |item: &Bound<'_, PyAny>| item.is_instance_of::<PyString>();
    if is_name(key) || key.cast::<PyList>().is_ok_and(|items| !items.is_empty() && items.iter().all(|i| is_name(&i))) {
        is_table = !is_name(key);
        fields = if is_table { key.extract()? } else { vec![key.extract()?] };
        others = Some(PyTuple::empty(key.py()));
    } else if let Ok(items) = key.cast::<PyTuple>()
        && items.iter().any(|item| is_name(&item))
    {
        let (names, rest): (Vec<_>, Vec<_>) = items.iter().partition(is_name);
        fields = names.iter().map(|name| name.extract()).collect::<PyResult<_>>()?;
        others = Some(PyTuple::new(key.py(), rest)?);
    }
    let picks = index::picks(others.as_ref().map_or(key, |others| others.as_any()), lengths)?;
    if picks.iter().filter(|pick| matches!(pick, Pick::List(_))).count() > 1 {
        let text = "an index can have one list. Read with one, and use the other after that";
        return Err(PyIndexError::new_err(text));
    }
    let mut shape = vec![];
    let axes = picks.into_iter().map(|pick| match pick {
        Pick::Number(start) => Axis::Range { start, step: 1, count: 1 },
        Pick::Span(Span { start, count, step }) => {
            shape.push(count);
            Axis::Range { start, step, count }
        }
        Pick::List(places) => {
            shape.push(places.len());
            Axis::of(&places)
        }
    });
    let axes = axes.collect();
    Ok(Selection { requests: vec![Request::new(axes)], shape, fields, is_table })
}

/// Whether an index is a mask with several axes, such as `dataset[...] > 5` for an image.
pub fn has_wide_mask(key: &Bound<'_, PyAny>) -> PyResult<bool> {
    let is_plain = key.is_exact_instance_of::<PyInt>()
        || key.is_instance_of::<PySlice>()
        || key.is_instance_of::<PyTuple>()
        || key.is_instance_of::<PyList>()
        || key.is_instance_of::<PyString>();
    if is_plain || !key.getattr_opt("ndim")?.is_some_and(|axes| axes.extract::<usize>().is_ok_and(|axes| axes > 1)) {
        return Ok(false);
    }
    Ok(super::give::dtype_of(&key.getattr("dtype")?).is_ok_and(|dtype| dtype == DType::Bool))
}

/// Counts from the end if it is negative.
fn inside(number: i64, length: u64, axis: usize) -> PyResult<u64> {
    let place = if number < 0 { length.checked_add_signed(number) } else { Some(number.cast_unsigned()) };
    place
        .filter(|&place| place < length)
        .ok_or_else(|| PyIndexError::new_err(format!("{number} is not on axis {axis}, which has the length {length}")))
}

/// The elements that a list or a tensor asks for, on an axis of this length.
pub fn list(pick: &Bound<'_, PyAny>, length: u64, axis: usize) -> PyResult<Vec<u64>> {
    Ok(match index::pick(pick, length, axis)? {
        Pick::List(places) => places,
        Pick::Span(span) => span.places().collect(),
        Pick::Number(place) => vec![place],
    })
}

/// Boxes that begin at these places.
pub fn crops(starts: &Bound<'_, PyAny>, sizes: &[usize], lengths: &[u64]) -> PyResult<Selection> {
    let (numbers, sides) = index::numbers(starts)?;
    let axes = match sides[..] {
        // A plain list is for the first axis, and nobody can say for how many axes there is nothing.
        [0] if sizes.len() != 1 => lengths.len(),
        [_] => 1,
        [_, axes] => axes,
        _ => return Err(PyValueError::new_err("starts has a row for each box")),
    };
    if axes == 0 || axes > lengths.len() || sizes.len() > axes {
        return Err(PyValueError::new_err(format!(
            "a start on {axes} axes and a shape of {} do not fit a dataset with {} axes",
            sizes.len(),
            lengths.len()
        )));
    }
    let single = axes - sizes.len();
    let mut shape = vec![numbers.len() / axes];
    shape.extend(sizes);
    shape.extend(lengths[axes..].iter().map(|&length| length as usize));
    let leaves = |start: i64, size: usize, axis: usize| {
        PyIndexError::new_err(format!(
            "a box from {start} on with the length {size} leaves axis {axis}, which has the length {}",
            lengths[axis]
        ))
    };
    if let ([size], 1) = (sizes, axes) {
        let last = lengths[0].checked_sub(*size as u64);
        let is_inside = |&&start: &&i64| last.is_some_and(|last| (0..=last).contains(&(start as u64)));
        if let Some(&wrong) = numbers.iter().find(|start| !is_inside(start)) {
            return Err(leaves(wrong, *size, 0));
        }
        let starts = numbers.into_iter().map(i64::cast_unsigned).collect();
        let inner = lengths[1..].iter().map(|&length| Axis::Range { start: 0, step: 1, count: length as usize });
        return Ok(Selection {
            requests: vec![Request::of_pieces(starts, *size, inner.collect())],
            shape,
            fields: vec![],
            is_table: false,
        });
    }
    let mut requests = vec![];
    for row in numbers.chunks_exact(axes) {
        let mut picks = vec![];
        for (axis, &length) in lengths.iter().enumerate() {
            picks.push(match row.get(axis) {
                None => Axis::Range { start: 0, step: 1, count: length as usize },
                Some(&start) if axis < single => Axis::Range { start: inside(start, length, axis)?, step: 1, count: 1 },
                Some(&start) => {
                    let size = sizes[axis - single];
                    if start < 0 || (start as u64).saturating_add(size as u64) > length {
                        return Err(leaves(start, size, axis));
                    }
                    Axis::Range { start: start as u64, step: 1, count: size }
                }
            });
        }
        let request = Request::new(picks);
        let base = requests.len() * request.count();
        requests.push(Request { base, ..request });
    }
    Ok(Selection { requests, shape, fields: vec![], is_table: false })
}

/// Pieces of the first axis one after the other, and where each of them begins in the result and the last one ends.
pub fn ranges(starts: &Bound<'_, PyAny>, stops: &Bound<'_, PyAny>, lengths: &[u64]) -> PyResult<(Selection, Vec<i64>)> {
    let Some((&length, inner)) = lengths.split_first() else {
        return Err(PyIndexError::new_err("a dataset with a single element has no ranges"));
    };
    let numbers = |object: &Bound<'_, PyAny>| match index::numbers(object)? {
        (numbers, sides) if sides.len() == 1 => Ok(numbers),
        _ => Err(PyValueError::new_err("starts and stops have one number for each range")),
    };
    let (starts, stops) = (numbers(starts)?, numbers(stops)?);
    if starts.len() != stops.len() {
        let text = format!("there are {} starts and {} stops", starts.len(), stops.len());
        return Err(PyValueError::new_err(text));
    }
    let mut pieces: Vec<(u64, u64)> = vec![];
    let (mut offsets, mut all) = (vec![0], 0usize);
    for (&start, &stop) in starts.iter().zip(&stops) {
        if start < 0 || stop < start || stop as u64 > length {
            return Err(PyIndexError::new_err(format!(
                "there is no range from {start} to {stop} on the first axis, which has the length {length}"
            )));
        }
        let (start, stop) = (start as u64, stop as u64);
        all = all.saturating_add((stop - start) as usize);
        offsets.push(all as i64);
        match pieces.last_mut() {
            // Rows of a sparse matrix often follow each other, and are one piece then.
            Some(last) if last.1 == start => last.1 = stop,
            _ if start == stop => {}
            _ => pieces.push((start, stop)),
        }
    }
    let axes = |(start, stop)| {
        let first = Axis::Range { start, step: 1, count: (stop - start) as usize };
        let rest = inner.iter().map(|&length| Axis::Range { start: 0, step: 1, count: length as usize });
        std::iter::once(first).chain(rest).collect()
    };
    let requests = pieces.into_iter().map(|piece| Request::new(axes(piece))).collect();
    let shape = std::iter::once(all).chain(inner.iter().map(|&length| length as usize)).collect();
    Ok((Selection { requests, shape, fields: vec![], is_table: false }, offsets))
}
