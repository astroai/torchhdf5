//! What an index of Python selects.

use bolide_base::DType;
use bolide_base::python::View;
use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyEllipsis, PyInt, PyList, PySequence, PySlice, PyString, PyTuple};

use crate::{Axis, Request};

pub struct Selection {
    pub requests: Vec<Request>,
    /// Of the tensor, without the axes that an element itself has.
    pub shape: Vec<usize>,
    /// Parts of the elements. If there are none, all are wanted.
    pub fields: Vec<String>,
}

pub fn select<'py>(key: &Bound<'py, PyAny>, lengths: &[u64]) -> PyResult<Selection> {
    let mut fields = vec![];
    let (mut picks, mut gap) = (vec![], None);
    let mut take = |item: Bound<'py, PyAny>| {
        if let Ok(name) = item.cast::<PyString>() {
            fields.push(name.extract()?);
        } else if item.is_instance_of::<PyEllipsis>() {
            if gap.replace(picks.len()).is_some() {
                return Err(PyIndexError::new_err("an index can have one ellipsis"));
            }
        } else {
            picks.push(item);
        }
        Ok(())
    };
    match key.cast::<PyTuple>() {
        Ok(items) => items.iter().try_for_each(&mut take)?,
        Err(_) => match key.cast::<PyList>() {
            // A list of names stands for these parts.
            Ok(names) if !names.is_empty() && names.iter().all(|name| name.is_instance_of::<PyString>()) => {
                names.iter().try_for_each(&mut take)?;
            }
            _ => take(key.clone())?,
        },
    }
    if picks.len() > lengths.len() {
        let text = format!("the index has {} axes, and the dataset has {}", picks.len(), lengths.len());
        return Err(PyIndexError::new_err(text));
    }
    let gap = gap.unwrap_or(picks.len());
    let missing = lengths.len() - picks.len();
    let (mut axes, mut shape, mut has_list) = (vec![], vec![], false);
    for (axis, &length) in lengths.iter().enumerate() {
        let pick = if axis < gap {
            Some(&picks[axis])
        } else if axis < gap + missing {
            None
        } else {
            Some(&picks[axis - missing])
        };
        let Some(pick) = pick else {
            axes.push(Axis::Range { start: 0, step: 1, count: length as usize });
            shape.push(length as usize);
            continue;
        };
        if let Ok(slice) = pick.cast::<PySlice>() {
            let range = slice.indices(length as isize)?;
            if range.step < 1 {
                return Err(PyValueError::new_err("the step of a slice has to be positive"));
            }
            axes.push(Axis::Range { start: range.start as u64, step: range.step as u64, count: range.slicelength });
            shape.push(range.slicelength);
        } else if let Some(number) = whole(pick)? {
            axes.push(Axis::Range { start: inside(number, length, axis)?, step: 1, count: 1 });
        } else {
            if std::mem::replace(&mut has_list, true) {
                return Err(PyIndexError::new_err(
                    "an index can have one list. Read with one, and use the other after that",
                ));
            }
            let list = Axis::of(&list(pick, length, axis)?);
            shape.push(list.count());
            axes.push(list);
        }
    }
    Ok(Selection { requests: vec![Request::new(axes)], shape, fields })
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

/// A whole number, or None if it is something else.
fn whole(pick: &Bound<'_, PyAny>) -> PyResult<Option<i64>> {
    // Nearly all of them are plain numbers, and a list can have very many.
    if pick.is_exact_instance_of::<PyInt>() {
        return Ok(pick.extract().ok());
    }
    if pick.is_none() || pick.is_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err("an index has numbers, slices, and lists or tensors of numbers"));
    }
    if pick.is_instance_of::<PyList>() {
        return Ok(None);
    }
    // Tensors with an axis have this function too, and raise an error of their own kind.
    if pick.getattr_opt("ndim")?.is_some_and(|axes| axes.extract::<usize>().is_ok_and(|axes| axes > 0)) {
        return Ok(None);
    }
    Ok(pick.extract().ok())
}

/// Counts from the end if it is negative.
fn inside(number: i64, length: u64, axis: usize) -> PyResult<u64> {
    let place = if number < 0 { number + length as i64 } else { number };
    if place < 0 || place as u64 >= length {
        return Err(PyIndexError::new_err(format!("{number} is not on axis {axis}, which has the length {length}")));
    }
    Ok(place as u64)
}

/// The elements that a list or a tensor asks for, on an axis of this length.
pub fn list(pick: &Bound<'_, PyAny>, length: u64, axis: usize) -> PyResult<Vec<u64>> {
    let wrong = || PyTypeError::new_err("an index has numbers, slices, and lists or tensors of numbers");
    let numbers: Vec<i64> = if let Ok(items) = pick.cast::<PyList>() {
        if !items.is_empty() && items.iter().all(|item| item.is_instance_of::<PyBool>()) {
            let mask: Vec<bool> = items.extract()?;
            masked(&mask, length, axis)?
        } else {
            items.iter().map(|item| whole(&item)?.ok_or_else(wrong)).collect::<PyResult<_>>()?
        }
    } else if let Ok(view) = View::of(pick) {
        if view.shape().len() != 1 {
            return Err(PyIndexError::new_err("a list or a tensor in an index has one axis"));
        }
        if view.dtype() == DType::Bool {
            let mut mask = vec![0; view.shape()[0]];
            view.copy_to(&mut mask);
            masked(&mask.iter().map(|&byte| byte != 0).collect::<Vec<_>>(), length, axis)?
        } else {
            tensor(&view)?
        }
    } else {
        pick.cast::<PySequence>()
            .map_err(|_| wrong())?
            .try_iter()
            .map_err(|_| wrong())?
            .map(|item| whole(&item?)?.ok_or_else(wrong))
            .collect::<PyResult<_>>()?
    };
    numbers.into_iter().map(|number| inside(number, length, axis)).collect()
}

/// Whole numbers of any type.
fn tensor(view: &View) -> PyResult<Vec<i64>> {
    let mut bytes = vec![0; view.shape().iter().product::<usize>() * view.dtype().size()];
    view.copy_to(&mut bytes);
    if view.is_swapped() {
        bytes.chunks_exact_mut(view.dtype().size()).for_each(<[u8]>::reverse);
    }
    match crate::convert::whole_numbers(&bytes, view.dtype()) {
        Some(numbers) => Ok(numbers?),
        None => Err(PyTypeError::new_err(format!("{} is no type for an index", view.dtype().name()))),
    }
}

fn masked(mask: &[bool], length: u64, axis: usize) -> PyResult<Vec<i64>> {
    if mask.len() as u64 != length {
        let text = format!("the mask for axis {axis} has {} entries, and the axis has {length}", mask.len());
        return Err(PyIndexError::new_err(text));
    }
    Ok((0..).zip(mask).filter(|(_, is_wanted)| **is_wanted).map(|(i, _)| i).collect())
}

/// Boxes that begin at these places.
pub fn crops(starts: &Bound<'_, PyAny>, sizes: &[usize], lengths: &[u64]) -> PyResult<Selection> {
    // One number after the other, and how many each box has.
    let (numbers, axes) = match View::of(starts) {
        Ok(view) if matches!(view.shape().len(), 1 | 2) => (tensor(&view)?, view.shape().get(1).copied().unwrap_or(1)),
        Ok(_) => return Err(PyValueError::new_err("starts has a row for each box")),
        Err(_) => match starts.extract::<Vec<i64>>() {
            Ok(numbers) if !numbers.is_empty() => (numbers, 1),
            _ => {
                let rows: Vec<Vec<i64>> = starts.extract()?;
                let axes = rows.first().map_or(lengths.len(), Vec::len);
                if rows.iter().any(|row| row.len() != axes) {
                    return Err(PyValueError::new_err("all rows of starts have the same length"));
                }
                (rows.concat(), axes)
            }
        },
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
    Ok(Selection { requests, shape, fields: vec![] })
}

/// Pieces of the first axis one after the other, and where each of them begins in the result and the last one ends.
pub fn ranges(starts: &Bound<'_, PyAny>, stops: &Bound<'_, PyAny>, lengths: &[u64]) -> PyResult<(Selection, Vec<i64>)> {
    let Some((&length, inner)) = lengths.split_first() else {
        return Err(PyIndexError::new_err("a dataset with a single element has no ranges"));
    };
    let numbers = |object: &Bound<'_, PyAny>| match View::of(object) {
        Ok(view) if view.shape().len() == 1 => tensor(&view),
        Ok(_) => Err(PyValueError::new_err("starts and stops have one number for each range")),
        Err(_) => object.extract(),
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
    Ok((Selection { requests, shape, fields: vec![] }, offsets))
}
