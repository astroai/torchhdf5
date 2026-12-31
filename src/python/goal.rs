//! Numbers of a file on their way to a device.

use bolide_base::Array;
use bolide_base::python::{Goal, Library};
use bolide_far::python::away;
use pyo3::prelude::*;

use crate::columns::{Column, Item};
use crate::flow::Flow;
use crate::{Ask, Dataset, Request};

/// The kind and the number of the device, as DLPack has them.
pub fn dlpack_device(py: Python<'_>, goal: &Goal) -> PyResult<(i32, i32)> {
    if goal.device(py).is_none() {
        return Ok((1, 0));
    }
    // Only the library knows, because it calls the GPUs of all makers the same.
    let nothing = goal.give(py, Array::of::<f32>(&[], &[0])?)?;
    nothing.call_method0("__dlpack_device__")?.extract()
}

/// An error if there can be no such numbers there, which nobody wants to hear after a long read.
pub fn check(py: Python<'_>, goal: &Goal, columns: &[Column], asks: &[Ask]) -> PyResult<()> {
    for ask in asks {
        // What has no type of its own is an error of whoever reads it.
        if let Item::Number(number) = &columns[ask.column].item
            && let Ok(dtype) = ask.dtype.map_or_else(|| number.dtype(), Ok)
        {
            goal.check(py, dtype)?;
        }
    }
    Ok(())
}

/// Brings numbers there for one call. What comes from it is only complete after [`Delivery::finish`].
pub struct Delivery<'py> {
    pub py: Python<'py>,
    pub library: Library,
    to: bolide_base::python::Delivery<'py>,
}

impl<'py> Delivery<'py> {
    pub fn new(py: Python<'py>, goal: &Goal) -> Self {
        Self { py, library: goal.library(), to: goal.begin(py) }
    }

    /// Numbers that are in memory already, as an array of the library.
    pub fn give(&mut self, array: Array) -> PyResult<Bound<'py, PyAny>> {
        self.to.give(array)
    }

    /// Numbers of a file, which go to the GPU while the next ones are read. The answer is None if it is as quick to read
    /// all of them first.
    pub fn bring(
        &mut self,
        dataset: &Dataset,
        requests: &[Request],
        shape: &[usize],
        asks: &[Ask],
        threads: Option<usize>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let ([request], [ask]) = (requests, asks) else { return Ok(None) };
        let Some(column) = dataset.about.columns.get(ask.column) else { return Ok(None) };
        let Item::Number(number) = &column.item else { return Ok(None) };
        let dtype = ask.dtype.map_or_else(|| number.dtype(), Ok)?;
        let shape: Vec<usize> = shape.iter().copied().chain(column.shape()).collect();
        let bytes = shape.iter().fold(dtype.size(), |all, &length| all.saturating_mul(length));
        let Some(gpu) = self.to.gpu(bytes)? else { return Ok(None) };
        let piece = gpu.piece();
        let Some(mut flow) = away(self.py, || Flow::new(dataset, request, *ask, piece, threads))? else {
            return Ok(None);
        };
        let lengths = flow.lengths().to_vec();
        let there = gpu.bring(dtype, &shape, lengths, |_, piece| flow.read(piece))??;
        // If another program has written to the file, everything is read again, and at once.
        Ok(flow.is_whole().then_some(there))
    }

    /// Waits until everything has arrived.
    pub fn finish(self) -> PyResult<()> {
        self.to.finish()
    }
}
