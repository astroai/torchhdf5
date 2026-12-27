//! Pieces of recordings.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use super::select::list;

/// Pieces of the same length of recordings that lie one after the other. They have numbers, and it is known in no time
/// which rows belong to a number.
#[pyclass(frozen, module = "torchhdf5._native", name = "_Windows")]
pub struct Windows {
    #[pyo3(get)]
    length: u64,
    stride: u64,
    pad: bool,
    /// Before which row each recording ends, and before which number its windows do.
    ends: Vec<u64>,
    before: Vec<u64>,
}

impl Windows {
    /// The first row of a recording.
    fn start(&self, part: usize) -> u64 {
        if part == 0 { 0 } else { self.ends[part - 1] }
    }

    /// How many windows the recordings before this one have.
    fn first(&self, part: usize) -> u64 {
        if part == 0 { 0 } else { self.before[part - 1] }
    }

    fn len(&self) -> u64 {
        self.before.last().copied().unwrap_or(0)
    }

    /// The first row of each window, and where its recording ends.
    fn places(&self, numbers: &Bound<'_, PyAny>) -> PyResult<Vec<(u64, u64)>> {
        let mut last = 0;
        let numbers = list(numbers, self.len(), 0)?;
        let places = numbers.into_iter().map(|number| {
            // Neighbours are often in the same recording.
            if !(self.first(last)..self.before[last]).contains(&number) {
                last = self.before.partition_point(|&end| end <= number);
            }
            (self.start(last) + (number - self.first(last)) * self.stride, self.ends[last])
        });
        Ok(places.collect())
    }
}

#[pymethods]
impl Windows {
    #[new]
    fn new(length: i64, stride: i64, pad: bool, ends: Vec<i64>) -> PyResult<Self> {
        let (Ok(length @ 1..), Ok(stride @ 1..)) = (u64::try_from(length), u64::try_from(stride)) else {
            return Err(PyValueError::new_err("window and stride are at least 1"));
        };
        let rising = ends.iter().try_fold(0, |last, &end| (end >= last).then_some(end));
        if rising.is_none() {
            return Err(PyValueError::new_err("the ends of the recordings do not rise"));
        }
        let ends: Vec<u64> = ends.into_iter().map(i64::unsigned_abs).collect();
        // So many rows are there at least.
        let least = if pad { 1 } else { length };
        let (mut start, mut all) = (0, 0);
        let before = ends.iter().map(|&end| {
            all += (end - start).checked_sub(least).map_or(0, |more| more / stride + 1);
            start = end;
            all
        });
        let before = before.collect();
        Ok(Self { length, stride, pad, ends, before })
    }

    fn __len__(&self) -> usize {
        self.len() as usize
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> (Bound<'py, PyAny>, (u64, u64, bool, Vec<u64>)) {
        let this = slf.get();
        (slf.get_type().into_any(), (this.length, this.stride, this.pad, this.ends.clone()))
    }

    /// The first row of each of these windows, and whether all of them end before their recordings do.
    fn starts<'py>(&self, numbers: &Bound<'py, PyAny>) -> PyResult<(Bound<'py, PyAny>, bool)> {
        let places = self.places(numbers)?;
        let are_whole = places.iter().all(|&(start, end)| end - start >= self.length);
        Ok((array(numbers.py(), places.into_iter().map(|(start, _)| start))?, are_whole))
    }

    /// All rows of these windows, one window after the other. The last one of a recording comes again and again for what is
    /// behind it.
    fn rows<'py>(&self, numbers: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let places = self.places(numbers)?.into_iter();
        array(
            numbers.py(),
            places.flat_map(|(start, end)| (0..self.length).map(move |i| start.saturating_add(i).min(end - 1))),
        )
    }

    /// The number of the first window that begins at this row or after it.
    fn first_from(&self, row: u64) -> u64 {
        let part = self.ends.partition_point(|&end| end <= row);
        let Some(&end) = self.before.get(part) else { return self.len() };
        (self.first(part) + row.saturating_sub(self.start(part)).div_ceil(self.stride)).min(end)
    }
}

/// An `array` of Python, which takes much less time than a list.
fn array<'py>(py: Python<'py>, numbers: impl Iterator<Item = u64>) -> PyResult<Bound<'py, PyAny>> {
    let bytes: Vec<u8> = numbers.flat_map(u64::to_ne_bytes).collect();
    py.import("array")?.call_method1("array", ("q", PyBytes::new(py, &bytes)))
}
