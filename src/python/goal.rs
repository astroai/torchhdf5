//! What tensors are made, and on which device they are.

use std::cell::RefCell;

use bolide_base::Array;
use bolide_base::python::{Gpu, Library, gpu};
use bolide_far::python::away;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

use crate::columns::Item;
use crate::flow::Flow;
use crate::{Ask, Dataset, Request};

pub struct Goal {
    pub library: Library,
    /// A device of PyTorch, or None for the memory of this computer.
    device: Option<Py<PyAny>>,
}

impl Goal {
    pub fn new(library: Library, device: Option<Bound<'_, PyAny>>) -> PyResult<Goal> {
        let Some(device) = device else { return Ok(library.into()) };
        if library != Library::PyTorch {
            return Err(PyTypeError::new_err(
                "device is for tensors of PyTorch. jax.device_put brings arrays of JAX to a GPU",
            ));
        }
        let device = device.py().import("torch")?.getattr("device")?.call1((device,))?;
        let is_here = device.getattr("type")?.extract::<String>()? == "cpu";
        Ok(Goal { library, device: (!is_here).then(|| device.unbind()) })
    }

    /// The same for another process, where `Goal::new` takes it.
    pub fn names(&self, py: Python<'_>) -> PyResult<(Option<&'static str>, Option<String>)> {
        let device = self.device.as_ref().map(|device| device.bind(py).str()?.extract());
        Ok((self.library.name(), device.transpose()?))
    }

    /// Where the tensors are, if that is not the memory of this computer.
    pub fn device(&self) -> Option<&Py<PyAny>> {
        self.device.as_ref()
    }

    pub fn has_device(&self) -> bool {
        self.device.is_some()
    }

    /// The kind and the number of the device, as DLPack has them.
    pub fn dlpack_device(&self, py: Python<'_>) -> PyResult<(i32, i32)> {
        let Some(device) = &self.device else { return Ok((1, 0)) };
        let device = device.bind(py);
        let kind = match &device.getattr("type")?.extract::<String>()?[..] {
            "cuda" => 2,
            "mps" => 8,
            "xpu" => 14,
            other => return Err(PyTypeError::new_err(format!("DLPack does not know the device {other}"))),
        };
        Ok((kind, device.getattr("index")?.extract::<Option<i32>>()?.unwrap_or(0)))
    }

    pub fn begin<'py>(&self, py: Python<'py>) -> Delivery<'py> {
        let device = self.device.as_ref().map(|device| device.bind(py).clone());
        Delivery { py, library: self.library, device, gpu: RefCell::new(None) }
    }
}

impl From<Library> for Goal {
    fn from(library: Library) -> Goal {
        Goal { library, device: None }
    }
}

/// Brings numbers there for one call. What comes from it is only complete after [`Delivery::finish`].
pub struct Delivery<'py> {
    pub py: Python<'py>,
    pub library: Library,
    pub device: Option<Bound<'py, PyAny>>,
    /// None if nobody has needed it, and Some(None) if PyTorch has to find a way.
    gpu: RefCell<Option<Option<Gpu<'py>>>>,
}

impl<'py> Delivery<'py> {
    /// Calls `work` with the GPU for so many bytes, if there is one, and they are enough to be worth it.
    fn with_gpu<T>(&self, bytes: usize, work: impl FnOnce(&mut Gpu<'py>) -> PyResult<T>) -> PyResult<Option<T>> {
        let Some(device) = self.device.as_ref().filter(|_| bytes >= gpu::LEAST) else { return Ok(None) };
        let mut gpu = self.gpu.borrow_mut();
        if gpu.is_none() {
            *gpu = Some(Gpu::of(device)?);
        }
        gpu.as_mut().and_then(Option::as_mut).map(work).transpose()
    }

    /// Numbers that are in memory already, as an array of the library.
    pub fn give(&self, array: Array) -> PyResult<Bound<'py, PyAny>> {
        let send = |gpu: &mut Gpu<'py>| gpu.send(array.dtype(), array.shape(), array.bytes());
        if let Some(there) = self.with_gpu(array.bytes().len(), send)? {
            return Ok(there);
        }
        let here = array.into_python(self.py, self.library)?;
        match &self.device {
            Some(device) => here.call_method1("to", (device,)),
            None => Ok(here),
        }
    }

    /// Numbers of a file, which go to the GPU while the next ones are read. The answer is None if it is as quick to read
    /// all of them first.
    pub fn bring(
        &self,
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
        let bring = |gpu: &mut Gpu<'py>| {
            let flow = away(self.py, || Flow::new(dataset, request, *ask, gpu::PIECE, threads))?;
            let Some(mut flow) = flow else { return Ok(None) };
            let lengths = flow.lengths().to_vec();
            let there = gpu.bring(dtype, &shape, lengths, |_, piece| flow.read(piece))??;
            // If another program has written to the file, everything is read again, and at once.
            Ok(flow.is_whole().then_some(there))
        };
        Ok(self.with_gpu(bytes, bring)?.flatten())
    }

    /// Waits until everything has arrived.
    pub fn finish(self) -> PyResult<()> {
        self.gpu.into_inner().flatten().map_or(Ok(()), Gpu::finish)
    }
}
