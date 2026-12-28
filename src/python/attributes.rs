//! Attributes of groups and datasets, and references to them.

use super::*;

/// The attributes of a group or a dataset, as plain values of Python. It is used like a dict.
#[pyclass(name = "Attributes", module = "torchhdf5", frozen, mapping)]
pub struct PyAttributes {
    pub home: Arc<Home>,
    pub attributes: Attributes,
}

/// Does this for each name and value of what the `update` of a dict takes.
pub fn each(
    values: Option<&Bound<'_, PyAny>>,
    named: Option<&Bound<'_, PyDict>>,
    set: impl Fn(&str, &Bound<'_, PyAny>) -> PyResult<()>,
) -> PyResult<()> {
    let Some(first) = values.or(named.map(|named| named.as_any())) else { return Ok(()) };
    let all = first.py().get_type::<PyDict>().call((first,), named)?.cast_into::<PyDict>()?;
    all.iter().try_for_each(|(name, value)| set(&name.extract::<String>()?, &value))
}

#[pymethods]
impl PyAttributes {
    /// The names of all of them.
    fn keys(&self, py: Python<'_>) -> PyResult<Vec<String>> {
        away(py, || self.attributes.names())
    }

    /// The values of all of them.
    fn values(&self, py: Python<'_>) -> PyResult<Vec<Py<PyAny>>> {
        Ok(self.items(py)?.into_iter().map(|(_, value)| value).collect())
    }

    /// The names, each with its value.
    fn items(&self, py: Python<'_>) -> PyResult<Vec<(String, Py<PyAny>)>> {
        let all = away(py, || self.attributes.load())?;
        all.into_iter().map(|(name, parts)| Ok((name, self.value(py, parts)?))).collect()
    }

    fn __getitem__(&self, py: Python<'_>, name: &str) -> PyResult<Py<PyAny>> {
        self.find(py, name)?.ok_or_else(|| PyKeyError::new_err(name.to_string()))
    }

    /// `attrs[name]`, or `default` if there is no such attribute.
    #[pyo3(signature = (name, default=None))]
    fn get(&self, py: Python<'_>, name: &str, default: Option<Py<PyAny>>) -> PyResult<Option<Py<PyAny>>> {
        Ok(self.find(py, name)?.or(default))
    }

    /// Gives a value to an attribute: a number, a text, a tensor, or a list of them. If there is one with this name, it
    /// gets the new value.
    fn __setitem__(&self, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.create(name, value, None, None)
    }

    /// Writes an attribute with a type and a shape.
    #[pyo3(signature = (name, data, shape=None, dtype=None))]
    pub fn create(
        &self,
        name: &str,
        data: &Bound<'_, PyAny>,
        shape: Option<&Bound<'_, PyAny>>,
        dtype: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let kind = dtype.map_or_else(|| known_kind(data), |dtype| kind_of(dtype).map(Some))?;
        let value = kind.as_ref().map_or_else(|| Value::of(data), |kind| Value::like(data, kind))?;
        value.check_home(Some(&self.attributes.file))?;
        let shape = shape.map(axes).transpose()?.unwrap_or_else(|| value.shape().to_vec());
        let set = || value.with(|data, _| self.attributes.set(name, &data, &shape, kind.as_ref()));
        away(data.py(), set)
    }

    /// The same as `attrs[name] = value`.
    fn modify(&self, name: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
        self.create(name, value, None, None)
    }

    /// Does `attrs[name] = value` for all of these. They can be whatever a dict can be made of, also other attributes.
    #[pyo3(signature = (values=None, /, **named))]
    pub fn update(&self, values: Option<&Bound<'_, PyAny>>, named: Option<&Bound<'_, PyDict>>) -> PyResult<()> {
        each(values, named, |name, value| self.create(name, value, None, None))
    }

    fn __delitem__(&self, py: Python<'_>, name: &str) -> PyResult<()> {
        if !self.__contains__(py, name)? {
            return Err(PyKeyError::new_err(name.to_string()));
        }
        away(py, || self.attributes.remove(name))
    }

    /// Removes an attribute, and the answer is its value.
    #[pyo3(signature = (name, *default))]
    fn pop(&self, py: Python<'_>, name: &str, default: &Bound<'_, PyTuple>) -> PyResult<Py<PyAny>> {
        match self.find(py, name)? {
            Some(value) => {
                self.__delitem__(py, name)?;
                Ok(value)
            }
            None if default.len() == 1 => Ok(default.get_item(0)?.unbind()),
            None => Err(PyKeyError::new_err(name.to_string())),
        }
    }

    fn __contains__(&self, py: Python<'_>, name: &str) -> PyResult<bool> {
        Ok(self.keys(py)?.iter().any(|known| known == name))
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        Ok(self.keys(py)?.len())
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyIterator>> {
        PyList::new(py, self.keys(py)?)?.try_iter()
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let text = |(name, value): (String, Py<PyAny>)| Ok(format!("{name:?}: {}", value.bind(py).repr()?));
        let items = self.items(py)?.into_iter().map(text).collect::<PyResult<Vec<_>>>()?;
        Ok(format!("{{{}}}", items.join(", ")))
    }
}

impl PyAttributes {
    fn find(&self, py: Python<'_>, name: &str) -> PyResult<Option<Py<PyAny>>> {
        let found = away(py, || self.attributes.get(name))?;
        found.map(|parts| self.value(py, parts)).transpose()
    }

    fn value(&self, py: Python<'_>, parts: Vec<Part>) -> PyResult<Py<PyAny>> {
        let refer = |pointer| Reference::new(&self.home, &self.attributes.file, pointer);
        Ok(plain(py, parts, &refer)?.unbind())
    }
}

/// The place of an object of a file, which some datasets and attributes have. `file[reference]` opens it.
#[pyclass(name = "Reference", module = "torchhdf5", frozen)]
pub struct Reference {
    pub home: Arc<Home>,
    pub file: Arc<File>,
    pub pointer: Pointer,
    /// The version of the file in which it led there.
    version: Option<u64>,
}

impl Reference {
    pub fn new(home: &Arc<Home>, file: &Arc<File>, pointer: Pointer) -> Self {
        let version = file.store.lasting();
        Self { home: home.clone(), file: file.clone(), pointer, version }
    }
}

#[pymethods]
impl Reference {
    /// The object to which it leads.
    pub fn open(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let object = away(py, || self.file.at(self.file.address_now(self.address(), None, self.version)?))?;
        wrap(py, self.home.clone(), object, Way::at(&self.file, self.address()))
    }

    /// Where the object is in the file.
    #[getter]
    fn address(&self) -> u64 {
        self.pointer.address
    }

    /// The part of the dataset that is meant, as a list of boxes. Each of them is an index for the dataset. None stands
    /// for all of it.
    #[getter]
    fn region<'py>(&self, py: Python<'py>) -> PyResult<Option<Vec<Bound<'py, PyTuple>>>> {
        let Some(region) = &self.pointer.region else { return Ok(None) };
        let Some(boxes) = boxes(region)? else { return Ok(None) };
        let slice = |side: std::ops::Range<u64>| PySlice::new(py, side.start as isize, side.end as isize, 1);
        boxes.into_iter().map(|sides| PyTuple::new(py, sides.into_iter().map(slice))).collect::<PyResult<_>>().map(Some)
    }

    /// What the heap of a file has for the part of the dataset.
    #[getter]
    fn _bytes<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.pointer.region.as_ref().map(|region| PyBytes::new(py, region))
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other.cast::<Reference>().is_ok_and(|other| {
            let other = other.get();
            other.pointer == self.pointer && Arc::ptr_eq(&other.file, &self.file)
        })
    }

    fn __hash__(&self) -> u64 {
        self.address()
    }

    fn __repr__(&self) -> String {
        let part = if self.pointer.region.is_some() { "a part of " } else { "" };
        format!("<Reference to {part}{:#x}>", self.address())
    }
}
