//! Filters that are functions of Python.

use super::*;
use crate::filters::own::{self, Own};
use crate::{Class, Datatype, Error};

/// Functions that undo a filter, apply it, and prepare its options. Those that are missing cannot be done. The last one gets
/// the options that somebody wants, the type of the elements in words and as the message, and the shape of the chunks.
struct PyOwn {
    name: String,
    decode: Option<Py<PyAny>>,
    encode: Option<Py<PyAny>>,
    prepare: Option<Py<PyAny>>,
}

fn bytes_of(answer: &Bound<'_, PyAny>) -> PyResult<Vec<u8>> {
    match answer.cast::<PyBytes>() {
        Ok(bytes) => Ok(bytes.as_bytes().to_vec()),
        Err(_) => Ok(View::of(answer)?.bytes()?.to_vec()),
    }
}

impl PyOwn {
    fn failed(&self, error: &PyErr) -> Error {
        Error::File(format!("the filter {} failed: {error}", self.name))
    }

    fn cannot<T>(&self, what: &str) -> crate::Result<T> {
        Err(Error::Unsupported(format!("the filter {} has no function to {what} chunks", self.name)))
    }
}

impl Own for PyOwn {
    fn name(&self) -> &str {
        &self.name
    }

    fn undo(&self, options: &[u32], packed: &[u8], len: usize) -> crate::Result<Vec<u8>> {
        let Some(decode) = &self.decode else { return self.cannot("decode") };
        Python::attach(|py| {
            let options = PyTuple::new(py, options)?;
            bytes_of(decode.bind(py).call1((PyBytes::new(py, packed), options, len))?.as_any())
        })
        .map_err(|error| self.failed(&error))
    }

    fn apply(&self, options: &[u32], plain: &[u8]) -> crate::Result<Option<Vec<u8>>> {
        let Some(encode) = &self.encode else { return self.cannot("encode") };
        Python::attach(|py| {
            let answer = encode.bind(py).call1((PyBytes::new(py, plain), PyTuple::new(py, options)?))?;
            if answer.is_none() { Ok(None) } else { bytes_of(&answer).map(Some) }
        })
        .map_err(|error| self.failed(&error))
    }

    fn options(&self, options: &[u32], datatype: &[u8], chunk: &[u64]) -> crate::Result<Vec<u32>> {
        let Some(prepare) = &self.prepare else { return Ok(options.to_vec()) };
        let dtype = text_of(&Datatype::parse(datatype)?);
        Python::attach(|py| {
            let (options, chunk) = (PyTuple::new(py, options)?, PyTuple::new(py, chunk)?);
            list_of(&prepare.bind(py).call1((options, dtype, chunk, PyBytes::new(py, datatype)))?)
        })
        .map_err(|error: PyErr| Error::Argument(format!("the filter {} cannot be used here: {error}", self.name)))
    }

    fn can_undo(&self) -> bool {
        self.decode.is_some()
    }

    fn can_apply(&self) -> bool {
        self.encode.is_some()
    }
}

/// What NumPy calls a type: "<f4" for floats of 4 bytes, for example. What is no number, no text and no bytes is "|V", with
/// its size.
fn text_of(datatype: &Datatype) -> String {
    use crate::datatype::Order;
    let size = datatype.size;
    let sign = |order: &Order| match order {
        _ if size == 1 => "|",
        Order::Little => "<",
        _ => ">",
    };
    match &datatype.class {
        Class::Integer { order, is_signed, .. } => {
            format!("{}{}{size}", sign(order), if *is_signed { "i" } else { "u" })
        }
        Class::Float(float) => format!("{}f{size}", sign(&float.order)),
        Class::Text(_) => format!("|S{size}"),
        _ => format!("|V{size}"),
    }
}

/// The options of a filter. Each has 32 bits, and negative ones are what C makes of them.
pub fn list_of(options: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
    let number = |option: Bound<'_, PyAny>| {
        let number: i64 = option.extract()?;
        match u32::try_from(number).or_else(|_| i32::try_from(number).map(|number| number as u32)) {
            Ok(number) => Ok(number),
            Err(_) => Err(PyValueError::new_err(format!("{number} is no option of a filter, which has 32 bits"))),
        }
    };
    options.try_iter()?.map(|option| number(option?)).collect()
}

/// Teaches this process a filter, or makes it forget one if there are no functions. The answer is whether it knew one with this
/// number before.
#[pyfunction]
#[pyo3(signature = (number, name="", decode=None, encode=None, prepare=None))]
pub fn _register_filter(
    number: u16,
    name: &str,
    decode: Option<Py<PyAny>>,
    encode: Option<Py<PyAny>>,
    prepare: Option<Py<PyAny>>,
) -> bool {
    let filter = (decode.is_some() || encode.is_some())
        .then(|| Arc::new(PyOwn { name: name.into(), decode, encode, prepare }) as Arc<dyn Own>);
    own::register(number, filter).is_some()
}

/// Says which function looks for filters that nobody has registered. Its answer is None, or the arguments of
/// `_register_filter` behind the number.
#[pyfunction]
pub fn _search_filters(search: Py<PyAny>) {
    type Found = (String, Option<Py<PyAny>>, Option<Py<PyAny>>, Option<Py<PyAny>>);
    own::search_with(Box::new(move |number| {
        let found = Python::attach(|py| search.bind(py).call1((number,))?.extract::<Option<Found>>());
        let (name, decode, encode, prepare) = found.ok()??;
        Some(Arc::new(PyOwn { name, decode, encode, prepare }) as Arc<dyn Own>)
    }));
}

/// Whether chunks with a filter can be read, and whether they can be written.
#[pyfunction]
pub fn _knows_filter(py: Python<'_>, number: u16) -> (bool, bool) {
    if Filter::is_built_in(number) && Filter::is_written(number) {
        return (true, true);
    }
    let own = py.detach(|| own::find(number));
    let (can_undo, can_apply) = own.map_or((false, false), |own| (own.can_undo(), own.can_apply()));
    (can_undo || Filter::is_built_in(number), can_apply || Filter::is_written(number))
}
