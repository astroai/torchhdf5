//! How things from Python become datasets and groups, in new files and in those that change.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList};

use super::value::{Value, known_kind};
use crate::datatype::Class;
use crate::{Codec, Datatype, Error, FillTime, Packing, Split, Type};

/// How somebody wants a dataset to be stored.
#[derive(Default)]
pub struct How<'py> {
    pub codec: Option<Codec>,
    pub chunks: Option<Bound<'py, PyAny>>,
    pub shuffle: Option<bool>,
    pub checksum: bool,
    /// Whether a dict is a table, and not a group.
    pub is_table: bool,
    pub kind: Option<Type>,
    pub most: Option<Vec<Option<usize>>>,
    pub fill: Option<Bound<'py, PyAny>>,
    pub forgets_order: bool,
    pub more: More,
}

/// What h5py has for new datasets apart from what everybody needs.
#[derive(Clone, Copy, Default)]
pub struct More {
    fill_time: FillTime,
    time: Option<u32>,
    /// How many places of floats stay, or how many bits whole numbers get. None stands for True.
    scale: Option<Option<i32>>,
}

impl How<'_> {
    pub fn packing(&self, kind: Type, shape: &[usize]) -> PyResult<Packing> {
        let split = match &self.chunks {
            None => Split::IfNeeded,
            Some(chunks) => match (chunks.cast::<PyBool>(), chunks.extract::<usize>()) {
                (Ok(chunks), _) => {
                    if chunks.is_true() {
                        Split::Usual
                    } else {
                        Split::IfNeeded
                    }
                }
                (_, Ok(rows)) => Split::Into(std::iter::once(rows).chain(shape.iter().skip(1).copied()).collect()),
                _ => Split::Into(chunks.extract()?),
            },
        };
        let fill = match &self.fill {
            Some(fill) => Some(Value::like(fill, &kind)?.with(|data, _| kind.fill(data))?),
            None => None,
        };
        let most = self.most.as_ref().map(|most| most.iter().map(|most| most.map(|most| most as u64)).collect());
        let How { codec, shuffle, checksum, forgets_order, more: More { fill_time, time, scale }, .. } = *self;
        let is_float = matches!(Datatype::parse(&kind.message())?.class, Class::Float(_));
        if is_float && scale == Some(None) {
            return Err(PyValueError::new_err("scaleoffset for floats is the number of decimal places that stay"));
        }
        let scale = scale.map(|scale| scale.unwrap_or(0));
        let (kind, parts) = (Some(kind), None);
        Ok(Packing { codec, split, shuffle, scale, checksum, most, kind, fill, parts, forgets_order, fill_time, time })
    }
}

/// A shape, which can be a single number. Its axes can be None where that means something.
pub fn axes<T: for<'a, 'py> FromPyObject<'a, 'py, Error = PyErr>>(shape: &Bound<'_, PyAny>) -> PyResult<Vec<T>> {
    match shape.extract::<T>() {
        Ok(length) if !shape.is_none() => Ok(vec![length]),
        _ => shape.try_iter()?.map(|length| length?.extract()).collect(),
    }
}

pub fn codec(name: Option<&str>, level: Option<i32>) -> PyResult<Option<Codec>> {
    let wrong = |most: i32| PyValueError::new_err(format!("the level goes from 0 to {most}"));
    match name {
        None if level.is_some() => Err(PyValueError::new_err("a level needs the name of a compression")),
        None => Ok(None),
        Some("gzip") => {
            let level = u8::try_from(level.unwrap_or(4)).ok().filter(|&level| level <= 9);
            Ok(Some(Codec::Gzip(level.ok_or_else(|| wrong(9))?)))
        }
        Some("zstd") => Ok(Some(Codec::Zstd(level.unwrap_or(3)))),
        Some("lz4") if level.is_some() => Err(PyValueError::new_err("lz4 has no levels")),
        Some("lz4") => Ok(Some(Codec::Lz4)),
        Some("lzf") if level.is_some() => Err(PyValueError::new_err("lzf has no levels")),
        Some("lzf") => Ok(Some(Codec::Lzf)),
        Some(name) => {
            let text = format!("there is no compression {name:?} for new files, only gzip, zstd, lz4 and lzf");
            Err(PyValueError::new_err(text))
        }
    }
}

/// A dataset that somebody wants, or rows for one.
pub struct New<'a> {
    /// Without elements, it is full of the fill value.
    pub value: Option<&'a Value>,
    pub shape: &'a [usize],
    pub packing: &'a Packing,
    /// The elements are rows for the end of the dataset, which begins with them if it is not there.
    pub is_append: bool,
}

/// Where new things go.
pub trait Place {
    /// Whether texts may get longer later. If not, short ones take less room.
    const HAS_LONG_TEXTS: bool;

    /// Makes a group.
    fn group(&self, py: Python<'_>, name: &str) -> PyResult<()>;

    /// Makes a dataset, or adds rows to it.
    fn dataset(&self, py: Python<'_>, name: &str, new: &New<'_>) -> PyResult<()>;
}

impl How<'_> {
    /// Writes something: a dataset, or a group for a dict.
    pub fn put(&self, to: &impl Place, name: &str, data: &Bound<'_, PyAny>, shape: Option<Vec<usize>>) -> PyResult<()> {
        let py = data.py();
        if !self.is_table
            && let Ok(parts) = data.cast::<PyDict>()
        {
            to.group(py, name)?;
            for (key, part) in parts {
                let Ok(key) = key.extract::<String>() else {
                    return Err(PyTypeError::new_err(format!("{key} is no name for a dataset")));
                };
                self.put(to, &format!("{}/{key}", name.trim_end_matches('/')), &part, None)?;
            }
            return Ok(());
        }
        self.put_dataset(to, name, data, shape, false)
    }

    /// Adds rows to a dataset. An empty list has no type, so it adds nothing.
    pub fn append(&self, to: &impl Place, name: &str, data: &Bound<'_, PyAny>) -> PyResult<()> {
        if data.cast::<PyList>().is_ok_and(|list| list.is_empty()) {
            return Ok(());
        }
        self.put_dataset(to, name, data, None, true)
    }

    fn put_dataset<P: Place>(
        &self,
        to: &P,
        name: &str,
        data: &Bound<'_, PyAny>,
        shape: Option<Vec<usize>>,
        is_append: bool,
    ) -> PyResult<()> {
        let known = self.kind.clone().map_or_else(|| known_kind(data), |kind| Ok(Some(kind)))?;
        let value = known.as_ref().map_or_else(|| Value::of(data), |kind| Value::like(data, kind))?;
        let shape = shape.unwrap_or_else(|| value.shape().to_vec());
        let kind = match known {
            Some(kind) => kind,
            None => value.with(|data, _| data.kind(P::HAS_LONG_TEXTS || is_append || self.most.is_some()))?,
        };
        let packing = &self.packing(kind, &shape)?;
        to.dataset(data.py(), name, &New { value: Some(&value), shape: &shape, packing, is_append })
    }

    /// Makes a dataset without elements.
    pub fn declare(&self, to: &impl Place, py: Python<'_>, name: &str, shape: &[usize]) -> PyResult<()> {
        let Some(kind) = self.kind.clone() else {
            return Err(PyTypeError::new_err("a dataset without data needs a dtype"));
        };
        let packing = &self.packing(kind, shape)?;
        to.dataset(py, name, &New { value: None, shape, packing, is_append: false })
    }
}

/// The same as [`codec`] with the arguments of h5py: the name of a compression, a level of gzip, True, or what the package
/// hdf5plugin has for it, which is the number of a filter and its options.
pub fn codec_of_h5py(name: Option<&Bound<'_, PyAny>>, more: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Codec>> {
    let Some(name) = name else {
        return match more {
            None => Ok(None),
            Some(_) => Err(PyValueError::new_err("compression_opts needs a compression")),
        };
    };
    let level = |more: Option<&Bound<'_, PyAny>>| {
        let more = more.map(|more| more.extract::<i32>().or_else(|_| more.get_item(0)?.extract()));
        // Some have no options at all.
        PyResult::Ok(more.transpose().unwrap_or(None))
    };
    if let Ok(name) = name.extract::<String>() {
        return codec(Some(&name), level(more)?);
    }
    if let Ok(is_wanted) = name.cast::<PyBool>() {
        return Ok(is_wanted.is_true().then_some(Codec::Gzip(4)));
    }
    match name.extract::<i32>() {
        Ok(level @ 0..=9) => codec(Some("gzip"), Some(level)),
        Ok(32000) => Ok(Some(Codec::Lzf)),
        Ok(32004) => Ok(Some(Codec::Lz4)),
        Ok(32015) => codec(Some("zstd"), level(more)?),
        Ok(number) => {
            let text = format!("filter {number} is not there for new datasets, only gzip, zstd, lz4 and lzf");
            Err(Error::Unsupported(text).into())
        }
        Err(_) => {
            let options = name.getattr_opt("compression_opts")?;
            match name.getattr_opt("compression")?.or(name.getattr_opt("filter_id")?) {
                Some(number) => codec_of_h5py(Some(&number), options.as_ref()),
                None => Err(PyTypeError::new_err("compression is the name of one, or a level of gzip")),
            }
        }
    }
}

/// What h5py also takes for a new dataset. Some of it changes nothing here.
pub fn more_of_h5py(options: Option<&Bound<'_, PyDict>>) -> PyResult<More> {
    const TUNING: [&str; 4] = ["rdcc_nbytes", "rdcc_nslots", "rdcc_w0", "allow_unknown_filter"];
    let More { mut fill_time, mut time, mut scale } = More::default();
    for (name, value) in options.into_iter().flatten() {
        let name: String = name.extract()?;
        match &name[..] {
            "track_times" => {
                if value.extract::<Option<bool>>()? == Some(true) {
                    let now = std::time::UNIX_EPOCH.elapsed();
                    time = now.ok().and_then(|now| now.as_secs().try_into().ok());
                }
            }
            "fill_time" => {
                fill_time = match value.extract::<Option<String>>()?.as_deref() {
                    None | Some("ifset") => FillTime::IfThere,
                    Some("alloc") => FillTime::Always,
                    Some("never") => FillTime::Never,
                    Some(_) => return Err(PyValueError::new_err("fill_time is \"alloc\", \"never\" or \"ifset\"")),
                }
            }
            "scaleoffset" => {
                scale = match value.cast::<PyBool>() {
                    Ok(value) => value.is_true().then_some(None),
                    Err(_) => value.extract::<Option<i32>>()?.map(Some),
                }
            }
            name if TUNING.contains(&name) => {}
            "external" | "efile_prefix" | "virtual_prefix" | "dcpl" | "dapl" | "lcpl" | "dcpl_id" => {
                if !value.is_none() {
                    return Err(Error::Unsupported(format!("{name} for new datasets")).into());
                }
            }
            _ => return Err(PyTypeError::new_err(format!("a dataset has no argument {name:?}"))),
        }
    }
    Ok(More { fill_time, time, scale })
}
