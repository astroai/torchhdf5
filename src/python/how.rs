//! How things from Python become datasets and groups, in new files and in those that change.

use std::path::PathBuf;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyTuple};

use super::filter::list_of;
use super::value::{Value, known_kind};
use crate::datatype::Class;
use crate::file::Folders;
use crate::filters::{id, own};
use crate::outside::Part;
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
#[derive(Clone, Default)]
pub struct More {
    fill_time: FillTime,
    time: Option<u32>,
    /// How many places of floats stay, or how many bits whole numbers get. None stands for True.
    scale: Option<Option<i32>>,
    /// The parts of files without any format that get the elements.
    raw: Option<Vec<Part>>,
    /// Where to look first for other files.
    folders: Folders,
    allows_unknown: bool,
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
        let How { shuffle, checksum, forgets_order, .. } = *self;
        let (codec, More { fill_time, time, scale, raw, folders, allows_unknown }) =
            (self.codec.clone(), self.more.clone());
        if scale == Some(None) && matches!(Datatype::parse(&kind.message())?.class, Class::Float(_)) {
            return Err(PyValueError::new_err("scaleoffset for floats is the number of decimal places that stay"));
        }
        let scale = scale.map(|scale| scale.unwrap_or(0));
        let (kind, parts) = (Some(kind), None);
        Ok(Packing {
            codec,
            allows_unknown,
            split,
            shuffle,
            scale,
            checksum,
            most,
            kind,
            fill,
            parts,
            raw,
            folders,
            forgets_order,
            fill_time,
            time,
        })
    }
}

/// A shape, which can be a single number. Its axes can be None where that means something.
pub fn axes<T: for<'a, 'py> FromPyObject<'a, 'py, Error = PyErr>>(shape: &Bound<'_, PyAny>) -> PyResult<Vec<T>> {
    match shape.extract::<T>() {
        Ok(length) if !shape.is_none() => Ok(vec![length]),
        _ => shape.try_iter()?.map(|length| length?.extract()).collect(),
    }
}

fn codec_with_name(name: &str, level: Option<i32>) -> PyResult<Codec> {
    let wrong = |most: i32| PyValueError::new_err(format!("the level goes from 0 to {most}"));
    Ok(match name {
        "gzip" => {
            let level = u8::try_from(level.unwrap_or(4)).ok().filter(|&level| level <= 9);
            Codec::Gzip(level.ok_or_else(|| wrong(9))?)
        }
        "zstd" => Codec::Zstd(level.unwrap_or(3)),
        "lz4" | "lzf" if level.is_some() => return Err(PyValueError::new_err(format!("{name} has no levels"))),
        "lz4" => Codec::Lz4,
        "lzf" => Codec::Lzf,
        "bzip2" => Codec::Other(id::BZIP2, vec![positive(level.unwrap_or(9))?]),
        // The codecs of these are 2 for lz4 and 3 for zstd.
        "bitshuffle" if level.is_some() => return Err(PyValueError::new_err("bitshuffle-zstd has levels")),
        "bitshuffle" | "bitshuffle-lz4" => Codec::Other(id::BITSHUFFLE, vec![0, 2]),
        "bitshuffle-zstd" => Codec::Other(id::BITSHUFFLE, vec![0, 3, level.unwrap_or(3) as u32]),
        name => match (codec_of_blosc(name), own::id_of(name)) {
            // It sorts the bytes of numbers itself.
            (Some(codec), _) => Codec::Other(id::BLOSC, vec![0, 0, 0, 0, positive(level.unwrap_or(5))?, 1, codec]),
            (None, Some(id)) => Codec::Other(id, level.map(|level| level as u32).into_iter().collect()),
            (None, None) => {
                return Err(PyValueError::new_err(format!(
                    "there is no compression {name:?} for new files. There are gzip, zstd, lz4, lzf, szip, bzip2, \
                     bitshuffle, bitshuffle-zstd, blosc, blosc-zstd, blosc-zlib, blosc-snappy and those of `register_filter`"
                )));
            }
        },
    })
}

fn positive(level: i32) -> PyResult<u32> {
    u32::try_from(level).map_err(|_| PyValueError::new_err("a level is not negative"))
}

/// The number that blosc gives to a codec.
fn codec_of_blosc(name: &str) -> Option<u32> {
    match name {
        "blosc-blosclz" => Some(0),
        "blosc" | "blosc-lz4" => Some(1),
        "blosc-snappy" => Some(3),
        "blosc-zlib" => Some(4),
        "blosc-zstd" => Some(5),
        _ => None,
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

/// What h5py wants to hear for szip: "nn" for differences or "ec" for the numbers themselves, and how many of them a block
/// has. The numbers of the filter are fine too.
fn options_of_szip(options: &Bound<'_, PyAny>) -> PyResult<Vec<u32>> {
    let Ok((way, block)) = options.extract::<(String, u32)>() else {
        return list_of(options).map_err(|_| {
            PyValueError::new_err("the options of szip are (\"nn\" or \"ec\", an even count of numbers up to 32)")
        });
    };
    let way = match &way[..] {
        "ec" => 4,
        "nn" => 32,
        _ => return Err(PyValueError::new_err(format!("szip has the ways \"nn\" and \"ec\", and not {way:?}"))),
    };
    Ok(vec![way, block])
}

/// How somebody wants chunks to be packed: with the name of a compression, a level of gzip, True, the number of a filter, or
/// what the package hdf5plugin has for it. `more` is a level, or the options of the filter.
pub fn codec(name: Option<&Bound<'_, PyAny>>, more: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Codec>> {
    let Some(name) = name else {
        return match more {
            None => Ok(None),
            Some(_) => Err(PyValueError::new_err("a level needs a compression")),
        };
    };
    // The options of a filter are not negative in a file, so a negative level of zstd can come as a large number.
    let whole =
        |level: &Bound<'_, PyAny>| level.extract::<i32>().or_else(|_| level.extract::<u32>().map(|it| it as i32));
    let level = |more: Option<&Bound<'_, PyAny>>| match more.map(|more| (more, whole(more))) {
        None => Ok(None),
        Some((_, Ok(level))) => Ok(Some(level)),
        // It is the first of a list of options, which can be empty.
        Some((more, Err(_))) => more.try_iter()?.next().map(|first| whole(&first?)).transpose(),
    };
    if let Ok(name) = name.extract::<String>() {
        if name == "szip" {
            let options = more.map_or(Ok(vec![]), options_of_szip)?;
            return Ok(Some(Codec::Other(id::SZIP, options)));
        }
        return codec_with_name(&name, level(more)?).map(Some);
    }
    if let Ok(is_wanted) = name.cast::<PyBool>() {
        return Ok(is_wanted.is_true().then_some(Codec::Gzip(4)));
    }
    match name.extract::<i32>() {
        Ok(level @ 0..=9) => codec_with_name("gzip", Some(level)).map(Some),
        Ok(32000) => Ok(Some(Codec::Lzf)),
        Ok(32015) => codec_with_name("zstd", level(more)?).map(Some),
        Ok(number) => {
            let Ok(number) = u16::try_from(number) else {
                return Err(PyValueError::new_err(format!("{number} is no number of a filter")));
            };
            let options = more.map_or(Ok(vec![]), |more| match more.extract::<i64>() {
                Ok(_) => list_of(PyTuple::new(more.py(), [more])?.as_any()),
                Err(_) => list_of(more),
            })?;
            // Without options, this one writes everything as one block.
            Ok(Some(if number == id::LZ4 && options.iter().all(|&option| option == 0) {
                Codec::Lz4
            } else {
                Codec::Other(number, options)
            }))
        }
        Err(_) => {
            let options = name.getattr_opt("compression_opts")?;
            match name.getattr_opt("compression")?.or(name.getattr_opt("filter_id")?) {
                Some(number) => codec(Some(&number), options.as_ref()),
                None => Err(PyTypeError::new_err("compression is the name of one, or a level of gzip")),
            }
        }
    }
}

/// What h5py also takes for a new dataset. Some of it changes nothing here.
pub fn more_of_h5py(options: Option<&Bound<'_, PyDict>>) -> PyResult<More> {
    const TUNING: [&str; 3] = ["rdcc_nbytes", "rdcc_nslots", "rdcc_w0"];
    let mut more = More { folders: folders_of(None, None), ..More::default() };
    for (name, value) in options.into_iter().flatten() {
        let name: String = name.extract()?;
        match &name[..] {
            "track_times" => {
                if value.extract::<Option<bool>>()? == Some(true) {
                    let now = std::time::UNIX_EPOCH.elapsed();
                    more.time = now.ok().and_then(|now| now.as_secs().try_into().ok());
                }
            }
            "fill_time" => {
                more.fill_time = match value.extract::<Option<String>>()?.as_deref() {
                    None | Some("ifset") => FillTime::IfThere,
                    Some("alloc") => FillTime::Always,
                    Some("never") => FillTime::Never,
                    Some(_) => return Err(PyValueError::new_err("fill_time is \"alloc\", \"never\" or \"ifset\"")),
                }
            }
            "scaleoffset" => {
                more.scale = match value.cast::<PyBool>() {
                    Ok(value) => value.is_true().then_some(None),
                    Err(_) => value.extract::<Option<i32>>()?.map(Some),
                }
            }
            "allow_unknown_filter" => more.allows_unknown = value.extract::<Option<bool>>()?.unwrap_or(false),
            name if TUNING.contains(&name) => {}
            "external" => more.raw = parts_of(&value)?,
            "efile_prefix" => more.folders.raw = folders_of(value.extract()?, None).raw,
            "virtual_prefix" => more.folders.virtuals = folders_of(None, value.extract()?).virtuals,
            "dcpl" | "dapl" | "lcpl" | "dcpl_id" => {
                if !value.is_none() {
                    return Err(Error::Unsupported(format!("{name} for new datasets")).into());
                }
            }
            _ => return Err(PyTypeError::new_err(format!("a dataset has no argument {name:?}"))),
        }
    }
    Ok(more)
}

/// The files without any format that get the elements of a dataset: a single one, or a list of names, first bytes and how
/// many bytes there are. None stands for all that come, and for HDF5 that is the largest number.
fn parts_of(files: &Bound<'_, PyAny>) -> PyResult<Option<Vec<Part>>> {
    let name = |path: PathBuf| path.to_string_lossy().into_owned();
    if files.is_none() {
        return Ok(None);
    }
    if let Ok(path) = files.extract::<PathBuf>() {
        return Ok(Some(vec![Part { name: name(path), start: 0, bytes: None }]));
    }
    let mut parts = vec![];
    for part in files.try_iter()? {
        let Ok((path, start, bytes)) = part?.extract::<(PathBuf, u64, Option<u64>)>() else {
            return Err(PyTypeError::new_err(
                "external is the path of a file, or a list with (path, first byte, number of bytes or None) for each part",
            ));
        };
        parts.push(Part { name: name(path), start, bytes: bytes.filter(|&bytes| bytes != u64::MAX) });
    }
    Ok((!parts.is_empty()).then_some(parts))
}

/// Folders for other files. As in the HDF5 library, two variables of the system count more than what a program says.
pub fn folders_of(raw: Option<PathBuf>, virtuals: Option<PathBuf>) -> Folders {
    let folder = |name: &str, given: Option<PathBuf>| {
        let known = std::env::var_os(name).filter(|value| !value.is_empty() && value != ".");
        known.map(PathBuf::from).or(given)
    };
    Folders { raw: folder("HDF5_EXTFILE_PREFIX", raw), virtuals: folder("HDF5_VDS_PREFIX", virtuals) }
}
