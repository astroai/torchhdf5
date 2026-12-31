//! Files, which are groups with a place on a disk or elsewhere.

use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyNotImplementedError;

use super::*;
use crate::Rule;
use crate::parts::{Kind, first_part, second_part};

/// An HDF5 file.
///
/// `source` is a path, an address such as "s3://bucket/data.h5", the bytes of a file, or an object that is open for
/// reading. `library` says what tensors are made: "torch", "jax", "numpy", or None for arrays that any library can take.
/// `device` is where those of PyTorch or JAX are, such as "cuda", or one of `jax.devices()`, or a sharding.
///
/// With the `mode` "r", the file stays as it is. "r+" can change it, "w" makes an empty file, also if there is one with
/// this name, "x" or "w-" makes one if there is none, and "a" makes one or changes the one that is there. Each change is
/// a single step for the file: a program that ends too early leaves it as it was before a change or after it. Rows that
/// share a chunk are in memory until `flush`, `close` or the end of the program. One program at a time can change a file,
/// and `threads` says how many of its threads pack chunks.
///
/// With `cache`, decoded chunks stay in memory for whoever wants another part of them. `keep_unpacked` says how many bytes
/// those of all files may take. `other_files` says which files this one may lead to:
/// those in its "folder", those "anywhere", or "never" any. With `fill_missing`, data in files that are missing has the
/// fill value, and otherwise it is an error. `efile_prefix` is a folder where files without any format are looked for
/// first, and `virtual_prefix` one for the files of virtual datasets.
///
/// It is an error to read a file that another program has open to write, because what is in it may be incomplete. With
/// `while_written` it can be read. h5py calls this `swmr`, which works as well. `locking=False` does not ask whether anybody
/// has the file open. With `libver="latest"`, others can read a new file while it changes, see `share`.
///
/// `fs_strategy`, `fs_persist`, `fs_threshold` and `fs_page_size` say how a new file uses its room, as in h5py, and
/// `alignment_threshold`, `alignment_interval` and `meta_block_size` where new things go. Other choices of h5py, such as
/// `rdcc_nbytes`, change nothing here.
///
/// A file can be in several parts of `memb_size` bytes. Then `source` has a place for their numbers, such as
/// "data-%05d.h5". With `driver="split"`, the numbers are in a file of their own: "data" is then in "data-m.h5" and "data-r.h5".
/// `meta_ext` and `raw_ext` change these ends. To read both, the path of the first one is enough.
#[pyclass(name = "File", module = "torchhdf5", frozen, extends = PyGroup)]
pub struct PyFile;

impl PyFile {
    pub fn of(group: PyGroup) -> PyClassInitializer<PyFile> {
        PyClassInitializer::from(group).add_subclass(PyFile)
    }
}

#[pymethods]
impl PyFile {
    #[new]
    #[pyo3(signature = (source, mode="r", library=Library::PyTorch, *, device=None, cache=true, other_files="folder",
                        fill_missing=false, while_written=false, threads=None, **options))]
    #[expect(clippy::too_many_arguments)]
    pub fn new(
        source: Bound<'_, PyAny>,
        mode: &str,
        library: Library,
        device: Option<Bound<'_, PyAny>>,
        #[pyo3(from_py_with = is_true)] cache: bool,
        other_files: &str,
        fill_missing: bool,
        while_written: bool,
        threads: Option<usize>,
        options: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<PyClassInitializer<PyFile>> {
        let mode = Mode::of(mode)?;
        let more = options.map_or_else(|| Ok(More::default()), More::of)?;
        let while_written = while_written || more.while_written;
        let source = more.place(source)?;
        let goal = Goal::new(library, device)?;
        let (others, locks, folders) = (others_of(other_files)?, more.locks, more.folders.clone());
        let options = Options { cache, others, fill_missing, while_written, locks, folders, rule: more.rule };
        let file = if mode == Mode::Read {
            open_file(source.py(), Given::of(&source)?, &options)?
        } else {
            mode.open(&source, &more, &options, threads)?
        };
        match (file.store.parts(), &more) {
            (Some(Kind::Family(own)), More { part: Some(size), .. }) if size != own => {
                return Err(PyOSError::new_err(format!("the parts of this file have {own} bytes, and not {size}")));
            }
            (Some(Kind::Split(split)), More { ends: Some([_, end]), .. })
                if !split.parts.iter().any(|(_, name)| *name == name_in_split("%s", end)) =>
            {
                let text = format!("this file says that its numbers are in {:?}, and not in {end:?}", split.parts[1].1);
                return Err(PyOSError::new_err(text));
            }
            _ => {}
        }
        let group = file.root();
        let home = Arc::new(Home { source: source.unbind(), goal, options, file });
        Ok(PyFile::of(PyGroup { home, group, way: Way::Name("/".into()) }))
    }

    /// The path, or None if the file is only in memory.
    #[getter]
    fn filename(this: PyRef<'_, Self>) -> Option<String> {
        this.as_super().group.file.path().map(|path| path.to_string_lossy().into_owned())
    }

    /// So many bytes are in front of it, with which everybody can do what they want.
    #[getter]
    fn userblock_size(this: PyRef<'_, Self>) -> u64 {
        this.as_super().group.file.store.base()
    }

    /// How many bytes it has, with those in front of it.
    #[getter]
    fn _size(this: PyRef<'_, Self>) -> u64 {
        this.as_super().group.file.store.source().size()
    }

    /// How it uses its room: the strategy, whether it has lists of free parts, how long these are at least, and how long its
    /// pages are.
    #[getter]
    fn _habit(slf: &Bound<'_, Self>) -> PyResult<(u8, bool, u64, u64)> {
        let file = slf.as_super().get().group.file.clone();
        let habit = away(slf.py(), || file.habit())?;
        Ok((habit.strategy as u8, habit.has_lists, habit.least, habit.page))
    }

    /// How many bytes of it are free, as far as somebody knows.
    #[getter]
    fn _free_room(slf: &Bound<'_, Self>) -> PyResult<u64> {
        let file = slf.as_super().get().group.file.clone();
        away(slf.py(), || file.free_room())
    }

    /// "r" if the file is open to be read, and "r+" if it can change.
    #[getter]
    fn mode(this: PyRef<'_, Self>) -> &str {
        if this.as_super().group.file.can_change() { "r+" } else { "r" }
    }

    /// Writes what is in memory to the file, so that other programs see it.
    fn flush(slf: &Bound<'_, Self>) -> PyResult<()> {
        let file = slf.as_super().get().group.file.clone();
        away(slf.py(), || file.flush())
    }

    /// Lets other programs read the file while it changes (SWMR), also those with the HDF5 library. They see what was written
    /// before the last `flush`. The file has to be made with `libver="latest"`.
    fn share(slf: &Bound<'_, Self>) -> PyResult<()> {
        let file = slf.as_super().get().group.file.clone();
        away(slf.py(), || file.share())
    }

    /// Writes what is in memory to the file, and closes it. After that, neither it nor its datasets can be used, and other
    /// programs can change it. Tensors that it has given out stay as they are.
    fn close(slf: &Bound<'_, Self>) -> PyResult<()> {
        let file = slf.as_super().get().group.file.clone();
        away(slf.py(), || file.close())
    }

    /// Whether it can be used, which it cannot after `close`.
    fn __bool__(slf: &Bound<'_, Self>) -> bool {
        !slf.as_super().get().group.file.is_closed()
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    fn __exit__(slf: &Bound<'_, Self>, _kind: Py<PyAny>, _error: Py<PyAny>, _trace: Py<PyAny>) -> PyResult<()> {
        Self::close(slf)
    }
}

/// What somebody wants to do with a file.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Read,
    Change,
    /// Make one if there is none, or change the one that is there.
    Add,
    /// Make one, also if there is one.
    New,
    /// Make one, unless there is one.
    First,
}

impl Mode {
    fn of(name: &str) -> PyResult<Self> {
        Ok(match name {
            "r" => Mode::Read,
            "r+" => Mode::Change,
            "a" => Mode::Add,
            "w" => Mode::New,
            "w-" | "x" => Mode::First,
            "torch" | "jax" | "numpy" => {
                let text = format!("{name:?} is no mode. File(path, library={name:?}) makes such tensors");
                return Err(PyValueError::new_err(text));
            }
            _ => {
                let text = format!("mode is \"r\", \"r+\", \"a\", \"w\", \"w-\" or \"x\", not {name:?}");
                return Err(PyValueError::new_err(text));
            }
        })
    }

    /// Opens a file to change it.
    fn open(
        self,
        source: &Bound<'_, PyAny>,
        more: &More,
        options: &Options,
        threads: Option<usize>,
    ) -> PyResult<Arc<File>> {
        let path = source.extract::<PathBuf>().ok().filter(|path| !path.to_string_lossy().contains("://"));
        let Some(path) = path else {
            return Err(PyTypeError::new_err("only a file with a path can be changed"));
        };
        let path = std::path::absolute(path)?;
        let first = first_part(&path);
        let first = first.as_deref().unwrap_or(&path);
        let is_new = match self {
            Mode::Add => !first.exists(),
            mode => mode != Mode::Change,
        };
        let split = more.ends.as_ref().map(|ends| ends.each_ref().map(|end| name_in_split("%s", end)));
        if self == Mode::First {
            check_new(first)?;
            let second = split.as_ref().map(|names| second_part(&path, names)).transpose();
            second.map_err(|error| of_system(&path, error))?.map_or(Ok(()), |second| check_new(&second))?;
        }
        let options = options.clone();
        let new = NewFile {
            replace: self == Mode::New,
            order: more.order,
            user_block: more.user_block,
            // The library lets nobody read a file in parts while it changes, and takes older structures too.
            is_shared: more.is_shared && more.ends.is_none() && !more.is_family,
            part: more.part.or(more.is_family.then_some(USUAL_PART)),
            split,
            habit: more.habit,
        };
        let open = || {
            if is_new {
                File::create(&path, &new, options, threads)
            } else {
                File::open_or_start(&path, &new, options, threads)
            }
        };
        source.py().detach(open).map_err(|error| of_system(&path, error))
    }
}

/// It is an error if there is a file with this name.
pub fn check_new(path: &Path) -> PyResult<()> {
    if path.exists() {
        return Err(PyFileExistsError::new_err((libc::EEXIST, "File exists", path.as_os_str().to_os_string())));
    }
    Ok(())
}

/// How many bytes h5py puts into each part of a family.
const USUAL_PART: u64 = (1 << 31) - 1;

/// The choices of h5py that mean something here.
struct More {
    /// The file is in several parts, and each of them has so many bytes.
    is_family: bool,
    part: Option<u64>,
    /// The structures are in a file whose name has this end, and the numbers in one with another end.
    ends: Option<[String; 2]>,
    /// Another program may be writing the file.
    while_written: bool,
    /// The system says which program changes a file.
    locks: bool,
    /// A new file knows in which order its first links were made.
    order: Order,
    /// A new file has so many bytes in front of it.
    user_block: u64,
    /// Others can read a new file while it changes.
    is_shared: bool,
    /// Where to look first for the other files of a dataset.
    folders: Folders,
    /// How a new file uses its room.
    habit: Habit,
    /// Where new things go.
    rule: Rule,
}

impl Default for More {
    fn default() -> Self {
        Self {
            is_family: false,
            part: None,
            ends: None,
            while_written: false,
            locks: true,
            order: Order::default(),
            user_block: 0,
            is_shared: false,
            folders: folders_of(None, None),
            habit: Habit::default(),
            rule: Rule::default(),
        }
    }
}

/// A number of bytes, which cannot be larger than any file.
fn bytes_of(name: &str, value: &Bound<'_, PyAny>, least: u64) -> PyResult<u64> {
    value
        .extract()
        .ok()
        .filter(|size| (least..=1 << 48).contains(size))
        .ok_or_else(|| PyValueError::new_err(format!("{name} is a number of bytes, from {least} on")))
}

/// How a file uses its room, by the names that h5py has for it.
fn strategy_of(name: &str) -> PyResult<Strategy> {
    let place = ["fsm", "page", "aggregate", "none"].iter().position(|known| *known == name);
    place.map(|place| Strategy::ALL[place]).ok_or_else(|| {
        PyValueError::new_err(format!("fs_strategy is \"fsm\", \"page\", \"aggregate\" or \"none\", not {name:?}"))
    })
}

impl More {
    /// The others say how h5py works, and not what comes out.
    fn of(options: &Bound<'_, PyDict>) -> PyResult<Self> {
        const TUNING: [&str; 7] =
            ["rdcc_nslots", "rdcc_nbytes", "rdcc_w0", "track_times", "page_buf_size", "min_meta_keep", "min_raw_keep"];
        let mut more = Self::default();
        let driver = options.get_item("driver")?.filter(|driver| !driver.is_none());
        let driver = driver.map(|driver| driver.extract::<String>()).transpose()?;
        match driver.as_deref() {
            None | Some("sec2" | "stdio" | "core" | "ros3") => {}
            Some("family") => more.is_family = true,
            Some("split") => more.ends = Some(["-m.h5".into(), "-r.h5".into()]),
            Some(other) => return Err(PyNotImplementedError::new_err(format!("the driver {other:?}"))),
        }
        for (name, value) in options {
            let name: String = name.extract()?;
            match &name[..] {
                "driver" => {}
                "memb_size" if more.ends.is_none() => {
                    let size = value.extract::<Option<u64>>()?.filter(|&size| size > 0);
                    (more.is_family, more.part) = (true, size);
                }
                "meta_ext" | "raw_ext" if more.ends.is_some() => {
                    if let Some(ends) = &mut more.ends {
                        ends[usize::from(name == "raw_ext")] = value.extract()?;
                    }
                }
                "swmr" => more.while_written = value.is_truthy()?,
                "locking" => more.locks = !["false", "False"].contains(&&*value.str()?.to_cow()?),
                "libver" if value.is_none() => {}
                "libver" => {
                    // The first one of two is the oldest that has to read the file.
                    let first = if value.is_instance_of::<PyString>() { value } else { value.get_item(0)? };
                    more.is_shared = !matches!(&*first.str()?.to_cow()?, "earliest" | "v108");
                }
                "efile_prefix" => more.folders.raw = folders_of(value.extract()?, None).raw,
                "virtual_prefix" => more.folders.virtuals = folders_of(None, value.extract()?).virtuals,
                "track_order" => more.order = order_of(value.extract()?),
                "fs_strategy" | "fs_page_size" | "userblock_size" | "meta_block_size" if value.is_none() => {}
                "alignment_threshold" => more.rule.long = value.extract()?,
                "alignment_interval" => more.rule.unit = bytes_of(&name, &value, 1)?,
                // The usual size asks for nothing.
                "meta_block_size" => more.rule.block = Some(bytes_of(&name, &value, 0)?).filter(|&size| size > 2048),
                "fs_strategy" => more.habit.strategy = strategy_of(&value.extract::<String>()?)?,
                "fs_persist" => more.habit.has_lists = value.is_truthy()?,
                "fs_threshold" => more.habit.least = value.extract()?,
                "fs_page_size" => more.habit.page = value.extract()?,
                "userblock_size" => more.user_block = value.extract()?,
                name if TUNING.contains(&name) => {}
                _ => return Err(PyTypeError::new_err(format!("File has no argument {name:?}"))),
            }
        }
        Ok(more)
    }

    /// The path with the structures, if the numbers are in another file.
    fn place<'py>(&self, source: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let Some([end, _]) = &self.ends else { return Ok(source) };
        let path = source.extract::<PathBuf>()?;
        let name =
            path.to_str().ok_or_else(|| PyValueError::new_err("a path for `driver=\"split\"` has to be text"))?;
        name_in_split(name, end).into_bound_py_any(source.py())
    }
}

/// The name of a part, from the name of the whole and what the caller says about the part: its end, or all of it with a
/// place for the other name.
fn name_in_split(whole: &str, part: &str) -> String {
    if part.contains("%s") { part.replacen("%s", whole, 1) } else { format!("{whole}{part}") }
}
