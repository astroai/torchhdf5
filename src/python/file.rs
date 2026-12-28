//! Files, which are groups with a place on a disk or elsewhere.

use super::*;

/// An HDF5 file.
///
/// `source` is a path, an address such as "s3://bucket/data.h5", the bytes of a file, or an object that is open for
/// reading. `library` says what tensors are made: "torch", "jax", "numpy", or None for arrays that any library can take.
/// `device` is where those of PyTorch are, such as "cuda".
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
/// has the file open. With `libver="latest"`, others can read a new file while it changes, see `share`. Other choices of h5py,
/// such as `rdcc_nbytes`, change nothing here.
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
        let goal = Goal::new(library, device)?;
        let (others, locks, folders) = (others_of(other_files)?, more.locks, more.folders.clone());
        let options = Options { cache, others, fill_missing, while_written, locks, folders };
        let file = if mode == Mode::Read {
            open_file(&source, &options)?
        } else {
            mode.open(&source, &more, &options, threads)?
        };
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

    /// "r" if the file is open to be read, and "r+" if it can change.
    #[getter]
    fn mode(this: PyRef<'_, Self>) -> &str {
        if this.as_super().group.file.can_change() { "r+" } else { "r" }
    }

    /// Writes what is in memory to the file, so that other programs see it.
    fn flush(slf: &Bound<'_, Self>) -> PyResult<()> {
        let file = slf.as_super().get().group.file.clone();
        Ok(slf.py().detach(|| file.flush())?)
    }

    /// Lets other programs read the file while it changes (SWMR), also those with the HDF5 library. They see what was written
    /// before the last `flush`. The file has to be made with `libver="latest"`.
    fn share(slf: &Bound<'_, Self>) -> PyResult<()> {
        let file = slf.as_super().get().group.file.clone();
        Ok(slf.py().detach(|| file.share())?)
    }

    /// Writes what is in memory to the file. After that, neither it nor its datasets can be used, and other programs can
    /// change it. It does nothing for a file that is open to be read, which closes when nobody uses it any more.
    fn close(slf: &Bound<'_, Self>) -> PyResult<()> {
        let file = slf.as_super().get().group.file.clone();
        Ok(slf.py().detach(|| file.close())?)
    }

    /// Whether it can be used, which it cannot after `close`.
    fn __bool__(slf: &Bound<'_, Self>) -> bool {
        let file = slf.as_super().get().group.file.clone();
        slf.py().detach(|| !file.is_closed())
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
        let is_new = match self {
            Mode::Add => !path.exists(),
            mode => mode != Mode::Change,
        };
        if self == Mode::First {
            check_new(&path)?;
        }
        let options = options.clone();
        let new = NewFile {
            replace: self == Mode::New,
            order: more.order,
            user_block: more.user_block,
            is_shared: more.is_shared,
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

/// The choices of h5py that mean something here.
struct More {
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
}

impl Default for More {
    fn default() -> Self {
        Self {
            while_written: false,
            locks: true,
            order: Order::default(),
            user_block: 0,
            is_shared: false,
            folders: folders_of(None, None),
        }
    }
}

impl More {
    /// The others say how h5py works, and not what comes out.
    fn of(options: &Bound<'_, PyDict>) -> PyResult<Self> {
        const TUNING: [&str; 11] = [
            "rdcc_nslots",
            "rdcc_nbytes",
            "rdcc_w0",
            "track_times",
            "page_buf_size",
            "min_meta_keep",
            "min_raw_keep",
            "alignment_threshold",
            "alignment_interval",
            "meta_block_size",
            "driver",
        ];
        let mut more = Self::default();
        for (name, value) in options {
            let name: String = name.extract()?;
            match &name[..] {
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
                "userblock_size" if value.is_none() => {}
                "userblock_size" => more.user_block = value.extract()?,
                name if TUNING.contains(&name) => {}
                _ => return Err(PyTypeError::new_err(format!("File has no argument {name:?}"))),
            }
        }
        Ok(more)
    }
}
