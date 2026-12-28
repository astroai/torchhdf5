//! Many datasets as if they were one.

use super::*;

/// Datasets one after the other on their first axis, as if they were one. All of them have the same type, and the same
/// length on all other axes.
///
/// `sources` are datasets, or paths of files that all have a dataset with this `name`. Files are opened when something of
/// them is wanted, so there can be more of them than a process may have open. `library` and the other choices are those
/// of `File`. The attributes are those of the first dataset, and `parts` says how many rows each of them has. If each file
/// has its own notes about what its numbers stand for, `Decoded` of the answer uses all of them.
///
/// ```python
/// images = h5.join(sorted(glob.glob("train-*.h5")), "images")
/// images[[70_000, 3, 12_345]]
/// ```
#[pyfunction]
#[pyo3(signature = (sources, name=None, library=Library::PyTorch, *, device=None, cache=true, other_files="folder",
                    fill_missing=false, while_written=false))]
#[allow(clippy::too_many_arguments)]
pub fn join(
    py: Python<'_>,
    sources: Bound<'_, PyAny>,
    name: Option<String>,
    library: Library,
    device: Option<Bound<'_, PyAny>>,
    cache: bool,
    other_files: &str,
    fill_missing: bool,
    while_written: bool,
) -> PyResult<PyDataset> {
    let folders = folders_of(None, None);
    let options = Options { cache, others: others_of(other_files)?, fill_missing, while_written, locks: true, folders };
    let sources: Vec<Bound<'_, PyAny>> = match sources.try_iter() {
        Ok(all) if !sources.is_instance_of::<PyString>() => all.collect::<PyResult<_>>()?,
        _ => return Err(PyTypeError::new_err(SOURCES)),
    };
    join_all(py, &sources, name, Goal::new(library, device)?, options)
}

const SOURCES: &str = "join takes a list of datasets, or a list of paths and the name of a dataset";

/// Joins the same datasets again, in another process.
#[pyfunction]
pub fn _join(
    py: Python<'_>,
    sources: Vec<Bound<'_, PyAny>>,
    name: Option<String>,
    aim: Aim<'_>,
    options: Choices,
) -> PyResult<PyDataset> {
    join_all(py, &sources, name, Goal::new(aim.0, aim.1)?, options_of(options))
}

pub fn join_all(
    py: Python<'_>,
    sources: &[Bound<'_, PyAny>],
    name: Option<String>,
    goal: Goal,
    options: Options,
) -> PyResult<PyDataset> {
    let (mut pieces, mut home) = (vec![], None);
    let (label, choices) = (name.as_deref().map(Arc::<str>::from), Arc::new(options.clone()));
    for source in sources {
        match (source.cast::<PyDataset>(), &label) {
            (Ok(dataset), None) => {
                home.get_or_insert_with(|| dataset.get().home.clone());
                pieces.push(Piece::Open(dataset.get().now()));
            }
            (Err(_), Some(name)) => match source.extract::<PathBuf>() {
                Ok(path) if !path.to_string_lossy().contains("://") => {
                    pieces.push(Piece::Closed { path, name: name.clone(), options: choices.clone() });
                }
                _ => {
                    let file = open_file(source, &options)?;
                    match py.detach(|| file.root().get(name))? {
                        Some(Object::Dataset(dataset)) => pieces.push(Piece::Open(dataset)),
                        _ => return Err(PyKeyError::new_err(name.to_string())),
                    }
                }
            },
            _ => return Err(PyTypeError::new_err(SOURCES)),
        }
    }
    let dataset = py.detach(|| Dataset::join(pieces))?;
    let home = home.unwrap_or_else(|| Arc::new(Home { source: py.None(), goal, options, file: dataset.file.clone() }));
    let sources = sources.iter().map(|source| source.clone().unbind()).collect();
    Ok(PyDataset::new(home, dataset, Way::Joined(Arc::new((sources, name)))))
}
