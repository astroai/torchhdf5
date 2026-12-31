//! Everything that is in some groups, or many datasets at once.

use super::*;
use crate::Values;

/// How many threads read these.
pub fn threads_for(py: Python<'_>, datasets: &[Dataset], threads: Option<usize>) -> Option<usize> {
    let bytes = datasets.iter().map(|dataset| dataset.about.bytes()).fold(0, u64::saturating_add);
    threads.or_else(|| give::is_worker(py, bytes as usize).then_some(1))
}

/// What `load` should bring: all of a group, or what is at a path in it.
pub struct Wanted {
    pub home: Arc<Home>,
    pub group: Group,
    pub path: Option<String>,
    /// The file, for a message about one of many.
    pub place: Option<PathBuf>,
}

impl Wanted {
    fn find(&self) -> Result<Option<Object>, Error> {
        let Some(path) = &self.path else { return Ok(Some(Object::Group(self.group.clone()))) };
        self.group.get(path).map_err(|error| match &self.place {
            Some(place) => error.at(place.display()),
            None => error,
        })
    }

    fn is_not(&self, is_datatype: bool) -> PyErr {
        let path = self.path.clone().unwrap_or_default();
        if is_datatype {
            return PyTypeError::new_err(format!("{path} is no dataset and no group"));
        }
        match &self.place {
            Some(place) => Error::Missing(format!("{}: there is no {path}", place.display())).into(),
            None => PyKeyError::new_err(path),
        }
    }
}

/// What several [`Wanted`] lead to.
#[derive(Hash)]
pub struct Everything {
    objects: Vec<Object>,
    /// For each of them, what is in it if it is a group.
    inside: Vec<Found>,
    /// All datasets of all of them, and the number of the [`Wanted`] to which each belongs.
    datasets: Vec<Dataset>,
    owners: Vec<usize>,
    /// The attribute of the first file that somebody wants too.
    note: Vec<Part>,
}

impl Everything {
    /// If there is nothing at a path, the answer is the number of this one, and whether there is a datatype.
    fn find(all: &[Wanted], note: Option<&str>) -> Result<Result<Self, (usize, bool)>, Error> {
        let attributes = all[0].group.file.root().attributes();
        let note = note.map(|name| attributes.get(name)).transpose()?.flatten().unwrap_or_default();
        let find = |i: usize| all[i].find();
        let is_one_file = all.iter().all(|one| Arc::ptr_eq(&one.group.file, &all[0].group.file));
        let found = if is_one_file { all[0].group.file.each(all.len(), find) } else { for_files(all.len(), find) };
        let mut objects = vec![];
        for (i, object) in found?.into_iter().enumerate() {
            match object {
                Some(object @ (Object::Group(_) | Object::Dataset(_))) => objects.push(object),
                other => return Ok(Err((i, other.is_some()))),
            }
        }
        let walk = |i: usize| match &objects[i] {
            Object::Group(group) => group.walk_all(),
            _ => Ok(<_>::default()),
        };
        let inside: Vec<Found> = for_files(objects.len(), walk)?;
        let (mut datasets, mut owners) = (vec![], vec![]);
        for (i, (object, (found, _))) in objects.iter().zip(&inside).enumerate() {
            for object in std::iter::once(object).chain(found.iter().map(|one| &one.1)) {
                if let Object::Dataset(dataset) = object {
                    datasets.push(dataset.clone());
                    owners.push(i);
                }
            }
        }
        Ok(Ok(Self { objects, inside, datasets, owners, note }))
    }

    /// If all of this is the same as `before`, but some datasets are longer now, they stay as long as they were. So a program
    /// that adds rows all the time does not change what is wanted of the file.
    fn no_longer_than(mut self, before: Option<&(u64, Vec<Dataset>)>) -> Self {
        if let Some((print, datasets)) = before
            && *print == steady::print(&self)
            && self.datasets.iter().zip(datasets).all(|(now, before)| now.about.has_all_of(&before.about))
        {
            self.datasets.clone_from(datasets);
        }
        self
    }
}

/// Everything that belongs to these objects, in memory: what `dataset[...]` is for a dataset, and a dict for a group.
/// Many small datasets are read at the same time. All that comes from one file is of the same version of it.
pub fn load_whole<'py>(py: Python<'py>, wanted: &[Wanted], threads: Option<usize>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    Ok(load_noted(py, wanted, None, threads)?.0)
}

/// The same with a text that is an attribute of the first file, if it has one with this name.
fn load_noted<'py>(
    py: Python<'py>,
    wanted: &[Wanted],
    note: Option<&str>,
    threads: Option<usize>,
) -> PyResult<(Vec<Bound<'py, PyAny>>, Option<String>)> {
    let Some(first) = wanted.first() else { return Ok((vec![], None)) };
    let stores: Vec<_> = wanted.iter().map(|one| &one.group.file.store).collect();
    let mut brought = None;
    // This takes turns with other threads, which may wait for us to change a file of our own.
    if first.home.goal.device(py).is_some() && !stores.iter().any(|store| store.can_change()) {
        let bring = || {
            let found = away(py, || Everything::find(wanted, note));
            Ok(found.map(|found| {
                found.map(|all| {
                    let values = bring_all(py, wanted, &all, threads);
                    (all, values)
                })
            }))
        };
        brought = Store::look_once(&stores, bring).transpose()?.transpose()?;
    }
    // Where there is no GPU. If the file has changed meanwhile, everything comes into the memory of this computer first.
    let found = match brought {
        Some(brought) => brought,
        None => {
            let mut before = None;
            let load = || {
                let all = match Everything::find(wanted, note)? {
                    Ok(all) => all.no_longer_than(before.as_ref()),
                    Err(missing) => return Ok(Err(missing)),
                };
                // The first look does not need it.
                if stores.iter().any(|store| store.lasting().is_none()) {
                    before = Some((steady::print(&all), all.datasets.clone()));
                }
                let threads = Python::attach(|py| threads_for(py, &all.datasets, threads));
                let parts = load_many(&all.datasets, threads)?;
                Ok(Ok((all, parts)))
            };
            away(py, || Store::look_at_all(&stores, load, steady::print))?.map(|(all, parts)| {
                let values = give_all(py, wanted, &all, parts);
                (all, values)
            })
        }
    };
    let (Everything { objects, inside, note, .. }, values) =
        found.map_err(|(i, is_datatype)| wanted[i].is_not(is_datatype))?;
    let mut values = values?.into_iter();
    let mut next = || values.next().ok_or_else(|| PyErr::from(Error::Internal("a dataset is missing".into())));
    let mut answers = vec![];
    for (object, (found, others)) in objects.iter().zip(inside) {
        if let Object::Dataset(_) = object {
            answers.push(next()?);
            continue;
        }
        let whole = PyDict::new(py);
        let mut groups = HashMap::from([(String::new(), whole.clone())]);
        // Only a damaged file has a slash in a name.
        let place = |groups: &HashMap<String, Bound<'py, PyDict>>, path: &str| match path.rsplit_once('/') {
            Some((group, name)) if groups.contains_key(group) => (groups[group].clone(), name.to_string()),
            _ => (whole.clone(), path.to_string()),
        };
        let mut known = HashMap::new();
        let mut later = others.iter().peekable();
        for (i, (path, object)) in found.into_iter().enumerate() {
            // The other names get their places in the order of the file, before their values are known.
            while let Some(again) = later.next_if(|again| again.before <= i) {
                let (group, name) = place(&groups, &again.path);
                group.set_item(name, py.None())?;
            }
            let (group, name) = place(&groups, &path);
            match object {
                Object::Datatype(_) => {}
                Object::Group(_) => {
                    let dict = PyDict::new(py);
                    group.set_item(name, &dict)?;
                    groups.insert(path, dict);
                }
                Object::Dataset(dataset) => {
                    let value = next()?;
                    group.set_item(name, &value)?;
                    if !others.is_empty() {
                        known.insert(dataset.about.address, value);
                    }
                }
            }
        }
        for again in &others {
            let (group, name) = place(&groups, &again.path);
            if let Some(value) = known.get(&again.address) {
                group.set_item(name, value)?;
            } else if group.contains(&name)? {
                group.del_item(name)?;
            }
        }
        answers.push(whole.into_any());
    }
    let note = match &note[..] {
        [Part { values: Values::Texts(texts), .. }] => {
            texts.get(0).map(|text| String::from_utf8_lossy(text).into_owned())
        }
        _ => None,
    };
    Ok((answers, note))
}

/// What is at a path of a file, in memory, and a text that is an attribute of the file, or None. Both are of the same version.
#[pyfunction]
pub fn _load_noted<'py>(
    py: Python<'py>,
    file: PyRef<'py, PyGroup>,
    path: Option<String>,
    note: &str,
    threads: Option<usize>,
) -> PyResult<(Bound<'py, PyAny>, Option<String>)> {
    let (mut found, note) = load_noted(py, &[file.want(path)], Some(note), threads)?;
    Ok((found.remove(0), note))
}

/// Datasets for a GPU come into the memory of this computer up to so many bytes at a time.
const AT_ONCE: u64 = 256 << 20;

/// What was read of all datasets, as tensors.
pub fn give_all<'py>(
    py: Python<'py>,
    wanted: &[Wanted],
    all: &Everything,
    parts: Vec<Vec<Part>>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let mut to = Delivery::new(py, &wanted[0].home.goal);
    let numbers = 0..all.datasets.len();
    let values =
        numbers.zip(parts).map(|(i, parts)| give_one(&mut to, wanted, all, i, parts)).collect::<PyResult<_>>()?;
    to.finish()?;
    Ok(values)
}

pub fn give_one<'py>(
    to: &mut Delivery<'py>,
    wanted: &[Wanted],
    all: &Everything,
    i: usize,
    parts: Vec<Part>,
) -> PyResult<Bound<'py, PyAny>> {
    let dataset = &all.datasets[i];
    let refer = |pointer| Reference::new(&wanted[all.owners[i]].home, &dataset.file, pointer);
    match dataset.about.space.is_null {
        true => Ok(to.py.None().into_bound(to.py)),
        false => give(to, parts, dataset.about.shape().is_empty(), &refer),
    }
}

/// All datasets for a GPU: the large ones while they are read, and the others in groups.
pub fn bring_all<'py>(
    py: Python<'py>,
    wanted: &[Wanted],
    all: &Everything,
    threads: Option<usize>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let datasets = &all.datasets;
    let threads = threads_for(py, datasets, threads);
    let mut to = Delivery::new(py, &wanted[0].home.goal);
    let mut answers: Vec<Option<Bound<'py, PyAny>>> = vec![None; datasets.len()];
    let load = |to: &mut Delivery<'py>, numbers: Range<usize>, answers: &mut [Option<Bound<'py, PyAny>>]| {
        let numbers: Vec<usize> = numbers.filter(|&i| answers[i].is_none()).collect();
        let some: Vec<Dataset> = numbers.iter().map(|&i| datasets[i].clone()).collect();
        for (i, parts) in numbers.into_iter().zip(away(py, || load_many(&some, threads))?) {
            answers[i] = Some(give_one(to, wanted, all, i, parts)?);
        }
        PyResult::Ok(())
    };
    let (mut start, mut bytes) = (0, 0);
    for (i, dataset) in datasets.iter().enumerate() {
        let shape: Vec<usize> = dataset.about.shape().iter().map(|&length| length as usize).collect();
        if dataset.about.is_plain() {
            let ask = Ask { column: 0, dtype: None };
            answers[i] = to.bring(dataset, &[whole(dataset.about.shape())], &shape, &[ask], threads)?;
        }
        let own = if answers[i].is_some() { 0 } else { dataset.about.bytes() };
        if bytes > 0 && bytes + own > AT_ONCE {
            load(&mut to, start..i, &mut answers)?;
            (start, bytes) = (i, 0);
        }
        bytes += own;
    }
    load(&mut to, start..datasets.len(), &mut answers)?;
    to.finish()?;
    answers.into_iter().map(|one| one.ok_or_else(|| Error::Internal("a dataset is missing".into()).into())).collect()
}

/// So many files are open at the same time, at most.
const FILES: usize = 64;

/// The same dataset or group of many files, all of it in memory, as a list.
#[pyfunction]
#[pyo3(signature = (paths, name, library, *, device=None, cache=true, other_files="folder", fill_missing=false,
                    while_written=false, threads=None))]
#[allow(clippy::too_many_arguments)]
pub fn _load_files<'py>(
    py: Python<'py>,
    paths: Vec<Bound<'py, PyAny>>,
    name: &str,
    library: Library,
    device: Option<Bound<'py, PyAny>>,
    cache: bool,
    other_files: &str,
    fill_missing: bool,
    while_written: bool,
    threads: Option<usize>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let folders = folders_of(None, None);
    let others = others_of(other_files)?;
    let options = Options { cache, others, fill_missing, while_written, folders, ..Options::default() };
    let mut answers = vec![];
    for paths in paths.chunks(FILES) {
        let places = paths.iter().map(|path| path.extract::<PathBuf>()).collect::<PyResult<Vec<_>>>()?;
        let open = |i: usize| File::open(&places[i], options.clone()).map(Some);
        let files = away(py, || for_files(places.len(), open))?;
        let mut wanted = vec![];
        for ((file, path), place) in files.into_iter().flatten().zip(paths).zip(places) {
            let (goal, options, group) = (Goal::new(library, device.clone())?, options.clone(), file.root());
            let home = Arc::new(Home { source: path.clone().unbind(), goal, options, file });
            let path = (!name.trim_matches('/').is_empty()).then(|| name.to_string());
            wanted.push(Wanted { home, group, path, place: Some(place) });
        }
        answers.extend(load_whole(py, &wanted, threads)?);
    }
    Ok(answers)
}
