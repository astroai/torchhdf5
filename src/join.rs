//! Datasets of the same kind one after the other on their first axis, as if they were one. Mostly each of them is in a
//! file of its own.

use std::collections::BTreeMap;
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;

use bolide_base::lock::Lock;
use bolide_base::slow::{is_very_slow, wait_for_all};
use bolide_base::{Array, Error, pool};

use crate::columns::{Column, Item};
use crate::dataset::{Ask, Dataset};
use crate::error::{Result, argument, unsupported};
use crate::file::{File, Object, Options};
use crate::look::share;
use crate::request::{Axis, List, Request, apart};
use crate::seal::Seals;
use crate::store::Store;
use crate::values::{Part, Texts, Values};

/// So many files stay open for one of these. Many systems allow no more than 256 for a process.
const MOST_OPEN: usize = 64;

/// One of the datasets.
pub enum Piece {
    Open(Dataset),
    /// Its file is opened when somebody wants something of it, so that there can be more of them than a process may have
    /// open.
    Closed {
        path: PathBuf,
        name: Arc<str>,
        options: Arc<Options>,
    },
}

pub(crate) struct Joined {
    pieces: Vec<Piece>,
    /// Where each of them ends on the first axis.
    ends: Vec<u64>,
    /// The shapes of their chunks.
    chunks: Vec<Option<Vec<u64>>>,
    /// Those that were opened last.
    open: Lock<Vec<(usize, Dataset)>>,
    /// The files of those that were open already.
    files: Vec<Arc<File>>,
}

impl Piece {
    pub fn open(&self) -> Result<Dataset> {
        match self {
            Piece::Open(dataset) => Ok(dataset.clone()),
            Piece::Closed { path, name, options } => {
                let file = File::open(path, Options::clone(options))?;
                match file.root().get(name).map_err(|error| error.at(path.display()))? {
                    Some(Object::Dataset(dataset)) => Ok(dataset),
                    Some(_) => argument(format!("{}: {name} is no dataset", path.display())),
                    None => Err(Error::Missing(format!("{}: there is no dataset {name}", path.display()))),
                }
            }
        }
    }
}

/// Calls `work` with every number below `n`, on more threads if it has to wait for files.
pub(crate) fn for_files<T: Send + Default>(n: usize, work: impl Fn(usize) -> Result<T> + Sync) -> Result<Vec<T>> {
    let mut found = vec![];
    // The first ones show how long that takes.
    for i in 0..n.min(2) {
        found.push(work(i)?);
    }
    let first = found.len();
    if is_very_slow() {
        found.extend(wait_for_all(n - first, share(|i| work(first + i)))?);
        return Ok(found);
    }
    found.resize_with(n, T::default);
    let places = found[first..].iter_mut().enumerate().collect();
    let work = |(i, place): (usize, &mut T)| {
        *place = work(first + i)?;
        Ok::<_, Error>(())
    };
    pool::run_each(places, pool::available(), share(work))?;
    Ok(found)
}

/// Why two datasets cannot be one.
fn difference(one: &Dataset, other: &Dataset) -> Option<String> {
    let (one, other) = (&one.about, &other.about);
    let inner = |shape: &[u64]| shape.get(1..).map(<[u64]>::to_vec);
    if other.space.is_null || other.shape().is_empty() {
        return Some("it has no axis on which one could follow another".into());
    }
    if inner(one.shape()) != inner(other.shape()) {
        return Some(format!("its shape is {:?}, and that of the first one is {:?}", other.shape(), one.shape()));
    }
    let names = |columns: &[Column]| columns.iter().map(|column| column.names.join("/")).collect::<Vec<_>>();
    if names(&one.columns) != names(&other.columns) {
        return Some(format!("it has the parts {:?}, not {:?}", names(&other.columns), names(&one.columns)));
    }
    let is_text = |item: &Item| matches!(item, Item::Text(_) | Item::LongText);
    let same = |(one, other): (&Column, &Column)| {
        one.shape().eq(other.shape())
            && one.labels == other.labels
            && match (&one.item, &other.item) {
                (Item::Number(one), Item::Number(other)) => one.dtype().ok() == other.dtype().ok(),
                (Item::List(_), Item::List(_)) => true,
                (one, other) => is_text(one) && is_text(other) || one == other,
            }
    };
    let types = || one.columns.iter().zip(&other.columns);
    types().find(|pair| !same(*pair)).map(|(one, other)| {
        let name = |column: &Column| match column.dtype() {
            Ok(dtype) => dtype.name().to_string(),
            Err(_) => format!("{:?}", column.item),
        };
        format!("its type is {}, and that of the first one is {}", name(other), name(one))
    })
}

impl Joined {
    /// The answer has the first one too.
    pub(crate) fn new(pieces: Vec<Piece>) -> Result<(Self, Dataset)> {
        let Some(first) = pieces.first() else { return argument("there are no datasets to join") };
        let first = first.open()?;
        let files = pieces.iter().filter_map(|piece| match piece {
            Piece::Open(dataset) => Some((Arc::as_ptr(&dataset.file), dataset.file.clone())),
            Piece::Closed { .. } => None,
        });
        let files = files.collect::<BTreeMap<_, _>>().into_values().collect();
        // An open file for each would be too many, so only the length stays.
        let open = Lock::new(vec![]);
        let known = for_files(pieces.len(), |i| {
            let piece = &pieces[i];
            let dataset = if i == 0 { first.clone() } else { piece.open()? };
            if let Some(text) = difference(&first, &dataset) {
                let file = dataset.file.path().map_or_else(String::new, |path| format!(" in {}", path.display()));
                return argument(format!("dataset {i}{file} does not fit the first one: {text}"));
            }
            let known = (dataset.about.shape()[0], dataset.about.chunks().map(<[u64]>::to_vec));
            let mut open = open.lock();
            if matches!(piece, Piece::Closed { .. }) && open.len() < MOST_OPEN {
                open.push((i, dataset));
            }
            Ok(known)
        })?;
        let (lengths, chunks): (Vec<u64>, Vec<_>) = known.into_iter().unzip();
        let mut all = 0u64;
        let ends = lengths.into_iter().map(|length| {
            all = all.saturating_add(length);
            all
        });
        Ok((Self { ends: ends.collect(), pieces, chunks, open, files }, first))
    }

    /// The files of which an answer has to be of one version. Any other has only one of the datasets, which looks at it.
    pub(crate) fn stores(&self) -> Vec<&Store> {
        self.files.iter().map(|file| &file.store).collect()
    }

    /// The shape of the chunks, if all of them have the same.
    pub(crate) fn chunks(&self) -> Option<&[u64]> {
        let first = self.chunks.first()?;
        self.chunks.iter().all(|chunks| chunks == first).then_some(first.as_deref()?)
    }

    /// Where each of them begins and ends, and how many rows its chunks have.
    pub(crate) fn spans(&self) -> impl Iterator<Item = (Range<u64>, u64)> {
        (0..self.ends.len()).map(|i| {
            let rows = self.chunks[i].as_ref().map_or(1, |shape| shape[0]);
            (self.start(i)..self.ends[i], rows)
        })
    }

    /// How many rows there are.
    pub(crate) fn len(&self) -> u64 {
        self.ends.last().copied().unwrap_or(0)
    }

    /// How many rows each of them has.
    pub(crate) fn lengths(&self) -> Vec<u64> {
        (0..self.ends.len()).map(|i| self.ends[i] - self.start(i)).collect()
    }

    fn start(&self, i: usize) -> u64 {
        if i == 0 { 0 } else { self.ends[i - 1] }
    }

    pub(crate) fn dataset(&self, i: usize, like: &Dataset) -> Result<Dataset> {
        let seal = match like.seal.as_deref() {
            Some(Seals::Each(all)) => all.get(i).cloned(),
            _ => None,
        };
        Ok(Dataset { seal, ..self.open(i, like)? })
    }

    fn open(&self, i: usize, like: &Dataset) -> Result<Dataset> {
        if let Piece::Open(dataset) = &self.pieces[i] {
            return Ok(dataset.clone());
        }
        {
            let mut open = self.open.lock();
            if let Some(at) = open.iter().position(|known| known.0 == i) {
                let known = open.remove(at);
                let dataset = known.1.clone();
                open.push(known);
                return Ok(dataset);
            }
        }
        let dataset = self.pieces[i].open()?;
        let length = self.ends[i] - self.start(i);
        if difference(like, &dataset).is_some() || dataset.about.shape()[0] != length {
            let path = dataset.file.path().unwrap_or(std::path::Path::new("")).display().to_string();
            return Err(Error::File(format!("{path} has changed since this dataset was made of it and others")));
        }
        let mut open = self.open.lock();
        open.push((i, dataset.clone()));
        let gone = (open.len() > MOST_OPEN).then(|| open.remove(0));
        drop(open);
        drop(gone);
        Ok(dataset)
    }

    /// What of which dataset these boxes want.
    fn split(&self, requests: &[Request]) -> BTreeMap<usize, Vec<Request>> {
        let mut parts: BTreeMap<usize, Vec<Request>> = BTreeMap::new();
        for request in requests {
            let Some(axis) = request.axes.first() else { continue };
            if request.count() == 0 {
                continue;
            }
            let mut at = 0;
            if let Some(starts) = &request.starts {
                self.split_pieces(request, starts, &mut parts);
                continue;
            }
            while at < axis.count() {
                let element = match axis {
                    Axis::Range { start, step, .. } => start + at as u64 * step,
                    Axis::List(list) => list[at].0,
                };
                let i = self.ends.partition_point(|&end| end <= element);
                let (start, end) = (self.start(i), self.ends[i]);
                let (part, first, next) = match axis {
                    Axis::Range { step, count, .. } => {
                        let here = (end - element).div_ceil(*step).min((count - at) as u64) as usize;
                        (Axis::Range { start: element - start, step: *step, count: here }, at, at + here)
                    }
                    Axis::List(list) => {
                        let next = at + list[at..].partition_point(|one| one.0 < end);
                        let (part, first) = tidy(list[at..next].iter().map(|one| (one.0 - start, one.1)).collect());
                        (part, first, next)
                    }
                };
                let mut wanted = request.clone();
                wanted.base += first * request.steps[0];
                wanted.axes[0] = part;
                parts.entry(i).or_default().push(wanted);
                at = next;
            }
        }
        parts
    }

    /// The same for a request with many boxes.
    fn split_pieces(&self, all: &Request, starts: &[(u64, usize)], parts: &mut BTreeMap<usize, Vec<Request>>) {
        let length = all.axes[0].count() as u64;
        let mut next = 0;
        while let Some(&piece) = starts.get(next) {
            let i = self.ends.partition_point(|&end| end <= piece.0);
            let (first, end) = (self.start(i), self.ends[i]);
            let count = starts[next..].partition_point(|piece| piece.0 + length <= end);
            if count == 0 {
                // It goes on in the next dataset.
                for (i, mut part) in self.split(&[all.piece(piece)]) {
                    parts.entry(i).or_default().append(&mut part);
                }
                next += 1;
                continue;
            }
            let here = starts[next..next + count].iter().map(|&(start, place)| (start - first, place)).collect();
            let (axes, steps) = (all.axes.clone(), all.steps.clone());
            parts.entry(i).or_default().push(Request { axes, base: all.base, steps, starts: Some(here) });
            next += count;
        }
    }

    /// Calls `read` with each dataset of which something is wanted, that part of it, and how many threads it can have.
    pub(crate) fn each(
        &self,
        like: &Dataset,
        requests: &[Request],
        threads: Option<usize>,
        read: impl Fn(&Dataset, &[Request], usize) -> Result<()> + Sync,
    ) -> Result<()> {
        let parts: Vec<(usize, Vec<Request>)> = self.split(requests).into_iter().collect();
        let threads = threads.unwrap_or_else(pool::available).max(1);
        let work = |i: usize, threads: usize| {
            let (piece, wanted) = &parts[i];
            read(&self.dataset(*piece, like)?, wanted, threads)
        };
        if like.file.store.is_waiting() {
            return wait_for_all(parts.len(), share(|i| work(i, 1))).map(drop);
        }
        if parts.len() < threads {
            return (0..parts.len()).try_for_each(|i| work(i, threads));
        }
        pool::try_run(parts.len(), threads, share(|i| work(i, 1)))
    }

    /// Reads columns that are not all numbers. What stands for a text or a list leads into the file where it is, so each
    /// dataset is read on its own, and all of it is put in order then.
    pub(crate) fn load(
        &self,
        like: &Dataset,
        requests: &[Request],
        shape: &[usize],
        asks: &[Ask],
        threads: Option<usize>,
    ) -> Result<Vec<Part>> {
        let requests = &apart(requests)[..];
        let found = Lock::new(vec![]);
        self.each(like, requests, threads, |dataset, wanted, threads| {
            let piece = Loaded::new(like, dataset, wanted, asks, threads)?;
            found.lock().push(piece);
            Ok(())
        })?;
        let found = std::mem::take(&mut *found.lock());
        if found.is_empty() {
            // Nothing of nothing has the right types as well.
            let mut none = like.about.shape().to_vec();
            none[0] = 0;
            return self.pieces[0].open()?.load(&[crate::dataset::whole(&none)], shape, asks, None);
        }
        put_together(like, &found, shape, asks)
    }
}

/// What came of one of several datasets.
#[derive(Default)]
pub(crate) struct Loaded {
    /// Where its elements go. The elements of the first one also go where nothing else does.
    pub places: Vec<usize>,
    pub parts: Vec<Part>,
    pub is_same_file: bool,
}

impl Loaded {
    pub(crate) fn new(
        like: &Dataset,
        dataset: &Dataset,
        wanted: &[Request],
        asks: &[Ask],
        threads: usize,
    ) -> Result<Self> {
        let places: Vec<usize> = wanted.iter().flat_map(places).collect();
        let compact: Vec<Request> = wanted.iter().map(compact).collect();
        let parts = dataset.load(&compact, &[places.len()], asks, Some(threads))?;
        Ok(Self { places, parts, is_same_file: Arc::ptr_eq(&dataset.file, &like.file) })
    }
}

/// The columns of a dataset that is made of others. If two have an element for the same place, the later one counts.
pub(crate) fn put_together(like: &Dataset, found: &[Loaded], shape: &[usize], asks: &[Ask]) -> Result<Vec<Part>> {
    let mut cuts = vec![(0, 0); shape.iter().product()];
    for (i, one) in found.iter().enumerate() {
        for (from, &place) in one.places.iter().enumerate() {
            cuts[place] = (i, from);
        }
    }
    let is_one_file = found.iter().all(|one| one.is_same_file);
    let columns = asks.iter().map(|ask| &like.about.columns[ask.column]);
    let parts = columns.enumerate().map(|(i, column)| {
        let count = column.count();
        let sources: Vec<&Values> = found.iter().map(|one| &one.parts[i].values).collect();
        let cuts: Vec<Cut> = cuts.iter().map(|&(from, at)| (from, at * count..(at + 1) * count)).collect();
        let shape: Vec<usize> = shape.iter().copied().chain(column.shape()).collect();
        Ok(Part { names: column.names.clone(), values: merge(&sources, &cuts, &shape, is_one_file)?, shape })
    });
    parts.collect()
}

/// Some elements of one of several sources.
type Cut = (usize, Range<usize>);

/// Puts elements of several sources one after the other.
fn merge(sources: &[&Values], cuts: &[Cut], shape: &[usize], is_one_file: bool) -> Result<Values> {
    let wrong = || unsupported("datasets whose lists have different types cannot be joined");
    match sources[0] {
        Values::Numbers(first) => {
            let dtype = first.dtype();
            let mut arrays = vec![];
            for source in sources {
                match source {
                    Values::Numbers(array) if array.dtype() == dtype => arrays.push(array.bytes()),
                    _ => return wrong(),
                }
            }
            let mut all = Array::new(dtype, shape)?;
            let mut out = all.bytes_mut();
            for (from, range) in cuts {
                let bytes = &arrays[*from][range.start * dtype.size()..range.end * dtype.size()];
                let (now, later) = out.split_at_mut(bytes.len());
                now.copy_from_slice(bytes);
                out = later;
            }
            Ok(Values::Numbers(all))
        }
        Values::Texts(_) => {
            let mut all = Texts::default();
            for (from, range) in cuts {
                let Values::Texts(texts) = sources[*from] else { return wrong() };
                range.clone().try_for_each(|i| all.push(texts.get(i).unwrap_or(&[])))?;
            }
            Ok(Values::Texts(all))
        }
        Values::Lists { values: first, .. } => {
            let mut all = vec![0i64];
            let (mut inner, mut last) = (vec![], 0);
            for (from, range) in cuts {
                let Values::Lists { offsets, .. } = sources[*from] else { return wrong() };
                inner.push((*from, offsets[range.start] as usize..offsets[range.end] as usize));
                all.extend(offsets[range.start..=range.end].windows(2).map(|pair| {
                    last += pair[1] - pair[0];
                    last
                }));
            }
            let mut parts = vec![];
            for (i, first) in first.iter().enumerate() {
                let mut sources_of_it = vec![];
                for source in sources {
                    match source {
                        Values::Lists { values, .. }
                            if values.get(i).is_some_and(|part| {
                                part.names == first.names && part.shape.get(1..) == first.shape.get(1..)
                            }) =>
                        {
                            sources_of_it.push(&values[i].values);
                        }
                        _ => return wrong(),
                    }
                }
                let count: usize = first.shape[1..].iter().product();
                let cuts: Vec<Cut> =
                    inner.iter().map(|(from, range)| (*from, range.start * count..range.end * count)).collect();
                let shape = [&[last as usize], &first.shape[1..]].concat();
                let values = merge(&sources_of_it, &cuts, &shape, is_one_file)?;
                parts.push(Part { names: first.names.clone(), shape, values });
            }
            Ok(Values::Lists { offsets: all, values: parts })
        }
        Values::References(_) if !is_one_file => unsupported("references to objects of different files"),
        Values::References(_) => {
            let mut all = vec![];
            for (from, range) in cuts {
                let Values::References(references) = sources[*from] else { return wrong() };
                all.extend_from_slice(&references[range.clone()]);
            }
            Ok(Values::References(all))
        }
    }
}

/// A list as a range, if it is one, and the place of its first element.
fn tidy(list: Vec<(u64, usize)>) -> (Axis, usize) {
    if let [first, rest @ ..] = &list[..] {
        let step = rest.first().map_or(1, |next| next.0 - first.0);
        let is_even = |(i, one): (usize, &(u64, usize))| *one == (first.0 + i as u64 * step, first.1 + i);
        if step > 0 && list.iter().enumerate().all(is_even) {
            return (Axis::Range { start: first.0, step, count: list.len() }, first.1);
        }
    }
    (Axis::List(List(list)), 0)
}

/// Where the elements of a box go, in the order that they have in the box.
fn places(request: &Request) -> Vec<usize> {
    let mut places = vec![request.base];
    for (axis, step) in request.axes.iter().zip(&request.steps) {
        let along: Vec<usize> = match axis {
            Axis::Range { count, .. } => (0..*count).map(|i| i * step).collect(),
            Axis::List(list) => list.iter().map(|one| one.1 * step).collect(),
        };
        places = places.iter().flat_map(|place| along.iter().map(move |step| place + step)).collect();
    }
    places
}

/// The same box, one element after the other.
fn compact(request: &Request) -> Request {
    let axes = request.axes.iter().map(|axis| match axis {
        Axis::Range { .. } => axis.clone(),
        Axis::List(list) => Axis::List(List(list.iter().map(|one| one.0).zip(0..).collect())),
    });
    Request::new(axes.collect())
}
