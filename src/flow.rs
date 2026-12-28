//! The numbers of a box one piece after the other, for whoever passes them on, such as to a GPU. So there is never more
//! than a part of them in memory, and that part is used again and again.

use std::collections::VecDeque;
use std::ops::Range;
use std::slice::from_ref;

use bolide_base::direct::seems_cached;
use bolide_base::pool;
use torchhdf5_codecs::Buffer;

use crate::columns::{Item, Want};
use crate::dataset::{Ask, Dataset};
use crate::error::{Result, argument};
use crate::look;
use crate::patch::Grid;
use crate::request::{Axis, Request};

/// So many pieces are decoded at once, or more if there are many threads.
const DECODED: u64 = 4;
/// So many chunks for each thread keep all of them at work, though some take longer than others.
const FOR_EACH: u64 = 4;
/// But no more bytes than this, apart from chunks that are larger.
const MOST: u64 = 256 << 20;
/// So many pieces are read at once from a disk, which takes longer to begin than to go on.
const FROM_DISK: u64 = 16;
/// A thread copies so many bytes at a time.
const COPIED: usize = 256 << 10;

/// Reads a box in pieces. The bytes of all of them together are what [`Dataset::load_into`] would give.
pub struct Flow {
    dataset: Dataset,
    ask: Ask,
    axes: Vec<Axis>,
    /// Bytes of a row, which is everything that the first axis has at one place.
    row: usize,
    /// How many rows each read has. None if each piece is a read of its own, right into the memory of the caller.
    reads: Option<VecDeque<usize>>,
    /// The first row that nobody has read.
    next: usize,
    /// The bytes of the last read, and those of them that nobody has got.
    room: Buffer,
    rest: Range<usize>,
    /// The bytes of the pieces, and how many of them somebody has got.
    lengths: Vec<usize>,
    done: usize,
    threads: Option<usize>,
    version: u64,
}

impl Flow {
    /// Pieces of up to `most` bytes. The answer is None if it is as quick to read everything at once, or quicker, and
    /// for all that is not one column of numbers, or that another program has changed.
    pub fn new(
        dataset: &Dataset,
        request: &Request,
        ask: Ask,
        most: usize,
        threads: Option<usize>,
    ) -> Result<Option<Flow>> {
        let store = &dataset.file.store;
        // The pieces are not a part of any look.
        look::hear_nothing();
        dataset.settle()?;
        let version = store.version();
        let dataset = &store.look(|| Ok(dataset.now()?.into_owned()))?;
        if !dataset.is_current() && dataset.joined().is_none() {
            return Ok(None);
        }
        let about = &*dataset.about;
        let Some(column) = about.columns.get(ask.column).filter(|column| matches!(column.item, Item::Number(_))) else {
            return Ok(None);
        };
        let size = Want::new(column, ask.dtype)?.size;
        let is_inside = request.is_inside(about.shape());
        if store.is_waiting()
            || request.count() == 0
            || request.starts.is_some()
            || size == 0
            || size > most
            || !is_inside
        {
            return Ok(None);
        }
        let flow = |dataset, axes, row, reads, lengths| Flow {
            dataset,
            ask,
            axes,
            row,
            reads,
            next: 0,
            room: Buffer::default(),
            rest: 0..0,
            lengths,
            done: 0,
            threads,
            version,
        };
        if let Some((line, elements)) = in_a_line(dataset, request) {
            let step = most / size;
            let count = elements.count();
            let lengths = (0..count).step_by(step).map(|at| (count - at).min(step) * size);
            return Ok(Some(flow(line, vec![elements], size, None, lengths.collect())));
        }
        let [Axis::Range { start, step, count }, inner @ ..] = &request.axes[..] else { return Ok(None) };
        let row = inner.iter().map(Axis::count).product::<usize>() * size;
        let bytes = (row as u64).saturating_mul(*count as u64);
        let own = about.shape()[1..].iter().product::<u64>().saturating_mul(about.datatype.size as u64).max(1);
        let (chunk, at_once) = match (about.chunks(), dataset.place()) {
            (Some(chunk), _) => {
                let chunk_bytes = chunk.iter().product::<u64>().saturating_mul(about.datatype.size as u64);
                let threads = threads.unwrap_or_else(pool::available) as u64;
                (chunk[0], chunk_bytes.saturating_mul(threads * FOR_EACH).min(MOST).max(DECODED * most as u64))
            }
            (None, Some(_)) => (1, FROM_DISK * most as u64),
            _ => return Ok(None),
        };
        if bytes <= at_once {
            return Ok(None);
        }
        // Rows of the dataset that are read at once are whole chunks, so that none is decoded twice.
        let rows = (at_once / own.saturating_mul(chunk)).max(1).saturating_mul(chunk);
        let (mut reads, mut at) = (VecDeque::new(), 0);
        while at < *count {
            let here = start + at as u64 * step;
            let end = (here / chunk * chunk).saturating_add(rows);
            let wanted = ((end - here).div_ceil(*step)).min((count - at) as u64) as usize;
            reads.push_back(wanted);
            at += wanted;
        }
        let lengths = reads.iter().flat_map(|rows| {
            let bytes = rows * row;
            (0..bytes).step_by(most).map(move |at| (bytes - at).min(most))
        });
        let lengths = lengths.collect();
        Ok(Some(flow(dataset.clone(), request.axes.clone(), row, Some(reads), lengths)))
    }

    /// How many bytes each piece has.
    pub fn lengths(&self) -> &[usize] {
        &self.lengths
    }

    /// The next piece, which has to be as long as `lengths` says. If the file has changed, there may be anything in it, see
    /// [`Flow::is_whole`].
    pub fn read(&mut self, out: &mut [u8]) -> Result<()> {
        if self.lengths.get(self.done) != Some(&out.len()) {
            return argument("a piece has another length");
        }
        self.done += 1;
        if !self.is_whole() {
            return Ok(());
        }
        match self.read_piece(out) {
            Err(_) if !self.is_whole() => Ok(()),
            read => read,
        }
    }

    fn read_piece(&mut self, out: &mut [u8]) -> Result<()> {
        let threads = self.threads.unwrap_or_else(pool::available);
        let Some(reads) = &mut self.reads else {
            let (step, first) = ((COPIED / self.row).max(1), self.next);
            self.next += out.len() / self.row;
            let parts = out.chunks_mut(step * self.row).zip((first..).step_by(step)).collect();
            return pool::run_each(parts, threads, |(out, first)| {
                let request = part(&self.axes, first, out.len() / self.row);
                self.dataset.load_into(out, &[request], self.ask, Some(1))
            });
        };
        if self.rest.is_empty() {
            let rows = reads.pop_front().unwrap_or(0);
            let request = part(&self.axes, self.next, rows);
            self.next += rows;
            self.rest = 0..rows * self.row;
            let room = self.room.sized(self.rest.end)?;
            self.dataset.load_into(room, &[request], self.ask, self.threads)?;
        }
        let bytes = &self.room.bytes()[self.rest.start..][..out.len()];
        self.rest.start += out.len();
        pool::run_each(out.chunks_mut(COPIED).zip(bytes.chunks(COPIED)).collect(), threads, |(out, bytes)| {
            out.copy_from_slice(bytes);
            Ok(())
        })
    }

    /// Whether all pieces are from the same version of the file. If not, the numbers do not belong together.
    pub fn is_whole(&self) -> bool {
        self.dataset.file.store.version() == self.version
    }
}

/// Some rows of a box.
fn part(axes: &[Axis], first: usize, rows: usize) -> Request {
    let mut axes = axes.to_vec();
    if let Some(Axis::Range { start, step, count }) = axes.first_mut() {
        *start += first as u64 * *step;
        *count = rows;
    }
    Request::new(axes)
}

/// If the elements of a box are next to each other in memory, or in a file that is there: the dataset with a single axis,
/// and where they are on it.
fn in_a_line(dataset: &Dataset, request: &Request) -> Option<(Dataset, Axis)> {
    let place = dataset.place()?;
    let row = Grid::new(request, dataset.about.shape()).patch(0, |_, _| ()).only_row()?;
    let size = dataset.about.datatype.size as u64;
    let start = place.start + row.from as u64 * size;
    let range = start..start + row.count as u64 * size;
    let store = &dataset.file.store;
    let is_here = match store.disk() {
        Some(disk) => seems_cached(disk, from_ref(&range)) == Some(true),
        None => store.source().view(range).is_some(),
    };
    let elements = Axis::Range { start: row.from as u64, step: 1, count: row.count };
    is_here.then(|| dataset.as_line().map(|line| (line, elements)))?
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::dataset::whole;
    use crate::{Codec, DType, Data, File, Object, Options, Packing, Place, Split, Writer};

    fn check(dataset: &Dataset, request: &Request, most: usize) -> Option<usize> {
        let ask = Ask { column: 0, dtype: None };
        let mut flow = Flow::new(dataset, request, ask, most, Some(2)).unwrap()?;
        let lengths = flow.lengths().to_vec();
        let mut all = vec![];
        for &length in &lengths {
            assert!(length > 0 && length <= most);
            let mut piece = vec![1; length];
            flow.read(&mut piece).unwrap();
            all.extend(piece);
        }
        assert!(flow.is_whole() && flow.read(&mut [0]).is_err());
        let mut expected = vec![0; all.len()];
        dataset.load_into(&mut expected, from_ref(request), ask, None).unwrap();
        assert!(all == expected);
        Some(lengths.len())
    }

    #[test]
    fn pieces_are_the_same_as_everything_at_once() {
        let (rows, across) = (1000usize, 300usize);
        let numbers: Vec<u8> = (0..rows * across * 2).map(|i| ((i * i) >> 9) as u8).collect();
        let path = std::env::temp_dir().join(format!("torchhdf5-flow-{}.h5", std::process::id()));
        let mut file = Writer::create(&path, true, None).unwrap();
        let chunks = |codec| Packing { split: Split::Into(vec![70, 128]), codec, ..Packing::default() };
        for (name, packing) in
            [("flat", Packing::default()), ("chunks", chunks(None)), ("gzip", chunks(Some(Codec::Gzip(1))))]
        {
            file.write(name, Data::Numbers(DType::Int16, &numbers), &[rows, across], &packing).unwrap();
        }
        file.finish().unwrap();
        let bytes = std::fs::read(&path).unwrap();
        // Of a file that is this new, nobody knows whether it changes.
        std::thread::sleep(std::time::Duration::from_millis(50));
        let in_memory =
            File::new(Place::Near(Arc::new(bolide_base::file::Bytes(Arc::new(bytes)))), None, Options::default());
        for file in [File::open(&path, Options::default()), in_memory].map(Result::unwrap) {
            let dataset = |name| match file.root().get(name).unwrap() {
                Some(Object::Dataset(dataset)) => dataset,
                _ => panic!("no {name}"),
            };
            let all = whole(&[rows as u64, across as u64]);
            let even = |start, step, count| Axis::Range { start, step, count };
            let boxes = [
                Request::new(vec![even(3, 1, 900), even(0, 1, across)]),
                Request::new(vec![even(3, 1, 900), even(5, 7, 40)]),
                Request::new(vec![even(999, 1, 1), even(5, 7, 40)]),
                Request::new(vec![even(1, 9, 110), even(1, 1, 299)]),
                Request::new(vec![Axis::of(&[5, 3, 900, 3]), even(0, 1, across)]),
                Request::new(vec![even(0, 1, 0), even(0, 1, across)]),
            ];
            // Rows that follow each other come right from the file, and all others by way of a buffer. Only Linux tells what
            // is in memory.
            if cfg!(target_os = "linux") || file.path().is_none() {
                assert_eq!(check(&dataset("flat"), &all, 1000), Some(600));
                assert_eq!(check(&dataset("flat"), &boxes[0], 4096), Some(132));
            }
            assert_eq!(check(&dataset("flat"), &boxes[2], 1000), None);
            for name in ["chunks", "gzip"] {
                assert!(check(&dataset(name), &all, 5000).unwrap() >= 120, "{name}");
                assert!(check(&dataset(name), &all, 1 << 20).is_none(), "{name}");
            }
            for request in &boxes {
                for name in ["flat", "chunks", "gzip"] {
                    for most in [2, 602, 4096] {
                        check(&dataset(name), request, most);
                    }
                }
            }
        }
        std::fs::remove_file(path).unwrap();
    }
}
