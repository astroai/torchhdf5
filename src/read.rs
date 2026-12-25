//! Reads a part of a dataset into tensors. Threads decode different chunks at the same time, each of them right into
//! the place where its numbers belong, if the numbers need nothing else.

use std::borrow::Cow;
use std::cell::RefCell;
use std::ops::Range;
use std::sync::Arc;

use bolide_base::{Source, pool};
use torchhdf5_codecs::Buffer;

use crate::cache::Cache;
use crate::canvas::{Canvas, Stride};
use crate::columns::Want;
use crate::error::{Result, argument, damaged};
use crate::filters::{Pipeline, Room};
use crate::index::{Cells, Place, find};
use crate::layout::Chunks;
use crate::store::{Place as From, Store};

/// Data without filters is split into pieces of about so many bytes, which threads read at the same time.
const PIECE: u64 = 2 << 20;
/// Rows with so many bytes between them are read at once, because one read more takes as long as that.
const GAP: u64 = 8 << 10;
/// The same for a source that is far away.
const FAR_GAP: u64 = 128 << 10;
/// Rows are read at once up to so many bytes, which still fit into a cache.
const AT_ONCE: u64 = 512 << 10;
/// Rows with fewer elements than this are converted together.
const FEW: usize = 64;
/// Rows of so many bytes go right into the tensor.
const LONG: usize = 16 << 10;
/// A thread is worth waking for so many bytes of the tensor.
const FOR_A_THREAD: usize = 128 << 10;
/// So many bytes come from far away at once, and are in memory until they are decoded.
const FAR_BATCH: u64 = 64 << 20;

/// Which elements somebody wants along an axis.
#[derive(Clone, Debug)]
pub enum Axis {
    Range {
        start: u64,
        step: u64,
        count: usize,
    },
    /// Any elements, see [`Axis::of`].
    List(List),
}

/// Elements in order, each with its place in the output. No two have the same place.
#[derive(Clone, Debug)]
pub struct List(pub(crate) Vec<(u64, usize)>);

impl std::ops::Deref for List {
    type Target = [(u64, usize)];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Axis {
    /// These elements, in any order and as often as somebody wants them.
    pub fn of(elements: &[u64]) -> Axis {
        if let [start, rest @ ..] = elements {
            let step = rest.first().map_or(1, |next| next.saturating_sub(*start));
            if step > 0
                && elements.iter().enumerate().all(|(i, &element)| Some(element) == start.checked_add(i as u64 * step))
            {
                return Axis::Range { start: *start, step, count: elements.len() };
            }
        }
        let mut list: Vec<(u64, usize)> = elements.iter().copied().zip(0..).collect();
        if !list.is_sorted() {
            list.sort_unstable();
        }
        Axis::List(List(list))
    }

    pub fn count(&self) -> usize {
        match self {
            Axis::Range { count, .. } => *count,
            Axis::List(list) => list.len(),
        }
    }

    fn is_inside(&self, length: u64) -> bool {
        match self {
            Axis::Range { count: 0, .. } => true,
            Axis::Range { step: 0, .. } => false,
            Axis::Range { start, step, count } => {
                let last = (*count as u64 - 1).checked_mul(*step).and_then(|last| last.checked_add(*start));
                last.is_some_and(|last| last < length)
            }
            Axis::List(list) => list.last().is_none_or(|last| last.0 < length),
        }
    }

    /// The chunks of this length that it touches, and which of its elements are in each of them.
    fn split(&self, chunk: u64) -> (Vec<u64>, Vec<Range<usize>>) {
        let (mut cells, mut parts) = (vec![], vec![]);
        let mut at = 0;
        while at < self.count() {
            let (cell, end) = match self {
                Axis::Range { start, step, count } => {
                    let first = start + at as u64 * step;
                    let cell = first / chunk;
                    let left = (cell + 1) * chunk - first;
                    (cell, (*count as u64).min(at as u64 + left.div_ceil(*step)) as usize)
                }
                Axis::List(list) => {
                    let cell = list[at].0 / chunk;
                    let end = at + list[at..].partition_point(|element| element.0 / chunk == cell);
                    (cell, end)
                }
            };
            cells.push(cell);
            parts.push(at..end);
            at = end;
        }
        (cells, parts)
    }
}

/// A box of a dataset.
///
/// The output has its first element at `base`, and the next one along each axis `steps` elements further on. Boxes that
/// are read at the same time have no place of the output in common.
#[derive(Clone, Debug)]
pub struct Request {
    pub(crate) axes: Vec<Axis>,
    pub(crate) base: usize,
    pub(crate) steps: Vec<usize>,
}

impl Request {
    /// A box that fills the whole output.
    pub fn new(axes: Vec<Axis>) -> Self {
        let mut steps = vec![1; axes.len()];
        for axis in (1..axes.len()).rev() {
            steps[axis - 1] = steps[axis] * axes[axis].count();
        }
        Request { axes, base: 0, steps }
    }

    pub fn count(&self) -> usize {
        self.axes.iter().map(Axis::count).product()
    }
}

/// Puts boxes one after the other into the output, which has room for so many elements.
pub fn in_a_row(requests: &[Request], room: usize) -> Result<Cow<'_, [Request]>> {
    let mut all = 0usize;
    let mut placed = Cow::Borrowed(requests);
    for (i, request) in requests.iter().enumerate() {
        if request.base != all {
            placed.to_mut()[i].base = all;
        }
        let count = request.axes.iter().try_fold(1usize, |count, axis| count.checked_mul(axis.count()));
        all = count.and_then(|count| all.checked_add(count)).unwrap_or(usize::MAX);
    }
    if all != room {
        return argument(format!("there is room for {room} elements, and the selection has {all}"));
    }
    Ok(placed)
}

/// Where the bytes of the elements are.
pub enum Storage<'a> {
    /// One after the other in some source, from this byte on.
    Flat(&'a dyn Source, u64),
    Chunked {
        store: &'a Store,
        /// The address of the dataset.
        owner: u64,
        chunks: &'a Chunks,
        pipeline: &'a Pipeline,
        cache: &'a Cache,
    },
    /// Nowhere, because nobody has written any.
    Nowhere,
}

/// All about the elements that has to be known to read them.
pub struct Elements<'a> {
    pub storage: Storage<'a>,
    pub shape: &'a [u64],
    /// Bytes of an element.
    pub size: usize,
    /// The bytes of elements that nobody has written, or none for zeros.
    pub fill: &'a [u8],
}

/// What a thread needs, to use again for the next chunk.
#[derive(Default)]
struct Desk {
    room: Room,
    packed: Buffer,
    ahead: Buffer,
    chunk: Buffer,
    gather: Vec<u8>,
    converted: Buffer,
}

/// The part of it that takes elements out of their chunk.
struct Unpack<'a> {
    gather: &'a mut Vec<u8>,
    converted: &'a mut Buffer,
}

thread_local! {
    static DESK: RefCell<Desk> = RefCell::default();
}

/// Smaller chunks that follow each other are read together,
const SMALL: u64 = 16 << 10;
/// up to so many bytes.
const AHEAD: u64 = 128 << 10;

/// Buffers above this size do not stay with a thread.
const KEPT: usize = 16 << 20;

fn with_desk<T>(work: impl FnOnce(&mut Desk) -> T) -> T {
    DESK.with_borrow_mut(|desk| {
        let answer = work(desk);
        for buffer in [&mut desk.packed, &mut desk.ahead, &mut desk.chunk, &mut desk.converted] {
            buffer.shrink(KEPT);
        }
        desk.room.shrink(KEPT);
        answer
    })
}

/// The parts of a chunk that go to the output, on one axis.
#[derive(Clone, Copy, Debug)]
enum Leg<'a> {
    /// Elements at the same distance from each other, in the chunk and in the output.
    Even {
        count: usize,
        from: usize,
        to: usize,
    },
    List {
        list: &'a [(u64, usize)],
        start: u64,
        from: usize,
        to: usize,
    },
}

/// Elements of a chunk that are next to each other in the output.
#[derive(Clone, Copy, Debug)]
struct Row {
    from: usize,
    /// Elements from one to the next in the chunk.
    step: usize,
    count: usize,
    to: usize,
}

/// Elements that are next to each other, and others like them.
#[derive(Clone, Copy, Debug)]
struct Pieces {
    /// The first element, and its place.
    from: usize,
    to: usize,
    len: usize,
    strides: [Stride; 3],
}

/// A box of a chunk, and where it goes.
#[derive(Clone, Debug)]
struct Patch<'a> {
    from: usize,
    to: usize,
    legs: Vec<Leg<'a>>,
}

impl<'a> Patch<'a> {
    fn new() -> Self {
        Patch { from: 0, to: 0, legs: vec![] }
    }

    /// Adds an axis in front of the others. `from` and `to` are the distances of neighbours on it.
    fn add(&mut self, axis: &'a Axis, part: &Range<usize>, chunk_start: u64, from: usize, to: usize) {
        if let Axis::List(list) = axis
            && part.len() == 1
        {
            let (element, place) = list[part.start];
            self.from += (element - chunk_start) as usize * from;
            self.to += place * to;
            return;
        }
        let leg = match axis {
            Axis::Range { start, step, .. } => {
                self.from += (start + part.start as u64 * step - chunk_start) as usize * from;
                self.to += part.start * to;
                if part.len() == 1 {
                    return;
                }
                let from = *step as usize * from;
                // Neighbours of this axis can continue what comes behind it.
                if let Some(Leg::Even { count, from: inner_from, to: inner_to }) = self.legs.first_mut()
                    && (*count * *inner_from, *count * *inner_to) == (from, to)
                {
                    *count *= part.len();
                    return;
                }
                Leg::Even { count: part.len(), from, to }
            }
            Axis::List(list) => Leg::List { list: &list[part.clone()], start: chunk_start, from, to },
        };
        self.legs.insert(0, leg);
    }

    /// Calls `work` with all rows, in the order of the chunk.
    fn rows(&self, work: &mut dyn FnMut(Row) -> Result<()>) -> Result<()> {
        fn walk(legs: &[Leg<'_>], row: Row, work: &mut dyn FnMut(Row) -> Result<()>) -> Result<()> {
            let Some((leg, inner)) = legs.split_first() else { return work(row) };
            match *leg {
                Leg::Even { count, from, to: 1 } if inner.is_empty() => work(Row { step: from, count, ..row }),
                Leg::Even { count, from, to } => (0..count)
                    .try_for_each(|i| walk(inner, Row { from: row.from + i * from, to: row.to + i * to, ..row }, work)),
                Leg::List { list, start, from, to } => list.iter().try_for_each(|&(element, place)| {
                    let from = row.from + (element - start) as usize * from;
                    walk(inner, Row { from, to: row.to + place * to, ..row }, work)
                }),
            }
        }
        walk(&self.legs, Row { from: self.from, step: 1, count: 1, to: self.to }, work)
    }

    /// The elements of a row.
    fn row(&self) -> usize {
        match self.legs.last() {
            Some(Leg::Even { count, to: 1, .. }) => *count,
            _ => 1,
        }
    }

    /// How many elements it has, and the number of the last one in the chunk.
    fn extent(&self) -> (usize, usize) {
        self.legs.iter().fold((1, self.from), |(all, last), leg| match leg {
            Leg::Even { count, from, .. } => (all * count, last + (count - 1) * from),
            Leg::List { list, start, from, .. } => {
                let end = list.last().map_or(0, |(element, _)| (element - start) as usize);
                (all * list.len(), last + end * from)
            }
        })
    }

    /// Splits it into pieces of elements that are next to each other, in the chunk and in the output. A piece has one
    /// element if `is_long` says no to more.
    fn boxes(&self, is_long: impl Fn(usize) -> bool, work: &mut dyn FnMut(Pieces)) {
        fn walk(legs: &[Leg<'_>], pieces: Pieces, work: &mut dyn FnMut(Pieces)) {
            let Some((leg, inner)) = legs.split_first() else { return work(pieces) };
            let mut next = |from, to| {
                walk(inner, Pieces { from: pieces.from + from, to: pieces.to + to, ..pieces }, work);
            };
            match *leg {
                Leg::Even { count, from, to } => (0..count).for_each(|i| next(i * from, i * to)),
                Leg::List { list, start, from, to } => {
                    list.iter().for_each(|&(element, place)| next((element - start) as usize * from, place * to));
                }
            }
        }
        let (mut legs, mut len) = (&self.legs[..], 1);
        if let [outer @ .., Leg::Even { count, from: 1, to: 1 }] = legs
            && is_long(*count)
        {
            (legs, len) = (outer, *count);
        }
        let mut strides = [Stride { count: 1, from: 0, to: 0 }; 3];
        for stride in strides.iter_mut().rev() {
            let [outer @ .., Leg::Even { count, from, to }] = legs else { break };
            (legs, *stride) = (outer, Stride { count: *count, from: *from, to: *to });
        }
        walk(legs, Pieces { from: self.from, to: self.to, len, strides }, work);
    }

    /// The only row, if all of it is one, without gaps in the chunk.
    fn only_row(&self) -> Option<Row> {
        match self.legs[..] {
            [] => Some(Row { from: self.from, step: 1, count: 1, to: self.to }),
            [Leg::Even { count, from: 1, to: 1 }] => Some(Row { from: self.from, step: 1, count, to: self.to }),
            _ => None,
        }
    }
}

/// How the boxes that somebody wants lie on the chunks.
struct Grid<'a> {
    request: &'a Request,
    chunk: &'a [u64],
    /// For each axis: the chunks, and which elements are in each.
    cells: Vec<Vec<u64>>,
    parts: Vec<Vec<Range<usize>>>,
}

impl<'a> Grid<'a> {
    fn new(request: &'a Request, chunk: &'a [u64]) -> Self {
        let (cells, parts) = request.axes.iter().zip(chunk).map(|(axis, &chunk)| axis.split(chunk)).unzip();
        Grid { request, chunk, cells, parts }
    }

    fn count(&self) -> usize {
        self.cells.iter().map(Vec::len).product()
    }

    /// The box of the chunk with this number, and calls `cell` with the number of the chunk on each axis.
    fn patch(&self, mut number: usize, mut cell: impl FnMut(usize, u64)) -> Patch<'a> {
        let mut patch = Patch::new();
        patch.to = self.request.base;
        let mut step = 1;
        for axis in (0..self.chunk.len()).rev() {
            let (cells, chunk) = (&self.cells[axis], self.chunk[axis]);
            let i = number % cells.len();
            number /= cells.len();
            cell(axis, cells[i]);
            patch.add(&self.request.axes[axis], &self.parts[axis][i], cells[i] * chunk, step, self.request.steps[axis]);
            step *= chunk as usize;
        }
        patch
    }
}

/// A chunk, or a piece of data that has none, with everything that is wanted from it.
struct Task {
    /// None if nobody has written it.
    place: Option<Place>,
    /// Which boxes want something from it, and the number of the chunk among those of the box.
    boxes: Range<usize>,
}

/// Fills one canvas for each of the wanted columns.
pub fn read(
    elements: &Elements<'_>,
    requests: &[Request],
    wants: &[Want],
    canvases: &[Canvas<'_>],
    threads: Option<usize>,
) -> Result<()> {
    for request in requests {
        if !request.axes.iter().zip(elements.shape).all(|(axis, &length)| axis.is_inside(length)) {
            return argument("the selection leaves the dataset");
        }
    }
    let requests: Vec<&Request> = requests.iter().filter(|request| request.count() > 0).collect();
    if requests.is_empty() || wants.is_empty() {
        return Ok(());
    }
    let job = Job { elements, wants, canvases, threads: threads.unwrap_or_else(pool::available).max(1) };
    match &elements.storage {
        Storage::Nowhere => {
            for request in requests {
                job.fill(&Grid::new(request, elements.shape).patch(0, |_, _| ()))?;
            }
            Ok(())
        }
        Storage::Flat(source, base) => job.flat(*source, *base, &requests),
        Storage::Chunked { store, owner, chunks, pipeline, cache } => {
            job.chunked(store, *owner, chunks, pipeline, cache, &requests)
        }
    }
}

struct Job<'a> {
    elements: &'a Elements<'a>,
    wants: &'a [Want],
    canvases: &'a [Canvas<'a>],
    /// At most so many.
    threads: usize,
}

impl Job<'_> {
    fn size(&self) -> usize {
        self.elements.size
    }

    /// The bytes of a row in the output of a column.
    #[allow(unsafe_code, clippy::mut_from_ref)]
    fn out(&self, column: usize, row: &Row) -> &mut [u8] {
        let size = self.wants[column].size;
        // SAFETY: every element of the output belongs to one element of one box, because the places on each axis are
        // different, and boxes have nothing in common. Every element of a box is in one chunk, and every chunk of a box
        // belongs to one task, which one thread does row by row.
        unsafe { self.canvases[column].part(row.to * size, row.count * size) }
    }

    /// Copies the wanted rows out of the bytes of elements, of which the first one has this number.
    fn copy(&self, from: &[u8], first: usize, row: &Row, gather: &mut Vec<u8>) -> Result<()> {
        let size = self.size();
        let Some(from) = from.get((row.from - first) * size..) else { return damaged("a chunk ends too early") };
        for (column, want) in self.wants.iter().enumerate() {
            want.copy(from, row.step * size, self.out(column, row), gather)?;
        }
        Ok(())
    }

    /// Copies a box out of the bytes of elements, of which the first one has this number.
    fn unpack(&self, bytes: &[u8], first: usize, patch: &Patch<'_>, desk: &mut Unpack<'_>) -> Result<()> {
        let size = self.size();
        let (count, last) = patch.extent();
        for (column, want) in self.wants.iter().enumerate() {
            let mut bytes = &bytes[(patch.from - first) * size..=(last - first) * size + size - 1];
            let (mut step, mut at) = (size, 0);
            if let Some(start) = want.plain() {
                at = start;
            } else if patch.row() < FEW && count >= (last - patch.from).div_ceil(2) {
                // One call for everything is faster than one for each short row.
                let converted = desk.converted.sized((last - patch.from + 1) * want.size)?;
                want.copy(bytes, size, converted, desk.gather)?;
                (bytes, step) = (converted, want.size);
            } else {
                patch.rows(&mut |row| {
                    let from = &bytes[(row.from - patch.from) * size..];
                    want.copy(from, row.step * size, self.out(column, &row), desk.gather)
                })?;
                continue;
            }
            let is_long = |count: usize| step == want.size && matches!(count * step, 1 | 2 | 4 | 8 | 16..);
            patch.boxes(is_long, &mut |Pieces { from, to, len, strides }| {
                let strides =
                    strides.map(|Stride { count, from, to }| Stride { count, from: from * step, to: to * want.size });
                let from = &bytes[(from - patch.from) * step + at..];
                // SAFETY: as in `out`.
                #[allow(unsafe_code)]
                unsafe {
                    self.canvases[column].scatter(from, to * want.size, len * want.size, &strides);
                }
            });
        }
        Ok(())
    }

    /// Writes what stands for elements that nobody has written.
    fn fill(&self, patch: &Patch<'_>) -> Result<()> {
        let fill = self.elements.fill;
        if fill.iter().all(|&byte| byte == 0) {
            return patch.rows(&mut |row| {
                (0..self.wants.len()).for_each(|column| self.out(column, &row).fill(0));
                Ok(())
            });
        }
        let mut values = vec![];
        for want in self.wants {
            let mut value = vec![0; want.size];
            want.copy(fill, fill.len(), &mut value, &mut vec![])?;
            values.push(value);
        }
        patch.rows(&mut |row| {
            for (column, value) in values.iter().enumerate() {
                self.out(column, &row).chunks_exact_mut(value.len()).for_each(|out| out.copy_from_slice(value));
            }
            Ok(())
        })
    }

    /// Data in one piece, which is split here so that several threads can read it.
    fn flat(&self, source: &dyn Source, base: u64, requests: &[&Request]) -> Result<()> {
        let shape = self.elements.shape;
        let mut chunk = vec![1; shape.len()];
        let mut inner = self.size() as u64;
        for axis in (0..shape.len()).rev() {
            chunk[axis] = (PIECE / inner).clamp(1, shape[axis].max(1));
            inner *= shape[axis].max(1);
            if chunk[axis] < shape[axis] {
                break;
            }
        }
        let mut steps = vec![1u64; shape.len()];
        for axis in (1..shape.len()).rev() {
            steps[axis - 1] = steps[axis] * shape[axis];
        }
        let grids: Vec<Grid<'_>> = requests.iter().map(|request| Grid::new(request, &chunk)).collect();
        // Which box each piece belongs to.
        let mut ends = vec![];
        for grid in &grids {
            ends.push(ends.last().copied().unwrap_or(0) + grid.count());
        }
        let count = *ends.last().unwrap_or(&0);
        let elements: usize = requests.iter().map(|request| request.count()).sum();
        let bytes = self.wants.iter().map(|want| want.size).sum::<usize>().saturating_mul(elements);
        // Many small pieces can be a wait for the disk each.
        let threads = self.threads.min((bytes / FOR_A_THREAD).max(count / 16) + 1);
        let at_once = count.div_ceil(threads * 8).clamp(1, 256);
        pool::try_run(count.div_ceil(at_once), threads, |batch| {
            with_desk(|desk| {
                for number in batch * at_once..((batch + 1) * at_once).min(count) {
                    let i = ends.partition_point(|&end| end <= number);
                    let before = if i > 0 { ends[i - 1] } else { 0 };
                    let mut start = 0;
                    let patch = grids[i].patch(number - before, |axis, cell| start += cell * chunk[axis] * steps[axis]);
                    self.plain(source, base + start * self.size() as u64, &patch, GAP, desk)?;
                }
                Ok(())
            })
        })
    }

    /// Reads the rows of a box from bytes without filters, which begin at `base`.
    fn plain(&self, source: &dyn Source, base: u64, patch: &Patch<'_>, gap: u64, desk: &mut Desk) -> Result<()> {
        let (size, wants) = (self.size() as u64, self.wants);
        let is_direct = |row: &Row| row.step == 1 && wants.len() == 1 && wants[0].is_in_place(self.size());
        let direct = |row: &Row| {
            let out = self.out(0, row);
            source.read_at(out, base + row.from as u64 * size)?;
            wants[0].finish(out);
            Ok(())
        };
        if let Some(row) = patch.only_row()
            && is_direct(&row)
        {
            return direct(&row);
        }
        let Desk { packed, gather, converted, .. } = desk;
        let (count, last) = patch.extent();
        let span = (last + 1 - patch.from) as u64 * size;
        if span <= AT_ONCE && count as u64 * size >= span / 2 && patch.row() * self.size() < LONG {
            let range = base + patch.from as u64 * size..base + (last + 1) as u64 * size;
            let bytes = match source.view(range.clone()) {
                Some(bytes) => bytes,
                None => {
                    let packed = packed.sized(span as usize)?;
                    source.read_at(packed, range.start)?;
                    packed
                }
            };
            return self.unpack(bytes, patch.from, patch, &mut Unpack { gather, converted });
        }
        let mut rows: Vec<Row> = vec![];
        let mut flush = |rows: &mut Vec<Row>, end: u64| {
            let Some(first) = rows.first() else { return Ok(()) };
            let start = first.from as u64 * size;
            let range = base + start..base + end;
            let bytes = match source.view(range.clone()) {
                Some(bytes) => bytes,
                None => {
                    let len = (end - start) as usize;
                    let packed = packed.sized(len)?;
                    source.read_at(packed, range.start)?;
                    packed
                }
            };
            let first = first.from;
            rows.iter().try_for_each(|row| self.copy(bytes, first, row, gather))?;
            rows.clear();
            Ok(())
        };
        let mut end = 0;
        patch.rows(&mut |row| {
            // A long row with gaps can have more bytes than fit into memory at once.
            let at_most = (AT_ONCE / (row.step as u64 * size)).max(1) as usize;
            for part in 0..row.count.div_ceil(at_most) {
                let done = part * at_most;
                let row = Row {
                    from: row.from + done * row.step,
                    to: row.to + done,
                    count: at_most.min(row.count - done),
                    ..row
                };
                let from = row.from as u64 * size;
                let to = from + ((row.count - 1) * row.step + 1) as u64 * size;
                if is_direct(&row) && row.count * self.size() >= LONG {
                    flush(&mut rows, end)?;
                    direct(&row)?;
                    continue;
                }
                // Rows go back if somebody wants the same elements more than once.
                if let Some(first) = rows.first().map(|first| first.from as u64 * size)
                    && (from < first || from > end + gap || to.max(end) - first > AT_ONCE)
                {
                    flush(&mut rows, end)?;
                    end = 0;
                }
                rows.push(row);
                end = end.max(to);
            }
            Ok(())
        })?;
        flush(&mut rows, end)
    }

    fn chunked(
        &self,
        store: &Store,
        owner: u64,
        chunks: &Chunks,
        pipeline: &Pipeline,
        cache: &Cache,
        requests: &[&Request],
    ) -> Result<()> {
        pipeline.check()?;
        let per_chunk = chunks.shape.iter().product::<u64>() * self.size() as u64;
        let is_filtered = !pipeline.is_empty();
        let grids: Vec<Grid<'_>> = requests.iter().map(|request| Grid::new(request, &chunks.shape)).collect();
        // Each box has a number for each of its chunks. A list says which chunks belong to which.
        let mut found: Vec<(Option<Place>, u32, usize)> = vec![];
        for (i, grid) in grids.iter().enumerate() {
            let start = found.len();
            let mut next = 0;
            find(store, chunks, per_chunk, is_filtered, &Cells { axes: &grid.cells }, &mut |number, place| {
                found.extend((next..number).map(|missing| (None, i as u32, missing)));
                found.push((Some(place), i as u32, number));
                next = number + 1;
            })?;
            found.extend((next..grid.count()).map(|missing| (None, i as u32, missing)));
            debug_assert_eq!(found.len() - start, grid.count());
        }
        // Several boxes can want the same chunk, which is decoded once then. The order of the file is also the best one
        // for a disk. Stable, so that boxes stay in order.
        let address = |place: &Option<Place>| place.map_or(u64::MAX, |place| place.address);
        if !found.is_sorted_by_key(|chunk| address(&chunk.0)) {
            found.sort_by_key(|chunk| address(&chunk.0));
        }
        let mut tasks: Vec<Task> = vec![];
        for (i, (place, ..)) in found.iter().enumerate() {
            match tasks.last_mut() {
                Some(last)
                    if place.is_some() && last.place.map(|last| last.address) == place.map(|place| place.address) =>
                {
                    last.boxes.end = i + 1;
                }
                _ => tasks.push(Task { place: *place, boxes: i..i + 1 }),
            }
        }
        let decoder = Chunked {
            job: self,
            chunks,
            pipeline,
            cache: (is_filtered && cache.has_room(tasks.len(), per_chunk as usize)).then_some(cache),
            owner,
            grids: &grids,
            found: &found,
            bytes: per_chunk,
        };
        // If a few chunks were decoded lately, probably all were, and only what is copied is work.
        let few = tasks.iter().step_by(tasks.len() / 4 + 1);
        let work = if decoder.cache.is_some() && few.into_iter().all(|task| decoder.known(task).is_some()) {
            let elements: usize = requests.iter().map(|request| request.count()).sum();
            elements * self.wants.iter().map(|want| want.size).sum::<usize>()
        } else {
            tasks.len() * per_chunk as usize
        };
        let threads = self.threads.min(work.div_ceil(FOR_A_THREAD)).max(1);
        let From::Far(remote) = &store.place else {
            let at_once = tasks.len().div_ceil(threads * 16).clamp(1, 256);
            return pool::try_run(tasks.len().div_ceil(at_once), threads, |batch| {
                let tasks = &tasks[batch * at_once..((batch + 1) * at_once).min(tasks.len())];
                with_desk(|desk| decoder.near(store, tasks, desk))
            });
        };
        // From far away, first all bytes of a batch come at once, and then threads decode them.
        let mut tasks = &tasks[..];
        while !tasks.is_empty() {
            let mut bytes = 0;
            let count = tasks.iter().take_while(|task| {
                let fits = bytes < FAR_BATCH;
                bytes += task.place.map_or(0, |place| place.len);
                fits
            });
            let (batch, rest) = tasks.split_at(count.count());
            tasks = rest;
            let known: Vec<_> = batch.iter().map(|task| decoder.known(task)).collect();
            let ranges = batch
                .iter()
                .zip(&known)
                .filter_map(|(task, known)| if known.is_none() { task.place } else { None })
                .map(|place| store.position(place.address, place.len).map(|start| start..start + place.len));
            let near = Fetched::new(&**remote, ranges.collect::<Result<Vec<_>>>()?)?;
            pool::try_run(batch.len(), self.threads, |i| {
                with_desk(|desk| decoder.task(store, &near, u64::MAX, &batch[i], known[i].as_deref(), desk))
            })?;
        }
        Ok(())
    }
}

struct Chunked<'a> {
    job: &'a Job<'a>,
    chunks: &'a Chunks,
    pipeline: &'a Pipeline,
    cache: Option<&'a Cache>,
    owner: u64,
    grids: &'a [Grid<'a>],
    found: &'a [(Option<Place>, u32, usize)],
    /// Bytes of a whole chunk without filters.
    bytes: u64,
}

impl Chunked<'_> {
    /// The chunk of a task, if it was decoded lately.
    fn known(&self, task: &Task) -> Option<Arc<Buffer>> {
        self.cache?.get((self.owner, task.place?.address))
    }

    /// Does tasks with chunks of a file that is not far away, in the order of the file.
    fn near(&self, store: &Store, tasks: &[Task], desk: &mut Desk) -> Result<()> {
        let source = store.source();
        let mut buffer = std::mem::take(&mut desk.ahead);
        let mut run = 0..0;
        for (i, task) in tasks.iter().enumerate() {
            let known = self.known(task);
            let is_ahead = |place: Place| store.position(place.address, 0).is_ok_and(|start| run.contains(&start));
            if known.is_none() && !task.place.is_some_and(is_ahead) {
                run = self.run(store, &tasks[i..]);
                // Nothing is ahead if the source has all of it in memory anyway.
                let len = if source.view(run.clone()).is_some() { 0 } else { run.end - run.start };
                source.read_at(buffer.sized(len as usize)?, run.start)?;
            }
            let ahead = Ahead { source, start: run.start, bytes: buffer.bytes() };
            self.task(store, &ahead, GAP, task, known.as_deref(), desk)?;
        }
        desk.ahead = buffer;
        Ok(())
    }

    /// Where the first chunks are, if they are small ones that follow each other. One read of them all is faster than
    /// one for each.
    fn run(&self, store: &Store, tasks: &[Task]) -> Range<u64> {
        // Of a chunk without filters, maybe only a part is needed.
        let small = if self.pipeline.is_empty() { GAP } else { SMALL };
        let places = tasks.iter().map_while(|task| {
            let place = task.place.filter(|place| place.len <= small)?;
            let start = store.position(place.address, place.len).ok()?;
            Some(start..start + place.len)
        });
        let (mut run, mut count) = (0..0, 0);
        for place in places {
            if count == 0 {
                run = place;
            } else if place.start > run.end + GAP || place.end > run.start + AHEAD {
                break;
            } else {
                run.end = run.end.max(place.end);
            }
            count += 1;
        }
        if count > 1 { run } else { 0..0 }
    }

    fn task(
        &self,
        store: &Store,
        source: &dyn Source,
        gap: u64,
        task: &Task,
        known: Option<&Buffer>,
        desk: &mut Desk,
    ) -> Result<()> {
        let mut is_edge = false;
        let mut patches = self.found[task.boxes.clone()].iter().map(|&(_, request, number)| {
            self.grids[request as usize].patch(number, |axis, cell| {
                is_edge |= (cell + 1) * self.chunks.shape[axis] > self.job.elements.shape[axis];
            })
        });
        let first = patches.next().expect("somebody wants this chunk");
        let rest: Vec<Patch<'_>> = patches.collect();
        let patches = || std::iter::once(&first).chain(&rest);
        let Some(place) = task.place else { return patches().try_for_each(|patch| self.job.fill(patch)) };
        if self.pipeline.is_empty() || self.chunks.is_edge_plain && is_edge {
            let start = store.position(place.address, self.bytes)?;
            return patches().try_for_each(|patch| self.job.plain(source, start, patch, gap, desk));
        }
        let start = store.position(place.address, place.len)?;
        if known.is_none() {
            self.pipeline.fits(place.len, place.mask, self.bytes)?;
        }
        let Desk { room, packed, chunk, gather, converted, .. } = desk;
        let mut decode = |out: &mut [u8]| {
            let range = start..start + place.len;
            let bytes = match source.view(range) {
                Some(bytes) => bytes,
                None => {
                    let len = place.len as usize;
                    let packed = packed.sized(len)?;
                    source.read_at(packed, start)?;
                    packed
                }
            };
            self.pipeline.undo(bytes, place.mask, out, room)
        };
        let (size, wants) = (self.job.size(), self.job.wants);
        let mut decoded = None;
        let bytes: &[u8] = if let Some(known) = known {
            known.bytes()
        } else if let (Some(row), []) = (first.only_row(), &rest[..])
            && row.count * size == self.bytes as usize
            && wants.len() == 1
            && wants[0].is_in_place(size)
        {
            let out = self.job.out(0, &row);
            decode(out)?;
            wants[0].finish(out);
            return Ok(());
        } else if let Some(cache) = self.cache {
            let mut out = cache.room(self.bytes as usize)?;
            decode(out.sized(self.bytes as usize)?)?;
            decoded.insert(out).bytes()
        } else {
            let chunk = chunk.sized(self.bytes as usize)?;
            decode(chunk)?;
            chunk
        };
        for patch in patches() {
            self.job.unpack(bytes, 0, patch, &mut Unpack { gather, converted })?;
        }
        if let (Some(cache), Some(decoded)) = (self.cache, decoded) {
            cache.keep((self.owner, place.address), decoded.into());
        }
        Ok(())
    }
}

/// A source of which some bytes are in memory.
struct Ahead<'a> {
    source: &'a dyn Source,
    start: u64,
    bytes: &'a [u8],
}

impl Source for Ahead<'_> {
    fn size(&self) -> u64 {
        self.source.size()
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        match self.view(at..at + out.len() as u64) {
            Some(bytes) => {
                out.copy_from_slice(bytes);
                Ok(())
            }
            None => self.source.read_at(out, at),
        }
    }

    fn view(&self, range: Range<u64>) -> Option<&[u8]> {
        let here = range.start.checked_sub(self.start).and_then(|start| {
            let end = usize::try_from(range.end - self.start).ok()?;
            self.bytes.get(start as usize..end)
        });
        here.or_else(|| self.source.view(range))
    }
}

/// Parts of a source that is far away, in memory.
struct Fetched {
    /// Where each begins, in order.
    parts: Vec<(u64, Vec<u8>)>,
}

impl Fetched {
    fn new(remote: &dyn crate::store::Remote, mut ranges: Vec<Range<u64>>) -> Result<Self> {
        ranges.sort_by_key(|range| range.start);
        let mut merged: Vec<Range<u64>> = vec![];
        for range in ranges {
            match merged.last_mut() {
                Some(last) if range.start <= last.end.saturating_add(FAR_GAP) => last.end = last.end.max(range.end),
                _ => merged.push(range),
            }
        }
        let bytes = remote.read_many(&merged)?;
        if bytes.len() != merged.len()
            || bytes.iter().zip(&merged).any(|(bytes, range)| bytes.len() as u64 != range.end - range.start)
        {
            return Err(crate::error::Error::File("the source has sent fewer bytes than it should".into()));
        }
        Ok(Self { parts: merged.into_iter().map(|range| range.start).zip(bytes).collect() })
    }
}

impl Source for Fetched {
    fn size(&self) -> u64 {
        self.parts.last().map_or(0, |(start, bytes)| start + bytes.len() as u64)
    }

    fn read_at(&self, out: &mut [u8], at: u64) -> Result<()> {
        match self.view(at..at + out.len() as u64) {
            Some(bytes) => {
                out.copy_from_slice(bytes);
                Ok(())
            }
            None => Err(crate::error::Error::Internal("bytes from far away were not asked for".into())),
        }
    }

    fn view(&self, range: Range<u64>) -> Option<&[u8]> {
        let i = self.parts.partition_point(|part| part.0 <= range.start).checked_sub(1)?;
        let (start, bytes) = &self.parts[i];
        bytes.get((range.start - start) as usize..(range.end - start) as usize)
    }
}
