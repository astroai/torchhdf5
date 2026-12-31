//! Reads a part of a dataset into tensors. Threads decode different chunks at the same time, each of them right into
//! the place where its numbers belong, if the numbers need nothing else.

mod direct;
mod gzip;
mod shown;

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::VecDeque;
use std::fs;
use std::ops::Range;
use std::sync::Arc;

use bolide_base::direct::seems_cached;
use bolide_base::lock::Once;
use bolide_base::recent::{self, Recent};
use bolide_base::slow::{Ranges, Soon};
use bolide_base::{Source, pool, steady};
use bolide_codecs::Buffer;
use bolide_pack::deflate;

use crate::canvas::{Canvas, Stride};
use crate::columns::Want;
use crate::error::{Result, argument, damaged};
use crate::filters::{Gzip, Pipeline, Room};
use crate::glance::{self, go_on};
use crate::index::{Cells, Place, find};
use crate::layout::Chunks;
use crate::near::{Ahead, Coming, FAR_GAP, Fetched};
use crate::patch::{Grid, Patch, Pieces, Row};
use crate::queue;
use crate::request::{Request, apart};
use crate::store::{Origin, Seen, Store};
use gzip::Plan;
pub use gzip::Race;
pub use shown::Whole;

/// Data without filters is split into pieces of about so many bytes, which threads read at the same time.
const PIECE: u64 = 2 << 20;
/// The same for what a disk of this machine still has to deliver. The longer a read is, the less often the disk waits
/// for the next one, and threads that share it in small pieces get in each other's way.
const FROM_DISK: u64 = 64 << 20;
/// Rows with so many bytes between them are read at once, because one read more takes as long as that.
pub const GAP: u64 = 8 << 10;
/// Rows are read at once up to so many bytes, which still fit into a cache.
const AT_ONCE: u64 = 512 << 10;
/// Rows with fewer elements than this are converted together.
const FEW: usize = 64;
/// Rows of so many bytes go right into the tensor.
const LONG: usize = 16 << 10;
/// A thread is worth waking for so many bytes of the tensor.
const FOR_A_THREAD: usize = 128 << 10;
/// So many bytes come from far away together, or more if there is not enough to do for all threads. They are in memory
/// until they are decoded.
const FAR_BATCH: u64 = 8 << 20;
/// So many bytes are on their way at the same time.
const FAR_AHEAD: u64 = 64 << 20;
/// Smaller chunks that follow each other are read together,
const SMALL: u64 = 16 << 10;
/// up to so many bytes.
const AHEAD: u64 = 128 << 10;

/// Chunks that were decoded lately. In a damaged file, two datasets can have the same chunk, so the key is the address of
/// the dataset, and that of the chunk.
pub type Kept = Recent<(u64, u64), Arc<Buffer>>;

/// One call keeps no more bytes than this, unless they belong to a single chunk.
const KEEP_AT_ONCE: usize = 256 << 20;

/// Where the bytes of the elements are.
pub enum Storage<'a> {
    /// One after the other in some source, from this byte on.
    Flat(&'a dyn Source, u64, Where<'a>),
    Chunked {
        store: &'a Store,
        /// The address of the dataset.
        owner: u64,
        chunks: &'a Chunks,
        pipeline: &'a Pipeline,
        /// Which way to unpack gzip is the quickest for them.
        race: &'a Race,
        /// None if nothing should stay in memory.
        kept: Option<&'a Kept>,
    },
    /// Nowhere, because nobody has written any.
    Nowhere,
}

/// What more is known about a source.
#[derive(Clone, Copy)]
pub enum Where<'a> {
    Anywhere,
    /// It is this file. If that is on a disk of this machine, this is what the system shows of it.
    Disk(&'a Arc<fs::File>, Option<&'a Whole>),
    /// This is the same source, which is far away.
    Far(&'a Seen),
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
    /// For several chunks at the same time.
    rooms: [Buffer; deflate::AT_ONCE],
    unpacker: deflate::Unpacker,
}

/// The part of it that takes elements out of their chunk.
struct Unpack<'a> {
    gather: &'a mut Vec<u8>,
    converted: &'a mut Buffer,
}

thread_local! {
    static DESK: RefCell<Desk> = RefCell::default();
}

/// Calls its argument with one row after the other.
type EachRow<'a> = dyn FnMut(&mut dyn FnMut(Row) -> Result<()>) -> Result<()> + 'a;

/// Buffers above this size do not stay with a thread.
const KEPT: usize = 16 << 20;

fn with_desk<T>(work: impl FnOnce(&mut Desk) -> T) -> T {
    DESK.with_borrow_mut(|desk| {
        let answer = work(desk);
        for buffer in [&mut desk.packed, &mut desk.ahead, &mut desk.chunk, &mut desk.converted] {
            buffer.shrink(KEPT);
        }
        desk.rooms.iter_mut().for_each(|room| room.shrink(KEPT));
        desk.room.shrink(KEPT);
        answer
    })
}

/// A chunk, or a piece of data that has none, with everything that is wanted from it.
struct Task {
    /// None if nobody has written it.
    place: Option<Place>,
    /// Whether to keep the chunk when it is decoded.
    stays: bool,
    /// Which boxes want something from it, and the number of the chunk among those of the box.
    boxes: Range<usize>,
}

/// What is already there of a chunk.
enum Have<'a> {
    Nothing,
    /// All of its numbers.
    Numbers(&'a Buffer),
    /// What gzip has packed.
    Unpacked(&'a [u8], &'a Gzip),
}

/// The first ones of these places in a file, if they are close enough to each other for one read. It has no more bytes than
/// `most`, and is empty if it would be only one place.
fn joined(places: impl Iterator<Item = Range<u64>>, most: u64) -> Range<u64> {
    let (mut run, mut count) = (0..0, 0);
    for place in places {
        if count == 0 {
            run = place;
        } else if place.start > run.end + GAP || place.end > run.start + most {
            break;
        } else {
            run.end = run.end.max(place.end);
        }
        count += 1;
    }
    if count > 1 { run } else { 0..0 }
}

/// Fills one canvas for each of the wanted columns.
pub fn read(
    elements: &Elements<'_>,
    requests: &[Request],
    wants: &[Want],
    canvases: &[Canvas<'_>],
    threads: Option<usize>,
) -> Result<()> {
    // Only what has no chunks is quicker with pieces as they are.
    let has_no_chunks = matches!(elements.storage, Storage::Flat(..));
    let requests = &if has_no_chunks { Cow::Borrowed(requests) } else { apart(requests) }[..];
    for request in requests {
        if !request.is_inside(elements.shape) {
            return argument("the selection leaves the dataset");
        }
    }
    let requests: Vec<&Request> = requests.iter().filter(|request| request.count() > 0).collect();
    if requests.is_empty() || wants.is_empty() {
        return Ok(());
    }
    let threads = threads.unwrap_or_else(pool::available).max(1);
    let shown = match &elements.storage {
        Storage::Flat(_, _, Where::Disk(disk, whole)) => Some(*disk).zip(*whole),
        Storage::Chunked { store, pipeline, .. } if pipeline.is_empty() => store.disk().zip(store.whole()),
        _ => None,
    };
    let shows_rows = shown::pays(threads, wants, &requests);
    let job = Job { elements, wants, canvases, threads, shown, shows_whole: Once::new(), shows_rows };
    match &elements.storage {
        Storage::Nowhere => {
            for request in requests {
                job.fill(&Grid::new(request, elements.shape).patch(0, |_, _| ()))?;
            }
            Ok(())
        }
        Storage::Flat(source, base, place) => job.flat(*source, *base, *place, &requests),
        Storage::Chunked { store, owner, chunks, pipeline, race, kept } => {
            job.chunked(store, *owner, chunks, (pipeline, race), *kept, &requests)
        }
    }
}

/// A number for what [`read`] has made, which two different results hardly ever share.
pub fn print(shape: &[u64], requests: &[Request], wants: &[Want], canvases: &[Canvas<'_>]) -> u64 {
    let mut all = 0u64;
    for request in apart(requests).iter().filter(|request| request.count() > 0) {
        let whole = Grid::new(request, shape);
        let done = whole.patch(0, |_, _| ()).rows(&mut |row| {
            for (want, canvas) in wants.iter().zip(canvases) {
                // SAFETY: these places belong to this request, and all threads that have filled them are done.
                #[allow(unsafe_code)]
                let made = unsafe { canvas.part(row.to * want.size, row.count * want.size) };
                all = all.rotate_left(9).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ steady::print(&*made);
            }
            Ok(())
        });
        debug_assert!(done.is_ok());
    }
    all
}

/// Where the first wanted element of an array is that lies in the file as it is, counted in elements.
pub fn first(request: &Request, shape: &[u64]) -> u64 {
    if request.count() == 0 || request.starts.is_some() {
        0
    } else {
        Grid::new(request, shape).patch(0, |_, _| ()).from as u64
    }
}

struct Job<'a> {
    elements: &'a Elements<'a>,
    wants: &'a [Want],
    canvases: &'a [Canvas<'a>],
    /// At most so many.
    threads: usize,
    /// The file, if it can be quicker to look at its pages than to have them copied.
    shown: Option<(&'a Arc<fs::File>, &'a Whole)>,
    /// Whether the system shows all of it already. Only who asks for a box with gaps wants to know.
    shows_whole: Once<bool>,
    /// Whether long rows are copied from there.
    shows_rows: bool,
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

    /// Calls `work` with the places of a box in data without filters that begins at `base`, for [`Soon`].
    fn places(&self, base: u64, patch: &Patch<'_>, work: &mut dyn FnMut(Range<u64>)) {
        let size = self.size() as u64;
        if let Some(whole) = self.dense(base, patch) {
            return work(whole);
        }
        let all = patch.rows(&mut |row| {
            let start = base + row.from as u64 * size;
            let step = row.step as u64 * size;
            if step > GAP + size {
                (0..row.count as u64).for_each(|i| work(start + i * step..start + i * step + size));
            } else {
                work(start..start + (row.count as u64 - 1) * step + size);
            }
            Ok(())
        });
        debug_assert!(all.is_ok());
    }

    /// How long pieces should be on a disk of this machine.
    fn piece(&self, disk: &fs::File, base: u64, requests: &[&Request]) -> u64 {
        let ([request], [want]) = (requests, self.wants) else { return PIECE };
        let row = Grid::new(request, self.elements.shape).patch(0, |_, _| ()).only_row();
        let Some(row) = row.filter(|_| want.is_in_place(self.size())) else { return PIECE };
        let start = base + row.from as u64 * self.size() as u64;
        let range = start..start + row.count as u64 * self.size() as u64;
        let is_cold = || seems_cached(disk, std::slice::from_ref(&range)) == Some(false);
        // One for each thread, because some disks need several reads at the same time.
        let largest = ((range.end - range.start) / self.threads.max(1) as u64).min(FROM_DISK);
        if largest > PIECE && is_cold() { largest } else { PIECE }
    }

    /// Data in one piece, which is split here so that several threads can read it.
    fn flat(&self, source: &dyn Source, base: u64, place: Where<'_>, requests: &[&Request]) -> Result<()> {
        let has_pieces = requests.iter().any(|request| request.starts.is_some());
        if (requests.len() > 1 || has_pieces) && !matches!(place, Where::Far(_)) {
            let mut rows = vec![];
            if requests.iter().all(|request| request.rows(self.elements.shape, &mut rows)) {
                return self.spread(source, base, rows);
            }
        }
        if has_pieces {
            let requests: Vec<Request> = requests.iter().map(|&request| request.clone()).collect();
            return self.flat(source, base, place, &apart(&requests).iter().collect::<Vec<_>>());
        }
        if let (Where::Disk(disk, whole), [request]) = (place, requests)
            && (direct::flat(self, disk, base, request)?
                || whole.is_some() && shown::flat(self, source, disk, base, request)?)
        {
            return Ok(());
        }
        let size = match place {
            Where::Disk(disk, Some(_)) => self.piece(disk, base, requests),
            _ => PIECE,
        };
        let shape = self.elements.shape;
        let mut chunk = vec![1; shape.len()];
        let mut inner = self.size() as u64;
        for axis in (0..shape.len()).rev() {
            chunk[axis] = (size / inner).clamp(1, shape[axis].max(1));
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
        // A piece, and where its first element is.
        let piece = |number: usize| {
            let i = ends.partition_point(|&end| end <= number);
            let before = if i > 0 { ends[i - 1] } else { 0 };
            let mut start = 0;
            let patch = grids[i].patch(number - before, |axis, cell| start += cell * chunk[axis] * steps[axis]);
            (patch, base + start * self.size() as u64)
        };
        let ranges = |number: usize, work: &mut dyn FnMut(Range<u64>)| {
            let (patch, start) = piece(number);
            self.places(start, &patch, work);
        };
        if let Where::Far(file) = place {
            let task = |near: &Fetched<'_>, number: usize, desk: &mut Desk| {
                let (patch, start) = piece(number);
                self.plain(near, start, &patch, desk)
            };
            return self.fetch(file, count, &ranges, &task);
        }
        let soon = Soon::of_copies(source, count, elements as u64 * self.size() as u64, &ranges);
        pool::try_run(count.div_ceil(at_once), threads, |batch| {
            with_desk(|desk| {
                for number in batch * at_once..((batch + 1) * at_once).min(count) {
                    soon.ask(number);
                    let (patch, start) = piece(number);
                    self.plain(source, start, &patch, desk)?;
                }
                Ok(())
            })
        })
    }

    /// Many boxes without gaps, such as the windows of a batch. They can be anywhere, and have elements in common.
    fn spread(&self, source: &dyn Source, base: u64, mut rows: Vec<Row>) -> Result<()> {
        if !rows.is_sorted_by_key(|row| row.from) {
            rows.sort_unstable_by_key(|row| row.from);
        }
        let size = self.size() as u64;
        let bytes = rows.iter().map(|row| row.count as u64 * size).sum();
        let threads = self.threads.min(bytes as usize / FOR_A_THREAD + rows.len() / 1024 + 1);
        // What two threads read may be the same part of the file, so none has less than it takes to read that.
        let at_once = rows.len().div_ceil(if threads > 1 { threads * 8 } else { 1 });
        let ranges = |number: usize, work: &mut dyn FnMut(Range<u64>)| {
            let start = base + rows[number].from as u64 * size;
            work(start..start + rows[number].count as u64 * size);
        };
        let soon = Soon::of_copies(source, rows.len(), bytes, &ranges);
        pool::try_run(rows.len().div_ceil(at_once), threads, |batch| {
            let first = batch * at_once;
            let rows = &rows[first..(first + at_once).min(rows.len())];
            with_desk(|desk| {
                let all = &mut |work: &mut dyn FnMut(Row) -> Result<()>| {
                    rows.iter().zip(first..).try_for_each(|(&row, number)| {
                        soon.ask(number);
                        work(row)
                    })
                };
                self.rows(source, base, all, desk)
            })
        })
    }

    /// Reads the rows of a box from bytes without filters, which begin at `base`.
    fn plain(&self, source: &dyn Source, base: u64, patch: &Patch<'_>, desk: &mut Desk) -> Result<()> {
        if let Some(row) = patch.only_row()
            && self.is_direct(&row)
        {
            return self.direct(source, base, &row);
        }
        if let Some((disk, _)) = self.shown
            && self.shows_rows
            && shown::rows(self, source, disk, base, patch)
        {
            return Ok(());
        }
        let Desk { packed, gather, converted, .. } = desk;
        if let Some(shown) = shown::gaps(self, source, base, patch) {
            self.unpack(shown.bytes(), patch.from, patch, &mut Unpack { gather, converted })?;
            if shown.is_right() {
                return Ok(());
            }
        }
        if let Some(range) = self.dense(base, patch) {
            let bytes = match source.view(range.clone()) {
                Some(bytes) => bytes,
                None => {
                    let packed = packed.sized((range.end - range.start) as usize)?;
                    source.read_at(packed, range.start)?;
                    packed
                }
            };
            return self.unpack(bytes, patch.from, patch, &mut Unpack { gather, converted });
        }
        self.rows(source, base, &mut |work| patch.rows(work), desk)
    }

    /// The bytes from the first element of a box to its last one, if it has so many of them that one read brings all.
    fn dense(&self, base: u64, patch: &Patch<'_>) -> Option<Range<u64>> {
        let size = self.size() as u64;
        let (count, last) = patch.extent();
        let span = (last + 1 - patch.from) as u64 * size;
        let is_dense = span <= AT_ONCE && count as u64 * size >= span / 2 && patch.row() * self.size() < LONG;
        is_dense.then(|| base + patch.from as u64 * size..base + (last + 1) as u64 * size)
    }

    /// Whether a row can go right into the tensor.
    fn is_direct(&self, row: &Row) -> bool {
        row.step == 1 && matches!(self.wants, [want] if want.is_in_place(self.size()))
    }

    fn direct(&self, source: &dyn Source, base: u64, row: &Row) -> Result<()> {
        let out = self.out(0, row);
        source.read_at(out, base + (row.from * self.size()) as u64)?;
        self.wants[0].finish(out);
        Ok(())
    }

    /// Reads rows, those together that are close to each other. `all` calls its argument with each of them.
    fn rows(&self, source: &dyn Source, base: u64, all: &mut EachRow<'_>, desk: &mut Desk) -> Result<()> {
        let size = self.size() as u64;
        let Desk { packed, gather, .. } = desk;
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
        all(&mut |row| {
            // A long row with gaps can have more bytes than fit into memory at once.
            let step = row.step as u64 * size;
            let at_most = if step > GAP + size { 1 } else { (AT_ONCE / step).max(1) as usize };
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
                if self.is_direct(&row) && row.count * self.size() >= LONG {
                    flush(&mut rows, end)?;
                    self.direct(source, base, &row)?;
                    continue;
                }
                // Rows go back if somebody wants the same elements more than once.
                if let Some(first) = rows.first().map(|first| first.from as u64 * size)
                    && (from < first || from > end + GAP || to.max(end) - first > AT_ONCE)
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

    /// Does tasks with bytes from far away. While threads work on some, the bytes of the next ones are on their way.
    fn fetch(
        &self,
        file: &Seen,
        count: usize,
        ranges: &Ranges<'_>,
        task: &(dyn Fn(&Fetched<'_>, usize, &mut Desk) -> Result<()> + Sync),
    ) -> Result<()> {
        // Those of the next tasks, and how many bytes they have with what comes between them.
        let batch = |first: usize| {
            let (mut next, mut bytes, mut wanted) = (first, 0, Vec::<Range<u64>>::new());
            while next < count && (bytes < FAR_BATCH || next - first < self.threads && bytes < FAR_AHEAD) {
                ranges(next, &mut |range| match wanted.last_mut() {
                    Some(last) if (last.start..=last.end.saturating_add(FAR_GAP)).contains(&range.start) => {
                        bytes += range.end.saturating_sub(last.end);
                        last.end = last.end.max(range.end);
                    }
                    _ => {
                        bytes += range.end - range.start;
                        wanted.push(range);
                    }
                });
                next += 1;
            }
            (first..next, bytes, wanted)
        };
        let (mut coming, mut here) = (VecDeque::new(), None);
        let (mut next, mut on_their_way) = (0, 0);
        loop {
            while next < count && on_their_way < FAR_AHEAD {
                let (numbers, bytes, wanted) = batch(next);
                if numbers.end < count {
                    glance::note_long(file.name());
                }
                (next, on_their_way) = (numbers.end, on_their_way + bytes);
                coming.extend(go_on(Coming::new(file, wanted))?.map(|some| (numbers, bytes, some)));
            }
            glance::all()?;
            if next < count {
                // Nobody does the first tasks again and again until all have come.
                glance::end(file.name())?;
            } else {
                queue::ask_more(file, FAR_AHEAD.saturating_sub(on_their_way));
            }
            if let Some((numbers, near)) = here.take() {
                let Range { start, end } = numbers;
                pool::try_run(end - start, self.threads, |i| with_desk(|desk| task(&near, start + i, desk)))?;
            }
            let Some((numbers, bytes, some)) = coming.pop_front() else { return Ok(()) };
            here = Some((numbers, some.wait()?));
            on_their_way -= bytes;
        }
    }

    fn chunked(
        &self,
        store: &Store,
        owner: u64,
        chunks: &Chunks,
        (pipeline, race): (&Pipeline, &Race),
        kept: Option<&Kept>,
        requests: &[&Request],
    ) -> Result<()> {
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
        pipeline.check(found.iter().filter_map(|chunk| chunk.0).fold(u32::MAX, |mask, place| mask & place.mask))?;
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
                _ => tasks.push(Task { place: *place, stays: false, boxes: i..i + 1 }),
            }
        }
        let elements: usize = requests.iter().map(|request| request.count()).sum();
        let wanted = elements.saturating_mul(self.wants.iter().map(|want| want.size).sum());
        let unpacked = tasks.len().saturating_mul(per_chunk as usize);
        let can_stay = is_filtered && (tasks.len() == 1 || unpacked <= KEEP_AT_ONCE);
        // Whether the call takes only a part of its chunks. Then the next one probably wants another part of them.
        let is_part = wanted < unpacked / 4 * 3;
        if let Some(kept) = kept.filter(|_| can_stay) {
            // Whole chunks do not drive out others. What would not stay in the end goes right into the tensor instead.
            let mut more = 0;
            let mut has_room = || {
                more += per_chunk as usize;
                recent::has_room(more)
            };
            for task in &mut tasks {
                // A whole chunk stays only from its second use on, because most programs read each of them once. To keep it
                // takes a tenth of the time for it with gzip, and half of it with the quickest codecs.
                let mut is_worth_it = |place: Place| kept.was_seen((owner, place.address)) && has_room();
                task.stays = task.place.is_some_and(|place| is_part || is_worth_it(place));
            }
        }
        let decoder = Chunked {
            job: self,
            chunks,
            pipeline,
            kept: kept.filter(|_| can_stay),
            is_part,
            owner,
            grids: &grids,
            found: &found,
            bytes: per_chunk,
        };
        // If a few chunks were decoded lately, probably all were, and only what is copied is work.
        let few = tasks.iter().step_by(tasks.len() / 4 + 1);
        let is_known = decoder.kept.is_some() && few.into_iter().all(|task| decoder.known(task).is_some());
        let work = if is_known { wanted } else { unpacked };
        let threads = self.threads.min(work.div_ceil(FOR_A_THREAD)).max(1);
        let ranges = |i: usize, work: &mut dyn FnMut(Range<u64>)| decoder.places(store, &tasks[i], work);
        if let Origin::Far(file) = &store.place {
            return self.fetch(file, tasks.len(), &ranges, &|near, i, desk| {
                let known = decoder.known(&tasks[i]);
                decoder.task(store, near, &tasks[i], known.as_deref().map_or(Have::Nothing, Have::Numbers), desk)
            });
        }
        let places = || tasks.iter().filter_map(|task| task.place);
        let bytes = places().map(|place| place.len).fold(0, u64::saturating_add);
        let gzip = if chunks.is_edge_plain { None } else { Gzip::of(pipeline) }.and_then(|gzip| {
            let count = places().count();
            Plan::new(gzip, race, (count, threads), (per_chunk.saturating_mul(count as u64), bytes))
        });
        let mut at_once = tasks.len().div_ceil(threads * 16).clamp(1, 256);
        if gzip.is_some() {
            at_once = at_once.next_multiple_of(deflate::AT_ONCE);
        }
        if let Some(disk) = store.disk()
            && direct::chunked(&decoder, disk, store, &tasks, gzip.as_ref(), (at_once, threads), bytes)?
        {
            return Ok(());
        }
        let soon = Soon::new(store.source(), tasks.len(), bytes, &ranges);
        let (whole, soon) = ((store, store.source()), |i: usize| soon.ask(i));
        pool::try_run(tasks.len().div_ceil(at_once), threads, |batch| {
            let numbers = batch * at_once..((batch + 1) * at_once).min(tasks.len());
            with_desk(|desk| match &gzip {
                Some(plan) => gzip::near(&decoder, plan, whole, &tasks, numbers, &soon, desk),
                None => decoder.near(whole, &tasks, numbers, &soon, desk),
            })
        })
    }
}

struct Chunked<'a> {
    job: &'a Job<'a>,
    chunks: &'a Chunks,
    pipeline: &'a Pipeline,
    kept: Option<&'a Kept>,
    /// Whether the call takes only a part of its chunks.
    is_part: bool,
    owner: u64,
    grids: &'a [Grid<'a>],
    found: &'a [(Option<Place>, u32, usize)],
    /// Bytes of a whole chunk without filters.
    bytes: u64,
}

impl Chunked<'_> {
    /// The chunk of a task, if it was decoded lately.
    fn known(&self, task: &Task) -> Option<Arc<Buffer>> {
        self.kept?.get((self.owner, task.place?.address))
    }

    /// Calls `work` with the places that a task reads, for [`Soon`].
    fn places(&self, store: &Store, task: &Task, work: &mut dyn FnMut(Range<u64>)) {
        let Some(place) = task.place.filter(|_| self.known(task).is_none()) else { return };
        let Ok(start) = store.position(place.address, place.len) else { return };
        let end = start + place.len;
        if !self.pipeline.is_empty() {
            return work(start..end);
        }
        // In a damaged file, a chunk can be too short.
        let mut inside = |range: Range<u64>| work(range.start.min(end)..range.end.min(end));
        for &(_, request, number) in &self.found[task.boxes.clone()] {
            self.job.places(start, &self.grids[request as usize].patch(number, |_, _| ()), &mut inside);
        }
    }

    /// Does some tasks with chunks of a file that is not far away, in the order of the file. The bytes come from a source
    /// that is the store or has parts of it. `soon` hears about each task before its bytes are read.
    fn near(
        &self,
        (store, source): (&Store, &dyn Source),
        tasks: &[Task],
        numbers: Range<usize>,
        soon: &dyn Fn(usize),
        desk: &mut Desk,
    ) -> Result<()> {
        let mut buffer = std::mem::take(&mut desk.ahead);
        let mut run = 0..0;
        for i in numbers.clone() {
            let task = &tasks[i];
            let known = self.known(task);
            if known.is_none() {
                soon(i);
            }
            let is_ahead = |place: Place| store.position(place.address, 0).is_ok_and(|start| run.contains(&start));
            if known.is_none() && !task.place.is_some_and(is_ahead) {
                run = self.run(store, &tasks[i..numbers.end]);
                // Nothing is ahead if the source has all of it in memory anyway.
                let len = if source.view(run.clone()).is_some() { 0 } else { run.end - run.start };
                source.read_at(buffer.sized(len as usize)?, run.start)?;
            }
            let ahead = Ahead { source, start: run.start, bytes: buffer.bytes() };
            self.task(store, &ahead, task, known.as_deref().map_or(Have::Nothing, Have::Numbers), desk)?;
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
        joined(places, AHEAD)
    }

    /// Where a chunk goes in the tensor, if all of it belongs there as it is, and nowhere else.
    fn direct(&self, task: &Task) -> Option<&mut [u8]> {
        if task.stays {
            return None;
        }
        let [(_, request, number)] = self.found[task.boxes.clone()] else { return None };
        let patch = self.grids[request as usize].patch(number, |_, _| ());
        self.whole(&patch).map(|row| self.job.out(0, &row))
    }

    /// The only row of a box, if it is all of a chunk, and goes to the tensor as it is.
    fn whole(&self, patch: &Patch<'_>) -> Option<Row> {
        let (size, wants) = (self.job.size(), self.job.wants);
        let row = patch.only_row()?;
        (row.count * size == self.bytes as usize && wants.len() == 1 && wants[0].is_in_place(size)).then_some(row)
    }

    fn task(&self, store: &Store, source: &dyn Source, task: &Task, have: Have<'_>, desk: &mut Desk) -> Result<()> {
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
            return patches().try_for_each(|patch| self.job.plain(source, start, patch, desk));
        }
        let start = store.position(place.address, place.len)?;
        if let Have::Nothing = have {
            self.pipeline.fits(place.len, place.mask, self.bytes)?;
        }
        let Desk { room, packed, chunk, gather, converted, .. } = desk;
        let mut decode = |out: &mut [u8]| {
            if let Have::Unpacked(bytes, gzip) = have {
                return gzip.undo_rest(bytes, out, room);
            }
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
        let mut decoded = None;
        let bytes: &[u8] = if let Have::Numbers(known) = have {
            known.bytes()
        } else if let (Some(row), []) = (self.whole(&first), &rest[..])
            && !task.stays
        {
            let out = self.job.out(0, &row);
            decode(out)?;
            self.job.wants[0].finish(out);
            return Ok(());
        } else if task.stays {
            let mut out = Buffer::default();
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
        if let (Some(kept), Some(decoded)) = (self.kept, decoded) {
            kept.keep((self.owner, place.address), Arc::new(decoded), self.bytes as usize, self.is_part);
        }
        Ok(())
    }
}
