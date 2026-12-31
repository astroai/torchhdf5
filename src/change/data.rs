//! Datasets that get other elements, or another shape.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ops::Range;

use bolide_base::pool;

use super::Hand;
use super::header::Draft;
use super::index::{Entry, Tree};
use super::room::Use;
use crate::columns::Item;
use crate::dataset::About;
use crate::error::{Error, Result, argument, damaged, has_room_for, unsupported};
use crate::filters::{Desk, Packed, Pipeline, Room};
use crate::index::{self, Cells, Every, Wanted};
use crate::layout::{Chunks, Index, Layout};
use crate::object::kind;
use crate::patch::{Grid, Leg, Patch};
use crate::places::{self, Places};
use crate::request::{Axis, Request};
use crate::space::{Space, check_new};
use crate::store::Store;
use crate::write::dataset::unit;
use crate::write::out::Out;
use crate::write::pack;
use crate::write::pen;
use crate::write::tree::{Place, UNIT};

/// So many bytes of chunks that have changed stay in memory.
const WAITING: usize = 256 << 20;
/// So many bytes of chunks are packed at once.
const BATCH: usize = 64 << 20;
/// So many bytes are read, changed and written back, if what changes has gaps.
const BAND: usize = 4 << 20;

/// The number of a chunk on each axis.
type Cell = Vec<u64>;

/// The chunks of a dataset that have changed.
pub struct Tray {
    form: Form,
    /// Those that are not in the file yet, and when somebody wrote to them.
    waiting: BTreeMap<Cell, (u64, Vec<u8>)>,
    /// Those that are, although the dataset does not say so yet.
    placed: BTreeMap<Cell, Place>,
}

/// What becomes of the chunks of a dataset that gets shorter.
struct Cut {
    shape: Vec<u64>,
    kept: Vec<Entry>,
    /// Parts of the file that nobody needs then.
    gone: Vec<(u64, u64)>,
    /// Chunks without filters of which a part is outside.
    edges: Vec<Entry>,
}

/// What all chunks of a dataset have in common.
#[derive(Clone)]
struct Form {
    chunk: Vec<u64>,
    /// Bytes of an element, and of a chunk.
    size: usize,
    bytes: usize,
    pipeline: Pipeline,
    is_number: bool,
    /// An element that nobody has written, or nothing for zeros.
    fill: Vec<u8>,
}

/// What a thread needs for the next chunk.
#[derive(Default)]
struct Table {
    room: Room,
    desk: Desk,
    plain: Vec<u8>,
}

thread_local! {
    static TABLE: RefCell<Table> = RefCell::default();
}

/// Elements of a selection, as the file has them. The request says where each of them is.
pub struct Elements<'a> {
    pub request: &'a Request,
    pub bytes: &'a [u8],
    /// Which bytes of an element these are, and how many bytes a whole one has.
    pub part: Range<usize>,
    pub size: usize,
}

impl Tray {
    /// How many chunks wait in memory.
    pub fn count(&self) -> usize {
        self.waiting.len()
    }
}

impl Form {
    fn new(about: &About, chunks: &Chunks) -> Result<Self> {
        let size = about.datatype.size;
        let bytes = chunks.shape.iter().try_fold(size, |bytes, &length| bytes.checked_mul(length as usize));
        let Some(bytes) = bytes.filter(|&bytes| u32::try_from(bytes).is_ok()) else {
            return unsupported("chunks of more than 4 GB cannot be written");
        };
        about.pipeline.check(0)?;
        Ok(Self {
            chunk: chunks.shape.clone(),
            size,
            bytes,
            pipeline: about.pipeline.clone(),
            is_number: matches!(&about.columns[..], [column] if matches!(column.item, Item::Number(_))),
            fill: about.fill().to_vec(),
        })
    }

    fn grid(&self) -> places::Grid<'_> {
        places::Grid { chunk: &self.chunk, size: self.size, is_filtered: !self.pipeline.is_empty() }
    }

    fn empty(&self) -> Vec<u8> {
        if self.fill.is_empty() { vec![0; self.bytes] } else { self.fill.repeat(self.bytes / self.size) }
    }

    fn load(&self, store: &Store, place: &index::Place, room: &mut Room) -> Result<Vec<u8>> {
        load(store, &self.pipeline, self.bytes, place, room)
    }
}

/// The elements of a chunk with so many bytes that the file has.
pub fn load(
    store: &Store,
    pipeline: &Pipeline,
    bytes: usize,
    place: &index::Place,
    room: &mut Room,
) -> Result<Vec<u8>> {
    let start = store.position(place.address, if pipeline.is_empty() { bytes as u64 } else { place.len })?;
    if pipeline.is_empty() {
        let mut plain = vec![0; bytes];
        store.read_into(&mut plain, place.address)?;
        return Ok(plain);
    }
    pipeline.fits(place.len, place.mask, bytes as u64)?;
    let packed = store.source().read_range(start..start + place.len)?;
    let mut plain = vec![0; bytes];
    pipeline.undo(&packed, place.mask, &mut plain, room)?;
    Ok(plain)
}

/// All chunks that a dataset has: where each of them begins, and where it is in the file.
pub fn entries(store: &Store, chunks: &Chunks, bytes: usize, pipeline: &Pipeline, shape: &[u64]) -> Result<Vec<Entry>> {
    let axes: Vec<_> = shape.iter().zip(&chunks.shape).map(|(length, chunk)| Every(length.div_ceil(*chunk))).collect();
    entries_at(store, chunks, bytes, pipeline, shape, &axes)
}

/// The same for some chunks: their numbers along each axis.
pub fn entries_at<W: Wanted>(
    store: &Store,
    chunks: &Chunks,
    bytes: usize,
    pipeline: &Pipeline,
    shape: &[u64],
    axes: &[W],
) -> Result<Vec<Entry>> {
    let mut found = vec![];
    let is_filtered = !pipeline.is_empty();
    index::find(store, chunks, bytes as u64, is_filtered, &Cells { axes }, &mut |i, place| {
        found.push((i, place));
    })?;
    // All filters as a mask, for a chunk without any.
    let no_filters = (0..pipeline.0.len().min(32)).fold(0, |mask, i| mask | 1 << i);
    let entry = |(mut number, place): (usize, index::Place)| {
        let mut start = vec![0; axes.len()];
        for axis in (0..axes.len()).rev() {
            start[axis] = axes[axis].get(number % axes[axis].len()) * chunks.shape[axis];
            number /= axes[axis].len();
        }
        let is_edge =
            start.iter().zip(&chunks.shape).zip(shape).any(|((start, chunk), &length)| start + chunk > length);
        // With a new shape, a chunk can be at the edge that was not there when it was written. Its bytes in the file are still
        // as many as the index says.
        let mask = if chunks.is_edge_plain && is_edge { no_filters } else { place.mask };
        (start, Place { address: place.address, len: place.len as u32, mask })
    };
    Ok(found.into_iter().map(entry).collect())
}

impl Elements<'_> {
    /// Copies elements into a chunk.
    fn put(&self, patch: &Patch<'_>, chunk: &mut [u8]) {
        self.walk(&patch.legs, patch.from, patch.to, chunk);
    }

    fn walk(&self, legs: &[Leg<'_>], from: usize, to: usize, chunk: &mut [u8]) {
        let Self { size, bytes, part, .. } = self;
        let (own, at) = (part.len(), from * size + part.start);
        let element = to * own;
        match *legs {
            [] => chunk[at..at + own].copy_from_slice(&bytes[element..element + own]),
            [Leg::Even { count, from: 1, to: 1 }] if own == *size => {
                let len = count * size;
                chunk[at..at + len].copy_from_slice(&bytes[element..element + len]);
            }
            [Leg::Even { count, from: 1, to: 0 }] if own == *size => {
                let element = &bytes[element..element + size];
                chunk[at..at + count * size].chunks_exact_mut(*size).for_each(|out| out.copy_from_slice(element));
            }
            [Leg::Even { count, from: step, to: next }, ref rest @ ..] => {
                (0..count).for_each(|i| self.walk(rest, from + i * step, to + i * next, chunk));
            }
            [Leg::List { list, start, from: step, to: next }, ref rest @ ..] => {
                for &(element, place) in list {
                    self.walk(rest, from + (element - start) as usize * step, to + place * next, chunk);
                }
            }
        }
    }

    /// Whether a chunk gets all of its elements that belong to the dataset.
    fn fill(&self, patch: &Patch<'_>, inside: usize) -> bool {
        self.part.len() == self.size
            && patch.legs.iter().all(|leg| matches!(leg, Leg::Even { .. }))
            && patch.extent().0 == inside
    }

    /// The elements of a patch as the file has them, if they are one after the other there and here.
    fn row(&self, patch: &Patch<'_>) -> Option<&[u8]> {
        let row = patch.only_row().filter(|_| self.part.len() == self.size)?;
        Some(&self.bytes[row.to * self.size..(row.to + row.count) * self.size])
    }
}

impl Hand<'_> {
    /// Writes elements to a dataset, which is as the file has it now.
    pub fn write_elements(&mut self, about: &About, elements: &Elements<'_>) -> Result<()> {
        if !about.is_here() {
            return unsupported(
                "the elements of this dataset are in other files or datasets, and have to be written there",
            );
        }
        if !elements.request.is_inside(about.shape()) {
            return argument("the selection leaves the dataset");
        }
        if elements.request.count() == 0 {
            return Ok(());
        }
        // Elements that lead to texts and lists have to find them.
        self.reach()?;
        match about.layout() {
            Layout::Compact(bytes) => {
                let mut bytes = bytes.clone();
                elements.put(&whole(elements.request, about.shape()), &mut bytes);
                let mut draft = Draft::read(self.store, about.address)?;
                draft.set(kind::LAYOUT, pen::compact(&bytes));
                self.put(draft)
            }
            Layout::Contiguous(address) => self.flat(about, *address, elements),
            Layout::Chunked(chunks) => {
                self.with_tray(about, chunks, |hand, tray| hand.chunked(about, chunks, tray, elements))?;
                self.make_room()
            }
            Layout::Virtual(_) => unsupported("a virtual dataset has no elements of its own"),
        }
    }

    /// Does something with the chunks of a dataset that are not in the file yet.
    fn with_tray(
        &mut self,
        about: &About,
        chunks: &Chunks,
        work: impl FnOnce(&mut Self, &mut Tray) -> Result<()>,
    ) -> Result<()> {
        let mut tray = match self.state.trays.remove(&about.address) {
            Some(tray) => tray,
            None => Tray { form: Form::new(about, chunks)?, waiting: BTreeMap::new(), placed: BTreeMap::new() },
        };
        let done = work(self, &mut tray);
        self.state.trays.insert(about.address, tray);
        done
    }

    /// Writes the chunk that begins at `start` as somebody else has packed it.
    pub fn write_packed(&mut self, about: &About, start: &[u64], chunk: Packed) -> Result<()> {
        let chunks = about.chunk_at(start)?;
        let cell = start.iter().zip(&chunks.shape).map(|(start, chunk)| start / chunk).collect();
        self.reach()?;
        self.with_tray(about, chunks, |hand, tray| {
            let (len, bytes, pipeline) = (chunk.bytes().len() as u64, tray.form.bytes as u64, &tray.form.pipeline);
            if u32::try_from(len).is_err() {
                return argument("a chunk has less than 4 GiB");
            }
            if !pipeline.is_used(chunk.mask) && len != bytes {
                return argument(format!("the chunk has {bytes} bytes, and got {len}"));
            }
            if pipeline.fits(len, chunk.mask, bytes).is_err() {
                return argument(format!("{len} bytes cannot become the {bytes} that the chunk has"));
            }
            hand.place(tray, vec![cell], &[chunk])
        })
    }

    /// Writes to a dataset in one piece.
    fn flat(&mut self, about: &About, address: Option<u64>, elements: &Elements<'_>) -> Result<()> {
        let size = about.datatype.size;
        let shape = about.shape();
        let patch = whole(elements.request, shape);
        if let Some(address) = address {
            return self.spread(address, &patch, elements);
        }
        let count = shape.iter().product::<u64>() as usize;
        let bytes = (count * size) as u64;
        let (address, is_clean) = self.take(bytes, unit(bytes), Use::Numbers);
        if !(is_clean && about.fill().is_empty() || elements.fill(&patch, count)) {
            self.fill(address, bytes, about.fill())?;
        }
        self.reach()?;
        self.spread(address, &patch, elements)?;
        let mut draft = Draft::read(self.store, about.address)?;
        draft.set(kind::LAYOUT, pen::flat(address, bytes));
        self.put(draft)
    }

    /// Writes the same element again and again.
    fn fill(&mut self, address: u64, bytes: u64, element: &[u8]) -> Result<()> {
        let element = if element.is_empty() { &[0] } else { element };
        let band = element.repeat((BAND / element.len()).max(1));
        let mut at = 0;
        while at < bytes {
            let len = (bytes - at).min(band.len() as u64);
            self.write_at(&band[..len as usize], address + at)?;
            at += len;
        }
        Ok(())
    }

    /// Writes elements to the parts of other files that have those of a dataset.
    pub fn write_raw(&mut self, about: &About, raw: &mut dyn Flat, elements: &Elements<'_>) -> Result<()> {
        if !elements.request.is_inside(about.shape()) {
            return argument("the selection leaves the dataset");
        }
        if elements.request.count() > 0 {
            spread(raw, &whole(elements.request, about.shape()), elements)?;
            self.store.forget();
        }
        Ok(())
    }

    /// Writes elements to a part of the file in which they lie as in memory.
    fn spread(&mut self, base: u64, patch: &Patch<'_>, elements: &Elements<'_>) -> Result<()> {
        spread(&mut Piece { hand: self, base }, patch, elements)
    }
    fn chunked(&mut self, about: &About, chunks: &Chunks, tray: &mut Tray, elements: &Elements<'_>) -> Result<()> {
        let (store, shape) = (self.store, about.shape());
        let form = tray.form.clone();
        check_room(elements.request, &form.chunk)?;
        let grid = Grid::new(elements.request, &form.chunk);
        let threads = self.threads();
        let at_once = (BATCH / form.bytes).max(threads).min(1 << 12);
        // Where the file has chunks of which only a part changes.
        let mut known: Option<BTreeMap<usize, index::Place>> = None;
        for first in (0..grid.count()).step_by(at_once) {
            let (mut full, mut parts) = (vec![], vec![]);
            for number in first..grid.count().min(first + at_once) {
                let mut cell = vec![0; shape.len()];
                let patch = grid.patch(number, |axis, i| cell[axis] = i);
                let inside = cell
                    .iter()
                    .zip(&form.chunk)
                    .zip(shape)
                    .map(|((i, chunk), length)| (length - i * chunk).min(*chunk));
                let inside = inside.product::<u64>() as usize;
                if form.pipeline.is_empty() {
                    let is_whole = elements.fill(&patch, inside);
                    parts.push((cell, patch, number, is_whole));
                } else if elements.fill(&patch, inside) {
                    full.push((cell, patch, inside * form.size == form.bytes));
                } else if let Some((_, plain)) = tray.waiting.get_mut(&cell) {
                    elements.put(&patch, plain);
                } else {
                    parts.push((cell, patch, number, false));
                }
            }
            let mut place = |tray: &Tray, cell: &Cell, number: usize| -> Result<Option<index::Place>> {
                if let Some(place) = tray.placed.get(cell) {
                    return Ok(Some(index::Place { address: place.address, len: place.len.into(), mask: place.mask }));
                }
                if known.is_none() {
                    let mut found = BTreeMap::new();
                    let cells = Cells { axes: &grid.cells };
                    index::find(
                        store,
                        chunks,
                        form.bytes as u64,
                        !form.pipeline.is_empty(),
                        &cells,
                        &mut |i, place| {
                            found.insert(i, place);
                        },
                    )?;
                    known = Some(found);
                }
                Ok(known.as_ref().and_then(|known| known.get(&number).copied()))
            };
            if form.pipeline.is_empty() {
                for (cell, patch, number, is_whole) in parts {
                    let address = match place(tray, &cell, number)? {
                        Some(place) => place.address,
                        None => {
                            let bytes = form.bytes as u64;
                            let (address, is_clean) = self.take(bytes, 8, Use::Numbers);
                            if !is_whole && !(is_clean && form.fill.is_empty())
                                || is_whole && patch.extent().0 * form.size != form.bytes
                            {
                                self.fill(address, bytes, &form.fill)?;
                            }
                            self.reach()?;
                            tray.placed.insert(cell, Place { address, len: bytes as u32, mask: 0 });
                            address
                        }
                    };
                    self.spread(address, &patch, elements)?;
                }
                continue;
            }
            self.pack_full(tray, &form, elements, full, threads)?;
            // Chunks of which only a part changes come from the file, and stay in memory for the next part.
            let parts: Vec<_> = parts
                .into_iter()
                .map(|(cell, patch, number, _)| Ok((place(tray, &cell, number)?, cell, patch)))
                .collect::<Result<_>>()?;
            let is_edge = |cell: &Cell| {
                cell.iter().zip(&form.chunk).zip(shape).any(|((i, chunk), &length)| (i + 1) * chunk > length)
            };
            let form = &form;
            let loaded = pool::map_each(parts, threads, |(place, cell, patch)| {
                let mut plain = match place {
                    None => form.empty(),
                    Some(place) if chunks.is_edge_plain && is_edge(&cell) && !tray.placed.contains_key(&cell) => {
                        let mut plain = vec![0; form.bytes];
                        store.read_into(&mut plain, place.address)?;
                        plain
                    }
                    Some(place) => TABLE.with_borrow_mut(|table| form.load(store, &place, &mut table.room))?,
                };
                elements.put(&patch, &mut plain);
                Ok::<_, Error>((cell, plain))
            })?;
            for (cell, plain) in loaded {
                self.state.waiting += plain.len();
                self.state.clock += 1;
                tray.waiting.insert(cell, (self.state.clock, plain));
            }
            self.make_room_in(tray)?;
        }
        Ok(())
    }

    /// Packs chunks that change completely, and writes them. For each there is whether all of it is in the dataset.
    fn pack_full(
        &mut self,
        tray: &mut Tray,
        form: &Form,
        elements: &Elements<'_>,
        full: Vec<(Cell, Patch<'_>, bool)>,
        threads: usize,
    ) -> Result<()> {
        let mut packed: Vec<Packed> = vec![];
        packed.resize_with(full.len(), Packed::default);
        let work: Vec<_> = full.iter().zip(&mut packed).collect();
        pool::run_each(work, threads, |((_, patch, is_inside), out)| {
            TABLE.with_borrow_mut(|table| {
                let Table { desk, plain, .. } = table;
                if let Some(row) = elements.row(patch).filter(|row| *is_inside && row.len() == form.bytes) {
                    return form.pipeline.apply(row, form.is_number, desk, out);
                }
                if *is_inside {
                    plain.resize(form.bytes, 0);
                } else {
                    *plain = form.empty();
                }
                elements.put(patch, plain);
                form.pipeline.apply(plain, form.is_number, desk, out)
            })
        })?;
        self.place(tray, full.into_iter().map(|(cell, ..)| cell).collect(), &packed)
    }

    /// Writes packed chunks to where there is room.
    fn place(&mut self, tray: &mut Tray, cells: Vec<Cell>, packed: &[Packed]) -> Result<()> {
        let mut places = vec![];
        pack::write(self, packed, &mut places)?;
        for (cell, place) in cells.into_iter().zip(places) {
            if let Some((_, plain)) = tray.waiting.remove(&cell) {
                self.state.waiting -= plain.len();
            }
            if let Some(old) = tray.placed.insert(cell, place) {
                // The file has never said that it is there.
                self.state.rooms.free(old.address..old.address + u64::from(old.len));
            }
        }
        Ok(())
    }

    /// Writes chunks that wait: all of them, or those to which nobody has written since then.
    fn pack_waiting(&mut self, tray: &mut Tray, until: u64) -> Result<()> {
        let form = tray.form.clone();
        let threads = self.threads();
        let at_once = (BATCH / form.bytes).max(threads);
        let cells: Vec<Cell> =
            tray.waiting.iter().filter(|(_, (time, _))| *time <= until).map(|(cell, _)| cell.clone()).collect();
        for some in cells.chunks(at_once) {
            let mut packed: Vec<Packed> = vec![];
            packed.resize_with(some.len(), Packed::default);
            let work: Vec<_> = some.iter().zip(&mut packed).collect();
            pool::run_each(work, threads, |(cell, out)| {
                TABLE.with_borrow_mut(|table| {
                    form.pipeline.apply(&tray.waiting[cell].1, form.is_number, &mut table.desk, out)
                })
            })?;
            self.place(tray, some.to_vec(), &packed)?;
        }
        Ok(())
    }

    /// Writes some chunks of a dataset if too many wait in memory.
    fn make_room_in(&mut self, tray: &mut Tray) -> Result<()> {
        let most = WAITING.max(2 * tray.form.bytes);
        let own = tray.waiting.len() * tray.form.bytes;
        if self.state.waiting <= most || own < most / 2 {
            return Ok(());
        }
        let mut times: Vec<u64> = tray.waiting.values().map(|(time, _)| *time).collect();
        times.sort_unstable();
        self.pack_waiting(tray, times[times.len() / 2])
    }

    /// The same for all datasets together.
    fn make_room(&mut self) -> Result<()> {
        while self.state.waiting > WAITING {
            let oldest = |tray: &Tray| tray.waiting.values().map(|(time, _)| *time).min();
            let trays = self.state.trays.iter().filter_map(|(address, tray)| Some((oldest(tray)?, *address)));
            // One chunk can have more bytes than all of them should have.
            let (Some((_, address)), true) = (trays.min(), self.state.count_waiting() > 1) else { break };
            let Some(mut tray) = self.state.trays.remove(&address) else { break };
            let done = self.pack_waiting(&mut tray, u64::MAX);
            self.state.trays.insert(address, tray);
            done?;
        }
        Ok(())
    }

    /// Writes everything that waits, for one dataset, or for all.
    pub fn settle(&mut self, dataset: Option<u64>) -> Result<()> {
        let all: Vec<u64> = self.state.trays.keys().copied().collect();
        let is_asked = |address: u64| dataset.is_none_or(|dataset| dataset == address);
        for address in all.into_iter().filter(|&address| is_asked(address)) {
            let Some(mut tray) = self.state.trays.remove(&address) else { continue };
            let done = self.pack_waiting(&mut tray, u64::MAX).and_then(|()| self.tell(address, &mut tray));
            if done.is_err() {
                self.state.trays.insert(address, tray);
            }
            done?;
        }
        // Those that got longer without new chunks.
        for address in self.store.new_shapes().into_iter().filter(|&address| is_asked(address)) {
            let mut draft = Draft::read(self.store, address)?;
            self.set_new_shape(address, &mut draft)?;
            self.put(draft)?;
            self.store.keep_shape(address, None);
        }
        Ok(())
    }

    /// Gives a dataset the shape that waits for it, and says whether there is one.
    fn set_new_shape(&self, address: u64, draft: &mut Draft) -> Result<bool> {
        let Some(shape) = self.store.shape_of(address) else { return Ok(false) };
        draft.set_shape(&Space { shape, ..self.space_of(draft)? });
        Ok(true)
    }

    fn space_of(&self, draft: &Draft) -> Result<Space> {
        match draft.find(kind::DATASPACE) {
            Some(line) => Space::parse(&draft.body(self.store, line)?, self.store.sizes),
            None => damaged("a dataset has no shape"),
        }
    }

    /// Writes an index that knows all chunks.
    fn tell(&mut self, address: u64, tray: &mut Tray) -> Result<()> {
        if tray.placed.is_empty() {
            return Ok(());
        }
        let form = &tray.form;
        let start = |cell: &Cell| cell.iter().zip(&form.chunk).map(|(i, chunk)| i * chunk).collect::<Vec<u64>>();
        let new: Vec<Entry> = tray.placed.iter().map(|(cell, place)| (start(cell), *place)).collect();
        let mut draft = Draft::read(self.store, address)?;
        // The new shape and the new chunks come into the file in one step.
        let is_longer = self.set_new_shape(address, &mut draft)?;
        let (space, chunks) = self.chunks_of(&draft, form.size)?;
        let places = match chunks.index {
            Index::NewTree(tree) if self.is_newer() => Places::open(self.store, tree, form.grid())?,
            _ => None,
        };
        match (places, &chunks.index) {
            (Some(places), _) => {
                // Chunks behind the end of the dataset do no harm, so the shape can come after them.
                places.change(self, &new)?;
                if is_longer {
                    self.put(draft)?;
                }
            }
            (_, &Index::OldTree(root)) if !self.is_newer() => {
                self.change_index(draft, form, Some(root), &new, vec![])?
            }
            (_, Index::Nothing) => self.change_index(draft, form, None, &new, vec![])?,
            _ => {
                // Trees can change, unlike some others.
                let old = self.entries(&chunks, form, &space.shape)?;
                let mut all: BTreeMap<Vec<u64>, Place> = old.into_iter().collect();
                let gone = new.iter().filter_map(|(start, _)| all.get(start).map(|old| (old.address, old.len.into())));
                let mut gone = gone.collect();
                self.list_index(&chunks, form, &mut gone)?;
                all.extend(new);
                self.change_index(draft, form, None, &all.into_iter().collect::<Vec<_>>(), gone)?;
            }
        }
        tray.placed.clear();
        if is_longer {
            self.store.keep_shape(address, None);
        }
        Ok(())
    }

    /// Writes an index with these chunks, and makes the dataset have it. `gone` are parts of the file that nobody needs then.
    fn change_index(
        &mut self,
        mut draft: Draft,
        form: &Form,
        root: Option<u64>,
        new: &[Entry],
        gone: Vec<(u64, u64)>,
    ) -> Result<()> {
        let (message, change) = self.new_index(&form.grid(), root, new)?;
        draft.set(kind::LAYOUT, message);
        change.left.iter().chain(&gone).for_each(|&(address, bytes)| self.leave(address, bytes));
        self.put(draft)?;
        change.neighbours.iter().try_for_each(|(at, address)| self.write_here(&address.to_le_bytes(), *at))
    }

    /// Writes an index for a new dataset. The answer is the message about it.
    pub fn index_of(&mut self, grid: &places::Grid<'_>, chunks: &[Entry]) -> Result<Vec<u8>> {
        Ok(self.new_index(grid, None, chunks)?.0)
    }

    fn new_index(
        &mut self,
        grid: &places::Grid<'_>,
        root: Option<u64>,
        new: &[Entry],
    ) -> Result<(Vec<u8>, super::index::Change)> {
        if self.is_newer() {
            return Ok((grid.write(self, new.iter().cloned())?, super::index::Change::default()));
        }
        let half = self.state.halves.chunks;
        let tree = Tree { store: self.store, half, chunk: grid.chunk, element: grid.size as u64 };
        let rooms = &mut self.state.rooms;
        let (root, mut change) = tree.change(root, new, &mut |bytes| rooms.take(bytes, UNIT, Use::Structure))?;
        change.finish(&tree, &mut |bytes, address| self.write_at(bytes, address))?;
        Ok((pen::chunked(root, grid.chunk, grid.size), change))
    }

    /// Which parts of the file the index of a dataset has, if it is a tree as we write it.
    fn list_index(&self, chunks: &Chunks, form: &Form, gone: &mut Vec<(u64, u64)>) -> Result<()> {
        match chunks.index {
            Index::OldTree(root) => {
                let half = self.state.halves.chunks;
                let tree = Tree { store: self.store, half, chunk: &form.chunk, element: form.size as u64 };
                tree.nodes(root, None, gone)?;
            }
            Index::NewTree(tree) => {
                if let Some(places) = Places::open(self.store, tree, form.grid())? {
                    gone.extend(places.parts(self.store, false)?);
                }
            }
            _ => (),
        }
        Ok(())
    }

    /// The shape of a dataset, and what it says about its chunks.
    fn chunks_of(&self, draft: &Draft, size: usize) -> Result<(Space, Chunks)> {
        let space = self.space_of(draft)?;
        let layout = match draft.find(kind::LAYOUT) {
            Some(line) => Layout::parse(&line.data, self.store.sizes, &space, size as u64)?,
            None => return damaged("a dataset has no layout"),
        };
        match layout {
            Layout::Chunked(chunks) => Ok((space, chunks)),
            _ => argument("only a dataset with chunks can change its shape. Give it a maxshape when it is made"),
        }
    }

    /// All chunks that the file has.
    fn entries(&self, chunks: &Chunks, form: &Form, shape: &[u64]) -> Result<Vec<Entry>> {
        let store = self.store;
        if let Index::OldTree(root) = chunks.index {
            let tree = Tree { store, half: self.state.halves.chunks, chunk: &form.chunk, element: form.size as u64 };
            return tree.entries(root);
        }
        entries(store, chunks, form.bytes, &form.pipeline, shape)
    }

    /// Gives a dataset another shape. Elements that it gets have the fill value, and those that it loses are gone.
    pub fn resize(&mut self, about: &About, shape: &[u64]) -> Result<()> {
        let old = about.shape().to_vec();
        if shape.len() != old.len() {
            return argument(format!("the dataset has {} axes, and {shape:?} has {}", old.len(), shape.len()));
        }
        let mut draft = Draft::read(self.store, about.address)?;
        let is_raw = !about.raw.is_empty();
        let mut space = if is_raw { self.space_of(&draft)? } else { self.chunks_of(&draft, about.datatype.size)?.0 };
        for (axis, (length, most)) in shape.iter().zip(&space.most).enumerate() {
            if let Some(most) = most.filter(|most| length > most) {
                return argument(format!("axis {axis} of the dataset cannot get longer than {most}"));
            }
        }
        if old == shape {
            return Ok(());
        }
        check_new(shape, about.datatype.size as u64)?;
        if is_raw {
            // The files stay as they are.
            space.shape = shape.to_vec();
            draft.set_shape(&space);
            draft
                .set(kind::LAYOUT, pen::flat(pen::NOWHERE, shape.iter().product::<u64>() * about.datatype.size as u64));
            return self.put(draft);
        }
        if !about.pipeline.is_empty() && self.chunks_of(&draft, about.datatype.size)?.1.is_edge_plain {
            self.say_which_are_plain(about)?;
        }
        if shape.iter().zip(&old).all(|(new, old)| new >= old) {
            self.store.keep_shape(about.address, Some(shape));
            return Ok(());
        }
        self.settle(Some(about.address))?;
        draft = Draft::read(self.store, about.address)?;
        // What can go wrong with a damaged file does so before anything is lost.
        let (_, chunks) = self.chunks_of(&draft, about.datatype.size)?;
        let form = Form::new(about, &chunks)?;
        let mut tray = Tray { form, waiting: BTreeMap::new(), placed: BTreeMap::new() };
        let cut = match self.prepare_cut(&chunks, &mut tray, &old, shape) {
            Ok(cut) => cut,
            Err(error) => {
                self.forget(&tray);
                return Err(error);
            }
        };
        space.shape = shape.to_vec();
        draft.set_shape(&space);
        self.put(draft)?;
        self.cut(about.address, tray, cut)
    }

    /// A dataset can say that its chunks at the end have no filters. With another shape, others are at the end. So this says
    /// for each chunk whether it has filters, and no longer for all of them.
    fn say_which_are_plain(&mut self, about: &About) -> Result<()> {
        self.settle(Some(about.address))?;
        let draft = Draft::read(self.store, about.address)?;
        let (space, chunks) = self.chunks_of(&draft, about.datatype.size)?;
        if !chunks.is_edge_plain {
            return Ok(());
        }
        let form = Form::new(about, &chunks)?;
        let all = self.entries(&chunks, &form, &space.shape)?;
        let mut gone = vec![];
        self.list_index(&chunks, &form, &mut gone)?;
        self.change_index(draft, &form, None, &all, gone)
    }

    /// Looks for the chunks of a dataset that are outside of its new shape, and takes the elements out of others that are.
    /// Those with filters come to the tray.
    fn prepare_cut(&mut self, chunks: &Chunks, tray: &mut Tray, old: &[u64], shape: &[u64]) -> Result<Cut> {
        let form = tray.form.clone();
        let (mut kept, mut gone, mut edges) = (vec![], vec![], vec![]);
        let all = self.entries(chunks, &form, old)?;
        for (start, place) in all {
            if start.iter().zip(shape).any(|(start, length)| start >= length) {
                gone.push((place.address, place.len.into()));
                continue;
            }
            let is_cut = |axis: usize| shape[axis] < old[axis] && start[axis] + form.chunk[axis] > shape[axis];
            if (0..shape.len()).any(is_cut) {
                edges.push((start.clone(), place));
            }
            kept.push((start, place));
        }
        if !gone.is_empty() {
            self.list_index(chunks, &form, &mut gone)?;
        }
        if form.pipeline.is_empty() {
            for (_, place) in &edges {
                self.store.position(place.address, form.bytes as u64)?;
            }
            return Ok(Cut { kept, gone, edges, shape: shape.to_vec() });
        }
        for (start, place) in edges {
            let chunk = self.cut_chunk(&form, &start, &place, shape)?;
            let cell = start.iter().zip(&form.chunk).map(|(start, chunk)| start / chunk).collect();
            self.state.waiting += chunk.len();
            self.state.clock += 1;
            tray.waiting.insert(cell, (self.state.clock, chunk));
            self.make_room_in(tray)?;
        }
        Ok(Cut { kept, gone, edges: vec![], shape: shape.to_vec() })
    }

    /// The elements of a chunk that are inside of a shape, and the fill value for the others.
    fn cut_chunk(&self, form: &Form, start: &[u64], place: &Place, shape: &[u64]) -> Result<Vec<u8>> {
        let place = index::Place { address: place.address, len: place.len.into(), mask: place.mask };
        let plain = form.load(self.store, &place, &mut Room::default())?;
        let inside = |axis: usize| Axis::Range {
            start: 0,
            step: 1,
            count: form.chunk[axis].min(shape[axis] - start[axis]) as usize,
        };
        let mut request = Request::new((0..shape.len()).map(inside).collect());
        let mut step = 1;
        for axis in (0..shape.len()).rev() {
            request.steps[axis] = step;
            step *= form.chunk[axis] as usize;
        }
        let mut chunk = form.empty();
        let size = form.size;
        Elements { request: &request, bytes: &plain, part: 0..size, size }
            .put(&whole(&request, &form.chunk), &mut chunk);
        Ok(chunk)
    }

    /// Takes out of a dataset what is outside of its new shape, which the file has already.
    fn cut(&mut self, address: u64, tray: Tray, cut: Cut) -> Result<()> {
        if !cut.gone.is_empty() {
            let draft = Draft::read(self.store, address)?;
            self.change_index(draft, &tray.form, None, &cut.kept, cut.gone)?;
        }
        for (start, place) in cut.edges {
            let chunk = self.cut_chunk(&tray.form, &start, &place, &cut.shape)?;
            self.write_at(&chunk, place.address)?;
        }
        self.state.trays.insert(address, tray);
        self.settle(Some(address))
    }

    /// Lets others have the room of chunks that no index knows yet.
    fn forget(&mut self, tray: &Tray) {
        self.state.waiting -= tray.waiting.values().map(|(_, plain)| plain.len()).sum::<usize>();
        for place in tray.placed.values() {
            self.leave(place.address, place.len.into());
        }
    }

    /// Lets others have the room of a dataset that nobody can reach any more.
    pub fn leave_dataset(&mut self, draft: &Draft, address: u64) -> Result<()> {
        if let Some(tray) = self.state.trays.remove(&address) {
            self.forget(&tray);
        }
        let Some(datatype) = draft.find(kind::DATATYPE) else { return Ok(()) };
        let size = crate::datatype::Datatype::parse(&draft.body(self.store, datatype)?)?.size;
        let Some(line) = draft.find(kind::LAYOUT) else { return Ok(()) };
        // How long a dataset in one piece is, is behind its address.
        if let (Some([3 | 4, 1]), Some(rest)) = (line.data.get(..2), line.data.get(2..18)) {
            let number = |at: usize| rest[at..].first_chunk().map_or(0, |bytes| u64::from_le_bytes(*bytes));
            if number(0) != pen::NOWHERE && draft.find(kind::EXTERNAL_FILES).is_none() {
                self.leave(number(0), number(8));
            }
            return Ok(());
        }
        self.store.keep_shape(address, None);
        let Ok((_, chunks)) = self.chunks_of(draft, size) else { return Ok(()) };
        if let Index::OldTree(root) = chunks.index {
            let tree =
                Tree { store: self.store, half: self.state.halves.chunks, chunk: &chunks.shape, element: size as u64 };
            let mut gone = vec![];
            tree.nodes(root, None, &mut gone)?;
            gone.extend(tree.entries(root)?.iter().map(|(_, place)| (place.address, place.len.into())));
            gone.into_iter().for_each(|(address, bytes)| self.leave(address, bytes));
        }
        let grid = places::Grid { chunk: &chunks.shape, size, is_filtered: draft.find(kind::FILTERS).is_some() };
        if let Index::NewTree(tree) = chunks.index
            && let Some(places) = Places::open(self.store, tree, grid)?
        {
            places.parts(self.store, true)?.into_iter().for_each(|(address, bytes)| self.leave(address, bytes));
        }
        Ok(())
    }
}

/// Where the elements of a dataset lie one after the other. All places count from the first one.
pub trait Flat {
    fn get(&mut self, out: &mut [u8], at: u64) -> Result<()>;
    fn put(&mut self, bytes: &[u8], at: u64) -> Result<()>;
}

/// A part of the file.
struct Piece<'h, 'a> {
    hand: &'h mut Hand<'a>,
    base: u64,
}

impl Flat for Piece<'_, '_> {
    fn get(&mut self, out: &mut [u8], at: u64) -> Result<()> {
        self.hand.store.read_into(out, self.base + at)
    }

    fn put(&mut self, bytes: &[u8], at: u64) -> Result<()> {
        self.hand.write_long(bytes, self.base + at, None)
    }
}

fn spread(flat: &mut dyn Flat, patch: &Patch<'_>, elements: &Elements<'_>) -> Result<()> {
    let size = elements.size;
    let at = (patch.from * size) as u64;
    if let Some(row) = elements.row(patch) {
        return flat.put(row, at);
    }
    let (_, last) = patch.extent();
    let span = (last + 1 - patch.from) * size;
    if let ([leg, rest @ ..], true) = (&patch.legs[..], span > BAND) {
        // Each step of the first axis on its own.
        let mut part = Patch { legs: rest.to_vec(), ..*patch };
        let mut step = |from: usize, to: usize| {
            (part.from, part.to) = (patch.from + from, patch.to + to);
            spread(flat, &part, elements)
        };
        return match *leg {
            Leg::Even { count, from, to } => (0..count).try_for_each(|i| step(i * from, i * to)),
            Leg::List { list, start, from, to } => {
                list.iter().try_for_each(|&(element, place)| step((element - start) as usize * from, place * to))
            }
        };
    }
    let mut band = vec![0; span];
    flat.get(&mut band, at)?;
    elements.put(&Patch { from: 0, ..patch.clone() }, &mut band);
    flat.put(&band, at)
}

/// One number can go to all elements of a dataset, and a damaged file can say that these are more than any computer has.
fn check_room(request: &Request, chunk: &[u64]) -> Result<()> {
    let most =
        request.axes.iter().zip(chunk).fold(0, |sum: u64, (axis, &chunk)| sum.saturating_add(axis.most_chunks(chunk)));
    // The grid has the number of each chunk, and which elements go there.
    let has_room = most < 1 << 20 || usize::try_from(most).is_ok_and(has_room_for::<[usize; 3]>);
    if has_room { Ok(()) } else { Err(Error::Memory(format!("there is no room for a list of {most} chunks"))) }
}

/// A selection of an array that is in one piece.
fn whole<'a>(request: &'a Request, shape: &'a [u64]) -> Patch<'a> {
    // An axis without elements has no chunks.
    Grid::new(request, shape).patch(0, |_, _| ())
}
