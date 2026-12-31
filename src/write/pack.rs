//! Splits data into chunks and packs them, on several threads.

use std::cell::RefCell;

use bolide_base::pool;
use bolide_codecs::Buffer;

use super::out::Out;
use super::pen::{self, Type};
use super::tree::{self, Place};
use crate::datatype::Datatype;
use crate::error::{Error, Result, argument};
use crate::file::Folders;
use crate::filters::options::{LZ4, ZSTD};
use crate::filters::{Desk, Filter, Packed, Pipeline, id, scaleoffset};
use crate::outside;
use crate::places::Grid;
use crate::virtuals::new::VirtualSource;

/// How the chunks become smaller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Codec {
    /// The level is from 0 to 9. Every HDF5 library has this one. For most numbers, 1 to 4 are the same.
    Gzip(u8),
    /// Others need a plugin for this, such as the package hdf5plugin.
    Zstd(i32),
    /// The same goes for this one. It packs less, and is the quickest to read.
    Lz4,
    /// h5py has this one. It is quick, and packs less than the others.
    Lzf,
    /// Any other filter: its number, and the options that a program gives.
    Other(u16, Vec<u32>),
}

/// Whether a dataset is split into chunks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum Split {
    /// Only if it has to be, because of a codec, or because it grows.
    #[default]
    IfNeeded,
    /// With a shape that suits most uses.
    Usual,
    /// With this shape.
    Into(Vec<usize>),
}

/// How a dataset is stored. The default is in one piece.
#[derive(Clone, Debug, Default)]
pub struct Packing {
    pub codec: Option<Codec>,
    /// Whether the codec can be one that nobody here knows. Then chunks go into the file as they are, unless a program
    /// packs them itself, and writes them with [`Dataset::write_chunk`](crate::Dataset::write_chunk).
    pub allows_unknown: bool,
    pub split: Split,
    /// Whether the first bytes of all numbers come first, then all second bytes, and so on. This helps the codec, so it
    /// is what happens if nobody says no.
    pub shuffle: Option<bool>,
    /// How many decimal places of floats stay, which makes them smaller. Whole numbers all stay, and get at least so many bits,
    /// for which 0 is a good choice.
    pub scale: Option<i32>,
    /// Whether each chunk gets a checksum. Then nobody reads a chunk that has changed on a disk or on its way.
    pub checksum: bool,
    /// How long each axis can get, where None is no limit. Without this, all of them stay as they are.
    pub most: Option<Vec<Option<u64>>>,
    /// What the elements are in the file. Without this, they are what they are in memory.
    pub kind: Option<Type>,
    /// The bytes of an element that nobody has written, as the file has it. Without this, they are zeros.
    pub fill: Option<Vec<u8>>,
    /// The parts of a virtual dataset, whose elements are in other ones. It gets no elements of its own.
    pub parts: Option<Vec<VirtualSource>>,
    /// The parts of files without any format that have its elements, one after the other.
    pub raw: Option<Vec<outside::Part>>,
    /// Where to look for its other files as long as the file is open, if somebody has said that.
    pub folders: Folders,
    /// Whether the dataset has its attributes by name, and not in the order in which they were made.
    pub forgets_order: bool,
    /// What the file says about when other libraries have to fill new room.
    pub fill_time: FillTime,
    /// When the dataset was made, in seconds since 1970, if the file has to say so.
    pub time: Option<u32>,
}

/// When room for elements that nobody has written gets the fill value. Here, nobody ever sees it without.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FillTime {
    Always,
    Never,
    /// If the dataset has a fill value.
    #[default]
    IfThere,
}

impl Packing {
    /// How long each axis of a dataset with this shape can get.
    pub fn limits(&self, shape: &[u64]) -> Result<Vec<Option<u64>>> {
        let Some(most) = &self.most else { return Ok(shape.iter().copied().map(Some).collect()) };
        let is_short = |(length, most): (&u64, &Option<u64>)| most.is_some_and(|most| most < *length);
        if most.len() != shape.len() || shape.iter().zip(most).any(is_short) {
            return argument(format!("a dataset with the shape {shape:?} cannot be limited to {most:?}"));
        }
        Ok(most.clone())
    }

    /// Whether somebody asks for something that needs chunks.
    pub fn is_packed(&self) -> bool {
        self.codec.is_some()
            || self.checksum
            || self.scale.is_some()
            || self.shuffle == Some(true)
            || self.split != Split::IfNeeded
    }

    /// Whether a dataset gets chunks. One without limits that has one element or none does not need them.
    pub fn is_chunked(&self, shape: &[u64], most: &[Option<u64>]) -> bool {
        let is_wanted = self.is_packed();
        let can_grow = shape.iter().zip(most).any(|(&length, &most)| most != Some(length));
        // Whoever gives limits may want to change the shape, which only chunks can.
        can_grow || !shape.is_empty() && self.most.is_some() || !shape.is_empty() && !shape.contains(&0) && is_wanted
    }

    /// The shape of the chunks. `most` says how long each axis can get.
    pub fn chunk(&self, shape: &[u64], most: &[Option<u64>], size: usize) -> Result<Vec<u64>> {
        let mut chunk = match &self.split {
            Split::Into(chunk) => chunk.iter().map(|&length| length as u64).collect(),
            Split::IfNeeded | Split::Usual => usual(shape, most, size as u64),
        };
        if chunk.len() != shape.len() || chunk.contains(&0) {
            return argument(format!("chunks of {chunk:?} do not fit the shape {shape:?}"));
        }
        // The format does not allow chunks that are longer than the dataset can get.
        for (chunk, most) in chunk.iter_mut().zip(most) {
            *chunk = most.map_or(*chunk, |most| (*chunk).min(most.max(1)));
        }
        let bytes = chunk.iter().try_fold(size as u64, |bytes, &length| bytes.checked_mul(length));
        if bytes.is_none_or(|bytes| bytes > MOST) || chunk.iter().any(|&length| length > MOST) {
            return argument(format!("chunks of {chunk:?} have more than 4 GB, which is too much for HDF5"));
        }
        Ok(chunk)
    }

    /// What is done to the chunks of such elements.
    pub fn pipeline(&self, kind: &Type, chunk: &[u64]) -> Result<Pipeline> {
        let size = kind.size() as u32;
        let mut filters = vec![];
        if let Some(scale) = self.scale {
            let fill = self.fill.as_deref().unwrap_or(&[]);
            filters.push(scaleoffset::of(&Datatype::parse(&kind.message())?, scale, chunk.iter().product(), fill)?);
        }
        // Text and addresses in the heap are no numbers with similar bytes.
        let is_common = matches!(self.codec, Some(Codec::Gzip(_) | Codec::Zstd(_) | Codec::Lz4 | Codec::Lzf));
        let helps = is_common && self.scale.is_none() && kind.is_number() && size > 1;
        if self.shuffle.unwrap_or(helps) {
            filters.push(Filter::new(id::SHUFFLE, vec![size]));
        }
        let codec = self.codec.as_ref().map(|codec| match codec {
            // Other libraries only know levels up to 9.
            Codec::Gzip(level) => Ok(Filter::new(id::DEFLATE, vec![(*level).min(9).into()])),
            Codec::Zstd(level) => Ok(Filter { name: ZSTD.into(), ..Filter::new(id::ZSTD, vec![*level as u32]) }),
            Codec::Lz4 => Ok(Filter { name: LZ4.into(), ..Filter::new(id::LZ4, vec![0]) }),
            Codec::Lzf => {
                // The versions of the filter and of the codec, and how many bytes a chunk has.
                let bytes = chunk.iter().product::<u64>() as u32 * size;
                Ok(Filter { name: "lzf".into(), ..Filter::new(id::LZF, vec![4, 0x0105, bytes]) })
            }
            Codec::Other(id, options) => match Filter::for_new(*id, options.clone(), &kind.message(), chunk) {
                Err(Error::Unsupported(_)) if self.allows_unknown => Ok(Filter::new(*id, options.clone())),
                filter => filter,
            },
        });
        filters.extend(codec.transpose()?);
        if self.checksum {
            filters.push(Filter::new(id::FLETCHER32, vec![]));
        }
        Ok(Pipeline(filters))
    }
}

/// Chunks have about so many bytes if nobody says more: few enough to read one for some rows, and enough to pack well.
const USUAL: u64 = 256 << 10;
/// A chunk cannot have more.
const MOST: u64 = u32::MAX as u64;
/// So many bytes are packed before they are written.
const BATCH: u64 = 64 << 20;
/// Chunks are put together for one write up to so many bytes.
const AT_ONCE: usize = 1 << 20;

/// The chunks of a dataset that is being written, row by row.
pub struct Chunks {
    /// The lengths of the axes behind the first one.
    rest: Vec<u64>,
    shape: Vec<u64>,
    size: u64,
    pipeline: Pipeline,
    is_number: bool,
    /// The value of elements that nobody has written, or nothing for zeros.
    fill: Vec<u8>,
    places: Vec<Place>,
    /// Rows at the end that do not fill a chunk yet.
    waiting: Vec<u8>,
}

/// What a thread needs for the next chunk.
#[derive(Default)]
struct Table {
    plain: Buffer,
    desk: Desk,
}

thread_local! {
    static TABLE: RefCell<Table> = RefCell::default();
}

impl Chunks {
    /// For a dataset without rows so far, with chunks of this shape.
    pub fn new(kind: &Type, rest: &[u64], shape: Vec<u64>, packing: &Packing, fill: &[u8]) -> Result<Self> {
        Ok(Self {
            rest: rest.to_vec(),
            size: kind.size() as u64,
            pipeline: packing.pipeline(kind, &shape)?,
            is_number: kind.is_number(),
            shape,
            fill: fill.to_vec(),
            places: vec![],
            waiting: vec![],
        })
    }

    /// The message about what was done to the chunks.
    pub fn filters(&self) -> Option<Vec<u8>> {
        (!self.pipeline.is_empty()).then(|| self.pipeline.message())
    }

    /// Bytes of a row, which is everything behind one element of the first axis.
    fn row(&self) -> usize {
        (self.rest.iter().product::<u64>() * self.size) as usize
    }

    /// Adds rows. Those that do not fill a chunk wait for the next ones, or for the end.
    pub fn add(&mut self, out: &mut dyn Out, mut bytes: &[u8], rows: u64, threads: Option<usize>) -> Result<()> {
        let row = self.row();
        debug_assert_eq!(bytes.len() as u64, rows * row as u64);
        let band = self.shape[0] as usize * row;
        if band == 0 {
            return Ok(());
        }
        if !self.waiting.is_empty() {
            let (first, rest) = bytes.split_at((band - self.waiting.len()).min(bytes.len()));
            self.waiting.extend_from_slice(first);
            bytes = rest;
            if self.waiting.len() == band {
                let full = std::mem::take(&mut self.waiting);
                self.pack(out, &full, threads)?;
            }
        }
        let (full, rest) = bytes.split_at(bytes.len() / band * band);
        self.pack(out, full, threads)?;
        self.waiting.extend_from_slice(rest);
        Ok(())
    }

    /// Writes what is left and the index. The answer is the message about where the chunks are.
    pub fn finish(mut self, out: &mut dyn Out, threads: Option<usize>) -> Result<Vec<u8>> {
        let rest = std::mem::take(&mut self.waiting);
        self.pack(out, &rest, threads)?;
        let mut grid = vec![0];
        grid.extend(self.rest.iter().zip(&self.shape[1..]).map(|(length, chunk)| length.div_ceil(*chunk)));
        let (grid, size) = (grid_of(self.places.len() as u64, grid), self.size as usize);
        if out.is_newer() {
            let own = Grid { chunk: &self.shape, size, is_filtered: !self.pipeline.is_empty() };
            let chunks = (0..).zip(&self.places).map(|(i, place)| (tree::start_of(i, &grid, &self.shape), *place));
            return own.write(out, chunks);
        }
        let index = tree::chunks(out, &self.places, &grid, &self.shape, self.size)?;
        Ok(pen::chunked(index, &self.shape, size))
    }

    /// Packs and writes rows. All but the last ones of the dataset fill their chunks.
    fn pack(&mut self, out: &mut dyn Out, bytes: &[u8], threads: Option<usize>) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let rows = (bytes.len() / self.row()) as u64;
        let mut shape = vec![rows];
        shape.extend(&self.rest);
        let grid: Vec<u64> = shape.iter().zip(&self.shape).map(|(length, chunk)| length.div_ceil(*chunk)).collect();
        let count: u64 = grid.iter().product();
        let chunk_bytes = self.shape.iter().product::<u64>() * self.size;
        let threads = threads.unwrap_or_else(pool::available).max(1);
        let at_once = (BATCH / chunk_bytes).max(threads as u64).min(4096);
        let mut packed: Vec<Packed> = vec![];
        packed.resize_with(at_once.min(count) as usize, Packed::default);
        for start in (0..count).step_by(at_once as usize) {
            let some = at_once.min(count - start) as usize;
            // Small chunks go to a thread together.
            let together = (some / (threads * 8)).max(1);
            let parts = packed[..some].chunks_mut(together).enumerate().collect();
            pool::run_each(parts, threads, |(part, slots): (usize, &mut [Packed])| {
                TABLE.with_borrow_mut(|table| {
                    let first = start + (part * together) as u64;
                    slots
                        .iter_mut()
                        .zip(first..)
                        .try_for_each(|(slot, i)| self.one(bytes, &shape, &grid, i, table, slot))
                })
            })?;
            write(out, &packed[..some], &mut self.places)?;
        }
        Ok(())
    }

    /// Packs one chunk.
    fn one(
        &self,
        bytes: &[u8],
        shape: &[u64],
        grid: &[u64],
        mut number: u64,
        table: &mut Table,
        out: &mut Packed,
    ) -> Result<()> {
        let axes = shape.len();
        // Where it begins, and how many of its elements are inside of the dataset.
        let (mut start, mut count) = (vec![0; axes], vec![0; axes]);
        for axis in (0..axes).rev() {
            start[axis] = number % grid[axis] * self.shape[axis];
            count[axis] = self.shape[axis].min(shape[axis] - start[axis]);
            number /= grid[axis];
        }
        let len = (self.shape.iter().product::<u64>() * self.size) as usize;
        let is_whole = count == self.shape && count[1..] == shape[1..];
        let plain = if is_whole {
            let from = (start[0] * shape[1..].iter().product::<u64>() * self.size) as usize;
            &bytes[from..from + len]
        } else {
            let plain = table.plain.sized(len)?;
            if count != self.shape {
                if self.fill.is_empty() {
                    plain.fill(0);
                } else {
                    plain.chunks_exact_mut(self.fill.len()).for_each(|element| element.copy_from_slice(&self.fill));
                }
            }
            gather(bytes, shape, &start, &count, &self.shape, self.size, plain);
            plain
        };
        self.pipeline.apply(plain, self.is_number, &mut table.desk, out)
    }
}

/// Writes packed chunks to where there is room, and adds their places.
pub fn write(out: &mut dyn Out, packed: &[Packed], places: &mut Vec<Place>) -> Result<()> {
    let (mut run, mut start_of_run) = (vec![], 0);
    for chunk in packed {
        let bytes = chunk.bytes();
        let address = out.for_numbers(bytes.len() as u64, 1);
        places.push(Place { address, len: bytes.len() as u32, mask: chunk.mask });
        // Chunks that follow each other are written at once.
        if run.len() >= AT_ONCE || address != start_of_run + run.len() as u64 {
            out.write_at(&run, start_of_run)?;
            run.clear();
        }
        if run.is_empty() {
            start_of_run = address;
        }
        run.extend_from_slice(bytes);
    }
    out.write_at(&run, start_of_run)
}

/// How many chunks there are along each axis, if there are so many altogether.
fn grid_of(count: u64, mut grid: Vec<u64>) -> Vec<u64> {
    grid[0] = count / grid[1..].iter().product::<u64>().max(1);
    grid
}

/// Copies a box of an array into the front of a chunk.
fn gather(from: &[u8], shape: &[u64], start: &[u64], count: &[u64], chunk: &[u64], size: u64, out: &mut [u8]) {
    let Some(last) = shape.len().checked_sub(1) else { return };
    let len = (count[last] * size) as usize;
    let rows: u64 = count[..last].iter().product();
    for row in 0..rows {
        let (mut rest, mut at, mut to) = (row, start[last], 0);
        let (mut step, mut stride) = (shape[last], chunk[last]);
        for axis in (0..last).rev() {
            let i = rest % count[axis];
            rest /= count[axis];
            at += (start[axis] + i) * step;
            to += i * stride;
            step *= shape[axis];
            stride *= chunk[axis];
        }
        let (at, to) = ((at * size) as usize, (to * size) as usize);
        out[to..to + len].copy_from_slice(&from[at..at + len]);
    }
}

/// Whole rows if they are small enough, and otherwise parts of them that are about as long on every axis.
fn usual(shape: &[u64], most: &[Option<u64>], size: u64) -> Vec<u64> {
    // An axis without elements so far says nothing about what is to come.
    let length = |(&length, most): (&u64, &Option<u64>)| if length > 0 { length } else { most.unwrap_or(1024).max(1) };
    let mut chunk: Vec<u64> = shape.iter().zip(most).map(length).collect();
    let row = chunk[1..].iter().product::<u64>().saturating_mul(size);
    if row <= USUAL {
        let rows = (USUAL / row).max(1);
        chunk[0] = match most[0] {
            None => rows,
            Some(most) => rows.min(most.max(1)),
        };
        return chunk;
    }
    chunk[0] = 1;
    while chunk.iter().product::<u64>().saturating_mul(size) > USUAL {
        let Some(longest) = chunk.iter_mut().max_by_key(|length| **length) else { break };
        *longest = longest.div_ceil(2);
    }
    chunk
}
