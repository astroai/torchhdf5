//! Splits data into chunks and packs them, on several threads.

use std::cell::RefCell;

use bolide_base::pool;
use torchhdf5_codecs::{Buffer, Encoder, fletcher32, shuffle};

use super::pen::{Pen, Type};
use super::sink::Sink;
use super::tree::{self, Place};
use crate::error::{Result, argument};

/// How the chunks become smaller.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    /// The level is from 0 to 9. Every HDF5 library has this one. For most numbers, 1 to 4 are the same.
    Gzip(u8),
    /// Others need a plugin for this, such as the package hdf5plugin.
    Zstd(i32),
    /// The same goes for this one. It packs less, and is the quickest to read.
    Lz4,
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
    pub split: Split,
    /// Whether the first bytes of all numbers come first, then all second bytes, and so on. This helps the codec, so it
    /// is what happens if nobody says no.
    pub shuffle: Option<bool>,
    /// Whether each chunk gets a checksum. Then nobody reads a chunk that has changed on a disk or on its way.
    pub checksum: bool,
}

impl Packing {
    /// One element, or none, cannot have chunks.
    pub(super) fn is_chunked(&self, shape: &[u64]) -> bool {
        let is_needed = self.codec.is_some() || self.checksum || self.split != Split::IfNeeded;
        !shape.is_empty() && !shape.contains(&0) && is_needed
    }
}

/// Chunks have about so many bytes if nobody says more: few enough to read one for some rows, and enough to pack well.
const USUAL: u64 = 256 << 10;
/// A chunk cannot have more.
const MOST: u64 = u32::MAX as u64;
/// Up to this level of gzip, numbers have a quick way of their own. Higher ones are for those who have the time.
const QUICK: u8 = 4;
/// So many bytes are packed before they are written.
const BATCH: u64 = 64 << 20;
/// Chunks are put together for one write up to so many bytes.
const AT_ONCE: usize = 1 << 20;

/// The chunks of a dataset that is being written.
pub struct Chunks {
    /// The lengths of the axes behind the first one.
    rest: Vec<u64>,
    shape: Vec<u64>,
    size: u64,
    codec: Option<Codec>,
    is_shuffled: bool,
    /// Similar bytes of numbers are next to each other.
    is_sorted: bool,
    has_checksums: bool,
    pub can_grow: bool,
    places: Vec<Place>,
    /// Rows at the end that do not fill a chunk yet.
    waiting: Vec<u8>,
}

/// A chunk on its way.
#[derive(Default)]
struct Packed {
    bytes: Buffer,
    len: usize,
    mask: u32,
    checksum: Option<[u8; 4]>,
}

#[derive(Default)]
struct Desk {
    encoder: Encoder,
    plain: Buffer,
    sorted: Buffer,
    packed: Buffer,
}

thread_local! {
    static DESK: RefCell<Desk> = RefCell::default();
}

impl Chunks {
    pub fn new(kind: &Type, shape: &[u64], packing: &Packing, can_grow: bool) -> Result<Self> {
        let size = kind.size() as u64;
        let chunk = match &packing.split {
            Split::Into(chunk) => chunk.iter().map(|&length| length as u64).collect(),
            Split::IfNeeded | Split::Usual => usual(shape, size, can_grow),
        };
        if chunk.len() != shape.len() || chunk.contains(&0) {
            return argument(format!("chunks of {chunk:?} do not fit the shape {shape:?}"));
        }
        let bytes = chunk.iter().try_fold(size, |bytes, &length| bytes.checked_mul(length));
        if bytes.is_none_or(|bytes| bytes > MOST) {
            return argument(format!("chunks of {chunk:?} have more than 4 GB, which is too much for HDF5"));
        }
        // Text and addresses in the heap are no numbers with similar bytes.
        let is_number = matches!(kind, Type::Number(_));
        let is_shuffled = packing.shuffle.unwrap_or(packing.codec.is_some() && is_number) && size > 1;
        Ok(Self {
            rest: shape[1..].to_vec(),
            shape: chunk,
            size,
            codec: packing.codec,
            is_shuffled,
            is_sorted: is_number && (is_shuffled || size == 1),
            has_checksums: packing.checksum,
            can_grow,
            places: vec![],
            waiting: vec![],
        })
    }

    /// The message about what was done to the chunks.
    pub fn filters(&self) -> Option<Vec<u8>> {
        let mut filters = vec![];
        if self.is_shuffled {
            filters.push((2u16, Some(self.size as u32)));
        }
        match self.codec {
            // Other libraries only know levels up to 9.
            Some(Codec::Gzip(level)) => filters.push((1, Some(u32::from(level.min(9))))),
            Some(Codec::Zstd(level)) => filters.push((32015, Some(level as u32))),
            Some(Codec::Lz4) => filters.push((32004, Some(0))),
            None => {}
        }
        if self.has_checksums {
            filters.push((3, None));
        }
        if filters.is_empty() {
            return None;
        }
        let mut pen = Pen(vec![2, filters.len() as u8]);
        for (id, param) in filters {
            pen = pen.u16(id);
            // The length of the name, which only filters of others have.
            pen = if id >= 256 { pen.u16(0) } else { pen };
            // Reading works without it if it did not run, which 1 stands for.
            pen = pen.u16(1).u16(param.is_some().into());
            pen = param.into_iter().fold(pen, Pen::u32);
        }
        Some(pen.0)
    }

    /// Bytes of a row, which is everything behind one element of the first axis.
    fn row(&self) -> usize {
        (self.rest.iter().product::<u64>() * self.size) as usize
    }

    /// Adds rows. Those that do not fill a chunk wait for the next ones, or for the end.
    pub fn add(&mut self, sink: &mut Sink, mut bytes: &[u8], rows: u64, threads: Option<usize>) -> Result<()> {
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
                self.pack(sink, &full, threads)?;
            }
        }
        let (full, rest) = bytes.split_at(bytes.len() / band * band);
        self.pack(sink, full, threads)?;
        self.waiting.extend_from_slice(rest);
        Ok(())
    }

    /// Writes what is left and the index. The answer is where that is, and the shape of the chunks.
    pub fn finish(mut self, sink: &mut Sink, threads: Option<usize>) -> Result<(u64, Vec<u64>)> {
        let rest = std::mem::take(&mut self.waiting);
        self.pack(sink, &rest, threads)?;
        let mut grid = vec![0];
        grid.extend(self.rest.iter().zip(&self.shape[1..]).map(|(length, chunk)| length.div_ceil(*chunk)));
        let index = tree::chunks(sink, &self.places, &grid_of(self.places.len() as u64, grid), &self.shape, self.size)?;
        Ok((index, self.shape))
    }

    /// Packs and writes rows. All but the last ones of the dataset fill their chunks.
    fn pack(&mut self, sink: &mut Sink, bytes: &[u8], threads: Option<usize>) -> Result<()> {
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
        let mut run = vec![];
        for start in (0..count).step_by(at_once as usize) {
            let some = at_once.min(count - start) as usize;
            // Small chunks go to a thread together.
            let together = (some / (threads * 8)).max(1);
            let parts = packed[..some].chunks_mut(together).enumerate().collect();
            pool::run_each(parts, threads, |(part, slots): (usize, &mut [Packed])| {
                DESK.with_borrow_mut(|desk| {
                    let first = start + (part * together) as u64;
                    slots
                        .iter_mut()
                        .zip(first..)
                        .try_for_each(|(slot, i)| self.one(bytes, &shape, &grid, i, desk, slot))
                })
            })?;
            for chunk in &packed[..some] {
                let bytes = &chunk.bytes.bytes()[..chunk.len];
                let sum = chunk.checksum.as_ref().map_or(&[][..], |sum| sum);
                let len = bytes.len() + sum.len();
                let address = sink.aligned(len as u64, 1);
                self.places.push(Place { address, len: len as u32, mask: chunk.mask });
                run.extend_from_slice(bytes);
                run.extend_from_slice(sum);
                if run.len() >= AT_ONCE {
                    sink.write_at(&run, address + len as u64 - run.len() as u64)?;
                    run.clear();
                }
            }
        }
        let end = sink.len();
        sink.write_at(&run, end - run.len() as u64)
    }

    /// Packs one chunk.
    fn one(
        &self,
        bytes: &[u8],
        shape: &[u64],
        grid: &[u64],
        mut number: u64,
        desk: &mut Desk,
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
            let plain = desk.plain.sized(len)?;
            if count != self.shape {
                plain.fill(0);
            }
            gather(bytes, shape, &start, &count, &self.shape, self.size, plain);
            plain
        };
        let sorted = if self.is_shuffled {
            let sorted = desk.sorted.sized(len)?;
            shuffle(self.size as usize, plain, sorted);
            sorted
        } else {
            plain
        };
        let encoder = &mut desk.encoder;
        let smaller = match self.codec {
            None => None,
            Some(Codec::Gzip(1..=QUICK)) if self.is_sorted => encoder.zlib_of_numbers(sorted, &mut out.bytes)?,
            Some(Codec::Gzip(level)) => encoder.zlib(level, sorted, &mut out.bytes)?,
            Some(Codec::Zstd(level)) => encoder.zstd(level, sorted, &mut out.bytes)?,
            // Its filter puts the size of everything, that of a block, and that of each packed block in front.
            Some(Codec::Lz4) => match encoder.lz4(sorted, &mut desk.packed)? {
                Some(packed) if packed + 16 < len => {
                    let head =
                        [&(len as u64).to_be_bytes()[..], &(len as u32).to_be_bytes(), &(packed as u32).to_be_bytes()];
                    let bytes = out.bytes.sized(16 + packed)?;
                    bytes[..16].copy_from_slice(&head.concat());
                    bytes[16..].copy_from_slice(&desk.packed.bytes()[..packed]);
                    Some(16 + packed)
                }
                _ => None,
            },
        };
        (out.len, out.mask) = match smaller {
            Some(len) => (len, 0),
            None => {
                out.bytes.sized(len)?.copy_from_slice(sorted);
                // The codec comes behind the shuffle, and did not run.
                (len, if self.codec.is_some() { 1 << u32::from(self.is_shuffled) } else { 0 })
            }
        };
        out.checksum = self.has_checksums.then(|| fletcher32(&out.bytes.bytes()[..out.len]).to_le_bytes());
        Ok(())
    }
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
fn usual(shape: &[u64], size: u64, can_grow: bool) -> Vec<u64> {
    let mut chunk: Vec<u64> = shape.iter().map(|&length| length.max(1)).collect();
    let row = chunk[1..].iter().product::<u64>().saturating_mul(size);
    if row <= USUAL {
        let rows = (USUAL / row).max(1);
        chunk[0] = if can_grow { rows } else { rows.min(chunk[0]) };
        return chunk;
    }
    chunk[0] = 1;
    while chunk.iter().product::<u64>().saturating_mul(size) > USUAL {
        let Some(longest) = chunk.iter_mut().max_by_key(|length| **length) else { break };
        *longest = longest.div_ceil(2);
    }
    chunk
}
