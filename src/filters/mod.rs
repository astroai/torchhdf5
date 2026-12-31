//! Filters, which HDF5 applies to each chunk before it writes it, one after the other. Here they are undone.

mod apply;
mod blocks;
mod lossy;
mod nbit;
pub mod options;
pub mod own;
pub mod scaleoffset;
mod szip;

use std::ops::Range;

pub use apply::{Desk, Packed};
use bolide_codecs::{Buffer, Decoder, Vbz, fletcher32, jpegls, lzf, unshuffle};

use crate::cursor::{Cursor, text};
use crate::error::{Error, Result, damaged, unsupported};

/// Numbers that the HDF Group has given to filters.
pub mod id {
    pub const DEFLATE: u16 = 1;
    pub const SHUFFLE: u16 = 2;
    pub const FLETCHER32: u16 = 3;
    pub const SZIP: u16 = 4;
    pub const NBIT: u16 = 5;
    pub const SCALEOFFSET: u16 = 6;
    pub const BZIP2: u16 = 307;
    pub const LZF: u16 = 32000;
    pub const BLOSC: u16 = 32001;
    pub const LZ4: u16 = 32004;
    pub const BITSHUFFLE: u16 = 32008;
    pub const ZSTD: u16 = 32015;
    pub const ZFP: u16 = 32013;
    pub const FCIDECOMP: u16 = 32018;
    pub const VBZ: u16 = 32020;
    pub const BITGROOM: u16 = 32022;
    pub const GRANULAR_BITROUND: u16 = 32023;
    pub const BLOSC2: u16 = 32026;
    pub const BITROUND: u16 = 32032;
}

#[derive(Clone, Debug)]
pub struct Filter {
    pub id: u16,
    pub name: String,
    pub params: Vec<u32>,
}

impl Filter {
    pub fn new(id: u16, params: Vec<u32>) -> Self {
        Self { id, name: String::new(), params }
    }

    fn param(&self, i: usize) -> Result<usize> {
        match self.params.get(i) {
            Some(&param) => Ok(param as usize),
            None => damaged(format!("the filter {} has no parameter {i}", self.title())),
        }
    }

    /// A name for people.
    pub fn title(&self) -> String {
        let known = match self.id {
            id::DEFLATE => "gzip",
            id::SHUFFLE => "shuffle",
            id::FLETCHER32 => "fletcher32",
            id::SZIP => "szip",
            id::NBIT => "nbit",
            id::SCALEOFFSET => "scaleoffset",
            id::BZIP2 => "bzip2",
            id::LZF => "lzf",
            id::BLOSC => "blosc",
            id::LZ4 => "lz4",
            id::BITSHUFFLE => "bitshuffle",
            id::ZSTD => "zstd",
            id::BLOSC2 => "blosc2",
            id::ZFP => "zfp",
            id::VBZ => "vbz",
            id::FCIDECOMP => "fcidecomp",
            id::BITGROOM => "bitgroom",
            id::GRANULAR_BITROUND => "granular bitround",
            id::BITROUND => "bitround",
            _ if self.name.is_empty() => return format!("filter {}", self.id),
            _ => return self.name.clone(),
        };
        known.into()
    }

    /// Some filters round numbers, so that others can pack them better. Such a chunk has the numbers as they are, and there
    /// is nothing to undo.
    pub fn is_rounding(id: u16) -> bool {
        [id::BITGROOM, id::GRANULAR_BITROUND, id::BITROUND].contains(&id)
    }

    /// Whether torchhdf5 itself can undo it.
    pub fn is_built_in(id: u16) -> bool {
        (id::DEFLATE..=id::SCALEOFFSET).contains(&id)
            || Self::is_rounding(id)
            || [
                id::BZIP2,
                id::LZF,
                id::BLOSC,
                id::LZ4,
                id::BITSHUFFLE,
                id::ZSTD,
                id::BLOSC2,
                id::ZFP,
                id::VBZ,
                id::FCIDECOMP,
            ]
            .contains(&id)
    }

    /// Whether torchhdf5 itself can apply it.
    pub fn is_written(id: u16) -> bool {
        [id::DEFLATE, id::SHUFFLE, id::FLETCHER32, id::SZIP, id::SCALEOFFSET, id::BZIP2].contains(&id)
            || [id::LZF, id::BLOSC, id::LZ4, id::BITSHUFFLE, id::ZSTD].contains(&id)
    }

    fn is_known(&self) -> bool {
        Self::is_built_in(self.id) || own::find(self.id).is_some_and(|filter| filter.can_undo())
    }

    /// How many bytes it makes of so many when it is applied, if that is always the same.
    fn packed_size(&self, bytes: usize) -> Option<usize> {
        match self.id {
            id::SHUFFLE => Some(bytes),
            id::FLETCHER32 => bytes.checked_add(4),
            _ => None,
        }
    }

    fn vbz(&self) -> Result<Vbz> {
        let is_zstd = self.params.get(3).is_none_or(|&level| level > 0);
        Ok(Vbz { version: self.param(0)? as u32, size: self.param(1)?, is_delta: self.param(2)? > 0, is_zstd })
    }

    /// Undoes it. The answer is how many bytes of `out` it has filled.
    fn undo(&self, packed: &[u8], out: &mut [u8], decoder: &mut Decoder) -> Result<usize> {
        let done = self.undo_here(packed, out, decoder);
        // Some filters have codecs that are not here, and somebody may have brought a filter that knows them.
        let Err(Error::Unsupported(_)) = done else { return done };
        let Some(filter) = own::find(self.id).filter(|filter| filter.can_undo()) else { return done };
        let bytes = filter.undo(&self.params, packed, out.len())?;
        let Some(out) = out.get_mut(..bytes.len()) else { return damaged("a chunk is longer than it should be") };
        out.copy_from_slice(&bytes);
        Ok(bytes.len())
    }

    /// Undoes it without the filters that somebody brings along.
    fn undo_here(&self, packed: &[u8], out: &mut [u8], decoder: &mut Decoder) -> Result<usize> {
        match self.id {
            id::DEFLATE => decoder.zlib(packed, out),
            id::SHUFFLE => unshuffle(self.param(0)?, packed, out),
            id::SZIP => szip::undo(self, packed, out),
            id::NBIT => nbit::undo(&self.params, packed, out),
            id::SCALEOFFSET => scaleoffset::undo(self, packed, out),
            id::BZIP2 => decoder.bzip2(packed, out),
            id::LZF => lzf(packed, out),
            id::LZ4 => blocks::lz4(packed, out),
            id::BITSHUFFLE => blocks::bitshuffle(self, packed, out, decoder),
            id::ZSTD => decoder.zstd(packed, out),
            id::BLOSC => decoder.blosc(packed, out),
            id::BLOSC2 => decoder.blosc_file(packed, out, 1),
            id::ZFP => lossy::zfp(&self.params, packed, out),
            id::VBZ => decoder.vbz(self.vbz()?, packed, out),
            id::FCIDECOMP => jpegls(packed, out),
            _ => unsupported(format!("the filter {} is not known", self.title())),
        }
    }
}

/// The filters of a dataset, in the order in which they were applied.
#[derive(Clone, Debug, Default)]
pub struct Pipeline(pub Vec<Filter>);

impl Pipeline {
    pub fn parse(message: &[u8]) -> Result<Self> {
        let mut cursor = Cursor::new(message);
        let (version, count) = (cursor.u8()?, cursor.u8()?);
        match version {
            1 => cursor.skip(6)?,
            2 => {}
            _ => return unsupported(format!("version {version} of the list of filters is not known yet")),
        }
        let mut filters = vec![];
        for _ in 0..count {
            let id = cursor.u16()?;
            let name = if version == 1 || id >= 256 { cursor.u16()? } else { 0 };
            cursor.skip(2)?;
            let params = cursor.u16()?;
            let name = cursor.take(name.into())?;
            let name = text(name.split(|&byte| byte == 0).next().unwrap_or(&[]));
            let params = (0..params).map(|_| cursor.u32()).collect::<Result<Vec<_>>>()?;
            if version == 1 && params.len() % 2 == 1 {
                cursor.skip(4)?;
            }
            filters.push(Filter { id, name, params });
        }
        Ok(Self(filters))
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Whether all of them can be undone, except for those that every chunk leaves out. It is better to know that before the
    /// first chunk is read.
    pub fn check(&self, mask: u32) -> Result<()> {
        match self.used(mask).find(|filter| !filter.is_known()) {
            Some(filter) => unsupported(format!(
                "this data was written with the filter {} (number {}), which torchhdf5 does not have. After \
                 `import hdf5plugin`, it finds the filters of that package, and `register_filter` teaches it others",
                filter.title(),
                filter.id
            )),
            None => Ok(()),
        }
    }

    /// Whether so many bytes can become `len`. It is better to know that before there is room for them.
    pub fn fits(&self, packed: u64, mask: u32, len: u64) -> Result<()> {
        let mut most = packed;
        for filter in self.used(mask) {
            // As many bytes as one byte can stand for, if that has a limit.
            most = match filter.id {
                id::SHUFFLE | id::FLETCHER32 => most,
                id::DEFLATE => most.saturating_mul(1032),
                id::LZF => most.saturating_mul(88),
                id::LZ4 => most.saturating_mul(255),
                id::ZSTD => most.saturating_mul(1 << 16),
                _ => return Ok(()),
            }
        }
        if len > most.saturating_add(4096) { damaged("a chunk would be larger than its filters allow") } else { Ok(()) }
    }

    /// Whether some filter is left for a chunk with this mask.
    pub fn is_used(&self, mask: u32) -> bool {
        self.used(mask).next().is_some()
    }

    fn used(&self, mask: u32) -> impl Iterator<Item = &Filter> {
        let is_used = move |i: usize| i >= 32 || mask & 1 << i == 0;
        let all = self.0.iter().enumerate();
        all.filter(move |(i, filter)| is_used(*i) && !Filter::is_rounding(filter.id)).map(|(_, filter)| filter)
    }

    /// Undoes the filters, except those with a bit in `mask`, which this chunk was written without. All of `out` is
    /// filled, or it is an error.
    pub fn undo(&self, packed: &[u8], mask: u32, out: &mut [u8], room: &mut Room) -> Result<()> {
        let used: Vec<&Filter> = self.used(mask).collect();
        // How many bytes went into each filter, as far as that is certain.
        let mut sizes = vec![Some(out.len())];
        for filter in &used {
            sizes.push(sizes.last().copied().flatten().and_then(|size| filter.packed_size(size)));
        }
        let Room { decoder, front, back } = room;
        let mut at = Place::Packed(0..packed.len());
        for (i, filter) in used.iter().enumerate().rev() {
            let input = match &at {
                Place::Packed(range) => &packed[range.clone()],
                Place::Front(range) => &front.bytes()[range.clone()],
            };
            if filter.id == id::FLETCHER32 {
                let len = check_fletcher32(input)?;
                match &mut at {
                    Place::Packed(range) | Place::Front(range) => range.end = range.start + len,
                }
                continue;
            }
            if used[..i].iter().all(|filter| filter.id == id::FLETCHER32) && sizes[i] == Some(out.len()) {
                let n = filter.undo(input, out, decoder)?;
                return full(n, out.len());
            }
            // A filter may make its input a little longer, so where the size is not certain, there is some room.
            let most = sizes[i].unwrap_or(2 * out.len() + 4096);
            let n = filter.undo(input, back.sized(most)?, decoder)?;
            if let Some(size) = sizes[i] {
                full(n, size)?;
            }
            std::mem::swap(front, back);
            at = Place::Front(0..n);
        }
        let last = match at {
            Place::Packed(range) => &packed[range],
            Place::Front(range) => &front.bytes()[range],
        };
        full(last.len(), out.len())?;
        out.copy_from_slice(&last[..out.len()]);
        Ok(())
    }

    /// The same with memory of its own.
    pub fn undo_all(&self, packed: &[u8], mask: u32, len: u64) -> Result<Vec<u8>> {
        self.check(mask)?;
        // A structure is never as empty as a chunk can be, so what deflate can do is the limit for every filter.
        if len > (packed.len() as u64 + 64).saturating_mul(1100) {
            return damaged("a structure would be larger than its filters allow");
        }
        let mut out = vec![0; len as usize];
        self.undo(packed, mask, &mut out, &mut Room::default())?;
        Ok(out)
    }
}

/// The filters of a pipeline that ends with gzip, and maybe with checksums after it.
pub struct Gzip {
    before: Pipeline,
    /// How many bytes those before it add to a chunk.
    more: usize,
    sums: usize,
}

impl Gzip {
    /// None if gzip is not there, or if it is not certain how many bytes it has packed.
    pub fn of(pipeline: &Pipeline) -> Option<Self> {
        let at = pipeline.0.iter().rposition(|filter| filter.id == id::DEFLATE)?;
        let (before, sums) = (&pipeline.0[..at], &pipeline.0[at + 1..]);
        let before: Vec<_> = before.iter().filter(|filter| !Filter::is_rounding(filter.id)).cloned().collect();
        let more = before.iter().try_fold(0, |bytes, filter| filter.packed_size(bytes))?;
        let is_simple = sums.iter().all(|filter| filter.id == id::FLETCHER32);
        is_simple.then_some(Self { before: Pipeline(before), more, sums: sums.len() })
    }

    /// Whether the bytes of the elements were sorted before.
    pub fn is_shuffled(&self) -> bool {
        self.before.0.iter().any(|filter| filter.id == id::SHUFFLE && filter.param(0).is_ok_and(|size| size > 1))
    }

    /// Whether nothing is left to undo after it.
    pub fn is_all(&self) -> bool {
        self.before.is_empty()
    }

    /// How many bytes it has packed for a chunk with so many.
    pub fn unpacked_size(&self, chunk: usize) -> usize {
        chunk + self.more
    }

    /// The bytes of a chunk without the checksums, which are compared.
    pub fn stream<'a>(&self, mut packed: &'a [u8]) -> Result<&'a [u8]> {
        for _ in 0..self.sums {
            packed = &packed[..check_fletcher32(packed)?];
        }
        Ok(packed)
    }

    /// Undoes what was before gzip.
    pub fn undo_rest(&self, unpacked: &[u8], out: &mut [u8], room: &mut Room) -> Result<()> {
        self.before.undo(unpacked, 0, out, room)
    }
}

enum Place {
    Packed(Range<usize>),
    Front(Range<usize>),
}

/// A chunk that is longer than it should be is fine, because some programs write the bytes of a whole block.
fn full(n: usize, expected: usize) -> Result<()> {
    if n < expected {
        return damaged(format!("a chunk has {n} bytes instead of {expected}"));
    }
    Ok(())
}

/// What a thread needs to undo filters, to use again for the next chunk.
#[derive(Default)]
pub struct Room {
    decoder: Decoder,
    front: Buffer,
    back: Buffer,
}

impl Room {
    /// Unpacks what gzip has packed. The answer is how many bytes came out.
    pub fn zlib(&mut self, packed: &[u8], out: &mut [u8]) -> Result<usize> {
        self.decoder.zlib(packed, out)
    }

    /// Gives buffers back that are larger than this.
    pub fn shrink(&mut self, most: usize) {
        self.decoder.shrink(most);
        for buffer in [&mut self.front, &mut self.back] {
            buffer.shrink(most);
        }
    }
}

/// Compares the checksum at the end. The answer is the length without it.
fn check_fletcher32(bytes: &[u8]) -> Result<usize> {
    let Some((data, stored)) = bytes.split_last_chunk::<4>() else { return damaged("a chunk is too short") };
    let stored = u32::from_le_bytes(*stored);
    let sum = fletcher32(data);
    // Versions of HDF5 before 1.6.3 swapped the bytes of both halves on common processors.
    let old = (sum & 0x00ff_00ff) << 8 | (sum >> 8) & 0x00ff_00ff;
    if stored != sum && stored != old && !cfg!(fuzzing) {
        return damaged("the checksum of a chunk is wrong");
    }
    Ok(data.len())
}
