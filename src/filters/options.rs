//! What a new dataset says about its filters.

use bolide_codecs::{Blosc, BloscCodec, Sort};

use super::{Filter, id, own, szip};
use crate::datatype::{Class, Datatype};
use crate::error::{Result, argument, unsupported};

// Programs with the HDF5 library show these names if they do not have the filter.
pub const LZ4: &str =
    "HDF5 lz4 filter; see https://github.com/HDFGroup/hdf5_plugins/blob/master/docs/RegisteredFilterPlugins.md";
pub const ZSTD: &str =
    "HDF5 zstd filter; see https://github.com/HDFGroup/hdf5_plugins/blob/master/docs/RegisteredFilterPlugins.md";

impl Filter {
    /// The filter with this number for a new dataset. `options` are those that a program asks for, and some filters also say
    /// something about the elements, whose type is in the message `kind`, and about the shape of the chunks.
    pub fn for_new(id: u16, mut options: Vec<u32>, kind: &[u8], chunk: &[u64]) -> Result<Self> {
        let datatype = Datatype::parse(kind)?;
        let size = datatype.size as u32;
        let mut name = String::new();
        match id {
            id::DEFLATE => {}
            id::LZ4 => name = LZ4.into(),
            id::ZSTD => name = ZSTD.into(),
            id::SHUFFLE => options = vec![size],
            id::FLETCHER32 => options.clear(),
            id::SZIP => options = szip::options(&options, &datatype, chunk)?,
            id::BZIP2 => {
                name = "bzip2".into();
                if options.first().is_some_and(|level| !(1..=9).contains(level)) {
                    return argument("the level of bzip2 goes from 1 to 9");
                }
            }
            id::BITSHUFFLE => {
                name = "bitshuffle; see https://github.com/kiyo-masui/bitshuffle".into();
                // The version of the filter.
                options.splice(..0, [0, 4, size]);
                let option = |i: usize| options.get(i).copied().unwrap_or(0);
                if !option(3).is_multiple_of(8) {
                    return argument("the blocks of bitshuffle are a multiple of 8 elements");
                }
                if !matches!(option(4), 0 | 2 | 3) {
                    return argument("bitshuffle has the codecs 0 for none, 2 for lz4 and 3 for zstd");
                }
            }
            id::BLOSC => {
                name = "blosc".into();
                let mut base = &datatype;
                while let Class::Array { base: inner, .. } = &base.class {
                    base = inner;
                }
                options.resize(options.len().max(4), 0);
                let bytes = chunk.iter().product::<u64>() as u32 * size;
                let base = if base.size > 255 { 1 } else { base.size as u32 };
                // The versions of the filter and of the format come first.
                options.splice(..4, [2, 2, base, bytes]);
                blosc(&options)?;
            }
            _ => match own::find(id).filter(|filter| filter.can_apply()) {
                Some(filter) => {
                    name = filter.name().into();
                    options = filter.options(&options, kind, chunk)?;
                }
                None => {
                    return unsupported(format!(
                        "torchhdf5 cannot write with filter {id}. It has gzip, lzf, lz4, zstd, szip, bzip2, blosc and \
                         bitshuffle, and `register_filter` teaches it others"
                    ));
                }
            },
        }
        Ok(Self { id, name, params: options })
    }
}

/// How the options of a dataset want Blosc to be.
pub fn blosc(options: &[u32]) -> Result<Blosc> {
    let option = |i: usize, usual: u32| options.get(i).copied().unwrap_or(usual);
    let codec = match option(6, 0) {
        0 => BloscCodec::BloscLz,
        // The second one takes its time to find longer copies. What it writes is lz4 too.
        1 | 2 => BloscCodec::Lz4,
        3 => BloscCodec::Snappy,
        4 => BloscCodec::Zlib,
        5 => BloscCodec::Zstd,
        codec => return argument(format!("blosc has no codec {codec}")),
    };
    let sort = match option(5, 1) {
        0 => Sort::Nothing,
        1 => Sort::Bytes,
        2 => Sort::Bits,
        sort => return argument(format!("blosc sorts nothing, bytes or bits, which are 0, 1 and 2 and not {sort}")),
    };
    let level = option(4, 5);
    if level > 9 {
        return argument("the level of blosc goes from 0 to 9");
    }
    Ok(Blosc { codec, level: level as u8, sort, size: option(2, 1) as usize })
}
