//! Decoders for the chunks in which files keep arrays, and encoders. They know nothing about any format of files.
//!
//! Each decoder fills the front of `out` and says how many bytes that are. Bytes that no encoder writes are an error,
//! and so are more bytes than `out` has room for. What is behind the end of `out` was never touched, and what is in it
//! after an error can be anything.

mod blosc;
mod blosc_encode;
mod buffer;
mod checksum;
mod encode;
mod jpegls;
mod lz;
mod shuffle;
#[allow(unsafe_code)]
mod squares;
mod vbz;
#[allow(unsafe_code)]
pub mod wide;
pub mod zfp;

/// Several streams of deflate at the same time on one thread.
pub mod streams {
    pub use bolide_pack::deflate::{AT_ONCE, Job, Jobs, SPARE, Trouble, Unpacker, Wrapper};
}

pub use blosc_encode::{Blosc, BloscCodec, Sort};
pub use bolide_base::{Error, Result};
pub use buffer::Buffer;
pub use checksum::fletcher32;
pub use encode::{Encoder, shuffle, shuffle_bits, shuffle_bits_into};
pub use jpegls::jpegls;
pub use lz::{lz4, lzf};
pub use shuffle::{unshuffle, unshuffle_bits};
pub use vbz::Vbz;

/// The bytes are not what they should be.
pub(crate) fn damaged<T>(text: impl std::fmt::Display) -> Result<T> {
    Err(Error::File(format!("this file is damaged: {text}")))
}

pub(crate) fn unsupported<T>(text: impl Into<String>) -> Result<T> {
    Err(Error::Unsupported(text.into()))
}

/// Decoders that need memory of their own, which they use again for the next chunk. Each thread should have one.
#[derive(Default)]
pub struct Decoder {
    inflate: Option<libdeflater::Decompressor>,
    zstd: Option<zstd_safe::DCtx<'static>>,
    sorted: Buffer,
    room: Buffer,
}

impl Decoder {
    /// Deflate with the head and the checksum of zlib, which HDF5 calls gzip.
    pub fn zlib(&mut self, packed: &[u8], out: &mut [u8]) -> Result<usize> {
        inflated(self.inflate.get_or_insert_with(libdeflater::Decompressor::new).zlib_decompress(packed, out))
    }

    /// Deflate as the program gzip writes it.
    pub fn gzip(&mut self, packed: &[u8], out: &mut [u8]) -> Result<usize> {
        inflated(self.inflate.get_or_insert_with(libdeflater::Decompressor::new).gzip_decompress(packed, out))
    }

    pub fn zstd(&mut self, packed: &[u8], out: &mut [u8]) -> Result<usize> {
        let zstd = self.zstd.get_or_insert_with(zstd_safe::DCtx::create);
        zstd.decompress(out, packed).or_else(|code| damaged(format!("zstd says {}", zstd_safe::get_error_name(code))))
    }

    pub fn bzip2(&mut self, packed: &[u8], out: &mut [u8]) -> Result<usize> {
        let mut state = bzip2::Decompress::new(false);
        match state.decompress(packed, out) {
            Ok(bzip2::Status::StreamEnd) => Ok(state.total_out() as usize),
            _ => damaged("a chunk is not what bzip2 writes"),
        }
    }

    /// Undoes bitshuffle as [`unshuffle_bits`] does it, without new memory for each call.
    pub fn unshuffle_bits(&mut self, size: usize, sorted: &[u8], out: &mut [u8]) -> Result<usize> {
        shuffle::bits(size, sorted, out, &mut self.room)
    }

    /// Gives memory back, if it has become more than this.
    pub fn shrink(&mut self, most: usize) {
        for buffer in [&mut self.sorted, &mut self.room] {
            buffer.shrink(most);
        }
    }
}

fn inflated(answer: std::result::Result<usize, libdeflater::DecompressionError>) -> Result<usize> {
    answer.or_else(|error| match error {
        libdeflater::DecompressionError::BadData => damaged("a chunk is not what gzip writes"),
        libdeflater::DecompressionError::InsufficientSpace => damaged("a chunk is longer than it should be"),
    })
}
