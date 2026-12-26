//! Decodes bytes that no encoder has written.

#![no_main]

use libfuzzer_sys::fuzz_target;
use torchhdf5_codecs::{Decoder, lz4, lzf, unshuffle, unshuffle_bits};

fuzz_target!(|data: &[u8]| {
    let Some((&[which, low, high, size], packed)) = data.split_first_chunk() else { return };
    let mut out = vec![0; usize::from(u16::from_le_bytes([low, high]))];
    let (size, mut decoder) = (usize::from(size).max(1), Decoder::default());
    let done = match which % 12 {
        0 => decoder.zlib(packed, &mut out),
        1 => decoder.gzip(packed, &mut out),
        2 => decoder.zstd(packed, &mut out),
        3 => decoder.bzip2(packed, &mut out),
        4 => decoder.blosc(packed, &mut out),
        5 => match packed.split_first_chunk() {
            Some((head, packed)) => decoder.blosc_block(head, packed, &mut out).map(|()| 0),
            None => return,
        },
        6 | 7 => decoder.blosc_file(packed, &mut out, 1),
        8 => lz4(packed, &mut out),
        9 => lzf(packed, &mut out),
        10 => unshuffle(size, packed, &mut out),
        _ => unshuffle_bits(size, packed, &mut out),
    };
    assert!(done.is_err() || done.is_ok_and(|n| n <= out.len()));
});
