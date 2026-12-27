//! Filters that mostly lose something of the numbers, for which the parameters say how much.

use torchhdf5_codecs::zfp::{Kind, VERSION, Zfp};

use crate::error::{Result, damaged, unsupported};

/// H5Z-ZFP has the head of the stream in its parameters, behind one with versions.
pub fn zfp(params: &[u32], packed: &[u8], out: &mut [u8]) -> Result<usize> {
    let Some((&versions, head)) = params.split_first() else { return damaged("zfp has no parameters") };
    // Since 1.1.0 the filter says which code the program had that wrote this, and the head can only say up to which one
    // it is meant for.
    let code = versions >> 12 & 15;
    if versions & 0xfff >= 0x110 && code > VERSION {
        return unsupported(format!("version {code} of the code of zfp is not known"));
    }
    let mut bytes: Vec<u8> = head.iter().flat_map(|word| word.to_le_bytes()).collect();
    // On a machine with the highest byte first, the words are the other way round, and so are the numbers.
    let is_swapped = bytes.get(..4).is_some_and(|start| start[1..] == *b"pfz");
    if is_swapped {
        bytes.as_chunks_mut::<4>().0.iter_mut().for_each(|word| word.reverse());
    }
    let zfp = Zfp::parse(&bytes)?;
    let len = zfp.unpack(packed, out)?;
    if is_swapped {
        let size = if matches!(zfp.kind, Kind::Int32 | Kind::Float32) { 4 } else { 8 };
        out[..len].chunks_exact_mut(size).for_each(<[u8]>::reverse);
    }
    if len == 0 { damaged("zfp has no numbers") } else { Ok(len) }
}
