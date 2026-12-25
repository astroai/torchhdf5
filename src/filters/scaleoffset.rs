//! The filter scaleoffset, which writes the distance to the smallest number of a chunk with as few bits as possible.

use super::Filter;
use super::bits::Bits;
use crate::error::{Result, damaged, unsupported};

/// The bytes in front of the numbers: how many bits they have, and the smallest of them.
const HEAD: usize = 21;

pub fn undo(filter: &Filter, packed: &[u8], out: &mut [u8]) -> Result<usize> {
    let param = |i| filter.param(i);
    let (kind, factor, count, is_float, size) = (param(0)?, param(1)? as i32, param(2)?, param(3)? == 1, param(4)?);
    let (is_big, has_fill) = (param(6)? == 1, param(7)? == 1);
    let Some(all) = count.checked_mul(size).filter(|&all| all <= out.len()) else {
        return damaged("scaleoffset describes a chunk of another size");
    };
    if ![1, 2, 4, 8].contains(&size) || is_float && (kind != 0 || size < 4) {
        return unsupported("this way to use the filter scaleoffset is not known");
    }
    let out = &mut out[..all];
    let full = 8 * size as u32;
    if !is_float && factor == full as i32 {
        let Some(data) = packed.get(..all) else { return damaged("a chunk ends too early") };
        out.copy_from_slice(data);
        return Ok(all);
    }
    let Some((head, data)) = packed.split_at_checked(HEAD) else { return damaged("a chunk ends too early") };
    let bits = u32::from_le_bytes([head[0], head[1], head[2], head[3]]);
    let mut least = [0; 8];
    let known = usize::from(head[4]).min(8);
    least[..known].copy_from_slice(&head[5..5 + known]);
    let least = u64::from_le_bytes(least);
    if bits > full {
        return damaged("scaleoffset has more bits than the type");
    }
    if bits == full {
        let Some(data) = data.get(..all) else { return damaged("a chunk ends too early") };
        out.copy_from_slice(data);
    } else {
        let mut fill = 0;
        for i in 0..size.div_ceil(4) {
            fill |= (filter.params.get(8 + i).copied().unwrap_or(0) as u64) << (32 * i);
        }
        // The highest number stands for the fill value, if there is one.
        let fill = has_fill.then_some(((1 << bits) - 1, fill));
        let mut input = Bits::new(data);
        let mut write = |change: &dyn Fn(u64) -> u64| {
            for out in out.chunks_exact_mut(size) {
                let number = input.get(bits);
                let number = match fill {
                    Some((mark, fill)) if number == mark => fill,
                    _ => change(number),
                };
                out.copy_from_slice(&number.to_le_bytes()[..size]);
            }
        };
        match (is_float, size) {
            (false, _) => write(&|number| number.wrapping_add(least)),
            (true, 4) => {
                let (scale, least) = (10f32.powf(factor as f32), f32::from_bits(least as u32));
                write(&|number| ((number as i32 as f32) / scale + least).to_bits().into());
            }
            (true, _) => {
                let (scale, least) = (10f64.powf(factor.into()), f64::from_bits(least));
                write(&|number| ((number as i64 as f64) / scale + least).to_bits());
            }
        }
        input.check()?;
    }
    if is_big {
        out.chunks_exact_mut(size).for_each(<[u8]>::reverse);
    }
    Ok(all)
}
