//! The filter nbit, which leaves out the bits of a type that have no meaning.

use bolide_codecs::bits::Bits;

use crate::error::{Result, damaged};

/// A number, or some bytes, inside of an element.
enum Part {
    Number { at: usize, size: usize, is_big: bool, bits: u32, shift: u32 },
    Bytes { at: usize, size: usize },
}

pub fn undo(params: &[u32], packed: &[u8], out: &mut [u8]) -> Result<usize> {
    let [_, is_plain, count, class, rest @ ..] = params else { return damaged("nbit has too few parameters") };
    if *is_plain != 0 {
        let n = packed.len().min(out.len());
        out[..n].copy_from_slice(&packed[..n]);
        return Ok(n);
    }
    let mut parts = vec![];
    let size = rest.first().copied().unwrap_or(0) as usize;
    describe(*class, &mut Params(rest), 0, size, &mut parts, 0)?;
    let count = *count as usize;
    let Some(all) = size.checked_mul(count).filter(|&all| size > 0 && all <= out.len()) else {
        return damaged("nbit describes a chunk of another size");
    };
    out[..all].fill(0);
    let mut input = Bits::new(packed);
    for element in out[..all].chunks_exact_mut(size) {
        for part in &parts {
            match *part {
                Part::Number { at, size, is_big, bits, shift } => {
                    let number = input.get(bits) << shift;
                    let out = &mut element[at..at + size];
                    if is_big {
                        out.copy_from_slice(&number.to_be_bytes()[8 - size..]);
                    } else {
                        out.copy_from_slice(&number.to_le_bytes()[..size]);
                    }
                }
                Part::Bytes { at, size } => {
                    element[at..at + size].iter_mut().for_each(|byte| *byte = input.get(8) as u8);
                }
            }
        }
    }
    input.check()?;
    Ok(all)
}

struct Params<'a>(&'a [u32]);

impl Params<'_> {
    fn next(&mut self) -> Result<usize> {
        match self.0.split_first() {
            Some((&first, rest)) => {
                self.0 = rest;
                Ok(first as usize)
            }
            None => damaged("nbit has too few parameters"),
        }
    }
}

/// Makes a list of the parts of a type, which starts at `at` in an element and may have `room` bytes.
fn describe(
    class: u32,
    params: &mut Params<'_>,
    at: usize,
    room: usize,
    parts: &mut Vec<Part>,
    depth: usize,
) -> Result<()> {
    let size = params.next()?;
    if size == 0 || size > room || depth > 16 || parts.len() > 1 << 16 {
        return damaged("nbit describes an impossible type");
    }
    match class {
        1 => {
            let (is_big, bits, shift) = (params.next()? == 1, params.next()? as u32, params.next()? as u32);
            if size > 8 || bits.saturating_add(shift) > 8 * size as u32 || bits == 0 {
                return damaged("nbit describes an impossible number");
            }
            parts.push(Part::Number { at, size, is_big, bits, shift });
        }
        2 => {
            let class = params.next()? as u32;
            if class == 4 {
                params.next()?;
                parts.push(Part::Bytes { at, size });
                return Ok(());
            }
            let element = params.0.first().map_or(0, |&element| element as usize);
            if element == 0 {
                return damaged("nbit describes an impossible type");
            }
            let start = params.0;
            for i in 0..size / element {
                params.0 = start;
                describe(class, params, at + i * element, element, parts, depth + 1)?;
            }
        }
        3 => {
            for _ in 0..params.next()? {
                let (offset, class) = (params.next()?, params.next()? as u32);
                if offset >= size {
                    return damaged("nbit describes an impossible type");
                }
                describe(class, params, at + offset, size - offset, parts, depth + 1)?;
            }
        }
        4 => parts.push(Part::Bytes { at, size }),
        _ => return damaged("nbit describes an unknown type"),
    }
    Ok(())
}
