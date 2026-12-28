//! B-trees of version 1, which say where chunks and links are. All HDF5 libraries since 1998 can read them.

use super::out::Out;
use super::pen::{NOWHERE, Pen};
use crate::error::Result;

/// Half of the most children of a node, if a file says nothing else.
pub const OF_CHUNKS: usize = 32;
const OF_LISTS: usize = 16;
/// The most links of a list.
const LINKS: usize = 8;
/// Half of the most links of a list, and of the most children of a node above the lists.
pub const HALVES: (usize, usize) = (LINKS / 2, OF_LISTS);

/// Where a chunk is.
#[derive(Clone, Copy, Debug)]
pub struct Place {
    pub address: u64,
    pub len: u32,
    /// Which filters did not run, from the lowest bit on.
    pub mask: u32,
}

fn room(out: &mut dyn Out, bytes: u64) -> u64 {
    out.aligned(bytes, 8)
}

/// Nodes for chunks are never changed where they are, so they can be on two pages.
pub const UNIT: u64 = 1;

/// Writes nodes for children, which are in order, and nodes above them. There is one key more than there are children.
/// The answer is where the highest node is.
fn tree(out: &mut dyn Out, kind: u8, half: usize, mut keys: Vec<Vec<u8>>, mut children: Vec<u64>) -> Result<u64> {
    let key = keys[0].len();
    let size = 24 + 2 * half * (key + 8) + key;
    let mut level = 0;
    loop {
        let count = children.len().div_ceil(2 * half);
        let start = out.aligned(count as u64 * size as u64, if kind == 1 { UNIT } else { 8 });
        let address = |i: usize| start + i as u64 * size as u64;
        let mut nodes = Vec::with_capacity(count * size);
        for (i, part) in children.chunks(2 * half).enumerate() {
            let left = if i > 0 { address(i - 1) } else { NOWHERE };
            let right = if i + 1 < count { address(i + 1) } else { NOWHERE };
            let mut pen = Pen(nodes).put(b"TREE").put(&[kind, level]).u16(part.len() as u16).u64(left).u64(right);
            for (j, &child) in part.iter().enumerate() {
                pen = pen.put(&keys[2 * half * i + j]).u64(child);
            }
            nodes = pen.put(&keys[2 * half * i + part.len()]).0;
            nodes.resize((i + 1) * size, 0);
        }
        out.write_at(&nodes, start)?;
        if count == 1 {
            return Ok(start);
        }
        let last = keys.pop();
        keys = keys.into_iter().step_by(2 * half).chain(last).collect();
        children = (0..count).map(address).collect();
        level += 1;
    }
}

/// Where the chunk with a number begins on each axis.
pub fn start_of(mut number: u64, grid: &[u64], chunk: &[u64]) -> Vec<u64> {
    let mut start: Vec<u64> = vec![0; grid.len()];
    for axis in (0..grid.len()).rev() {
        start[axis] = number % grid[axis] * chunk[axis];
        number /= grid[axis];
    }
    start
}

/// The index of all chunks of a dataset. `grid` says how many there are along each axis.
pub fn chunks(out: &mut dyn Out, places: &[Place], grid: &[u64], chunk: &[u64], element: u64) -> Result<u64> {
    if places.is_empty() {
        return Ok(NOWHERE);
    }
    let start = |number| start_of(number, grid, chunk);
    let key =
        |(i, place): (usize, &Place)| Pen::default().u32(place.len).u32(place.mask).all(&start(i as u64)).u64(0).0;
    let mut keys: Vec<Vec<u8>> = places.iter().enumerate().map(key).collect();
    // The last key is behind the last chunk on every axis.
    let end: Vec<u64> = start(places.len() as u64 - 1).iter().zip(chunk).map(|(start, chunk)| start + chunk).collect();
    keys.push(Pen::default().u64(0).all(&end).u64(element).0);
    let half = out.half_of_chunks();
    tree(out, 1, half, keys, places.iter().map(|place| place.address).collect())
}

/// A table of links, which is quicker to search than a list. Each leads to an address, or to a path. The answer is a message
/// for the group.
pub fn links(out: &mut dyn Out, mut links: Vec<(String, std::result::Result<u64, String>)>) -> Result<Vec<u8>> {
    links.sort_unstable();
    // Names are in a heap, which begins with an empty one.
    let mut names = Pen::default().u64(0);
    let mut places = vec![0u64];
    let mut lists = Pen::default();
    let start = room(out, (links.len().div_ceil(LINKS) * (8 + LINKS * 40)) as u64);
    let mut children = vec![];
    for some in links.chunks(LINKS) {
        children.push(start + lists.0.len() as u64);
        let end = lists.0.len() + 8 + LINKS * 40;
        lists = lists.put(b"SNOD\x01\0").u16(some.len() as u16);
        for (name, target) in some {
            places.push(names.0.len() as u64);
            lists = lists.u64(names.0.len() as u64);
            names = names.put(name.as_bytes()).put(&[0]).pad();
            lists = match target {
                Ok(address) => lists.u64(*address).all(&[0; 3]),
                Err(path) => {
                    let at = names.0.len() as u32;
                    names = names.put(path.as_bytes()).put(&[0]).pad();
                    lists.u64(NOWHERE).u32(2).u32(0).u32(at).u32(0).u64(0)
                }
            };
        }
        lists.0.resize(end, 0);
    }
    out.write_at(&lists.0, start)?;
    // The key behind a list is the last name in it.
    let mut keys: Vec<u64> = places.iter().copied().step_by(LINKS).collect();
    if keys.len() == children.len() {
        keys.extend(places.last());
    }
    let keys = keys.into_iter().map(|key| key.to_le_bytes().to_vec()).collect();
    let tree = tree(out, 0, OF_LISTS, keys, children)?;
    let heap = room(out, 32 + names.0.len() as u64);
    // 1 says that nothing in it is free.
    let head = Pen(b"HEAP\0\0\0\0".to_vec()).u64(names.0.len() as u64).u64(1).u64(heap + 32);
    out.write_at(&head.put(&names.0).0, heap)?;
    Ok(Pen::default().u64(tree).u64(heap).0)
}
