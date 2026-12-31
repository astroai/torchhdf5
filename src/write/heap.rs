//! Attributes outside of their object. A message has at most 64 KB, and what is in a heap can have any length.

use super::out::Out;
use super::pen::{NOWHERE, Pen};
use crate::attribute;
use crate::cursor::lookup3;
use crate::error::{Result, unsupported};

/// Bytes of the smallest node of a tree.
const NODE: usize = 512;

/// The kinds of trees: for the objects of a heap, for attributes by name, and by their order.
const OBJECTS: u8 = 1;
const NAMES: u8 = 8;
const ORDERS: u8 = 9;

/// An attribute that goes to a heap.
pub struct Item<'a> {
    pub order: u16,
    pub message: &'a [u8],
    /// Its address, if it is in the file already.
    pub place: Option<u64>,
}

/// Writes attributes to a heap in which all are single pieces of the file, and trees that find them. The answer is what a
/// message says about that: where the heap and the trees are. The last one is that of the orders, if it is wanted.
pub fn attributes(out: &mut dyn Out, items: &[Item<'_>], has_orders: bool) -> Result<Vec<u8>> {
    if items.len() > usize::from(u16::MAX) {
        return unsupported("an object with more than 65535 attributes");
    }
    let len = |item: &Item<'_>| item.message.len() as u64;
    let new = items.iter().filter(|item| item.place.is_none());
    // The HDF5 library sees them as numbers.
    let mut next = out.for_numbers(new.map(|item| len(item).next_multiple_of(8)).sum(), 8);
    let (mut objects, mut names, mut orders) = (vec![], vec![], vec![]);
    let mut bytes = 0;
    for (number, item) in (1u64..).zip(items) {
        let place = match item.place {
            Some(place) => place,
            None => {
                out.write_long(item.message, next, None)?;
                let place = next;
                next += len(item).next_multiple_of(8);
                place
            }
        };
        bytes += len(item);
        objects.push(Pen::default().all(&[place, len(item), number]).0);
        // The first byte of the identifier says that the object is not in one of the blocks of the heap.
        let id = Pen(vec![0x10]).put(&number.to_le_bytes()[..7]).put(&[0]).u32(item.order.into());
        let name = attribute::name_of(item.message)?;
        let hash = lookup3(&name);
        orders.push((item.order, id.0.clone()));
        names.push((hash, name, id.u32(hash).0));
    }
    names.sort_unstable();
    orders.sort_unstable();
    let count = items.len() as u64;
    let objects = tree(out, OBJECTS, objects)?;
    let head = Pen(b"FRHP\0".to_vec()).u16(8).u16(0).put(&[2]).u32(4096).all(&[count, objects]);
    // It has no blocks, and nothing that is free in them. Then come its large objects, and its tiny ones.
    let head = head.all(&[0, NOWHERE, 0, 0, 0, 0, bytes, count, 0, 0]);
    // The sizes of blocks that others may want to add.
    let head = head.u16(4).all(&[1024, 64 << 10]).u16(40).u16(1).u64(NOWHERE).u16(0).check();
    let heap = out.add(&head.0)?;
    let names = tree(out, NAMES, names.into_iter().map(|name| name.2).collect())?;
    let pen = Pen::default().all(&[heap, names]);
    if !has_orders {
        return Ok(pen.0);
    }
    Ok(pen.u64(tree(out, ORDERS, orders.into_iter().map(|order| order.1).collect())?).0)
}

/// Writes a tree that has these records, which are in order, in a single node.
fn tree(out: &mut dyn Out, kind: u8, records: Vec<Vec<u8>>) -> Result<u64> {
    let record = records[0].len();
    let size = (10 + records.len() * record).max(NODE).next_power_of_two();
    let mut node = Pen(b"BTLF\0".to_vec()).put(&[kind]).put(&records.concat()).check().0;
    node.resize(size, 0);
    let root = out.add(&node)?;
    let head = Pen(b"BTHD\0".to_vec()).put(&[kind]).u32(size as u32).u16(record as u16).u16(0);
    // When others split and join nodes, in percent.
    let head = head.put(&[100, 40]).u64(root).u16(records.len() as u16).u64(records.len() as u64);
    out.add(&head.check().0)
}
