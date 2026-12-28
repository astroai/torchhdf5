//! B-trees of version 2. They hold records of a fixed size, which only their users understand.

use crate::cursor::{Cursor, Sizes};
use crate::error::{Result, damaged, unsupported};
use crate::glance::{self, go_on};
use crate::hash::Set;
use crate::store::Store;

/// Real trees have fewer than 10 levels.
const MOST_LEVELS: usize = 32;

/// What to look for in a tree.
pub trait Search {
    /// Whether a wanted record can lie between these two. None is the end of the tree.
    fn is_between(&mut self, low: Option<&[u8]>, high: Option<&[u8]>) -> bool;

    /// Whether that is worth reading the node between them ahead of time. It may be wrong.
    fn is_near(&self, _low: Option<&[u8]>, _high: Option<&[u8]>) -> bool {
        true
    }

    /// Takes a record, in the order of the tree. It may be one that nobody wants.
    fn visit(&mut self, record: &[u8]) -> Result<()>;
}

/// Takes all records.
pub struct All<F>(pub F);

impl<F: FnMut(&[u8]) -> Result<()>> Search for All<F> {
    fn is_between(&mut self, _: Option<&[u8]>, _: Option<&[u8]>) -> bool {
        true
    }

    fn visit(&mut self, record: &[u8]) -> Result<()> {
        self.0(record)
    }
}

pub struct Tree<'a> {
    store: &'a Store,
    pub kind: u8,
    address: u64,
    /// Bytes of a node.
    node: usize,
    record: usize,
    root: Option<(u64, usize)>,
    levels: Vec<Level>,
}

/// What follows from the size of the nodes for a level of a tree. The lowest one comes first.
pub struct Level {
    /// How many records fit into a node.
    pub most: usize,
    /// How many bytes a pointer to such a node takes behind its address: for the number of records in the node, and for the
    /// number of those with all below it, which the lowest level does not have.
    pub own: usize,
    pub all: usize,
}

/// The levels of a tree whose nodes and records have so many bytes, with so many levels above the lowest one.
pub fn levels(node: usize, record: usize, offset: usize, depth: usize) -> Vec<Level> {
    let leaf = (node - 10) / record;
    let own = bytes_for(leaf as u64);
    let (mut levels, mut all) = (vec![Level { most: leaf, own, all: 0 }], leaf as u64);
    for level in 1..=depth {
        let pointer = offset + own + levels[level - 1].all;
        let most = node.saturating_sub(10 + pointer) / (record + pointer);
        all = (most as u64 + 1).saturating_mul(all).saturating_add(most as u64);
        levels.push(Level { most, own, all: bytes_for(all) });
    }
    levels
}

impl<'a> Tree<'a> {
    pub fn open(store: &'a Store, address: u64) -> Result<Self> {
        let sizes = store.sizes;
        let head = store.checked(address, Self::head(sizes), Some(b"BTHD"))?;
        let mut cursor = Cursor::new(&head);
        let (version, kind) = (cursor.u8()?, cursor.u8()?);
        if version != 0 {
            return unsupported(format!("version 2.{version} of B-trees is not known yet"));
        }
        let (node, record, depth) = (cursor.u32()? as usize, cursor.u16()? as usize, cursor.u16()? as usize);
        cursor.skip(2)?;
        let root = cursor.address(sizes)?;
        let count = cursor.u16()? as usize;
        if record == 0 || node < 10 + record || depth > MOST_LEVELS {
            return damaged("a B-tree has impossible sizes");
        }
        let levels = levels(node, record, sizes.offset, depth);
        Ok(Self { store, kind, address, node, record, root: root.map(|root| (root, count)), levels })
    }

    /// How many bytes a record has.
    pub fn record(&self) -> usize {
        self.record
    }

    pub fn search(&self, search: &mut impl Search) -> Result<()> {
        self.search_all(search).map(|_| ())
    }

    /// The same, and the addresses of all nodes in which it was.
    fn search_all(&self, search: &mut impl Search) -> Result<Set<u64>> {
        let mut seen = Set::default();
        if let Some(root) = self.root {
            self.node(root, self.levels.len() - 1, None, None, search, &mut seen)?;
        }
        Ok(seen)
    }

    /// Where the tree is in the file.
    pub fn places(&self) -> Result<Vec<(u64, u64)>> {
        let nodes = self.search_all(&mut All(|_: &[u8]| Ok(())))?;
        let head = (self.address, Self::head(self.store.sizes));
        Ok(nodes.into_iter().map(|node| (node, self.node as u64)).chain([head]).collect())
    }

    fn head(sizes: Sizes) -> u64 {
        (4 + 2 + 4 + 2 + 2 + 2 + sizes.offset + 2 + sizes.length + 4) as u64
    }

    fn node(
        &self,
        (address, count): (u64, usize),
        level: usize,
        low: Option<&[u8]>,
        high: Option<&[u8]>,
        search: &mut impl Search,
        seen: &mut Set<u64>,
    ) -> Result<()> {
        if !seen.insert(address) {
            return damaged("a B-tree has the same node twice");
        }
        let sizes = self.store.sizes;
        let records = count * self.record;
        let (own, below) = if level > 0 { (self.levels[level - 1].own, self.levels[level - 1].all) } else { (0, 0) };
        let pointers = if level > 0 { (count + 1) * (sizes.offset + own + below) } else { 0 };
        let signature = if level > 0 { b"BTIN" } else { b"BTLF" };
        let node = self.store.checked(address, (4 + 2 + records + pointers + 4) as u64, Some(signature))?;
        if node[1] != self.kind {
            return damaged("a B-tree has a node of another tree");
        }
        let (records, pointers) = node[2..].split_at(records);
        let record = |i: usize| &records[i * self.record..][..self.record];
        let ends =
            |i: usize| (if i > 0 { Some(record(i - 1)) } else { low }, if i < count { Some(record(i)) } else { high });
        if level > 0 {
            let step = sizes.offset + own + below;
            let near = (0..=count).filter(|&i| search.is_near(ends(i).0, ends(i).1));
            self.store.expect(near.filter_map(|i| {
                let mut cursor = Cursor::new(&pointers[i * step..]);
                Some((cursor.place(sizes).ok()?, 10 + cursor.uint(own).ok()? * self.record as u64))
            }))?;
        }
        let mut cursor = Cursor::new(pointers);
        for i in 0..=count {
            if level > 0 {
                let child = (cursor.place(sizes)?, cursor.uint(own)? as usize);
                cursor.skip(below)?;
                let (low, high) = ends(i);
                if search.is_between(low, high) {
                    go_on(self.node(child, level - 1, low, high, search, seen))?;
                }
            }
            if i < count {
                go_on(search.visit(record(i)))?;
            }
        }
        glance::all()
    }
}

/// How many bytes a number up to this one takes.
pub fn bytes_for(most: u64) -> usize {
    most.max(1).ilog2() as usize / 8 + 1
}
