//! The nodes of B-trees of version 2, for whoever changes one. Most changes write new nodes, and the tree has them as soon as
//! its head says where the root is.

use crate::btree2::{Level, levels};
use crate::error::{Result, damaged};
use crate::store::Store;
use crate::write::out::Out;
use crate::write::pen::{NOWHERE, Pen};

/// Bytes of a node, and of the head of a tree.
pub const NODE: usize = 2048;
pub const HEAD: usize = 38;

/// Records of the same size, one behind the other.
#[derive(Clone)]
pub struct Rows {
    size: usize,
    bytes: Vec<u8>,
}

/// A node, as the one above knows it.
#[derive(Clone, Copy)]
pub struct Child {
    pub address: u64,
    /// How many records it has, and how many there are with those below it.
    pub count: u64,
    pub all: u64,
}

pub struct Node {
    pub level: usize,
    pub records: Rows,
    /// One more than there are records, if it is not a leaf.
    pub children: Vec<Child>,
}

/// What the nodes of a tree have in common.
pub struct Form {
    kind: u8,
    record: usize,
    levels: Vec<Level>,
}

pub fn number(bytes: &[u8]) -> u64 {
    bytes.first_chunk().map_or(0, |bytes| u64::from_le_bytes(*bytes))
}

impl Rows {
    pub fn new(size: usize, bytes: Vec<u8>) -> Self {
        Self { size, bytes }
    }

    pub fn len(&self) -> usize {
        self.bytes.len() / self.size
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    pub fn get(&self, i: usize) -> &[u8] {
        &self.bytes[i * self.size..(i + 1) * self.size]
    }

    pub fn iter(&self) -> impl DoubleEndedIterator<Item = &[u8]> {
        self.bytes.chunks_exact(self.size)
    }

    pub fn set(&mut self, i: usize, record: &[u8]) {
        self.bytes[i * self.size..(i + 1) * self.size].copy_from_slice(record);
    }

    /// Puts records in front of the one with this number.
    pub fn insert(&mut self, i: usize, records: &[u8]) {
        let at = i * self.size;
        self.bytes.splice(at..at, records.iter().copied());
    }

    pub fn push(&mut self, records: &[u8]) {
        self.bytes.extend_from_slice(records);
    }

    pub fn remove(&mut self, i: usize) -> Vec<u8> {
        self.bytes.drain(i * self.size..(i + 1) * self.size).collect()
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    fn part(&self, start: usize, count: usize) -> Self {
        Self::new(self.size, self.bytes[start * self.size..(start + count) * self.size].to_vec())
    }
}

impl Form {
    pub fn new(kind: u8, record: usize, top: usize) -> Self {
        Self { kind, record, levels: levels(NODE, record, 8, top) }
    }

    /// A tree with its root, or None if it is not like those that we write.
    pub fn read(store: &Store, address: u64) -> Result<Option<(Self, Option<Child>)>> {
        let head = store.bytes(address, HEAD as u64)?;
        let short = |at: usize| u16::from_le_bytes([head[at], head[at + 1]]);
        let root = Child { address: number(&head[16..]), count: short(24).into(), all: number(&head[26..]) };
        let (record, top) = (usize::from(short(10)), usize::from(short(12)));
        if top > 8 || record == 0 || record > NODE / 4 {
            return Ok(None);
        }
        let (form, root) = (Self::new(head[5], record, top), (root.address != NOWHERE).then_some(root));
        Ok((*form.head(root) == *head).then_some((form, root)))
    }

    pub fn kind(&self) -> (u8, usize) {
        (self.kind, self.record)
    }

    /// The level of the root. The leaves have level 0.
    pub fn top(&self) -> usize {
        self.levels.len() - 1
    }

    pub fn set_top(&mut self, top: usize) {
        self.levels = levels(NODE, self.record, 8, top);
    }

    /// How many records fit into a node.
    pub fn most(&self, level: usize) -> usize {
        self.levels[level].most
    }

    pub fn head(&self, root: Option<Child>) -> Vec<u8> {
        let root = root.unwrap_or(Child { address: NOWHERE, count: 0, all: 0 });
        let head = Pen(b"BTHD\0".to_vec()).put(&[self.kind]).u32(NODE as u32).u16(self.record as u16);
        // When others split and join nodes, in percent.
        let head = head.u16(self.top() as u16).put(&[100, 40]);
        head.u64(root.address).u16(root.count as u16).u64(root.all).check().0
    }

    pub fn node(&self, store: &Store, child: Child, level: usize) -> Result<Node> {
        let count = child.count as usize;
        let (own, below) = if level > 0 { (self.levels[0].own, self.levels[level - 1].all) } else { (0, 0) };
        let step = 8 + own + below;
        let pointers = if level > 0 { (count + 1) * step } else { 0 };
        if count > self.most(level) {
            return damaged("a B-tree has a node with too many records");
        }
        let signature = if level > 0 { b"BTIN" } else { b"BTLF" };
        let len = (6 + count * self.record + pointers + 4) as u64;
        let bytes = store.checked(child.address, len, Some(signature))?;
        if bytes[1] != self.kind {
            return damaged("a B-tree has a node of another tree");
        }
        let (records, pointers) = bytes[2..].split_at(count * self.record);
        let uint = |bytes: &[u8]| bytes.iter().rev().fold(0, |all, &byte| all << 8 | u64::from(byte));
        let children = pointers.chunks_exact(step.max(1)).map(|pointer| {
            let count = uint(&pointer[8..8 + own]);
            let all = if below > 0 { uint(&pointer[8 + own..]) } else { count };
            Child { address: number(pointer), count, all }
        });
        Ok(Node { level, records: Rows::new(self.record, records.to_vec()), children: children.collect() })
    }

    /// All bytes of a node.
    pub fn bytes(&self, node: &Node) -> Vec<u8> {
        let signature = if node.level > 0 { b"BTIN" } else { b"BTLF" };
        let mut pen = Pen(signature.to_vec()).put(&[0, self.kind]).put(node.records.bytes());
        for child in &node.children {
            let below = self.levels[node.level - 1].all;
            pen = pen.u64(child.address).put(&child.count.to_le_bytes()[..self.levels[0].own]);
            pen = pen.put(&child.all.to_le_bytes()[..below]);
        }
        let mut bytes = pen.check().0;
        bytes.resize(NODE, 0);
        bytes
    }

    /// Writes a node to a new place.
    pub fn put(&self, out: &mut dyn Out, node: &Node) -> Result<Child> {
        let address = out.aligned(NODE as u64, 64);
        out.write_at(&self.bytes(node), address)?;
        let count = node.records.len() as u64;
        Ok(Child { address, count, all: count + node.children.iter().map(|child| child.all).sum::<u64>() })
    }

    /// The same, with as many nodes as it takes for the records. Those between two of these nodes go to the node above.
    pub fn put_all(&self, out: &mut dyn Out, node: &Node) -> Result<(Vec<Child>, Rows)> {
        let mut between = Rows::new(self.record, vec![]);
        let count = (node.records.len() + 1).div_ceil(self.most(node.level) + 1);
        if count <= 1 {
            return Ok((vec![self.put(out, node)?], between));
        }
        let all = node.records.len() - (count - 1);
        let (mut children, mut start) = (vec![], 0);
        for i in 0..count {
            // All have about the same number of them. With too few, the HDF5 library could not take any away.
            let here = all / count + usize::from(i < all % count);
            let below = node.children.get(start..=start + here).unwrap_or(&[]).to_vec();
            let part = Node { level: node.level, records: node.records.part(start, here), children: below };
            children.push(self.put(out, &part)?);
            start += here + 1;
            if i + 1 < count {
                between.push(node.records.get(start - 1));
            }
        }
        Ok((children, between))
    }

    /// Writes nodes above these until there is only one.
    pub fn put_above(&mut self, out: &mut dyn Out, (mut children, mut records): (Vec<Child>, Rows)) -> Result<Child> {
        while children.len() > 1 {
            let level = self.top() + 1;
            self.set_top(level);
            (children, records) = self.put_all(out, &Node { level, records, children })?;
        }
        Ok(children[0])
    }

    /// Writes a tree with these records, which are in order. The answer is its root.
    pub fn build(&mut self, out: &mut dyn Out, records: Rows) -> Result<Option<Child>> {
        if records.is_empty() {
            return Ok(None);
        }
        self.set_top(0);
        let leaves = self.put_all(out, &Node { level: 0, records, children: vec![] })?;
        self.put_above(out, leaves).map(Some)
    }

    /// Calls `work` with all records, and `node` with the address of each node.
    pub fn each(
        &self,
        store: &Store,
        root: Option<Child>,
        work: &mut dyn FnMut(&[u8]),
        node: &mut dyn FnMut(u64),
    ) -> Result<()> {
        let mut rest: Vec<_> = root.map(|root| (root, self.top())).into_iter().collect();
        while let Some((child, level)) = rest.pop() {
            node(child.address);
            let here = self.node(store, child, level)?;
            here.records.iter().for_each(&mut *work);
            rest.extend(here.children.into_iter().map(|child| (child, level - 1)));
        }
        Ok(())
    }
}
