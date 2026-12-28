//! B-trees that say where chunks are. A change makes new nodes for all that differ, up to the root.

use crate::error::{Result, damaged};
use crate::store::Store;
use crate::write::pen::{NOWHERE, Pen};
use crate::write::tree::Place;

/// Where a chunk begins on each axis, and where it is in the file.
pub type Entry = (Vec<u64>, Place);

/// The first element of a chunk, or one behind the last chunk, behind its size and which filters did not run.
type Key = Vec<u8>;

fn start_of(key: &[u8]) -> impl Iterator<Item = u64> {
    key[8..].as_chunks().0.iter().map(|bytes| u64::from_le_bytes(*bytes))
}

fn key(start: &[u64], place: &Place, last: u64) -> Key {
    Pen::default().u32(place.len).u32(place.mask).all(start).u64(last).0
}

struct Node {
    address: u64,
    left: u64,
    right: u64,
    level: u8,
    /// One key more than there are children.
    keys: Vec<Key>,
    children: Vec<u64>,
}

impl Node {
    fn read(store: &Store, address: u64, level: Option<u8>, axes: usize) -> Result<Self> {
        let len = 8 + 8 * (axes + 1);
        let head = store.bytes(address, 24)?;
        let number = |bytes: &[u8]| bytes.first_chunk().map_or(0, |bytes| u64::from_le_bytes(*bytes));
        let count = usize::from(u16::from_le_bytes([head[6], head[7]]));
        if !head.starts_with(b"TREE\x01") || level.is_some_and(|level| level != head[5]) {
            return damaged("a B-tree has a node of another tree");
        }
        if count == 0 && head[5] > 0 {
            return damaged("a B-tree has a node above nothing");
        }
        let node = store.bytes(address + 24, (count * (len + 8) + len) as u64)?;
        let keys: Vec<Key> = node.chunks(len + 8).map(|both| both[..len].to_vec()).collect();
        if !keys.is_sorted_by(|one, other| start_of(one).lt(start_of(other))) {
            return damaged("the index of the chunks is not in order");
        }
        let children = node.chunks_exact(len + 8).map(|both| number(&both[len..])).collect();
        Ok(Self { address, level: head[5], left: number(&head[8..]), right: number(&head[16..]), keys, children })
    }

    fn bytes(&self, len: usize) -> Vec<u8> {
        let pen = Pen(b"TREE\x01".to_vec()).put(&[self.level]).u16(self.children.len() as u16);
        let mut pen = pen.u64(self.left).u64(self.right);
        for (key, &child) in self.keys.iter().zip(&self.children) {
            pen = pen.put(key).u64(child);
        }
        let mut bytes = pen.put(&self.keys[self.children.len()]).0;
        bytes.resize(len, 0);
        bytes
    }
}

/// New nodes that take the place of others.
#[derive(Default)]
pub struct Change {
    /// The new nodes of each level, from the lowest one on. Those that take the place of the same one are together.
    levels: Vec<Vec<Vec<Node>>>,
    /// What nobody needs any more: nodes, and chunks that have others in their place.
    pub left: Vec<(u64, u64)>,
    /// Neighbours that stay, and have to know about new nodes: where, and what.
    pub neighbours: Vec<(u64, u64)>,
}

/// The shape of a tree.
pub struct Tree<'a> {
    pub store: &'a Store,
    /// Half of the most children of a node.
    pub half: usize,
    /// The shape of the chunks.
    pub chunk: &'a [u64],
    /// Bytes of an element.
    pub element: u64,
}

impl Tree<'_> {
    fn key_len(&self) -> usize {
        8 + 8 * (self.chunk.len() + 1)
    }

    /// Bytes of a node.
    fn node_len(&self) -> usize {
        24 + 2 * self.half * (self.key_len() + 8) + self.key_len()
    }

    /// The key behind a chunk on every axis.
    fn end(&self, start: &[u64]) -> Key {
        let end: Vec<u64> = start.iter().zip(self.chunk).map(|(start, chunk)| start + chunk).collect();
        key(&end, &Place { address: 0, len: 0, mask: 0 }, self.element)
    }

    /// All chunks of a tree, in order.
    pub fn entries(&self, root: u64) -> Result<Vec<Entry>> {
        let mut found = vec![];
        self.collect(root, None, &mut found)?;
        Ok(found)
    }

    fn collect(&self, address: u64, level: Option<u8>, found: &mut Vec<Entry>) -> Result<()> {
        let node = Node::read(self.store, address, level, self.chunk.len())?;
        for (key, &child) in node.keys.iter().zip(&node.children) {
            if node.level > 0 {
                self.collect(child, Some(node.level - 1), found)?;
                continue;
            }
            let number = |at: usize| u32::from_le_bytes([key[at], key[at + 1], key[at + 2], key[at + 3]]);
            let start = start_of(key).take(self.chunk.len()).collect();
            found.push((start, Place { address: child, len: number(0), mask: number(4) }));
        }
        Ok(())
    }

    /// The places of all nodes.
    pub fn nodes(&self, root: u64, level: Option<u8>, found: &mut Vec<(u64, u64)>) -> Result<()> {
        let node = Node::read(self.store, root, level, self.chunk.len())?;
        found.push((root, self.node_len() as u64));
        if node.level > 0 {
            node.children.iter().try_for_each(|&child| self.nodes(child, Some(node.level - 1), found))?;
        }
        Ok(())
    }

    /// Adds chunks, or puts them in the place of others. `new` is in order. Without a root, they make a new tree. `room`
    /// says where a node can go. The answer is the new root.
    pub fn change(&self, root: Option<u64>, new: &[Entry], room: &mut dyn FnMut(u64) -> u64) -> Result<(u64, Change)> {
        let mut change = Change::default();
        let (mut keys, mut children, mut level) = match root {
            Some(root) => {
                let nodes = self.replace(root, None, new, &mut change, room)?;
                let level = change.levels.len() as u8;
                (nodes.0, nodes.1, level)
            }
            None => {
                let Some((last, _)) = new.last() else { return Ok((NOWHERE, change)) };
                let mut keys: Vec<Key> = new.iter().map(|(start, place)| key(start, place, 0)).collect();
                keys.push(self.end(last));
                (keys, new.iter().map(|(_, place)| place.address).collect(), 0)
            }
        };
        while children.len() > 1 || level == 0 && root.is_none() {
            let nodes = self.split(level, (NOWHERE, NOWHERE), keys, children, false, room);
            (keys, children) = above(&nodes);
            change.levels.push(vec![nodes]);
            level += 1;
        }
        Ok((children[0], change))
    }

    /// Makes nodes that have these children, with neighbours to their left and right.
    fn split(
        &self,
        level: u8,
        (left, right): (u64, u64),
        keys: Vec<Key>,
        children: Vec<u64>,
        is_even: bool,
        room: &mut dyn FnMut(u64) -> u64,
    ) -> Vec<Node> {
        let most = 2 * self.half;
        let count = children.len().div_ceil(most);
        let each = if is_even { children.len().div_ceil(count) } else { most };
        let mut nodes: Vec<Node> = (children.chunks(each).enumerate())
            .map(|(i, part)| Node {
                address: room(self.node_len() as u64),
                left,
                right,
                level,
                keys: keys[i * each..=i * each + part.len()].to_vec(),
                children: part.to_vec(),
            })
            .collect();
        for i in 1..nodes.len() {
            nodes[i - 1].right = nodes[i].address;
            nodes[i].left = nodes[i - 1].address;
        }
        nodes
    }

    /// Makes new nodes for a node with other children. The answer is what the node above it has for them.
    fn replace(
        &self,
        address: u64,
        level: Option<u8>,
        new: &[Entry],
        change: &mut Change,
        room: &mut dyn FnMut(u64) -> u64,
    ) -> Result<(Vec<Key>, Vec<u64>)> {
        let node = Node::read(self.store, address, level, self.chunk.len())?;
        change.left.push((address, self.node_len() as u64));
        let count = node.children.len();
        let (mut keys, mut children) = (vec![], vec![]);
        let mut end = node.keys[count].clone();
        let is_before = |entry: &Entry, key: &Key| entry.0.iter().copied().lt(start_of(key).take(self.chunk.len()));
        let mut rest = new;
        let mut is_at_end = false;
        if node.level == 0 {
            for (old, &child) in node.keys.iter().zip(&node.children) {
                while let Some((entry, others)) = rest.split_first()
                    && is_before(entry, old)
                {
                    keys.push(key(&entry.0, &entry.1, 0));
                    children.push(entry.1.address);
                    rest = others;
                }
                if let Some((entry, others)) = rest.split_first()
                    && entry.0.iter().copied().eq(start_of(old).take(self.chunk.len()))
                {
                    keys.push(key(&entry.0, &entry.1, 0));
                    children.push(entry.1.address);
                    let len = u32::from_le_bytes([old[0], old[1], old[2], old[3]]);
                    change.left.push((child, len.into()));
                    rest = others;
                } else {
                    keys.push(old.clone());
                    children.push(child);
                }
            }
            is_at_end = !rest.is_empty();
            for (start, place) in rest {
                keys.push(key(start, place, 0));
                children.push(place.address);
            }
            if let Some((last, _)) = rest.last() {
                let new_end = self.end(last);
                if start_of(&end).lt(start_of(&new_end)) {
                    end = new_end;
                }
            }
        } else {
            for i in 0..count {
                // The first child also gets what is before it, and the last one what is behind it.
                let here = if i + 1 == count {
                    rest.len()
                } else {
                    rest.partition_point(|entry| is_before(entry, &node.keys[i + 1]))
                };
                let (some, others) = rest.split_at(here);
                rest = others;
                if some.is_empty() {
                    keys.push(node.keys[i].clone());
                    children.push(node.children[i]);
                    continue;
                }
                let (mut new_keys, new_children) =
                    self.replace(node.children[i], Some(node.level - 1), some, change, room)?;
                let last = new_keys.pop();
                if i + 1 == count {
                    is_at_end = new_children.len() > 1;
                    end = last.unwrap_or(end);
                }
                keys.extend(new_keys);
                children.extend(new_children);
            }
        }
        keys.push(end);
        let nodes = self.split(node.level, (node.left, node.right), keys, children, !is_at_end, room);
        let above = above(&nodes);
        while change.levels.len() <= usize::from(node.level) {
            change.levels.push(vec![]);
        }
        change.levels[usize::from(node.level)].push(nodes);
        Ok(above)
    }
}

/// What a node above these has.
fn above(nodes: &[Node]) -> (Vec<Key>, Vec<u64>) {
    let mut keys: Vec<Key> = nodes.iter().map(|node| node.keys[0].clone()).collect();
    keys.extend(nodes.last().map(|node| node.keys[node.children.len()].clone()));
    (keys, nodes.iter().map(|node| node.address).collect())
}

impl Change {
    /// Lets nodes know about their new neighbours, and calls `write` with the bytes of each new one and its address.
    pub fn finish(&mut self, tree: &Tree<'_>, write: &mut dyn FnMut(&[u8], u64) -> Result<()>) -> Result<()> {
        let gone: std::collections::HashSet<u64> = self.left.iter().map(|piece| piece.0).collect();
        for level in &mut self.levels {
            for i in 0..level.len() {
                let first = &level[i][0];
                let (left, right) = (first.left, level[i][level[i].len() - 1].right);
                if left != NOWHERE {
                    if gone.contains(&left) && i > 0 {
                        let (before, here) = level.split_at_mut(i);
                        let (Some(before), here) = (before[i - 1].last_mut(), &mut here[0][0]) else { continue };
                        (before.right, here.left) = (here.address, before.address);
                    } else {
                        self.neighbours.push((left + 16, first.address));
                    }
                }
                if right != NOWHERE && !gone.contains(&right) {
                    let last = &level[i][level[i].len() - 1];
                    self.neighbours.push((right + 8, last.address));
                }
            }
            for node in level.iter().flatten() {
                write(&node.bytes(tree.node_len()), node.address)?;
            }
        }
        Ok(())
    }
}
