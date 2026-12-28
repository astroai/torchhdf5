//! Where the chunks of a dataset are, in files that other programs can read while they change (SWMR). A B-tree of version 2
//! says it. Its nodes have checksums, so whoever reads one that is only half written sees that, and tries again. The HDF5
//! library cannot do this with the older trees of other files.

use std::cmp::Ordering;

use crate::btree2::bytes_for;
use crate::change::Hand;
use crate::error::Result;
use crate::nodes::{Child, Form, HEAD, NODE, Node, Rows, number};
use crate::store::Store;
use crate::write::out::Out;
use crate::write::pen;
use crate::write::tree::Place;

/// Where a chunk begins on each axis, and where it is in the file.
type Entry = (Vec<u64>, Place);

/// The kinds of the tree, without filters and with them. A record says where a chunk is, how long it is and which filters
/// did not run, if there are any, and which chunk it is on each axis.
const KINDS: [u8; 2] = [10, 11];
/// The head of a tree has a place of its own.
const UNIT: u64 = 64;

/// What all chunks of a dataset have in common.
pub struct Grid<'a> {
    pub chunk: &'a [u64],
    /// Bytes of an element.
    pub size: usize,
    pub is_filtered: bool,
}

impl Grid<'_> {
    fn chunk_bytes(&self) -> u64 {
        self.chunk.iter().product::<u64>() * self.size as u64
    }

    /// How many bytes the length of a chunk takes in a record.
    fn width(&self) -> usize {
        if self.is_filtered { (bytes_for(self.chunk_bytes()) + 1).min(8) } else { 0 }
    }

    /// How many bytes of a record are in front of the numbers of its chunk.
    fn about(&self) -> usize {
        8 + self.width() + if self.is_filtered { 4 } else { 0 }
    }

    fn form(&self) -> (u8, usize) {
        (KINDS[usize::from(self.is_filtered)], self.about() + 8 * self.chunk.len())
    }

    fn record(&self, (start, place): &Entry) -> Vec<u8> {
        let mut pen = pen::Pen::default().u64(place.address);
        if self.is_filtered {
            pen = pen.put(&u64::from(place.len).to_le_bytes()[..self.width()]).u32(place.mask);
        }
        start.iter().zip(self.chunk).fold(pen, |pen, (start, chunk)| pen.u64(start / chunk)).0
    }

    /// The part of the file that the chunk of a record has.
    fn place(&self, record: &[u8]) -> (u64, u64) {
        let mut len = [0; 8];
        len[..self.width()].copy_from_slice(&record[8..8 + self.width()]);
        (number(record), if self.is_filtered { u64::from_le_bytes(len) } else { self.chunk_bytes() })
    }

    fn compare(&self, one: &[u8], other: &[u8]) -> Ordering {
        let [one, other] = [one, other].map(|record| record[self.about()..].as_chunks().0.iter());
        one.map(|cell| u64::from_le_bytes(*cell)).cmp(other.map(|cell| u64::from_le_bytes(*cell)))
    }

    /// The message about where the chunks are. The tree is at this address, or nowhere if there are none.
    pub fn message(&self, tree: u64) -> Vec<u8> {
        pen::chunked_by(tree, self.chunk, self.size, NODE)
    }

    /// Writes a tree for these chunks, which are in order. The answer is the message.
    pub fn write(&self, out: &mut dyn Out, chunks: impl IntoIterator<Item = Entry>) -> Result<Vec<u8>> {
        let (kind, len) = self.form();
        let records: Vec<u8> = chunks.into_iter().flat_map(|chunk| self.record(&chunk)).collect();
        let mut form = Form::new(kind, len, 0);
        let Some(root) = form.build(out, Rows::new(len, records))? else { return Ok(self.message(pen::NOWHERE)) };
        let address = out.aligned(HEAD as u64, UNIT);
        out.write_at(&form.head(Some(root)), address)?;
        Ok(self.message(address))
    }
}

/// A tree that is in a file.
pub struct Places<'a> {
    grid: Grid<'a>,
    address: u64,
    root: Option<Child>,
    form: Form,
    /// Parts of the file that nobody needs after the change.
    left: Vec<(u64, u64)>,
}

/// A node that has the same chunks as before, where it is, and what others have taken the place of.
type Changed = (Node, u64, Vec<(u64, u64)>);

impl<'a> Places<'a> {
    /// None if another program has written it in another way.
    pub fn open(store: &Store, address: u64, grid: Grid<'a>) -> Result<Option<Self>> {
        let tree = Form::read(store, address)?.filter(|(form, _)| form.kind() == grid.form());
        Ok(tree.map(|(form, root)| Self { grid, address, root, form, left: vec![] }))
    }

    /// Adds chunks, which are in order, or puts them in the place of others. The tree has them all at the end.
    pub fn change(mut self, hand: &mut Hand<'_>, new: &[Entry]) -> Result<()> {
        let new: Vec<_> = new.iter().map(|chunk| self.grid.record(chunk)).collect();
        let mut same = vec![];
        if let Some(root) = self.root
            && self.replace(hand, root, self.form.top(), &new, &mut same)?
        {
            for (node, address, left) in same {
                left.into_iter().for_each(|(address, bytes)| hand.leave(address, bytes));
                hand.commit(&self.form.bytes(&node), address)?;
            }
            return Ok(());
        }
        self.root = match self.root {
            None => self.form.build(hand, Rows::new(self.form.kind().1, new.concat()))?,
            Some(root) => {
                let nodes = self.merge(hand, root, self.form.top(), &new)?;
                Some(self.form.put_above(hand, nodes)?)
            }
        };
        self.left.into_iter().for_each(|(address, bytes)| hand.leave(address, bytes));
        hand.commit(&self.form.head(self.root), self.address)
    }

    /// Finds the nodes that change if the tree has all of these chunks already. If a new one is among them, or a node cannot
    /// change where it is, the answer is false.
    fn replace(
        &self,
        hand: &Hand<'_>,
        child: Child,
        level: usize,
        new: &[Vec<u8>],
        changed: &mut Vec<Changed>,
    ) -> Result<bool> {
        let mut node = self.form.node(hand.store, child, level)?;
        let (mut rest, mut left, mut is_changed) = (new, vec![], false);
        // New chunks are often behind all others, so this begins at the end.
        for i in (0..=node.records.len()).rev() {
            let known = i.checked_sub(1).map(|i| node.records.get(i));
            let here = known.map_or(0, |known| rest.partition_point(|new| self.grid.compare(new, known).is_le()));
            let (others, some) = rest.split_at(here);
            if !some.is_empty() && (level == 0 || !self.replace(hand, node.children[i], level - 1, some, changed)?) {
                return Ok(false);
            }
            rest = others;
            let (Some(known), Some((new, others))) = (known, rest.split_last()) else { break };
            if self.grid.compare(new, known).is_eq() {
                left.extend(self.gone(known, new));
                node.records.set(i - 1, new);
                (rest, is_changed) = (others, true);
            }
        }
        if is_changed {
            if !hand.is_one_step(&self.form.bytes(&node), child.address)? {
                return Ok(false);
            }
            changed.push((node, child.address, left));
        }
        Ok(true)
    }

    /// Where a chunk was before, if it is somewhere else now.
    fn gone(&self, old: &[u8], new: &[u8]) -> Option<(u64, u64)> {
        (number(old) != number(new)).then(|| self.grid.place(old))
    }

    /// Writes new nodes for a node with more chunks. The answer is what the node above it has for them.
    fn merge(
        &mut self,
        hand: &mut Hand<'_>,
        child: Child,
        level: usize,
        new: &[Vec<u8>],
    ) -> Result<(Vec<Child>, Rows)> {
        let old = self.form.node(hand.store, child, level)?;
        self.left.push((child.address, NODE as u64));
        let mut node = Node { level, records: Rows::new(self.form.kind().1, vec![]), children: vec![] };
        let mut rest = new;
        for i in 0..=old.records.len() {
            let known = (i < old.records.len()).then(|| old.records.get(i));
            let here =
                known.map_or(rest.len(), |known| rest.partition_point(|new| self.grid.compare(new, known).is_lt()));
            let (some, others) = rest.split_at(here);
            rest = others;
            if level == 0 {
                some.iter().for_each(|new| node.records.push(new));
            } else if some.is_empty() {
                node.children.push(old.children[i]);
            } else {
                let (children, between) = self.merge(hand, old.children[i], level - 1, some)?;
                node.children.extend(children);
                node.records.push(between.bytes());
            }
            let Some(known) = known else { break };
            match rest.split_first() {
                Some((new, others)) if self.grid.compare(new, known).is_eq() => {
                    self.left.extend(self.gone(known, new));
                    node.records.push(new);
                    rest = others;
                }
                _ => node.records.push(known),
            }
        }
        self.form.put_all(hand, &node)
    }

    /// The parts of the file that the tree has, and also those of the chunks if somebody wants them.
    pub fn parts(&self, store: &Store, with_chunks: bool) -> Result<Vec<(u64, u64)>> {
        let (mut nodes, mut chunks) = (vec![(self.address, HEAD as u64)], vec![]);
        let mut chunk = |record: &[u8]| chunks.push(self.grid.place(record));
        self.form.each(store, self.root, &mut chunk, &mut |node| nodes.push((node, NODE as u64)))?;
        if with_chunks {
            nodes.extend(chunks);
        }
        Ok(nodes)
    }
}
