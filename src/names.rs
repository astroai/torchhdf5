//! Names of groups that have many links and no table, because they know in which order the links were made, or because some
//! links lead to other files. A heap has the links, and a B-tree finds them by name, as the HDF5 library does it. A change
//! writes new nodes for the tree, and ends with the few bytes that say where its root is.

use std::cmp::Ordering;

use crate::change::Hand;
use crate::cursor::lookup3;
use crate::error::{Result, argument, damaged};
use crate::link;
use crate::nodes::{Child, Form, NODE, Node, Rows, number};
use crate::store::Store;
use crate::write::out::Out;
use crate::write::pen::{NOWHERE, Pen};

/// Blocks of the heap in a row, and how many there can be. The first two rows have the smallest ones, and each row behind
/// them has blocks of twice the size of those before.
const WIDTH: usize = 4;
const ROWS: usize = 14;
const FIRST: u64 = 4096;
const LARGEST: u64 = 1 << 24;
/// Bytes at the start of a block.
const BLOCK_HEAD: u64 = 17;
/// The most bytes of a link in the heap.
const MOST: usize = 2048;
const HEAP_HEAD: usize = 146;

/// The kind of the tree. A record has the hash of a name, and where its link is in the heap.
const KIND: u8 = 5;
const RECORD: usize = 11;

fn size_of(block: usize) -> u64 {
    FIRST << (block / WIDTH).saturating_sub(1)
}

/// Where a block begins, if all blocks were one piece.
fn start_of(block: usize) -> u64 {
    (0..block).map(size_of).sum()
}

struct Heap {
    address: u64,
    /// Where the list of the blocks is.
    root: u64,
    blocks: Vec<u64>,
    /// Bytes at the end of the last block that nobody uses.
    free: u64,
    /// How many links it has.
    count: u64,
    is_grown: bool,
}

impl Heap {
    /// None if it is not like those that we write.
    fn read(store: &Store, address: u64) -> Result<Option<Self>> {
        let head = store.bytes(address, HEAP_HEAD as u64)?;
        let [free, allocated, count, root] = [30, 54, 70, 132].map(|at| number(&head[at..]));
        let Some(blocks) = (0..=WIDTH * ROWS).find(|&block| start_of(block) == allocated) else { return Ok(None) };
        let mut heap = Self { address, root, blocks: vec![NOWHERE; blocks], free: 0, count, is_grown: false };
        let Some(rest) = free.checked_sub(heap.free_behind()) else { return Ok(None) };
        heap.free = rest;
        let most = if blocks > 0 { size_of(blocks - 1) - BLOCK_HEAD } else { 0 };
        if heap.free > most || *heap.head() != *head {
            return Ok(None);
        }
        let list = store.bytes(root, heap.list().len() as u64)?;
        heap.blocks =
            list[17..].as_chunks::<8>().0.iter().take(blocks).map(|place| u64::from_le_bytes(*place)).collect();
        Ok((*heap.list() == *list).then_some(heap))
    }

    /// Free bytes in blocks that are not there yet, which count as well.
    fn free_behind(&self) -> u64 {
        (self.blocks.len()..WIDTH * ROWS).map(|block| size_of(block) - BLOCK_HEAD).sum()
    }

    fn head(&self) -> Vec<u8> {
        let head = Pen(b"FRHP\0".to_vec()).u16(RECORD as u16 - 4).u16(0).put(&[0]).u32(MOST as u32);
        let allocated = start_of(self.blocks.len());
        // No objects outside of the blocks, and no list of what is free.
        let head = head.all(&[0, NOWHERE, self.free + self.free_behind(), NOWHERE]);
        let head = head.all(&[start_of(WIDTH * ROWS), allocated, allocated, self.count, 0, 0, 0, 0]);
        let head = head.u16(WIDTH as u16).all(&[FIRST, LARGEST]).u16(32).u16(1);
        head.u64(self.root).u16(ROWS as u16).check().0
    }

    fn list(&self) -> Vec<u8> {
        let list = Pen(b"FHIB\0".to_vec()).u64(self.address).u32(0).all(&self.blocks);
        list.all(&vec![NOWHERE; WIDTH * ROWS - self.blocks.len()]).check().0
    }

    /// Writes a link, which nobody finds yet. The answer is its name in the heap.
    fn add(&mut self, out: &mut dyn Out, message: &[u8]) -> Result<[u8; RECORD - 4]> {
        let len = message.len() as u64;
        if self.free < len {
            let block = self.blocks.len();
            if block == WIDTH * ROWS || message.len() > MOST {
                return argument("a group has no room for another link");
            }
            let address = out.aligned(size_of(block), 64);
            let head = Pen(b"FHDB\0".to_vec()).u64(self.address).u32(start_of(block) as u32);
            out.write_at(&head.0, address)?;
            self.blocks.push(address);
            (self.free, self.is_grown) = (size_of(block) - BLOCK_HEAD, true);
        }
        let block = self.blocks.len() - 1;
        let at = size_of(block) - self.free;
        out.write_at(message, self.blocks[block] + at)?;
        self.free -= len;
        self.count += 1;
        let id = Pen(vec![0]).u32((start_of(block) + at) as u32).u16(len as u16);
        Ok(*id.0.first_chunk().expect("it has 7 bytes"))
    }

    /// Changes what the file says about it.
    fn save(&mut self, hand: &mut Hand<'_>) -> Result<()> {
        if std::mem::take(&mut self.is_grown) {
            hand.commit(&self.list(), self.root)?;
        }
        hand.commit(&self.head(), self.address)
    }

    /// The link of a record.
    fn get(&self, store: &Store, record: &[u8]) -> Result<crate::store::Bytes> {
        let at = u64::from(u32::from_le_bytes([record[5], record[6], record[7], record[8]]));
        let len = len_of(record);
        let block = (0..self.blocks.len()).find(|&block| at < start_of(block + 1));
        match block.map(|block| (self.blocks[block], at - start_of(block), size_of(block))) {
            Some((address, at, size)) if record[4] == 0 && at + len <= size => store.bytes(address + at, len),
            _ => damaged("an object leaves its heap"),
        }
    }
}

fn len_of(record: &[u8]) -> u64 {
    u16::from_le_bytes([record[9], record[10]]).into()
}

/// A name that somebody looks for.
struct Name<'a> {
    hash: u32,
    name: &'a [u8],
}

impl<'a> Name<'a> {
    fn new(name: &'a [u8]) -> Self {
        Self { hash: lookup3(name), name }
    }
}

struct Tree {
    address: u64,
    root: Option<Child>,
    form: Form,
    /// Nodes that others have taken the place of.
    left: Vec<u64>,
}

impl Tree {
    fn read(store: &Store, address: u64) -> Result<Option<Self>> {
        let tree = Form::read(store, address)?.filter(|(form, _)| form.kind() == (KIND, RECORD));
        Ok(tree.map(|(form, root)| Self { address, root, form, left: vec![] }))
    }

    /// Where a name is among the records of a node, or where it would be.
    fn search(&self, store: &Store, heap: &Heap, node: &Node, name: &Name<'_>) -> Result<(usize, bool)> {
        let (mut low, mut high) = (0, node.records.len());
        while low < high {
            let middle = (low + high) / 2;
            let record = node.records.get(middle);
            let hash = u32::from_le_bytes([record[0], record[1], record[2], record[3]]);
            let order = match hash.cmp(&name.hash) {
                Ordering::Equal => link::name(&heap.get(store, record)?)?.cmp(name.name),
                order => order,
            };
            match order {
                Ordering::Less => low = middle + 1,
                Ordering::Equal => return Ok((middle, true)),
                Ordering::Greater => high = middle,
            }
        }
        Ok((low, false))
    }

    fn insert(&mut self, hand: &mut Hand<'_>, heap: &Heap, record: &[u8], name: &Name<'_>) -> Result<()> {
        self.root = match self.root {
            None => self.form.build(hand, Rows::new(RECORD, record.to_vec()))?,
            Some(root) => {
                let nodes = self.insert_below(hand, heap, root, self.form.top(), record, name)?;
                Some(self.form.put_above(hand, nodes)?)
            }
        };
        Ok(())
    }

    fn insert_below(
        &mut self,
        hand: &mut Hand<'_>,
        heap: &Heap,
        child: Child,
        level: usize,
        record: &[u8],
        name: &Name<'_>,
    ) -> Result<(Vec<Child>, Rows)> {
        let mut node = self.form.node(hand.store, child, level)?;
        let (i, is_here) = self.search(hand.store, heap, &node, name)?;
        if is_here {
            return argument("there is a link with this name already");
        }
        self.left.push(child.address);
        if level == 0 {
            node.records.insert(i, record);
        } else {
            let (children, between) = self.insert_below(hand, heap, node.children[i], level - 1, record, name)?;
            node.children.splice(i..=i, children);
            node.records.insert(i, between.bytes());
        }
        self.form.put_all(hand, &node)
    }

    /// Takes a name out. False means that there is none.
    fn remove(&mut self, hand: &mut Hand<'_>, heap: &Heap, name: &Name<'_>) -> Result<bool> {
        let level = self.form.top();
        let Some(root) = self.root else { return Ok(false) };
        let Some(node) = self.remove_below(hand, heap, root, level, name)? else { return Ok(false) };
        self.root = match &node.children[..] {
            _ if !node.records.is_empty() => Some(self.form.put(hand, &node)?),
            [child] => {
                self.form.set_top(level - 1);
                Some(*child)
            }
            _ => None,
        };
        Ok(true)
    }

    /// The answer is the node without the name, which is not written yet, or None if the name is not there.
    fn remove_below(
        &mut self,
        hand: &mut Hand<'_>,
        heap: &Heap,
        child: Child,
        level: usize,
        name: &Name<'_>,
    ) -> Result<Option<Node>> {
        let mut node = self.form.node(hand.store, child, level)?;
        let (i, is_here) = self.search(hand.store, heap, &node, name)?;
        if level == 0 {
            if !is_here {
                return Ok(None);
            }
            node.records.remove(i);
        } else if is_here {
            // The one before it takes its place.
            let (below, last) = self.remove_last(hand, node.children[i], level - 1)?;
            node.records.set(i, &last);
            self.put_below(hand, &mut node, i, below)?;
        } else {
            let Some(below) = self.remove_below(hand, heap, node.children[i], level - 1, name)? else {
                return Ok(None);
            };
            self.put_below(hand, &mut node, i, below)?;
        }
        self.left.push(child.address);
        Ok(Some(node))
    }

    fn remove_last(&mut self, hand: &mut Hand<'_>, child: Child, level: usize) -> Result<(Node, Vec<u8>)> {
        let mut node = self.form.node(hand.store, child, level)?;
        self.left.push(child.address);
        if level > 0 {
            let i = node.records.len();
            let (below, last) = self.remove_last(hand, node.children[i], level - 1)?;
            self.put_below(hand, &mut node, i, below)?;
            return Ok((node, last));
        }
        let Some(i) = node.records.len().checked_sub(1) else { return damaged("a B-tree has an empty node") };
        let last = node.records.remove(i);
        Ok((node, last))
    }

    /// Writes the child `i` of a node, together with the one beside it if it has few records left.
    fn put_below(&mut self, hand: &mut Hand<'_>, node: &mut Node, i: usize, below: Node) -> Result<()> {
        if below.records.len() > self.form.most(below.level) / 3 {
            node.children[i] = self.form.put(hand, &below)?;
            return Ok(());
        }
        let is_last = i == node.records.len();
        let left = if is_last { i.saturating_sub(1) } else { i };
        if node.records.is_empty() {
            return damaged("a B-tree has a node with a single child");
        }
        let known = node.children[if is_last { left } else { left + 1 }];
        let beside = self.form.node(hand.store, known, below.level)?;
        self.left.push(known.address);
        let (mut one, other) = if is_last { (beside, below) } else { (below, beside) };
        one.records.push(&node.records.remove(left));
        one.records.push(other.records.bytes());
        one.children.extend(other.children);
        let (children, between) = self.form.put_all(hand, &one)?;
        node.children.splice(left..=left + 1, children);
        node.records.insert(left, between.bytes());
        Ok(())
    }

    /// Changes what the file says about it. This ends a change.
    fn save(&mut self, hand: &mut Hand<'_>) -> Result<()> {
        std::mem::take(&mut self.left).into_iter().for_each(|address| hand.leave(address, NODE as u64));
        hand.commit(&self.form.head(self.root), self.address)
    }
}

/// The heap and the tree of a group.
pub struct Names {
    heap: Heap,
    tree: Tree,
}

impl Names {
    /// What the message `info` of a group is about, or None if we cannot change it: another program has written it.
    pub fn open(store: &Store, info: &[u8]) -> Result<Option<Self>> {
        let flags = info.get(1).copied().unwrap_or(0);
        let start = if flags & 1 != 0 { 10 } else { 2 };
        // With a second tree, for the order, it is not ours.
        let Some(places) = info.get(start..start + 16).filter(|_| flags & 2 == 0) else { return Ok(None) };
        let (heap, tree) = (number(places), number(&places[8..]));
        if heap == NOWHERE || tree == NOWHERE {
            return Ok(None);
        }
        let (Some(heap), Some(tree)) = (Heap::read(store, heap)?, Tree::read(store, tree)?) else { return Ok(None) };
        Ok(Some(Self { heap, tree }))
    }

    /// Writes the heap and the tree for these links, as the messages say it. The answer is where they are, or None if the
    /// heap has no room for them.
    pub fn create(out: &mut dyn Out, messages: &[&[u8]]) -> Result<Option<[u64; 2]>> {
        let bytes: u64 = messages.iter().map(|message| message.len() as u64).sum();
        if messages.iter().any(|message| message.len() > MOST) || bytes > start_of(WIDTH * ROWS) / 2 {
            return Ok(None);
        }
        let (address, root) = (out.aligned(256, 256), out.aligned(512, 512));
        let mut heap = Heap { address, root, blocks: vec![], free: 0, count: 0, is_grown: false };
        let mut records = vec![];
        for message in messages {
            let name = link::name(message)?;
            let hash = lookup3(name).to_le_bytes();
            records.push((lookup3(name), name, [&hash[..], &heap.add(out, message)?].concat()));
        }
        out.write_at(&heap.list(), root)?;
        out.write_at(&heap.head(), address)?;
        records.sort_unstable();
        let records = records.into_iter().flat_map(|(.., record)| record).collect();
        let (tree, mut form) = (out.aligned(64, 64), Form::new(KIND, RECORD, 0));
        let root = form.build(out, Rows::new(RECORD, records))?;
        out.write_at(&form.head(root), tree)?;
        Ok(Some([address, tree]))
    }

    /// How many links there are.
    pub fn count(&self) -> u64 {
        self.tree.root.map_or(0, |root| root.all)
    }

    /// Whether the heap has room for a link. If it needs another block, and links that are gone have left much room, it is
    /// better to make a new heap.
    pub fn has_room(&self, store: &Store, message: &[u8]) -> Result<bool> {
        if message.len() > MOST {
            return Ok(false);
        }
        if message.len() as u64 <= self.heap.free {
            return Ok(true);
        }
        let mut bytes = 0;
        self.tree.form.each(store, self.tree.root, &mut |record| bytes += len_of(record), &mut |_| ())?;
        let blocks = self.heap.blocks.len();
        Ok(blocks < WIDTH * ROWS && (blocks < WIDTH || bytes > start_of(blocks) / 4))
    }

    /// Adds a link, for which there has to be room.
    pub fn add(&mut self, hand: &mut Hand<'_>, message: &[u8]) -> Result<()> {
        let name = Name::new(link::name(message)?);
        let id = self.heap.add(hand, message)?;
        self.heap.save(hand)?;
        let mut record = [0; RECORD];
        record[..4].copy_from_slice(&name.hash.to_le_bytes());
        record[4..].copy_from_slice(&id);
        self.tree.insert(hand, &self.heap, &record, &name)?;
        self.tree.save(hand)
    }

    /// Takes a link out. False means that there is none with this name.
    pub fn remove(&mut self, hand: &mut Hand<'_>, name: &[u8]) -> Result<bool> {
        if !self.tree.remove(hand, &self.heap, &Name::new(name))? {
            return Ok(false);
        }
        self.tree.save(hand)?;
        self.heap.count = self.count();
        self.heap.save(hand)?;
        Ok(true)
    }

    /// Everything that belongs to it.
    pub fn places(&self, store: &Store) -> Result<Vec<(u64, u64)>> {
        let mut places = vec![(self.heap.address, 256), (self.heap.root, 512), (self.tree.address, 64)];
        places.extend(self.heap.blocks.iter().enumerate().map(|(block, &address)| (address, size_of(block))));
        self.tree.form.each(store, self.tree.root, &mut |_| (), &mut |node| places.push((node, NODE as u64)))?;
        Ok(places)
    }
}
