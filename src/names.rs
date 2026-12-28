//! Names of groups that have many links and no table, because they know in which order the links were made, or because some
//! links lead to other files. A heap has the links, and a B-tree finds them by name, as the HDF5 library does it. A change
//! writes new nodes for the tree, and ends with the few bytes that say where its root is.

use std::cmp::Ordering;

use crate::btree2::{Level, levels};
use crate::change::Hand;
use crate::cursor::lookup3;
use crate::error::{Result, argument, damaged};
use crate::link;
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

/// Bytes of a node of the tree, and of its head.
const NODE: usize = 2048;
const TREE_HEAD: usize = 38;
/// The kind of the tree. A record has the hash of a name, and where its link is in the heap.
const KIND: u8 = 5;
const RECORD: usize = 11;

type Record = [u8; RECORD];

fn number(bytes: &[u8]) -> u64 {
    bytes.first_chunk().map_or(0, |bytes| u64::from_le_bytes(*bytes))
}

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
    fn get(&self, store: &Store, record: &Record) -> Result<crate::store::Bytes> {
        let at = u64::from(u32::from_le_bytes([record[5], record[6], record[7], record[8]]));
        let len = len_of(record);
        let block = (0..self.blocks.len()).find(|&block| at < start_of(block + 1));
        match block.map(|block| (self.blocks[block], at - start_of(block), size_of(block))) {
            Some((address, at, size)) if record[4] == 0 && at + len <= size => store.bytes(address + at, len),
            _ => damaged("an object leaves its heap"),
        }
    }
}

fn len_of(record: &Record) -> u64 {
    u16::from_le_bytes([record[9], record[10]]).into()
}

/// A node, as the one above knows it.
#[derive(Clone, Copy)]
struct Child {
    address: u64,
    /// How many records it has, and how many there are with those below it.
    count: u64,
    all: u64,
}

struct Node {
    level: usize,
    records: Vec<Record>,
    /// One more than there are records, if it is not a leaf.
    children: Vec<Child>,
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
    levels: Vec<Level>,
    /// Nodes that others have taken the place of.
    left: Vec<u64>,
}

impl Tree {
    fn new(address: u64, depth: usize, root: Option<Child>) -> Self {
        Self { address, root, levels: levels(NODE, RECORD, 8, depth), left: vec![] }
    }

    fn read(store: &Store, address: u64) -> Result<Option<Self>> {
        let head = store.bytes(address, TREE_HEAD as u64)?;
        let short = |at: usize| u16::from_le_bytes([head[at], head[at + 1]]);
        let root = Child { address: number(&head[16..]), count: short(24).into(), all: number(&head[26..]) };
        let depth = usize::from(short(12));
        if depth > 8 {
            return Ok(None);
        }
        let tree = Self::new(address, depth, (root.address != NOWHERE).then_some(root));
        Ok((*tree.head() == *head).then_some(tree))
    }

    fn head(&self) -> Vec<u8> {
        let root = self.root.unwrap_or(Child { address: NOWHERE, count: 0, all: 0 });
        let head = Pen(b"BTHD\0".to_vec()).put(&[KIND]).u32(NODE as u32).u16(RECORD as u16);
        // When others split and join nodes, in percent.
        let head = head.u16(self.levels.len() as u16 - 1).put(&[100, 40]);
        head.u64(root.address).u16(root.count as u16).u64(root.all).check().0
    }

    fn node(&self, store: &Store, child: Child, level: usize) -> Result<Node> {
        let count = child.count as usize;
        let (own, below) = if level > 0 { (self.levels[0].own, self.levels[level - 1].all) } else { (0, 0) };
        let step = 8 + own + below;
        let pointers = if level > 0 { (count + 1) * step } else { 0 };
        if count > self.levels[level].most {
            return damaged("a B-tree has a node with too many records");
        }
        let signature = if level > 0 { b"BTIN" } else { b"BTLF" };
        let len = (6 + count * RECORD + pointers + 4) as u64;
        let bytes = store.checked(child.address, len, Some(signature))?;
        if bytes[1] != KIND {
            return damaged("a B-tree has a node of another tree");
        }
        let (records, pointers) = bytes[2..].split_at(count * RECORD);
        let uint = |bytes: &[u8]| bytes.iter().rev().fold(0, |all, &byte| all << 8 | u64::from(byte));
        let children = pointers.chunks_exact(step.max(1)).map(|pointer| {
            let count = uint(&pointer[8..8 + own]);
            let all = if below > 0 { uint(&pointer[8 + own..]) } else { count };
            Child { address: number(pointer), count, all }
        });
        Ok(Node { level, records: records.as_chunks().0.to_vec(), children: children.collect() })
    }

    /// Writes a node to a new place.
    fn put(&self, out: &mut dyn Out, node: &Node) -> Result<Child> {
        let signature = if node.level > 0 { b"BTIN" } else { b"BTLF" };
        let mut pen = Pen(signature.to_vec()).put(&[0, KIND]).put(node.records.as_flattened());
        for child in &node.children {
            let below = self.levels[node.level - 1].all;
            pen = pen.u64(child.address).put(&child.count.to_le_bytes()[..self.levels[0].own]);
            pen = pen.put(&child.all.to_le_bytes()[..below]);
        }
        let mut bytes = pen.check().0;
        bytes.resize(NODE, 0);
        let address = out.aligned(NODE as u64, 64);
        out.write_at(&bytes, address)?;
        let count = node.records.len() as u64;
        Ok(Child { address, count, all: count + node.children.iter().map(|child| child.all).sum::<u64>() })
    }

    /// Writes one node, or two if it has too many records. Then the one between them goes to the node above.
    fn put_all(&self, hand: &mut Hand<'_>, mut node: Node) -> Result<(Child, Option<(Record, Child)>)> {
        if node.records.len() <= self.levels[node.level].most {
            return Ok((self.put(hand, &node)?, None));
        }
        let middle = node.records.len() / 2;
        let records = node.records.split_off(middle + 1);
        let children = if node.level > 0 { node.children.split_off(middle + 1) } else { vec![] };
        let between = node.records.pop().expect("it has more than one");
        let other = Node { level: node.level, records, children };
        Ok((self.put(hand, &node)?, Some((between, self.put(hand, &other)?))))
    }

    /// Where a name is among the records of a node, or where it would be.
    fn search(&self, store: &Store, heap: &Heap, node: &Node, name: &Name<'_>) -> Result<(usize, bool)> {
        let (mut low, mut high) = (0, node.records.len());
        while low < high {
            let middle = (low + high) / 2;
            let record = &node.records[middle];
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

    fn insert(&mut self, hand: &mut Hand<'_>, heap: &Heap, record: Record, name: &Name<'_>) -> Result<()> {
        let level = self.levels.len() - 1;
        let Some(root) = self.root else {
            let leaf = Node { level: 0, records: vec![record], children: vec![] };
            self.root = Some(self.put(hand, &leaf)?);
            return Ok(());
        };
        let (one, more) = self.insert_below(hand, heap, root, level, record, name)?;
        self.root = Some(match more {
            None => one,
            Some((between, other)) => {
                self.levels = levels(NODE, RECORD, 8, level + 1);
                self.put(hand, &Node { level: level + 1, records: vec![between], children: vec![one, other] })?
            }
        });
        Ok(())
    }

    fn insert_below(
        &mut self,
        hand: &mut Hand<'_>,
        heap: &Heap,
        child: Child,
        level: usize,
        record: Record,
        name: &Name<'_>,
    ) -> Result<(Child, Option<(Record, Child)>)> {
        let mut node = self.node(hand.store, child, level)?;
        let (i, is_here) = self.search(hand.store, heap, &node, name)?;
        if is_here {
            return argument("there is a link with this name already");
        }
        self.left.push(child.address);
        if level == 0 {
            node.records.insert(i, record);
        } else {
            let (one, more) = self.insert_below(hand, heap, node.children[i], level - 1, record, name)?;
            node.children[i] = one;
            if let Some((between, other)) = more {
                node.records.insert(i, between);
                node.children.insert(i + 1, other);
            }
        }
        self.put_all(hand, node)
    }

    /// Takes a name out. False means that there is none.
    fn remove(&mut self, hand: &mut Hand<'_>, heap: &Heap, name: &Name<'_>) -> Result<bool> {
        let level = self.levels.len() - 1;
        let Some(root) = self.root else { return Ok(false) };
        let Some(node) = self.remove_below(hand, heap, root, level, name)? else { return Ok(false) };
        self.root = match (&node.records[..], &node.children[..]) {
            ([], []) => None,
            ([], [child]) => {
                self.levels = levels(NODE, RECORD, 8, level - 1);
                Some(*child)
            }
            _ => Some(self.put(hand, &node)?),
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
        let mut node = self.node(hand.store, child, level)?;
        let (i, is_here) = self.search(hand.store, heap, &node, name)?;
        if level == 0 {
            if !is_here {
                return Ok(None);
            }
            node.records.remove(i);
        } else if is_here {
            // The one before it takes its place.
            let (below, last) = self.remove_last(hand, node.children[i], level - 1)?;
            node.records[i] = last;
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

    fn remove_last(&mut self, hand: &mut Hand<'_>, child: Child, level: usize) -> Result<(Node, Record)> {
        let mut node = self.node(hand.store, child, level)?;
        self.left.push(child.address);
        if level > 0 {
            let i = node.records.len();
            let (below, last) = self.remove_last(hand, node.children[i], level - 1)?;
            self.put_below(hand, &mut node, i, below)?;
            return Ok((node, last));
        }
        let Some(last) = node.records.pop() else { return damaged("a B-tree has an empty node") };
        Ok((node, last))
    }

    /// Writes the child `i` of a node, together with the one beside it if it has few records left.
    fn put_below(&mut self, hand: &mut Hand<'_>, node: &mut Node, i: usize, below: Node) -> Result<()> {
        if below.records.len() > self.levels[below.level].most / 3 {
            node.children[i] = self.put(hand, &below)?;
            return Ok(());
        }
        let is_last = i == node.records.len();
        let left = if is_last { i.saturating_sub(1) } else { i };
        if node.records.is_empty() {
            return damaged("a B-tree has a node with a single child");
        }
        let known = node.children[if is_last { left } else { left + 1 }];
        let beside = self.node(hand.store, known, below.level)?;
        self.left.push(known.address);
        let (mut one, other) = if is_last { (beside, below) } else { (below, beside) };
        one.records.push(node.records.remove(left));
        one.records.extend(other.records);
        one.children.extend(other.children);
        node.children.remove(left + 1);
        let (child, more) = self.put_all(hand, one)?;
        node.children[left] = child;
        if let Some((between, child)) = more {
            node.records.insert(left, between);
            node.children.insert(left + 1, child);
        }
        Ok(())
    }

    /// Writes nodes for many records, which are in order.
    fn build(&self, out: &mut dyn Out, records: &[Record], level: usize) -> Result<Child> {
        if level == 0 {
            return self.put(out, &Node { level, records: records.to_vec(), children: vec![] });
        }
        // As few children as there can be, and all with about the same number of records.
        let most = self.levels[..level].iter().fold(0, |below, level| (level.most + 1) * below + level.most);
        let count = (records.len() + 1).div_ceil(most + 1).max(2);
        let all = records.len() - (count - 1);
        let mut node = Node { level, records: vec![], children: vec![] };
        let mut rest = records;
        for i in 0..count {
            let (here, others) = rest.split_at(all / count + usize::from(i < all % count));
            node.children.push(self.build(out, here, level - 1)?);
            rest = others;
            if let Some((between, others)) = rest.split_first() {
                node.records.push(*between);
                rest = others;
            }
        }
        self.put(out, &node)
    }

    /// Changes what the file says about it. This ends a change.
    fn save(&mut self, hand: &mut Hand<'_>) -> Result<()> {
        std::mem::take(&mut self.left).into_iter().for_each(|address| hand.leave(address, NODE as u64));
        hand.commit(&self.head(), self.address)
    }

    /// Calls `work` with all records, and `node` with the address of each node.
    fn each(&self, store: &Store, work: &mut dyn FnMut(&Record), node: &mut dyn FnMut(u64)) -> Result<()> {
        let mut rest: Vec<_> = self.root.map(|root| (root, self.levels.len() - 1)).into_iter().collect();
        while let Some((child, level)) = rest.pop() {
            node(child.address);
            let here = self.node(store, child, level)?;
            here.records.iter().for_each(&mut *work);
            rest.extend(here.children.into_iter().map(|child| (child, level - 1)));
        }
        Ok(())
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
        let records: Vec<Record> = records.iter().filter_map(|(.., record)| record.first_chunk().copied()).collect();
        let mut tree = Tree::new(out.aligned(64, 64), 0, None);
        let most = |tree: &Tree| tree.levels.iter().fold(0, |below, level| (level.most + 1) * below + level.most);
        while most(&tree) < records.len() {
            tree.levels = levels(NODE, RECORD, 8, tree.levels.len());
        }
        tree.root = Some(tree.build(out, &records, tree.levels.len() - 1)?);
        out.write_at(&tree.head(), tree.address)?;
        Ok(Some([address, tree.address]))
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
        self.tree.each(store, &mut |record| bytes += len_of(record), &mut |_| ())?;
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
        self.tree.insert(hand, &self.heap, record, &name)?;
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
        self.tree.each(store, &mut |_| (), &mut |node| places.push((node, NODE as u64)))?;
        Ok(places)
    }
}
