//! Groups that get and lose links.

use super::header::{Draft, Line};
use super::{Halves, Hand, Order};
use crate::btree2::{All, Tree};
use crate::cursor::Cursor;
use crate::error::{Result, argument, damaged, unsupported};
use crate::file::Group;
use crate::heap::{FractalHeap, LocalHeap};
use crate::link::{self, Target};
use crate::names::Names;
use crate::object::{Header, kind};
use crate::store::{Bytes, Store};
use crate::write::out::Out;
use crate::write::pen::{self, NOWHERE, Pen};
use crate::write::tree;

/// A group without an order becomes a table when it gets more links than this, because a table is quicker to search.
const LISTED: usize = 64;
/// What the free list of a heap has at its end.
const NO_MORE: u64 = 1;
/// Bytes of a link in a table.
const ENTRY: usize = 40;

/// A node of the tree of a table. Child `i` has the names behind key `i`, up to and with the next key. The keys are places in
/// the heap of the table.
struct Node {
    address: u64,
    level: u8,
    left: u64,
    right: u64,
    keys: Vec<u64>,
    children: Vec<u64>,
}

impl Node {
    fn read(store: &Store, address: u64, level: Option<u8>, half: usize) -> Result<Self> {
        let head = store.bytes(address, 24)?;
        let number = |bytes: &[u8]| bytes.first_chunk().map_or(0, |bytes| u64::from_le_bytes(*bytes));
        let count = usize::from(u16::from_le_bytes([head[6], head[7]]));
        if !head.starts_with(b"TREE\0") || level.is_some_and(|level| level != head[5]) || count > 2 * half {
            return damaged("a B-tree has a node of another tree");
        }
        if count == 0 && head[5] > 0 {
            return damaged("a B-tree has a node above nothing");
        }
        let node = store.bytes(address + 24, (16 * count + 8) as u64)?;
        Ok(Self {
            address,
            level: head[5],
            left: number(&head[8..]),
            right: number(&head[16..]),
            keys: node.chunks(16).map(number).collect(),
            children: node.as_chunks::<16>().0.iter().map(|pair| number(&pair[8..])).collect(),
        })
    }

    fn bytes(&self, half: usize) -> Vec<u8> {
        let pen =
            Pen(Vec::with_capacity(32 + 32 * half)).put(b"TREE\0").put(&[self.level]).u16(self.children.len() as u16);
        let mut pen = pen.u64(self.left).u64(self.right);
        for (&key, &child) in self.keys.iter().zip(&self.children) {
            pen = pen.u64(key).u64(child);
        }
        let mut bytes = pen.u64(self.keys[self.children.len()]).0;
        bytes.resize(32 + 32 * half, 0);
        bytes
    }

    /// The child in which a name is, if it is in one of them.
    fn child(&self, names: &LocalHeap<'_>, name: &[u8]) -> Result<usize> {
        let (mut low, mut high) = (0, self.children.len().saturating_sub(1));
        while low < high {
            let middle = (low + high) / 2;
            if *names.text(self.keys[middle + 1])? < *name { low = middle + 1 } else { high = middle }
        }
        Ok(low)
    }
}

/// A list of links at the bottom of a table.
fn read_list(store: &Store, address: u64, half: usize) -> Result<Vec<[u8; ENTRY]>> {
    let head = store.bytes(address, 8)?;
    let count = usize::from(u16::from_le_bytes([head[6], head[7]]));
    if !head.starts_with(b"SNOD\x01") || count > 2 * half {
        return damaged("a list of links has an impossible size");
    }
    Ok(store.bytes(address + 8, (count * ENTRY) as u64)?.as_chunks().0.to_vec())
}

fn list(entries: &[[u8; ENTRY]], half: usize) -> Vec<u8> {
    let len = 8 + 2 * half * ENTRY;
    let pen = Pen(Vec::with_capacity(len)).put(b"SNOD\x01\0").u16(entries.len() as u16);
    let mut bytes = pen.put(entries.as_flattened()).0;
    bytes.resize(len, 0);
    bytes
}

fn name_of(names: &LocalHeap<'_>, entry: &[u8; ENTRY]) -> Result<Bytes> {
    names.text(entry.first_chunk().map_or(0, |at| u64::from_le_bytes(*at)))
}

/// A group whose links are in a table: the addresses of the group, of the tree and of the heap with the names.
#[derive(Clone, Copy)]
struct Table {
    group: u64,
    tree: u64,
    heap: u64,
}

impl Table {
    fn of(group: u64, line: &Line) -> Result<Self> {
        match line.data.as_chunks().0 {
            [tree, heap, ..] => Ok(Self { group, tree: u64::from_le_bytes(*tree), heap: u64::from_le_bytes(*heap) }),
            _ => damaged("a group has no table"),
        }
    }
}

/// Where a link leads, for its message.
fn target(target: &Target) -> Result<pen::Target<'_>> {
    Ok(match target {
        Target::Object(address) => pen::Target::Object(*address),
        Target::Path(path) => pen::Target::Path(path),
        Target::Other { file, path } => pen::Target::Other(file, path),
        Target::Unknown(kind) => return unsupported(format!("a link of the unknown kind {kind}")),
    })
}

/// Whether the message about the links of a group says that they have numbers.
fn has_order(info: &[u8]) -> bool {
    info.len() >= 10 && info[1] & 1 != 0
}

/// The number for another link of a group, if its links have some. The next one gets another number.
fn next_order(draft: &mut Draft) -> Option<u64> {
    let info = draft.lines.iter_mut().find(|line| line.kind == kind::LINK_INFO)?;
    let next = if has_order(&info.data) { info.data[2..].first_chunk_mut()? } else { return None };
    let number = u64::from_le_bytes(*next);
    *next = (number + 1).to_le_bytes();
    Some(number)
}

impl Hand<'_> {
    /// Makes a group that nobody refers to.
    /// `others` are more messages for it.
    pub fn new_group(&mut self, links: &[(String, Target)], order: Order, others: Vec<Line>) -> Result<u64> {
        let is_ordered = order.links;
        if !is_ordered
            && links.len() > LISTED
            && let Some(table) = self.new_table(links)?
        {
            let lines: Vec<_> = [Line::new(kind::SYMBOL_TABLE, table)].into_iter().chain(others).collect();
            return self.new_header(&lines, order.attributes, None, 160);
        }
        let info = Pen(vec![0, u8::from(is_ordered)]);
        let info = if is_ordered { info.u64(links.len() as u64) } else { info }.all(&[NOWHERE; 2]).0;
        let mut lines = vec![Line::new(kind::LINK_INFO, info), Line::new(kind::GROUP_INFO, vec![0, 0])];
        for (number, (name, to)) in (0..).zip(links) {
            lines.push(Line::new(kind::LINK, pen::link(name, &target(to)?, is_ordered.then_some(number))));
        }
        if links.len() > LISTED {
            self.make_names(&mut lines)?;
        }
        lines.extend(others);
        self.new_header(&lines, order.attributes, None, 160)
    }

    /// What a group knows about the order of its links and of its attributes.
    pub fn order_of(&self, group: u64) -> Result<Order> {
        Ok(Order::of(&Header::read(self.store, group)?))
    }

    /// Adds a link to a group that has none with this name.
    pub fn add_link(&mut self, group: u64, name: &str, to: &Target) -> Result<()> {
        let mut draft = Draft::read(self.store, group)?;
        if let Some(line) = draft.find(kind::SYMBOL_TABLE) {
            let table = Table::of(group, line)?;
            if !matches!(to, Target::Other { .. } | Target::Unknown(_)) {
                return self.add_to_table(table, name, to);
            }
            self.list_table(group, &mut draft)?;
        } else if let Some(mut names) = self.names_of(&draft)? {
            let order = next_order(&mut draft);
            let message = pen::link(name, &target(to)?, order);
            if names.has_room(self.store, &message)? {
                // If the program ends between these two, no link has the number, which is fine.
                if order.is_some() {
                    self.put(draft)?;
                }
                return names.add(self, &message);
            }
            draft = Draft::read(self.store, group)?;
        }
        self.list_heap(&mut draft)?;
        let order = next_order(&mut draft);
        draft.lines.push(Line::new(kind::LINK, pen::link(name, &target(to)?, order)));
        self.put_list(draft)
    }

    /// Takes a link out of a group. `target` is where it leads, if you know it. The answer is where it has led, or None if
    /// there is no such link.
    pub fn remove_link(&mut self, group: &Group, name: &str, target: Option<Target>) -> Result<Option<Target>> {
        let mut draft = Draft::read(self.store, group.address)?;
        if let Some(line) = draft.find(kind::SYMBOL_TABLE) {
            return self.remove_from_table(Table::of(group.address, line)?, name);
        }
        let target = if target.is_some() { target } else { group.target(name)? };
        if target.is_none() {
            return Ok(None);
        }
        if let Some(mut names) = self.names_of(&draft)?.filter(|names| names.count() > LISTED as u64 / 2) {
            let is_there = names.remove(self, name.as_bytes())?;
            return Ok(target.filter(|_| is_there));
        }
        self.list_heap(&mut draft)?;
        let mut kept = vec![];
        for line in std::mem::take(&mut draft.lines) {
            if line.kind != kind::LINK || link::name(&line.data)? != name.as_bytes() {
                kept.push(line);
            }
        }
        draft.lines = kept;
        self.put_list(draft)?;
        Ok(target)
    }

    /// The heap and the tree of a group, if it has them and we can change them.
    fn names_of(&self, draft: &Draft) -> Result<Option<Names>> {
        draft.find(kind::LINK_INFO).map_or(Ok(None), |info| Names::open(self.store, &info.data))
    }

    /// Writes a group whose links are messages. If there are many, they become a table, or go to a heap.
    fn put_list(&mut self, mut draft: Draft) -> Result<()> {
        if draft.lines.iter().filter(|line| line.kind == kind::LINK).count() > LISTED {
            if !draft.find(kind::LINK_INFO).is_some_and(|info| has_order(&info.data)) {
                self.make_table(&mut draft)?;
            }
            self.make_names(&mut draft.lines)?;
        }
        self.put(draft)
    }

    /// Puts links that are messages into a heap, unless one of them is too long.
    fn make_names(&mut self, lines: &mut Vec<Line>) -> Result<()> {
        let links = lines.iter().filter(|line| line.kind == kind::LINK).map(|line| &line.data[..]);
        let links: Vec<_> = links.collect();
        if links.is_empty() {
            return Ok(());
        }
        let Some(places) = Names::create(self, &links)? else { return Ok(()) };
        lines.retain(|line| line.kind != kind::LINK);
        if let Some(info) = lines.iter_mut().find(|line| line.kind == kind::LINK_INFO) {
            // It has no second tree for the order. The links know their numbers.
            let next = if has_order(&info.data) { info.data[2..10].to_vec() } else { vec![] };
            info.data = Pen(vec![0, u8::from(!next.is_empty())]).put(&next).all(&places).0;
        }
        Ok(())
    }

    /// Makes messages of the links of a table.
    fn list_table(&mut self, group: u64, draft: &mut Draft) -> Result<()> {
        let links = link::links(self.store, &Header::read(self.store, group)?)?;
        draft.remove(kind::SYMBOL_TABLE);
        draft.set(kind::LINK_INFO, Pen(vec![0, 0]).all(&[NOWHERE; 2]).0);
        draft.set(kind::GROUP_INFO, vec![0, 0]);
        for link in links {
            let Ok(name) = String::from_utf8(link.name) else { return unsupported("a link whose name is no text") };
            draft.lines.push(Line::new(kind::LINK, pen::link(&name, &target(&link.target)?, None)));
        }
        self.forget_table(group)
    }

    /// Old superblocks have the table of the root, too.
    fn forget_table(&mut self, group: u64) -> Result<()> {
        let at = match self.state.front.version {
            0 => 56 + 16,
            1 => 60 + 16,
            _ => return Ok(()),
        };
        if self.store.root().0 == group { self.write_here(&[0; 4], at) } else { Ok(()) }
    }

    /// Makes messages of links that are in a heap.
    fn list_heap(&mut self, draft: &mut Draft) -> Result<()> {
        let has = |kind| draft.find(kind).is_some();
        if !has(kind::LINK_INFO) {
            if has(kind::LAYOUT) || has(kind::DATATYPE) || !has(kind::LINK) && !has(kind::GROUP_INFO) {
                return argument("only groups have links");
            }
            draft.set(kind::LINK_INFO, Pen(vec![0, 0]).all(&[NOWHERE; 2]).0);
            return Ok(());
        }
        let Some(info) = draft.lines.iter_mut().find(|line| line.kind == kind::LINK_INFO) else { return Ok(()) };
        let start = if has_order(&info.data) { 10 } else { 2 };
        let Some((pair, _)) = info.data.get_mut(start..).and_then(|rest| rest.split_first_chunk_mut::<16>()) else {
            return damaged("a group has no list of links");
        };
        let number = |at: usize| pair[at..].first_chunk().map_or(NOWHERE, |bytes| u64::from_le_bytes(*bytes));
        let (heap, names) = (number(0), number(8));
        if heap == NOWHERE || names == NOWHERE {
            return Ok(());
        }
        let store = self.store;
        // What another program has written stays in the file as bytes that nobody uses.
        let own = Names::open(store, &info.data)?.map(|names| names.places(store)).transpose()?;
        draft.left.extend(own.into_iter().flatten());
        info.data[start..].fill(0xff);
        let heap = FractalHeap::open(store, heap)?;
        Tree::open(store, names)?.search(&mut All(|record: &[u8]| {
            draft.lines.push(Line::new(kind::LINK, heap.get(link::heap_id(record)?)?));
            Ok(())
        }))
    }

    /// Makes a table of messages, if a table has a place for all of them.
    fn make_table(&mut self, draft: &mut Draft) -> Result<()> {
        let mut links = vec![];
        for line in draft.lines.iter().filter(|line| line.kind == kind::LINK) {
            let link = link::parse(self.store, &line.data)?;
            let Ok(name) = String::from_utf8(link.name) else { return Ok(()) };
            links.push((name, link.target));
        }
        if let Some(table) = self.new_table(&links)? {
            [kind::LINK, kind::LINK_INFO, kind::GROUP_INFO].into_iter().for_each(|kind| draft.remove(kind));
            draft.set(kind::SYMBOL_TABLE, table);
        }
        Ok(())
    }

    /// The message about a new table with these links, or None if a table has no place for one of them.
    fn new_table(&mut self, links: &[(String, Target)]) -> Result<Option<Vec<u8>>> {
        if (self.state.halves.list, self.state.halves.group) != tree::HALVES {
            return Ok(None);
        }
        let link = |(name, target): &(String, Target)| match target {
            Target::Object(address) => Some((name.clone(), Ok(*address))),
            Target::Path(path) => Some((name.clone(), Err(path.clone()))),
            Target::Other { .. } | Target::Unknown(_) => None,
        };
        match links.iter().map(link).collect() {
            Some(links) => tree::links(self, links).map(Some),
            None => Ok(None),
        }
    }

    /// Says where the tree and the heap of a table are now.
    fn move_table(&mut self, table: Table) -> Result<()> {
        let mut draft = Draft::read(self.store, table.group)?;
        draft.set(kind::SYMBOL_TABLE, Pen::default().all(&[table.tree, table.heap]).0);
        self.forget_table(table.group)?;
        self.put(draft)
    }

    /// Writes a part of a table that has changed, in a single step: where it was, or at a new place if it would be on two
    /// pages there. `link` is where its address is. The root has none, and the group knows it. The answer is its place.
    fn put_part(&mut self, table: Table, bytes: &[u8], address: u64, link: Option<u64>) -> Result<u64> {
        if self.is_one_step(bytes, address)? {
            self.commit(bytes, address)?;
            return Ok(address);
        }
        let new = self.add_whole(bytes)?;
        self.leave(address, bytes.len() as u64);
        match link {
            Some(link) => self.commit(&new.to_le_bytes(), link)?,
            None => self.move_table(Table { tree: new, ..table })?,
        }
        Ok(new)
    }

    fn put_node(&mut self, table: Table, node: &Node, link: Option<u64>) -> Result<()> {
        let new = self.put_part(table, &node.bytes(self.state.halves.group), node.address, link)?;
        if new != node.address {
            for link in [(node.left, 16), (node.right, 8)].iter().filter(|link| link.0 != NOWHERE) {
                self.write_here(&new.to_le_bytes(), link.0 + link.1)?;
            }
        }
        Ok(())
    }

    /// Puts a name into the heap of a table, and says where.
    fn add_name(&mut self, table: &mut Table, name: &[u8]) -> Result<u64> {
        let heap = table.heap;
        let head = self.store.bytes(heap, 32)?;
        let number = |bytes: &[u8]| bytes.first_chunk().map_or(0, |bytes| u64::from_le_bytes(*bytes));
        let (size, first, start) = (number(&head[8..]), number(&head[16..]), number(&head[24..]));
        let bytes = Pen(name.to_vec()).put(&[0]).pad().0;
        let need = bytes.len() as u64;
        // Free pieces say where the next one is, and how long they are.
        let (mut before, mut at) = (None, first);
        for _ in 0..=size / 16 {
            if at == NO_MORE {
                break;
            }
            let is_inside = |len: u64| at.checked_add(len).is_some_and(|end| end <= size);
            if !is_inside(16) {
                return damaged("the heap of a group has an impossible free piece");
            }
            let piece = self.store.bytes(start + at, 16)?;
            let (next, len) = (number(&piece), number(&piece[8..]));
            if !is_inside(len) {
                return damaged("the heap of a group has an impossible free piece");
            }
            if len >= need {
                // The name takes the end of the piece. From this write on, nobody takes these bytes for free ones.
                if len - need < 16 {
                    self.write_here(&next.to_le_bytes(), before.map_or(heap + 16, |before| start + before))?;
                } else {
                    self.write_here(&(len - need).to_le_bytes(), start + at + 8)?;
                    at += len - need;
                }
                self.write_here(&bytes, start + at)?;
                return Ok(at);
            }
            (before, at) = (Some(at), next);
        }
        if at != NO_MORE {
            return damaged("the heap of a group has a free piece that comes twice");
        }
        let long = (2 * size).max(size + need + 16).next_multiple_of(8);
        let free = size + need;
        let mut all = Pen(self.store.bytes(start, size)?.to_vec()).put(&bytes).u64(NO_MORE).u64(long - free).0;
        all.resize(long as usize, 0);
        let first = match before {
            Some(before) => {
                all[before as usize..][..8].copy_from_slice(&free.to_le_bytes());
                first
            }
            None => free,
        };
        let new = self.add_whole(&all)?;
        self.leave(start, size);
        let head = Pen(head[..8].to_vec()).all(&[long, first, new]).0;
        if self.is_one_step(&head, heap)? {
            self.commit(&head, heap)?;
        } else {
            table.heap = self.add_whole(&head)?;
            self.leave(heap, head.len() as u64);
            self.move_table(*table)?;
        }
        Ok(size)
    }

    fn add_to_table(&mut self, mut table: Table, name: &str, to: &Target) -> Result<()> {
        let Halves { list: list_half, group: half, .. } = self.state.halves;
        let names = LocalHeap::open(self.store, table.heap)?;
        let mut path: Vec<(Node, usize)> = vec![];
        let (mut address, mut level) = (table.tree, None);
        let place = loop {
            let node = Node::read(self.store, address, level, half)?;
            if node.children.is_empty() {
                if level.is_some() {
                    return damaged("a B-tree has an empty node");
                }
                path.push((node, 0));
                break None;
            }
            let i = node.child(&names, name.as_bytes())?;
            let (child, here) = (node.children[i], node.level);
            path.push((node, i));
            if here == 0 {
                break Some(child);
            }
            (address, level) = (child, Some(here - 1));
        };
        let at = self.add_name(&mut table, name.as_bytes())?;
        let mut entry = [0; ENTRY];
        entry[..8].copy_from_slice(&at.to_le_bytes());
        match to {
            Target::Object(address) => entry[8..16].copy_from_slice(&address.to_le_bytes()),
            Target::Path(path) => {
                let Ok(at) = u32::try_from(self.add_name(&mut table, path.as_bytes())?) else {
                    return unsupported("a group with so many names cannot get another link");
                };
                entry[8..16].copy_from_slice(&NOWHERE.to_le_bytes());
                entry[16] = 2;
                entry[24..28].copy_from_slice(&at.to_le_bytes());
            }
            _ => return argument("a table has no place for such a link"),
        }
        // The heap may be somewhere else now, and what was in its old place is free.
        let names = LocalHeap::open(self.store, table.heap)?;
        let Some(place) = place else {
            let list = self.add_whole(&list(&[entry], list_half))?;
            let root = Node { keys: vec![0, at], children: vec![list], ..path.remove(0).0 };
            return self.put_node(table, &root, None);
        };
        // Where the address of the next child on the way to the list is.
        let link = |path: &[(Node, usize)]| path.last().map(|(node, i)| node.address + 32 + 16 * *i as u64);
        // A name behind all others has to be in the range of the last child.
        for (node, i) in &mut path {
            let last = node.children.len();
            if *i + 1 == last && *names.text(node.keys[last])? < *name.as_bytes() {
                node.keys[last] = at;
                self.write_here(&at.to_le_bytes(), node.address + 24 + 16 * last as u64)?;
            }
        }
        let mut entries = read_list(self.store, place, list_half)?;
        let mut i = 0;
        for entry in &entries {
            i += usize::from(*name_of(&names, entry)? < *name.as_bytes());
        }
        let is_last = i == entries.len();
        entries.insert(i, entry);
        if entries.len() <= 2 * list_half {
            return self.put_part(table, &list(&entries, list_half), place, link(&path)).map(|_| ());
        }
        // Names often come in order. Then the lists stay full.
        let (one, other) = entries.split_at(if is_last { i } else { entries.len() / 2 });
        let mut key = one.last().and_then(|entry| entry.first_chunk()).map_or(0, |at| u64::from_le_bytes(*at));
        let mut pair = [self.add_whole(&list(one, list_half))?, self.add_whole(&list(other, list_half))?];
        let mut old = vec![(place, 8 + 2 * list_half * ENTRY)];
        // Neighbours that have to know about new nodes: where, and what.
        let mut neighbours = vec![];
        while let Some((mut node, i)) = path.pop() {
            let is_last = i + 1 == node.children.len();
            node.children.splice(i..=i, pair);
            node.keys.insert(i + 1, key);
            if node.children.len() <= 2 * half {
                old.iter().for_each(|&(address, len)| self.leave(address, len as u64));
                self.put_node(table, &node, link(&path))?;
                break;
            }
            let middle = if is_last { node.children.len() - 1 } else { node.children.len() / 2 };
            let len = 32 + 32 * half as u64;
            let addresses = [self.aligned(len, 8), self.aligned(len, 8)];
            let part = |address, left, right, keys: &[u64], children: &[u64]| {
                let (keys, children) = (keys.to_vec(), children.to_vec());
                Node { address, level: node.level, left, right, keys, children }
            };
            let is_root = path.is_empty();
            let (left, right) = if is_root { (NOWHERE, NOWHERE) } else { (node.left, node.right) };
            let one = part(addresses[0], left, addresses[1], &node.keys[..=middle], &node.children[..middle]);
            let other = part(addresses[1], addresses[0], right, &node.keys[middle..], &node.children[middle..]);
            for node in [&one, &other] {
                self.write_at(&node.bytes(half), node.address)?;
            }
            key = node.keys[middle];
            if is_root {
                let keys = vec![node.keys[0], key, node.keys[node.children.len()]];
                let root = Node { level: node.level + 1, keys, children: addresses.to_vec(), ..node };
                old.iter().for_each(|&(address, len)| self.leave(address, len as u64));
                self.put_node(table, &root, None)?;
                break;
            }
            if left != NOWHERE {
                neighbours.push((left + 16, addresses[0]));
            }
            if right != NOWHERE {
                neighbours.push((right + 8, addresses[1]));
            }
            old.push((node.address, len as usize));
            pair = addresses;
        }
        neighbours.into_iter().try_for_each(|(at, address)| self.write_here(&address.to_le_bytes(), at))
    }

    fn remove_from_table(&mut self, table: Table, name: &str) -> Result<Option<Target>> {
        let Halves { list: list_half, group: half, .. } = self.state.halves;
        let names = LocalHeap::open(self.store, table.heap)?;
        let (mut address, mut level, mut link) = (table.tree, None, None);
        loop {
            let mut node = Node::read(self.store, address, level, half)?;
            if node.children.is_empty() {
                return Ok(None);
            }
            let i = node.child(&names, name.as_bytes())?;
            let child = node.children[i];
            let own = node.address + 32 + 16 * i as u64;
            if node.level > 0 {
                (address, level, link) = (child, Some(node.level - 1), Some(own));
                continue;
            }
            let mut kept = read_list(self.store, child, list_half)?;
            let mut at = None;
            for (i, entry) in kept.iter().enumerate() {
                if *name_of(&names, entry)? == *name.as_bytes() {
                    at = Some(i);
                    break;
                }
            }
            let Some(at) = at else { return Ok(None) };
            let target = link::target_of(&names, &mut Cursor::new(&kept.remove(at)[8..]), self.store.sizes)?;
            if kept.is_empty() && node.children.len() > 1 {
                // The next child has the names of this one now, or nobody has them.
                node.children.remove(i);
                node.keys.remove(i + 1);
                self.leave(child, (8 + 2 * list_half * ENTRY) as u64);
                self.put_node(table, &node, link)?;
            } else {
                self.put_part(table, &list(&kept, list_half), child, Some(own))?;
            }
            return Ok(Some(target));
        }
    }
}
