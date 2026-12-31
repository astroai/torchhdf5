//! Object headers that get other messages. They never move, because links and references have their addresses.

use std::borrow::Cow;

use super::{Hand, room};
use crate::attribute;
use crate::error::{Result, argument, unsupported};
use crate::object::{Header, Message, kind, place_of_shared, shared};
use crate::space::Space;
use crate::store::Store;
use crate::write::heap::{self, Item};
use crate::write::pen::{self, Pen};

/// What stands for free room.
const NOTHING: u16 = 0;
/// The most bytes of a message.
const MOST: usize = u16::MAX as usize;
/// A step can change so many bytes.
const PAGE: usize = room::PAGE as usize;
/// A new block has at least so much room for later messages.
const SPARE: usize = 256;

#[derive(Clone, PartialEq, Eq)]
pub struct Line {
    pub kind: u16,
    pub flags: u8,
    pub order: u16,
    pub data: Vec<u8>,
    /// The block in which it is, or None if it is new.
    pub part: Option<usize>,
    /// The address of its data, if the file has them as a piece on their own.
    pub place: Option<u64>,
}

impl Line {
    pub fn new(kind: u16, data: Vec<u8>) -> Self {
        Self { kind, flags: 0, order: 0, data, part: None, place: None }
    }

    /// Where the type is that the message means, if that has a name of its own.
    pub fn named_type(&self, store: &Store) -> Option<u64> {
        match (self.kind, self.flags & 2 != 0) {
            (kind::DATATYPE, true) => place_of_shared(store, &self.data).ok()?,
            (kind::ATTRIBUTE, false) => attribute::named_type(store, &self.data),
            _ => None,
        }
    }
}

/// How the messages of a header are written.
#[derive(Clone, Copy)]
struct Form {
    is_new: bool,
    /// Bytes in front of each message.
    head: usize,
}

impl Form {
    fn of(header: &Header) -> Self {
        let is_new = header.prefix[0] != 1;
        Self { is_new, head: if header.has_attribute_order { 6 } else { 8 - 4 * usize::from(is_new) } }
    }

    fn size(self, line: &Line) -> usize {
        let len = line.data.len();
        self.head + if self.is_new { len } else { len.next_multiple_of(8) }
    }

    /// These messages in a block with so much room, and how many there are with those that stand for the rest of it. None if
    /// they are too long.
    fn pack(self, lines: &[&Line], room: usize) -> Option<(Vec<u8>, usize)> {
        let used: usize = lines.iter().map(|line| self.size(line)).sum();
        let mut rest = room.checked_sub(used)?;
        let mut pen = Pen(Vec::with_capacity(room));
        let mut count = lines.len();
        let put = |pen: Pen, line: &Line| {
            let size = self.size(line) - self.head;
            let mut pen = if self.is_new {
                let pen = pen.put(&[line.kind as u8]).u16(size as u16).put(&[line.flags]);
                if self.head == 6 { pen.u16(line.order) } else { pen }
            } else {
                pen.u16(line.kind).u16(size as u16).put(&[line.flags, 0, 0, 0])
            };
            let end = pen.0.len() + size;
            pen.0.extend_from_slice(&line.data);
            pen.0.resize(end, 0);
            pen
        };
        for line in lines {
            pen = put(pen, line);
        }
        while rest >= self.head {
            let len = (rest - self.head).min(if self.is_new { MOST } else { MOST & !7 });
            pen = put(pen, &Line::new(NOTHING, vec![0; len]));
            rest -= self.head + len;
            count += 1;
        }
        pen.0.resize(room, 0);
        Some((pen.0, count))
    }
}

impl Form {
    /// Bytes of the message about another block.
    fn link(self) -> usize {
        self.head + 16
    }
}

/// What the blocks of a header have.
struct Blocks {
    form: Form,
    /// How many bytes of messages there can be in each.
    room: Vec<usize>,
    /// Messages about other blocks, which stay where they are.
    chain: Vec<Line>,
}

impl Blocks {
    fn of(form: Form, draft: &Draft) -> Self {
        let Header { messages, prefix, blocks, .. } = &draft.header;
        let links = messages.iter().filter(|message| message.kind == kind::CONTINUATION);
        let link =
            |message: &Message| Line { part: Some(message.part), ..Line::new(message.kind, message.data().to_vec()) };
        let room = |(part, block): (usize, &(u64, u64))| {
            block.1 as usize
                - match (part, form.is_new) {
                    (_, false) => 0,
                    (0, true) => prefix.len() + 4,
                    (_, true) => 8,
                }
        };
        Self { form, room: blocks.iter().enumerate().map(room).collect(), chain: links.map(link).collect() }
    }

    /// The bytes of the messages that stay in a block.
    fn used(&self, draft: &Draft, part: usize) -> usize {
        let here = draft.lines.iter().chain(&self.chain).filter(|line| line.part == Some(part));
        here.map(|line| self.form.size(line)).sum()
    }

    /// The blocks in which something else was.
    fn changed(&self, draft: &Draft, old: &[Line]) -> Vec<usize> {
        let is_other = |&part: &usize| {
            let here = |line: &&Line| line.part == Some(part);
            !draft.lines.iter().filter(here).eq(old.iter().filter(here))
                || part == 0 && !self.form.is_new && draft.names != draft.old_names
        };
        (0..self.room.len()).filter(is_other).collect()
    }
}

/// The messages of a header that are about the object.
fn lines_of(header: &Header) -> Vec<Line> {
    let messages = header.messages.iter();
    let messages = messages.filter(|message| message.kind != NOTHING && message.kind != kind::CONTINUATION);
    let line = |message: &Message| Line {
        kind: message.kind,
        flags: message.flags,
        order: message.order,
        data: message.data().to_vec(),
        part: Some(message.part),
        place: None,
    };
    messages.map(line).collect()
}

/// A header whose messages somebody changes.
pub struct Draft {
    address: u64,
    /// How many names the object has.
    pub names: u32,
    pub lines: Vec<Line>,
    old_names: u32,
    /// Parts of the file that nobody needs after the change.
    pub left: Vec<(u64, u64)>,
    pub header: Header,
}

impl Draft {
    pub fn read(store: &Store, address: u64) -> Result<Self> {
        let header = Header::read(store, address)?;
        for message in &header.messages {
            // Such a message says that only a program that knows it may write to the file.
            if message.flags & 8 != 0 && (message.kind > 0x17 || message.kind == 9) {
                return unsupported(format!(
                    "an object has a message of kind {}, and only programs that know it may change the object",
                    message.kind
                ));
            }
        }
        let lines = lines_of(&header);
        let count = |bytes: &[u8]| bytes.first_chunk().map_or(1, |names| u32::from_le_bytes(*names));
        let names = if header.prefix[0] == 1 {
            count(&header.prefix[4..])
        } else {
            let line = lines.iter().find(|line| line.kind == kind::REFERENCE_COUNT);
            line.map_or(1, |line| count(line.data.get(1..).unwrap_or(&[])))
        };
        Ok(Self { address, names, old_names: names, lines, left: vec![], header })
    }

    pub fn find(&self, kind: u16) -> Option<&Line> {
        self.lines.iter().find(|line| line.kind == kind)
    }

    /// Whether it knows in which order its attributes were made.
    pub fn has_attribute_order(&self) -> bool {
        self.header.has_attribute_order
    }

    pub fn remove(&mut self, kind: u16) {
        self.lines.retain(|line| line.kind != kind);
    }

    /// Puts a message where another one of this kind is, or behind all others.
    pub fn set(&mut self, kind: u16, data: Vec<u8>) {
        match self.lines.iter_mut().find(|line| line.kind == kind) {
            Some(line) => (line.data, line.flags) = (data, line.flags & !2),
            None => self.lines.push(Line::new(kind, data)),
        }
    }

    /// A message, also if it is somewhere else.
    pub fn body(&self, store: &Store, line: &Line) -> Result<Vec<u8>> {
        if line.flags & 2 != 0 { shared(store, &line.data, line.kind) } else { Ok(line.data.clone()) }
    }

    /// Changes the shape of a dataset. The message keeps its form if it can.
    pub fn set_shape(&mut self, space: &Space) {
        if let Some(line) = self.lines.iter_mut().find(|line| line.kind == kind::DATASPACE && line.flags & 2 == 0) {
            let start = if line.data[0] == 1 { 8 } else { 4 };
            if let Some(shape) = line.data.get_mut(start..start + 8 * space.shape.len()) {
                shape
                    .as_chunks_mut()
                    .0
                    .iter_mut()
                    .zip(&space.shape)
                    .for_each(|(out, length)| *out = length.to_le_bytes());
                return;
            }
        }
        self.set(kind::DATASPACE, pen::space(Some(&space.shape), Some(&space.most)));
    }

    /// The places of all its blocks.
    pub fn blocks(&self) -> impl Iterator<Item = (u64, u64)> {
        let first = self.header.blocks[0];
        let first = (self.address, first.0 + first.1 - self.address);
        std::iter::once(first).chain(self.header.blocks[1..].iter().copied())
    }
}

impl Hand<'_> {
    /// Writes a header to a new place, with spare room for so many bytes of messages. With an order, it has numbers for the
    /// attributes. With a time, it says when the object was made.
    pub fn new_header(&mut self, lines: &[Line], has_order: bool, time: Option<u32>, spare: usize) -> Result<u64> {
        let form = Form { is_new: true, head: if has_order { 6 } else { 4 } };
        let lines = self.with_heap(lines, has_order)?;
        check(&lines)?;
        let lines: Vec<&Line> = lines.iter().collect();
        let room = lines.iter().map(|line| form.size(line)).sum::<usize>() + spare;
        let Some((messages, _)) = form.pack(&lines, room) else { return argument("a header has no room") };
        // The size has 4 bytes.
        let flags = 2 | u8::from(has_order) << 2 | u8::from(time.is_some()) << 5;
        let head = Pen(b"OHDR\x02".to_vec()).put(&[flags]);
        // When it was read, when its elements and when itself have changed, and when it was made.
        let head = time.into_iter().fold(head, |head, time| head.u32(time).u32(time).u32(time).u32(time));
        self.add_whole(&head.u32(room as u32).put(&messages).check().0)
    }

    /// Puts attributes into a heap if one of them is too long for a message.
    fn with_heap<'a>(&mut self, lines: &'a [Line], has_order: bool) -> Result<Cow<'a, [Line]>> {
        let is_attribute = |line: &Line| line.kind == kind::ATTRIBUTE;
        if !lines.iter().any(|line| is_attribute(line) && line.data.len() > MOST) {
            return Ok(lines.into());
        }
        let (mut attributes, mut others): (Vec<Line>, Vec<Line>) = lines.iter().cloned().partition(is_attribute);
        for line in attributes.iter_mut().filter(|line| line.flags & 2 != 0) {
            line.data = shared(self.store, &line.data, line.kind)?;
        }
        let items = attributes.iter().map(|line| Item { order: line.order, message: &line.data, place: line.place });
        let items: Vec<_> = items.collect();
        let at = others.iter().position(|line| line.kind == kind::ATTRIBUTE_INFO).unwrap_or(others.len());
        if at == others.len() {
            let next = items.iter().map(|item| item.order).max().map_or(0, |last| last.saturating_add(1));
            let info = if has_order { Pen(vec![0, 1]).u16(next).0 } else { vec![0, 0] };
            others.push(Line::new(kind::ATTRIBUTE_INFO, info));
        }
        let info = &mut others[at].data;
        // A second flag says that there is a tree for the order, too.
        let has_orders = info[1] & 2 != 0;
        info.truncate(if info[1] & 1 != 0 { 4 } else { 2 });
        info.extend(heap::attributes(self, &items, has_orders)?);
        Ok(others.into())
    }

    /// Writes a header that has changed, in a single step: only one of its blocks changes. If there is no room for that,
    /// some messages go to a new block before.
    pub fn put(&mut self, mut draft: Draft) -> Result<()> {
        if draft.header.prefix[0] != 1
            && let Cow::Owned(lines) = self.with_heap(&draft.lines, draft.header.has_attribute_order)?
        {
            let stay: Vec<u64> = draft.lines.iter().filter_map(|line| line.place).collect();
            draft.left.retain(|(address, _)| !stay.contains(address));
            draft.lines = lines;
        }
        let known = self.state.rooms.count_left();
        std::mem::take(&mut draft.left).into_iter().for_each(|(address, bytes)| self.leave(address, bytes));
        let done = self.put_lines(draft);
        if done.is_err() {
            self.state.rooms.keep_left(known);
        }
        done
    }

    /// Writes a header that has changed, if that is a single step and needs no room. Otherwise the answer is false.
    pub(super) fn put_here(&mut self, draft: &Draft) -> Result<bool> {
        let form = Form::of(&draft.header);
        let blocks = Blocks::of(form, draft);
        match blocks.changed(draft, &lines_of(&draft.header))[..] {
            [] => Ok(true),
            [part] => self.put_into(&blocks, draft, part, &[]),
            _ => Ok(false),
        }
    }

    fn put_lines(&mut self, mut draft: Draft) -> Result<()> {
        let is_new = draft.header.prefix[0] != 1;
        let form = Form::of(&draft.header);
        if is_new && draft.names != draft.old_names {
            draft.remove(kind::REFERENCE_COUNT);
            if draft.names != 1 {
                draft.set(kind::REFERENCE_COUNT, Pen(vec![0]).u32(draft.names).0);
            }
        }
        check(&draft.lines)?;
        let old = lines_of(&draft.header);
        if draft.lines == old && draft.names == draft.old_names {
            return Ok(());
        }
        let blocks = Blocks::of(form, &draft);
        let parts = match &blocks.changed(&draft, &old)[..] {
            [] => (0..blocks.room.len()).collect(),
            &[part] => vec![part],
            _ => vec![],
        };
        let new: Vec<&Line> = draft.lines.iter().filter(|line| line.part.is_none()).collect();
        let bytes: usize = new.iter().map(|line| form.size(line)).sum();
        for is_last_chance in [false, true] {
            for &part in &parts {
                // The last block keeps some room for the place of another one.
                let is_end = !blocks.chain.iter().any(|line| line.part == Some(part));
                let spare = if is_last_chance || new.is_empty() || !is_end { 0 } else { form.link() };
                if blocks.used(&draft, part) + bytes + spare <= blocks.room[part]
                    && self.put_into(&blocks, &draft, part, &new)?
                {
                    return Ok(());
                }
            }
            if !is_last_chance && !new.is_empty() && self.put_behind(&blocks, &draft, &parts, &new)? {
                return Ok(());
            }
        }
        self.put_apart(form, &draft)
    }

    /// Changes only one block, where these messages are new. If it takes more than a step, the answer is false.
    fn put_into(&mut self, blocks: &Blocks, draft: &Draft, part: usize, new: &[&Line]) -> Result<bool> {
        let (form, header) = (blocks.form, &draft.header);
        let here = draft.lines.iter().chain(&blocks.chain).filter(|line| line.part == Some(part));
        let here: Vec<&Line> = here.chain(new.iter().copied()).collect();
        let Some((messages, count)) = form.pack(&here, blocks.room[part]) else { return Ok(false) };
        let (mut bytes, mut address) = (Pen::default(), header.blocks[part].0);
        if form.is_new {
            bytes.0.extend_from_slice(if part == 0 { &header.prefix } else { b"OCHK" });
            bytes = bytes.put(&messages).check();
        } else {
            let others = header.messages.iter().filter(|message| message.part != part).count();
            let known = u16::from_le_bytes([header.prefix[2], header.prefix[3]]);
            let Ok(count) = u16::try_from(count + others) else { return Ok(false) };
            // A number that is too large is no problem for anybody, and one that is too small is.
            let count = count.max(known);
            if part == 0 {
                address = draft.address;
                bytes = old_prefix(header, count, draft.names, blocks.room[0]);
            } else if count > known {
                self.write_here(&count.to_le_bytes(), draft.address + 2)?;
            }
            bytes = bytes.put(&messages);
        }
        let is_one_step = self.is_one_step(&bytes.0, address)?;
        if is_one_step {
            self.commit(&bytes.0, address)?;
        }
        Ok(is_one_step)
    }

    /// Puts new messages into a new block, and its place into one of the others. If there is no room for that, or if it
    /// takes more than a step, the answer is false.
    fn put_behind(&mut self, blocks: &Blocks, draft: &Draft, parts: &[usize], new: &[&Line]) -> Result<bool> {
        let form = blocks.form;
        let Some(&part) = parts.iter().find(|&&part| {
            let whole = draft.header.blocks[part];
            blocks.used(draft, part) + form.link() <= blocks.room[part] && whole.1 <= self.rest_of_page(whole.0)
        }) else {
            return Ok(false);
        };
        let known = (0..blocks.room.len()).map(|part| blocks.used(draft, part)).sum();
        let link = self.new_block(form, new, None, known)?;
        self.put_into(blocks, draft, part, &[&link])
    }

    /// Writes messages to a new block, with the place of the `next` one. It gets some room for more, up to so many bytes
    /// if that does not need another page. The answer is its place as a message.
    fn new_block(&mut self, form: Form, lines: &[&Line], next: Option<&Line>, spare: usize) -> Result<Line> {
        let lines: Vec<&Line> = lines.iter().copied().chain(next).collect();
        let used: usize = lines.iter().map(|line| form.size(line)).sum();
        let most = (used + form.link()).max(PAGE - 8);
        let room = (used + spare.max(SPARE)).min(most).next_multiple_of(8);
        let Some((messages, _)) = form.pack(&lines, room) else { return argument("a header has no room") };
        let block = if form.is_new { Pen(b"OCHK".to_vec()).put(&messages).check().0 } else { messages };
        let address = self.add_whole(&block)?;
        Ok(Line::new(kind::CONTINUATION, Pen::default().u64(address).u64(block.len() as u64).0))
    }

    /// Puts as much as there is room for into the first block, and all others into new ones.
    fn put_apart(&mut self, form: Form, draft: &Draft) -> Result<()> {
        let header = &draft.header;
        let frame = if form.is_new { header.prefix.len() + 4 } else { 16 };
        let whole = (header.blocks[0].0 + header.blocks[0].1 - draft.address) as usize;
        let all: usize = draft.lines.iter().map(|line| form.size(line)).sum();
        let least = frame + form.link().min(all);
        if whole < least {
            return unsupported("the header of this object has no room to become longer");
        }
        // It ends where a page does, because a single step cannot change two of them. Only if another library put it less
        // than 60 bytes before that, there is no other way.
        let len = whole.min((self.rest_of_page(draft.address) as usize).max(least));
        let room = if len == whole { whole - frame } else { ((len - frame) & !7).max(least - frame) };
        let mut left = if all <= room { room } else { room - form.link() };
        let (mut first, mut rest, mut bytes) = (vec![], vec![], 0);
        for line in &draft.lines {
            let size = form.size(line);
            if let Some(now) = left.checked_sub(size) {
                left = now;
                first.push(line);
                continue;
            }
            if rest.is_empty() || bytes + size + form.link() > PAGE - 8 {
                rest.push(vec![]);
                bytes = 0;
            }
            bytes += size;
            rest.last_mut().expect("there is one now").push(line);
        }
        let mut next = None;
        for lines in rest.iter().rev() {
            next = Some(self.new_block(form, lines, next.as_ref(), bytes)?);
        }
        first.extend(&next);
        let Some((messages, count)) = form.pack(&first, room) else { return argument("a header has no room") };
        let block = if form.is_new {
            let mut prefix = header.prefix.clone();
            let width = 1 << (prefix[5] & 3);
            let at = prefix.len() - width;
            prefix[at..].copy_from_slice(&(room as u64).to_le_bytes()[..width]);
            Pen(prefix).put(&messages).check()
        } else {
            // Each new block also has a message for its free room, and perhaps one about the next block.
            let others = rest.iter().map(|lines| lines.len() + 2).sum::<usize>();
            let Ok(count) = u16::try_from(count + others) else {
                return unsupported("an old header has no place for more than 65535 messages");
            };
            old_prefix(header, count, draft.names, room).put(&messages)
        };
        header.blocks[1..].iter().for_each(|&(address, len)| self.leave(address, len));
        self.leave(draft.address + (frame + room) as u64, (whole - frame - room) as u64);
        self.commit(&block.0, draft.address)
    }
}

fn old_prefix(header: &Header, count: u16, names: u32, room: usize) -> Pen {
    Pen(header.prefix[..2].to_vec()).u16(count).u32(names).u32(room as u32).put(&header.prefix[12..16])
}

fn check(lines: &[Line]) -> Result<()> {
    if lines.iter().any(|line| line.kind == kind::ATTRIBUTE && line.data.len() > MOST) {
        return argument(
            "an object of the first version of the format has no place for attributes with more than 64 KB",
        );
    }
    if lines.iter().any(|line| line.data.len() > MOST) {
        return argument("a dataset or group cannot say so much about itself. A message has at most 64 KB");
    }
    Ok(())
}
