//! Object headers: the messages that say what a group or a dataset is.

use crate::cursor::{Cursor, Sizes};
use crate::error::{Result, damaged, unsupported};
use crate::hash::Set;
use crate::heap::FractalHeap;
use crate::store::{Bytes, Store};

/// The kinds of messages that this library reads.
pub mod kind {
    pub const DATASPACE: u16 = 0x01;
    pub const LINK_INFO: u16 = 0x02;
    pub const DATATYPE: u16 = 0x03;
    pub const OLD_FILL: u16 = 0x04;
    pub const FILL: u16 = 0x05;
    pub const LINK: u16 = 0x06;
    pub const EXTERNAL_FILES: u16 = 0x07;
    pub const LAYOUT: u16 = 0x08;
    pub const GROUP_INFO: u16 = 0x0a;
    pub const FILTERS: u16 = 0x0b;
    pub const ATTRIBUTE: u16 = 0x0c;
    pub const COMMENT: u16 = 0x0d;
    pub const OLD_TIME: u16 = 0x0e;
    pub const CONTINUATION: u16 = 0x10;
    pub const SYMBOL_TABLE: u16 = 0x11;
    pub const SHARED_TABLE: u16 = 0x0f;
    /// When it was changed last.
    pub const TIME: u16 = 0x12;
    /// How the parts of a file in several parts belong together.
    pub const PARTS: u16 = 0x14;
    pub const ATTRIBUTE_INFO: u16 = 0x15;
    /// How many names an object has, if that is not one.
    pub const REFERENCE_COUNT: u16 = 0x16;
    /// How the file uses its room, and where it has lists of what is free.
    pub const FREE_ROOM: u16 = 0x17;
    pub const CACHE_IMAGE: u16 = 0x18;
}

/// No real header comes close. A damaged one could name the same bytes again and again.
const MOST_BYTES: u64 = 64 << 20;

pub struct Message {
    pub kind: u16,
    /// When it was made, among the attributes of the object.
    pub order: u16,
    pub flags: u8,
    /// In which block of the header it is.
    pub part: usize,
    block: Bytes,
    start: usize,
    end: usize,
}

impl Message {
    pub fn data(&self) -> &[u8] {
        &self.block[self.start..self.end]
    }

    /// Where it begins in its block.
    pub fn start(&self) -> usize {
        self.start
    }

    pub fn is_shared(&self) -> bool {
        self.flags & 2 != 0
    }

    /// The message itself, also if the header only says where it is.
    pub fn body(&self, store: &Store) -> Result<Vec<u8>> {
        if self.is_shared() { shared(store, self.data(), self.kind) } else { Ok(self.data().to_vec()) }
    }
}

pub struct Header {
    pub messages: Vec<Message>,
    /// Whether the object knows in which order its attributes were made.
    pub has_attribute_order: bool,
    /// The bytes in front of the first message. An old header begins with a 1, and a new one with a signature.
    pub prefix: Vec<u8>,
    /// Where its blocks are, and how long they are. The first one of an old header begins behind the prefix.
    pub blocks: Vec<(u64, u64)>,
}

impl Header {
    pub fn read(store: &Store, address: u64) -> Result<Self> {
        let known = store.len().saturating_sub(address);
        let start = store.glimpse(address, known.min(16))?;
        let mut header = Header { messages: vec![], has_attribute_order: false, prefix: vec![], blocks: vec![] };
        if start.starts_with(b"OHDR") {
            header.read_new(store, address, known)?;
        } else {
            header.read_old(store, address)?;
        }
        Ok(header)
    }

    /// When the object has changed, in seconds since 1970, if the file says that.
    pub fn time(&self) -> Option<u32> {
        let seconds = |bytes: &[u8]| bytes.first_chunk().map(|bytes| u32::from_le_bytes(*bytes));
        if self.prefix[0] != 1 && self.prefix[5] & 0x20 != 0 {
            // Behind when it was read.
            return seconds(&self.prefix[10..]);
        }
        self.find(kind::TIME).and_then(|message| seconds(message.data().get(4..)?))
    }

    pub fn find(&self, kind: u16) -> Option<&Message> {
        self.messages.iter().find(|message| message.kind == kind)
    }

    pub fn all(&self, kind: u16) -> impl Iterator<Item = &Message> {
        self.messages.iter().filter(move |message| message.kind == kind)
    }

    /// Version 1, which has no signature and no checksum.
    fn read_old(&mut self, store: &Store, address: u64) -> Result<()> {
        let prefix = store.bytes(address, 16)?;
        let mut cursor = Cursor::new(&prefix);
        if cursor.u8()? != 1 {
            return damaged(format!("there is no object at {address}"));
        }
        // The number of messages, which some old programs have written wrong, and the number of links to this object.
        cursor.skip(7)?;
        let mut blocks = Blocks::new(address + 16, u64::from(cursor.u32()?));
        self.prefix = prefix.to_vec();
        while let Some((address, len)) = blocks.next(self, store)? {
            let block = store.bytes(address, len)?;
            let mut cursor = Cursor::new(&block);
            while cursor.left() >= 8 {
                let (kind, len, flags) = (cursor.u16()?, cursor.u16()?, cursor.u8()?);
                cursor.skip(3)?;
                self.add(kind, flags, 0, &block, &mut cursor, len.into())?;
            }
        }
        Ok(())
    }

    /// Version 2.
    fn read_new(&mut self, store: &Store, address: u64, known: u64) -> Result<()> {
        let prefix = store.glimpse(address, known.min(4 + 2 + 16 + 4 + 8))?;
        let mut cursor = Cursor::new(&prefix);
        cursor.skip(4)?;
        let version = cursor.u8()?;
        if version != 2 {
            return unsupported(format!("version {version} of object headers is not known yet"));
        }
        let flags = cursor.u8()?;
        self.has_attribute_order = flags & 4 != 0;
        cursor.skip(if flags & 0x20 != 0 { 16 } else { 0 })?;
        cursor.skip(if flags & 0x10 != 0 { 4 } else { 0 })?;
        let len = cursor.uint(1 << (flags & 3))?;
        let mut skipped = cursor.at() as u64;
        self.prefix = prefix[..cursor.at()].to_vec();
        let mut blocks = Blocks::new(address, len.saturating_add(skipped + 4));
        while let Some((address, len)) = blocks.next(self, store)? {
            let block = store.checked(address, len, None)?;
            let mut cursor = Cursor::new(&block);
            if skipped == 0 {
                cursor.signature(b"OCHK")?;
            }
            cursor.skip(std::mem::take(&mut skipped) as usize)?;
            let head = if flags & 4 != 0 { 6 } else { 4 };
            while cursor.left() >= head {
                let (kind, len, flags) = (cursor.u8()?, cursor.u16()?, cursor.u8()?);
                let order = if head == 6 { cursor.u16()? } else { 0 };
                self.add(kind.into(), flags, order, &block, &mut cursor, len.into())?;
            }
        }
        Ok(())
    }

    fn add(
        &mut self,
        kind: u16,
        flags: u8,
        order: u16,
        block: &Bytes,
        cursor: &mut Cursor<'_>,
        len: usize,
    ) -> Result<()> {
        let start = cursor.at();
        cursor.skip(len)?;
        if (kind == 9 || kind > 0x18) && flags & 0x80 != 0 {
            return unsupported(format!(
                "an object has a message of kind {kind}, which only newer programs understand"
            ));
        }
        let (part, block) = (self.blocks.len() - 1, block.clone());
        self.messages.push(Message { kind, order, flags, part, block, start, end: start + len });
        Ok(())
    }
}

/// The blocks of a header. Its messages say where the next ones are.
struct Blocks {
    first: Option<(u64, u64)>,
    seen: Set<u64>,
    looked_at: usize,
    bytes: u64,
}

impl Blocks {
    fn new(address: u64, len: u64) -> Self {
        Self { first: Some((address, len)), seen: Set::default(), looked_at: 0, bytes: 0 }
    }

    fn next(&mut self, header: &mut Header, store: &Store) -> Result<Option<(u64, u64)>> {
        let mut next = self.first.take();
        while next.is_none() && self.looked_at < header.messages.len() {
            let message = &header.messages[self.looked_at];
            self.looked_at += 1;
            if message.kind == kind::CONTINUATION {
                let mut cursor = Cursor::new(message.data());
                next = Some((cursor.place(store.sizes)?, cursor.length(store.sizes)?));
            }
        }
        if let Some((address, len)) = next {
            self.bytes = self.bytes.saturating_add(len);
            if !self.seen.insert(address) || self.bytes > MOST_BYTES {
                return damaged("an object header never ends");
            }
            header.blocks.push((address, len));
        }
        Ok(next)
    }
}

/// The object that has a message which several others share, or None if it is in the heap for that.
pub fn place_of_shared(store: &Store, data: &[u8]) -> Result<Option<u64>> {
    let mut cursor = Cursor::new(data);
    match (cursor.u8()?, cursor.u8()?) {
        (3, 1) => return Ok(None),
        (1, _) => cursor.skip(6 + store.sizes.length)?,
        (2 | 3, _) => {}
        (version, _) => return unsupported(format!("version {version} of shared messages is not known yet")),
    }
    cursor.place(store.sizes).map(Some)
}

/// A message that several objects share, and which lies somewhere else.
pub fn shared(store: &Store, data: &[u8], kind: u16) -> Result<Vec<u8>> {
    let Some(address) = place_of_shared(store, data)? else {
        return in_shared_heap(store, Cursor::new(&data[2..]).take(8)?, kind);
    };
    let header = Header::read(store, address)?;
    match header.find(kind) {
        Some(message) if !message.is_shared() => Ok(message.data().to_vec()),
        _ => damaged("a shared message is not where it should be"),
    }
}

/// The heaps with the messages that all objects of the file share.
pub fn in_shared_heap(store: &Store, id: &[u8], kind: u16) -> Result<Vec<u8>> {
    let Some(extension) = store.extension() else { return damaged("the table of shared messages is missing") };
    let header = Header::read(store, extension)?;
    let Some(message) = header.find(kind::SHARED_TABLE) else {
        return damaged("the table of shared messages is missing");
    };
    let mut cursor = Cursor::new(message.data());
    cursor.skip(1)?;
    let (address, count) = (cursor.place(store.sizes)?, cursor.u8()?);
    let Sizes { offset, .. } = store.sizes;
    let table = store.checked(address, 8 + u64::from(count) * (14 + 2 * offset as u64), Some(b"SMTB"))?;
    let mut cursor = Cursor::new(&table);
    for _ in 0..count {
        cursor.skip(2)?;
        let kinds = cursor.u16()?;
        cursor.skip(4 + 2 + 2 + 2 + offset)?;
        let heap = cursor.address(store.sizes)?;
        if kinds & 1 << kind != 0 {
            let Some(heap) = heap else { break };
            return FractalHeap::open(store, heap)?.get(id);
        }
    }
    damaged("a shared message is in no heap")
}
