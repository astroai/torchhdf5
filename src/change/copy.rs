//! Copies of datasets and groups, in the same file or from another one. Chunks are copied as they are, without unpacking.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;

use super::Hand;
use super::data::{entries, load};
use super::header::{Draft, Line};
use super::index::Entry;
use crate::attribute::{self, Pieces};
use crate::cursor::text;
use crate::datatype::{Class, Datatype};
use crate::error::{Result, argument, damaged, unsupported};
use crate::file::{File, Group, Object};
use crate::filters::{Desk, Packed, Pipeline, Room};
use crate::heap::GlobalHeaps;
use crate::index;
use crate::layout::{Chunks, Layout};
use crate::link::{self, Target};
use crate::object::{Header, kind};
use crate::outside;
use crate::places::Grid;
use crate::space::Space;
use crate::store::Store;
use crate::virtuals;
use crate::write::dataset::unit;
use crate::write::elements::heap;
use crate::write::out::Out;
use crate::write::pen;
use crate::write::tree::Place;

/// So many bytes are copied at once.
const BAND: usize = 8 << 20;
/// Groups in groups go no deeper than this in any real file.
const MOST_LEVELS: usize = 512;
/// A new header has room for so many more bytes, which is enough for some attributes.
const SPARE: usize = 128;

/// What a copy has of the original.
#[derive(Clone, Copy, Debug, Default)]
pub struct Copying {
    /// Groups in the copied group are empty.
    pub is_shallow: bool,
    /// What a link to a path leads to is copied, and not the link.
    pub follows_paths: bool,
    /// The same for a link to another file.
    pub follows_files: bool,
    /// What a reference leads to is copied as well, and the references of the copy lead there. If it is not in what is
    /// copied, the copy of it gets the name that the HDF5 library gives it, in the first group of the file.
    pub follows_references: bool,
    pub has_no_attributes: bool,
}

impl Group {
    /// Copies an object, which can be in another file, and gives it this name. References to objects outside of the copy lead
    /// nowhere if it is in another file than the original, unless it follows them.
    pub fn copy(&self, source: &Object, name: &str, how: Copying) -> Result<()> {
        let (file, address) = match source {
            Object::Group(group) => (&group.file, group.address_now()?),
            Object::Dataset(dataset) if dataset.joined().is_some() => {
                return unsupported("datasets that are joined cannot be copied. A virtual dataset can have them");
            }
            Object::Dataset(dataset) => (&dataset.file, dataset.now()?.about.address),
            Object::Datatype(named) => (&named.file, named.attributes().address_now()?),
        };
        self.copy_from(file, address, name, how)
    }

    /// The same for anything with a path below a group.
    pub fn copy_path(&self, source: &Group, path: &str, name: &str, how: Copying) -> Result<()> {
        match source.place_of(path)? {
            Some((file, address)) => self.copy_from(&file, address, name, how),
            None => argument(format!("there is no {path}")),
        }
    }

    fn copy_from(&self, file: &Arc<File>, address: u64, name: &str, how: Copying) -> Result<()> {
        self.file.store.change_from(&file.store, |hand| {
            let way = self.way(name)?;
            let mut copier = Copier::new(file, std::ptr::eq(&raw const file.store, &raw const self.file.store), how);
            let new = copier.object(hand, address, 0)?;
            *copier.names.entry(new).or_default() += 1;
            let others = copier.finish(hand)?;
            hand.insert(&way, Target::Object(new))?;
            for other in others {
                hand.insert(&self.file.root().way(&format!("~obj_pointed_by_{other}"))?, Target::Object(other))?;
            }
            Ok(())
        })
    }
}

/// Copies objects of one file.
struct Copier<'a> {
    file: &'a Arc<File>,
    /// Whether the copies are in the same file.
    is_same: bool,
    how: Copying,
    /// The addresses of the copies.
    done: HashMap<u64, u64>,
    /// Groups that are being copied.
    open: HashSet<u64>,
    /// How many names there are for each copy.
    names: BTreeMap<u64, u32>,
    /// Links to groups in which they are themselves: the copy of the group with the link, its name, and the original.
    loops: Vec<(u64, String, u64)>,
    /// What has references, which can only be copied when it is known where everything is.
    late: Vec<(u64, Late)>,
    /// The copies of objects that only references lead to.
    others: Vec<u64>,
    heaps: GlobalHeaps,
}

enum Late {
    Attribute(u16, Pieces),
    /// The elements of the dataset at this address.
    Elements(u64),
}

/// Something in an element that leads to another place of the file.
enum Slot<'a> {
    List(&'a Datatype),
    Text,
    /// An object, or a part of a dataset, with so many bytes.
    Reference(u8, usize),
}

impl<'a> Copier<'a> {
    fn new(file: &'a Arc<File>, is_same: bool, how: Copying) -> Self {
        Self {
            file,
            is_same,
            how,
            done: HashMap::new(),
            open: HashSet::new(),
            names: BTreeMap::new(),
            loops: vec![],
            late: vec![],
            others: vec![],
            heaps: GlobalHeaps::default(),
        }
    }

    fn store(&self) -> &'a Store {
        &self.file.store
    }

    /// Whether references lead to the same places as before.
    fn keeps_references(&self) -> bool {
        self.is_same && !self.how.follows_references
    }

    /// Where a reference to an object leads in the copy, or 0 if it is not there.
    fn led_to(&mut self, hand: &mut Hand<'_>, address: u64) -> Result<u64> {
        if let Some(&new) = self.done.get(&address) {
            return Ok(new);
        }
        if address == 0 || !self.how.follows_references {
            return Ok(0);
        }
        let new = self.object(hand, address, 0)?;
        *self.names.entry(new).or_default() += 1;
        self.others.push(new);
        Ok(new)
    }

    /// Copies an object, and says where the copy is.
    fn object(&mut self, hand: &mut Hand<'_>, address: u64, level: usize) -> Result<u64> {
        if let Some(&new) = self.done.get(&address) {
            return Ok(new);
        }
        if level > MOST_LEVELS {
            return damaged("groups go too deep");
        }
        let store = self.store();
        if (store.sizes.offset, store.sizes.length) != (8, 8) {
            return unsupported("only files with addresses of 8 bytes can be copied");
        }
        let header = Header::read(store, address)?;
        let mut lines = vec![];
        for message in &header.messages {
            let is_known = matches!(
                message.kind,
                kind::DATASPACE
                    | kind::DATATYPE
                    | kind::OLD_FILL
                    | kind::FILL
                    | kind::FILTERS
                    | kind::COMMENT
                    | kind::OLD_TIME
                    | kind::TIME
            );
            if is_known {
                lines.push(Line { flags: message.flags & 1, ..Line::new(message.kind, message.body(store)?) });
            }
        }
        let mut late = self.attributes(hand, &header, &mut lines)?;
        let has = |kind| header.find(kind).is_some();
        let new = if has(kind::LAYOUT) {
            late.extend(self.dataset(hand, address, &header, &mut lines)?);
            hand.new_header(&lines, header.has_attribute_order, header.time(), SPARE)?
        } else if [kind::SYMBOL_TABLE, kind::LINK_INFO, kind::LINK, kind::GROUP_INFO].into_iter().any(has) {
            let links = if self.how.is_shallow && level > 0 { vec![] } else { link::links(store, &header)? };
            self.open.insert(address);
            let links = self.links(hand, address, links, level)?;
            self.open.remove(&address);
            let order = super::Order::of(&header);
            let mut complete = vec![];
            let mut loops = vec![];
            for (name, target) in links {
                match target {
                    Ok(target) => complete.push((name, target)),
                    Err(original) => loops.push((name, original)),
                }
            }
            let new = hand.new_group(&complete, order, std::mem::take(&mut lines))?;
            self.loops.extend(loops.into_iter().map(|(name, original)| (new, name, original)));
            new
        } else if has(kind::DATATYPE) {
            hand.new_header(&lines, header.has_attribute_order, header.time(), SPARE)?
        } else {
            return unsupported("this object is neither a group nor a dataset");
        };
        self.late.extend(late.into_iter().map(|late| (new, late)));
        self.done.insert(address, new);
        Ok(new)
    }

    /// Copies what the links of a group lead to. For a group that is not complete yet, there is the address of the original.
    fn links(
        &mut self,
        hand: &mut Hand<'_>,
        group: u64,
        links: Vec<link::Link>,
        level: usize,
    ) -> Result<Vec<(String, std::result::Result<Target, u64>)>> {
        let mut found = vec![];
        for link in links {
            let name = text(&link.name);
            let address = match &link.target {
                Target::Object(address) => Some(*address),
                Target::Path(path) if self.how.follows_paths => match self.behind(group, path)? {
                    Some((file, address)) if Arc::ptr_eq(&file, self.file) => Some(address),
                    _ => None,
                },
                Target::Other { .. } if self.how.follows_files => match self.behind(group, &name)? {
                    Some((file, address)) => {
                        // Each file has its own addresses.
                        let mut other = Copier::new(&file, false, self.how);
                        let new = other.object(hand, address, level + 1)?;
                        *other.names.entry(new).or_default() += 1;
                        self.others.extend(other.finish(hand)?);
                        found.push((name, Ok(Target::Object(new))));
                        continue;
                    }
                    None => None,
                },
                _ => None,
            };
            let target = match address {
                None => Ok(link.target),
                Some(address) if self.open.contains(&address) => Err(address),
                Some(address) => {
                    let new = self.object(hand, address, level + 1)?;
                    *self.names.entry(new).or_default() += 1;
                    Ok(Target::Object(new))
                }
            };
            found.push((name, target));
        }
        Ok(found)
    }

    /// Where a path below a group leads.
    fn behind(&self, group: u64, path: &str) -> Result<Option<(Arc<File>, u64)>> {
        match self.file.at(group)? {
            Object::Group(group) => group.place_of(path),
            _ => Ok(None),
        }
    }

    /// Adds the attributes of an object to its messages. Those with references have to wait.
    fn attributes(&mut self, hand: &mut Hand<'_>, header: &Header, lines: &mut Vec<Line>) -> Result<Vec<Late>> {
        let mut late = vec![];
        if self.how.has_no_attributes {
            return Ok(late);
        }
        let store = self.store();
        for (i, (order, message)) in attribute::messages(store, header)?.into_iter().enumerate() {
            let order = if header.has_attribute_order { order } else { i as u16 };
            let mut pieces = Pieces::of(store, &message)?;
            let datatype = Datatype::parse(&pieces.datatype)?;
            if !self.keeps_references() && has_references(&datatype) {
                late.push(Late::Attribute(order, pieces));
                continue;
            }
            self.bring(hand, &datatype, &mut pieces.data)?;
            lines.push(Line { order, ..Line::new(kind::ATTRIBUTE, pieces.message()?) });
        }
        Ok(late)
    }

    /// Copies the elements of a dataset, and adds the message about where they are.
    fn dataset(
        &mut self,
        hand: &mut Hand<'_>,
        address: u64,
        header: &Header,
        lines: &mut Vec<Line>,
    ) -> Result<Option<Late>> {
        let datatype = match lines.iter().find(|line| line.kind == kind::DATATYPE) {
            Some(line) => Datatype::parse(&line.data)?,
            None => return damaged("a dataset has no type"),
        };
        for line in lines.iter_mut().filter(|line| matches!(line.kind, kind::FILL | kind::OLD_FILL)) {
            if let Some(value) = fill_of(line).filter(|value| value.len() == datatype.size) {
                self.bring(hand, &datatype, value)?;
            }
        }
        if let Some(files) = header.find(kind::EXTERNAL_FILES) {
            if !self.is_same && has_slots(&datatype) || !self.keeps_references() && has_references(&datatype) {
                return unsupported(
                    "texts, lists and references in files without any format cannot be copied to another file",
                );
            }
            let parts = outside::parse(self.store(), files.data())?;
            lines.push(Line::new(kind::EXTERNAL_FILES, outside::write(hand, &parts)?));
            lines.push(Line::new(kind::LAYOUT, layout_of(header)?.to_vec()));
            return Ok(None);
        }
        if !self.keeps_references() && has_references(&datatype) {
            let empty = match self.layout(header, &datatype)?.1 {
                Layout::Compact(bytes) => pen::compact(&vec![0; bytes.len()]),
                Layout::Chunked(chunks) => hand.index_of(&self.grid(header, &chunks, &datatype), &[])?,
                _ => pen::flat(pen::NOWHERE, 0),
            };
            lines.push(Line::new(kind::LAYOUT, empty));
            return Ok(Some(Late::Elements(address)));
        }
        let layout = self.elements(hand, header, &datatype)?;
        lines.push(Line::new(kind::LAYOUT, layout));
        Ok(None)
    }

    fn layout(&self, header: &Header, datatype: &Datatype) -> Result<(Space, Layout)> {
        let store = self.store();
        let Some(space) = header.find(kind::DATASPACE) else { return damaged("a dataset has no shape") };
        let space = Space::parse(&space.body(store)?, store.sizes)?;
        let layout = Layout::parse(layout_of(header)?, store.sizes, &space, datatype.size as u64)?;
        space.check(datatype.size as u64)?;
        Ok((space, layout))
    }

    fn grid<'c>(&self, header: &Header, chunks: &'c Chunks, datatype: &Datatype) -> Grid<'c> {
        Grid { chunk: &chunks.shape, size: datatype.size, is_filtered: header.find(kind::FILTERS).is_some() }
    }

    /// Copies the elements of a dataset. The answer is the message about where they are.
    fn elements(&mut self, hand: &mut Hand<'_>, header: &Header, datatype: &Datatype) -> Result<Vec<u8>> {
        let store = self.store();
        let (space, layout) = self.layout(header, datatype)?;
        let bytes = space.count() * datatype.size as u64;
        match layout {
            Layout::Compact(mut elements) => {
                self.bring(hand, datatype, &mut elements)?;
                Ok(pen::compact(&elements))
            }
            Layout::Contiguous(None) => Ok(pen::flat(pen::NOWHERE, bytes)),
            Layout::Contiguous(Some(address)) => {
                store.position(address, bytes)?;
                let new = hand.aligned(bytes, unit(bytes));
                let band = (BAND / datatype.size).max(1) * datatype.size;
                let mut elements = vec![];
                for at in (0..bytes).step_by(band) {
                    elements.resize((bytes - at).min(band as u64) as usize, 0);
                    store.read_into(&mut elements, address + at)?;
                    self.bring(hand, datatype, &mut elements)?;
                    hand.write_at(&elements, new + at)?;
                }
                Ok(pen::flat(new, bytes))
            }
            Layout::Chunked(chunks) => {
                let new = self.chunks(hand, header, datatype, &space, &chunks)?;
                hand.index_of(&self.grid(header, &chunks, datatype), &new)
            }
            Layout::Virtual(None) => Ok(layout_of(header)?.to_vec()),
            Layout::Virtual(Some((address, index))) => {
                let mut mappings = self.heaps.object(store, address, index)?.to_vec();
                if !self.is_same {
                    mappings = virtuals::new::moved(&mappings, store.sizes, self.file.path(), hand.path())?;
                }
                let slot = heap(hand, std::iter::once((1, &mappings[..])))?;
                let mut layout = layout_of(header)?.to_vec();
                match layout.get_mut(2..14) {
                    Some(place) => place.copy_from_slice(&slot[4..]),
                    None => return damaged("a virtual dataset has no parts"),
                }
                Ok(layout)
            }
        }
    }

    /// Copies chunks as the file has them, unless their elements lead to other places.
    fn chunks(
        &mut self,
        hand: &mut Hand<'_>,
        header: &Header,
        datatype: &Datatype,
        space: &Space,
        chunks: &Chunks,
    ) -> Result<Vec<Entry>> {
        let store = self.store();
        let pipeline = match header.find(kind::FILTERS) {
            Some(filters) => Pipeline::parse(&filters.body(store)?)?,
            None => Pipeline::default(),
        };
        let bytes = chunks.shape.iter().try_fold(datatype.size, |bytes, &length| bytes.checked_mul(length as usize));
        let Some(bytes) = bytes.filter(|&bytes| u32::try_from(bytes).is_ok()) else {
            return damaged("a chunk has more than 4 GB");
        };
        let mut all = entries(store, chunks, bytes, &pipeline, &space.shape)?;
        if has_slots(datatype) {
            pipeline.check(0)?;
            let (mut room, mut desk, mut packed) = (Room::default(), Desk::default(), Packed::default());
            for (_, place) in &mut all {
                let known = index::Place { address: place.address, len: place.len.into(), mask: place.mask };
                let mut plain = load(store, &pipeline, bytes, &known, &mut room)?;
                self.bring(hand, datatype, &mut plain)?;
                pipeline.apply(&plain, false, &mut desk, &mut packed)?;
                let (address, len) = (hand.add_numbers(packed.bytes())?, packed.bytes().len() as u32);
                *place = Place { address, len, mask: packed.mask };
            }
            return Ok(all);
        }
        // Chunks that are next to each other stay so.
        let mut order: Vec<usize> = (0..all.len()).collect();
        order.sort_unstable_by_key(|&i| all[i].1.address);
        let mut rest = &order[..];
        let mut raw = vec![];
        while let Some(&first) = rest.first() {
            let start = all[first].1.address;
            let (mut end, mut count) = (start, 0);
            for &i in rest {
                let Place { address, len, .. } = all[i].1;
                if address != end || count > 0 && end - start + u64::from(len) > BAND as u64 {
                    break;
                }
                store.position(address, len.into())?;
                end += u64::from(len);
                count += 1;
            }
            raw.resize((end - start) as usize, 0);
            store.read_into(&mut raw, start)?;
            let new = hand.add_numbers(&raw)?;
            let (run, others) = rest.split_at(count.max(1));
            run.iter().for_each(|&i| all[i].1.address = all[i].1.address - start + new);
            rest = others;
        }
        Ok(all)
    }

    /// Copies what elements lead to, and makes them lead there.
    fn bring(&mut self, hand: &mut Hand<'_>, datatype: &Datatype, elements: &mut [u8]) -> Result<()> {
        let mut slots = vec![];
        find_slots(datatype, 0, &mut slots);
        if slots.is_empty() {
            return Ok(());
        }
        let store = self.store();
        let (mut places, mut lists) = (vec![], vec![]);
        for start in (0..elements.len()).step_by(datatype.size) {
            for (at, slot) in &slots {
                let place = start + at;
                let number = |at: usize| u32::from_le_bytes([0, 1, 2, 3].map(|i| elements[place + at + i]));
                let address = |at: usize| u64::from(number(at)) | u64::from(number(at + 4)) << 32;
                let base = match slot {
                    Slot::Reference(..) if self.keeps_references() => continue,
                    Slot::Reference(0, 8) => {
                        let new = self.led_to(hand, address(0))?;
                        elements[place..place + 8].copy_from_slice(&new.to_le_bytes());
                        continue;
                    }
                    // The heap has the address of the dataset, and which part of it that is.
                    Slot::Reference(1, 12) => {
                        let new = self.part_of_dataset(hand, address(0), number(8))?;
                        elements[place..place + 12].copy_from_slice(&new);
                        continue;
                    }
                    &Slot::Reference(_, size) => {
                        elements[place..place + size].fill(0);
                        continue;
                    }
                    Slot::List(base) => Some(*base),
                    Slot::Text => None,
                };
                let (count, address, index) = (number(0), address(4), number(12));
                let mut list = vec![];
                if count > 0 && address != 0 {
                    let known = self.heaps.object(store, address, index)?;
                    let size = base.map_or(1, |base| base.size);
                    match (count as usize).checked_mul(size).and_then(|bytes| known.get(..bytes)) {
                        Some(known) => list.extend_from_slice(known),
                        None => return damaged("a list in the heap is too short"),
                    }
                }
                if let Some(base) = base {
                    self.bring(hand, base, &mut list)?;
                }
                places.push(place);
                lists.push((count as usize, list));
            }
        }
        let new = heap(hand, lists.iter().map(|(count, list)| (*count, &list[..])))?;
        for (place, slot) in places.into_iter().zip(new.as_chunks::<16>().0) {
            elements[place..place + 16].copy_from_slice(slot);
        }
        Ok(())
    }

    /// Copies what a reference to a part of a dataset has in the heap, and gives back the reference to it.
    fn part_of_dataset(&mut self, hand: &mut Hand<'_>, address: u64, index: u32) -> Result<[u8; 12]> {
        let mut new = [0; 12];
        if address == 0 {
            return Ok(new);
        }
        let mut part = self.heaps.object(self.store(), address, index)?.to_vec();
        let Some(dataset) = part.first_chunk_mut::<8>() else { return damaged("a reference leads nowhere") };
        let to = self.led_to(hand, u64::from_le_bytes(*dataset))?;
        if to != 0 {
            *dataset = to.to_le_bytes();
            new.copy_from_slice(&heap(hand, std::iter::once((1, &part[..])))?[4..16]);
        }
        Ok(new)
    }

    /// Does what had to wait until everything was copied. The answer is what has no name yet.
    fn finish(mut self, hand: &mut Hand<'_>) -> Result<Vec<u64>> {
        // References can lead to more of both.
        while !self.loops.is_empty() || !self.late.is_empty() {
            self.finish_once(hand)?;
        }
        // Each object has one name from the beginning.
        for (object, names) in std::mem::take(&mut self.names) {
            if names > 1 {
                hand.count_names(object, names as i32 - 1)?;
            }
        }
        Ok(self.others)
    }

    fn finish_once(&mut self, hand: &mut Hand<'_>) -> Result<()> {
        for (group, name, target) in std::mem::take(&mut self.loops) {
            let Some(&new) = self.done.get(&target) else { return damaged("a group is missing") };
            *self.names.entry(new).or_default() += 1;
            hand.add_link(group, &name, &Target::Object(new))?;
        }
        for (object, late) in std::mem::take(&mut self.late) {
            let line = match late {
                Late::Attribute(order, mut pieces) => {
                    self.bring(hand, &Datatype::parse(&pieces.datatype)?, &mut pieces.data)?;
                    Line { order, ..Line::new(kind::ATTRIBUTE, pieces.message()?) }
                }
                Late::Elements(address) => {
                    let store = self.store();
                    let header = Header::read(store, address)?;
                    let Some(datatype) = header.find(kind::DATATYPE) else { return damaged("a dataset has no type") };
                    let datatype = Datatype::parse(&datatype.body(store)?)?;
                    Line::new(kind::LAYOUT, self.elements(hand, &header, &datatype)?)
                }
            };
            let mut draft = Draft::read(hand.store, object)?;
            if line.kind == kind::LAYOUT {
                draft.set(line.kind, line.data)
            } else {
                hand.list_attributes(&mut draft)?;
                draft.lines.push(line)
            }
            hand.put(draft)?;
        }
        Ok(())
    }
}

fn layout_of(header: &Header) -> Result<&[u8]> {
    header.find(kind::LAYOUT).map_or_else(|| damaged("a dataset has no layout"), |layout| Ok(layout.data()))
}

/// The value in a message about the elements that nobody has written.
fn fill_of(line: &mut Line) -> Option<&mut [u8]> {
    let start = match (line.kind, line.data.first()?) {
        (kind::OLD_FILL, _) => 0,
        (_, 3) if line.data.get(1)? & 0x20 != 0 => 2,
        (_, 1 | 2) if *line.data.get(3)? != 0 => 4,
        _ => return None,
    };
    let size = u32::from_le_bytes(*line.data.get(start..)?.first_chunk()?) as usize;
    line.data.get_mut(start + 4..)?.get_mut(..size)
}

/// Finds what leads to other places, and where in an element that is.
fn find_slots<'a>(datatype: &'a Datatype, at: usize, slots: &mut Vec<(usize, Slot<'a>)>) {
    match &datatype.class {
        Class::List(base) => slots.push((at, Slot::List(base))),
        Class::LongText => slots.push((at, Slot::Text)),
        Class::Reference(kind) => slots.push((at, Slot::Reference(*kind, datatype.size))),
        Class::Compound(members) => {
            members.iter().for_each(|member| find_slots(&member.datatype, at + member.at, slots));
        }
        Class::Array { base, shape } if has_slots(base) => {
            (0..shape.iter().product()).for_each(|i| find_slots(base, at + i * base.size, slots));
        }
        _ => {}
    }
}

fn has_slots(datatype: &Datatype) -> bool {
    match &datatype.class {
        Class::List(_) | Class::LongText | Class::Reference(_) => true,
        Class::Compound(members) => members.iter().any(|member| has_slots(&member.datatype)),
        Class::Array { base, .. } => has_slots(base),
        _ => false,
    }
}

fn has_references(datatype: &Datatype) -> bool {
    match &datatype.class {
        Class::Reference(_) => true,
        Class::Compound(members) => members.iter().any(|member| has_references(&member.datatype)),
        Class::Array { base, .. } | Class::List(base) => has_references(base),
        _ => false,
    }
}
