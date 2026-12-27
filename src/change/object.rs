//! What a program can do to a file, its groups, datasets and attributes.

use std::path::Path;
use std::sync::{Arc, Weak};

use bolide_base::lock::Lock;

use super::data::Elements;
use super::header::{Draft, Line};
use super::{Changes, Hand, Live};
use crate::attribute;
use crate::columns::Column;
use crate::dataset::Dataset;
use crate::datatype::Datatype;
use crate::error::{Error, Result, argument, damaged};
use crate::file::{Attributes, File, Group, NamedType, Object, Options};
use crate::link::{self, Target};
use crate::object::{Header, kind};
use crate::request::{Axis, Request};
use crate::store::{Place, Store};
use crate::write::dataset::New;
use crate::write::elements::{self, Data};
use crate::write::out::Out;
use crate::write::pack::Packing;
use crate::write::pen::{self, NOWHERE, Pen};
use crate::write::sink::Sink;
use crate::write::{Type, check, check_axes, names, shape_of};

/// A new header has room for so many more bytes, which is enough for some attributes.
const SPARE: usize = 128;

/// In which order a new object lists what it has: as things were made, or else by name.
#[derive(Clone, Copy, Debug)]
pub struct Order {
    /// The names in a group.
    pub links: bool,
    pub attributes: bool,
}

impl Default for Order {
    fn default() -> Self {
        Self { links: false, attributes: true }
    }
}

impl Order {
    /// That of an object which is there.
    pub(super) fn of(header: &Header) -> Self {
        let info = header.find(kind::LINK_INFO);
        let links = info.is_some_and(|info| info.data().get(1).is_some_and(|flags| flags & 1 != 0));
        Self { links, attributes: header.has_attribute_order }
    }
}

/// What a new file is like.
#[derive(Clone, Copy, Debug, Default)]
pub struct NewFile {
    /// Whether a file with the same name goes away.
    pub replace: bool,
    /// The order of what is in its first group.
    pub order: Order,
    /// It has so many bytes in front of it, with which everybody can do what they want.
    pub user_block: u64,
}

/// The files that this process changes.
static OPEN: Lock<Vec<Weak<File>>> = Lock::new(vec![]);

impl File {
    /// Makes an empty file, and opens it to change it.
    pub fn create(
        path: impl AsRef<Path>,
        new: &NewFile,
        options: Options,
        threads: Option<usize>,
    ) -> Result<Arc<File>> {
        let path = path.as_ref();
        let &NewFile { replace, order, user_block } = new;
        if user_block != 0 && (user_block < 512 || !user_block.is_power_of_two()) {
            return argument("the bytes in front of a file are 512 or more, and a power of 2");
        }
        if replace && path.is_file() {
            // Nobody may be changing it.
            super::open(path)?;
        }
        let mut sink = Sink::create(path, replace)?;
        let bytes = [vec![0; user_block as usize], empty(order, user_block)].concat();
        let at = sink.aligned(bytes.len() as u64, 1);
        sink.write_at(&bytes, at)?;
        sink.finish()?;
        Self::open_to_change(path, options, threads)
    }

    /// Opens a file that is there, to read and to change it. No other program can do so meanwhile. `threads` is how many
    /// of them pack chunks, and all processors if there is no number.
    pub fn open_to_change(path: impl AsRef<Path>, options: Options, threads: Option<usize>) -> Result<Arc<File>> {
        let path = path.as_ref();
        let disk = super::open(path)?;
        let place = Place::Near(Arc::new(Live(disk.clone())));
        let change = |store: &mut Store| {
            let changes = Changes::open(store, disk.clone(), path.to_path_buf(), threads)?;
            store.allow_changes(changes, disk);
            Ok(())
        };
        let options = Options { while_written: false, ..options };
        let file = File::with(place, Some(path.to_path_buf()), options, change);
        let file = file.map_err(|error| error.at(path.display()))?;
        let mut open = OPEN.lock();
        open.retain(|file| file.strong_count() > 0);
        open.push(Arc::downgrade(&file));
        Ok(file)
    }

    /// Writes what is in memory to all files that this process changes, before it ends or gets a child.
    pub fn flush_all() -> Result<()> {
        let open: Vec<_> = OPEN.lock().iter().filter_map(Weak::upgrade).collect();
        let done: Vec<Result<()>> = open.iter().filter(|file| !file.is_closed()).map(|file| file.flush()).collect();
        done.into_iter().collect()
    }

    /// Whether it is open to be changed, or was until it was closed.
    pub fn can_change(&self) -> bool {
        self.store.can_change()
    }

    /// Only a file that could be changed can be closed.
    pub fn is_closed(&self) -> bool {
        self.can_change() && self.store.change_all(|changes| Ok(changes.is_closed())).unwrap_or(false)
    }

    /// Writes what is in memory to the file.
    pub fn flush(&self) -> Result<()> {
        if self.store.can_change() { self.store.change(|hand| hand.flush()) } else { Ok(()) }
    }

    /// Puts lists into its heap. Each is some bytes, for elements of so many of them. The answer has 16 bytes for each list,
    /// which are what an element has that leads there.
    pub fn put_lists(&self, lists: &[&[u8]], size: usize) -> Result<Vec<u8>> {
        if size == 0 || lists.iter().any(|list| !list.len().is_multiple_of(size)) {
            return argument("the bytes of a list are no whole number of elements");
        }
        self.store.change(|hand| elements::heap(hand, lists.iter().map(|list| (list.len() / size, *list))))
    }

    /// Writes what is in memory to the file, and lets other programs change it. After that, this one cannot.
    pub fn close(&self) -> Result<()> {
        if self.store.can_change() { self.store.change_all(|changes| changes.close(&self.store)) } else { Ok(()) }
    }
}

impl Drop for File {
    fn drop(&mut self) {
        if let Err(error) = self.close() {
            let path = self.path().unwrap_or(Path::new("a file")).display();
            eprintln!("torchhdf5: {path} does not have everything that was written: {error}");
        }
    }
}

/// Where a new object goes: a group that is there, the names of groups that are not, and its own name.
pub(super) struct Way<'a> {
    group: u64,
    missing: Vec<&'a str>,
    name: &'a str,
}

impl Group {
    /// Looks for the place of a new object. It is an error if there is something.
    pub(super) fn way<'a>(&self, path: &'a str) -> Result<Way<'a>> {
        let mut all: Vec<&str> = names(path).filter(|name| *name != ".").collect();
        let Some(name) = all.pop() else { return argument(format!("{path:?} is no name for a dataset or a group")) };
        all.iter().chain([&name]).try_for_each(|name| check(name).map(|_| ()))?;
        let mut here = if path.starts_with('/') { self.file.root() } else { self.clone() };
        here.address = here.address_now()?;
        for (i, part) in all.iter().enumerate() {
            match here.get(part)? {
                Some(Object::Group(group)) if Arc::ptr_eq(&group.file, &self.file) => here = group,
                Some(Object::Group(_)) => {
                    return argument(format!("{part} is in another file, which has to be opened"));
                }
                Some(_) => return argument(format!("{path} goes through {part}, which is no group")),
                None if here.target(part)?.is_some() => {
                    return argument(format!("{path} goes through {part}, which leads nowhere"));
                }
                None => return Ok(Way { group: here.address, missing: all[i..].to_vec(), name }),
            }
        }
        if here.target(name)?.is_some() {
            return argument(format!("there is something at {path:?} already"));
        }
        Ok(Way { group: here.address, missing: vec![], name })
    }

    /// Makes a group, and those that it is in.
    pub fn make_group(&self, path: &str, order: Order) -> Result<Group> {
        self.file.store.change(|hand| {
            let way = self.way(path)?;
            let address = hand.new_group(&[], order, vec![])?;
            hand.insert(&way, Target::Object(address))
        })?;
        match self.get(path)? {
            Some(Object::Group(group)) => Ok(group),
            _ => damaged("a new group is not there"),
        }
    }

    /// Makes a dataset with these elements, or without any if there are none.
    pub fn make_dataset(
        &self,
        path: &str,
        data: Option<Data<'_>>,
        shape: &[usize],
        packing: &Packing,
    ) -> Result<Dataset> {
        self.file.store.change(|hand| {
            let way = self.way(path)?;
            check_axes(shape.len())?;
            let shape = match &data {
                Some(data) => shape_of(data, shape)?,
                None => Some(shape.iter().map(|&length| length as u64).collect()),
            };
            let kind = match (&packing.kind, &data) {
                (Some(kind), _) => kind.clone(),
                (None, Some(data)) => data.kind(packing.most.is_some())?,
                (None, None) => return argument("a dataset without elements needs a type"),
            };
            let threads = hand.state.threads;
            let new = New::store(hand, &kind, shape, data.as_ref(), packing, threads)?;
            let lines = new.messages(hand, threads)?.into_iter().map(|(kind, data)| Line::new(kind, data));
            let address = hand.new_header(&lines.collect::<Vec<_>>(), !packing.forgets_order, SPARE)?;
            hand.insert(&way, Target::Object(address))
        })?;
        match self.get(path)? {
            Some(Object::Dataset(dataset)) => Ok(dataset),
            _ => damaged("a new dataset is not there"),
        }
    }

    /// Gives a name to a type.
    pub fn make_type(&self, path: &str, kind: &Type, order: Order) -> Result<NamedType> {
        let message = kind.message();
        Datatype::parse(&message)?;
        self.file.store.change(|hand| {
            let way = self.way(path)?;
            let address = hand.new_header(&[Line::new(kind::DATATYPE, message)], order.attributes, SPARE)?;
            hand.insert(&way, Target::Object(address))
        })?;
        match self.get(path)? {
            Some(Object::Datatype(named)) => Ok(named),
            _ => damaged("a new type is not there"),
        }
    }

    /// Takes the name of an object away, and leaves the object where it is. It can get another name later.
    pub fn forget_name(&self, path: &str) -> Result<Object> {
        let address = self.file.store.change(|hand| {
            let (group, name, target) = self.end(path)?;
            let Target::Object(address) = target else { return argument(format!("{path} is a link to another path")) };
            hand.remove_link(group.address, name)?;
            hand.count_names(address, -1)?;
            Ok(address)
        })?;
        self.file.at(address)
    }

    /// Makes a name that leads to an object, to a path, or to a path in another file.
    pub fn make_link(&self, path: &str, target: &Target) -> Result<()> {
        self.file.store.change(|hand| {
            let way = self.way(path)?;
            if let Target::Object(address) = target {
                hand.count_names(*address, 1)?;
            }
            hand.insert(&way, target.clone())
        })
    }

    /// The group in which a path ends, and the last name.
    fn end<'a>(&self, path: &'a str) -> Result<(Group, &'a str, Target)> {
        let missing = || Error::Argument(format!("there is no {path}"));
        let end = path.trim_end_matches('/');
        let name = name_at(end);
        let group = match &end[..end.len() - name.len()] {
            "" => Some(Object::Group(self.clone())),
            group => self.get(group)?,
        };
        let Some(Object::Group(mut group)) = group else { return Err(missing()) };
        group.address = group.address_now()?;
        let target = group.target(name)?.ok_or_else(missing)?;
        if !Arc::ptr_eq(&group.file, &self.file) {
            return argument(format!("{path} is in another file, which has to be opened"));
        }
        Ok((group, name, target))
    }

    /// Removes a name, and the object if it has no other one. The next datasets can have its room.
    pub fn remove(&self, path: &str) -> Result<()> {
        self.file.store.change(|hand| {
            let (group, name, target) = self.end(path)?;
            hand.remove_link(group.address, name)?;
            if let Target::Object(address) = target { hand.lose_name(address) } else { Ok(()) }
        })
    }

    /// Gives something another name, which can be in another group.
    pub fn rename(&self, old: &str, new: &str) -> Result<()> {
        self.file.store.change(|hand| {
            let (group, name, target) = self.end(old)?;
            if self.end(new).is_ok_and(|(other, new, _)| other.address == group.address && new == name) {
                return Ok(());
            }
            let way = self.way(new)?;
            // Until the old name is gone, the object has two of them.
            if let Target::Object(address) = target {
                hand.count_names(address, 1)?;
            }
            hand.insert(&way, target.clone())?;
            hand.remove_link(group.address, name)?;
            if let Target::Object(address) = target { hand.count_names(address, -1) } else { Ok(()) }
        })
    }
}

/// The last name of a path.
fn name_at(path: &str) -> &str {
    path.trim_end_matches('/').rsplit('/').next().unwrap_or(path)
}

impl Dataset {
    /// Writes elements to a selection. Element `i` of `data` is where the request has it in the output. With the name of a
    /// part of the elements, only that part changes.
    pub fn write(&self, request: &Request, data: &Data<'_>, part: Option<&str>) -> Result<()> {
        self.file.store.change(|hand| {
            let now = self.now()?;
            let Datatype { size, .. } = now.about.datatype;
            let (at, datatype) = match part {
                None => (0, &now.about.datatype),
                Some(name) => match now.about.datatype.part(name) {
                    Some(part) => part,
                    None => return argument(format!("the elements have no part {name:?}")),
                },
            };
            let bytes = elements::encode(data, datatype, data.count(Column::each(datatype)?)?, hand)?;
            hand.write_elements(&now.about, &Elements { request, bytes: &bytes, part: at..at + datatype.size, size })
        })
    }

    /// Adds rows at its end.
    pub fn append(&self, data: &Data<'_>, shape: &[usize]) -> Result<()> {
        self.file.store.change(|hand| {
            let now = self.now()?;
            let Datatype { size, .. } = now.about.datatype;
            let Some(rows) = shape_of(data, shape)?.filter(|rows| !rows.is_empty()) else {
                return argument("what is appended needs an axis along which it can grow");
            };
            let mut whole = now.about.shape().to_vec();
            if whole.get(1..) != Some(&rows[1..]) {
                return argument(format!("rows with the shape {:?} do not fit a dataset with {whole:?}", &rows[1..]));
            }
            let count = rows.iter().product::<u64>() as usize;
            let bytes = elements::encode(data, &now.about.datatype, count, hand)?;
            let Some(length) = whole[0].checked_add(rows[0]) else { return argument("this is too long") };
            let start = std::mem::replace(&mut whole[0], length);
            hand.resize(&now.about, &whole)?;
            let axis = |(i, &count): (usize, &u64)| Axis::Range {
                start: if i == 0 { start } else { 0 },
                step: 1,
                count: count as usize,
            };
            let request = &Request::new(rows.iter().enumerate().map(axis).collect());
            hand.write_elements(&self.now()?.about, &Elements { request, bytes: &bytes, part: 0..size, size })
        })
    }

    /// Gives it another shape. New elements have the fill value.
    pub fn resize(&self, shape: &[u64]) -> Result<()> {
        self.file.store.change(|hand| hand.resize(&self.now()?.about, shape))
    }
}

impl Attributes {
    /// Gives a value to an attribute, which is new or takes the place of an old one.
    pub fn set(&self, name: &str, data: &Data<'_>, shape: &[usize], kind: Option<&Type>) -> Result<()> {
        self.file.store.change(|hand| self.set_now(hand, name, data, shape, kind))
    }

    pub(super) fn set_now(
        &self,
        hand: &mut Hand<'_>,
        name: &str,
        data: &Data<'_>,
        shape: &[usize],
        kind: Option<&Type>,
    ) -> Result<()> {
        let message = crate::write::dataset::attribute(hand, name, data, shape, kind)?;
        let mut draft = self.draft(hand)?;
        let at = position(hand.store, &draft, name)?;
        hand.list_attributes(&mut draft)?;
        let at = if at.is_none() { position(hand.store, &draft, name)? } else { at };
        match at {
            Some(at) => (draft.lines[at].data, draft.lines[at].flags) = (message, 0),
            None => {
                let order = draft.next_attribute()?;
                draft.lines.push(Line { order, ..Line::new(kind::ATTRIBUTE, message) });
            }
        }
        hand.put(draft)
    }

    pub fn remove(&self, name: &str) -> Result<()> {
        self.file.store.change(|hand| self.remove_now(hand, name))
    }

    pub(super) fn remove_now(&self, hand: &mut Hand<'_>, name: &str) -> Result<()> {
        let mut draft = self.draft(hand)?;
        hand.list_attributes(&mut draft)?;
        let Some(at) = position(hand.store, &draft, name)? else {
            return argument(format!("there is no attribute {name}"));
        };
        draft.lines.remove(at);
        hand.put(draft)
    }

    fn draft(&self, hand: &Hand<'_>) -> Result<Draft> {
        Draft::read(hand.store, self.address_now()?)
    }
}

/// Which message is about this attribute.
fn position(store: &Store, draft: &Draft, name: &str) -> Result<Option<usize>> {
    for (i, line) in draft.lines.iter().enumerate() {
        if line.kind == kind::ATTRIBUTE && attribute::name_of(&draft.body(store, line)?)? == name.as_bytes() {
            return Ok(Some(i));
        }
    }
    Ok(None)
}

impl Draft {
    /// The number of the next attribute, if the object counts them.
    fn next_attribute(&mut self) -> Result<u16> {
        if !self.has_attribute_order() {
            return Ok(0);
        }
        let orders = self.lines.iter().filter(|line| line.kind == kind::ATTRIBUTE).map(|line| line.order);
        let mut next = orders.max().map_or(Some(0), |last| last.checked_add(1));
        match self.lines.iter_mut().find(|line| line.kind == kind::ATTRIBUTE_INFO) {
            Some(info) if info.data.get(1).is_some_and(|flags| flags & 1 != 0) => {
                let known = u16::from_le_bytes([info.data[2], info.data[3]]);
                next = next.map(|next| next.max(known));
                let after = next.and_then(|next| next.checked_add(1));
                info.data[2..4].copy_from_slice(&after.unwrap_or(u16::MAX).to_le_bytes());
            }
            Some(_) => {}
            None => {
                let after = next.map_or(1, |next| next.saturating_add(1));
                let info = Pen(vec![0, 1]).u16(after).all(&[NOWHERE; 2]).0;
                self.lines.push(Line::new(kind::ATTRIBUTE_INFO, info));
            }
        }
        next.ok_or_else(|| Error::Argument("this object had 65535 attributes, and cannot get another one".into()))
    }
}

impl Hand<'_> {
    /// Makes the groups that are missing, and then a link to the first of them. They have the same order as the group in
    /// which they are.
    pub(super) fn insert(&mut self, way: &Way<'_>, mut target: Target) -> Result<()> {
        let mut name = way.name;
        let order = if way.missing.is_empty() { Order::default() } else { self.order_of(way.group)? };
        for group in way.missing.iter().rev() {
            target = Target::Object(self.new_group(&[(name.into(), target)], order, vec![])?);
            name = group;
        }
        self.add_link(way.group, name, &target)
    }

    /// Says that an object has one name more or less.
    pub fn count_names(&mut self, object: u64, change: i32) -> Result<()> {
        let mut draft = Draft::read(self.store, object)?;
        draft.names = draft.names.saturating_add_signed(change);
        self.put(draft)
    }

    /// Says that an object has one name less. If it was the last one, others can have its room.
    fn lose_name(&mut self, object: u64) -> Result<()> {
        let mut draft = Draft::read(self.store, object)?;
        if draft.names > 1 {
            draft.names -= 1;
            return self.put(draft);
        }
        // What cannot be read just stays where it is.
        if draft.find(kind::LAYOUT).is_some() {
            _ = self.leave_dataset(&draft, object);
        } else if draft.find(kind::DATATYPE).is_none() {
            let links = Header::read(self.store, object).and_then(|header| link::links(self.store, &header));
            self.leave_header(&draft, object);
            for link in links.unwrap_or_default() {
                if let Target::Object(address) = link.target {
                    self.lose_name(address)?;
                }
            }
            return Ok(());
        }
        self.leave_header(&draft, object);
        Ok(())
    }

    /// No name leads to the object any more, so others can have its room now.
    fn leave_header(&mut self, draft: &Draft, object: u64) {
        draft.blocks().for_each(|(address, bytes)| self.leave(address, bytes));
        self.state.rooms.done();
        self.store.lose(object);
    }

    /// Makes messages of attributes that are in a heap.
    fn list_attributes(&mut self, draft: &mut Draft) -> Result<()> {
        let Some(info) = draft.lines.iter_mut().find(|line| line.kind == kind::ATTRIBUTE_INFO) else { return Ok(()) };
        let start = if info.data.get(1).is_some_and(|flags| flags & 1 != 0) { 4 } else { 2 };
        let addresses = info.data.get(start..).unwrap_or(&[]);
        if addresses.iter().all(|&byte| byte == 0xff) {
            return Ok(());
        }
        let found = attribute::in_heap(self.store, &info.data)?;
        // The heap and its trees stay in the file as bytes that nobody uses.
        info.data[start..].fill(0xff);
        for (order, message) in found {
            if message.len() > usize::from(u16::MAX) {
                return Err(Error::Unsupported(
                    "an attribute has more than 64 KB, so its object cannot change yet".into(),
                ));
            }
            draft.lines.push(Line { order: order as u16, ..Line::new(kind::ATTRIBUTE, message) });
        }
        Ok(())
    }
}

/// The bytes of an empty file that has so many other ones in front of it. Its root knows the order of its links, or has them
/// by name.
fn empty(order: Order, before: u64) -> Vec<u8> {
    const SUPERBLOCK: u64 = 48;
    let info = Pen(vec![0, u8::from(order.links)]);
    let info = if order.links { info.u64(0) } else { info }.all(&[NOWHERE; 2]).0;
    let root = [(kind::LINK_INFO, info), (kind::GROUP_INFO, vec![0, 0]), (0, vec![0; 512])];
    let root = if order.attributes { pen::object(&root) } else { pen::object_by_name(&root) };
    let pen = Pen(b"\x89HDF\r\n\x1a\n\x02\x08\x08\0".to_vec());
    let superblock = pen.all(&[before, NOWHERE, before + SUPERBLOCK + root.len() as u64, SUPERBLOCK]).check();
    superblock.put(&root).0
}
