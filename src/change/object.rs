//! What a program can do to a file, its groups, datasets and attributes.

use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Weak};

use bolide_base::Source;
use bolide_base::lock::Lock;
use bolide_base::system::FileExt;

use super::data::Elements;
use super::header::{Draft, Line};
use super::{Changes, Habit, Hand, Live};
use crate::attribute::{self, InHeap};
use crate::columns::Column;
use crate::dataset::{About, Dataset};
use crate::datatype::Datatype;
use crate::door::{Disk, Door};
use crate::error::{Error, Result, argument, damaged};
use crate::file::{Attributes, File, Folders, Group, NamedType, Object, Options};
use crate::link::{self, Target};
use crate::object::{Header, kind};
use crate::outside::Writer;
use crate::parts::{self, Many};
use crate::request::{Axis, Request};
use crate::store::{Place, Store};
use crate::write::dataset::New;
use crate::write::elements::{self, Data};
use crate::write::pack::Packing;
use crate::write::pen::{self, NOWHERE, Pen};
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
#[derive(Clone, Debug, Default)]
pub struct NewFile {
    /// Whether it takes the place of what is in a file with the same name.
    pub replace: bool,
    /// The order of what is in its first group.
    pub order: Order,
    /// It has so many bytes in front of it, with which everybody can do what they want.
    pub user_block: u64,
    /// Others can read it while it changes (SWMR). Then, only the HDF5 library from 1.10 on can read it at all.
    pub is_shared: bool,
    /// It is a family of files with so many bytes each, except for the last one. Its name has a place for their numbers,
    /// such as `data-%05d.h5`.
    pub part: Option<u64>,
    /// Its numbers are in a second file. These are the names of both, where `%s` stands for that of the whole, such as
    /// `%s-m.h5` and `%s-r.h5`. The path is that of the first one.
    pub split: Option<[String; 2]>,
    /// How it uses its room, and whether it has lists of what is free. Only newer programs know something else than usual.
    pub habit: Habit,
}

/// The files that this process changes.
static OPEN: Lock<Vec<Weak<File>>> = Lock::new(vec![]);

impl NewFile {
    fn check(&self) -> Result<()> {
        if self.user_block != 0 && (self.user_block < 512 || !self.user_block.is_power_of_two()) {
            return argument("the bytes in front of a file are 512 or more, and a power of 2");
        }
        if self.part.is_some_and(|size| size < parts::LEAST.max(2 * self.user_block)) {
            return argument(format!(
                "the parts of a file have {} bytes or more",
                parts::LEAST.max(2 * self.user_block)
            ));
        }
        let is_split = self.split.is_some();
        if is_split && self.part.is_some() {
            return argument("the parts of a file cannot be a family too");
        }
        if is_split && (self.habit.pages().is_some() || self.habit.has_lists) {
            return argument("a file with its numbers in another one has no pages and no lists of what is free");
        }
        if (self.part.is_some() || is_split) && self.is_shared {
            return argument("nobody else can read a file in several parts while it changes");
        }
        if self.habit.pages().is_some_and(|page| !self.user_block.is_multiple_of(page)) {
            return argument("the bytes in front of a file in pages are some of its pages");
        }
        self.habit.check_new()
    }

    /// The path of the file, or of the first part. It is an error if there are others already, and nobody wants to replace
    /// them.
    fn first(&self, path: &Path) -> Result<PathBuf> {
        if let Some(names) = &self.split {
            let second = parts::second_part(path, names)?;
            if !self.replace && second.exists() {
                return Err(Error::io(&second, &ErrorKind::AlreadyExists.into()));
            }
        }
        if self.part.is_none() {
            return Ok(path.into());
        }
        let Some(first) = parts::first_part(path) else {
            return argument(
                "a file in several parts needs a name with a place for their numbers, such as data-%05d.h5, and there \
                 must be no file with this very name",
            );
        };
        if !self.replace {
            parts::clear(path, false)?;
        }
        Ok(first)
    }

    /// Makes an HDF5 file without anything in it. The other parts of an old one go away, or get empty.
    fn start(&self, disk: &fs::File, path: &Path) -> Result<()> {
        if self.part.is_some() {
            parts::clear(path, self.replace)?;
        }
        if let Some(names) = &self.split {
            let second = parts::second_part(path, names)?;
            let made = OpenOptions::new().write(true).create(true).truncate(self.replace).open(&second);
            made.map_err(|error| Error::io(&second, &error))?;
        }
        let bytes = [vec![0; self.user_block as usize], self.empty()].concat();
        let done = disk.set_len(0).and_then(|()| disk.write_all_at(&bytes, 0));
        done.map_err(|error| Error::io(path, &error))
    }

    /// The bytes of an empty file. Its root knows the order of its links, or has them by name.
    fn empty(&self) -> Vec<u8> {
        const SUPERBLOCK: u64 = 48;
        let order = self.order;
        let info = Pen(vec![0, u8::from(order.links)]);
        let info = if order.links { info.u64(0) } else { info }.all(&[NOWHERE; 2]).0;
        let root = [(kind::LINK_INFO, info), (kind::GROUP_INFO, vec![0, 0]), (0, vec![0; 512])];
        let root = if order.attributes { pen::object(&root) } else { pen::object_by_name(&root) };
        // What belongs to the whole file comes behind the root.
        let parts = |end: u64| match (&self.split, self.part) {
            (Some(names), _) => Some(parts::Kind::message_of_split(names, self.user_block + end)),
            (None, size) => size.map(parts::Kind::message_of_family),
        };
        let end_of = |habit: &Habit, end: u64| habit.pages().map_or(end, |page| end.next_multiple_of(page));
        let extension = |end: u64| {
            let habit = (!self.habit.is_usual()).then(|| (kind::FREE_ROOM, self.habit.message(end)));
            let messages: Vec<_> = parts(end).map(|message| (kind::PARTS, message)).into_iter().chain(habit).collect();
            if messages.is_empty() { vec![] } else { pen::object_by_name(&messages) }
        };
        let end = end_of(&self.habit, SUPERBLOCK + (root.len() + extension(0).len()) as u64);
        let extension = extension(end);
        let at = if extension.is_empty() { NOWHERE } else { SUPERBLOCK + root.len() as u64 };
        let version = if self.is_shared { 3 } else { 2 };
        let pen = Pen(b"\x89HDF\r\n\x1a\n".to_vec()).put(&[version, 8, 8, 0]);
        let all = pen.all(&[self.user_block, at, self.user_block + end, SUPERBLOCK]).check().put(&root).put(&extension);
        let mut all = all.0;
        all.resize(end as usize, 0);
        all
    }
}

impl File {
    /// Makes an empty file, and opens it to change it. If there is one with the same name, that gets empty, so that all who
    /// have it open, and all of its names, have the new one too.
    pub fn create(
        path: impl AsRef<Path>,
        new: &NewFile,
        options: Options,
        threads: Option<usize>,
    ) -> Result<Arc<File>> {
        let path = path.as_ref();
        new.check()?;
        let how = &mut OpenOptions::new();
        let claim = super::open(&new.first(path)?, how.create(new.replace).create_new(!new.replace), &options)?;
        new.start(&claim.disk, path)?;
        Self::change(claim, path, options, threads)
    }

    /// Opens a file that is there, to read and to change it. No other program can do so meanwhile. `threads` is how many
    /// of them pack chunks, and all processors if there is no number.
    pub fn open_to_change(path: impl AsRef<Path>, options: Options, threads: Option<usize>) -> Result<Arc<File>> {
        Self::open_or_start(path, &NewFile::default(), options, threads)
    }

    /// The same, but says what a file without a single byte becomes.
    pub fn open_or_start(
        path: impl AsRef<Path>,
        new: &NewFile,
        options: Options,
        threads: Option<usize>,
    ) -> Result<Arc<File>> {
        let path = path.as_ref();
        let first = parts::first_part(path);
        let claim = super::open(first.as_deref().unwrap_or(path), &mut OpenOptions::new(), &options)?;
        if claim.disk.metadata().is_ok_and(|about| about.is_file() && about.len() == 0) {
            new.check()?;
            new.start(&claim.disk, path)?;
        }
        Self::change(claim, path, options, threads)
    }

    fn change(claim: super::Claim, path: &Path, options: Options, threads: Option<usize>) -> Result<Arc<File>> {
        let of = |file: Arc<fs::File>| (file.clone(), Arc::new(Live(file)) as Arc<dyn Source>);
        let open = || {
            let (file, live) = of(claim.disk.clone());
            let mut disk = Disk::One(file.clone());
            let (mut door, near) = Door::new(disk.clone(), live.clone());
            let mut store = Store::open_first(Place::Near(near), None, None, parts::first_part(path).is_some())?;
            if let Some(kind) = store.parts() {
                let more = |path: &Path| {
                    let file = OpenOptions::new().read(true).write(true).open(path);
                    file.map(|file| of(Arc::new(file))).map_err(|error| Error::io(path, &error))
                };
                let all = Arc::new(Many::find(kind, path, (file, live), options.others, &more)?);
                all.check_changes()?;
                disk = Disk::Many(all.clone());
                let near;
                (door, near) = Door::new(disk.clone(), all);
                store = Store::of_parts(Place::Near(near), None)?;
            }
            let change = |store: &mut Store| {
                let changes = Changes::open(store, claim, disk, path.to_path_buf(), options.rule, threads)?;
                store.allow_changes(changes, door);
                Ok(())
            };
            File::over(store, Some(path.to_path_buf()), options.clone(), change)
        };
        let file = open().map_err(|error| error.at(path.display()))?;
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

    pub fn is_closed(&self) -> bool {
        self.store.is_closed()
    }

    /// Writes what is in memory to the file.
    pub fn flush(&self) -> Result<()> {
        self.store.check_open()?;
        if !self.can_change() {
            return Ok(());
        }
        self.store.change_all(|changes| changes.hand(&self.store)?.flush())
    }

    /// How the file uses its room.
    pub fn habit(&self) -> Result<Habit> {
        self.store.look(|| {
            let Some(extension) = self.store.extension() else { return Ok(Habit::default()) };
            Ok(Habit::of(&Header::read(&self.store, extension)?)?.unwrap_or_default())
        })
    }

    /// How many bytes of the file are free, as far as it says so, or as this program knows.
    pub fn free_room(&self) -> Result<u64> {
        if self.can_change() {
            return self.store.change_all(|changes| Ok(changes.free_room()));
        }
        let habit = self.habit()?;
        self.store.look(|| Ok(habit.read(&self.store).free_room()))
    }

    /// Lets other programs read the file while this one changes it (SWMR).
    pub fn share(&self) -> Result<()> {
        self.store.change(|hand| hand.share())
    }

    /// Puts lists into its heap. Each is some bytes, for elements of so many of them. The answer has 16 bytes for each list,
    /// which are what an element has that leads there.
    pub fn put_lists(&self, lists: &[&[u8]], size: usize) -> Result<Vec<u8>> {
        if size == 0 || lists.iter().any(|list| !list.len().is_multiple_of(size)) {
            return argument("the bytes of a list are no whole number of elements");
        }
        self.store.change(|hand| elements::heap(hand, lists.iter().map(|list| (list.len() / size, *list))))
    }

    /// Writes what is in memory to the file, and lets other programs change it. After that, nobody can use what this one
    /// has of it any more.
    pub fn close(&self) -> Result<()> {
        let done = if self.can_change() { self.store.change_all(|changes| changes.close(&self.store)) } else { Ok(()) };
        self.leave();
        done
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
        let Some(parts) = &packing.raw else { return self.new_dataset(path, data, shape, packing) };
        // The elements go to other files, for which the dataset has to be there.
        let mut kind = packing.kind.clone();
        if let Some(data) = &data {
            shape_of(data, shape)?;
            kind = Some(kind.map_or_else(|| data.kind(packing.most.is_some()), Ok)?);
        }
        let dataset = self.new_dataset(path, None, shape, &Packing { kind, ..packing.clone() })?;
        let fill = || {
            let folder = self.file.folders(dataset.about.address).raw;
            if folder.is_none() {
                // Later, a file with the same name somewhere else would be the wrong one.
                Writer::new(&self.file, parts, None)?.make()?;
            }
            let Some(data) = &data else { return Ok(()) };
            let whole = shape.iter().map(|&count| Axis::Range { start: 0, step: 1, count });
            dataset.write(&Request::new(whole.collect()), data, None)
        };
        if let Err(error) = fill() {
            self.remove(path)?;
            return Err(error);
        }
        Ok(dataset)
    }

    fn new_dataset(&self, path: &str, data: Option<Data<'_>>, shape: &[usize], packing: &Packing) -> Result<Dataset> {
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
            let named = named_in(&self.file, Some(&kind))?;
            let new = New::store(hand, &kind, shape, data.as_ref(), packing, threads)?;
            let lines = new.messages(hand, threads)?.into_iter().map(|(kind, data)| Line::new(kind, data));
            let mut lines: Vec<_> = lines.collect();
            if let Some(address) = named {
                // One more object needs the type.
                hand.count_names(address, 1)?;
                lines.iter_mut().filter(|line| line.kind == kind::DATATYPE).for_each(|line| {
                    (line.flags, line.data) = (2, pen::named(address));
                });
            }
            let address = hand.new_header(&lines, !packing.forgets_order, packing.time, SPARE)?;
            hand.insert(&way, Target::Object(address))?;
            if packing.folders != Folders::default() {
                self.file.look_in(address, &packing.folders);
            }
            Ok(())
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
            let address = hand.new_header(&[Line::new(kind::DATATYPE, message)], order.attributes, None, SPARE)?;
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
            let (group, name, target) = self.link_at(path)?;
            let Target::Object(address) = target else { return argument(format!("{path} is a link to another path")) };
            hand.remove_link(&group, name, Some(target))?;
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

    /// The group in which a path ends, the last name, and where that leads.
    fn link_at<'a>(&self, path: &'a str) -> Result<(Group, &'a str, Target)> {
        let (group, name) = self.end(path)?;
        let target = group.target(name)?.ok_or_else(|| missing(path))?;
        Ok((group, name, target))
    }

    /// The group in which a path ends, and the last name.
    fn end<'a>(&self, path: &'a str) -> Result<(Group, &'a str)> {
        let end = path.trim_end_matches('/');
        let name = name_at(end);
        let group = match &end[..end.len() - name.len()] {
            "" => Some(Object::Group(self.clone())),
            group => self.get(group)?,
        };
        let Some(Object::Group(mut group)) = group else { return Err(missing(path)) };
        group.address = group.address_now()?;
        if !Arc::ptr_eq(&group.file, &self.file) {
            return argument(format!("{path} is in another file, which has to be opened"));
        }
        Ok((group, name))
    }

    /// Removes a name, and the object if it has no other one. The next datasets can have its room.
    pub fn remove(&self, path: &str) -> Result<()> {
        self.file.store.change(|hand| {
            let (group, name) = self.end(path)?;
            match hand.remove_link(&group, name, None)? {
                None => Err(missing(path)),
                Some(Target::Object(address)) => hand.lose_name(address),
                Some(_) => Ok(()),
            }
        })
    }

    /// Gives something another name, which can be in another group.
    pub fn rename(&self, old: &str, new: &str) -> Result<()> {
        self.file.store.change(|hand| {
            let (group, name, target) = self.link_at(old)?;
            if self.link_at(new).is_ok_and(|(other, new, _)| other.address == group.address && new == name) {
                return Ok(());
            }
            let way = self.way(new)?;
            // Until the old name is gone, the object has two of them.
            if let Target::Object(address) = target {
                hand.count_names(address, 1)?;
            }
            hand.insert(&way, target.clone())?;
            hand.remove_link(&group, name, Some(target.clone()))?;
            if let Target::Object(address) = target { hand.count_names(address, -1) } else { Ok(()) }
        })
    }
}

fn missing(path: &str) -> Error {
    Error::Argument(format!("there is no {path}"))
}

/// Where a type is in this file, if it has a name there.
fn named_in(file: &Arc<File>, kind: Option<&Type>) -> Result<Option<u64>> {
    if let Some(Type::Named(named, _)) = kind { named.address_in(file) } else { Ok(None) }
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
            self.put(hand, &now.about, &Elements { request, bytes: &bytes, part: at..at + datatype.size, size })
        })
    }

    fn put(&self, hand: &mut Hand<'_>, about: &About, elements: &Elements<'_>) -> Result<()> {
        if about.raw.is_empty() {
            return hand.write_elements(about, elements);
        }
        let folder = self.file.folders(about.address).raw;
        hand.write_raw(about, &mut Writer::new(&self.file, &about.raw, folder.as_deref())?, elements)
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
            self.put(hand, &self.now()?.about, &Elements { request, bytes: &bytes, part: 0..size, size })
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
        let named = named_in(&self.file, kind)?;
        let message = crate::write::dataset::attribute(hand, name, data, shape, kind, named)?;
        if let Some(address) = named {
            hand.count_names(address, 1)?;
        }
        let mut draft = self.draft(hand)?;
        let at = position(hand.store, &draft, name)?;
        hand.list_attributes(&mut draft)?;
        let at = if at.is_none() { position(hand.store, &draft, name)? } else { at };
        let old = at.and_then(|at| draft.lines[at].named_type(hand.store));
        match at {
            Some(at) => {
                let line = &mut draft.lines[at];
                (line.data, line.flags, line.place) = (message, 0, None);
            }
            None => {
                let order = draft.next_attribute()?;
                draft.lines.push(Line { order, ..Line::new(kind::ATTRIBUTE, message) });
            }
        }
        hand.put(draft)?;
        old.map_or(Ok(()), |address| hand.lose_name(address))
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
        let old = draft.lines.remove(at).named_type(hand.store);
        hand.put(draft)?;
        old.map_or(Ok(()), |address| hand.lose_name(address))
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

    /// Says that an object has one name less. If it was the last one, others can have its room, and what it leads to has one
    /// name less too.
    fn lose_name(&mut self, object: u64) -> Result<()> {
        let (mut losers, mut gone) = (vec![object], HashSet::new());
        while let Some(object) = losers.pop() {
            // Only in a damaged file does something lead to an object that has no name any more.
            if gone.contains(&object) {
                continue;
            }
            let mut draft = Draft::read(self.store, object)?;
            if draft.names > 1 {
                draft.names -= 1;
                self.put(draft)?;
                continue;
            }
            gone.insert(object);
            if self.list_attributes(&mut draft).is_ok() {
                draft.left.iter().for_each(|&(address, bytes)| self.leave(address, bytes));
            }
            losers.extend(draft.lines.iter().filter_map(|line| line.named_type(self.store)));
            // What cannot be read just stays where it is.
            if draft.find(kind::LAYOUT).is_some() {
                _ = self.leave_dataset(&draft, object);
            } else if draft.find(kind::DATATYPE).is_none() {
                let links = Header::read(self.store, object).and_then(|header| link::links(self.store, &header));
                losers.extend(links.unwrap_or_default().iter().filter_map(|link| match link.target {
                    Target::Object(address) => Some(address),
                    _ => None,
                }));
            }
            self.leave_header(&draft, object)?;
        }
        Ok(())
    }

    /// No name leads to the object any more, so others can have its room now.
    fn leave_header(&mut self, draft: &Draft, object: u64) -> Result<()> {
        draft.blocks().for_each(|(address, bytes)| self.leave(address, bytes));
        self.store.lose(object);
        self.end_step()
    }

    /// Makes messages of attributes that are in a heap.
    pub(super) fn list_attributes(&mut self, draft: &mut Draft) -> Result<()> {
        let Some(info) = draft.lines.iter_mut().find(|line| line.kind == kind::ATTRIBUTE_INFO) else { return Ok(()) };
        let start = if info.data.get(1).is_some_and(|flags| flags & 1 != 0) { 4 } else { 2 };
        let addresses = info.data.get(start..).unwrap_or(&[]);
        if addresses.iter().all(|&byte| byte == 0xff) {
            return Ok(());
        }
        let found = attribute::in_heap(self.store, &info.data)?;
        // If the heap has blocks, they stay in the file as bytes that nobody uses.
        draft.left.extend(attribute::places(self.store, &info.data)?);
        info.data[start..].fill(0xff);
        for InHeap { order, message, place } in found {
            draft.left.extend(place.map(|place| (place, message.len() as u64)));
            draft.lines.push(Line { order: order as u16, place, ..Line::new(kind::ATTRIBUTE, message) });
        }
        Ok(())
    }
}
