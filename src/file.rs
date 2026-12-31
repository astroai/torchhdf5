//! Files, and the objects in them.

use std::collections::HashMap;
use std::ffi::OsStr;
use std::fmt;
use std::hash::{BuildHasher, Hash, Hasher};
use std::path::{Component, Path, PathBuf, Prefix};
use std::sync::{Arc, LazyLock};

use bolide_base::lock::Lock;
use bolide_base::slow::wait_for_all;
use bolide_base::{Error, Source, steady};

use crate::attribute::{self, Attribute, Pieces};
use crate::change::{Rule, claim};
use crate::dataset::{About, Dataset};
use crate::door::{Disk, Door};
use crate::error::{Result, damaged, unsupported};
use crate::glance::{self, go_on};
use crate::hash::{Map, Set};
use crate::link::{self, Link, Target};
use crate::look::share;
use crate::object::{Header, kind};
use crate::parts::{self, Many};
use crate::raw::RawAttribute;
use crate::store::{Needs, Origin, Place, Store};
use crate::values::Part;

/// Which other files a file can lead to, by a link or by a dataset whose data is elsewhere.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Others {
    Never,
    /// Those in its folder, and in the folders there. So a file from somebody else cannot show any other one.
    Folder,
    Anywhere,
}

#[derive(Clone, Debug)]
pub struct Options {
    /// Keep decoded chunks, for whoever wants another part of the same ones. [`bolide_base::recent::limit`] says how many
    /// bytes those of all files may take together.
    pub cache: bool,
    pub others: Others,
    /// Let what is in files that are missing have the fill value, as the HDF5 library does.
    pub fill_missing: bool,
    /// Read a file also if another program has not closed it.
    pub while_written: bool,
    /// Keep others from a file with the locks of the system while it changes, and look whether they do that. If the
    /// variable `HDF5_USE_FILE_LOCKING` is `FALSE`, there are none.
    pub locks: bool,
    /// Where to look first for the other files of a dataset.
    pub folders: Folders,
    /// Where new things go, if the file changes.
    pub rule: Rule,
}

/// Folders where the other files of a dataset can be, if they are not next to its own one. The HDF5 library calls that a
/// prefix. `${ORIGIN}` at the beginning stands for the folder of the file itself.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Folders {
    /// For files without any format.
    pub raw: Option<PathBuf>,
    /// For those with the parts of a virtual dataset.
    pub virtuals: Option<PathBuf>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            cache: true,
            others: Others::Folder,
            fill_missing: false,
            while_written: false,
            locks: true,
            folders: Folders::default(),
            rule: Rule::default(),
        }
    }
}

/// Links can lead to links, but no real file has so many in a row.
const MOST_LINKS: usize = 64;
/// So many other files stay open. Many systems allow no more than 256 for a process.
const MOST_OTHERS: usize = 32;
/// So many objects stay known.
const MOST_KNOWN: usize = 1 << 16;

/// Most objects say all about themselves in so many bytes.
const HEADER: u64 = 1 << 10;

pub struct File {
    pub(crate) store: Store,
    path: Option<PathBuf>,
    /// The same, but it stays right if the program goes to another folder.
    whole_path: Option<PathBuf>,
    options: Options,
    others: Lock<Vec<(PathBuf, Arc<File>)>>,
    known: Lock<Known>,
    /// What somebody has said for single datasets.
    folders: Lock<Map<u64, Folders>>,
}

/// What is known about one version of the file.
#[derive(Default)]
struct Known {
    version: u64,
    /// Where paths from the root lead, and what is there.
    paths: HashMap<String, u64>,
    datasets: Map<u64, Arc<About>>,
    links: Map<u64, Links>,
    /// Which path leads to each object, if somebody has asked that.
    names: Option<Arc<Map<u64, String>>>,
}

/// Objects of a file that is far away and their links, by the addresses of the objects.
struct Below {
    objects: Map<u64, Result<Object>>,
    links: Map<u64, Result<Vec<Link>>>,
}

impl Below {
    /// An object, once.
    fn at(&mut self, address: u64) -> Result<Object> {
        self.objects.remove(&address).unwrap_or_else(|| damaged("an object is missing"))
    }

    /// The links of a group, once.
    fn links_of(&mut self, group: &Group) -> Result<Vec<Link>> {
        self.links.remove(&group.address).unwrap_or_else(|| damaged("a group is missing"))
    }
}

/// Objects by their paths, and more paths of the same objects with their addresses.
pub(crate) type Found = (Vec<(String, Object)>, Vec<Again>);

/// Another name of an object that was found already.
#[derive(Hash)]
pub(crate) struct Again {
    pub path: String,
    pub address: u64,
    /// So many objects have their first names before this one.
    pub before: usize,
}

/// The path of the root.
static ROOT: LazyLock<Arc<str>> = LazyLock::new(|| "/".into());

/// The file and the address to which a path leads, or None if it leads nowhere.
type Somewhere = Option<(Arc<File>, u64)>;

/// The links of a group that somebody searches more than once, or None for one that was searched once.
type Links = Option<Arc<HashMap<Vec<u8>, Target>>>;

/// A group, a dataset, or a datatype with a name.
#[derive(Clone, Hash)]
pub enum Object {
    Group(Group),
    Dataset(Dataset),
    Datatype(NamedType),
}

/// A type with a name of its own, for all datasets that have it.
#[derive(Clone)]
pub struct NamedType {
    pub file: Arc<File>,
    /// Where it was when the file had this version.
    pub address: u64,
    version: Option<u64>,
    way: Option<Arc<str>>,
    /// What the file says about it, see [`Datatype::parse`](crate::Datatype::parse).
    pub message: Arc<[u8]>,
}

impl Hash for NamedType {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.address.hash(state);
    }
}

impl fmt::Debug for NamedType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "NamedType({:#x})", self.address)
    }
}

impl PartialEq for NamedType {
    fn eq(&self, other: &Self) -> bool {
        self.address == other.address && Arc::ptr_eq(&self.file, &other.file)
    }
}

impl Eq for NamedType {}

impl NamedType {
    /// Where it is in this file, or None if it is in another one.
    pub(crate) fn address_in(&self, file: &Arc<File>) -> Result<Option<u64>> {
        Arc::ptr_eq(&self.file, file).then(|| self.attributes().address_now()).transpose()
    }

    pub fn attributes(&self) -> Attributes {
        let NamedType { file, address, version, way, .. } = self.clone();
        Attributes { file, address, version, way }
    }
}

fn outside<T>(name: &str) -> Result<T> {
    Err(Error::Forbidden(format!(
        "this file refers to the file {name}, which is outside of its folder. Open it with access to files anywhere if you \
         trust it"
    )))
}

/// Whether a path of Windows leads to a disk, or to the computer of one of these folders. Whoever only looks whether a file
/// is there tells any other computer who the user is.
fn is_local(path: &Path, folders: &[PathBuf]) -> bool {
    let computer = |path: &Path| match path.components().next() {
        Some(Component::Prefix(prefix)) if !matches!(prefix.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_)) => {
            Some(prefix.as_os_str().to_string_lossy().to_lowercase().replace('/', "\\"))
        }
        _ => None,
    };
    // No name has it, and `\??\` leads anywhere.
    let is_odd = |part| matches!(part, Component::Normal(name) if name.to_string_lossy().contains('?'));
    let there = computer(path);
    !path.components().any(is_odd) && (there.is_none() || folders.iter().any(|folder| computer(folder) == there))
}

impl File {
    /// Opens a file to read it. If it is in several parts, this is the path of the first one, or a name with a place for
    /// the numbers of the parts, such as `data-%05d.h5`.
    pub fn open(path: impl AsRef<Path>, options: Options) -> Result<Arc<File>> {
        let path = path.as_ref();
        let part = parts::first_part(path);
        let first = bolide_base::File::open(part.as_deref().unwrap_or(path))?;
        if !options.while_written {
            claim::check(first.file(), path, options.locks)?;
        }
        let seen = (!first.is_young()).then(|| first.opened());
        let of = |file: bolide_base::File| (file.file().clone(), Arc::new(file) as Arc<dyn Source>);
        let (disk, source) = of(first);
        let open = || {
            let (door, near) = Door::new(Disk::One(disk.clone()), source.clone());
            let store = Store::open_first(Place::Near(near), Some(door), seen, part.is_some())?;
            let whole_path = Some(path.to_path_buf());
            let Some(kind) = store.parts() else { return Self::over(store, whole_path, options, |_| Ok(())) };
            let open = |path: &Path| Ok(of(bolide_base::File::open(path)?));
            let parts = Arc::new(Many::find(kind, path, (disk.clone(), source.clone()), options.others, &open)?);
            let (door, near) = Door::new(Disk::Many(parts.clone()), parts);
            Self::over(Store::of_parts(Place::Near(near), Some(door))?, whole_path, options, |_| Ok(()))
        };
        open().map_err(|error| error.at(path.display()))
    }

    /// A file that is somewhere else, for example in memory. Without a path, it leads to no other files.
    pub fn new(place: Place, path: Option<PathBuf>, options: Options) -> Result<Arc<File>> {
        Self::over(Store::open(place, None, None)?, path, options, |_| Ok(()))
    }

    /// The file of this store, to which `change` can add something.
    pub(crate) fn over(
        mut store: Store,
        path: Option<PathBuf>,
        options: Options,
        change: impl FnOnce(&mut Store) -> Result<()>,
    ) -> Result<Arc<File>> {
        if store.is_open_elsewhere && !options.while_written {
            return is_written();
        }
        if store.parts().is_some() && !store.has_parts {
            return unsupported(
                "this is the first part of a file in several parts, and only a path leads to the others",
            );
        }
        // Windows only tells of changes when the other program closes the file.
        if cfg!(windows) && options.while_written {
            store.doubt();
        }
        change(&mut store)?;
        let whole_path = path.as_ref().and_then(|path| std::path::absolute(path).ok());
        let (others, known, folders) = Default::default();
        Ok(Arc::new(File { store, path, whole_path, options, others, known, folders }))
    }

    /// Closes the file for good, and forgets everything about it.
    pub(crate) fn leave(&self) {
        self.store.close();
        let others = std::mem::take(&mut *self.others.lock());
        let known = std::mem::take(&mut *self.known.lock());
        drop((others, known));
    }

    /// The path with which it was opened.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    pub(crate) fn whole_path(&self) -> Option<&Path> {
        self.whole_path.as_deref()
    }

    pub fn options(&self) -> &Options {
        &self.options
    }

    pub fn root(self: &Arc<Self>) -> Group {
        let (address, version) = self.store.root();
        Group { file: self.clone(), address, version, way: Some(ROOT.clone()) }
    }

    fn group(self: &Arc<Self>, address: u64) -> Group {
        Group { file: self.clone(), address, way: None, version: self.store.lasting() }
    }

    /// The object at an address, which a reference has.
    pub fn at(self: &Arc<Self>, address: u64) -> Result<Object> {
        self.store.look(|| {
            let version = self.store.lasting();
            let dataset = |about| Object::Dataset(Dataset { file: self.clone(), about, way: None, seal: None });
            if let Some(about) = self.known(|known| known.datasets.get(&address).cloned()).flatten() {
                return Ok(dataset(about));
            }
            let header = Header::read(&self.store, address)?;
            let has = |kind| header.find(kind).is_some();
            if has(kind::LAYOUT) {
                let about = Arc::new(About::parse(self, address, &header, version)?);
                self.keep(version, |known| insert(&mut known.datasets, address, about.clone()));
                return Ok(dataset(about));
            }
            if [kind::SYMBOL_TABLE, kind::LINK_INFO, kind::LINK, kind::GROUP_INFO].into_iter().any(has) {
                return Ok(Object::Group(self.group(address)));
            }
            if let Some(message) = header.find(kind::DATATYPE) {
                let message = message.body(&self.store)?.into();
                return Ok(Object::Datatype(NamedType { file: self.clone(), address, version, way: None, message }));
            }
            damaged(format!("the object at {address} is neither a group nor a dataset"))
        })
    }

    /// All objects below a group, if the file is far away. Then groups of all levels are looked at side by side, and nobody
    /// waits for all of a level before the next one.
    fn below(self: &Arc<Self>, start: u64) -> Result<Option<Below>> {
        if !self.store.is_far() {
            return Ok(None);
        }
        let mut below = Below { objects: Map::default(), links: Map::default() };
        let mut seen = Set::from_iter([start]);
        let look = |&address: &u64| {
            // Somebody has said that the first one is a group.
            let object = if address == start { Object::Group(self.group(start)) } else { self.at(address)? };
            let links = if let Object::Group(group) = &object { group.links() } else { Ok(vec![]) };
            Ok((object, links))
        };
        self.store.glance_at_all([start], false, look, |address, made| {
            let (object, links) =
                made.map_or_else(|error| (Err(error), Ok(vec![])), |(object, links)| (Ok(object), links));
            let targets = links.iter().flatten().map(|link| &link.target);
            let more =
                targets.filter_map(|target| if let Target::Object(address) = target { Some(*address) } else { None });
            let more = more.filter(|&address| seen.insert(address)).collect();
            below.objects.insert(address, object);
            below.links.insert(address, links);
            more
        })?;
        Ok(Some(below))
    }

    /// A path that leads to the object at this address, or None if there is none. If there are several, it is the first one,
    /// in the order of the names.
    pub fn name_of(self: &Arc<Self>, address: u64) -> Result<Option<String>> {
        self.store.look(|| {
            if let Some(names) = self.known(|known| known.names.clone()).flatten() {
                return Ok(names.get(&address).cloned());
            }
            let version = self.store.lasting();
            let root = self.root();
            let found = root.walk(false)?.into_iter().map(|(path, object)| (object.address(), format!("/{path}")));
            let names: Map<_, _> = std::iter::once((root.address_now()?, "/".into())).chain(found).collect();
            let answer = names.get(&address).cloned();
            self.keep(version, |known| known.names = Some(Arc::new(names)));
            Ok(answer)
        })
    }

    /// Asks what is known about this version of the file. None if a look has to read everything itself.
    fn known<T>(&self, ask: impl FnOnce(&mut Known) -> T) -> Option<T> {
        let version = self.store.lasting()?;
        let mut known = self.known.lock();
        let gone = (known.version != version).then(|| std::mem::take(&mut *known));
        known.version = version;
        let answer = ask(&mut known);
        drop(known);
        drop(gone);
        Some(answer)
    }

    /// Adds something that was found when the file had this version, if it still has it.
    fn keep(&self, version: Option<u64>, add: impl FnOnce(&mut Known)) {
        if glance::all().is_err() {
            return;
        }
        self.known(|known| {
            if Some(known.version) == version {
                add(known);
            }
        });
    }

    /// Where an object is now that was at this address when the file had this version. If its name is known, that counts,
    /// because another program can write something else to the address.
    pub(crate) fn address_now(
        self: &Arc<Self>,
        address: u64,
        way: Option<&Arc<str>>,
        version: Option<u64>,
    ) -> Result<u64> {
        match self.store.is_there(address, version) {
            Some(true) => return Ok(address),
            Some(false) => {
                let name = way.map_or("this object", |way| &**way);
                return Err(Error::File(format!("{name} was deleted")));
            }
            None => {}
        }
        let is_same = version.is_some() && version == self.store.lasting();
        let Some(way) = way.filter(|_| !is_same) else { return Ok(address) };
        match self.find(way, || self.root().find(way, 0))? {
            Some((file, address)) if Arc::ptr_eq(&file, self) => Ok(address),
            _ => Err(Error::File(format!("another program has removed {way} from the file"))),
        }
    }

    /// Where a path from the root leads: what is known, or what `find` says.
    fn find(self: &Arc<Self>, way: &str, find: impl FnOnce() -> Result<Somewhere>) -> Result<Somewhere> {
        if let Some(address) = self.known(|known| known.paths.get(way).copied()).flatten() {
            return Ok(Some((self.clone(), address)));
        }
        let version = self.store.lasting();
        let found = find()?;
        if let Some((file, address)) = &found
            && Arc::ptr_eq(file, self)
        {
            self.keep(version, |known| insert(&mut known.paths, way.into(), *address));
        }
        Ok(found)
    }

    /// Calls `work` with every number below `n`, and at the same time if it has to wait for the file.
    pub(crate) fn each<T: Send>(&self, n: usize, work: impl Fn(usize) -> Result<T> + Sync) -> Result<Vec<T>> {
        let store = &self.store;
        let Origin::Far(far) = &store.place else {
            return if store.is_waiting() { wait_for_all(n, share(work)) } else { (0..n).map(work).collect() };
        };
        if glance::has_others(far.name()) {
            let found: Vec<_> = (0..n).map(|i| go_on(work(i))).collect::<Result<_>>()?;
            glance::all()?;
            return Ok(found.into_iter().flatten().collect());
        }
        let mut found: Vec<Option<Result<T>>> = (0..n).map(|_| None).collect();
        store.glance_at_all(
            0..n,
            false,
            |&i| work(i),
            |i, made| {
                found[i] = Some(made);
                vec![]
            },
        )?;
        found.into_iter().flatten().collect()
    }

    /// Another file that this one names. None means that it is not there, and that this is fine.
    pub(crate) fn other(self: &Arc<Self>, name: &str, first: Option<&Path>) -> Result<Option<Arc<File>>> {
        if name == "." {
            return Ok(Some(self.clone()));
        }
        let Some(path) = self.locate(name, first)? else { return Ok(None) };
        {
            let mut others = self.others.lock();
            if let Some(at) = others.iter().position(|other| other.0 == path) {
                let known = others.remove(at);
                let file = known.1.clone();
                others.push(known);
                return Ok(Some(file));
            }
        }
        let file = File::open(&path, self.options.clone())?;
        let mut others = self.others.lock();
        others.push((path, file.clone()));
        let gone = (others.len() > MOST_OTHERS).then(|| others.remove(0));
        drop(others);
        drop(gone);
        Ok(Some(file))
    }

    /// Looks for a file as the HDF5 library does: in the folder that somebody has named for that, next to this one, and then
    /// where the name itself leads.
    pub(crate) fn locate(&self, name: &str, first: Option<&Path>) -> Result<Option<PathBuf>> {
        let (tries, named) = self.places_for(name, first)?;
        let Some(found) = tries.into_iter().find(|path| path.is_file()) else {
            if self.options.fill_missing {
                return Ok(None);
            }
            if named == 0 {
                return outside(name);
            }
            return Err(Error::Missing(format!("this file refers to the file {name}, which is not there")));
        };
        self.check_folder(name, &found, first)?;
        Ok(Some(found))
    }

    /// The same for a file that somebody writes. If it is not there, this is where it belongs. `is_new` says that nobody has
    /// written to it yet.
    pub(crate) fn place_for(&self, name: &str, first: Option<&Path>, is_new: bool) -> Result<PathBuf> {
        let (mut tries, named) = self.places_for(name, first)?;
        let mut found = tries.iter().position(|path| path.is_file());
        if is_new {
            found = found.filter(|&i| i < named);
        }
        if named == 0 && found.is_none() {
            return outside(name);
        }
        if let Some(other) = found.filter(|&i| i >= named) {
            return Err(Error::Missing(format!(
                "this file refers to the file {name}, which is not there. Nothing is written to {}, which may be another \
                 one",
                tries[other].display()
            )));
        }
        let path = tries.swap_remove(found.unwrap_or(0));
        if found.is_none() && self.options.others == Others::Folder && path.is_symlink() {
            return Err(Error::Forbidden(format!("{} is a link that leads nowhere", path.display())));
        }
        // What is not there yet has a folder.
        let known = if found.is_some() { &path } else { path.parent().unwrap_or(&path) };
        self.check_folder(name, if known == Path::new("") { Path::new(".") } else { known }, first)?;
        Ok(path)
    }

    /// Where a file with this name can be, and how many of these paths have the whole name. The others only have its last
    /// part: an absolute path is from the machine where the file was written.
    fn places_for(&self, name: &str, first: Option<&Path>) -> Result<(Vec<PathBuf>, usize)> {
        let refuse = |why: &str| Err(Error::Forbidden(format!("this file refers to the file {name}, {why}")));
        let own = self.whole_path().and_then(Path::parent);
        let folders: Vec<PathBuf> =
            [first.and_then(|first| self.folder_of(first)), own.map(Path::to_path_buf)].into_iter().flatten().collect();
        if folders.is_empty() {
            return refuse("and nobody knows in which folder that is");
        }
        if self.options.others == Others::Never {
            return refuse("and it was opened without access to other files");
        }
        let mut tries: Vec<PathBuf> = folders.iter().map(|folder| folder.join(name)).collect();
        tries.push(PathBuf::from(name));
        if cfg!(windows) && self.options.others == Others::Folder {
            tries.retain(|path| is_local(path, &folders));
        }
        let named = tries.len();
        // One from Windows has other lines between the folders.
        let is_from_windows = name.starts_with(r"\\") || name.get(1..3) == Some(r":\");
        let base = if is_from_windows { name.rsplit(['/', '\\']).next() } else { None };
        if let Some(base) = base.map(OsStr::new).or_else(|| Path::new(name).file_name()) {
            tries.extend(folders.iter().map(|folder| folder.join(base)));
        }
        Ok((tries, named))
    }

    /// The folder that somebody means with this. `${ORIGIN}` is the one of this file.
    fn folder_of(&self, folder: &Path) -> Option<PathBuf> {
        let Ok(rest) = folder.strip_prefix("${ORIGIN}") else { return Some(folder.to_path_buf()) };
        Some(self.whole_path()?.parent()?.join(rest))
    }

    /// It is an error if somebody wants only files in the folder of this one, and that is not one of them. Whoever has named
    /// another folder wants those there too.
    fn check_folder(&self, name: &str, path: &Path, first: Option<&Path>) -> Result<()> {
        if self.options.others != Others::Folder {
            return Ok(());
        }
        let real = |path: &Path| path.canonicalize().map_err(|error| Error::io(path, &error));
        let path = real(path)?;
        let own = self.whole_path().and_then(Path::parent).map(Path::to_path_buf);
        let is_inside = |folder: PathBuf| real(&folder).is_ok_and(|folder| path.starts_with(folder));
        if [own, first.and_then(|first| self.folder_of(first))].into_iter().flatten().any(is_inside) {
            return Ok(());
        }
        outside(name)
    }

    /// Where to look first for the other files of the dataset at this address.
    pub(crate) fn folders(&self, dataset: u64) -> Folders {
        self.folders.lock().get(&dataset).cloned().unwrap_or_else(|| self.options.folders.clone())
    }

    /// Says where that is, for as long as the file is open.
    pub(crate) fn look_in(&self, dataset: u64, folders: &Folders) {
        let own = &self.options.folders;
        let folders = Folders {
            raw: folders.raw.clone().or_else(|| own.raw.clone()),
            virtuals: folders.virtuals.clone().or_else(|| own.virtuals.clone()),
        };
        self.folders.lock().insert(dataset, folders);
        self.known.lock().datasets.remove(&dataset);
    }
}

fn is_written<T>() -> Result<T> {
    Err(Error::File(
        "another program has this file open to write, or has ended without closing it, so what is in it may be \
         incomplete. It can be read with while_written=True. If that program has ended, the same option with the mode \
         r+ makes it a usual file again"
            .into(),
    ))
}

/// Adds to a map that has only so much room. When it is full, all of it goes.
fn insert<K: Eq + Hash, V, S: BuildHasher>(map: &mut HashMap<K, V, S>, key: K, value: V) {
    if map.len() >= MOST_KNOWN {
        map.clear();
    }
    map.insert(key, value);
}

#[derive(Clone)]
pub struct Group {
    pub file: Arc<File>,
    /// Where it was when the file had this version.
    pub address: u64,
    version: Option<u64>,
    /// The path from the root, if one has led to it.
    way: Option<Arc<str>>,
}

impl Hash for Group {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.address.hash(state);
    }
}

impl Object {
    fn address(&self) -> u64 {
        match self {
            Object::Group(group) => group.address,
            Object::Dataset(dataset) => dataset.about.address,
            Object::Datatype(named) => named.address,
        }
    }

    /// The same object, to which this path from the root has led.
    fn with_way(mut self, new: Arc<str>) -> Self {
        match &mut self {
            Object::Group(Group { way, .. })
            | Object::Dataset(Dataset { way, .. })
            | Object::Datatype(NamedType { way, .. }) => *way = Some(new),
        }
        self
    }
}

impl Group {
    pub(crate) fn address_now(&self) -> Result<u64> {
        self.file.address_now(self.address, self.way.as_ref(), self.version)
    }

    /// Its links: in the order in which they were made, if the group knows it, and otherwise by name.
    pub fn links(&self) -> Result<Vec<Link>> {
        let store = &self.file.store;
        store.look(|| link::links(store, &Header::read(store, self.address_now()?)?))
    }

    pub fn names(&self) -> Result<Vec<String>> {
        let links = self.links()?;
        // Who asks for the names mostly opens what is behind them. A server would really send all of it.
        if let Origin::Near(_) = self.file.store.place {
            self.expect(links.iter())?;
        }
        Ok(links.into_iter().map(|link| crate::cursor::text(&link.name)).collect())
    }

    /// The names, and what is behind each of them. That is None for a link that leads nowhere.
    pub fn entries(&self) -> Result<Vec<(String, Option<Object>)>> {
        self.file.store.look(|| {
            let names = self.names()?;
            let get = |i: usize| match self.get(&names[i]) {
                // Only the program that has made such a link knows where it leads.
                Err(Error::Unsupported(_)) if matches!(self.link(&names[i])?, Some(Target::Unknown(_))) => Ok(None),
                object => object,
            };
            let objects = self.file.each(names.len(), get)?;
            Ok(names.into_iter().zip(objects).collect())
        })
    }

    /// Says that the objects behind these links are needed soon.
    fn expect<'a>(&self, links: impl Iterator<Item = &'a Link>) -> Result<()> {
        self.file.store.expect(links.filter_map(|link| match link.target {
            Target::Object(address) => Some((address, HEADER)),
            _ => None,
        }))
    }

    /// All objects below this group with their paths: each group before what is in it, and otherwise by name. Links to
    /// other places are not followed. An object with several names comes with the first of them. With `all_names`, a
    /// dataset also comes with the others.
    pub fn walk(&self, all_names: bool) -> Result<Vec<(String, Object)>> {
        let (found, others) = self.walk_all()?;
        let numbers: Map<u64, usize> = found.iter().enumerate().map(|(i, (_, object))| (object.address(), i)).collect();
        // The names in each group, which has the path here that is the shortest.
        let mut links: Map<&str, Vec<(&str, usize)>> = Map::default();
        let first = found.iter().enumerate().map(|(i, (path, _))| (path, i));
        for (path, i) in
            first.chain(others.iter().filter_map(|again| Some((&again.path, *numbers.get(&again.address)?))))
        {
            let (group, name) = path.rsplit_once('/').unwrap_or(("", path));
            links.entry(group).or_default().push((name, i));
        }
        links.values_mut().for_each(|names| names.sort_unstable());
        let below = |path: &str| links.get(path).into_iter().flatten().rev();
        let mut all: Vec<(String, Object)> = Vec::with_capacity(found.len());
        let mut is_known = vec![false; found.len()];
        // The number of the group in `all`, the name in it and the number of the object. The next one is the last.
        let mut next: Vec<(Option<usize>, &str, usize)> = below("").map(|&(name, i)| (None, name, i)).collect();
        while let Some((group, name, i)) = next.pop() {
            let (first, object) = &found[i];
            let is_again = std::mem::replace(&mut is_known[i], true);
            if is_again && !(all_names && matches!(object, Object::Dataset(_))) {
                continue;
            }
            let path = group.map_or_else(|| name.to_string(), |group| format!("{}/{name}", all[group].0));
            if matches!(object, Object::Group(_)) {
                next.extend(below(first).map(|&(name, i)| (Some(all.len()), name, i)));
            }
            let object = self.named(&path, object.clone());
            all.push((path, object));
        }
        Ok(all)
    }

    /// The path from the root to what is at a path below this group, if somebody knows it.
    fn way_to(&self, path: &str) -> Option<String> {
        let own = self.way.as_ref()?.trim_end_matches('/');
        Some(format!("{own}/{}", path.trim_start_matches('/')))
    }

    /// The object to which a path from this group leads, as [`Group::walk_all`] finds it. If the file changes, the path
    /// counts, and not where the object was.
    pub(crate) fn named(&self, path: &str, object: Object) -> Object {
        match self.way_to(path) {
            Some(way) => object.with_way(way.into()),
            None => object,
        }
    }

    /// All objects below this group with their paths, and those closer to it first, and the other names of objects that
    /// have several.
    pub(crate) fn walk_all(&self) -> Result<Found> {
        self.file.store.look(|| self.walk_once(self.address_now()?))
    }

    fn walk_once(&self, start: u64) -> Result<Found> {
        let (mut found, mut others, mut seen) = (vec![], vec![], Set::from_iter([start]));
        let mut level = vec![(String::new(), self.file.group(start))];
        let mut below = self.file.below(start)?;
        while !level.is_empty() {
            let links = match &mut below {
                Some(below) => level.iter().map(|(_, group)| below.links_of(group)).collect::<Result<_>>()?,
                None => self.file.each(level.len(), |i| level[i].1.links())?,
            };
            self.expect(links.iter().flatten())?;
            let mut paths = vec![];
            for ((group, _), links) in level.iter().zip(links) {
                for link in links {
                    if let Target::Object(address) = link.target {
                        let name = crate::cursor::text(&link.name);
                        let path = if group.is_empty() { name } else { format!("{group}/{name}") };
                        if seen.insert(address) {
                            paths.push((path, address));
                        } else {
                            others.push(Again { path, address, before: found.len() + paths.len() });
                        }
                    }
                }
            }
            let objects = match &mut below {
                Some(below) => paths.iter().map(|path| below.at(path.1)).collect::<Result<_>>()?,
                None => self.file.each(paths.len(), |i| self.file.at(paths[i].1))?,
            };
            level.clear();
            for ((path, _), object) in paths.into_iter().zip(objects) {
                if let Object::Group(group) = &object {
                    level.push((path.clone(), group.clone()));
                }
                found.push((path, object));
            }
        }
        Ok((found, others))
    }

    /// The object to which a path leads, or None if there is none. A path that begins with a slash begins at the root.
    pub fn get(&self, path: &str) -> Result<Option<Object>> {
        if path.is_empty() {
            return Ok(None);
        }
        self.file.store.look(|| {
            let start = if path.starts_with('/') { &self.file.root() } else { self };
            let find = || self.file.group(start.address_now()?).find(path, 0);
            let way = start.way_to(path);
            let found = if let Some(way) = &way { self.file.find(way, find)? } else { find()? };
            let Some((file, address)) = found else { return Ok(None) };
            let object = file.at(address)?;
            let way = way.filter(|_| Arc::ptr_eq(&file, &self.file));
            Ok(Some(if let Some(way) = way { object.with_way(way.into()) } else { object }))
        })
    }

    /// Where the last link of a path leads, without going there. None if there is none.
    pub fn target(&self, path: &str) -> Result<Option<Target>> {
        let end = path.trim_end_matches('/');
        let (group, name) = match end.rsplit_once('/') {
            Some(("", name)) => ("/", name),
            Some((group, name)) => (group, name),
            None => ("", end),
        };
        if name.is_empty() {
            return Ok(None);
        }
        self.file.store.look(|| {
            let start = if path.starts_with('/') { &self.file.root() } else { self };
            let Some((file, address)) = self.file.group(start.address_now()?).find(group, 0)? else { return Ok(None) };
            file.group(address).link(name)
        })
    }

    fn find(&self, path: &str, links: usize) -> Result<Somewhere> {
        if links > MOST_LINKS {
            return damaged(format!("the links of {path} lead to each other"));
        }
        let mut here = if path.starts_with('/') { self.file.root() } else { self.clone() };
        for name in path.split('/').filter(|name| !name.is_empty() && *name != ".") {
            let target = match here.link(name)? {
                None => return Ok(None),
                Some(Target::Object(address)) => Some((here.file.clone(), address)),
                Some(Target::Path(path)) => here.find(&path, links + 1)?,
                Some(Target::Other { file, path }) => match here.file.other(&file, None)? {
                    Some(file) => file.root().find(&path, links + 1)?,
                    None => None,
                },
                Some(Target::Unknown(kind)) => {
                    return unsupported(format!("{name} is a link of the unknown kind {kind}"));
                }
            };
            let Some((file, address)) = target else { return Ok(None) };
            here = file.group(address);
        }
        Ok(Some((here.file, here.address)))
    }

    /// The file and the address to which a path leads.
    pub(crate) fn place_of(&self, path: &str) -> Result<Option<(Arc<File>, u64)>> {
        let find = || Self { address: self.address_now()?, ..self.clone() }.find(path, 0);
        let print = |found: &Somewhere| steady::print(&found.as_ref().map(|found| found.1));
        self.file.store.look_by(Needs::Structures, find, print)
    }

    /// The link with this name.
    fn link(&self, name: &str) -> Result<Option<Target>> {
        let store = &self.file.store;
        let version = store.lasting();
        let known = self.file.known(|known| known.links.get(&self.address).cloned()).flatten();
        if let Some(target) = known.as_ref().and_then(|links| links.as_ref()?.get(name.as_bytes())) {
            return Ok(Some(target.clone()));
        }
        let header = Header::read(store, self.address)?;
        if link::is_list(&header) && known.as_ref().is_none_or(Option::is_none) {
            let all = if known.is_some() {
                let mut all = HashMap::new();
                for link in link::links(store, &header)? {
                    all.entry(link.name).or_insert(link.target);
                }
                Some(Arc::new(all))
            } else {
                None
            };
            self.file.keep(version, |known| insert(&mut known.links, self.address, all));
        }
        link::find(store, &header, name.as_bytes())
    }

    pub fn attributes(&self) -> Attributes {
        let Group { file, address, version, way } = self.clone();
        Attributes { file, address, version, way }
    }
}

/// The attributes of an object.
#[derive(Clone)]
pub struct Attributes {
    pub file: Arc<File>,
    /// Where the object was when the file had this version.
    pub address: u64,
    pub(crate) version: Option<u64>,
    pub(crate) way: Option<Arc<str>>,
}

impl Attributes {
    /// Calls `work` with the header of the object.
    fn look<T: Hash>(&self, work: impl Fn(&Store, &Header) -> Result<T>) -> Result<T> {
        let store = &self.file.store;
        store.look(|| work(store, &Header::read(store, self.address_now()?)?))
    }

    pub(crate) fn address_now(&self) -> Result<u64> {
        self.file.address_now(self.address, self.way.as_ref(), self.version)
    }

    pub fn names(&self) -> Result<Vec<String>> {
        self.look(attribute::names)
    }

    /// Whether the object knows in which order they were made.
    pub fn have_order(&self) -> Result<bool> {
        self.look(|_, header| Ok(header.has_attribute_order))
    }

    /// All names and values, which takes less time than to get them one by one.
    pub fn load(&self) -> Result<Vec<(String, Vec<Part>)>> {
        self.look(|store, header| {
            let all = attribute::load(store, header)?;
            all.into_iter()
                .map(|(name, attribute)| {
                    let parts =
                        attribute.and_then(|attribute| attribute.load(store)).map_err(|error| error.at(&name))?;
                    Ok((name, parts))
                })
                .collect()
        })
    }

    /// The bytes of an attribute, and the message about their type.
    pub fn raw(&self, name: &str) -> Result<Option<RawAttribute>> {
        self.look(|store, header| {
            let Some(message) = attribute::message(store, header, name.as_bytes())? else { return Ok(None) };
            let attribute = Attribute::parse(store, &message)?;
            let shape = (!attribute.space.is_null).then(|| attribute.space.shape.clone());
            let kind = Pieces::of(store, &message)?.datatype;
            Ok(Some(RawAttribute { kind, shape, elements: attribute.load_raw(store)? }))
        })
    }

    /// The value of an attribute: one part, or one for each column of a compound, or none if it has no value.
    pub fn get(&self, name: &str) -> Result<Option<Vec<Part>>> {
        self.look(|store, header| {
            let found = attribute::find(store, header, name.as_bytes())?;
            found.map(|attribute| attribute.load(store)).transpose()
        })
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn nobody_asks_other_computers() {
        let is_local = |path: &str, folder: &str| super::is_local(Path::new(path), &[folder.into()]);
        for path in [r"C:\data\x.h5", r"d:x.h5", r"..\x.h5", r"\x.h5", r"\\?\C:\x.h5", "x.h5"] {
            assert!(is_local(path, r"C:\some"), "{path}");
        }
        let others = [
            r"\\other\data\x.h5",
            "//other/data/x.h5",
            r"\\other@80\data\x.h5",
            r"\\?\UNC\other\data\x.h5",
            r"\\.\UNC\other\data\x.h5",
            r"\\?\GLOBALROOT\Device\Mup\other\data\x.h5",
            r"\??\UNC\other\data\x.h5",
            r"\\.\PhysicalDrive0",
        ];
        for path in others {
            assert!(!is_local(path, r"C:\some") && !is_local(path, r"\\ours\data"), "{path}");
        }
        assert!(is_local(r"\\OURS/data\x.h5", r"\\ours\data\folder"));
    }
}
