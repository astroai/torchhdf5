//! New virtual datasets.

#[cfg(feature = "python")]
use std::iter::once;
use std::path::{Path, PathBuf};

use super::*;
use crate::error::argument;
use crate::write::pen::Pen;

/// Some elements along one axis of a virtual dataset, or of one that has elements for it.
#[derive(Clone, Debug)]
pub struct Span {
    pub axis: Axis,
    /// It goes on after these elements, in the same steps, as far as the other dataset has some.
    pub is_endless: bool,
}

/// Where the elements of a part are.
#[derive(Clone, Debug)]
pub enum SourceFile {
    /// In a file with this name. If it is no whole path, it begins in the folder of the file with the virtual dataset.
    Named(String),
    /// In this file, which is there now. Its name in the virtual dataset is such that both can move together, if they are
    /// in the same folder.
    Known(PathBuf),
}

impl SourceFile {
    /// Its name in a virtual dataset of the file `path`.
    fn name(&self, path: Option<&Path>) -> Result<String> {
        let folder = path.and_then(|path| Some(real(path.parent()?).unwrap_or_default()));
        // The file itself may not be there yet.
        let own = path.and_then(|path| Some(folder.as_ref()?.join(path.file_name()?)));
        let other = match self {
            SourceFile::Named(name) => folder.as_ref().and_then(|folder| real(&folder.join(name))),
            SourceFile::Known(path) => real(path),
        };
        if own.is_some() && own == other {
            return Ok(".".into());
        }
        let name = match (self, &other, folder) {
            (SourceFile::Named(name), ..) => Some(name.clone()),
            (SourceFile::Known(_), Some(other), Some(folder)) => match other.strip_prefix(folder) {
                // Every system understands this, and Windows writes it in another way.
                Ok(inside) => {
                    inside.iter().map(|part| part.to_str()).collect::<Option<Vec<_>>>().map(|parts| parts.join("/"))
                }
                Err(_) => other.to_str().map(String::from),
            },
            (SourceFile::Known(path), ..) => path.to_str().map(String::from),
        };
        match name {
            Some(name) if !name.is_empty() && !name.contains('\0') => Ok(self.escaped(&name)),
            _ => argument("the name of a file with parts of a virtual dataset is empty, or no text"),
        }
    }

    /// The same name with two "%" for one, but only a file that is there has no "%b" in its name that is a number.
    fn escaped(&self, name: &str) -> String {
        let part = |part: &str| match self {
            SourceFile::Named(_) => part.replace('%', "%%").replace("%%b", "%b"),
            SourceFile::Known(_) => part.replace('%', "%%"),
        };
        match self {
            SourceFile::Named(_) => name.split("%%").map(part).collect::<Vec<_>>().join("%%"),
            SourceFile::Known(_) => part(name),
        }
    }
}

/// The path without links, as far as it is there already.
fn real(path: &Path) -> Option<PathBuf> {
    let path = std::path::absolute(path).ok()?;
    for folder in path.ancestors() {
        if let Ok(there) = folder.canonicalize() {
            let there = there.to_str().map(|there| usual(there).into()).unwrap_or(there);
            let rest = path.strip_prefix(folder).ok().filter(|rest| !rest.as_os_str().is_empty());
            return Some(rest.map_or(there.clone(), |rest| there.join(rest)));
        }
    }
    Some(path)
}

/// A path of Windows as most programs know it. The system itself begins it with `\\?\`.
fn usual(path: &str) -> String {
    match path.strip_prefix(r"\\?\") {
        Some(path) => path.strip_prefix(r"UNC\").map_or(path.into(), |path| format!(r"\\{path}")),
        None => path.into(),
    }
}

/// A part of a new virtual dataset: the elements `here`, which are the elements `there` of the dataset `path` in another
/// file. Both have a span for each axis. Without `there`, they are all elements of the other dataset, which has the shape
/// `shape`.
#[derive(Clone, Debug)]
pub struct VirtualSource {
    pub file: SourceFile,
    pub path: String,
    pub here: Vec<Span>,
    pub shape: Vec<u64>,
    pub there: Option<Vec<Span>>,
}

impl VirtualSource {
    /// Whether each step along an axis without end is a dataset of its own, whose name has its number.
    fn is_numbered(&self) -> bool {
        matches!(&self.file, SourceFile::Named(file) if is_numbered(file) || is_numbered(&self.path))
    }

    /// Fails if the elements on both sides are not as many.
    pub fn check(&self) -> Result<()> {
        self.pairs().map(|_| ())
    }

    /// The axes on both sides that have more than one element. They have to fit, one by one.
    fn pairs(&self) -> Result<Vec<(usize, usize)>> {
        let (there, is_numbered) = (self.there(), self.is_numbered());
        let long = |spans: &[Span], is_endless: bool| {
            let is_long = |&axis: &usize| match &spans[axis] {
                Span { is_endless: true, .. } => is_endless,
                span => span.axis.count() != 1,
            };
            (0..spans.len()).filter(is_long).collect::<Vec<_>>()
        };
        let (ours, theirs) = (long(&self.here, !is_numbered), long(&there, true));
        let fits = |(&one, &other): (&usize, &usize)| {
            let (one, other) = (&self.here[one], &there[other]);
            one.is_endless == other.is_endless && (one.is_endless || one.axis.count() == other.axis.count())
        };
        if ours.len() != theirs.len() || !ours.iter().zip(&theirs).all(fits) {
            let shape = |spans: &[Span], axes: &[usize]| {
                let length = |&axis: &usize| match &spans[axis] {
                    Span { is_endless: true, .. } => "without end".to_string(),
                    span => span.axis.count().to_string(),
                };
                axes.iter().map(length).collect::<Vec<_>>().join(", ")
            };
            let (ours, theirs) = (shape(&self.here, &ours), shape(&there, &theirs));
            return argument(format!("elements with the shape ({theirs}) do not fit a place with ({ours})"));
        }
        let endless = self.here.iter().filter(|span| span.is_endless).count();
        if endless > 1 || is_numbered && endless == 0 {
            return argument("one axis can go on without end, and has to if a name has a number for %b");
        }
        Ok(ours.into_iter().zip(theirs).collect())
    }

    fn there(&self) -> Vec<Span> {
        let whole =
            |&length: &u64| Span { axis: Axis::Range { start: 0, step: 1, count: length as usize }, is_endless: false };
        self.there.clone().unwrap_or_else(|| self.shape.iter().map(whole).collect())
    }

    /// What the file says about it. Lists of elements become several parts.
    fn mappings(&self, file: Option<&Path>, all: &mut Vec<Mapping>) -> Result<()> {
        let (pairs, there) = (self.pairs()?, self.there());
        if self.here.iter().chain(&there).any(|span| span.axis.count() == 0 && !span.is_endless) {
            return Ok(());
        }
        if self.path.is_empty() || self.path.contains('\0') {
            return argument("a part of a virtual dataset needs the name of a dataset");
        }
        let single = |span: &Span| {
            let step = if let Axis::Range { step, .. } = span.axis { step } else { 1 };
            Slab::of(first(&span.axis), if span.is_endless { step } else { 1 }, 1, span.is_endless)
        };
        // One slab for each axis of both sides.
        let ours: Vec<Slab> = self.here.iter().map(single).collect();
        let mut parts = vec![(ours, there.iter().map(single).collect::<Vec<_>>())];
        for (one, other) in pairs {
            let slabs = slabs(&self.here[one], &there[other])?;
            if parts.len().saturating_mul(slabs.len()) as u64 > MOST_BOXES {
                return argument("a virtual dataset with so many parts");
            }
            let mut all = Vec::with_capacity(parts.len() * slabs.len());
            for (ours, theirs) in &parts {
                for (here, there) in &slabs {
                    let (mut ours, mut theirs) = (ours.clone(), theirs.clone());
                    (ours[one], theirs[other]) = (here.clone(), there.clone());
                    all.push((ours, theirs));
                }
            }
            parts = all;
        }
        let (name, path) = (self.file.name(file)?, self.file.escaped(&self.path));
        let is_whole = self.there.is_none() && parts.len() == 1;
        all.extend(parts.into_iter().map(|(here, there)| Mapping {
            file: name.clone(),
            path: path.clone(),
            source: if is_whole { Selection::All } else { Selection::Slabs(there) },
            here: Selection::Slabs(here),
        }));
        Ok(())
    }
}

/// The first element, or 0 if there is none.
fn first(axis: &Axis) -> u64 {
    match axis {
        Axis::Range { start, .. } => *start,
        Axis::List(list) => list.first().map_or(0, |known| known.0),
    }
}

/// The elements of two axes that belong together, in as few steps as possible.
fn slabs(here: &Span, there: &Span) -> Result<Vec<(Slab, Slab)>> {
    if let (Axis::Range { start, step, count }, Axis::Range { start: other, step: stride, .. }) =
        (&here.axis, &there.axis)
    {
        let slab = |start, step| Slab::of(start, step, *count, here.is_endless);
        return Ok(vec![(slab(*start, *step), slab(*other, *stride))]);
    }
    let elements = |axis: &Axis| match axis {
        Axis::Range { start, step, count } => (0..*count as u64).map(|i| start + i * step).collect::<Vec<_>>(),
        Axis::List(list) => {
            let mut all: Vec<_> = list.iter().map(|&(element, place)| (place, element)).collect();
            all.sort_unstable();
            all.into_iter().map(|(_, element)| element).collect()
        }
    };
    if let Axis::List(list) = &here.axis
        && list.windows(2).any(|pair| pair[0].0 == pair[1].0)
    {
        return argument("a place of a virtual dataset is in the list twice");
    }
    let (ours, theirs) = (elements(&here.axis), elements(&there.axis));
    let mut slabs = vec![];
    let mut at = 0;
    while at < ours.len() {
        let step = |all: &[u64]| all.get(at + 1).and_then(|next| next.checked_sub(all[at])).filter(|&step| step > 0);
        let mut count = 1;
        if let (Some(step), Some(stride)) = (step(&ours), step(&theirs)) {
            let is_next = |i: &usize| {
                ours[*i] == ours[at] + (*i - at) as u64 * step && theirs[*i] == theirs[at] + (*i - at) as u64 * stride
            };
            count = (at + 1..ours.len())
                .take_while(|i| ours[*i] > ours[at] && theirs[*i] > theirs[at] && is_next(i))
                .count()
                + 1;
        }
        let slab = |all: &[u64]| Slab::of(all[at], step(all).filter(|_| count > 1).unwrap_or(1), count, false);
        slabs.push((slab(&ours), slab(&theirs)));
        at += count;
    }
    Ok(slabs)
}

impl Slab {
    fn of(start: u64, step: u64, count: usize, is_endless: bool) -> Self {
        match (is_endless, step) {
            (true, _) => Slab { start, stride: step, count: None, block: Some(1) },
            (false, 1) => Slab { start, stride: count as u64, count: Some(1), block: Some(count as u64) },
            (false, _) => Slab { start, stride: step, count: Some(count as u64), block: Some(1) },
        }
    }

    /// The elements as Python has them in a slice, if they can be in one.
    #[cfg(feature = "python")]
    pub fn steps(&self) -> Option<(u64, Option<u64>, u64)> {
        match (self.count, self.block) {
            (Some(1), None) => Some((self.start, None, 1)),
            (Some(1), Some(block)) => Some((self.start, Some(self.start + block), 1)),
            (count, Some(1)) => {
                Some((self.start, count.map(|count| self.start + (count - 1) * self.stride + 1), self.stride))
            }
            (None, Some(block)) if block == self.stride => Some((self.start, None, 1)),
            _ => None,
        }
    }

    /// All of its elements, if it has an end and they are not too many.
    #[cfg(feature = "python")]
    pub fn elements(&self) -> Option<Vec<u64>> {
        Some((0..self.plan().filter(|&count| count <= MOST_BOXES)?).map(|i| self.at(i)).collect())
    }
}

impl Selection {
    fn write(&self, pen: Pen) -> Pen {
        let slabs = match self {
            Selection::Nothing => return pen.u32(0).u32(1).u64(0),
            Selection::All => return pen.u32(3).u32(1).u64(0),
            Selection::Slabs(slabs) => slabs,
            Selection::Blocks(blocks) => return write_blocks(blocks, pen),
        };
        // Version 2 has eight bytes for each number, and all programs know it that know virtual datasets.
        let pen = pen.u32(2).u32(2).put(&[1]).u32(4 + 32 * slabs.len() as u32).u32(slabs.len() as u32);
        slabs.iter().fold(pen, |pen, slab| {
            let pen = pen.u64(slab.start).u64(slab.stride.max(1));
            pen.u64(slab.count.unwrap_or(u64::MAX)).u64(slab.block.unwrap_or(u64::MAX))
        })
    }
}

/// Blocks as a list of their first and last elements. Version 1 has four bytes for each number, and version 3, which came
/// with HDF5 1.12, as many as they need.
fn write_blocks(blocks: &[Block], pen: Pen) -> Pen {
    let axes = blocks.first().map_or(0, Vec::len);
    let numbers = |block: &Block| {
        let firsts = block.iter().map(|side| side.0);
        firsts.chain(block.iter().map(|side| side.0 + side.1 - 1)).collect::<Vec<_>>()
    };
    let numbers: Vec<u64> = blocks.iter().flat_map(numbers).collect();
    if let Some(small) = numbers.iter().map(|&number| u32::try_from(number).ok()).collect::<Option<Vec<_>>>() {
        let bytes = 8 + 4 * small.len();
        let pen = pen.u32(2).u32(1).u32(0).u32(bytes as u32).u32(axes as u32).u32(blocks.len() as u32);
        return small.into_iter().fold(pen, Pen::u32);
    }
    let pen = pen.u32(2).u32(3).put(&[0, 8]).u32(axes as u32).u64(blocks.len() as u64);
    numbers.into_iter().fold(pen, Pen::u64)
}

/// These elements of a dataset, as the heap of a file has them for a reference to a part of it.
#[cfg(feature = "python")]
pub fn region(requests: &[Request], shape: &[u64]) -> Result<Vec<u8>> {
    let is_all = |request: &Request| {
        let is_whole = |(axis, &length): (&Axis, &u64)| matches!(*axis, Axis::Range { start: 0, step: 1, count } if count as u64 == length);
        request.starts.is_none() && request.axes.iter().zip(shape).all(is_whole)
    };
    if requests.len() == 1 && is_all(&requests[0]) {
        return Ok(Selection::All.write(Pen::default()).0);
    }
    if shape.iter().any(|&length| length > u32::MAX.into()) {
        return unsupported("a reference to a part of a dataset with an axis that is so long");
    }
    let mut boxes: Vec<Vec<Range<u64>>> = vec![];
    for request in requests {
        let firsts =
            request.starts.as_ref().map_or_else(|| vec![0], |starts| starts.iter().map(|start| start.0).collect());
        for first in firsts {
            let mut some = vec![vec![]];
            for (i, axis) in request.axes.iter().enumerate() {
                let sides = sides(axis, if i == 0 { first } else { 0 });
                if some.len().saturating_mul(sides.len()) as u64 > MOST_BOXES {
                    return unsupported("a reference to a region with so many parts");
                }
                let add = |made: &Vec<Range<u64>>| -> Vec<Vec<Range<u64>>> {
                    sides.iter().map(|side| made.iter().chain([side]).cloned().collect()).collect()
                };
                some = some.iter().flat_map(add).collect();
            }
            boxes.append(&mut some);
        }
    }
    if boxes.is_empty() {
        return Ok(Selection::Nothing.write(Pen::default()).0);
    }
    let block = |one: &Vec<Range<u64>>| one.iter().map(|side| (side.start, side.end - side.start)).collect();
    Ok(write_blocks(&boxes.iter().map(block).collect::<Vec<Block>>(), Pen::default()).0)
}

/// Elements of an axis as pieces without gaps.
#[cfg(feature = "python")]
fn sides(axis: &Axis, first: u64) -> Vec<Range<u64>> {
    let mut sides: Vec<Range<u64>> = vec![];
    let mut add = |at: u64| match sides.last_mut() {
        Some(last) if last.end == at => last.end += 1,
        Some(last) if last.end > at => {}
        _ => sides.push(at..at + 1),
    };
    match *axis {
        Axis::Range { count: 0, .. } => {}
        Axis::Range { start, step: 1, count } => return once(first + start..first + start + count as u64).collect(),
        Axis::Range { start, step, count } => (0..count as u64).for_each(|i| add(first + start + i * step)),
        Axis::List(ref list) => list.iter().for_each(|element| add(first + element.0)),
    }
    sides
}

/// The parts of a virtual dataset in the file `path`, as the heap of a file has them. All of them have to be in a dataset
/// whose axes can have these lengths.
pub fn encode(sources: &[VirtualSource], most: &[Option<u64>], path: Option<&Path>) -> Result<Vec<u8>> {
    let mut all = vec![];
    for source in sources {
        let limits = source.here.iter().zip(most);
        let is_inside =
            |(span, most): (&Span, &Option<u64>)| most.is_none_or(|most| !span.is_endless && span.axis.is_inside(most));
        if source.here.len() != most.len() || !limits.clone().all(is_inside) {
            let is_endless = limits.clone().any(|(span, most)| span.is_endless && most.is_some());
            return argument(if is_endless {
                "a part without end needs an axis without end: give None for it in maxshape".into()
            } else {
                format!("a part of a virtual dataset is outside of {most:?}")
            });
        }
        source.mappings(path, &mut all)?;
    }
    Ok(pack(&all))
}

/// The parts of a virtual dataset for a copy in another file. Those from its own file are still from there.
pub fn moved(bytes: &[u8], sizes: Sizes, from: Option<&Path>, to: Option<&Path>) -> Result<Vec<u8>> {
    let mut mappings = Mapping::parse(bytes, sizes)?;
    if mappings.iter().all(|mapping| mapping.file != ".") {
        return Ok(bytes.to_vec());
    }
    let Some(from) = from else { return argument("a virtual dataset with elements of a file that has no path") };
    let name = SourceFile::Known(from.into()).name(to)?;
    for mapping in mappings.iter_mut().filter(|mapping| mapping.file == ".") {
        mapping.file.clone_from(&name);
    }
    Ok(pack(&mappings))
}

/// Mappings as the heap of a file has them.
pub fn pack(mappings: &[Mapping]) -> Vec<u8> {
    let pen = Pen(vec![0]).u64(mappings.len() as u64);
    let add = |pen: Pen, mapping: &Mapping| {
        let pen = pen.put(mapping.file.as_bytes()).put(&[0]).put(mapping.path.as_bytes()).put(&[0]);
        mapping.here.write(mapping.source.write(pen))
    };
    mappings.iter().fold(pen, add).check().0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lists_become_slabs() {
        let span = |axis| Span { axis, is_endless: false };
        let here = span(Axis::Range { start: 10, step: 2, count: 7 });
        let there = span(Axis::of(&[1, 2, 3, 9, 7, 7, 20]));
        let found = slabs(&here, &there).unwrap();
        let elements = |slab: &Slab| (0..slab.plan().unwrap()).map(|i| slab.at(i)).collect::<Vec<_>>();
        let ours: Vec<u64> = found.iter().flat_map(|pair| elements(&pair.0)).collect();
        let theirs: Vec<u64> = found.iter().flat_map(|pair| elements(&pair.1)).collect();
        assert_eq!((ours, theirs), (vec![10, 12, 14, 16, 18, 20, 22], vec![1, 2, 3, 9, 7, 7, 20]));
        assert!(slabs(&there, &here).is_err());
    }

    #[test]
    fn what_is_written_can_be_read() {
        let slab = Slab { start: 3, stride: 5, count: Some(4), block: Some(2) };
        let slabs = vec![slab.clone(), Slab { count: None, ..slab }];
        let blocks = |far| Selection::Blocks(vec![vec![(0, 2), (1, 3)], vec![(far, 1), (0, 9)]]);
        for source in [Selection::Nothing, Selection::All, Selection::Slabs(slabs.clone()), blocks(5), blocks(1 << 40)]
        {
            let one = Mapping { file: ".".into(), path: "/x".into(), source, here: Selection::Slabs(slabs.clone()) };
            let found = Mapping::parse(&pack(&[one.clone(), one.clone()]), Sizes { offset: 8, length: 8 }).unwrap();
            assert_eq!(format!("{found:?}"), format!("{:?}", [one.clone(), one]));
        }
    }

    #[test]
    fn files_in_the_same_folder_can_move() {
        let name = |file: SourceFile, own: &str| file.name(Some(Path::new(own))).unwrap();
        assert_eq!(name(SourceFile::Known("/a/b/c.h5".into()), "/a/b/x.h5"), "c.h5");
        assert_eq!(name(SourceFile::Known("/a/b/50%.h5".into()), "/a/x.h5"), "b/50%%.h5");
        let far = name(SourceFile::Known("/a/b/c.h5".into()), "/a/b/c/x.h5");
        // Windows puts the letter of a disk in front.
        assert!(if cfg!(windows) { far.ends_with(r":\a\b\c.h5") } else { far == "/a/b/c.h5" });
        assert_eq!([r"\\?\D:\a.h5", r"\\?\UNC\b\a.h5", "/a"].map(usual), [r"D:\a.h5", r"\\b\a.h5", "/a"]);
        assert_eq!(name(SourceFile::Known("/a/b/c.h5".into()), "/a/b/c.h5"), ".");
        assert_eq!(name(SourceFile::Named("c.h5".into()), "/a/b/c.h5"), ".");
        // Here, a part of the path is there. On some systems it is behind a link, or gets another beginning.
        let there = std::env::temp_dir();
        let own = there.join("x.h5");
        let new = SourceFile::Known(there.join("no such folder").join("c.h5"));
        assert_eq!(name(new, own.to_str().unwrap()), "no such folder/c.h5");
        assert_eq!(name(SourceFile::Named("other/c.h5".into()), "/a/b/c.h5"), "other/c.h5");
        assert_eq!(name(SourceFile::Named("5%/%b%%b.h5".into()), "/a/b/c.h5"), "5%%/%b%%b.h5");
    }
}
