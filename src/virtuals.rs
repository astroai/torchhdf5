//! Virtual datasets, whose elements are in other datasets, mostly of other files.

mod forms;
pub mod new;

use std::borrow::Cow;
use std::ops::Range;

use crate::cursor::{Cursor, Sizes};
use crate::error::{Result, damaged, unsupported};
use crate::request::{Axis, List, Request};
use crate::store::check;

/// Elements along one axis: blocks of `block` elements, which begin `stride` elements apart. None has no end.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Slab {
    start: u64,
    stride: u64,
    count: Option<u64>,
    block: Option<u64>,
}

/// The first element and the number of elements along each axis.
pub type Block = Vec<(u64, u64)>;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Selection {
    Nothing,
    All,
    Slabs(Vec<Slab>),
    /// Blocks that no single slab for each axis can describe. No two have an element in common.
    Blocks(Vec<Block>),
}

/// Some elements of the virtual dataset, and the elements of another dataset that they are.
#[derive(Clone, Debug, Hash)]
pub struct Mapping {
    pub file: String,
    pub path: String,
    pub source: Selection,
    pub here: Selection,
}

/// Whether a name has a "%b" in it. Two "%" are one that is meant.
fn is_numbered(name: &str) -> bool {
    name.split("%%").any(|part| part.contains("%b"))
}

/// The name that is meant, with a number for each "%b" if there is one.
fn named(name: &str, number: Option<u64>) -> Cow<'_, str> {
    if !name.contains('%') {
        return name.into();
    }
    let put = |part: &str| number.map_or_else(|| part.to_string(), |number| part.replace("%b", &number.to_string()));
    name.split("%%").map(put).collect::<Vec<_>>().join("%").into()
}

/// Most real files have fewer mappings than this. More would take more memory than a damaged file should get.
const MOST_MAPPINGS: u64 = 1 << 24;

impl Mapping {
    /// All mappings, from an object in the heap of the file.
    pub fn parse(bytes: &[u8], sizes: Sizes) -> Result<Vec<Mapping>> {
        check(bytes)?;
        let mut cursor = Cursor::new(&bytes[..bytes.len() - 4]);
        let (version, count) = (cursor.u8()?, cursor.length(sizes)?);
        if version > 1 {
            return unsupported(format!("version {version} of virtual datasets is not known yet"));
        }
        if count > MOST_MAPPINGS {
            return damaged("a virtual dataset has too many parts");
        }
        let mut mappings: Vec<Mapping> = vec![];
        for _ in 0..count {
            let flags = if version == 1 { cursor.u8()? } else { 0 };
            let mut name = |bit: u8, known: fn(&Mapping) -> &String| {
                if flags & bit == 0 {
                    return cursor.text();
                }
                let other = usize::try_from(cursor.length(sizes)?).ok().and_then(|i| mappings.get(i));
                other
                    .map_or_else(|| damaged("a name of a virtual dataset is missing"), |other| Ok(known(other).clone()))
            };
            let file = if flags & 4 != 0 { ".".into() } else { name(1, |mapping| &mapping.file)? };
            let path = name(2, |mapping| &mapping.path)?;
            let (source, here) = (Selection::parse(&mut cursor)?, Selection::parse(&mut cursor)?);
            mappings.push(Mapping { file, path, source, here });
        }
        Ok(mappings)
    }

    /// Whether the names of the file or the dataset have a number that counts the blocks along an axis without end.
    pub fn is_numbered(&self) -> bool {
        is_numbered(&self.file) || is_numbered(&self.path)
    }

    /// The mapping with the names that are meant, if they have no numbers.
    pub fn plain(self) -> Mapping {
        Mapping { file: named(&self.file, None).into(), path: named(&self.path, None).into(), ..self }
    }

    /// The mapping of one block of such a series.
    pub fn numbered(&self, i: u64) -> Mapping {
        let mut here = self.here.clone();
        if let Selection::Slabs(slabs) = &mut here {
            for slab in slabs.iter_mut().filter(|slab| slab.count.is_none()) {
                slab.start = slab.start.saturating_add(i.saturating_mul(slab.stride));
                slab.count = Some(1);
            }
        }
        let put = |name| named(name, Some(i)).into();
        Mapping { file: put(&self.file), path: put(&self.path), source: self.source.clone(), here }
    }

    /// How long an axis without end is, and which one it is, if its other dataset has this shape.
    pub fn end(&self, source_shape: &[u64]) -> Option<(usize, u64)> {
        let (Selection::Slabs(source), Selection::Slabs(here)) = (&self.source, &self.here) else { return None };
        let axis = here.iter().position(Slab::is_endless)?;
        let source_axis = source.iter().position(Slab::is_endless)?;
        let count = source[source_axis].len(*source_shape.get(source_axis)?);
        Some((axis, here[axis].end_of(count)))
    }

    /// Where a block of such a series ends, and on which axis.
    pub fn block_end(&self, i: u64) -> Option<(usize, u64)> {
        let Selection::Slabs(slabs) = &self.here else { return None };
        let axis = slabs.iter().position(Slab::is_endless)?;
        let Slab { start, stride, block, .. } = slabs[axis];
        Some((axis, i.checked_mul(stride)?.checked_add(start)?.checked_add(block?)?))
    }

    /// Where the elements end that are planned for it along an axis, if they have an end.
    pub fn planned_end(&self, axis: usize) -> u64 {
        match &self.here {
            Selection::Slabs(slabs) => slabs.get(axis).filter(|slab| !slab.is_endless()).map_or(0, Slab::limit),
            Selection::Blocks(blocks) => {
                blocks.iter().filter_map(|block| block.get(axis)).map(|side| side.0 + side.1).max().unwrap_or(0)
            }
            Selection::Nothing | Selection::All => 0,
        }
    }

    /// Whether a box can want something of it. It is quicker to ask this than to open the other dataset.
    pub fn touches(&self, request: &Request) -> bool {
        match &self.here {
            Selection::Nothing => false,
            Selection::All => true,
            Selection::Slabs(slabs) => touch(slabs.iter().map(|slab| (slab.start, slab.limit())), request),
            Selection::Blocks(blocks) => {
                blocks.iter().any(|block| touch(block.iter().map(|&(start, len)| (start, start + len)), request))
            }
        }
    }

    /// What of the other dataset goes to these boxes of this one.
    pub fn requests(&self, requests: &[Request], shape: &[u64], source_shape: &[u64]) -> Result<Vec<Request>> {
        assert!(requests.iter().all(|request| request.starts.is_none()), "this is for single boxes");
        if self.here == Selection::Nothing || self.source == Selection::Nothing {
            return Ok(vec![]);
        }
        let has_axes = |selection: &Selection, shape: &[u64]| selection.axes().is_none_or(|axes| axes == shape.len());
        if !has_axes(&self.here, shape) || !has_axes(&self.source, source_shape) {
            return damaged("a part of a virtual dataset has another number of axes");
        }
        let mut found = vec![];
        if let (Some(here), Some(source)) = (self.here.slabs(shape), self.source.slabs(source_shape))
            && let Some(axes) = Axes::of(&here, &source, self.source == Selection::All)
        {
            requests.iter().for_each(|request| axes.add(request, &here, &source, source_shape, &mut found));
            return Ok(found);
        }
        forms::each((&self.here, shape), (&self.source, source_shape), |here, source| {
            // Boxes that belong together always fit.
            let Some(axes) = Axes::of(here, source, false) else { return };
            for request in requests {
                if touch(here.iter().map(|slab| (slab.start, slab.limit())), request) {
                    axes.add(request, here, source, source_shape, &mut found);
                }
            }
        })?;
        Ok(found)
    }
}

/// Whether a box can want something between these ends of each axis.
fn touch(ends: impl Iterator<Item = (u64, u64)>, request: &Request) -> bool {
    ends.zip(&request.axes).all(|((start, end), axis)| {
        let (first, last) = match axis {
            Axis::Range { count: 0, .. } => return false,
            Axis::Range { start, step, count } => (*start, start + (*count as u64 - 1) * step),
            Axis::List(list) => match (list.first(), list.last()) {
                (Some(first), Some(last)) => (first.0, last.0),
                _ => return false,
            },
        };
        start <= last && first < end
    })
}

/// Which axes of two sides belong together. Those of length 1 can be on one side only. All others have to be the same, one
/// by one.
struct Axes {
    long: Vec<(usize, usize)>,
    here_short: Vec<usize>,
    source_short: Vec<usize>,
}

impl Axes {
    /// None if they do not fit. `is_whole` says that the source is all of a dataset.
    fn of(here: &[Slab], source: &[Slab], is_whole: bool) -> Option<Self> {
        let long = |slabs: &[Slab]| (0..slabs.len()).partition::<Vec<_>, _>(|&axis| slabs[axis].plan() != Some(1));
        let ((here_long, here_short), (source_long, source_short)) = (long(here), long(source));
        let fits = |(i, (&one, &other)): (usize, (&usize, &usize))| {
            // The other dataset may have grown since, on its first axis. Its new elements have no place here.
            let has_grown = i == 0 && is_whole && source[other].plan() > here[one].plan();
            here[one].plan() == source[other].plan() || has_grown
        };
        if here_long.len() != source_long.len() || !here_long.iter().zip(&source_long).enumerate().all(fits) {
            return None;
        }
        Some(Self { long: here_long.into_iter().zip(source_long).collect(), here_short, source_short })
    }

    /// Adds what of the other dataset goes to a box.
    fn add(&self, request: &Request, here: &[Slab], source: &[Slab], source_shape: &[u64], found: &mut Vec<Request>) {
        let mut requests = vec![Request {
            axes: source.iter().map(|slab| Axis::Range { start: slab.start, step: 1, count: 1 }).collect(),
            base: request.base,
            steps: vec![0; source.len()],
            starts: None,
        }];
        if self.source_short.iter().any(|&axis| source[axis].start >= source_shape[axis]) {
            return;
        }
        for &axis in &self.here_short {
            // The same elements go to every place where somebody wants them.
            let places = places(&request.axes[axis], here[axis].start);
            requests = requests
                .iter()
                .flat_map(|made| {
                    places.iter().map(|place| Request { base: made.base + place * request.steps[axis], ..made.clone() })
                })
                .collect();
        }
        for &(here_axis, source_axis) in &self.long {
            let step = request.steps[here_axis];
            let (axis, first) =
                overlap(&request.axes[here_axis], &here[here_axis], &source[source_axis], source_shape[source_axis]);
            if axis.count() == 0 {
                return;
            }
            for request in &mut requests {
                request.base += first * step;
                request.axes[source_axis] = axis.clone();
                request.steps[source_axis] = step;
            }
        }
        found.append(&mut requests);
    }
}

/// Whether no element can be in two of them. More than so many are not compared one by one.
pub fn are_apart(mappings: &[Mapping]) -> bool {
    let slabs = |mapping: &Mapping| match &mapping.here {
        Selection::Slabs(slabs) => Some(slabs.iter().map(|slab| (slab.start, slab.limit())).collect::<Vec<_>>()),
        _ => None,
    };
    let Some(mut boxes) = mappings.iter().map(slabs).collect::<Option<Vec<_>>>() else { return mappings.len() == 1 };
    // Mostly they follow each other on one axis.
    let axes = boxes.first().map_or(0, Vec::len);
    if boxes.iter().any(|sides| sides.len() != axes) {
        return false;
    }
    for axis in 0..axes {
        boxes.sort_by_key(|sides| sides[axis]);
        if boxes.windows(2).all(|pair| pair[0][axis].1 <= pair[1][axis].0) {
            return true;
        }
    }
    let is_apart =
        |one: &[(u64, u64)], other: &[(u64, u64)]| one.iter().zip(other).any(|(a, b)| a.1 <= b.0 || b.1 <= a.0);
    boxes.len() <= 1024 && (1..boxes.len()).all(|i| boxes[..i].iter().all(|other| is_apart(&boxes[i], other)))
}

/// Where an axis wants this element.
fn places(axis: &Axis, element: u64) -> Vec<usize> {
    match axis {
        Axis::Range { start, step, count } => {
            let place =
                element.checked_sub(*start).filter(|distance| distance % step == 0).map(|distance| distance / step);
            place.filter(|&place| place < *count as u64).map(|place| place as usize).into_iter().collect()
        }
        Axis::List(list) => {
            let first = list.partition_point(|known| known.0 < element);
            list[first..].iter().take_while(|known| known.0 == element).map(|known| known.1).collect()
        }
    }
}

/// The wanted elements that are in `here`, as elements of the other dataset, and the place of the first one.
fn overlap(wanted: &Axis, here: &Slab, source: &Slab, length: u64) -> (Axis, usize) {
    let count = source.len(length);
    if let (Axis::Range { start, step, count: wanted }, true, true) = (wanted, here.is_plain(), source.is_plain()) {
        // The elements from `here.start` on, as many as there are in the other dataset.
        let count = count.min(here.len(u64::MAX));
        let first = here.start.saturating_sub(*start).div_ceil(*step);
        let end = here.start.saturating_add(count).saturating_sub(*start).div_ceil(*step).min(*wanted as u64);
        if first >= end {
            return (Axis::List(List(vec![])), 0);
        }
        let start = source.start + (start + first * step - here.start);
        return (Axis::Range { start, step: *step, count: (end - first) as usize }, first as usize);
    }
    let find = |element: u64| here.find(element).filter(|&i| i < count).map(|i| source.at(i));
    let list = match wanted {
        Axis::Range { start, step, count } => {
            (0..*count).filter_map(|i| Some((find(start + i as u64 * step)?, i))).collect()
        }
        Axis::List(list) => list.iter().filter_map(|&(element, place)| Some((find(element)?, place))).collect(),
    };
    (Axis::List(List(list)), 0)
}

impl Slab {
    /// Elements next to each other.
    fn block(start: u64, len: u64) -> Self {
        Slab { start, stride: len, count: Some(1), block: Some(len) }
    }

    fn is_endless(&self) -> bool {
        self.count.is_none() || self.block.is_none()
    }

    /// All of its elements come before this one.
    fn limit(&self) -> u64 {
        match (self.count, self.block) {
            (Some(count), Some(block)) => self.start + (count - 1) * self.stride + block,
            _ => u64::MAX,
        }
    }

    /// How many elements it has if the axis is long enough, or None if it goes on without end.
    fn plan(&self) -> Option<u64> {
        Some(self.count?.saturating_mul(self.block?))
    }

    /// Whether its elements are next to each other.
    fn is_plain(&self) -> bool {
        self.count == Some(1) || self.block.is_none() || self.block == Some(self.stride)
    }

    /// Its blocks, or a single one if they are next to each other. None if there are too many of them, or if they have no
    /// end.
    fn pieces(&self) -> Option<Block> {
        let (count, block) = (self.count?, self.block?);
        if self.is_plain() {
            return Some(vec![(self.start, count * block)]);
        }
        (count <= MOST_BOXES).then(|| (0..count).map(|i| (self.start + i * self.stride, block)).collect())
    }

    /// How many elements it has on an axis of this length.
    fn len(&self, length: u64) -> u64 {
        let there = length.saturating_sub(self.start);
        let Some(block) = self.block else { return there };
        let blocks = (there / self.stride).min(self.count.unwrap_or(u64::MAX));
        let more =
            if self.count.is_none_or(|count| blocks < count) { (there - blocks * self.stride).min(block) } else { 0 };
        blocks.saturating_mul(block).saturating_add(more)
    }

    /// The element with this number.
    fn at(&self, i: u64) -> u64 {
        let block = self.block.unwrap_or(u64::MAX);
        (i / block).saturating_mul(self.stride).saturating_add(self.start).saturating_add(i % block)
    }

    /// The number of an element.
    fn find(&self, element: u64) -> Option<u64> {
        let distance = element.checked_sub(self.start)?;
        let Some(block) = self.block else { return Some(distance) };
        let (number, inside) = (distance / self.stride, distance % self.stride);
        (inside < block && self.count.is_none_or(|count| number < count)).then(|| number * block + inside)
    }

    /// Where it ends if it has so many elements.
    fn end_of(&self, count: u64) -> u64 {
        if count == 0 { 0 } else { self.at(count - 1).saturating_add(1) }
    }
}

/// How a selection is written.
enum Form {
    Nothing,
    All,
    Points { axes: usize, bytes: usize },
    Regular { axes: usize, bytes: usize },
    Blocks { axes: usize, bytes: usize },
}

impl Form {
    fn parse(cursor: &mut Cursor<'_>) -> Result<Form> {
        let (kind, version) = (cursor.u32()?, cursor.u32()?);
        let (is_regular, bytes) = match (kind, version) {
            (0 | 3, _) => {
                cursor.skip(8)?;
                return Ok(if kind == 0 { Form::Nothing } else { Form::All });
            }
            (1 | 2, 1) => {
                cursor.skip(8)?;
                (false, 4)
            }
            (1, 2) => (false, usize::from(cursor.u8()?)),
            (2, 2) => {
                let flags = cursor.u8()?;
                cursor.skip(4)?;
                (flags & 1 != 0, 8)
            }
            (2, 3) => (cursor.u8()? & 1 != 0, usize::from(cursor.u8()?)),
            _ => return unsupported(format!("version {version} of selections of the kind {kind} is not known yet")),
        };
        let axes = cursor.u32()? as usize;
        if ![2, 4, 8].contains(&bytes) || !(1..=32).contains(&axes) {
            return damaged("a selection has impossible sizes");
        }
        Ok(match kind {
            1 => Form::Points { axes, bytes },
            _ if is_regular => Form::Regular { axes, bytes },
            _ => Form::Blocks { axes, bytes },
        })
    }
}

/// Blocks one by one, each with its start and its length on each axis.
fn corners(cursor: &mut Cursor<'_>, axes: usize, bytes: usize) -> Result<Vec<Block>> {
    let count = cursor.uint(bytes)?;
    if count == 0 || count.saturating_mul(2 * (axes * bytes) as u64) > cursor.left() as u64 {
        return damaged("a selection has impossible sizes");
    }
    let mut blocks = vec![];
    for _ in 0..count {
        let starts = (0..axes).map(|_| cursor.uint(bytes)).collect::<Result<Vec<_>>>()?;
        let mut block = vec![];
        for start in starts {
            let end = cursor.uint(bytes)?;
            if end < start || end >= 1 << 62 {
                return damaged("a selection has impossible sizes");
            }
            block.push((start, end - start + 1));
        }
        blocks.push(block);
    }
    Ok(blocks)
}

/// More boxes than this are not listed one by one.
const MOST_BOXES: u64 = 1 << 20;

/// The boxes of a selection, each with its elements on each axis. None stands for the whole dataset.
pub fn boxes(bytes: &[u8]) -> Result<Option<Vec<Vec<Range<u64>>>>> {
    let mut cursor = Cursor::new(bytes);
    let range = |(start, len): (u64, u64)| start..start.saturating_add(len);
    match Form::parse(&mut cursor)? {
        Form::Nothing => Ok(Some(vec![])),
        Form::All => Ok(None),
        Form::Points { axes, bytes } => {
            let count = cursor.uint(bytes)?;
            if count.saturating_mul((axes * bytes) as u64) > cursor.left() as u64 {
                return damaged("a selection has impossible sizes");
            }
            let mut point = || (0..axes).map(|_| Ok(range((cursor.uint(bytes)?, 1)))).collect::<Result<_>>();
            Ok(Some((0..count).map(|_| point()).collect::<Result<_>>()?))
        }
        Form::Blocks { axes, bytes } => {
            let blocks = corners(&mut cursor, axes, bytes)?;
            Ok(Some(blocks.into_iter().map(|block| block.into_iter().map(range).collect()).collect()))
        }
        Form::Regular { axes, bytes } => {
            let Selection::Slabs(slabs) = Selection::regular(&mut cursor, axes, bytes)? else { return Ok(None) };
            let count = slabs.iter().try_fold(1u64, |all, slab| all.checked_mul(slab.count?));
            if count.is_none_or(|count| count > MOST_BOXES) {
                return unsupported("a reference to a region with so many parts");
            }
            let mut boxes = vec![vec![]];
            for slab in &slabs {
                let starts = (0..slab.count.unwrap_or(0)).map(|i| slab.start + i * slab.stride);
                let sides: Vec<_> = starts.map(|start| range((start, slab.block.unwrap_or(u64::MAX)))).collect();
                let add = |(made, side): (&Vec<Range<u64>>, &Range<u64>)| made.iter().chain([side]).cloned().collect();
                boxes = boxes.iter().flat_map(|made| sides.iter().map(move |side| (made, side))).map(add).collect();
            }
            Ok(Some(boxes))
        }
    }
}

impl Selection {
    /// Whether it goes on without end along an axis.
    pub fn has_no_end(&self) -> bool {
        matches!(self, Selection::Slabs(slabs) if slabs.iter().any(Slab::is_endless))
    }

    /// How many axes its dataset has, if it says that.
    fn axes(&self) -> Option<usize> {
        match self {
            Selection::Nothing | Selection::All => None,
            Selection::Slabs(slabs) => Some(slabs.len()),
            Selection::Blocks(blocks) => blocks.first().map(Vec::len),
        }
    }

    /// One slab for each axis, or None if there are no such ones.
    fn slabs(&self, shape: &[u64]) -> Option<Vec<Slab>> {
        match self {
            Selection::Nothing | Selection::Blocks(_) => None,
            Selection::Slabs(slabs) => Some(slabs.clone()),
            Selection::All => Some(
                shape
                    .iter()
                    .map(|&length| Slab { start: 0, stride: length.max(1), count: Some(1), block: Some(length) })
                    .collect(),
            ),
        }
    }

    /// Boxes with some pieces along each axis, or None if it has no end.
    fn sides(&self, shape: &[u64]) -> Option<Vec<Vec<Block>>> {
        let Selection::Blocks(blocks) = self else {
            let Some(slabs) = self.slabs(shape) else { return Some(vec![]) };
            return Some(vec![slabs.iter().map(Slab::pieces).collect::<Option<_>>()?]);
        };
        Some(blocks.iter().map(|block| block.iter().map(|&side| vec![side]).collect()).collect())
    }

    fn parse(cursor: &mut Cursor<'_>) -> Result<Selection> {
        match Form::parse(cursor)? {
            Form::Nothing => Ok(Selection::Nothing),
            Form::All => Ok(Selection::All),
            Form::Regular { axes, bytes } => Self::regular(cursor, axes, bytes),
            Form::Blocks { axes, bytes } => Self::blocks(corners(cursor, axes, bytes)?),
            // The HDF5 library neither writes nor reads them.
            Form::Points { .. } => unsupported("a virtual dataset with single points"),
        }
    }

    fn regular(cursor: &mut Cursor<'_>, axes: usize, bytes: usize) -> Result<Selection> {
        let mut slabs = vec![];
        for _ in 0..axes {
            let mut next = || cursor.uint(bytes);
            let (start, stride, count, block) = (next()?, next()?, next()?, next()?);
            let end = u64::MAX >> (64 - 8 * bytes);
            let finite = |number: u64| (number != end).then_some(number);
            let (count, block) = (finite(count), finite(block));
            // The distance to the next block means nothing if there is only one.
            let least = if count == Some(1) { block.unwrap_or(1) } else { 1 };
            let slab = Slab { start, stride: stride.max(least), count, block };
            slab.check()?;
            slabs.push(slab);
        }
        Ok(Selection::Slabs(slabs))
    }

    /// A list of blocks, which older versions of the format have in place of what repeats.
    fn blocks(blocks: Vec<Block>) -> Result<Selection> {
        let axes = blocks[0].len();
        let mut sides: Vec<Block> =
            (0..axes).map(|axis| blocks.iter().map(|one| one[axis]).collect()).collect();
        let count = blocks.len() as u64;
        for side in &mut sides {
            side.sort_unstable();
            side.dedup();
        }
        let is_grid = sides.iter().try_fold(1u64, |all, side| all.checked_mul(side.len() as u64)) == Some(count);
        let slab = |side: &Block| {
            let (start, block) = side[0];
            let stride = side.get(1).map_or(block, |next| next.0 - start);
            let is_even = side.iter().enumerate().all(|(i, &one)| one == (start + i as u64 * stride, block));
            is_even.then_some(Slab { start, stride, count: Some(side.len() as u64), block: Some(block) })
        };
        match sides.iter().map(slab).collect::<Option<Vec<_>>>() {
            Some(slabs) if is_grid => {
                slabs.iter().try_for_each(Slab::check)?;
                Ok(Selection::Slabs(slabs))
            }
            _ => Ok(Selection::Blocks(blocks)),
        }
    }
}

impl Slab {
    fn check(&self) -> Result<()> {
        let is_apart = self.count == Some(1) || self.block.is_none_or(|block| block <= self.stride);
        let last = self.count.unwrap_or(1).checked_mul(self.stride).and_then(|all| all.checked_add(self.start));
        let is_possible = self.count != Some(0)
            && self.block != Some(0)
            && last.and_then(|last| last.checked_add(self.block.unwrap_or(0))).is_some_and(|end| end < 1 << 62);
        if !is_apart || !is_possible {
            return damaged("a selection has impossible sizes");
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn elements_of_a_slab_have_numbers() {
        let slab = Slab { start: 3, stride: 5, count: Some(4), block: Some(2) };
        let elements: Vec<u64> = (0..8).map(|i| slab.at(i)).collect();
        assert_eq!(elements, [3, 4, 8, 9, 13, 14, 18, 19]);
        for length in 0..30 {
            assert_eq!(
                slab.len(length),
                elements.iter().filter(|&&element| element < length).count() as u64,
                "{length}"
            );
            assert_eq!(slab.find(length), elements.iter().position(|&element| element == length).map(|i| i as u64));
        }
        let endless = Slab { count: None, ..slab };
        assert_eq!((endless.len(29), endless.end_of(3), endless.end_of(0)), (11, 9, 0));
    }

    #[test]
    fn a_plain_part_is_the_same_as_a_list() {
        for (start, step, count) in [(0, 1, 30), (4, 3, 7), (12, 1, 2), (19, 1, 5), (0, 7, 4)] {
            let here = Slab { start: 5, stride: 9, count: Some(1), block: Some(9) };
            let source = Slab { start: 2, stride: 9, count: Some(1), block: Some(9) };
            for length in [0, 2, 3, 8, 11, 40] {
                let range = Axis::Range { start, step, count };
                let list = Axis::List(List((0..count).map(|i| (start + i as u64 * step, i)).collect()));
                let spread = |(axis, first): (Axis, usize)| match axis {
                    Axis::Range { start, step, count } => {
                        (0..count).map(|i| (start + i as u64 * step, first + i)).collect::<Vec<_>>()
                    }
                    Axis::List(list) => list.0,
                };
                assert_eq!(
                    spread(overlap(&range, &here, &source, length)),
                    spread(overlap(&list, &here, &source, length))
                );
            }
        }
    }

    #[test]
    fn names_can_have_numbers() {
        let slab = Slab { start: 10, stride: 4, count: None, block: Some(4) };
        let here = Selection::Slabs(vec![slab]);
        let mapping = Mapping { file: "a%b%%b.h5".into(), path: "/x".into(), source: Selection::All, here };
        let third = mapping.numbered(3);
        assert_eq!(third.file, "a3%b.h5");
        assert!(mapping.is_numbered() && !is_numbered("50%%b%.h5"));
        assert_eq!(named("50%%b%.h5", None), "50%b%.h5");
        assert_eq!(third.here, Selection::Slabs(vec![Slab { start: 22, stride: 4, count: Some(1), block: Some(4) }]));
    }
}
