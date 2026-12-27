//! What is wanted from one chunk, and where it goes.

use std::ops::Range;

use crate::canvas::Stride;
use crate::error::Result;
use crate::request::{Axis, Request};

/// The parts of a chunk that go to the output, on one axis.
#[derive(Clone, Copy, Debug)]
pub enum Leg<'a> {
    /// Elements at the same distance from each other, in the chunk and in the output.
    Even {
        count: usize,
        from: usize,
        to: usize,
    },
    List {
        list: &'a [(u64, usize)],
        start: u64,
        from: usize,
        to: usize,
    },
}

/// Elements of a chunk that are next to each other in the output.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    pub from: usize,
    /// Elements from one to the next in the chunk.
    pub step: usize,
    pub count: usize,
    pub to: usize,
}

/// Elements that are next to each other, and others like them.
#[derive(Clone, Copy, Debug)]
pub struct Pieces {
    /// The first element, and its place.
    pub from: usize,
    pub to: usize,
    pub len: usize,
    pub strides: [Stride; 3],
}

/// A box of a chunk, and where it goes.
#[derive(Clone, Debug)]
pub struct Patch<'a> {
    pub from: usize,
    pub to: usize,
    pub legs: Vec<Leg<'a>>,
}

impl<'a> Patch<'a> {
    pub fn new() -> Self {
        Patch { from: 0, to: 0, legs: vec![] }
    }

    /// Adds an axis in front of the others. `from` and `to` are the distances of neighbours on it.
    pub fn add(&mut self, axis: &'a Axis, part: &Range<usize>, chunk_start: u64, from: usize, to: usize) {
        if let Axis::List(list) = axis
            && part.len() == 1
        {
            let (element, place) = list[part.start];
            self.from += (element - chunk_start) as usize * from;
            self.to += place * to;
            return;
        }
        let leg = match axis {
            Axis::Range { start, step, .. } => {
                self.from += (start + part.start as u64 * step - chunk_start) as usize * from;
                self.to += part.start * to;
                if part.len() == 1 {
                    return;
                }
                let from = *step as usize * from;
                // Neighbours of this axis can continue what comes behind it.
                if let Some(Leg::Even { count, from: inner_from, to: inner_to }) = self.legs.first_mut()
                    && (*count * *inner_from, *count * *inner_to) == (from, to)
                {
                    *count *= part.len();
                    return;
                }
                Leg::Even { count: part.len(), from, to }
            }
            Axis::List(list) => Leg::List { list: &list[part.clone()], start: chunk_start, from, to },
        };
        self.legs.insert(0, leg);
    }

    /// Calls `work` with all rows, in the order of the chunk.
    pub fn rows(&self, work: &mut dyn FnMut(Row) -> Result<()>) -> Result<()> {
        fn walk(legs: &[Leg<'_>], row: Row, work: &mut dyn FnMut(Row) -> Result<()>) -> Result<()> {
            let Some((leg, inner)) = legs.split_first() else { return work(row) };
            match *leg {
                Leg::Even { count, from, to: 1 } if inner.is_empty() => work(Row { step: from, count, ..row }),
                Leg::Even { count, from, to } => (0..count)
                    .try_for_each(|i| walk(inner, Row { from: row.from + i * from, to: row.to + i * to, ..row }, work)),
                Leg::List { list, start, from, to } => list.iter().try_for_each(|&(element, place)| {
                    let from = row.from + (element - start) as usize * from;
                    walk(inner, Row { from, to: row.to + place * to, ..row }, work)
                }),
            }
        }
        walk(&self.legs, Row { from: self.from, step: 1, count: 1, to: self.to }, work)
    }

    /// The elements of a row.
    pub fn row(&self) -> usize {
        match self.legs.last() {
            Some(Leg::Even { count, to: 1, .. }) => *count,
            _ => 1,
        }
    }

    /// How many elements are next to each other in the chunk and in the output, and 0 if there are gaps between those of a
    /// row.
    pub fn run(&self) -> usize {
        match self.legs.last() {
            Some(Leg::Even { count, from: 1, to: 1 }) => *count,
            Some(Leg::Even { to: 1, .. }) => 0,
            _ => 1,
        }
    }

    /// How many elements it has, and the number of the last one in the chunk.
    pub fn extent(&self) -> (usize, usize) {
        self.legs.iter().fold((1, self.from), |(all, last), leg| match leg {
            Leg::Even { count, from, .. } => (all * count, last + (count - 1) * from),
            Leg::List { list, start, from, .. } => {
                let end = list.last().map_or(0, |(element, _)| (element - start) as usize);
                (all * list.len(), last + end * from)
            }
        })
    }

    /// Splits it into pieces of elements that are next to each other, in the chunk and in the output. A piece has one
    /// element if `is_long` says no to more.
    pub fn boxes(&self, is_long: impl Fn(usize) -> bool, work: &mut dyn FnMut(Pieces)) {
        fn walk(legs: &[Leg<'_>], pieces: Pieces, work: &mut dyn FnMut(Pieces)) {
            let Some((leg, inner)) = legs.split_first() else { return work(pieces) };
            let mut next = |from, to| {
                walk(inner, Pieces { from: pieces.from + from, to: pieces.to + to, ..pieces }, work);
            };
            match *leg {
                Leg::Even { count, from, to } => (0..count).for_each(|i| next(i * from, i * to)),
                Leg::List { list, start, from, to } => {
                    list.iter().for_each(|&(element, place)| next((element - start) as usize * from, place * to));
                }
            }
        }
        let (mut legs, mut len) = (&self.legs[..], 1);
        if let [outer @ .., Leg::Even { count, from: 1, to: 1 }] = legs
            && is_long(*count)
        {
            (legs, len) = (outer, *count);
        }
        let mut strides = [Stride { count: 1, from: 0, to: 0 }; 3];
        for stride in strides.iter_mut().rev() {
            let [outer @ .., Leg::Even { count, from, to }] = legs else { break };
            (legs, *stride) = (outer, Stride { count: *count, from: *from, to: *to });
        }
        walk(legs, Pieces { from: self.from, to: self.to, len, strides }, work);
    }

    /// The only row, if all of it is one, without gaps in the chunk.
    pub fn only_row(&self) -> Option<Row> {
        match self.legs[..] {
            [] => Some(Row { from: self.from, step: 1, count: 1, to: self.to }),
            [Leg::Even { count, from: 1, to: 1 }] => Some(Row { from: self.from, step: 1, count, to: self.to }),
            _ => None,
        }
    }
}

/// How the boxes that somebody wants lie on the chunks.
pub struct Grid<'a> {
    pub request: &'a Request,
    pub chunk: &'a [u64],
    /// For each axis: the chunks, and which elements are in each.
    pub cells: Vec<Vec<u64>>,
    pub parts: Vec<Vec<Range<usize>>>,
}

impl<'a> Grid<'a> {
    /// The request is for one box, see [`apart`](crate::request::apart).
    pub fn new(request: &'a Request, chunk: &'a [u64]) -> Self {
        assert!(request.starts.is_none(), "a grid is for one box");
        let (cells, parts) = request.axes.iter().zip(chunk).map(|(axis, &chunk)| axis.split(chunk)).unzip();
        Grid { request, chunk, cells, parts }
    }

    pub fn count(&self) -> usize {
        self.cells.iter().map(Vec::len).product()
    }

    /// The box of the chunk with this number, and calls `cell` with the number of the chunk on each axis.
    pub fn patch(&self, mut number: usize, mut cell: impl FnMut(usize, u64)) -> Patch<'a> {
        let mut patch = Patch::new();
        patch.to = self.request.base;
        let mut step = 1;
        for axis in (0..self.chunk.len()).rev() {
            let (cells, chunk) = (&self.cells[axis], self.chunk[axis]);
            let i = number % cells.len();
            number /= cells.len();
            cell(axis, cells[i]);
            patch.add(&self.request.axes[axis], &self.parts[axis][i], cells[i] * chunk, step, self.request.steps[axis]);
            step *= chunk as usize;
        }
        patch
    }
}
