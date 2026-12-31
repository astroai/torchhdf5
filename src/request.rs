//! Which elements somebody wants.

use std::borrow::Cow;
use std::ops::Range;

use crate::error::{Result, argument};
use crate::patch::Row;

/// Which elements somebody wants along an axis.
#[derive(Clone, Debug)]
pub enum Axis {
    Range {
        start: u64,
        step: u64,
        count: usize,
    },
    /// Any elements, see [`Axis::of`].
    List(List),
}

/// Elements in order, each with its place in the output. No two have the same place.
#[derive(Clone, Debug)]
pub struct List(pub(crate) Vec<(u64, usize)>);

impl std::ops::Deref for List {
    type Target = [(u64, usize)];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl Axis {
    /// These elements, in any order and as often as somebody wants them.
    pub fn of(elements: &[u64]) -> Axis {
        if let [start, rest @ ..] = elements {
            let step = rest.first().map_or(1, |next| next.saturating_sub(*start));
            if step > 0
                && elements.iter().enumerate().all(|(i, &element)| Some(element) == start.checked_add(i as u64 * step))
            {
                return Axis::Range { start: *start, step, count: elements.len() };
            }
        }
        let mut list: Vec<(u64, usize)> = elements.iter().copied().zip(0..).collect();
        if !list.is_sorted() {
            list.sort_unstable();
        }
        Axis::List(List(list))
    }

    pub fn count(&self) -> usize {
        match self {
            Axis::Range { count, .. } => *count,
            Axis::List(list) => list.len(),
        }
    }

    pub(crate) fn is_inside(&self, length: u64) -> bool {
        match self {
            Axis::Range { count: 0, .. } => true,
            Axis::Range { step: 0, .. } => false,
            Axis::Range { start, step, count } => {
                let last = (*count as u64 - 1).checked_mul(*step).and_then(|last| last.checked_add(*start));
                last.is_some_and(|last| last < length)
            }
            Axis::List(list) => list.last().is_none_or(|last| last.0 < length),
        }
    }

    /// It does not touch more chunks of this length than that.
    pub(crate) fn most_chunks(&self, chunk: u64) -> u64 {
        match self {
            Axis::Range { step, count, .. } => {
                (*count as u64).min((*count as u64).saturating_mul(*step).div_ceil(chunk).saturating_add(1))
            }
            Axis::List(list) => list.len() as u64,
        }
    }

    /// The chunks of this length that it touches, and which of its elements are in each of them.
    pub(crate) fn split(&self, chunk: u64) -> (Vec<u64>, Vec<Range<usize>>) {
        let (mut cells, mut parts) = (vec![], vec![]);
        let mut at = 0;
        while at < self.count() {
            let (cell, end) = match self {
                Axis::Range { start, step, count } => {
                    let first = start + at as u64 * step;
                    let cell = first / chunk;
                    let left = (cell + 1) * chunk - first;
                    (cell, (*count as u64).min(at as u64 + left.div_ceil(*step)) as usize)
                }
                Axis::List(list) => {
                    let cell = list[at].0 / chunk;
                    let end = at + list[at..].partition_point(|element| element.0 / chunk == cell);
                    (cell, end)
                }
            };
            cells.push(cell);
            parts.push(at..end);
            at = end;
        }
        (cells, parts)
    }
}

/// A box of a dataset, or many boxes of the same shape that begin at different places of the first axis.
///
/// The output has its first element at `base`, and the next one along each axis `steps` elements further on. Boxes that
/// are read at the same time have no place of the output in common.
#[derive(Clone, Debug)]
pub struct Request {
    pub(crate) axes: Vec<Axis>,
    pub(crate) base: usize,
    pub(crate) steps: Vec<usize>,
    /// If there are many, each is `axes` so many elements further on, and so many boxes are before it in the output. They
    /// are in the order of the dataset, and can have elements in common.
    pub(crate) starts: Option<Vec<(u64, usize)>>,
}

impl Request {
    /// A box that fills the whole output.
    pub fn new(axes: Vec<Axis>) -> Self {
        let mut steps = vec![1; axes.len()];
        for axis in (1..axes.len()).rev() {
            steps[axis - 1] = steps[axis] * axes[axis].count();
        }
        Request { axes, base: 0, steps, starts: None }
    }

    /// So many rows from each of these places on, one piece after the other. On the other axes, all of them want the same.
    /// For very many pieces, this takes much less memory and time than a request for each.
    pub fn of_pieces(starts: Vec<u64>, rows: usize, inner: Vec<Axis>) -> Self {
        let mut starts: Vec<(u64, usize)> = starts.into_iter().zip(0..).collect();
        if !starts.is_sorted() {
            starts.sort_unstable();
        }
        let mut axes = inner;
        axes.insert(0, Axis::Range { start: 0, step: 1, count: rows });
        Request { starts: Some(starts), ..Request::new(axes) }
    }

    pub fn count(&self) -> usize {
        self.of_each() * self.starts.as_ref().map_or(1, Vec::len)
    }

    /// The elements of each box.
    fn of_each(&self) -> usize {
        self.axes.iter().map(Axis::count).product()
    }

    pub(crate) fn is_inside(&self, shape: &[u64]) -> bool {
        let last = match &self.starts {
            None => 0,
            Some(starts) => match starts.last() {
                None => return true,
                Some(last) => last.0,
            },
        };
        let lengths = shape.iter().enumerate().map(|(axis, &length)| match axis {
            0 => length.checked_sub(last),
            _ => Some(length),
        });
        self.axes.iter().zip(lengths).all(|(axis, length)| length.is_some_and(|length| axis.is_inside(length)))
    }

    /// The box that begins there, if there are many.
    pub(crate) fn piece(&self, (start, place): (u64, usize)) -> Request {
        let mut axes = self.axes.clone();
        if let Some(Axis::Range { start: first, .. }) = axes.first_mut() {
            *first += start;
        }
        Request { axes, base: self.base + place * self.of_each(), steps: self.steps.clone(), starts: None }
    }

    /// Adds each box as a row, if its elements are next to each other in an array of this shape, and in the output as well.
    pub(crate) fn rows(&self, shape: &[u64], rows: &mut Vec<Row>) -> bool {
        let Some(row) = self.only_row(shape) else { return false };
        let Some(starts) = &self.starts else {
            rows.push(row);
            return true;
        };
        let inner = shape[1..].iter().product::<u64>() as usize;
        rows.extend(starts.iter().map(|&(start, place)| Row {
            from: row.from + start as usize * inner,
            to: row.to + place * row.count,
            ..row
        }));
        true
    }

    /// The first box as a row.
    fn only_row(&self, shape: &[u64]) -> Option<Row> {
        let (mut from, mut run, mut inner) = (0, 1, 1);
        for ((axis, &length), &to) in self.axes.iter().zip(shape).zip(&self.steps).rev() {
            let &Axis::Range { start, step, count } = axis else { return None };
            from += start as usize * inner;
            if count != 1 {
                if (step, run, run) != (1, inner, to) {
                    return None;
                }
                run *= count;
            }
            inner *= length as usize;
        }
        Some(Row { from, step: 1, count: run, to: self.base })
    }
}

/// The same boxes, with a request for each.
pub fn apart(requests: &[Request]) -> Cow<'_, [Request]> {
    if requests.iter().all(|request| request.starts.is_none()) {
        return Cow::Borrowed(requests);
    }
    let mut boxes = vec![];
    for request in requests {
        match &request.starts {
            None => boxes.push(request.clone()),
            Some(starts) => boxes.extend(starts.iter().map(|&start| request.piece(start))),
        }
    }
    Cow::Owned(boxes)
}

/// Puts boxes one after the other into the output, which has room for so many elements.
pub fn in_a_row(requests: &[Request], room: usize) -> Result<Cow<'_, [Request]>> {
    let mut all = 0usize;
    let mut placed = Cow::Borrowed(requests);
    for (i, request) in requests.iter().enumerate() {
        if request.base != all {
            placed.to_mut()[i].base = all;
        }
        let boxes = request.starts.as_ref().map_or(1, Vec::len);
        let count = request.axes.iter().try_fold(boxes, |count, axis| count.checked_mul(axis.count()));
        all = count.and_then(|count| all.checked_add(count)).unwrap_or(usize::MAX);
    }
    if all != room {
        return argument(format!("there is room for {room} elements, and the selection has {all}"));
    }
    Ok(placed)
}
