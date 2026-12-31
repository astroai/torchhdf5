//! Parts of virtual datasets that are no regular blocks, or that have another shape than the data for them.
//!
//! The elements of both sides belong together in the order in which they lie in their datasets, the last axis first. So
//! both are cut into boxes with the same elements, and these are as easy to read as all other parts.

use super::{Block, MOST_BOXES, Selection, Slab};
use crate::error::{Result, damaged, unsupported};

/// The first element of a row, or of a piece of one, and how many there are. Elements have numbers in their order.
type Run = (u64, u64);

/// The same elements on both sides.
#[derive(Clone, Debug, PartialEq)]
struct Pair {
    here: Block,
    there: Block,
}

/// So many boxes wait for a neighbour. More of them would find one in no real file.
const WAITING: usize = 64;

/// Calls `take` with boxes of both sides that have the same elements, until there are none left. These sides are the shapes
/// of both datasets.
pub fn each(
    (here, shape): (&Selection, &[u64]),
    (there, there_shape): (&Selection, &[u64]),
    mut take: impl FnMut(&[Slab], &[Slab]),
) -> Result<()> {
    let (ours, our_sides) = runs(here, shape)?;
    let (theirs, their_sides) = runs(there, there_shape)?;
    let count = |runs: &[Run]| runs.iter().try_fold(0u64, |all, run| all.checked_add(run.1));
    // The other dataset may have grown since, and its new elements have no place here.
    let has_grown = *there == Selection::All && count(&theirs) > count(&ours);
    if count(&ours) != count(&theirs) && !has_grown {
        return damaged("a part of a virtual dataset has another number of elements than the data for it");
    }
    let slabs = |block: &Block| block.iter().map(|&(start, len)| Slab::block(start, len)).collect::<Vec<_>>();
    let mut give = |pair: Pair| take(&slabs(&pair.here), &slabs(&pair.there));
    let mut waiting: Vec<Pair> = vec![];
    let (mut other, mut used) = (0, 0);
    for &(start, len) in &ours {
        let mut done = 0;
        while done < len {
            let run = theirs[other];
            let more = (len - done).min(run.1 - used);
            let mut last = Pair {
                here: place((start + done, more), &our_sides),
                there: place((run.0 + used, more), &their_sides),
            };
            (done, used) = (done + more, used + more);
            if used == run.1 {
                (other, used) = (other + 1, 0);
            }
            while let Some(both) = waiting.last().and_then(|before| before.with(&last)) {
                waiting.pop();
                last = both;
            }
            waiting.push(last);
            if waiting.len() > WAITING {
                give(waiting.remove(0));
            }
        }
    }
    waiting.into_iter().for_each(give);
    Ok(())
}

impl Pair {
    /// Both as one, if the other one comes right behind it on both sides.
    fn with(&self, next: &Pair) -> Option<Pair> {
        let pair = Pair { here: joined(&self.here, &next.here)?, there: joined(&self.there, &next.there)? };
        let long = |block: &Block| block.iter().map(|side| side.1).filter(|&len| len != 1).collect::<Vec<_>>();
        (long(&pair.here) == long(&pair.there)).then_some(pair)
    }
}

/// Two blocks as one, if they differ on one axis only, where the second one follows the first one, and if no axis before
/// that one has several elements.
fn joined(one: &Block, next: &Block) -> Option<Block> {
    let axis = one.iter().zip(next).position(|(one, next)| one != next)?;
    let ((start, len), (follows, more)) = (one[axis], next[axis]);
    let is_first = one[..axis].iter().all(|side| side.1 == 1);
    if !is_first || start + len != follows || one[axis + 1..] != next[axis + 1..] {
        return None;
    }
    let mut both = one.clone();
    both[axis].1 = len + more;
    Some(both)
}

/// Where a run is in a dataset with these sides.
fn place((start, len): Run, sides: &[u64]) -> Block {
    let mut left = start;
    let mut block: Block = sides.iter().map(|_| (0, 1)).collect();
    for (place, side) in block.iter_mut().zip(sides).rev() {
        place.0 = left % side;
        left /= side;
    }
    if let Some(last) = block.last_mut() {
        last.1 = len;
    }
    block
}

/// The rows of a selection in their order, and the sides of the box that has the numbers. It is as large as the dataset, or
/// larger if the selection goes beyond that.
fn runs(selection: &Selection, shape: &[u64]) -> Result<(Vec<Run>, Vec<u64>)> {
    let Some(blocks) = selection.sides(shape) else {
        return unsupported("a part of a virtual dataset that has no end, and another shape than the data for it");
    };
    let mut sides: Vec<u64> = shape.iter().map(|&length| length.max(1)).collect();
    for block in &blocks {
        for (side, pieces) in sides.iter_mut().zip(block) {
            *side = pieces.last().map_or(*side, |last| last.0 + last.1).max(*side);
        }
    }
    if sides.iter().try_fold(1u64, |all, &side| all.checked_mul(side)).is_none() {
        return damaged("a selection has impossible sizes");
    }
    let mut runs: Vec<Run> = vec![];
    for block in blocks {
        let Some((last, outer)) = block.split_last() else { return Ok((vec![(0, 1)], sides)) };
        let rows = outer.iter().map(|pieces| pieces.iter().map(|piece| piece.1).sum::<u64>());
        let count = rows.fold(last.len() as u64, u64::saturating_mul);
        if count.saturating_add(runs.len() as u64) > MOST_BOXES {
            return unsupported("a part of a virtual dataset with so many rows that are no regular blocks");
        }
        let mut starts = vec![0u64];
        for (pieces, side) in outer.iter().zip(&sides) {
            let places = || pieces.iter().flat_map(|&(start, len)| start..start + len);
            starts = starts.iter().flat_map(|start| places().map(move |place| start * side + place)).collect();
        }
        let width = sides[sides.len() - 1];
        runs.extend(starts.iter().flat_map(|row| last.iter().map(move |&(start, len)| (row * width + start, len))));
    }
    runs.sort_unstable();
    if runs.windows(2).any(|pair| pair[0].0 + pair[0].1 > pair[1].0) {
        return damaged("two blocks of a selection have the same elements");
    }
    Ok((runs, sides))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pairs of elements, from the boxes that belong together.
    fn elements(here: (&Selection, &[u64]), there: (&Selection, &[u64])) -> (Vec<[u64; 2]>, usize) {
        let (mut all, mut boxes) = (vec![], 0);
        let numbers = |slabs: &[Slab], shape: &[u64]| {
            let mut numbers = vec![0];
            for (slab, side) in slabs.iter().zip(shape) {
                let places = || (0..slab.plan().unwrap()).map(|i| slab.at(i));
                numbers = numbers.iter().flat_map(|number| places().map(move |place| number * side + place)).collect();
            }
            numbers
        };
        each(here, there, |ours, theirs| {
            let (ours, theirs) = (numbers(ours, here.1), numbers(theirs, there.1));
            assert_eq!(ours.len(), theirs.len());
            all.extend(ours.into_iter().zip(theirs).map(|(one, other)| [one, other]));
            boxes += 1;
        })
        .unwrap();
        all.sort_unstable();
        (all, boxes)
    }

    #[test]
    fn elements_belong_together_in_their_order() {
        let corner = Selection::Blocks(vec![vec![(0, 2), (0, 3)], vec![(2, 2), (0, 5)]]);
        let (found, boxes) = elements((&corner, &[6, 10]), (&corner, &[6, 10]));
        assert!(found.iter().all(|[one, other]| one == other) && found.len() == 16 && boxes == 2, "{boxes}");
        // A row becomes an image.
        let image = Selection::Slabs(vec![Slab::block(1, 4), Slab::block(2, 6)]);
        let row = Selection::Slabs(vec![Slab::block(10, 24)]);
        let (found, boxes) = elements((&image, &[6, 10]), (&row, &[100]));
        let expected: Vec<_> = (0..24).map(|i| [(1 + i / 6) * 10 + 2 + i % 6, 10 + i]).collect();
        assert_eq!((found, boxes), (expected, 4));
        // Boxes with three axes stay whole, and one with a new row does not go with them.
        let room = Selection::Blocks(vec![vec![(0, 3), (1, 4), (2, 5)], vec![(3, 1), (1, 1), (2, 5)]]);
        let (found, boxes) = elements((&room, &[4, 6, 8]), (&room, &[4, 6, 8]));
        assert_eq!((found.len(), boxes), (65, 2));
        let whole = Selection::All;
        let (found, boxes) = elements((&whole, &[4, 3]), (&whole, &[2, 6]));
        assert!(found.iter().all(|[one, other]| one == other) && found.len() == 12 && boxes == 4, "{boxes}");
        assert_eq!(elements((&Selection::Slabs(vec![Slab::block(5, 1)]), &[9]), (&whole, &[])).0, [[5, 0]]);
    }

    #[test]
    fn what_does_not_fit_is_an_error() {
        let some = |len| Selection::Slabs(vec![Slab::block(0, len)]);
        let same = |one: &Selection, other: &Selection| each((one, &[9]), (other, &[9]), |_, _| {});
        assert!(same(&some(4), &some(5)).is_err() && same(&some(4), &Selection::All).is_ok());
        assert!(same(&Selection::Blocks(vec![vec![(0, 3)], vec![(2, 2)]]), &some(5)).is_err());
        let endless = Selection::Slabs(vec![Slab { start: 0, stride: 1, count: None, block: Some(1) }]);
        assert!(same(&endless, &some(5)).is_err());
        let huge = Selection::Slabs(vec![Slab::block(0, 1 << 40), Slab::block(0, 1)]);
        assert!(each((&huge, &[1 << 40, 1]), (&huge, &[1 << 40, 1]), |_, _| {}).is_err());
    }
}
