//! Rows of sparse matrices, of which a file only has the numbers that are not 0.

use bolide_base::{Array, DType, Element, pool};

use crate::error::{Result, argument, damaged, unsupported};
use crate::look::share;

/// What a sparse matrix can have in it. If a place comes twice in a row, its numbers belong together.
trait Number: Element + Default {
    fn plus(self, other: Self) -> Option<Self>;
}

macro_rules! numbers {
    ($($whole:ty)*; $($float:ty)*) => {
        $(impl Number for $whole { fn plus(self, other: Self) -> Option<Self> { self.checked_add(other) } })*
        $(impl Number for $float { fn plus(self, other: Self) -> Option<Self> { Some(self + other) } })*
    };
}
numbers!(u8 i8 u16 i16 u32 i32 u64 i64; f32 f64);

/// So many bytes of the result are one piece of work.
const PIECE: usize = 1 << 18;

/// Whole rows with 0 wherever the matrix has nothing. Row `i` has the `values` from `offsets[i]` to `offsets[i + 1]`, and
/// `places` says in which columns they are, of which there are `columns`.
///
/// With `kept`, the result only has some of the columns: `kept.0[column]` says which one it is there, or is negative if
/// it is left out, and `kept.1` how many there are.
pub fn spread(
    values: &Array,
    places: &Array,
    offsets: &[i64],
    columns: usize,
    kept: Option<(&[i64], usize)>,
    threads: Option<usize>,
) -> Result<Array> {
    let count = usize::try_from(offsets.last().copied().unwrap_or(0)).unwrap_or(usize::MAX);
    if places.dtype() != DType::Int64 || values.shape() != [count] || places.shape() != [count] {
        return damaged("the numbers of a sparse matrix, and their places, are not equally many");
    }
    if kept.is_some_and(|(new, width)| new.len() != columns || new.iter().any(|&new| new >= width as i64)) {
        return argument("each column has one number for where it goes, which is one of the new columns");
    }
    let new = kept.map(|(new, _)| new);
    let width = kept.map_or(columns, |(_, width)| width);
    let mut out = Array::zeros(values.dtype(), &[offsets.len().saturating_sub(1), width])?;
    let threads = threads.unwrap_or_else(pool::available).max(1);
    macro_rules! of_type {
        ($($dtype:ident $number:ty),*) => {
            match values.dtype() {
                $(DType::$dtype => fill::<$number>(values, places, offsets, columns, new, width, &mut out, threads)?,)*
                other => {
                    let text = format!("rows of a sparse matrix as {}. Take float32 and change it afterwards", other.name());
                    return unsupported(text);
                }
            }
        };
    }
    of_type!(
        UInt8 u8, Int8 i8, UInt16 u16, Int16 i16, UInt32 u32, Int32 i32, UInt64 u64, Int64 i64, Float32 f32, Float64 f64
    );
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn fill<T: Number>(
    values: &Array,
    places: &Array,
    offsets: &[i64],
    columns: usize,
    new: Option<&[i64]>,
    width: usize,
    out: &mut Array,
    threads: usize,
) -> Result<()> {
    let (values, places) = (values.numbers::<T>(), places.numbers::<i64>());
    if width == 0 || offsets.len() < 2 {
        return Ok(());
    }
    let at_once = (PIECE / size_of::<T>() / width).max(1);
    let work = |(i, rows): (usize, &mut [T])| {
        for (row, ends) in rows.chunks_exact_mut(width).zip(offsets[i * at_once..].windows(2)) {
            let part = ends[0] as usize..ends[1] as usize;
            for (&place, &value) in places[part.clone()].iter().zip(&values[part]) {
                let Some(column) = usize::try_from(place).ok().filter(|&column| column < columns) else {
                    return damaged(format!("a sparse matrix with {columns} columns has a number in column {place}"));
                };
                let column = match new {
                    None => column,
                    Some(new) => match usize::try_from(new[column]) {
                        Ok(column) => column,
                        Err(_) => continue,
                    },
                };
                let Some(sum) = row[column].plus(value) else {
                    return damaged("the numbers for one place in a sparse matrix are too large");
                };
                row[column] = sum;
            }
        }
        Ok(())
    };
    let pieces: Vec<_> = out.numbers_mut::<T>().chunks_mut(at_once * width).enumerate().collect();
    // Few numbers are written before a thread has woken up.
    let threads = if pieces.len() < 2 { 1 } else { threads };
    pool::run_each(pieces, threads, share(work))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix(values: &[f32], places: &[i64], offsets: &[i64], columns: usize) -> Result<Vec<f32>> {
        let (values, places) = (Array::of(values, &[values.len()])?, Array::of(places, &[places.len()])?);
        Ok(spread(&values, &places, offsets, columns, None, Some(2))?.numbers().to_vec())
    }

    #[test]
    fn numbers_come_where_they_belong() {
        assert_eq!(matrix(&[1., 2., 3.], &[2, 0, 0], &[0, 1, 1, 3], 3).unwrap(), [0., 0., 1., 0., 0., 0., 5., 0., 0.]);
        assert!(matrix(&[], &[], &[0], 3).unwrap().is_empty());
        assert!(matrix(&[], &[], &[0, 0], 0).unwrap().is_empty());
    }

    #[test]
    fn some_columns() {
        let (values, places) = (Array::of(&[7i32, 8, 9], &[3]).unwrap(), Array::of(&[0i64, 1, 3], &[3]).unwrap());
        let found = spread(&values, &places, &[0, 2, 3], 4, Some((&[1, -1, -1, 0], 2)), None).unwrap();
        assert_eq!((found.shape(), found.numbers::<i32>()), (&[2, 2][..], &[0, 7, 9, 0][..]));
        assert!(spread(&values, &places, &[0, 2, 3], 4, Some((&[1, -1, -1, 2], 2)), None).is_err());
        assert!(spread(&values, &places, &[0, 2, 3], 4, Some((&[1], 2)), None).is_err());
    }

    #[test]
    fn damage_is_an_error() {
        for places in [[0, 3], [0, -1], [i64::MIN, 0]] {
            assert!(matrix(&[1., 2.], &places, &[0, 2], 3).is_err());
        }
        assert!(matrix(&[1., 2.], &[0], &[0, 2], 3).is_err());
        let (values, places) = (Array::of(&[200u8, 100], &[2]).unwrap(), Array::of(&[1i64, 1], &[2]).unwrap());
        assert!(spread(&values, &places, &[0, 2], 2, None, None).is_err());
    }
}
