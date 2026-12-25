//! The memory of a tensor while several threads fill it.

use std::marker::PhantomData;

/// Elements at even distances from each other: how many, and the bytes from one to the next in a chunk and in the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stride {
    pub count: usize,
    pub from: usize,
    pub to: usize,
}

/// Chunks of a dataset become boxes of a tensor, and the rows of such boxes lie between each other. So no safe way to
/// split a slice can hand them out.
pub struct Canvas<'a> {
    start: *mut u8,
    len: usize,
    memory: PhantomData<&'a mut [u8]>,
}

// SAFETY: it is a slice that can be written to, and `part` leaves it to the caller that no two threads get the same bytes.
unsafe impl Send for Canvas<'_> {}
// SAFETY: as above.
unsafe impl Sync for Canvas<'_> {}

impl<'a> Canvas<'a> {
    pub fn new(out: &'a mut [u8]) -> Self {
        Self { start: out.as_mut_ptr(), len: out.len(), memory: PhantomData }
    }

    /// Some of the bytes.
    ///
    /// # Safety
    /// As long as the answer lives, nobody may ask for any of the same bytes.
    ///
    /// # Panics
    /// If they are not all there.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn part(&self, at: usize, len: usize) -> &mut [u8] {
        assert!(at.checked_add(len).is_some_and(|end| end <= self.len), "a chunk lies outside of the tensor");
        // SAFETY: the bytes are there, as was just checked, and the caller says that nobody else has them.
        unsafe { std::slice::from_raw_parts_mut(self.start.add(at), len) }
    }

    /// Copies a box of pieces of `len` bytes each. The first one goes from the start of `from` to the byte `to`.
    ///
    /// # Safety
    /// Meanwhile nobody may have any of the bytes where the pieces go.
    ///
    /// # Panics
    /// If the pieces are not all there, or their places.
    pub unsafe fn scatter(&self, from: &[u8], to: usize, len: usize, strides: &[Stride; 3]) {
        if strides.iter().any(|stride| stride.count == 0) {
            return;
        }
        let end = |first: usize, step: fn(&Stride) -> usize| {
            strides.iter().try_fold(first.checked_add(len)?, |end, stride| {
                end.checked_add((stride.count - 1).checked_mul(step(stride))?)
            })
        };
        assert!(end(0, |stride| stride.from).is_some_and(|end| end <= from.len()), "a chunk ends too early");
        assert!(end(to, |stride| stride.to).is_some_and(|end| end <= self.len), "a chunk lies outside of the tensor");
        // SAFETY: the last piece is there, and so is its place, as was just checked, and all others lie before them. The
        // caller says that nobody else has these places. `from` cannot be a part of them, because it is borrowed.
        unsafe {
            let (from, to) = (from.as_ptr(), self.start.add(to));
            match len {
                1 => scatter(from, to, strides, |from, to| to.cast::<[u8; 1]>().write(from.cast::<[u8; 1]>().read())),
                2 => scatter(from, to, strides, |from, to| to.cast::<[u8; 2]>().write(from.cast::<[u8; 2]>().read())),
                4 => scatter(from, to, strides, |from, to| to.cast::<[u8; 4]>().write(from.cast::<[u8; 4]>().read())),
                8 => scatter(from, to, strides, |from, to| to.cast::<[u8; 8]>().write(from.cast::<[u8; 8]>().read())),
                _ => scatter(from, to, strides, |from, to| from.copy_to_nonoverlapping(to, len)),
            }
        }
    }
}

/// Calls `copy` with both places of every piece.
///
/// # Safety
/// All places have to be in the memory of `from` and in that of `to`.
#[inline(always)]
unsafe fn scatter(from: *const u8, to: *mut u8, strides: &[Stride; 3], copy: impl Fn(*const u8, *mut u8)) {
    let [outer, middle, inner] = *strides;
    for i in 0..outer.count {
        for j in 0..middle.count {
            // SAFETY: the caller says so.
            let (from, to) =
                unsafe { (from.add(i * outer.from + j * middle.from), to.add(i * outer.to + j * middle.to)) };
            for k in 0..inner.count {
                // SAFETY: as above.
                unsafe { copy(from.add(k * inner.from), to.add(k * inner.to)) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boxes_of_pieces() {
        let from: Vec<u8> = (0..=255).cycle().take(4000).collect();
        let strides = [(3, 700, 41), (2, 90, 523), (4, 17, 9)].map(|(count, from, to)| Stride { count, from, to });
        for len in [1, 2, 3, 4, 7, 8, 9] {
            let (mut out, mut right) = (vec![0; 1000], vec![0; 1000]);
            // SAFETY: nobody else has `out`, and no two pieces of up to 9 bytes have the same place.
            #[allow(unsafe_code)]
            unsafe {
                Canvas::new(&mut out).scatter(&from[5..], 11, len, &strides);
            }
            for (i, j, k) in (0..24).map(|n| (n / 8, n / 4 % 2, n % 4)) {
                let (at, to) = (5 + i * 700 + j * 90 + k * 17, 11 + i * 41 + j * 523 + k * 9);
                right[to..to + len].copy_from_slice(&from[at..at + len]);
            }
            assert_eq!(out, right, "{len} bytes");
        }
    }

    /// `cargo +nightly miri test --lib canvas` looks for two threads that write to the same bytes.
    #[test]
    fn threads_take_every_other_column() {
        let mut out = vec![0; 2 * 6 * 5];
        let canvas = Canvas::new(&mut out);
        std::thread::scope(|scope| {
            for thread in 0..2 {
                let canvas = &canvas;
                scope.spawn(move || {
                    let from = [thread as u8 + 1; 2 * 3 * 4];
                    let [row, column] = [(4, 6, 12), (3, 2, 4)].map(|(count, from, to)| Stride { count, from, to });
                    let one = Stride { count: 1, from: 0, to: 0 };
                    // SAFETY: the other thread has the other columns, and nobody has the last row yet.
                    #[allow(unsafe_code)]
                    unsafe {
                        canvas.scatter(&from, 2 * thread, 2, &[one, row, column]);
                        canvas.part(48 + 6 * thread, 6).fill(9);
                    }
                });
            }
        });
        let rows: Vec<_> = out.chunks(12).collect();
        assert_eq!(rows[..4], [[1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2]; 4]);
        assert_eq!(rows[4], [9; 12]);
    }

    #[test]
    #[should_panic(expected = "outside of the tensor")]
    fn a_piece_too_far() {
        let one = Stride { count: 1, from: 0, to: 0 };
        // SAFETY: nobody else has these bytes.
        #[allow(unsafe_code)]
        unsafe {
            Canvas::new(&mut [0; 10]).scatter(&[0; 100], 1, 2, &[one, one, Stride { count: 5, from: 2, to: 2 }]);
        }
    }
}
