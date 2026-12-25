//! The memory of a tensor while several threads fill it.

use std::marker::PhantomData;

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
}
