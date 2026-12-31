//! Short ways to say what went wrong.

pub use bolide_base::{Error, Result};

/// The file breaks the rules of the format.
pub fn damaged<T>(text: impl std::fmt::Display) -> Result<T> {
    Err(Error::File(format!("this file is damaged: {text}")))
}

/// The file is fine, and this library cannot read that part of it.
pub fn unsupported<T>(text: impl Into<String>) -> Result<T> {
    Err(Error::Unsupported(text.into()))
}

/// The caller asked for something that does not fit the data.
pub fn argument<T>(text: impl Into<String>) -> Result<T> {
    Err(Error::Argument(text.into()))
}

/// Whether there is room for a list of so many things. A damaged file can ask for more than any computer has, and a list
/// that finds no memory stops the whole program.
pub fn has_room_for<T>(count: usize) -> bool {
    let mut list = Vec::<T>::new();
    let found = list.try_reserve_exact(count).is_ok();
    // The compiler leaves out memory that nobody looks at.
    std::hint::black_box(&list);
    found
}
