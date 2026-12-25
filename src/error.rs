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
