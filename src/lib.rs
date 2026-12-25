//! Reads HDF5 files straight into the memory of tensors, without the HDF5 library.

mod attribute;
mod btree2;
mod cache;
#[allow(unsafe_code)]
mod canvas;
mod columns;
mod convert;
mod cursor;
mod dataset;
mod datatype;
mod error;
mod file;
mod filters;
mod heap;
mod index;
mod layout;
mod link;
mod object;
#[cfg(feature = "python")]
pub mod python;
mod read;
mod space;
mod store;
mod values;
mod virtuals;

pub use attribute::Attribute;
pub use bolide_base::{Array, DType, Error, Result, Source};
pub use columns::{Column, Item};
pub use dataset::{About, Ask, Dataset, whole};
pub use datatype::{Class, Datatype};
pub use file::{Attributes, File, Group, Object, Options, Others};
pub use link::{Link, Target};
pub use read::{Axis, Request};
pub use space::Space;
pub use store::{Place, Remote};
pub use values::{Part, Values};
