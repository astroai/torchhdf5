#![doc = include_str!("../README.md")]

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
mod near;
mod object;
mod patch;
#[cfg(feature = "python")]
pub mod python;
mod read;
mod request;
mod slow;
mod space;
mod store;
mod values;
mod virtuals;
mod write;

pub use bolide_base::{Array, DType, Error, Result, Source};
pub use columns::{Column, Item};
pub use dataset::{About, Ask, Dataset, whole};
pub use datatype::{Class, Datatype};
pub use file::{Attributes, File, Group, Object, Options, Others};
pub use link::{Link, Target};
pub use request::{Axis, List, Request};
pub use space::Space;
pub use store::{Place, Remote};
pub use values::{Part, Pointer, Texts, Values, load_many};
pub use virtuals::boxes;
pub use write::{Codec, Data, Packing, Split, Writer};
