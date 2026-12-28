#![doc = include_str!("../docs/rust.md")]

mod attribute;
mod btree2;
#[allow(unsafe_code)]
mod canvas;
mod change;
mod columns;
mod convert;
mod cursor;
mod dataset;
mod datatype;
mod error;
mod file;
mod filters;
mod flow;
mod heap;
mod index;
mod join;
mod layout;
mod link;
mod look;
mod names;
mod near;
mod object;
mod patch;
#[cfg(feature = "python")]
pub mod python;
mod raw;
mod read;
mod request;
mod space;
mod store;
mod stored;
mod sure;
mod together;
mod values;
mod virtuals;
mod write;

pub use bolide_base::{Array, DType, Error, Result, Source};
pub use change::{Copying, NewFile, Order};
pub use columns::{Column, Item};
pub use dataset::{About, Ask, Dataset, whole};
pub use datatype::{Class, Datatype};
pub use file::{Attributes, File, Group, NamedType, Object, Options, Others};
pub use filters::own::{Own as OwnFilter, register as register_filter, search_with as search_filters};
pub use flow::Flow;
pub use join::Piece;
pub use link::{Link, Target};
pub use raw::{Described, InHeap, Raw, RawAttribute};
pub use request::{Axis, List, Request};
pub use space::Space;
pub use store::{Place, Remote};
pub use stored::Stored;
pub use values::{Part, Pointer, Texts, Values, load_many, load_many_into};
pub use virtuals::boxes;
pub use virtuals::new::{SourceFile, Span, VirtualSource};
pub use write::{Codec, Data, Field, FillTime, Packing, Split, Type, Writer};
