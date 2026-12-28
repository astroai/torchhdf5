//! What numbers mean often stands next to them, in the attributes of their dataset: a scale, a unit, or which number says
//! that there is nothing. Whoever has made something of such notes keeps it, and the numbers come later. If another
//! program changes the notes in between, or gives the name to another dataset, new numbers would get an old meaning.
//!
//! So a dataset can have a [`Seal`], and to read it is an error if the notes are not the same any more. The look that
//! reads the numbers finds that out, so both are of the same version of the file.

use std::sync::Arc;

use bolide_base::lock::Lock;
use bolide_base::{Error, steady};

use crate::attribute;
use crate::dataset::{About, Dataset};
use crate::error::Result;
use crate::join::for_files;
use crate::object::Header;
use crate::values::Part;

/// The text of the error if the notes are others now.
pub const OTHER_NOTES: &str = "another program has changed what is noted about these numbers";

/// The notes about a dataset that count, as they were when somebody made something of them.
pub struct Seal {
    names: Arc<[String]>,
    print: u64,
    /// A file and its version in which they were still the same.
    right: Lock<Option<(u64, u64)>>,
}

pub enum Seals {
    One(Seal),
    /// Those of all datasets of which [`Dataset::join`] has made one.
    Each(Vec<Arc<Seals>>),
}

/// What a file says about some rows.
#[derive(Default, Hash)]
pub struct Notes {
    /// How many rows that is. A dataset without axes counts as one.
    pub rows: u64,
    pub attributes: Vec<(String, Vec<Part>)>,
    /// The value of what nobody has written.
    pub fill: Vec<Part>,
}

impl Notes {
    /// For a dataset as the file has it now, within a look.
    fn of(dataset: &Dataset, names: &[String]) -> Result<Self> {
        let store = &dataset.file.store;
        let header = Header::read(store, dataset.about.address)?;
        let mut attributes = vec![];
        for name in names {
            if let Some(found) = attribute::find(store, &header, name.as_bytes())? {
                attributes.push((name.clone(), found.load(store).map_err(|error| error.at(name))?));
            }
        }
        let rows = dataset.about.shape().first().copied().unwrap_or(1);
        Ok(Self { rows, attributes, fill: dataset.fill_value()? })
    }

    /// More rows change nothing about those that are there.
    fn print(&self) -> u64 {
        steady::print(&(&self.attributes, &self.fill))
    }
}

impl Seal {
    /// It is an error if a dataset, which is as the file has it now, has other notes.
    pub fn check(&self, dataset: &Dataset) -> Result<()> {
        let store = &dataset.file.store;
        let now = store.lasting().map(|version| (store.number, version));
        if now.is_some() && *self.right.lock() == now {
            return Ok(());
        }
        if Notes::of(dataset, &self.names)?.print() != self.print {
            return Err(Error::File(OTHER_NOTES.into()));
        }
        *self.right.lock() = now;
        Ok(())
    }
}

impl Dataset {
    /// This dataset with a seal on its attributes of these names, and what is in them. If [`Dataset::join`] has made it of
    /// others, that is one entry for each of them.
    pub fn sealed(&self, names: &Arc<[String]>) -> Result<(Dataset, Vec<Notes>)> {
        let Some(joined) = self.joined() else {
            let own = Dataset { seal: None, ..self.clone() };
            let (now, notes) = self.file.store.look(|| {
                let now = own.now_if(About::is_like)?.into_owned();
                let notes = Notes::of(&now, names)?;
                Ok((now, notes))
            })?;
            let seal = Seal { names: names.clone(), print: notes.print(), right: Lock::default() };
            // It keeps its shape until somebody asks for the new one.
            let known = if now.about.shape() == own.about.shape() { now } else { own };
            return Ok((Dataset { seal: Some(Arc::new(Seals::One(seal))), ..known }, vec![notes]));
        };
        let lengths = joined.lengths();
        let sealed = |i| {
            let dataset = joined.dataset(i, self)?;
            let (dataset, mut notes) = dataset.sealed(names)?;
            if dataset.joined().is_none() {
                notes.iter_mut().for_each(|notes| notes.rows = lengths[i]);
            }
            Ok(Some((dataset.seal, notes)))
        };
        let (mut seals, mut notes) = (vec![], vec![]);
        for (seal, its_notes) in for_files(lengths.len(), sealed)?.into_iter().flatten() {
            seals.extend(seal);
            notes.extend(its_notes);
        }
        Ok((Dataset { seal: Some(Arc::new(Seals::Each(seals))), ..self.clone() }, notes))
    }
}
