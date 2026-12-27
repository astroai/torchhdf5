//! Names for the axes of datasets, and the datasets that say what is where along them. These are the "dimension scales" of the
//! HDF5 library, which are attributes with these names.

use bolide_base::DType;

use super::Hand;
use crate::dataset::Dataset;
use crate::error::{Result, argument};
use crate::file::Attributes;
use crate::values::Values;
use crate::write::elements::{Data, Field};
use crate::write::pen::{Pen, Type};

const CLASS: &str = "CLASS";
const SCALE: &str = "DIMENSION_SCALE";
const NAME: &str = "NAME";
const LABELS: &str = "DIMENSION_LABELS";
/// The scales of each axis, as lists of references.
const SCALES: &str = "DIMENSION_LIST";
/// The datasets and axes to which a scale belongs.
const USERS: &str = "REFERENCE_LIST";

/// Where a scale is used: a dataset, and one of its axes.
type User = (u64, u32);

impl Dataset {
    /// Says that this dataset has the places along an axis of others, such as times or wavelengths.
    pub fn make_scale(&self, name: Option<&str>) -> Result<()> {
        self.file.store.change(|hand| {
            let attributes = self.attributes();
            if attributes.get(SCALES)?.is_some() {
                return argument("a dataset with scales cannot be one itself");
            }
            set_text(&attributes, hand, CLASS, SCALE)?;
            name.map_or(Ok(()), |name| set_text(&attributes, hand, NAME, name))
        })
    }

    /// Whether it is a scale for others.
    pub fn is_scale(&self) -> Result<bool> {
        let parts = self.attributes().get(CLASS)?;
        Ok(
            matches!(parts.as_deref(), Some([part]) if matches!(&part.values, Values::Texts(texts) if texts.get(0) == Some(SCALE.as_bytes()))),
        )
    }

    /// Gives a name to an axis.
    pub fn set_label(&self, axis: usize, label: &str) -> Result<()> {
        self.file.store.change(|hand| {
            let (attributes, axes) = (self.attributes(), self.axes(axis)?);
            let known = attributes.get(LABELS)?;
            let mut labels = vec![String::new(); axes];
            if let Some([part]) = known.as_deref()
                && let Values::Texts(texts) = &part.values
            {
                labels
                    .iter_mut()
                    .zip(texts.iter())
                    .for_each(|(label, text)| *label = String::from_utf8_lossy(text).into());
            }
            labels[axis] = label.into();
            let labels: Vec<&str> = labels.iter().map(String::as_str).collect();
            // So does the HDF5 library.
            let kind = if labels.iter().all(|label| label.is_ascii()) { Type::ascii() } else { Type::LongText };
            attributes.set_now(hand, LABELS, &Data::Texts(&labels), &[axes], Some(&kind))
        })
    }

    /// Adds a scale to an axis.
    pub fn attach_scale(&self, axis: usize, scale: &Dataset) -> Result<()> {
        self.file.store.change(|hand| {
            let (own, other) = self.with_scale(axis, scale)?;
            let mut scales = self.scales(axis)?;
            if !scale.is_scale()? {
                set_text(&scale.attributes(), hand, CLASS, SCALE)?;
            }
            // The scale knows first where it is used, because it is the one that may be removed.
            let mut users = scale.users()?;
            if !users.contains(&(own, axis as u32)) {
                users.push((own, axis as u32));
                set_users(scale, hand, &users)?;
            }
            if !scales[axis].contains(&Some(other)) {
                scales[axis].push(Some(other));
                set_scales(self, hand, &scales)?;
            }
            Ok(())
        })
    }

    /// Takes a scale away from an axis.
    pub fn detach_scale(&self, axis: usize, scale: &Dataset) -> Result<()> {
        self.file.store.change(|hand| {
            let (own, other) = self.with_scale(axis, scale)?;
            let mut scales = self.scales(axis)?;
            let count = scales[axis].len();
            scales[axis].retain(|&known| known != Some(other));
            if scales[axis].len() == count {
                return argument(format!("this is no scale of axis {axis}"));
            }
            set_scales(self, hand, &scales)?;
            let mut users = scale.users()?;
            users.retain(|&user| user != (own, axis as u32));
            set_users(scale, hand, &users)
        })
    }

    /// The addresses of both.
    fn with_scale(&self, axis: usize, scale: &Dataset) -> Result<(u64, u64)> {
        self.axes(axis)?;
        let addresses = (self.now()?.about.address, scale.now()?.about.address);
        if !std::sync::Arc::ptr_eq(&self.file, &scale.file) {
            return argument("a scale has to be in the same file");
        }
        if addresses.0 == addresses.1 || self.is_scale()? || scale.attributes().get(SCALES)?.is_some() {
            return argument("a scale cannot have a scale itself");
        }
        Ok(addresses)
    }

    /// How many axes there are, if this is one of them.
    fn axes(&self, axis: usize) -> Result<usize> {
        match self.about.shape().len() {
            axes if axis < axes => Ok(axes),
            axes => argument(format!("axis {axis} of a dataset with {axes}")),
        }
    }

    /// The scales of all axes.
    fn scales(&self, axis: usize) -> Result<Vec<Vec<Option<u64>>>> {
        let mut scales = vec![vec![]; self.axes(axis)?];
        if let Some([part]) = self.attributes().get(SCALES)?.as_deref()
            && let Values::Lists { offsets, values } = &part.values
            && let [part] = &values[..]
            && let Values::References(all) = &part.values
        {
            for (scales, ends) in scales.iter_mut().zip(offsets.windows(2)) {
                let own = all.get(ends[0] as usize..ends[1] as usize).unwrap_or(&[]);
                scales.extend(own.iter().map(|one| one.as_ref().map(|one| one.address)));
            }
        }
        Ok(scales)
    }

    /// Where this scale is used.
    fn users(&self) -> Result<Vec<User>> {
        let parts = self.attributes().get(USERS)?.unwrap_or_default();
        let [first, second] = &parts[..] else { return Ok(vec![]) };
        let (Values::References(datasets), Values::Numbers(axes)) = (&first.values, &second.values) else {
            return Ok(vec![]);
        };
        let axes = crate::convert::between(axes.dtype(), axes.bytes(), DType::UInt32)?;
        let axes = axes.as_chunks().0.iter().map(|axis| u32::from_le_bytes(*axis));
        let user = |(dataset, axis): (&Option<crate::values::Pointer>, u32)| Some((dataset.as_ref()?.address, axis));
        Ok(datasets.iter().zip(axes).filter_map(user).collect())
    }
}

/// An attribute with a text as the HDF5 library looks for it: ASCII with a zero at its end.
fn set_text(attributes: &Attributes, hand: &mut Hand<'_>, name: &str, text: &str) -> Result<()> {
    let size = text.len() + 1;
    let kind = Type::Known(Pen(vec![0x13, 0, 0, 0]).u32(size as u32).0, size);
    attributes.set_now(hand, name, &Data::Texts(&[text]), &[], Some(&kind))
}

fn set_scales(dataset: &Dataset, hand: &mut Hand<'_>, scales: &[Vec<Option<u64>>]) -> Result<()> {
    let all = scales.concat();
    if all.is_empty() {
        return dataset.attributes().remove_now(hand, SCALES);
    }
    let mut offsets = vec![0];
    for scales in scales {
        offsets.push(offsets.last().unwrap_or(&0) + scales.len() as i64);
    }
    let data = Data::Lists { offsets: &offsets, values: &Data::References(&all) };
    dataset.attributes().set_now(hand, SCALES, &data, &[scales.len()], Some(&Type::List(Type::Reference.into())))
}

fn set_users(scale: &Dataset, hand: &mut Hand<'_>, users: &[User]) -> Result<()> {
    if users.is_empty() {
        return match scale.attributes().get(USERS)? {
            Some(_) => scale.attributes().remove_now(hand, USERS),
            None => Ok(()),
        };
    }
    let datasets: Vec<Option<u64>> = users.iter().map(|user| Some(user.0)).collect();
    let axes: Vec<u8> = users.iter().flat_map(|user| user.1.to_le_bytes()).collect();
    let fields = [
        Field { name: "dataset", shape: &[], data: Data::References(&datasets) },
        Field { name: "dimension", shape: &[], data: Data::Numbers(DType::UInt32, &axes) },
    ];
    // The library has them as a structure of C, with four bytes for nothing at its end.
    let pen = Pen(vec![0x36, 2, 0, 0]).u32(16);
    let pen = pen.put(b"dataset\0\0").put(&Type::Reference.message());
    let pen = pen.put(b"dimension\0\x08").put(&Type::Number(DType::UInt32).message());
    let kind = Type::Known(pen.0, 16);
    scale.attributes().set_now(hand, USERS, &Data::Table(&fields), &[users.len()], Some(&kind))
}
