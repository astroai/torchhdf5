//! Files whose bytes are in several files of the system.
//!
//! Programs with the HDF5 library can make two kinds of them. A family is cut after every so many bytes, and its name has a
//! place for the number of each part, such as `data-%05d.h5`. In a split file, the addresses of the structures lead to one
//! part, and those of the numbers to another one. It can also have some more parts, for other kinds of structures. The
//! superblock is in the first part, and next to it is how the parts belong together.

use std::fs;
use std::io;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use bolide_base::Source;
use bolide_base::lock::{Latest, Lock};
use bolide_base::system::FileExt;

use crate::error::{Error, Result, damaged, unsupported};
use crate::file::Others;
use crate::write::pen::Pen;

/// A file with more parts than this is damaged, or nobody could have all of them open.
const MOST: usize = 1 << 16;

/// Whoever changes a file wants parts of at least so many bytes, so that a page of memory never is in three of them.
pub const LEAST: u64 = 8 << 10;

/// How the parts of a file belong together, as the file says it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// Each has so many bytes, except for the last one.
    Family(u64),
    /// Structures and numbers are in different ones.
    Split(Split),
}

/// How the parts of a split file belong together.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Split {
    /// The first address in each part, and its name, where `%s` stands for that of the whole.
    pub parts: Vec<(u64, String)>,
    /// Whether all structures are in the first part and all numbers in a second one, as with the driver `split` of h5py.
    is_usual: bool,
}

/// Which kinds of structures the usual split file has in which part, by the number of the first kind there. The third and
/// the fourth are elements of datasets and what comes from their lists.
const USUAL: [u8; 6] = [1, 1, 3, 3, 1, 1];
/// The first address of the second part, which is half of all.
const HALF: u64 = u64::MAX / 2;
/// Where the message about a split file says how long its two parts are.
pub const ENDS: [usize; 2] = [16, 32];

impl Kind {
    /// `name` says which driver of the library has made the file, and `body` is what that one has written.
    pub fn parse(name: &[u8], body: &[u8]) -> Result<Kind> {
        let number = |at: usize| {
            let bytes = body.get(at..).and_then(<[u8]>::first_chunk);
            bytes
                .map_or_else(|| damaged("what says how a file is split ends too early"), |b| Ok(u64::from_le_bytes(*b)))
        };
        match name {
            b"NCSAfami" => match number(0)? {
                0 => damaged("the parts of the file have no bytes"),
                size => Ok(Kind::Family(size)),
            },
            b"NCSAmult" => {
                /// So many kinds of structures can have a part of their own.
                const KINDS: u8 = USUAL.len() as u8;
                let Some(map) = body.get(..usize::from(KINDS)) else {
                    return damaged("what says how a file is split ends too early");
                };
                let mut seen = vec![];
                for (kind, &part) in (1..).zip(map) {
                    let part = if part == 0 { kind } else { part };
                    if part > KINDS {
                        return damaged("a file has an impossible part");
                    }
                    if !seen.contains(&part) {
                        seen.push(part);
                    }
                }
                let mut names = 8 + 16 * seen.len();
                let mut parts = vec![];
                for i in 0..seen.len() {
                    let rest = body.get(names..).unwrap_or(&[]);
                    let name = rest.iter().position(|&byte| byte == 0).map(|end| &rest[..end]);
                    let Some(name) = name.and_then(|name| std::str::from_utf8(name).ok()) else {
                        return damaged("a part of the file has no name");
                    };
                    names += (name.len() + 1).next_multiple_of(8);
                    parts.push((number(8 + 16 * i)?, name.to_string()));
                }
                let is_usual = *map == USUAL && (parts[0].0, parts[1].0) == (0, HALF);
                parts.sort_by_key(|part| part.0);
                if parts[0].0 != 0 || parts.windows(2).any(|two| two[0].0 == two[1].0) {
                    return damaged("the parts of the file are not at different places");
                }
                Ok(Kind::Split(Split { parts, is_usual }))
            }
            _ => unsupported(format!(
                "a file that the driver {} of the HDF5 library has made",
                String::from_utf8_lossy(name).trim_end_matches('\0')
            )),
        }
    }

    /// The message about a family in the superblock of a new file.
    pub fn message_of_family(size: u64) -> Vec<u8> {
        Pen(vec![0]).put(b"NCSAfami").u16(8).u64(size).0
    }

    /// The same about a new split file whose first part has so many bytes, and whose second one has none. The names have
    /// `%s` in the place of that of the whole.
    pub fn message_of_split(names: &[String; 2], len: u64) -> Vec<u8> {
        let mut body = Pen(USUAL.to_vec()).u16(0).all(&[0, len, HALF, 0]);
        for name in names {
            body = body.put(name.as_bytes()).put(&vec![0; 8 - name.len() % 8]);
        }
        Pen(vec![0]).put(b"NCSAmult").u16(body.0.len() as u16).put(&body.0).0
    }
}

/// The name of a family, with a place for the number of the part, as `printf` of C knows it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pattern {
    before: String,
    /// The least number of digits, and whether there are zeros in front of a shorter number, or spaces.
    digits: usize,
    has_zeros: bool,
    after: String,
}

impl Pattern {
    /// None if there is no such place in the name.
    pub fn of(path: &Path) -> Option<Pattern> {
        let mut rest = path.to_str()?;
        let (mut texts, mut form) = ([String::new(), String::new()], None);
        while let Some((text, more)) = rest.split_once('%') {
            let place = usize::from(form.is_some());
            texts[place].push_str(text);
            if let Some(more) = more.strip_prefix('%') {
                texts[place].push('%');
                rest = more;
                continue;
            }
            let end = more.find(|letter: char| !letter.is_ascii_digit())?;
            let (digits, more) = more.split_at(end);
            rest = more.trim_start_matches('l').strip_prefix(['d', 'i', 'u'])?;
            let count = if digits.is_empty() { 0 } else { digits.parse().ok().filter(|&count| count < 100)? };
            if form.replace((count, digits.starts_with('0'))).is_some() {
                return None;
            }
        }
        texts[usize::from(form.is_some())].push_str(rest);
        let ((digits, has_zeros), [before, after]) = (form?, texts);
        Some(Pattern { before, digits, has_zeros, after })
    }

    /// The name of the family whose first part has this path: the last number in its name is the one of the part.
    fn of_first(path: &Path) -> Option<Pattern> {
        let (whole, name) = (path.to_str()?, path.file_name()?.to_str()?);
        let mut start = whole.len() - name.len();
        let mut found = None;
        for piece in name.split_inclusive(|letter: char| !letter.is_ascii_digit()) {
            let digits = piece.trim_end_matches(|letter: char| !letter.is_ascii_digit());
            if !digits.is_empty() && digits.bytes().all(|digit| digit == b'0') {
                found = Some(start..start + digits.len());
            }
            start += piece.len();
        }
        let Range { start, end } = found?;
        let (before, after) = (whole[..start].into(), whole[end..].into());
        Some(Pattern { before, digits: end - start, has_zeros: true, after })
    }

    /// The path of the part with this number, from 0 on.
    pub fn part(&self, number: usize) -> PathBuf {
        let Self { before, digits, has_zeros, after } = self;
        if *has_zeros {
            format!("{before}{number:0digits$}{after}").into()
        } else {
            format!("{before}{number:digits$}{after}").into()
        }
    }
}

/// The first part of a family if this is the name of one, and no file has this very name.
pub fn first_part(path: &Path) -> Option<PathBuf> {
    let pattern = Pattern::of(path).filter(|_| !path.exists())?;
    Some(pattern.part(0))
}

/// Gives the parts of an old file away, before a new one gets this name. It is an error if there is one, and nobody wants
/// to replace it.
pub fn clear(path: &Path, replace: bool) -> Result<()> {
    let Some(pattern) = Pattern::of(path) else { return Ok(()) };
    // Whoever opens the first one knows what to do with it.
    let others = (1..).map(|number| pattern.part(number)).take_while(|part| part.exists());
    for part in others {
        if !replace {
            return Err(Error::io(&part, &io::ErrorKind::AlreadyExists.into()));
        }
        fs::remove_file(&part).map_err(|error| Error::io(&part, &error))?;
    }
    Ok(())
}

/// How the name of a part ends. A file from somebody else must not lead to any file that it likes.
fn end_of(name: &str) -> Result<&str> {
    match name.strip_prefix("%s") {
        Some(end) if !end.is_empty() && !end.contains(['/', '\\', '%', ':', '\0']) => Ok(end),
        _ => unsupported(format!("this file is in several parts, and one of them has the name {name:?}")),
    }
}

/// The path of the second part of a split file whose first part has this one.
pub fn second_part(path: &Path, names: &[String; 2]) -> Result<PathBuf> {
    let [first, second] = [end_of(&names[0])?, end_of(&names[1])?];
    if first == second {
        return Err(Error::Argument("both parts of the file have the same name".into()));
    }
    Ok(format!("{}{second}", without(path, first)?).into())
}

/// The path of the whole, from that of the part with this end.
fn without<'a>(path: &'a Path, end: &str) -> Result<&'a str> {
    path.to_str().and_then(|path| path.strip_suffix(end)).map_or_else(
        || {
            unsupported(format!(
                "the numbers of this file are in another one. To find that, the name of this one has to end in {end}"
            ))
        },
        Ok,
    )
}

/// One of the files.
#[derive(Clone)]
struct Part {
    /// The place of its first byte in the whole, and how many it can have.
    start: u64,
    room: u64,
    path: PathBuf,
    file: Arc<fs::File>,
    source: Arc<dyn Source>,
}

impl Part {
    fn len(&self) -> u64 {
        self.file.metadata().map_or(0, |about| about.len()).min(self.room)
    }

    /// The bytes of a range that are in this part, if it had all that it has room for.
    fn share(&self, range: &Range<u64>) -> Range<u64> {
        let start = range.start.max(self.start);
        start..range.end.min(self.start.saturating_add(self.room)).max(start)
    }
}

/// All parts of a file, as one.
pub struct Many {
    parts: Latest<Vec<Part>>,
    /// Whoever has this adds a part, or takes one away.
    turn: Lock<()>,
    /// For a family, the name and the size of its parts.
    family: Option<(Pattern, u64)>,
    /// Whether it is a split file that can change.
    is_usual: bool,
}

/// How to open another part. The answer has the file, and what reads it.
type Open<'a> = &'a dyn Fn(&Path) -> Result<(Arc<fs::File>, Arc<dyn Source>)>;

impl Many {
    /// The other parts of a file of this kind, whose first part is open already and is at `path`, or is the first one of
    /// the family with this name.
    pub fn find(
        kind: &Kind,
        path: &Path,
        first: (Arc<fs::File>, Arc<dyn Source>),
        others: Others,
        open: Open<'_>,
    ) -> Result<Many> {
        match kind {
            Kind::Family(size) => Self::family(*size, path, first, others, open),
            Kind::Split(split) => Self::split(split, path, first, others, open),
        }
    }

    fn new(parts: Vec<Part>, family: Option<(Pattern, u64)>, is_usual: bool) -> Many {
        Many { parts: Latest::new(Arc::new(parts)), turn: Lock::new(()), family, is_usual }
    }

    fn family(
        size: u64,
        path: &Path,
        (file, source): (Arc<fs::File>, Arc<dyn Source>),
        others: Others,
        open: Open<'_>,
    ) -> Result<Many> {
        let named = Pattern::of(path).filter(|_| !path.exists());
        if named.is_none() {
            // Only the file itself says that there are more.
            check(others)?;
        }
        let Some(pattern) = named.or_else(|| Pattern::of_first(path)) else {
            return unsupported(
                "this is the first part of a file in several parts, and its name does not have the number 0. Open all of \
                 them with a name such as data-%05d.h5, where each part has its number in the place of %05d",
            );
        };
        let part = |number: usize, path, file, source| Part {
            start: size.saturating_mul(number as u64),
            room: size,
            path,
            file,
            source,
        };
        let mut parts = vec![part(0, pattern.part(0), file, source)];
        while parts.len() < MOST {
            let path = pattern.part(parts.len());
            match open(&path) {
                Ok((file, source)) => parts.push(part(parts.len(), path, file, source)),
                Err(Error::Missing(_)) => break,
                Err(error) => return Err(error),
            }
        }
        Ok(Self::new(parts, Some((pattern, size)), false))
    }

    fn split(
        kind: &Split,
        path: &Path,
        first: (Arc<fs::File>, Arc<dyn Source>),
        others: Others,
        open: Open<'_>,
    ) -> Result<Many> {
        check(others)?;
        let ends = kind.parts.iter().map(|(_, name)| end_of(name)).collect::<Result<Vec<_>>>()?;
        let whole = without(path, ends[0])?;
        let stops = kind.parts.iter().skip(1).map(|part| part.0).chain([u64::MAX]);
        let (mut parts, mut first) = (vec![], Some(first));
        for ((&(start, _), stop), end) in kind.parts.iter().zip(stops).zip(ends) {
            let path = PathBuf::from(format!("{whole}{end}"));
            let (file, source) = match first.take() {
                Some(first) => first,
                None => open(&path)?,
            };
            parts.push(Part { start, room: stop - start, path, file, source });
        }
        Ok(Self::new(parts, None, kind.is_usual))
    }

    /// The files, the first part first.
    pub fn files(&self) -> Vec<Arc<fs::File>> {
        self.parts.get().iter().map(|part| part.file.clone()).collect()
    }

    /// After how many bytes the next part begins, if all of them are as long.
    pub fn size_of_part(&self) -> Option<u64> {
        self.family.as_ref().map(|family| family.1)
    }

    /// Where the first byte of the second part is and how long both are, if this is a split file.
    pub fn halves(&self) -> Option<(u64, [u64; 2])> {
        let parts = self.parts.get();
        let [first, second] = &parts[..] else { return None };
        self.is_usual.then(|| (second.start, [first.len(), second.len()]))
    }

    /// Whether somebody can change the file.
    pub fn check_changes(&self) -> Result<()> {
        match self.size_of_part() {
            None if self.is_usual => Ok(()),
            None => unsupported(
                "a file whose structures are in several parts can be read, but not be changed. Copies of its objects in a \
                 new file can",
            ),
            Some(size) if size < LEAST => {
                unsupported(format!("a file in parts of {size} bytes can be read, but not be changed"))
            }
            Some(_) => Ok(()),
        }
    }

    /// Writes bytes, and makes the parts that this needs. Several threads can do so for different bytes.
    pub fn write_all_at(&self, bytes: &[u8], at: u64) -> io::Result<()> {
        let range = at..at + bytes.len() as u64;
        if range.is_empty() {
            return Ok(());
        }
        if self.family.is_some() {
            self.reach(range.end)?;
        }
        for part in self.parts.get().iter() {
            let share = part.share(&range);
            if !share.is_empty() {
                let piece = &bytes[(share.start - at) as usize..(share.end - at) as usize];
                part.file.write_all_at(piece, share.start - part.start)?;
            }
        }
        Ok(())
    }

    /// Makes parts until there is a place for so many bytes. All but the last one are as long as they can be, because the
    /// HDF5 library wants that.
    fn reach(&self, end: u64) -> io::Result<()> {
        let Some((pattern, size)) = &self.family else { return Err(io::Error::other("a split file stays as it is")) };
        let count = end.div_ceil(*size) as usize;
        if self.parts.get().len() >= count {
            return Ok(());
        }
        let _turn = self.turn.lock();
        let mut parts = Vec::clone(&self.parts.get());
        while parts.len() < count {
            if let Some(last) = parts.last() {
                last.file.set_len(*size)?;
            }
            if parts.len() == MOST {
                return Err(io::Error::other("the file has too many parts"));
            }
            let path = pattern.part(parts.len());
            let file = fs::File::options().read(true).write(true).create_new(true).open(&path);
            let named = |error: io::Error| io::Error::new(error.kind(), format!("{}: {error}", path.display()));
            let file = Arc::new(file.map_err(named)?);
            let source = Arc::new(crate::change::Live(file.clone()));
            parts.push(Part { start: size * parts.len() as u64, room: *size, path, file, source });
        }
        self.parts.replace(Arc::new(parts));
        Ok(())
    }

    /// Makes the whole as long as this. Parts without a byte go away, except for the first one. In a split file, only the
    /// part changes that has this place.
    pub fn set_len(&self, len: u64) -> io::Result<()> {
        if self.family.is_none() {
            let parts = self.parts.get();
            let part = parts.iter().rev().find(|part| part.start <= len);
            return part.map_or(Ok(()), |part| part.file.set_len(len - part.start));
        }
        self.reach(len)?;
        let _turn = self.turn.lock();
        let mut parts = Vec::clone(&self.parts.get());
        while let Some(last) = parts.last().filter(|last| last.start >= len && last.start > 0) {
            fs::remove_file(&last.path)?;
            parts.pop();
        }
        for part in &parts {
            let wanted = (len - part.start).min(part.room);
            if part.len() != wanted {
                part.file.set_len(wanted)?;
            }
        }
        self.parts.replace(Arc::new(parts));
        Ok(())
    }
}

impl Source for Many {
    fn size(&self) -> u64 {
        let parts = self.parts.get();
        let mut ends = parts.iter().rev().map(|part| (part.start, part.len()));
        ends.find(|&(start, len)| start == 0 || len > 0).map_or(0, |(start, len)| start + len)
    }

    /// Nobody has written what a part does not have, so it is 0.
    fn read_at(&self, out: &mut [u8], at: u64) -> bolide_base::Result<()> {
        let mut range = at..at + out.len() as u64;
        let mut rest = out;
        for part in self.parts.get().iter() {
            let share = part.share(&range);
            if share.is_empty() {
                continue;
            }
            let (gap, more) = rest.split_at_mut((share.start - range.start) as usize);
            let (piece, more) = more.split_at_mut((share.end - share.start) as usize);
            let has = part.len().saturating_sub(share.start - part.start).min(piece.len() as u64);
            let (there, missing) = piece.split_at_mut(has as usize);
            if !there.is_empty() {
                part.source.read_at(there, share.start - part.start)?;
            }
            gap.fill(0);
            missing.fill(0);
            (rest, range.start) = (more, share.end);
        }
        rest.fill(0);
        Ok(())
    }

    fn prepare(&self, range: Range<u64>) {
        for part in self.parts.get().iter() {
            let share = part.share(&range);
            if !share.is_empty() {
                part.source.prepare(share.start - part.start..share.end - part.start);
            }
        }
    }

    fn is_far(&self) -> bool {
        self.parts.get().iter().any(|part| part.source.is_far())
    }
}

/// It is an error if a file must not lead to others.
fn check(others: Others) -> Result<()> {
    if others == Others::Never {
        return Err(Error::Forbidden(
            "the rest of this file is in others, and it was opened without access to any other file".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_with_a_place_for_a_number() {
        let names = |path: &str| {
            let pattern = Pattern::of(Path::new(path))?;
            Some([0, 12, 123_456].map(|number| pattern.part(number).to_str().unwrap().to_string()))
        };
        let some = |names: [&str; 3]| Some(names.map(String::from));
        assert_eq!(names("a%d.h5"), some(["a0.h5", "a12.h5", "a123456.h5"]));
        assert_eq!(names("/b/100%%-%05lu"), some(["/b/100%-00000", "/b/100%-00012", "/b/100%-123456"]));
        assert_eq!(names("%4i.h5"), some(["   0.h5", "  12.h5", "123456.h5"]));
        for path in ["a.h5", "a%.h5", "100%", "50%%.h5", "%s.h5", "%d-%d.h5", "%-3d", "%999d"] {
            assert_eq!(names(path), None, "{path}");
        }
        let first = |path: &str| Some(Pattern::of_first(Path::new(path))?.part(7).to_str().unwrap().to_string());
        assert_eq!(first("x/0/run0-000.h5").as_deref(), Some("x/0/run0-007.h5"));
        assert_eq!(first("a0").as_deref(), Some("a7"));
        assert_eq!(first("0/a10.h5"), None);
    }

    #[test]
    fn what_the_drivers_write() {
        assert_eq!(Kind::parse(b"NCSAfami", &4096u64.to_le_bytes()).unwrap(), Kind::Family(4096));
        assert!(Kind::parse(b"NCSAfami", &[0; 8]).is_err() && Kind::parse(b"NCSAfami", &[1; 7]).is_err());
        assert!(Kind::parse(b"another", &[1; 8]).is_err());
        let mut body = vec![1, 1, 3, 1, 1, 1, 0, 0];
        for number in [0, 2048, i64::MAX as u64, 4_000_000] {
            body.extend(number.to_le_bytes());
        }
        body.extend(b"%s-m.h5\0%s-numbers.h5\0\0\0");
        let parts = vec![(0, "%s-m.h5".to_string()), (i64::MAX as u64, "%s-numbers.h5".to_string())];
        let kind = Kind::parse(b"NCSAmult", &body).unwrap();
        assert_eq!(kind, Kind::Split(Split { parts: parts.clone(), is_usual: false }));
        for len in 0..body.len() - 3 {
            assert!(Kind::parse(b"NCSAmult", &body[..len]).is_err(), "{len}");
        }
        body[0] = 7;
        assert!(Kind::parse(b"NCSAmult", &body).is_err());
        let ours = Kind::message_of_split(&[parts[0].1.clone(), parts[1].1.clone()], 2048);
        assert_eq!(Kind::parse(&ours[1..9], &ours[11..]).unwrap(), Kind::Split(Split { parts, is_usual: true }));
        assert_eq!((ours[9] as usize, ours.len() % 8), (ours.len() - 11, 3));
    }
}
