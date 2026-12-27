//! JPEG-LS (ITU T.87), which guesses each pixel from its neighbours and writes how wrong that was. Weather satellites
//! and medical images use it.
//!
//! This is a new decoder from the standard. Where that leaves room, it does what CharLS does.

use crate::{Result, damaged, unsupported, wide};

/// What stands before the first pixel.
#[derive(Clone, Copy, Debug, Default)]
struct Frame {
    bits: u32,
    height: usize,
    width: usize,
    parts: usize,
    /// The largest value, three thresholds and when the counters are halved. 0 is the usual number.
    preset: [i32; 5],
}

/// How the pixels of several components are mixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mix {
    /// Each component is a scan of its own.
    None,
    Lines,
    Pixels,
}

/// Unpacks an image. Pixels of up to 8 bits become one byte, larger ones two, with the lowest first.
pub fn jpegls(packed: &[u8], out: &mut [u8]) -> Result<usize> {
    let mut at = 0;
    if marker(packed, &mut at)? != 0xd8 {
        return damaged("this is not JPEG-LS");
    }
    let mut frame = Frame::default();
    let (mut done, mut len) = (0, None);
    while len.is_none_or(|len| done < len) {
        let kind = marker(packed, &mut at)?;
        let Some(segment) = packed.get(at..).and_then(|rest| {
            let len = usize::from(u16::from_be_bytes(*rest.first_chunk()?));
            rest.get(2..len)
        }) else {
            return damaged("JPEG-LS is cut off");
        };
        at += segment.len() + 2;
        match kind {
            0xf7 if len.is_none() => {
                let size = frame.parse(segment)?;
                if size > out.len() {
                    return damaged("a chunk is longer than it should be");
                }
                len = Some(size);
            }
            0xf8 => frame.preset(segment)?,
            0xda => {
                let Some(len) = len else { return damaged("JPEG-LS has pixels without a size") };
                let (size, coder, mix) = frame.scan(segment)?;
                let Some(out) = out.get_mut(done..len).and_then(|out| out.get_mut(..size)) else {
                    return damaged("JPEG-LS has too many scans");
                };
                let mut ok = Ok(at);
                wide::run(Scan { packed, at, frame: &frame, coder, mix, out, ok: &mut ok });
                at = ok?;
                done += size;
            }
            // Colors that were changed into others before, by programs of Hewlett-Packard.
            0xe8 if segment.starts_with(b"mrfx") && segment.get(4).is_some_and(|&kind| kind != 0) => {
                return unsupported("JPEG-LS with transformed colors is not known");
            }
            // What programs add for themselves, and comments.
            0xe0..=0xef | 0xfe => {}
            _ => return unsupported(format!("JPEG with the marker {kind:x} is not known")),
        }
    }
    Ok(done)
}

/// The next mark, which can have more bytes of ones before it.
fn marker(packed: &[u8], at: &mut usize) -> Result<u8> {
    let rest = packed.get(*at..).unwrap_or(&[]);
    let ones = rest.iter().take_while(|&&byte| byte == 0xff).count();
    match rest.get(ones) {
        Some(&kind) if ones > 0 => {
            *at += ones + 1;
            Ok(kind)
        }
        _ => damaged("JPEG-LS has no mark where one should be"),
    }
}

impl Frame {
    /// The answer is how many bytes all pixels take.
    fn parse(&mut self, segment: &[u8]) -> Result<usize> {
        let Some((&[bits, a, b, c, d, parts], kinds)) = segment.split_first_chunk() else {
            return damaged("JPEG-LS has no size");
        };
        self.bits = bits.into();
        self.height = u16::from_be_bytes([a, b]).into();
        self.width = u16::from_be_bytes([c, d]).into();
        self.parts = parts.into();
        if !(2..=16).contains(&bits) || self.height == 0 || self.width == 0 || parts == 0 {
            return unsupported(format!(
                "JPEG-LS of {} x {} pixels with {bits} bits is not known",
                self.height, self.width
            ));
        }
        if kinds.len() != 3 * self.parts || kinds.as_chunks::<3>().0.iter().any(|kind| kind[1] != 0x11) {
            return unsupported("JPEG-LS with components of several sizes is not known");
        }
        match self.part_size().checked_mul(self.parts) {
            Some(size) => Ok(size),
            None => damaged("JPEG-LS is too large"),
        }
    }

    fn pixel_size(&self) -> usize {
        if self.bits > 8 { 2 } else { 1 }
    }

    fn part_size(&self) -> usize {
        // At most 2^33.
        self.height * self.width * self.pixel_size()
    }

    fn preset(&mut self, segment: &[u8]) -> Result<()> {
        let Some((1, numbers)) = segment.split_first().filter(|(_, numbers)| numbers.len() == 10) else {
            return unsupported("JPEG-LS with tables or extensions is not known");
        };
        let (numbers, _) = numbers.as_chunks();
        self.preset = std::array::from_fn(|i| u16::from_be_bytes(numbers[i]).into());
        Ok(())
    }

    /// The answer is how many bytes come out of this scan, and how it was written.
    fn scan(&self, segment: &[u8]) -> Result<(usize, Coder, Mix)> {
        let count = usize::from(*segment.first().unwrap_or(&0));
        let rest = segment.get(1 + 2 * count..).and_then(<[u8]>::first_chunk::<3>);
        let Some(&[near, mix, shift]) = rest else { return damaged("JPEG-LS has a scan without parameters") };
        if shift != 0 || segment[1..=2 * count].iter().skip(1).step_by(2).any(|&table| table != 0) {
            return unsupported("JPEG-LS with shifted or mapped pixels is not known");
        }
        let mix = match mix {
            0 if count == 1 => Mix::None,
            // What CharLS writes for two components is wrong, and nobody can tell it from what is right.
            1 | 2 if count == self.parts && matches!(count, 3 | 4) => [Mix::Lines, Mix::Pixels][usize::from(mix) - 1],
            _ => return unsupported(format!("JPEG-LS with {count} components that are mixed as {mix} is not known")),
        };
        Ok((self.part_size() * count, Coder::new(self, near.into())?, mix))
    }
}

/// How often numbers of a kind were seen, and how wrong the guesses were.
#[derive(Clone, Copy)]
#[repr(align(16))]
struct Seen {
    /// The sum of all errors without their signs, and with them.
    sizes: i32,
    sum: i32,
    count: u16,
    /// What is added to a guess.
    shift: i8,
    /// How many bits of the next error are written as they are, and -1 if its sign is the other way round. Both follow
    /// from the numbers above, but each pixel waits for the one before it, and so they are there when it comes.
    k: u8,
    flip: i8,
}

impl Seen {
    #[inline(always)]
    fn new(sizes: i32, sum: i32, count: i32, shift: i32, is_exact: bool) -> Self {
        let k = low_bits(count, sizes);
        let flip = if k == 0 && is_exact { (2 * sum + count - 1) >> 31 } else { 0 };
        Self { sizes, sum, count: count as u16, shift: shift as i8, k: k as u8, flip: flip as i8 }
    }
}

/// The same for the pixel that ends a run.
#[derive(Clone, Copy)]
struct Ended {
    sizes: i32,
    count: i32,
    negative: i32,
    /// Whether the pixels to the left and above are the same.
    is_same: i32,
}

struct Coder {
    /// The largest number, and how many steps there are up to it.
    max: i32,
    range: i32,
    near: i32,
    /// The bits of a number that is written as it is, and the most zeros of a code before such a number.
    bits: u32,
    limit: u32,
    /// The counters are halved when they get here.
    reset: i32,
    thresholds: [i32; 3],
    /// The class of each difference between two pixels that is not very large, from the lowest on.
    classes: Vec<i8>,
    largest: i32,
    /// There are 365 kinds of neighbourhoods.
    seen: [Seen; 512],
    ended: [Ended; 2],
}

impl Coder {
    fn new(frame: &Frame, near: i32) -> Result<Self> {
        let [max, first, second, third, reset] = frame.preset;
        let most = (1 << frame.bits) - 1;
        let max = if max == 0 { most } else { max };
        let clamped = |i: i32, low| if i > max || i < low { low } else { i };
        let (a, b, c) = if max >= 128 {
            let factor = (max.min(4095) + 128) / 256;
            (factor + 2 + 3 * near, factor * 4 + 3 + 5 * near, factor * 17 + 4 + 7 * near)
        } else {
            let factor = 256 / (max + 1);
            ((3 / factor + 3 * near).max(2), (7 / factor + 5 * near).max(3), (21 / factor + 7 * near).max(4))
        };
        let first = if first == 0 { clamped(a, near + 1) } else { first };
        let second = if second == 0 { clamped(b, first) } else { second };
        let third = if third == 0 { clamped(c, second) } else { third };
        let reset = if reset == 0 { 64 } else { reset };
        let is_right = near < first && first <= second && second <= third;
        if max > most || !is_right || reset < 3 {
            return damaged("JPEG-LS has impossible parameters");
        }
        let range = (max + 2 * near) / (2 * near + 1) + 1;
        let log = |i: i32| 32 - (i - 1).leading_zeros();
        let (bits, whole) = (log(range), log(max + 1).max(2));
        let sizes = ((range + 32) / 64).max(2);
        let thresholds = [first, second, third];
        let largest = third.max(max.min(4096));
        let ended = |is_same| Ended { sizes, count: 1, negative: 0, is_same };
        Ok(Self {
            max,
            range,
            near,
            bits,
            limit: 2 * (whole + whole.max(8)),
            reset,
            thresholds,
            classes: (-largest..=largest).map(|step| class(step, near, thresholds) as i8).collect(),
            largest,
            seen: [Seen::new(sizes, 0, 1, 0, near == 0); 512],
            ended: [ended(0), ended(1)],
        })
    }

    #[inline(always)]
    fn class(&self, step: i32) -> i32 {
        match self.classes.get((step + self.largest) as usize) {
            Some(&class) => class.into(),
            None => step.signum() * 4,
        }
    }

    /// The pixel for a guess and how wrong it is, which goes around at both ends.
    #[inline(always)]
    fn pixel<const PLAIN: bool>(&self, guess: i32, error: i32) -> i32 {
        if PLAIN {
            return (guess + error) & self.max;
        }
        let step = 2 * self.near + 1;
        let mut pixel = guess + error * step;
        if pixel < -self.near {
            pixel += self.range * step;
        } else if pixel > self.max + self.near {
            pixel -= self.range * step;
        }
        pixel.clamp(0, self.max)
    }

    /// The next pixel, which `kind` says about the neighbours that they are not all the same.
    #[inline(always)]
    fn regular<const PLAIN: bool>(&mut self, bits: &mut Bits, kind: i32, guess: i32) -> Option<i32> {
        let sign = kind >> 31;
        let place = ((kind ^ sign) - sign) as usize % 512;
        let seen = self.seen[place];
        let (shift, count) = (i32::from(seen.shift), i32::from(seen.count));
        let guess = (guess + ((shift ^ sign) - sign)).clamp(0, self.max);
        let code = bits.code(seen.k.into(), self.limit, self.bits)?;
        let error = (code >> 1) as i32 ^ -((code & 1) as i32) ^ i32::from(seen.flip);
        let pixel = self.pixel::<PLAIN>(guess, (error ^ sign) - sign);
        // No processor can foresee what happens here, so it is written without branches.
        let near = if PLAIN { 0 } else { self.near };
        let is_full = u32::from(count == self.reset);
        let sizes = (seen.sizes + error.abs()) >> is_full;
        let sum = (seen.sum + error * (2 * near + 1)) >> is_full;
        let count = (count >> is_full) + 1;
        let way = i32::from(sum > 0) - i32::from(sum + count <= 0);
        let sum = (sum - way * count).max(1 - count).min(0);
        self.seen[place] = Seen::new(sizes, sum, count, (shift + way).clamp(-128, 127), near == 0);
        Some(pixel)
    }

    /// How wrong the guess was for the pixel after a run.
    fn end(&mut self, bits: &mut Bits, is_same: bool, level: usize) -> Option<i32> {
        let ended = &mut self.ended[usize::from(is_same)];
        let k = low_bits(ended.count, ended.sizes + (ended.count >> 1) * ended.is_same);
        let code = bits.code(k, self.limit - RUNS[level] - 1, self.bits)? as i32;
        let twice = code + ended.is_same;
        let size = (twice + 1) / 2;
        let is_odd = twice & 1 == 1;
        let is_negative = (k != 0 || 2 * ended.negative >= ended.count) == is_odd;
        // Zero has no sign, and it is one of the numbers that are not negative.
        let error = if is_negative { -size } else { size };
        ended.negative += i32::from(error < 0);
        ended.sizes += (code + 1 - ended.is_same) >> 1;
        if ended.count == self.reset {
            ended.sizes >>= 1;
            ended.count >>= 1;
            ended.negative >>= 1;
        }
        ended.count += 1;
        Some(error)
    }
}

/// 0 for a difference that does not matter, and up to 4 and -4 for larger ones.
#[inline(always)]
fn class(step: i32, near: i32, thresholds: [i32; 3]) -> i32 {
    let above = |least: i32| i32::from(step >= least) - i32::from(step <= -least);
    let [first, second, third] = thresholds;
    above(near + 1) + above(first) + above(second) + above(third)
}

/// How many bits of a number were written as they are, because so many are mostly wrong.
#[inline(always)]
fn low_bits(count: i32, sizes: i32) -> u32 {
    let k = count.leading_zeros().saturating_sub(sizes.leading_zeros());
    k + u32::from((count << k) < sizes)
}

/// The logarithm of how long the next part of a run is.
const RUNS: [u32; 32] =
    [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15];

struct Scan<'a> {
    packed: &'a [u8],
    at: usize,
    frame: &'a Frame,
    coder: Coder,
    mix: Mix,
    out: &'a mut [u8],
    /// Where the next mark is.
    ok: &'a mut Result<usize>,
}

impl wide::Work for Scan<'_> {
    #[inline(always)]
    fn run(self) {
        let Self { packed, at, frame, mut coder, mix, out, ok } = self;
        let mut bits = Bits { bytes: packed, at, cache: 0, count: 0 };
        let is_plain = coder.near == 0 && (coder.max + 1).count_ones() == 1;
        let done = if is_plain {
            coder.scan::<true>(&mut bits, frame, mix, out)
        } else {
            coder.scan::<false>(&mut bits, frame, mix, out)
        };
        *ok = match done.and_then(|()| bits.end()) {
            Some(at) => Ok(at),
            None => damaged("the pixels of JPEG-LS are cut off or wrong"),
        };
    }
}

impl Coder {
    #[inline(always)]
    fn scan<const PLAIN: bool>(&mut self, bits: &mut Bits, frame: &Frame, mix: Mix, out: &mut [u8]) -> Option<()> {
        let Frame { width, parts, .. } = *frame;
        let parts = if mix == Mix::None { 1 } else { parts };
        // Each line has one more pixel at both ends.
        let mut lines = vec![[vec![0u16; width + 2], vec![0u16; width + 2]]; parts];
        let mut kinds = vec![0i16; width + 1];
        let mut levels = [0; 256];
        for out in out.chunks_exact_mut(width * parts * frame.pixel_size()) {
            for lines in &mut lines {
                let [above, line] = lines;
                std::mem::swap(above, line);
                above[width + 1] = above[width];
                line[0] = above[1];
            }
            if mix == Mix::Pixels {
                self.pixels::<PLAIN>(bits, &mut lines, &mut levels[0])?;
            } else {
                for ([above, line], level) in lines.iter_mut().zip(&mut levels) {
                    self.line::<PLAIN>(bits, above, line, &mut kinds, level)?;
                }
            }
            // The components of a pixel are next to each other then.
            for (part, [_, line]) in lines.iter().enumerate() {
                let pixels = line[1..=width].iter();
                match (parts, frame.pixel_size()) {
                    (1, 2) => out.as_chunks_mut().0.iter_mut().zip(pixels).for_each(|(o, i)| *o = i.to_le_bytes()),
                    (1, _) => out.iter_mut().zip(pixels).for_each(|(o, i)| *o = *i as u8),
                    (_, 2) => {
                        let (out, _) = out.as_chunks_mut();
                        out[part..].iter_mut().step_by(parts).zip(pixels).for_each(|(o, i)| *o = i.to_le_bytes());
                    }
                    _ => out[part..].iter_mut().step_by(parts).zip(pixels).for_each(|(o, i)| *o = *i as u8),
                }
            }
        }
        Some(())
    }

    #[inline(always)]
    fn line<const PLAIN: bool>(
        &mut self,
        bits: &mut Bits,
        above: &[u16],
        line: &mut [u16],
        kinds: &mut [i16],
        level: &mut usize,
    ) -> Option<()> {
        let width = kinds.len() - 1;
        let (above, line) = (&above[..width + 2], &mut line[..width + 2]);
        // What the line above says about each pixel can be known for all of them together.
        let (near, thresholds) = (self.near, self.thresholds);
        for (kind, pair) in kinds.iter_mut().zip(above.windows(2)) {
            *kind = class(i32::from(pair[1]) - i32::from(pair[0]), near, thresholds) as i16;
        }
        let mut before = kinds[0];
        for i in 0..width {
            let next = kinds[i + 1];
            kinds[i] = next * 81 + before * 9;
            before = next;
        }
        let mut x = 0;
        let (mut left, mut corner) = (i32::from(line[0]), i32::from(above[0]));
        while x < width {
            let top = i32::from(above[x + 1]);
            let kind = i32::from(kinds[x]) + self.class(corner - left);
            if kind != 0 {
                left = self.regular::<PLAIN>(bits, kind, guessed(left, top, corner))?;
                line[x + 1] = left as u16;
                corner = top;
                x += 1;
                continue;
            }
            let end = x + bits.run(width - x, level)?;
            line[x + 1..=end].fill(left as u16);
            if end == width {
                break;
            }
            let top = i32::from(above[end + 1]);
            let is_same = (left - top).abs() <= self.near;
            let error = self.end(bits, is_same, *level)?;
            left = match (is_same, top < left) {
                (true, _) => self.pixel::<PLAIN>(left, error),
                (_, true) => self.pixel::<PLAIN>(top, -error),
                _ => self.pixel::<PLAIN>(top, error),
            };
            line[end + 1] = left as u16;
            *level = level.saturating_sub(1);
            corner = top;
            x = end + 1;
        }
        Some(())
    }

    /// A line in which the components of each pixel follow each other.
    fn pixels<const PLAIN: bool>(
        &mut self,
        bits: &mut Bits,
        lines: &mut [[Vec<u16>; 2]],
        level: &mut usize,
    ) -> Option<()> {
        let width = lines[0][0].len() - 2;
        let mut x = 0;
        while x < width {
            let mut kinds = [0; 4];
            for (kind, [above, line]) in kinds.iter_mut().zip(&*lines) {
                let [corner, top, next] = [0, 1, 2].map(|i| i32::from(above[x + i]));
                *kind = self.class(next - top) * 81
                    + self.class(top - corner) * 9
                    + self.class(corner - i32::from(line[x]));
            }
            if kinds != [0; 4] {
                for (kind, [above, line]) in kinds.into_iter().zip(&mut *lines) {
                    let [left, top, corner] = [line[x], above[x + 1], above[x]].map(i32::from);
                    line[x + 1] = self.regular::<PLAIN>(bits, kind, guessed(left, top, corner))? as u16;
                }
                x += 1;
                continue;
            }
            let end = x + bits.run(width - x, level)?;
            for [_, line] in &mut *lines {
                let left = line[x];
                line[x + 1..=end].fill(left);
            }
            if end == width {
                break;
            }
            for [above, line] in &mut *lines {
                let (left, top) = (line[end], above[end + 1]);
                let error = self.end(bits, false, *level)?;
                line[end + 1] = self.pixel::<PLAIN>(top.into(), if top < left { -error } else { error }) as u16;
            }
            *level = level.saturating_sub(1);
            x = end + 1;
        }
        Some(())
    }
}

/// The middle one of both neighbours and of the plane through all three.
#[inline(always)]
fn guessed(left: i32, top: i32, corner: i32) -> i32 {
    let (low, high) = (left.min(top), left.max(top));
    (left + top - corner).clamp(low, high)
}

/// Bits from the highest of the first byte on, up to the next mark. After a byte of ones comes a zero that says that
/// it is no mark.
struct Bits<'a> {
    bytes: &'a [u8],
    at: usize,
    /// The next ones, from the highest on. Behind `count` they can be anything that comes next, or zeros.
    cache: u64,
    count: u32,
}

impl Bits<'_> {
    /// Gets at least 48 bits, if there are that many.
    #[inline(always)]
    fn fill(&mut self) {
        const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
        const ONES: u64 = 0x0101_0101_0101_0101;
        if let Some(next) = self.bytes.get(self.at..).and_then(<[u8]>::first_chunk) {
            let next = u64::from_be_bytes(*next);
            // Adding one to the lower bits of a byte of ones is the only way to get the highest bit in both.
            if ((next & LOW) + ONES) & next & !LOW == 0 {
                self.cache |= next >> self.count;
                let more = (64 - self.count) / 8;
                self.at += more as usize;
                self.count += 8 * more;
                return;
            }
        }
        self.fill_slowly();
    }

    #[cold]
    fn fill_slowly(&mut self) {
        // Of what is behind `count` only the start is known, so it goes.
        self.cache &= !(u64::MAX.checked_shr(self.count).unwrap_or(0));
        while self.count <= 48 {
            let Some(&byte) = self.bytes.get(self.at) else { return };
            self.cache |= u64::from(byte) << (56 - self.count);
            if byte == 0xff {
                let Some(&next) = self.bytes.get(self.at + 1).filter(|&&next| next < 0x80) else {
                    self.cache &= !(u64::MAX.checked_shr(self.count).unwrap_or(0));
                    return;
                };
                self.cache |= u64::from(next) << (49 - self.count);
                self.count += 7;
                self.at += 1;
            }
            self.count += 8;
            self.at += 1;
        }
    }

    #[inline(always)]
    fn skip(&mut self, count: u32) {
        self.cache <<= count;
        self.count -= count;
    }

    /// A number of less than 32 bits.
    #[inline(always)]
    fn take(&mut self, count: u32) -> Option<u32> {
        if self.count < count {
            self.fill();
            if self.count < count {
                return None;
            }
        }
        let value = (self.cache >> 1 >> (63 - count)) as u32;
        self.skip(count);
        Some(value)
    }

    /// Zeros up to a one, which are the high part of a number, and `k` bits, which are the low part. After as many
    /// zeros as `limit` allows, the number follows in `whole` bits.
    #[inline(always)]
    fn code(&mut self, k: u32, limit: u32, whole: u32) -> Option<u32> {
        if self.count < 32 {
            self.fill();
        }
        let zeros = self.cache.leading_zeros();
        let code = if zeros + 1 + k <= self.count.min(63) && zeros < limit - whole - 1 {
            self.skip(zeros + 1);
            let low = (self.cache >> 1 >> (63 - k)) as u32;
            self.skip(k);
            zeros << k | low
        } else {
            self.long_code(k, limit, whole)?
        };
        // The bits of the largest pixels and a sign.
        (code <= 1 << 16).then_some(code)
    }

    #[cold]
    fn long_code(&mut self, k: u32, limit: u32, whole: u32) -> Option<u32> {
        let mut zeros = 0;
        while self.take(1)? == 0 {
            zeros += 1;
            if zeros > 64 {
                return None;
            }
        }
        if zeros >= limit - whole - 1 {
            return Some(self.take(whole)? + 1);
        }
        Some(zeros << k.min(16) | self.take(k.min(16))?)
    }

    /// How many pixels are the same as the last one.
    #[inline(always)]
    fn run(&mut self, most: usize, level: &mut usize) -> Option<usize> {
        let mut len = 0;
        while self.take(1)? == 1 {
            let part = 1 << RUNS[*level];
            if len + part > most {
                return Some(most);
            }
            len += part;
            *level = (*level + 1).min(31);
            if len == most {
                return Some(len);
            }
        }
        len += self.take(RUNS[*level])? as usize;
        // A run up to the end of the line has no zero after it.
        (len < most).then_some(len)
    }

    /// Where the bytes after these bits are. There can only be zeros up to there.
    fn end(&mut self) -> Option<usize> {
        self.fill();
        let is_end = self.bytes.get(self.at).is_none_or(|&byte| byte == 0xff) && self.count < 16;
        (is_end && self.cache == 0).then_some(self.at)
    }
}
