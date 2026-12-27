//! Random orders.

/// Puts items into a random order, which is always the same one for a seed. Every order is as likely as any other, as far
/// as 64 bits can tell.
pub fn shuffle<T>(items: &mut [T], seed: u64) {
    let mut dice = Dice(seed);
    for last in (1..items.len()).rev() {
        items.swap(last, dice.below(last as u64 + 1) as usize);
    }
}

/// SplitMix64 by Steele, Lea and Flood, which is quick, and random enough for the order of samples.
struct Dice(u64);

impl Dice {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut bits = self.0;
        bits = (bits ^ (bits >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        bits = (bits ^ (bits >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        bits ^ (bits >> 31)
    }

    /// A number from 0 to before `end`, all with the same chance. That is the method of Lemire, which hardly ever needs a
    /// division, and throws away what would make some numbers more likely.
    fn below(&mut self, end: u64) -> u64 {
        loop {
            let wide = u128::from(self.next()) * u128::from(end);
            let (high, low) = ((wide >> 64) as u64, wide as u64);
            if low >= end || low >= end.wrapping_neg() % end {
                return high;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shuffled(count: u64, seed: u64) -> Vec<u64> {
        let mut items: Vec<u64> = (0..count).collect();
        shuffle(&mut items, seed);
        items
    }

    #[test]
    fn every_item_stays_and_every_seed_has_its_own_order() {
        for count in [0, 1, 2, 1000] {
            let mut items = shuffled(count, 5);
            assert_eq!(items, shuffled(count, 5));
            items.sort_unstable();
            assert!(items.into_iter().eq(0..count));
        }
        assert_ne!(shuffled(1000, 5), shuffled(1000, 6));
    }

    #[test]
    fn all_orders_are_as_likely() {
        const TRIES: u64 = 240_000;
        let mut found = std::collections::BTreeMap::new();
        (0..TRIES).for_each(|seed| *found.entry(shuffled(4, seed)).or_insert(0u64) += 1);
        assert_eq!(found.len(), 24);
        // Each comes 10,000 times, and by chance 100 more or less.
        assert!(found.values().all(|&count| count.abs_diff(TRIES / 24) < 500), "{found:?}");
    }
}
