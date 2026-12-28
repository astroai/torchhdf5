//! Tables by addresses and other numbers. Each structure of a file is looked up several times, and the hash of the standard
//! library takes longer than the rest of that.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::sync::LazyLock;

pub type Map<K, V> = HashMap<K, V, Quick>;
pub type Set<K> = HashSet<K, Quick>;

/// Another one in every process, so that nobody can make a file whose addresses all have the same hash.
static SEED: LazyLock<u64> = LazyLock::new(|| RandomState::new().hash_one(0));

/// Makes the hash of a few numbers.
#[derive(Clone, Copy, Default)]
pub struct Quick;

impl BuildHasher for Quick {
    type Hasher = Mix;

    fn build_hasher(&self) -> Mix {
        Mix(*SEED)
    }
}

pub struct Mix(u64);

impl Hasher for Mix {
    fn write_u64(&mut self, number: u64) {
        // An odd number whose bits look random. Both halves of the product count, because the table uses the lowest and the
        // highest bits.
        let product = u128::from(self.0 ^ number) * 0x9e37_79b9_7f4a_7c15;
        self.0 = product as u64 ^ (product >> 64) as u64;
    }

    fn write(&mut self, bytes: &[u8]) {
        for part in bytes.chunks(8) {
            let mut number = [0; 8];
            number[..part.len()].copy_from_slice(part);
            self.write_u64(u64::from_le_bytes(number));
        }
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_spread() {
        // Addresses are multiples of 8, and numbers of blocks follow each other.
        for step in [1, 8, 512, 1 << 14, 1 << 32] {
            for shift in [0, 57] {
                let mut counts = [0; 128];
                (0..12_800).for_each(|i: u64| counts[(Quick.hash_one(i * step) >> shift) as usize % 128] += 1);
                assert!(counts.iter().all(|count| (40..200).contains(count)), "{step} {shift}: {counts:?}");
            }
        }
    }
}
