//! Loops that the compiler makes with the widest vectors of the processor on which they run.

/// A loop. Its `run` needs `#[inline(always)]`, so that it is compiled again with each set of instructions.
pub trait Work {
    fn run(self);
}

#[cfg(target_arch = "x86_64")]
pub fn run(work: impl Work) {
    #[target_feature(enable = "avx2,bmi2")]
    fn with_avx2(work: impl Work) {
        work.run();
    }
    if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("bmi2") {
        // SAFETY: the processor has these instructions.
        return unsafe { with_avx2(work) };
    }
    work.run();
}

/// Other processors that Rust compiles for have all of their vectors switched on already.
#[cfg(not(target_arch = "x86_64"))]
pub fn run(work: impl Work) {
    work.run();
}

/// Puts the byte `bytes[order[i]]` at `i`, and 0 where the number is 128 or more. The others have to be below 16.
#[inline(always)]
pub fn pick(bytes: [u8; 16], order: &[u8; 16]) -> [u8; 16] {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("ssse3") {
        use std::arch::x86_64::{__m128i, _mm_shuffle_epi8};
        // SAFETY: the processor has this instruction, and all of these types are 16 bytes of which each value is fine.
        return unsafe {
            let [bytes, order] = [bytes, *order].map(|bytes| std::mem::transmute::<[u8; 16], __m128i>(bytes));
            std::mem::transmute::<__m128i, [u8; 16]>(_mm_shuffle_epi8(bytes, order))
        };
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        use std::arch::aarch64::{uint8x16_t, vqtbl1q_u8};
        // SAFETY: Rust compiles for no processor of this kind that lacks it, and each value of these 16 bytes is fine.
        unsafe {
            let [bytes, order] = [bytes, *order].map(|bytes| std::mem::transmute::<[u8; 16], uint8x16_t>(bytes));
            std::mem::transmute::<uint8x16_t, [u8; 16]>(vqtbl1q_u8(bytes, order))
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
    order.map(|i| if i < 128 { bytes[usize::from(i % 16)] } else { 0 })
}

#[cfg(test)]
mod tests {
    #[test]
    fn bytes_are_picked() {
        let bytes = std::array::from_fn(|i| i as u8 + 1);
        let order = [3, 3, 255, 0, 15, 128, 7, 6, 5, 4, 200, 1, 2, 8, 9, 10];
        assert_eq!(super::pick(bytes, &order), [4, 4, 0, 1, 16, 0, 8, 7, 6, 5, 0, 2, 3, 9, 10, 11]);
    }
}
