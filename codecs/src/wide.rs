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
