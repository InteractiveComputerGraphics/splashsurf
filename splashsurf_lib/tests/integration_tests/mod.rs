#[cfg(feature = "io")]
pub mod test_full;
#[cfg(feature = "io")]
pub mod test_mesh;
pub mod test_neighborhood_search;
pub mod test_simple;
pub mod test_subdomains;

/// Simple deterministic pseudo-random number generator for tests (64-bit linear congruential generator)
///
/// Copy of the generator of the unit tests in `src/utils.rs` (integration tests cannot use the test-only
/// code of the library), keep both in sync.
pub struct TestRng(u64);

// Not all methods are used by the tests of every feature combination
#[allow(dead_code)]
impl TestRng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Advances the generator and returns its new state (only the upper bits are of good quality)
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    /// Returns a value in `[0, 1)` from the upper 24 bits of the next state
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Returns a value in `[0, 1)` from the upper 53 bits of the next state
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Returns a value in `0..n` from the upper 31 bits of the next state (slightly biased if `n` is not a power of two)
    pub fn next_below(&mut self, n: u64) -> u64 {
        (self.next_u64() >> 33) % n
    }
}
