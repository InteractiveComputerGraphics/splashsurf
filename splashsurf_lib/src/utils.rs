//! Internal helper functions and types

use log::info;
use rayon::prelude::*;
use std::cell::UnsafeCell;
use std::sync::atomic::AtomicU32;

/// Macro version of Option::map that allows using e.g. using the ?-operator in the map expression
///
/// For example:
/// ```ignore
/// let four: f64 = map_option!(Some(2.0_f64), val => val? * 2.0);
/// ```
macro_rules! map_option {
    ($some_optional:expr, $value_identifier:ident => $value_transformation:expr) => {
        match $some_optional {
            Some($value_identifier) => Some($value_transformation),
            None => None,
        }
    };
}

/// Wrapper for unsafe shared mutable access to a slice, disjoint access has to be ensured separately
///
/// Implementation based on: <https://stackoverflow.com/a/65182786/929037>
#[derive(Copy, Clone)]
pub(crate) struct UnsafeSlice<'a, T> {
    slice: &'a [UnsafeCell<T>],
}

// SAFETY: The wrapper allows to obtain `&mut T` (requires `T: Send`) and `&T` (requires `T: Sync`) on other threads. The
// callers of the unsafe functions have to ensure that there are no conflicting accesses.
unsafe impl<T: Send + Sync> Send for UnsafeSlice<'_, T> {}
// SAFETY: See `Send`
unsafe impl<T: Send + Sync> Sync for UnsafeSlice<'_, T> {}

impl<'a, T> UnsafeSlice<'a, T> {
    /// Wraps a slice to be able to share mutable access between threads
    pub fn new(slice: &'a mut [T]) -> Self {
        // SAFETY: `&mut` ensures unique access.
        //  See `Cell::from_mut`: https://doc.rust-lang.org/std/cell/struct.Cell.html#method.from_mut
        // SAFETY: `UnsafeCell<T>` has the same memory layout as `T`.
        //  See `Cell::as_slice_of_cells`: https://doc.rust-lang.org/std/cell/struct.Cell.html#method.as_slice_of_cells
        let ptr = slice as *mut [T] as *const [UnsafeCell<T>];
        Self {
            slice: unsafe { &*ptr },
        }
    }

    /// Returns the length of the wrapped slice
    pub fn len(&self) -> usize {
        self.slice.len()
    }

    /// Returns a mutable reference to an element of the wrapped slice without doing bounds checking, simultaneous access has to be disjoint!
    ///
    /// # Safety
    /// The index has to be in bounds. While the reference is alive, there must not be any other reference (mutable or
    /// shared) to the same element, and accesses by different threads have to be synchronized.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn get_mut_unchecked(&self, i: usize) -> &mut T {
        debug_assert!(i < self.len(), "index out of bounds");
        // SAFETY: Guaranteed by the caller
        unsafe { &mut *self.slice.get_unchecked(i).get() }
    }

    /// Returns a shared reference to an element of the wrapped slice without doing bounds checking
    ///
    /// # Safety
    /// The index has to be in bounds. While the reference is alive, there must not be a mutable reference to the same
    /// element, and previous writes by other threads have to be synchronized.
    pub unsafe fn get_unchecked(&self, i: usize) -> &T {
        debug_assert!(i < self.len(), "index out of bounds");
        // SAFETY: Guaranteed by the caller
        unsafe { &*self.slice.get_unchecked(i).get() }
    }

    /// Returns a shared reference to a range of the wrapped slice without doing bounds checking
    /// SAFETY: The range must not be modified by other threads while the reference is alive.
    /// SAFETY: Calling this method with an out-of-bounds range is undefined behavior.
    pub unsafe fn slice_unchecked(&self, start: usize, len: usize) -> &[T] {
        debug_assert!(start + len <= self.len(), "range out of bounds");
        // SAFETY: `UnsafeCell<T>` has the same memory layout as `T`, the caller guarantees that the
        // range is not modified concurrently
        unsafe {
            let cells = self.slice.get_unchecked(start..start + len);
            &*(cells as *const [UnsafeCell<T>] as *const [T])
        }
    }

    /// Returns a mutable reference to a range of the wrapped slice without doing bounds checking
    /// SAFETY: The range must not be accessed by other threads while the reference is alive.
    /// SAFETY: Calling this method with an out-of-bounds range is undefined behavior.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice_mut_unchecked(&self, start: usize, len: usize) -> &mut [T] {
        debug_assert!(start + len <= self.len(), "range out of bounds");
        // SAFETY: as above, the caller guarantees exclusive access to the range. The pointer is
        // obtained through `UnsafeCell::raw_get`, which permits writes through a shared reference.
        unsafe {
            let cells = self.slice.get_unchecked(start..start + len);
            std::slice::from_raw_parts_mut(UnsafeCell::raw_get(cells.as_ptr()), len)
        }
    }
}

/// Returns a view of the slice that allows shared mutable access with atomic operations
pub(crate) fn as_atomic_u32(slice: &mut [u32]) -> &[AtomicU32] {
    const _: () = assert!(align_of::<AtomicU32>() == align_of::<u32>());
    // SAFETY: `AtomicU32` has the same size as `u32` (guaranteed) and the same alignment (checked above), `&mut` ensures that there
    // are no non-atomic accesses during the lifetime of the returned slice
    unsafe { &*(slice as *mut [u32] as *const [AtomicU32]) }
}

/// Appends the items of all parts to `out`, the items of the parts are written in parallel
///
/// Part `i` has `offsets[i + 1] - offsets[i]` items, given by the iterator `items(i)`, which are written to
/// `out[len + offsets[i]..len + offsets[i + 1]]` (where `len` is the length of `out` before). Unlike `par_extend`
/// with an unindexed iterator (which collects the items of each task into temporary vectors and copies them
/// afterwards), this writes the items directly to their final position.
///
/// # Panics
/// Panics if `offsets` does not start at zero or if an iterator does not yield exactly the number of items of
/// its part (`out` is unchanged then).
pub(crate) fn par_extend_by_offsets<T: Send, It: Iterator<Item = T>>(
    out: &mut Vec<T>,
    offsets: &[usize],
    items: impl Fn(usize) -> It + Sync,
) {
    assert_eq!(
        offsets.first().copied().unwrap_or(0),
        0,
        "offsets have to start at zero"
    );
    let total = offsets.last().copied().unwrap_or(0);
    out.reserve(total);
    let len = out.len();

    let mut chunks = Vec::with_capacity(offsets.len().saturating_sub(1));
    let mut remaining = &mut out.spare_capacity_mut()[..total];
    for range in offsets.windows(2) {
        let (chunk, rest) = std::mem::take(&mut remaining).split_at_mut(range[1] - range[0]);
        chunks.push(chunk);
        remaining = rest;
    }
    chunks.into_par_iter().enumerate().for_each(|(i, chunk)| {
        let mut items = items(i);
        let mut written = 0;
        for (slot, item) in chunk.iter_mut().zip(items.by_ref()) {
            slot.write(item);
            written += 1;
        }
        // Required for soundness of `set_len` below: every element has to be initialized
        assert_eq!(
            written,
            chunk.len(),
            "part {i} has fewer items than expected"
        );
        assert!(
            items.next().is_none(),
            "part {i} has more items than expected"
        );
    });

    // SAFETY: The capacity was reserved above, the chunks cover `len..len + total` (the offsets start at zero
    // and the chunks are consecutive) and all their elements were initialized (checked above, a panic in a
    // task propagates before this point)
    unsafe { out.set_len(len + total) };
}

/// Returns the exclusive prefix sum of the given values
pub(crate) fn exclusive_prefix_sum(values: &[usize]) -> Vec<usize> {
    values
        .iter()
        .scan(0, |acc, &v| {
            let offset = *acc;
            *acc += v;
            Some(offset)
        })
        .collect()
}

/// Minimum number of items per chunk for [`par_num_chunks`]
const MIN_PAR_CHUNK_SIZE: usize = 1 << 14;

/// Returns the number of chunks to split `num_items` into for parallel processing
///
/// Uses `chunks_per_thread` chunks per thread of the current rayon thread pool (for load balancing), but
/// fewer chunks if they would get smaller than [`MIN_PAR_CHUNK_SIZE`] items, and at least one chunk.
/// See [`ChunkSize`] for a chunking that is configurable by a [`ParallelPolicy`].
pub(crate) fn par_num_chunks(num_items: usize, chunks_per_thread: usize) -> usize {
    (rayon::current_num_threads() * chunks_per_thread)
        .min(num_items.div_ceil(MIN_PAR_CHUNK_SIZE))
        .max(1)
}

/// Chunk size used by the parallel compaction helpers
const COMPACTION_CHUNK_SIZE: usize = 1 << 16;

/// Returns the offsets of consecutive ranges with the lengths `len(i)` for `i` in `0..n` (parallel implementation)
///
/// The result has `n + 1` entries: the exclusive prefix sum of the lengths followed by their total.
/// The function `len` is called twice per index and has to be deterministic.
pub(crate) fn par_offsets_from_lengths(
    n: usize,
    len: impl Fn(usize) -> usize + Sync,
) -> Vec<usize> {
    let chunk_sums = (0..n)
        .into_par_iter()
        .step_by(COMPACTION_CHUNK_SIZE)
        .map(|start| {
            (start..(start + COMPACTION_CHUNK_SIZE).min(n))
                .map(&len)
                .sum()
        })
        .collect::<Vec<usize>>();
    let chunk_offsets = exclusive_prefix_sum(&chunk_sums);

    let mut offsets = vec![0; n + 1];
    offsets[..n]
        .par_chunks_mut(COMPACTION_CHUNK_SIZE)
        .zip(chunk_offsets.par_iter())
        .enumerate()
        .for_each(|(chunk, (offsets, &chunk_offset))| {
            let start = chunk * COMPACTION_CHUNK_SIZE;
            let mut offset = chunk_offset;
            for (i, o) in (start..).zip(offsets.iter_mut()) {
                *o = offset;
                offset += len(i);
            }
        });
    offsets[n] = chunk_sums.iter().sum();
    offsets
}

/// Calls `f(i, &mut data[offsets[i]..offsets[i + 1]])` for all `i` in `0..offsets.len() - 1` (parallel implementation)
///
/// Panics if the offsets are decreasing or exceed the length of `data`.
pub(crate) fn par_for_each_range_mut<T: Send>(
    data: &mut [T],
    offsets: &[usize],
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    /// Number of consecutive ranges that are processed by one task
    const RANGES_PER_CHUNK: usize = 1 << 12;
    let n = offsets.len().saturating_sub(1);
    let range_len = |i: usize| {
        offsets[i + 1]
            .checked_sub(offsets[i])
            .expect("offsets have to be non-decreasing")
    };

    // Split the data into the parts of chunks of consecutive ranges
    let mut chunks = Vec::with_capacity(n.div_ceil(RANGES_PER_CHUNK));
    let mut rest = &mut data[offsets.first().copied().unwrap_or(0)..];
    for start in (0..n).step_by(RANGES_PER_CHUNK) {
        let end = (start + RANGES_PER_CHUNK).min(n);
        let chunk_len = offsets[end]
            .checked_sub(offsets[start])
            .expect("offsets have to be non-decreasing");
        let (chunk, remaining) = std::mem::take(&mut rest).split_at_mut(chunk_len);
        chunks.push((start..end, chunk));
        rest = remaining;
    }

    chunks.into_par_iter().for_each(|(indices, mut chunk)| {
        for i in indices {
            let (range, remaining) = std::mem::take(&mut chunk).split_at_mut(range_len(i));
            f(i, range);
            chunk = remaining;
        }
    });
}

/// Counts per chunk of [`COMPACTION_CHUNK_SIZE`] indices how many of the indices `0..n` are selected by `keep`
fn par_count_kept_per_chunk(n: usize, keep: &(impl Fn(usize) -> bool + Sync)) -> Vec<usize> {
    (0..n)
        .into_par_iter()
        .step_by(COMPACTION_CHUNK_SIZE)
        .map(|start| {
            (start..(start + COMPACTION_CHUNK_SIZE).min(n))
                .filter(|&i| keep(i))
                .count()
        })
        .collect()
}

/// Returns `get(i)` for all indices `i` in `0..n` for which `keep(i)` returns `true`, in ascending order of `i` (parallel implementation)
///
/// The function `keep` has to be deterministic, it is evaluated twice per index.
pub(crate) fn par_filter_map_indices<T: Send>(
    n: usize,
    keep: impl Fn(usize) -> bool + Sync,
    get: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    let chunk_counts = par_count_kept_per_chunk(n, &keep);
    let total = chunk_counts.iter().sum();

    // Split the (uninitialized) output storage into the ranges filled by each chunk
    let mut filtered = Vec::with_capacity(total);
    let mut chunk_outputs = Vec::with_capacity(chunk_counts.len());
    let mut rest = &mut filtered.spare_capacity_mut()[..total];
    for &count in chunk_counts.iter() {
        let (current, remaining) = rest.split_at_mut(count);
        chunk_outputs.push(current);
        rest = remaining;
    }

    chunk_outputs
        .into_par_iter()
        .enumerate()
        .for_each(|(chunk, output)| {
            let start = chunk * COMPACTION_CHUNK_SIZE;
            let kept = (start..(start + COMPACTION_CHUNK_SIZE).min(n)).filter(|&i| keep(i));
            let mut written = 0;
            for (out, i) in output.iter_mut().zip(kept) {
                out.write(get(i));
                written += 1;
            }
            assert_eq!(
                written,
                output.len(),
                "filter predicate is not deterministic"
            );
        });

    // SAFETY: All `total` elements were initialized above (checked by the assertion in each chunk)
    unsafe { filtered.set_len(total) };
    filtered
}

/// Returns all elements `items[i]` for which `keep(i)` returns `true` in their original order (parallel implementation)
///
/// The function `keep` has to be deterministic, it is evaluated twice per index.
pub(crate) fn par_filter_indexed<T: Copy + Send + Sync>(
    items: &[T],
    keep: impl Fn(usize) -> bool + Sync,
) -> Vec<T> {
    par_filter_map_indices(items.len(), keep, |i| items[i])
}

/// Returns all indices `i` with `flags[i] == true` in ascending order (parallel implementation)
pub(crate) fn par_true_indices(flags: &[bool]) -> Vec<usize> {
    par_filter_map_indices(flags.len(), |i| flags[i], |i| i)
}

/// Returns for each index `i` in `0..n` the number of indices `j < i` with `keep(j) == true` (parallel implementation)
///
/// For indices with `keep(i) == true` this is the new index after removing all other indices. Also
/// returns the total number of kept indices. The function `keep` has to be deterministic.
pub(crate) fn par_compacted_indices(
    n: usize,
    keep: impl Fn(usize) -> bool + Sync,
) -> (Vec<usize>, usize) {
    let chunk_counts = par_count_kept_per_chunk(n, &keep);
    let chunk_offsets = exclusive_prefix_sum(&chunk_counts);

    let mut new_indices = vec![0; n];
    new_indices
        .par_chunks_mut(COMPACTION_CHUNK_SIZE)
        .zip(chunk_offsets.par_iter())
        .enumerate()
        .for_each(|(chunk, (new_indices, &offset))| {
            let mut counter = offset;
            for (j, new_index) in new_indices.iter_mut().enumerate() {
                *new_index = counter;
                if keep(chunk * COMPACTION_CHUNK_SIZE + j) {
                    counter += 1;
                }
            }
        });
    (new_indices, chunk_counts.iter().sum())
}

/// Ensures that at least the specified total capacity is reserved for the given vector
pub(crate) fn reserve_total<T>(vec: &mut Vec<T>, total_capacity: usize) {
    vec.reserve(total_capacity.saturating_sub(vec.len()));
}

/// Resizes the given vector to the given length and fills new entries with `value.clone()`, parallel or sequential depending on runtime parameter
#[allow(unused)]
pub(crate) fn resize_and_fill<T: Clone + Send + Sync>(
    vec: &mut Vec<T>,
    new_len: usize,
    value: T,
    par: bool,
) {
    if par {
        par_resize_and_fill(vec, new_len, value);
    } else {
        seq_resize_and_fill(vec, new_len, value);
    }
}

/// Resizes the given vector to the given length and fills new entries with `value.clone()`, sequential version
#[allow(unused)]
pub(crate) fn seq_resize_and_fill<T: Clone>(vec: &mut Vec<T>, new_len: usize, value: T) {
    let old_len = vec.len();
    vec.iter_mut()
        .take(old_len.min(new_len))
        .for_each(|v| *v = value.clone());
    vec.resize(new_len, value);
}

/// Resizes the given vector to the given length and fills new entries with `value.clone()`, parallel version
#[allow(unused)]
pub(crate) fn par_resize_and_fill<T: Clone + Send + Sync>(
    vec: &mut Vec<T>,
    new_len: usize,
    value: T,
) {
    let old_len = vec.len();
    vec.par_iter_mut()
        .with_min_len(8)
        .take(old_len.min(new_len))
        .for_each(|v| *v = value.clone());
    vec.resize(new_len, value);
}

pub struct ParallelPolicy {
    pub min_task_size: usize,
    pub tasks_per_thread: usize,
}

impl Default for ParallelPolicy {
    fn default() -> Self {
        Self {
            min_task_size: 256,
            tasks_per_thread: 8,
        }
    }
}

/// Chunking of items for parallel processing according to a [`ParallelPolicy`]
///
/// See [`par_num_chunks`] for a simpler chunking with a fixed minimum chunk size.
pub(crate) struct ChunkSize {
    pub num_items: usize,
    pub num_chunks: usize,
    pub chunk_size: usize,
}

impl ChunkSize {
    pub(crate) fn new(parallel_policy: &ParallelPolicy, num_items: usize) -> Self {
        let num_threads = rayon::current_num_threads();

        // Chunks size for 1 chunk per thread
        let equal_distribution = num_items / num_threads;

        let chunk_size = if parallel_policy.min_task_size > equal_distribution {
            // Ensure that at every thread gets some data
            equal_distribution
        } else {
            // Ensure that there are the desired amount of tasks/chunks per thread
            let num_tasks = parallel_policy.tasks_per_thread * num_threads;

            (num_items / num_tasks).max(parallel_policy.min_task_size)
        }
        // Ensure that we don't have less than a minimum number of items per thread
        .max(16);

        // Compute the number of chunks needed
        let num_chunks = if num_items.is_multiple_of(chunk_size) {
            num_items / chunk_size
        } else {
            num_items / chunk_size + 1
        };

        Self {
            num_items,
            num_chunks,
            chunk_size,
        }
    }

    pub(crate) fn log<S1: AsRef<str>, S2: AsRef<str>>(&self, item_name: S1, purpose: S2) {
        info!(
            "Splitting {} {} into {} chunks (with {} particles each) for {}",
            self.num_items,
            item_name.as_ref(),
            self.num_chunks,
            self.chunk_size,
            purpose.as_ref(),
        );
    }

    pub(crate) fn with_log<S1: AsRef<str>, S2: AsRef<str>>(
        self,
        item_name: S1,
        purpose: S2,
    ) -> Self {
        self.log(item_name, purpose);
        self
    }
}

/// SIMD instruction set extensions for which this crate has specialized implementations
#[allow(dead_code)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum SimdFeatures {
    /// AVX2, FMA and POPCNT (every CPU with AVX2 supports POPCNT, it is only checked for completeness)
    Avx2Fma,
    Neon,
}

/// Returns the SIMD instruction set extensions supported by the CPU (detected at runtime) that are used by this crate
pub(crate) fn detect_simd_support() -> Option<SimdFeatures> {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("popcnt")
        {
            return Some(SimdFeatures::Avx2Fma);
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Some(SimdFeatures::Neon);
        }
    }

    None
}

/// Returns the reference as a reference to `U` if `T` and `U` are the same type
///
/// Together with the other `try_cast` functions, this allows to use specialized implementations
/// (e.g. SIMD for `f32`) in generic code.
pub(crate) fn try_cast_ref<T: 'static, U: 'static>(value: &T) -> Option<&U> {
    (value as &dyn std::any::Any).downcast_ref()
}

/// Returns the mutable reference as a mutable reference to `U` if `T` and `U` are the same type
pub(crate) fn try_cast_mut<T: 'static, U: 'static>(value: &mut T) -> Option<&mut U> {
    (value as &mut dyn std::any::Any).downcast_mut()
}

/// Returns the slice as a slice of `U` if `T` and `U` are the same type
pub(crate) fn try_cast_slice<T: 'static, U: 'static>(slice: &[T]) -> Option<&[U]> {
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<U>() {
        // SAFETY: `T` and `U` are the same type
        Some(unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<U>(), slice.len()) })
    } else {
        None
    }
}

/// Returns the mutable slice as a mutable slice of `U` if `T` and `U` are the same type
pub(crate) fn try_cast_slice_mut<T: 'static, U: 'static>(slice: &mut [T]) -> Option<&mut [U]> {
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<U>() {
        // SAFETY: `T` and `U` are the same type
        Some(unsafe { std::slice::from_raw_parts_mut(slice.as_mut_ptr().cast::<U>(), slice.len()) })
    } else {
        None
    }
}

/// Simple deterministic pseudo-random number generator for tests (64-bit linear congruential generator)
///
/// The integration tests have a copy of this generator in `tests/integration_tests/mod.rs`, keep both in sync.
#[cfg(test)]
pub(crate) struct TestRng(u64);

#[cfg(test)]
impl TestRng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Advances the generator and returns its new state (only the upper bits are of good quality)
    pub(crate) fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0
    }

    /// Returns a value in `[0, 1)` from the upper 24 bits of the next state
    pub(crate) fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Returns a value in `[0, 1)` from the upper 53 bits of the next state
    pub(crate) fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Returns a value in `0..n` from the upper 31 bits of the next state (slightly biased if `n` is not a power of two)
    pub(crate) fn next_below(&mut self, n: u64) -> u64 {
        (self.next_u64() >> 33) % n
    }
}

/// FNV-1a hash of the bits of all values, for tests that compare the results of different architectures
#[cfg(test)]
pub(crate) fn hash_f32_values(values: &[f32]) -> u64 {
    values
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .fold(0xcbf29ce484222325_u64, |hash, byte| {
            (hash ^ byte as u64).wrapping_mul(0x100000001b3)
        })
}

/// Environment variable that turns tests skipping their SIMD code into failures (see [`simd_support_for_tests`])
#[cfg(test)]
const REQUIRE_SIMD_TESTS_ENV: &str = "SPLASHSURF_REQUIRE_SIMD_TESTS";

/// Returns the SIMD instruction set extensions supported by the CPU, for tests of the SIMD implementations
///
/// A test that cannot run its SIMD code on the current CPU still reports as passed. So that this does not
/// go unnoticed, this function prints a note in that case (shown for failed tests or with `--nocapture`)
/// and panics instead if the environment variable `SPLASHSURF_REQUIRE_SIMD_TESTS` is set (as in the CI,
/// whose runners all support SIMD). Note that x86 builds running under emulation (e.g. Rosetta 2 on
/// Apple silicon) do not support AVX2.
#[cfg(test)]
pub(crate) fn simd_support_for_tests(test_name: &str) -> Option<SimdFeatures> {
    let simd = detect_simd_support();
    if simd.is_none() {
        assert!(
            std::env::var_os(REQUIRE_SIMD_TESTS_ENV).is_none(),
            "{test_name}: the CPU supports none of the SIMD implementations, but {REQUIRE_SIMD_TESTS_ENV} is set"
        );
        eprintln!(
            "{test_name}: the CPU supports none of the SIMD implementations, they are not tested"
        );
    }
    simd
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_par_offsets_from_lengths() {
        for n in [
            0,
            1,
            5,
            COMPACTION_CHUNK_SIZE,
            3 * COMPACTION_CHUNK_SIZE + 7,
        ] {
            let len = |i: usize| (i * 7919) % 13;
            let mut expected = vec![0];
            for i in 0..n {
                expected.push(expected[i] + len(i));
            }
            assert_eq!(par_offsets_from_lengths(n, len), expected, "n = {n}");
        }
    }

    #[test]
    fn test_par_for_each_range_mut() {
        let offsets = par_offsets_from_lengths(10_000, |i| i % 5);
        let mut data = vec![usize::MAX; offsets[10_000] + 3];
        par_for_each_range_mut(&mut data[..], &offsets, |i, range| {
            assert_eq!(range.len(), i % 5);
            range.fill(i);
        });
        for i in 0..10_000 {
            assert!(data[offsets[i]..offsets[i + 1]].iter().all(|&v| v == i));
        }
        assert!(data[offsets[10_000]..].iter().all(|&v| v == usize::MAX));
    }

    /// The parts are appended in order, also to a non-empty vector and with empty parts
    #[test]
    fn test_par_extend_by_offsets() {
        let parts: Vec<Vec<usize>> = vec![
            vec![],
            vec![1, 2, 3],
            vec![],
            (4..10_000).collect(),
            vec![10_000],
        ];
        let offsets = std::iter::once(0)
            .chain(parts.iter().scan(0, |offset, part| {
                *offset += part.len();
                Some(*offset)
            }))
            .collect::<Vec<_>>();
        let mut out = vec![0];
        par_extend_by_offsets(&mut out, &offsets, |i| parts[i].iter().copied());
        assert_eq!(out, (0..=10_000).collect::<Vec<_>>());

        let mut out = Vec::<usize>::new();
        par_extend_by_offsets(&mut out, &[], |_| std::iter::empty());
        par_extend_by_offsets(&mut out, &[0], |_| std::iter::empty());
        assert!(out.is_empty());
    }

    /// A part with fewer or more items than given by the offsets panics (instead of exposing uninitialized memory)
    #[test]
    #[should_panic(expected = "fewer items")]
    fn test_par_extend_by_offsets_too_few_items() {
        let mut out = Vec::<usize>::new();
        par_extend_by_offsets(&mut out, &[0, 2, 4], |i| 0..(if i == 1 { 1 } else { 2 }));
    }

    #[test]
    #[should_panic(expected = "more items")]
    fn test_par_extend_by_offsets_too_many_items() {
        let mut out = Vec::<usize>::new();
        par_extend_by_offsets(&mut out, &[0, 2], |_| 0..3);
    }
}
