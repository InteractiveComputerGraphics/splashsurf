//! Vectorized evaluation of SPH sums for groups of nearby points (`f32` with NEON or AVX2)
//!
//! The particle densities and the interpolation of scalar quantities evaluate sums over all particles in the
//! support of many points. Points in the same cell of a background grid have the same neighbor candidates (the
//! particles in the 27 cells around them), so the candidates are collected only once per cell:
//!  1. [`CandidateBuffer::gather`] copies the candidates into separate arrays per coordinate and omits those
//!     that are outside of the support of every point of the group (tested with the bounding box of the points).
//!  2. [`SupportKernel`] evaluates the kernel for all remaining candidates without testing whether they are
//!     inside of the support of the individual point. The branch-free form of the kernel (see
//!     [`CubicSplineKernelFusedF32`]) is exactly zero outside, so no neighbor lists are needed.
//!
//! The computations use vectors with eight lanes on all architectures, so the results are bit-identical
//! (see [`simd`](crate::simd)).

// There are no SIMD implementations for other architectures
#![cfg_attr(
    not(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86")),
    allow(dead_code)
)]

use crate::kernel::CubicSplineKernelFusedF32;
use crate::simd::{LANES, SimdLevel};
use fearless_simd::{f32x8, prelude::*};
use nalgebra::Vector3;

/// Factor for the squared support radius to find particles or grid points that may be inside of the support
///
/// The enlargement is orders of magnitude larger than the rounding errors of the squared distances, so nothing inside of
/// the support is ever skipped. Everything outside gets a contribution of exactly zero.
pub(crate) const SUPPORT_SQ_ENLARGEMENT: f32 = 1.0001;

/// The neighbor candidates of a group of points, stored as separate arrays (reused for subsequent groups)
#[derive(Default)]
pub(crate) struct CandidateBuffer {
    /// The x, y and z coordinates
    coordinates: [Vec<[f32; LANES]>; 3],
    /// The two values per particle (e.g. volumes and weighted quantities)
    values: [Vec<[f32; LANES]>; 2],
    /// Number of vectors per array that contain candidates
    num_vectors: usize,
}

impl CandidateBuffer {
    /// Collects the particles in the given ranges that might be within the support radius of any point in the bounding
    /// box `[min, max]`
    ///
    /// The candidates keep the order of the particles. The last vector is padded with particles at infinity,
    /// which do not contribute to any sum. The values per particle in `values` are only collected if `VALUES` is set.
    ///
    /// # Panics
    /// Panics if a range is invalid for the positions (or the values).
    #[inline(always)]
    pub(crate) fn gather<S: SimdLevel, const VALUES: bool>(
        &mut self,
        simd: S,
        positions: &[Vector3<f32>],
        values: &[[f32; 2]],
        ranges: &[(usize, usize)],
        [min, max]: [Vector3<f32>; 2],
        support_radius: f32,
    ) {
        let mut num_candidates = 0;
        for &(start, end) in ranges {
            assert!(start <= end, "invalid range of particles");
            num_candidates += end - start;
        }
        // One additional vector, because full vectors are stored at the end of the arrays
        let len = num_candidates.div_ceil(LANES) + 1;
        let grow = |array: &mut Vec<[f32; LANES]>| {
            if array.len() < len {
                array.resize(len.max(2 * array.len()), [0.0; LANES]);
            }
        };
        self.coordinates.iter_mut().for_each(grow);
        if VALUES {
            self.values.iter_mut().for_each(grow);
        }
        // Slices of the same length, so that the compiler has to check the bounds only once for all arrays
        let mut coordinates = self
            .coordinates
            .each_mut()
            .map(|array| &mut array.as_flattened_mut()[..len * LANES]);
        let mut collected_values = self.values.each_mut().map(|array| {
            let len = if VALUES { len } else { 0 };
            &mut array.as_flattened_mut()[..len * LANES]
        });

        let (min, max) = (simd.splat_vector(&min), simd.splat_vector(&max));
        let max_squared_distance = support_radius * support_radius * SUPPORT_SQ_ENLARGEMENT;

        let mut n = 0;
        for &(start, end) in ranges {
            let mut p = start;
            while p < end {
                let len = (end - p).min(LANES);
                let mut padded = None;
                let position = simd.load_vectors(first_values(&positions[p..], len, &mut padded));

                // Squared distance to the bounding box
                let mut squared_distance = f32x8::splat(simd, 0.0);
                for d in 0..3 {
                    let distance = simd.max_zero((min[d] - position[d]).max(position[d] - max[d]));
                    squared_distance = distance.mul_add_precise(distance, squared_distance);
                }
                let in_range = ((1_u32 << len) - 1) as u8;
                let mask =
                    squared_distance.simd_lt(max_squared_distance).to_bitmask() as u8 & in_range;

                for d in 0..3 {
                    simd.store_selected(position[d], mask, vector_at(coordinates[d], n));
                }
                if VALUES {
                    let mut padded = None;
                    let [lo, hi]: &[[f32; LANES]; 2] =
                        bytemuck::cast_ref(first_values(&values[p..], len, &mut padded));
                    let (first, second) = f32x8::load_array_ref(simd, lo)
                        .deinterleave(f32x8::load_array_ref(simd, hi));
                    simd.store_selected(first, mask, vector_at(collected_values[0], n));
                    simd.store_selected(second, mask, vector_at(collected_values[1], n));
                }
                n += mask.count_ones() as usize;
                p += LANES;
            }
        }

        self.num_vectors = n.div_ceil(LANES);
        let padding = n..self.num_vectors * LANES;
        for array in &mut coordinates {
            array[padding.clone()].fill(f32::INFINITY);
        }
        if VALUES {
            for array in &mut collected_values {
                array[padding.clone()].fill(0.0);
            }
        }
    }

    /// Returns the coordinates of the collected candidates
    #[inline(always)]
    pub(crate) fn coordinates(&self) -> CandidateCoordinates<'_> {
        CandidateCoordinates {
            coordinates: self.coordinates.each_ref().map(|c| &c[..self.num_vectors]),
        }
    }

    /// Returns the values per particle of the candidates (only available if they were collected)
    #[inline(always)]
    pub(crate) fn values(&self) -> [&[[f32; LANES]]; 2] {
        self.values.each_ref().map(|v| &v[..self.num_vectors])
    }
}

/// Returns the first eight values of the slice, or its first `len` values followed by zeros if it has fewer than eight
///
/// The values are only copied (to `padded`) in the second case, i.e. at the end of the particles.
#[inline(always)]
fn first_values<'a, T: bytemuck::Zeroable + Copy>(
    slice: &'a [T],
    len: usize,
    padded: &'a mut Option<[T; LANES]>,
) -> &'a [T; LANES] {
    match slice.first_chunk() {
        Some(values) => values,
        None => {
            let padded = padded.insert([T::zeroed(); LANES]);
            padded[..len].copy_from_slice(&slice[..len]);
            padded
        }
    }
}

/// Returns the values of the vector starting at the given index
#[inline(always)]
fn vector_at(values: &mut [f32], start: usize) -> &mut [f32; LANES] {
    values[start..]
        .first_chunk_mut()
        .expect("space for a full vector")
}

/// The coordinates of the candidates in a [`CandidateBuffer`]
#[derive(Copy, Clone)]
pub(crate) struct CandidateCoordinates<'a> {
    /// The x, y and z coordinates, all slices have the same length
    coordinates: [&'a [[f32; LANES]]; 3],
}

impl CandidateCoordinates<'_> {
    /// Returns the number of vectors
    #[inline(always)]
    pub(crate) fn num_vectors(&self) -> usize {
        self.coordinates[0].len()
    }

    /// Returns the squared distances between the point and the candidates of vector `i`
    #[inline(always)]
    pub(crate) fn squared_distances<S: Simd>(&self, i: usize, point: [f32x8<S>; 3]) -> f32x8<S> {
        let simd = point[0].simd;
        let dx = f32x8::load_array_ref(simd, &self.coordinates[0][i]) - point[0];
        let dy = f32x8::load_array_ref(simd, &self.coordinates[1][i]) - point[1];
        let dz = f32x8::load_array_ref(simd, &self.coordinates[2][i]) - point[2];
        dz.mul_add_precise(dz, dy.mul_add_precise(dy, dx * dx))
    }
}

/// Vectorized evaluation of the terms of [`CubicSplineKernelFusedF32`] for vectors of type `V`
#[derive(Copy, Clone)]
pub(crate) struct SupportKernel<V> {
    neg_inv_h: V,
    one: V,
}

impl<V> SupportKernel<V> {
    /// Broadcasts the constants of the kernel
    #[inline(always)]
    pub(crate) fn new<S: Simd>(simd: S, kernel: &CubicSplineKernelFusedF32) -> Self
    where
        V: SimdFloat<S, Element = f32>,
    {
        Self {
            neg_inv_h: V::splat(simd, -kernel.inv_h()),
            one: V::splat(simd, 1.0),
        }
    }

    /// Returns `v = max(1 - q, 0)` and `u = max(1/2 - q, 0)` for the given squared distances
    ///
    /// The kernel is `2 sigma v^3 - 8 sigma u^3`.
    /// Both are zero outside of the support, for infinite distances and for NaN.
    #[inline(always)]
    pub(crate) fn terms<S: SimdLevel>(&self, simd: S, squared_distances: V) -> (V, V)
    where
        V: SimdFloat<S, Element = f32>,
    {
        let r = squared_distances.sqrt();
        let v = simd.max_zero(r.mul_add_precise(self.neg_inv_h, self.one));
        let u = simd.max_zero(v - 0.5);
        (v, u)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::{SimdOperation, run_simd};

    /// Compares the collected candidates with a scalar selection
    struct CheckGather;

    impl SimdOperation for CheckGather {
        #[inline(always)]
        fn run<S: SimdLevel>(self, simd: S) {
            let mut rng = crate::utils::TestRng::new(7);
            let mut buffer = CandidateBuffer::default();
            let h = 0.3;
            // Different numbers of particles, so that the ranges end at different positions relative to the slices
            for n in 0..60 {
                let positions: Vec<_> = (0..n)
                    .map(|_| Vector3::new(rng.next_f32(), rng.next_f32(), rng.next_f32()))
                    .collect();
                let values: Vec<_> = (0..n).map(|i| [i as f32, 1000.0 + i as f32]).collect();
                let bounds = [Vector3::repeat(0.4), Vector3::new(0.5, 0.45, 0.6)];
                let ranges = [(0, n / 3), (n / 3, n / 3), (n / 2, n)];

                let selected: Vec<usize> = ranges
                    .iter()
                    .flat_map(|&(start, end)| start..end)
                    .filter(|&i| {
                        let closest = positions[i].sup(&bounds[0]).inf(&bounds[1]);
                        (positions[i] - closest).norm_squared() < h * h * SUPPORT_SQ_ENLARGEMENT
                    })
                    .collect();

                buffer.gather::<S, true>(simd, &positions, &values, &ranges, bounds, h);
                let [x, y, z] = buffer.coordinates().coordinates;
                let [first, second] = buffer.values();
                assert_eq!(x.len(), selected.len().div_ceil(LANES));
                for k in 0..x.len() * LANES {
                    let actual = [x, y, z, first, second].map(|array| array.as_flattened()[k]);
                    let expected = match selected.get(k) {
                        Some(&i) => {
                            let (p, v) = (positions[i], values[i]);
                            [p.x, p.y, p.z, v[0], v[1]]
                        }
                        None => [f32::INFINITY, f32::INFINITY, f32::INFINITY, 0.0, 0.0],
                    };
                    assert_eq!(actual, expected, "candidate {k} of {n} particles");
                }
            }
        }
    }

    #[test]
    fn test_gather_candidates() {
        let simd = crate::utils::simd_support_for_tests("test_gather_candidates");
        assert_eq!(run_simd(CheckGather), simd.is_some());
    }

    /// Without the check, the lengths of the ranges would add up to a valid number of particles in release builds
    struct GatherInvertedRange;

    impl SimdOperation for GatherInvertedRange {
        #[inline(always)]
        fn run<S: SimdLevel>(self, simd: S) {
            let positions = [Vector3::zeros(); 30];
            let bounds = [Vector3::zeros(); 2];
            let ranges = [(10, 8), (20, 30)];
            CandidateBuffer::default().gather::<S, false>(
                simd,
                &positions,
                &[],
                &ranges,
                bounds,
                1.0,
            );
        }
    }

    #[test]
    fn test_gather_inverted_range() {
        if crate::utils::simd_support_for_tests("test_gather_inverted_range").is_none() {
            return;
        }
        let panic = std::panic::catch_unwind(|| run_simd(GatherInvertedRange)).unwrap_err();
        assert_eq!(panic.downcast_ref(), Some(&"invalid range of particles"));
    }
}
