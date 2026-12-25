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
//! The computations are written for the vector type [`SimdF32x8`] and executed as a [`SimdOperation`](crate::simd::SimdOperation),
//! so the results are bit-identical on all architectures (see [`simd`](crate::simd)).

// There is no implementation of the vector type for other architectures
#![cfg_attr(
    not(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86")),
    allow(dead_code)
)]

use crate::kernel::CubicSplineKernelFusedF32;
use crate::simd::{LANES, SimdF32, SimdF32x8};
use nalgebra::Vector3;

/// Factor for the squared support radius to find particles or grid points that may be inside of the support
///
/// The enlargement is orders of magnitude larger than the rounding errors of the squared distances, so nothing inside of
/// the support is ever skipped. Everything outside gets a contribution of exactly zero.
pub(crate) const SUPPORT_SQ_ENLARGEMENT: f32 = 1.0001;

/// The neighbor candidates of a group of points, stored as separate arrays (reused for subsequent groups)
///
/// Invariant: `data` has `NUM_ARRAYS * stride` values and all `num_vectors` vectors fit into the `stride` values of an array.
#[derive(Default)]
pub(crate) struct CandidateBuffer {
    /// Storage of all arrays, array `c` starts at `c * stride`: x, y and z coordinates, volumes and weighted quantities
    data: Vec<f32>,
    /// Allocated length of each array
    stride: usize,
    /// Number of vectors per array
    num_vectors: usize,
}

/// Number of arrays in a [`CandidateBuffer`]
const NUM_ARRAYS: usize = 5;

impl CandidateBuffer {
    /// Collects the particles in the given ranges that might be within the support radius of any point in the bounding box `[min, max]`
    ///
    /// The candidates keep the order of the particles. The last vector is padded with particles at infinity,
    /// which do not contribute to any sum. The values per particle in `values` are only collected if `VALUES` is set.
    ///
    /// # Safety
    /// The CPU has to support the instruction set extensions of the vector type.
    ///
    /// # Panics
    /// Panics if a range is invalid for the positions (or the values).
    #[inline(always)]
    pub(crate) unsafe fn gather<V: SimdF32x8, const VALUES: bool>(
        &mut self,
        positions: &[Vector3<f32>],
        values: &[[f32; 2]],
        ranges: &[(usize, usize)],
        [min, max]: [Vector3<f32>; 2],
        support_radius: f32,
    ) {
        let mut num_candidates = 0;
        for &(start, end) in ranges {
            assert!(start <= end && end <= positions.len());
            assert!(!VALUES || end <= values.len());
            num_candidates += end - start;
        }
        // Space for one additional vector, because full vectors are stored at the end of the arrays
        if self.stride < num_candidates + LANES {
            let stride = (num_candidates + LANES).max(2 * self.stride);
            let num_values = stride
                .checked_mul(NUM_ARRAYS)
                .expect("too many neighbor candidates");
            // The old vectors are invalid from here on
            self.num_vectors = 0;
            self.data.clear();
            self.data.resize(num_values, 0.0);
            self.stride = stride;
        }
        let data = self.data.as_mut_ptr();
        let stride = self.stride;

        // SAFETY: The instruction set extensions are supported (guaranteed by the caller). At most
        // `num_candidates` values are stored per array, so every store of a full vector starts at most at this
        // index and stays in the array. Vectors are only loaded if they are completely inside of the slices.
        unsafe {
            let min = [V::splat(min.x), V::splat(min.y), V::splat(min.z)];
            let max = [V::splat(max.x), V::splat(max.y), V::splat(max.z)];
            let max_squared_distance =
                V::splat(support_radius * support_radius * SUPPORT_SQ_ENLARGEMENT);

            let mut n = 0;
            for &(start, end) in ranges {
                let mut p = start;
                while p < end {
                    let len = (end - p).min(LANES);
                    let position = if p + LANES <= positions.len() {
                        V::load_vectors(positions.as_ptr().add(p))
                    } else {
                        let mut last = [Vector3::zeros(); LANES];
                        last[..len].copy_from_slice(&positions[p..p + len]);
                        V::load_vectors(last.as_ptr())
                    };

                    // Squared distance to the bounding box
                    let mut squared_distance = V::splat(0.0);
                    for d in 0..3 {
                        let distance = min[d]
                            .sub(position[d])
                            .max(position[d].sub(max[d]))
                            .max_zero();
                        squared_distance = distance.mul_add(distance, squared_distance);
                    }
                    let in_range = ((1_u32 << len) - 1) as u8;
                    let mask = squared_distance.less_than(max_squared_distance) & in_range;

                    for (d, coordinate) in position.into_iter().enumerate() {
                        coordinate.store_selected(mask, data.add(d * stride + n));
                    }
                    if VALUES {
                        let value = if p + LANES <= values.len() {
                            V::load_pairs(values.as_ptr().add(p))
                        } else {
                            let mut last = [[0.0; 2]; LANES];
                            last[..len].copy_from_slice(&values[p..p + len]);
                            V::load_pairs(last.as_ptr())
                        };
                        value[0].store_selected(mask, data.add(3 * stride + n));
                        value[1].store_selected(mask, data.add(4 * stride + n));
                    }
                    n += mask.count_ones() as usize;
                    p += LANES;
                }
            }

            self.num_vectors = n.div_ceil(LANES);
            let padding = n..self.num_vectors * LANES;
            for d in 0..3 {
                self.data[d * stride..][padding.clone()].fill(f32::INFINITY);
            }
            if VALUES {
                self.data[3 * stride..][padding.clone()].fill(0.0);
                self.data[4 * stride..][padding].fill(0.0);
            }
        }
    }

    /// Returns the number of vectors in the buffer
    #[inline(always)]
    pub(crate) fn num_vectors(&self) -> usize {
        self.num_vectors
    }

    /// Returns the squared distances between the point and the candidates of vector `i`
    ///
    /// # Safety
    /// The CPU has to support the instruction set extensions of the vector type and `i` has to be less than [`Self::num_vectors`].
    #[inline(always)]
    pub(crate) unsafe fn squared_distances<V: SimdF32x8>(&self, i: usize, point: [V; 3]) -> V {
        debug_assert!(i < self.num_vectors);
        // SAFETY: Vector `i` is one of the vectors (guaranteed by the caller), which are inside of all arrays (see `Self`)
        unsafe {
            let ptr = self.data.as_ptr().add(i * LANES);
            let dx = V::load(ptr).sub(point[0]);
            let dy = V::load(ptr.add(self.stride)).sub(point[1]);
            let dz = V::load(ptr.add(2 * self.stride)).sub(point[2]);
            dz.mul_add(dz, dy.mul_add(dy, dx.mul(dx)))
        }
    }

    /// Returns the values per particle of the candidates of vector `i` (only available if they were collected)
    ///
    /// # Safety
    /// The CPU has to support the instruction set extensions of the vector type and `i` has to be less than [`Self::num_vectors`].
    #[inline(always)]
    pub(crate) unsafe fn values<V: SimdF32x8>(&self, i: usize) -> [V; 2] {
        debug_assert!(i < self.num_vectors);
        // SAFETY: Vector `i` is one of the vectors (guaranteed by the caller), which are inside of all arrays (see `Self`)
        unsafe {
            let ptr = self.data.as_ptr().add(3 * self.stride + i * LANES);
            [V::load(ptr), V::load(ptr.add(self.stride))]
        }
    }
}

/// Vectorized evaluation of the terms of [`CubicSplineKernelFusedF32`]
#[derive(Copy, Clone)]
pub(crate) struct SupportKernel<V: SimdF32> {
    inv_h: V,
    one: V,
    half: V,
}

impl<V: SimdF32> SupportKernel<V> {
    /// Broadcasts the constants of the kernel
    ///
    /// # Safety
    /// The CPU has to support the instruction set extensions of the vector type.
    #[inline(always)]
    pub(crate) unsafe fn new(kernel: &CubicSplineKernelFusedF32) -> Self {
        // SAFETY: Guaranteed by the caller
        unsafe {
            Self {
                inv_h: V::splat(kernel.inv_h()),
                one: V::splat(1.0),
                half: V::splat(0.5),
            }
        }
    }

    /// Returns `v = max(1 - q, 0)` and `u = max(1/2 - q, 0)` for the given squared distances, the kernel is `2 sigma v^3 - 8 sigma u^3`
    ///
    /// Both are zero outside of the support, for infinite distances and for NaN.
    #[inline(always)]
    pub(crate) fn terms(&self, squared_distances: V) -> (V, V) {
        let v = squared_distances
            .sqrt()
            .neg_mul_add(self.inv_h, self.one)
            .max_zero();
        let u = v.sub(self.half).max_zero();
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
        unsafe fn run<V: SimdF32x8>(self) {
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

                // SAFETY: The instruction set extensions are supported (guaranteed by the caller)
                unsafe { buffer.gather::<V, true>(&positions, &values, &ranges, bounds, h) };
                assert_eq!(buffer.num_vectors(), selected.len().div_ceil(LANES));
                for k in 0..buffer.num_vectors() * LANES {
                    let actual: [f32; 5] =
                        std::array::from_fn(|c| buffer.data[c * buffer.stride + k]);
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
}
