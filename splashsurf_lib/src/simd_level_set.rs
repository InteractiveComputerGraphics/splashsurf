//! Vectorized evaluation of the level set of a subdomain (`f32` with NEON or AVX2)
//!
//! The level-set function of a subdomain is the sum of the kernels of all particles, weighted with their volumes.
//! For every particle, its contributions are added to all grid points inside of its support, plane by plane
//! (constant x-index):
//!  1. The ranges of grid points along y and z that may be inside of the support are computed once per plane. The
//!     range along z is that of the row closest to the particle, which contains the ranges of all other rows.
//!  2. All rows in the range along y are updated with full vectors in the same range along z. The number of
//!     vectors is a compile-time constant of the innermost loops, which are therefore completely unrolled.
//!
//! The coordinates of the grid points are computed once per subdomain, so that only the squared distances along the
//! three axes have to be computed per particle.
//!
//! No lanes are masked, because the kernel gives exactly zero contributions for all grid points outside of the
//! support (see [`CubicSplineKernelFusedF32`]). The visited ranges therefore do not affect the results, so that
//! neighboring subdomains compute identical values on their common boundary
//! (see [consistency at subdomain boundaries](crate::dense_subdomains#consistency-at-subdomain-boundaries)).
//! This requires finite particle volumes, i.e. positive particle densities.
//!
//! The last vector of a row may extend beyond the range of the row and even into the next row. The squared
//! distances of these grid points are padded with infinity, so they also get a contribution of zero. Adding zero
//! does not change their values (they are never `-0.0`), and no other thread accesses the grid of the subdomain.
//!
//! The native vector type is used (instead of a fixed number of lanes), because the rows are short, so the shortest
//! vectors visit the fewest grid points outside of the support.

// There are no SIMD implementations for other architectures
#![cfg_attr(
    not(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86")),
    allow(dead_code)
)]

use crate::dense_subdomains::{
    DensityGridLoopParameters, SubdomainGridPoints, particle_influence_aabb,
};
use crate::kernel::{CubicSplineKernel, CubicSplineKernelFusedF32, SymmetricKernel3d};
use crate::level_set_grid::LevelSetGrid;
use crate::profile;
use crate::simd::{SimdLevel, SimdOperation};
use crate::simd_sums::{SUPPORT_SQ_ENLARGEMENT, SupportKernel};
use fearless_simd::prelude::*;
use nalgebra::Vector3;
use std::ops::Range;

/// Enlargement of the ranges of grid points that may be inside of the support in units of cells
///
/// This covers the rounding errors of the range computation, which grow with the magnitude of the global grid indices
/// (about `1e-3` cells for `10^4` cells per dimension of the global grid).
const RANGE_SLACK_CELLS: f32 = 0.05;

/// Maximum number of vectors per row that are updated in a single pass over the rows of a plane
const MAX_VECTORS_PER_PASS: usize = 4;

/// Adds the contributions of all particles to the level-set values of a subdomain
///
/// # Panics
/// Panics if the level-set grid and the subdomain marching cubes grid have different numbers of points.
pub(crate) struct EvaluateLevelSet<'a> {
    pub levelset_grid: &'a mut LevelSetGrid<f32>,
    pub particles: &'a [Vector3<f32>],
    pub particle_densities: &'a [f32],
    pub params: &'a DensityGridLoopParameters<'a, i64, f32>,
    pub kernel: &'a CubicSplineKernel<f32>,
}

impl SimdOperation for EvaluateLevelSet<'_> {
    #[inline(always)]
    fn run<S: SimdLevel>(self, simd: S) {
        profile!("density grid loop (simd)");

        let DensityGridLoopParameters {
            cube_radius,
            particle_rest_mass,
            ..
        } = *self.params;
        // Local copy of the grid (see `DensityGridLoopParameters`)
        let mc_grid = &self.params.subdomain_mc_grid.clone();
        let points = SubdomainGridPoints::new(self.params);

        let points_per_dim = mc_grid.points_per_dim().map(|n| n as usize);
        assert_eq!(
            self.levelset_grid.points_per_dim(),
            points_per_dim,
            "the level-set grid has to be reset to the size of the subdomain grid"
        );
        let [_, _, dim_z] = points_per_dim;

        let support_radius = self.kernel.compact_support_radius();
        let max_squared_distance = support_radius * support_radius * SUPPORT_SQ_ENLARGEMENT;
        let kernel = CubicSplineKernelFusedF32::new(support_radius);
        let simd_kernel = SupportKernel::new(simd, &kernel);

        // Along each axis, a particle can reach the two grid points of its cell and `cube_radius` more points on both
        // sides (see `particle_influence_aabb`)
        let max_influence_points = 2 * cube_radius as usize + 2;
        // Tables of values per grid point along each axis, followed by space for one vector
        let [len_x, len_y, len_z] = points_per_dim.map(|n| n + S::f32s::LEN);
        let len_sq = max_influence_points + S::f32s::LEN;
        let mut tables = CachePaddedTables::new([len_x, len_y, len_z, len_sq, len_sq, len_sq]);
        // Coordinates of all grid points of the subdomain, and squared distances between the current particle and the
        // grid points that it can reach
        let [xs, ys, zs, dx_sq, dy_sq, dz_sq] = tables.as_mut_slices();
        for (axis, table) in [&mut *xs, &mut *ys, &mut *zs].into_iter().enumerate() {
            for (index, x) in table.iter_mut().enumerate() {
                *x = points.coordinate(axis, index);
            }
        }

        for (particle, density) in self.particles.iter().zip(self.particle_densities) {
            let (lower, upper) = particle_influence_aabb(particle, mc_grid, cube_radius);
            let [is, js, ks] = [0, 1, 2].map(|d| lower[d] as usize..upper[d] as usize);

            squared_distances(simd, particle.x, xs, is.clone(), dx_sq);
            squared_distances(simd, particle.y, ys, js.clone(), dy_sq);
            squared_distances(simd, particle.z, zs, ks.clone(), dz_sq);
            // Overwrites values of previous particles with a larger range, see the module documentation
            dz_sq[ks.len()..][..S::f32s::LEN].fill(f32::INFINITY);

            let particle_kernel =
                ParticleKernel::new(simd, kernel, simd_kernel, particle_rest_mass / density);
            let [_, particle_y, particle_z] = points.position_in_cells(particle);

            // The distances have to be read from the table: if they are computed in this loop, the compiler searches
            // the next plane that is not skipped with speculative vector instructions, which is 50% slower with AVX2
            for (i, &dx_sq) in is.zip(&*dx_sq) {
                if dx_sq >= max_squared_distance {
                    continue;
                }
                let radius = (max_squared_distance - dx_sq).sqrt() * points.cube_size_inv();
                let plane_js = points_in_range(particle_y, radius, js.clone());
                let plane_ks = points_in_range(particle_z, radius, ks.clone());
                if plane_js.is_empty() || plane_ks.is_empty() {
                    continue;
                }

                let values = self.levelset_grid.touch_rows(i, plane_js.clone());
                let rows = PlaneRows {
                    values: &mut values[plane_ks.start..],
                    row_stride: dim_z,
                    row_len: plane_ks.len(),
                    dx_sq,
                    dy_sq: &dy_sq[plane_js.start - js.start..plane_js.end - js.start],
                    dz_sq: &dz_sq[plane_ks.start - ks.start..],
                };
                rows.add_contributions(&particle_kernel);
            }
        }
    }
}

/// Computes the squared distances along an axis between the position and the grid points in the range
///
/// Only full vectors are computed, the values behind the end of the range are unspecified.
#[inline(always)]
fn squared_distances<S: SimdLevel>(
    simd: S,
    position: f32,
    coordinates: &[f32],
    range: Range<usize>,
    squared_distances: &mut [f32],
) {
    let len = range.len().next_multiple_of(S::f32s::LEN);
    let coordinates = &coordinates[range.start..][..len];
    let squared_distances = &mut squared_distances[..len];
    let mut n = 0;
    while n < len {
        let distance = S::f32s::from_slice(simd, &coordinates[n..][..S::f32s::LEN]) - position;
        (distance * distance).store_slice(&mut squared_distances[n..][..S::f32s::LEN]);
        n += S::f32s::LEN;
    }
}

/// Returns the grid points of the range that may be within the radius around the position (both in units of cells)
#[inline(always)]
fn points_in_range(position: f32, radius: f32, range: Range<usize>) -> Range<usize> {
    let radius = radius + RANGE_SLACK_CELLS;
    let start = ((position - radius).ceil() as i64).max(range.start as i64);
    let end = ((position + radius).floor() as i64 + 1).min(range.end as i64);
    start as usize..end.max(start) as usize
}

/// The fused kernel of a particle weighted with its volume
#[derive(Copy, Clone)]
struct ParticleKernel<S: SimdLevel> {
    simd: S,
    scalar_kernel: CubicSplineKernelFusedF32,
    kernel: SupportKernel<S::f32s>,
    /// Factors of the outer and inner term, see [`CubicSplineKernelFusedF32::coefficients`]
    coefficients: (f32, f32),
    c_outer: S::f32s,
    neg_c_inner: S::f32s,
}

impl<S: SimdLevel> ParticleKernel<S> {
    #[inline(always)]
    fn new(
        simd: S,
        scalar_kernel: CubicSplineKernelFusedF32,
        kernel: SupportKernel<S::f32s>,
        volume: f32,
    ) -> Self {
        let coefficients = scalar_kernel.coefficients(volume);
        Self {
            simd,
            scalar_kernel,
            kernel,
            coefficients,
            c_outer: S::f32s::splat(simd, coefficients.0),
            neg_c_inner: S::f32s::splat(simd, -coefficients.1),
        }
    }

    /// Adds the contributions at the given squared distances to the values, same operations as [`Self::accumulate_scalar`]
    ///
    /// The inner term is only evaluated if `INNER` is set, it is zero from the
    /// [`outer_min_squared_distance`](CubicSplineKernelFusedF32::outer_min_squared_distance) on.
    #[inline(always)]
    fn accumulate<const INNER: bool>(
        &self,
        values: S::f32s,
        squared_distances: S::f32s,
    ) -> S::f32s {
        let (v, u) = self.kernel.terms(self.simd, squared_distances);
        let values = (v * v * v).mul_add_precise(self.c_outer, values);
        if INNER {
            (u * u * u).mul_add_precise(self.neg_c_inner, values)
        } else {
            values
        }
    }

    /// Adds the contribution at the given squared distance to a single value
    #[inline(always)]
    fn accumulate_scalar(&self, value: f32, squared_distance: f32) -> f32 {
        let (c_outer, c_inner) = self.coefficients;
        self.scalar_kernel
            .accumulate(value, squared_distance, c_outer, c_inner)
    }
}

/// Range of grid points in a plane with constant x-index and their squared distances to a particle
struct PlaneRows<'a> {
    /// Level-set values from the first point of the first row to the end of the grid
    values: &'a mut [f32],
    /// Number of values between the starts of adjacent rows
    row_stride: usize,
    /// Number of points in the range of each row
    row_len: usize,
    /// Squared distance along x of the plane
    dx_sq: f32,
    /// Squared distance along y of each row
    dy_sq: &'a [f32],
    /// Squared distances along z of the points of a row, followed by at least one vector of padding (infinity)
    dz_sq: &'a [f32],
}

impl PlaneRows<'_> {
    /// Adds the contributions of the particle to all rows
    #[inline(always)]
    fn add_contributions<S: SimdLevel>(mut self, kernel: &ParticleKernel<S>) {
        let num_vectors = self.row_len.div_ceil(S::f32s::LEN);
        let last_row = (self.dy_sq.len() - 1) * self.row_stride;
        if last_row + num_vectors * S::f32s::LEN > self.values.len() {
            // At the end of the grid, there is no space for full vectors
            self.add_contributions_scalar(kernel);
            return;
        }

        for first in (0..num_vectors).step_by(MAX_VECTORS_PER_PASS) {
            // SAFETY: The vectors of the last row are inside of the values (checked above)
            unsafe {
                match num_vectors - first {
                    1 => self.add_contributions_to_columns::<S, 1>(first, kernel),
                    2 => self.add_contributions_to_columns::<S, 2>(first, kernel),
                    3 => self.add_contributions_to_columns::<S, 3>(first, kernel),
                    _ => {
                        self.add_contributions_to_columns::<S, MAX_VECTORS_PER_PASS>(first, kernel)
                    }
                }
            }
        }
    }

    /// Adds the contributions of the particle to the `N` vectors starting with vector `first` in each row
    ///
    /// # Safety
    /// These vectors have to be inside of `self.values` for all rows (checking this for every row is noticeably slower).
    #[inline(always)]
    unsafe fn add_contributions_to_columns<S: SimdLevel, const N: usize>(
        &mut self,
        first: usize,
        kernel: &ParticleKernel<S>,
    ) {
        let offset = first * S::f32s::LEN;
        let outer_min_squared_distance = kernel.scalar_kernel.outer_min_squared_distance();
        let mut dz_sq = [S::f32s::splat(kernel.simd, 0.0); N];
        let dz_sq_values = &self.dz_sq[offset..][..N * S::f32s::LEN];
        for n in 0..N {
            dz_sq[n] = S::f32s::from_slice(
                kernel.simd,
                &dz_sq_values[n * S::f32s::LEN..][..S::f32s::LEN],
            );
        }
        let (all_values, row_stride) = (&mut *self.values, self.row_stride);
        for (row, dy_sq) in self.dy_sq.iter().enumerate() {
            let start = row * row_stride + offset;
            debug_assert!(start + N * S::f32s::LEN <= all_values.len());
            // SAFETY: The vectors of the last row are inside of the values (guaranteed by the caller) and therefore
            // also those of all other rows. The computation does not overflow, because the rows are part of the grid.
            let values = unsafe { all_values.get_unchecked_mut(start..start + N * S::f32s::LEN) };
            let dxy_sq = self.dx_sq + dy_sq;
            // All points of a row are at least as far away from the particle as the row itself
            if dxy_sq >= outer_min_squared_distance {
                add_contributions_to_row::<S, N, false>(values, dxy_sq, &dz_sq, kernel);
            } else {
                add_contributions_to_row::<S, N, true>(values, dxy_sq, &dz_sq, kernel);
            }
        }
    }

    /// Adds the contributions of the particle point by point (with identical results)
    #[inline(always)]
    fn add_contributions_scalar<S: SimdLevel>(&mut self, kernel: &ParticleKernel<S>) {
        for (row, dy_sq) in self.values.chunks_mut(self.row_stride).zip(self.dy_sq) {
            for (value, dz_sq) in row[..self.row_len].iter_mut().zip(self.dz_sq) {
                *value = kernel.accumulate_scalar(*value, self.dx_sq + dy_sq + dz_sq);
            }
        }
    }
}

/// Adds the contributions of the particle to `N` consecutive vectors of a row, see [`ParticleKernel::accumulate`]
#[inline(always)]
fn add_contributions_to_row<S: SimdLevel, const N: usize, const INNER: bool>(
    values: &mut [f32],
    dxy_sq: f32,
    dz_sq: &[S::f32s; N],
    kernel: &ParticleKernel<S>,
) {
    for n in 0..N {
        let values = &mut values[n * S::f32s::LEN..][..S::f32s::LEN];
        kernel
            .accumulate::<INNER>(S::f32s::from_slice(kernel.simd, values), dz_sq[n] + dxy_sq)
            .store_slice(values);
    }
}

/// Several tables of `f32` values that occupy whole blocks of 128 bytes (two cache lines on x86, one on Apple Silicon)
///
/// The level-set evaluation writes and reads small per-subdomain tables in its innermost loops. As ordinary
/// heap allocations, these tables could share cache lines with data that other threads write (false sharing),
/// which noticeably slows down the loops of all threads depending on the state of the heap. Tables that start at a
/// 128-byte boundary and fill whole blocks of 128 bytes have their cache lines to themselves (128 bytes also
/// covers the adjacent-line prefetching of x86).
///
/// All tables share one allocation, because separate allocations take a considerable part of the time for subdomains
/// with only a few particles.
struct CachePaddedTables<const N: usize> {
    blocks: Vec<CacheBlock>,
    /// Number of values per table
    lens: [usize; N],
}

/// Number of `f32` values in a block of 128 bytes
const CACHE_BLOCK_LEN: usize = 32;

/// One block of 128 bytes of `f32` values
#[derive(Clone, Copy, bytemuck_derive::Pod, bytemuck_derive::Zeroable)]
#[repr(C, align(128))]
struct CacheBlock([f32; CACHE_BLOCK_LEN]);

impl<const N: usize> CachePaddedTables<N> {
    /// Allocates tables of zeros with the given numbers of values
    fn new(lens: [usize; N]) -> Self {
        let num_blocks = lens.iter().map(|len| len.div_ceil(CACHE_BLOCK_LEN)).sum();
        Self {
            blocks: vec![CacheBlock([0.0; CACHE_BLOCK_LEN]); num_blocks],
            lens,
        }
    }

    /// Returns the values of all tables
    fn as_mut_slices(&mut self) -> [&mut [f32]; N] {
        let mut remaining = self.blocks.as_mut_slice();
        self.lens.map(|len| {
            let blocks = remaining
                .split_off_mut(..len.div_ceil(CACHE_BLOCK_LEN))
                .expect("the blocks of all tables were allocated");
            &mut bytemuck::cast_slice_mut(blocks)[..len]
        })
    }
}
