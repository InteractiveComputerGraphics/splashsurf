//! Vectorized evaluation of the level set of dense subdomains (`f32` with NEON or AVX2)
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
//! support (see [`CubicSplineKernelFusedF32`]). The visited ranges therefore do not affect the results. All other
//! operations are identical to those of the sparse evaluation
//! (see [consistency at subdomain boundaries](crate::dense_subdomains#consistency-at-subdomain-boundaries)).
//! This requires finite particle volumes, i.e. positive particle densities.
//!
//! The last vector of a row may extend beyond the range of the row and even into the next row. The squared
//! distances of these grid points are padded with infinity, so they also get a contribution of zero. Adding zero
//! does not change their values (they are never `-0.0`), and no other thread accesses the grid of the subdomain.

// There is no implementation of the vector types for other architectures
#![cfg_attr(
    not(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86")),
    allow(dead_code)
)]

use crate::dense_subdomains::{DensityGridLoopParameters, GlobalIndex, particle_influence_aabb};
use crate::kernel::{CubicSplineKernel, CubicSplineKernelFusedF32, SymmetricKernel3d};
use crate::profile;
use crate::simd::{LANES, SimdF32, SimdF32x8, SimdOperation};
use crate::simd_sums::{SUPPORT_SQ_ENLARGEMENT, SupportKernel};
use crate::uniform_grid::UniformCartesianCubeGrid3d;
use nalgebra::Vector3;
use std::ops::Range;

/// Enlargement of the ranges of grid points that may be inside of the support in units of cells, covers the rounding errors of the range computation
///
/// The rounding errors grow with the magnitude of the global grid indices (about `1e-3` cells for `10^4`
/// cells per dimension of the global grid).
const RANGE_SLACK_CELLS: f32 = 0.05;

/// Maximum number of vectors per row that are updated in a single pass over the rows of a plane
const MAX_VECTORS_PER_PASS: usize = 4;

/// Adds the contributions of all particles to the level-set values of a subdomain
///
/// # Panics
/// Panics if the level-set grid has fewer values than the subdomain marching cubes grid has points.
pub(crate) struct EvaluateLevelSet<'a> {
    pub levelset_grid: &'a mut [f32],
    pub particles: &'a [Vector3<f32>],
    pub particle_densities: &'a [f32],
    pub params: &'a DensityGridLoopParameters<'a, i64, f32>,
    pub kernel: &'a CubicSplineKernel<f32>,
}

impl SimdOperation for EvaluateLevelSet<'_> {
    #[inline(always)]
    unsafe fn run<V: SimdF32x8>(self) {
        // The rows are short, so the shortest vectors visit the fewest grid points outside of the support
        // SAFETY: Guaranteed by the caller
        unsafe { self.evaluate::<V::Native>() }
    }
}

impl EvaluateLevelSet<'_> {
    /// # Safety
    /// The CPU has to support the instruction set extensions of the vector type.
    #[inline(always)]
    unsafe fn evaluate<V: SimdF32>(self) {
        profile!("density grid loop (simd)");

        let DensityGridLoopParameters {
            subdomain_mc_grid,
            subdomain_ijk,
            global_mc_grid,
            cube_radius,
            squared_support_with_margin: _,
            particle_rest_mass,
        } = *self.params;
        // Local copy of the grid (see `DensityGridLoopParameters`)
        let mc_grid = &subdomain_mc_grid.clone();
        let points = SubdomainGridPoints::new(
            global_mc_grid,
            subdomain_ijk,
            *subdomain_mc_grid.cells_per_dim(),
        );

        let levelset_grid = self.levelset_grid;
        let points_per_dim = mc_grid.points_per_dim().map(|n| n as usize);
        let [dim_x, dim_y, dim_z] = points_per_dim;
        assert!(
            levelset_grid.len() >= dim_x * dim_y * dim_z,
            "level-set grid has {} values but the subdomain grid has {dim_x}x{dim_y}x{dim_z} points",
            levelset_grid.len()
        );

        let support_radius = self.kernel.compact_support_radius();
        let max_squared_distance = support_radius * support_radius * SUPPORT_SQ_ENLARGEMENT;
        let kernel = CubicSplineKernelFusedF32::new(support_radius);
        // SAFETY: Guaranteed by the caller
        let simd_kernel = unsafe { SupportKernel::<V>::new(&kernel) };

        // Coordinates of the grid points per axis, followed by space for the last block of `squared_distances`
        let coordinates = [0, 1, 2].map(|axis| {
            let mut table = CachePaddedTable::new(points_per_dim[axis] + LANES);
            for (index, x) in table.as_mut_slice().iter_mut().enumerate() {
                *x = points.coordinate(axis, index);
            }
            table
        });
        let [xs, ys, zs] = coordinates.each_ref().map(|table| table.as_slice());
        // Squared distances along the axes between the current particle and the grid points
        let max_influence_points = 2 * cube_radius as usize + 2;
        let [mut dx_sq, mut dy_sq, mut dz_sq] =
            [(); 3].map(|_| CachePaddedTable::new(max_influence_points + LANES));
        let [dx_sq, dy_sq, dz_sq] = [&mut dx_sq, &mut dy_sq, &mut dz_sq].map(|t| t.as_mut_slice());

        for (particle, density) in self.particles.iter().zip(self.particle_densities) {
            let (lower, upper) = particle_influence_aabb(particle, mc_grid, cube_radius);
            let [is, js, ks] = [0, 1, 2].map(|d| lower[d] as usize..upper[d] as usize);

            squared_distances(particle.x, xs, is.clone(), dx_sq);
            squared_distances(particle.y, ys, js.clone(), dy_sq);
            squared_distances(particle.z, zs, ks.clone(), dz_sq);
            // Overwrites values of previous particles with a larger range, see the module documentation
            dz_sq[ks.len()..][..V::LANES].fill(f32::INFINITY);

            // SAFETY: Guaranteed by the caller
            let particle_kernel =
                unsafe { ParticleKernel::new(kernel, simd_kernel, particle_rest_mass / density) };
            let [_, particle_y, particle_z] = points.position_in_cells(particle);

            // The distances have to be read from the table: if they are computed in this loop, the compiler may search
            // the next plane that is not skipped with speculative vector instructions, which is much slower with AVX2
            for (i, &dx_sq) in is.zip(&*dx_sq) {
                if dx_sq >= max_squared_distance {
                    continue;
                }
                let radius = (max_squared_distance - dx_sq).sqrt() * points.cube_size_inv;
                let plane_js = points_in_range(particle_y, radius, js.clone());
                let plane_ks = points_in_range(particle_z, radius, ks.clone());
                if plane_js.is_empty() || plane_ks.is_empty() {
                    continue;
                }

                let values = &mut levelset_grid[(i * dim_y + plane_js.start) * dim_z..];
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
/// Only blocks of [`LANES`] values are computed, so that the compiler vectorizes the loop without a remainder. The
/// values behind the end of the range are unspecified.
#[inline(always)]
fn squared_distances(
    position: f32,
    coordinates: &[f32],
    range: Range<usize>,
    squared_distances: &mut [f32],
) {
    let num_blocks = range.len().div_ceil(LANES);
    let (coordinates, _) = coordinates[range.start..].as_chunks::<LANES>();
    let (squared_distances, _) = squared_distances.as_chunks_mut::<LANES>();
    for (squared_distances, coordinates) in squared_distances[..num_blocks]
        .iter_mut()
        .zip(&coordinates[..num_blocks])
    {
        for (d, x) in squared_distances.iter_mut().zip(coordinates) {
            *d = (position - x) * (position - x);
        }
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
struct ParticleKernel<V: SimdF32> {
    scalar_kernel: CubicSplineKernelFusedF32,
    kernel: SupportKernel<V>,
    /// Factors of the outer and inner term, see [`CubicSplineKernelFusedF32::coefficients`]
    coefficients: (f32, f32),
    c_outer: V,
    c_inner: V,
}

impl<V: SimdF32> ParticleKernel<V> {
    /// # Safety
    /// The CPU has to support the instruction set extensions of the vector type.
    #[inline(always)]
    unsafe fn new(
        scalar_kernel: CubicSplineKernelFusedF32,
        kernel: SupportKernel<V>,
        volume: f32,
    ) -> Self {
        let coefficients = scalar_kernel.coefficients(volume);
        // SAFETY: Guaranteed by the caller
        let [c_outer, c_inner] = unsafe { [V::splat(coefficients.0), V::splat(coefficients.1)] };
        Self {
            scalar_kernel,
            kernel,
            coefficients,
            c_outer,
            c_inner,
        }
    }

    /// Adds the contributions at the given squared distances to the values, same operations as [`Self::accumulate_scalar`]
    ///
    /// The inner term is only evaluated if `INNER` is set, it is zero from the
    /// [`outer_min_squared_distance`](CubicSplineKernelFusedF32::outer_min_squared_distance) on.
    #[inline(always)]
    fn accumulate<const INNER: bool>(&self, values: V, squared_distances: V) -> V {
        let (v, u) = self.kernel.terms(squared_distances);
        let values = v.mul(v).mul(v).mul_add(self.c_outer, values);
        if INNER {
            u.mul(u).mul(u).neg_mul_add(self.c_inner, values)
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
    fn add_contributions<V: SimdF32>(mut self, kernel: &ParticleKernel<V>) {
        let num_vectors = self.row_len.div_ceil(V::LANES);
        let padded_len = num_vectors * V::LANES;
        assert!(padded_len <= self.dz_sq.len());

        let last_row = (self.dy_sq.len() - 1) * self.row_stride;
        if last_row + padded_len > self.values.len() {
            // At the end of the grid, there is no space for full vectors
            self.add_contributions_scalar(kernel);
            return;
        }

        for first in (0..num_vectors).step_by(MAX_VECTORS_PER_PASS) {
            // SAFETY: The vectors of the last row are inside of the values (checked above) and therefore also those
            // of all other rows. The computation does not overflow, because the rows are part of the grid, whose
            // number of points fits into `usize`. The vectors are also inside of the squared distances (checked above).
            unsafe {
                match num_vectors - first {
                    1 => self.add_contributions_to_columns::<V, 1>(first, kernel),
                    2 => self.add_contributions_to_columns::<V, 2>(first, kernel),
                    3 => self.add_contributions_to_columns::<V, 3>(first, kernel),
                    _ => {
                        self.add_contributions_to_columns::<V, MAX_VECTORS_PER_PASS>(first, kernel)
                    }
                }
            }
        }
    }

    /// Adds the contributions of the particle to the `N` vectors starting with vector `first` in each row
    ///
    /// # Safety
    /// The values of these vectors have to be inside of `self.values` for all rows and their squared distances
    /// along z inside of `self.dz_sq`.
    #[inline(always)]
    unsafe fn add_contributions_to_columns<V: SimdF32, const N: usize>(
        &mut self,
        first: usize,
        kernel: &ParticleKernel<V>,
    ) {
        let offset = first * V::LANES;
        let outer_min_squared_distance = kernel.scalar_kernel.outer_min_squared_distance();
        // SAFETY: The pointers are valid (guaranteed by the caller), the CPU supports the instruction set extensions
        // (`kernel` contains vectors)
        unsafe {
            let first_row = self.values.as_mut_ptr();
            let mut dz_sq = [V::splat(0.0); N];
            for (n, dz_sq) in dz_sq.iter_mut().enumerate() {
                *dz_sq = V::load(self.dz_sq.as_ptr().add(offset + n * V::LANES));
            }
            for (row, dy_sq) in self.dy_sq.iter().enumerate() {
                let values = first_row.add(row * self.row_stride + offset);
                let dxy_sq = self.dx_sq + dy_sq;
                // All points of a row are at least as far away from the particle as the row itself
                if dxy_sq >= outer_min_squared_distance {
                    add_contributions_to_row::<V, N, false>(values, dxy_sq, &dz_sq, kernel);
                } else {
                    add_contributions_to_row::<V, N, true>(values, dxy_sq, &dz_sq, kernel);
                }
            }
        }
    }

    /// Adds the contributions of the particle point by point (with identical results)
    #[inline(always)]
    fn add_contributions_scalar<V: SimdF32>(&mut self, kernel: &ParticleKernel<V>) {
        for (row, dy_sq) in self.values.chunks_mut(self.row_stride).zip(self.dy_sq) {
            for (value, dz_sq) in row[..self.row_len].iter_mut().zip(self.dz_sq) {
                *value = kernel.accumulate_scalar(*value, self.dx_sq + dy_sq + dz_sq);
            }
        }
    }
}

/// Adds the contributions of the particle to `N` consecutive vectors of a row, see [`ParticleKernel::accumulate`]
///
/// # Safety
/// The values of the vectors have to be valid for reads and writes.
#[inline(always)]
unsafe fn add_contributions_to_row<V: SimdF32, const N: usize, const INNER: bool>(
    values: *mut f32,
    dxy_sq: f32,
    dz_sq: &[V; N],
    kernel: &ParticleKernel<V>,
) {
    // SAFETY: The pointers are valid (guaranteed by the caller), the CPU supports the instruction set extensions
    // (`kernel` contains vectors)
    unsafe {
        let dxy_sq = V::splat(dxy_sq);
        for (n, &dz_sq) in dz_sq.iter().enumerate() {
            let values = values.add(n * V::LANES);
            kernel
                .accumulate::<INNER>(V::load(values), dxy_sq.add(dz_sq))
                .store(values);
        }
    }
}

/// Position of the grid points of a subdomain on the global marching cubes grid
#[derive(Copy, Clone, Debug)]
struct SubdomainGridPoints {
    /// Coordinates of the first point of the global grid
    global_min: [f32; 3],
    /// Global index of the first grid point of the subdomain per dimension
    global_offset: [i64; 3],
    /// Edge length of the cells
    cube_size: f32,
    /// Inverse of the edge length
    cube_size_inv: f32,
}

impl SubdomainGridPoints {
    fn new(
        global_mc_grid: &UniformCartesianCubeGrid3d<GlobalIndex, f32>,
        subdomain_ijk: [i64; 3],
        cells_per_subdomain: [i64; 3],
    ) -> Self {
        let cube_size = global_mc_grid.cell_size();
        Self {
            global_min: (*global_mc_grid.aabb().min()).into(),
            global_offset: [0, 1, 2].map(|d| subdomain_ijk[d] * cells_per_subdomain[d]),
            cube_size,
            cube_size_inv: 1.0 / cube_size,
        }
    }

    /// Coordinate along the given axis of the grid point with the given local index
    ///
    /// It is computed with the same operations as in the other level-set evaluations (from the global index), so that
    /// neighboring subdomains get identical values.
    #[inline(always)]
    fn coordinate(&self, axis: usize, index: usize) -> f32 {
        let global_index = self.global_offset[axis] + index as i64;
        global_index as f32 * self.cube_size + self.global_min[axis]
    }

    /// Position relative to the first grid point of the subdomain in units of cells
    #[inline(always)]
    fn position_in_cells(&self, position: &Vector3<f32>) -> [f32; 3] {
        [0, 1, 2].map(|d| {
            (position[d] - self.global_min[d]) * self.cube_size_inv - self.global_offset[d] as f32
        })
    }
}

/// Table of `f32` values that occupies whole blocks of 128 bytes (two cache lines on x86, one on Apple Silicon)
///
/// The level-set evaluation writes and reads small per-subdomain tables in its innermost loops. As ordinary
/// heap allocations, these tables could share cache lines with data that other threads write (false sharing),
/// which noticeably slows down the loops of all threads depending on the state of the heap. Tables that start at a
/// 128-byte boundary and fill whole blocks of 128 bytes have their cache lines to themselves (128 bytes also
/// covers the adjacent-line prefetching of x86).
struct CachePaddedTable {
    blocks: Vec<CacheBlock>,
    len: usize,
}

/// One block of 128 bytes of `f32` values
#[derive(Clone, Copy, bytemuck_derive::Pod, bytemuck_derive::Zeroable)]
#[repr(C, align(128))]
struct CacheBlock([f32; 32]);

impl CachePaddedTable {
    /// Allocates a table of `len` zeros
    fn new(len: usize) -> Self {
        Self {
            blocks: vec![CacheBlock([0.0; 32]); len.div_ceil(32)],
            len,
        }
    }

    /// Returns the values of the table
    fn as_slice(&self) -> &[f32] {
        &bytemuck::cast_slice(&self.blocks)[..self.len]
    }

    /// Returns the values of the table
    fn as_mut_slice(&mut self) -> &mut [f32] {
        &mut bytemuck::cast_slice_mut(&mut self.blocks)[..self.len]
    }
}
