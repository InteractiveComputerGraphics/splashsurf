//! Computation of sparse density maps (evaluation of particle densities and mapping onto sparse grids)
//!
//! This module provides functions for the computation of per-particle densities and the discretization
//! of the resulting fluid density field by mapping onto a discrete background grid.
//!
//! ## Particle densities
//! The densities are SPH sums over the neighbors of each particle. They are computed either from existing
//! neighborhood lists (e.g. [`compute_particle_densities`]) or, for the subdomain-based reconstruction in single
//! precision, directly from the particle positions with SIMD instructions (`compute_particle_densities_simd`). The
//! weighted neighbor counts ([`compute_weighted_neighbor_counts`]) are similar sums, which the reconstruction can
//! evaluate together with the densities.
//!
//! ## Sparse density maps
//! The [`DensityMap`] stores fluid density values for each point of an implicit background grid
//! where the density is not trivially zero. This is the case for all points that are inside or at
//! least within some tolerance to the compact support radius of a particle.
//! In case of a sparse density map, the values are stored in a hashmap. The keys are so called
//! "flat point indices". These are computed from the background grid point coordinates `(i,j,k)`
//! analogous to multidimensional array index flattening. That means for a grid with dimensions
//! `[n_x, n_y, n_z]`, the flat point index is given by the expression `i*n_y*n_z + j*n_z + k`.
//! For these point index operations, the [`UniformGrid`] is used.
//!
//! ## Dense density maps
//! For some applications, it might be desirable to allocate the storage for all grid points
//! in a contiguous array. This is supported by the [`DensityMap::Dense`] variant. The values
//! can either be borrowed (a slice) or owned (a vector). Background grid coordinates are mapped
//! to indices in this array (and vice versa) using the same flattening scheme as for the sparse maps.
//!
//! Note that all density mapping functions always use the global background grid for flat point
//! indices, even if the density map is only generated for a smaller subdomain.

use crate::aabb::Aabb3d;
use crate::kernel::{CubicSplineKernel, CubicSplineKernelFusedF32, SymmetricKernel3d};
use crate::mesh::{HexMesh3d, MeshWithData, OwnedMeshAttribute};
use crate::neighborhood_search::{DenseGridBuffers, NeighborhoodList, neighborhood_search_grid};
use crate::simd::{SimdF32x8, SimdOperation, run_simd};
use crate::simd_sums::{CandidateBuffer, SupportKernel};
use crate::uniform_grid::UniformGrid;
use crate::utils::{
    ChunkSize, ParallelPolicy, detect_simd_support, try_cast_ref, try_cast_slice,
    try_cast_slice_mut,
};
use crate::{HashState, Index, MapType, ParallelMapType, Real, new_map, profile};
use dashmap::ReadOnlyView as ReadDashMap;
use log::{info, trace, warn};
use nalgebra::{Scalar, Vector3};
use rayon::prelude::*;
use std::borrow::Cow;
use std::cell::RefCell;
use std::hash::Hash;
use std::ops::Range;
use thiserror::Error as ThisError;
use thread_local::ThreadLocal;

// TODO: Document formulas for the computation of the values
// TODO: Document that we actually evaluate the SPH interpolation of the constant function f(x) = 1

/// Errors that can occur during generation of the density map
#[derive(Debug, ThisError)]
pub enum DensityMapError<R: Scalar> {
    /// Indicates that domain for the density map is inconsistent or degenerate
    ///
    /// For the density map computation the user specified domain is shrunk ensuring that all
    /// remaining particles only influence grid points on the interior of this domain. If the initial
    /// user specified domain is too small, this can result in an inconsistent or degenerate domain.
    #[error("the adapted subdomain for the density map is inconsistent/degenerate")]
    InvalidDomain {
        /// The margin by which the user specified domain is shrunk
        margin: R,
        /// The final (invalid) domain after the margin is applied to the user specified domain
        domain: Aabb3d<R>,
    },
}

// --- Particle densities ---

/// Computes the individual densities of particles using a standard SPH sum
#[inline(never)]
pub fn compute_particle_densities<I: Index, R: Real>(
    particle_positions: &[Vector3<R>],
    particle_neighbor_lists: &[Vec<usize>],
    compact_support_radius: R,
    particle_rest_mass: R,
    enable_multi_threading: bool,
) -> Vec<R> {
    let mut densities = Vec::new();
    if enable_multi_threading {
        parallel_compute_particle_densities::<I, R>(
            particle_positions,
            particle_neighbor_lists,
            compact_support_radius,
            particle_rest_mass,
            &mut densities,
        )
    } else {
        sequential_compute_particle_densities::<I, R, _>(
            particle_positions,
            particle_neighbor_lists,
            compact_support_radius,
            particle_rest_mass,
            &mut densities,
        )
    }
    densities
}

/// Computes the individual densities of particles inplace using a standard SPH sum
#[inline(never)]
pub fn compute_particle_densities_inplace<I: Index, R: Real>(
    particle_positions: &[Vector3<R>],
    particle_neighbor_lists: &[Vec<usize>],
    compact_support_radius: R,
    particle_rest_mass: R,
    enable_multi_threading: bool,
    densities: &mut Vec<R>,
) {
    if enable_multi_threading {
        parallel_compute_particle_densities::<I, R>(
            particle_positions,
            particle_neighbor_lists,
            compact_support_radius,
            particle_rest_mass,
            densities,
        )
    } else {
        sequential_compute_particle_densities::<I, R, _>(
            particle_positions,
            particle_neighbor_lists,
            compact_support_radius,
            particle_rest_mass,
            densities,
        )
    }
}

fn init_density_storage<R: Real>(densities: &mut Vec<R>, new_len: usize) {
    // Ensure that length is correct
    densities.resize(new_len, R::zero());
    // Existing values don't have to be set to zero, as they are overwritten later anyway
}

/// Computes the individual densities of particles using a standard SPH sum, sequential implementation
#[inline(never)]
pub fn sequential_compute_particle_densities<I: Index, R: Real, Nl: NeighborhoodList + ?Sized>(
    particle_positions: &[Vector3<R>],
    particle_neighbor_lists: &Nl,
    compact_support_radius: R,
    particle_rest_mass: R,
    particle_densities: &mut Vec<R>,
) {
    profile!("sequential_compute_particle_densities");

    sequential_compute_particle_densities_filtered::<I, R, Nl>(
        particle_positions,
        particle_neighbor_lists,
        compact_support_radius,
        particle_rest_mass,
        particle_densities,
        |_| true,
    )
}

#[inline(never)]
pub fn sequential_compute_particle_densities_filtered<
    I: Index,
    R: Real,
    Nl: NeighborhoodList + ?Sized,
>(
    particle_positions: &[Vector3<R>],
    particle_neighbor_lists: &Nl,
    compact_support_radius: R,
    particle_rest_mass: R,
    particle_densities: &mut Vec<R>,
    filter: impl Fn(usize) -> bool,
) {
    profile!("sequential_compute_particle_densities_filtered");

    init_density_storage(particle_densities, particle_positions.len());

    // Pre-compute the kernel which can be queried using squared distances
    let kernel = CubicSplineKernel::new(compact_support_radius);

    for (i, particle_i_position) in particle_positions
        .iter()
        .enumerate()
        .filter(|(i, _)| filter(*i))
    {
        let mut particle_i_density = kernel.evaluate(R::zero());
        for particle_j_position in particle_neighbor_lists
            .neighbors(i)
            .iter()
            .map(|&j| &particle_positions[j])
        {
            let r = (particle_j_position - particle_i_position).norm();
            particle_i_density += kernel.evaluate(r);
        }
        particle_i_density *= particle_rest_mass;
        particle_densities[i] = particle_i_density;
    }
}

/// Computes the individual densities of particles using a standard SPH sum, multi-threaded implementation
#[inline(never)]
pub fn parallel_compute_particle_densities<I: Index, R: Real>(
    particle_positions: &[Vector3<R>],
    particle_neighbor_lists: &[Vec<usize>],
    compact_support_radius: R,
    particle_rest_mass: R,
    particle_densities: &mut Vec<R>,
) {
    profile!("parallel_compute_particle_densities");

    init_density_storage(particle_densities, particle_positions.len());

    // Pre-compute the kernel which can be queried using squared distances
    let kernel = CubicSplineKernel::new(compact_support_radius);

    particle_positions
        .par_iter()
        .with_min_len(8)
        .zip_eq(particle_neighbor_lists.par_iter())
        .zip_eq(particle_densities.par_iter_mut())
        .for_each(
            |((particle_i_position, particle_i_neighbors), particle_i_density)| {
                let mut density = kernel.evaluate(R::zero());
                for particle_j_position in
                    particle_i_neighbors.iter().map(|&j| &particle_positions[j])
                {
                    let r = (particle_j_position - particle_i_position).norm();
                    density += kernel.evaluate(r);
                }
                density *= particle_rest_mass;
                *particle_i_density = density;
            },
        );
}

/// Returns the contribution of a neighbor at the given squared distance to the weighted neighbor count of a particle
///
/// The weighted neighbor count of a particle `i` is defined as `sum_j (1 - |x_i - x_j|^2 / h^2)` over all
/// neighbors `j` within the compact support radius `h`. It is used e.g. for the weights of the feature
/// preserving weighted Laplacian smoothing of the reconstructed surface (see the `splashsurf` CLI).
#[inline(always)]
pub fn weighted_neighbor_count_contribution<R: Real>(
    squared_distance: R,
    squared_compact_support_radius: R,
) -> R {
    R::one() - (squared_distance / squared_compact_support_radius).clamp(R::zero(), R::one())
}

/// Computes the weighted neighbor counts of all particles from (global) neighborhood lists
///
/// The weighted neighbor count of a particle `i` is `sum_j (1 - |x_i - x_j|^2 / h^2)` over all neighbors `j` in
/// its neighborhood list, where `h` is the compact support radius (see [`weighted_neighbor_count_contribution`]).
/// The neighborhood lists should contain all neighbors within the compact support radius (excluding the particle
/// itself), e.g. as returned by [`crate::neighborhood_search::neighborhood_search_spatial_hashing_parallel`] or in
/// [`SurfaceReconstruction::particle_neighbors`](crate::SurfaceReconstruction::particle_neighbors). The result is
/// written to `weighted_neighbor_counts` (one value per particle, previous contents are discarded).
///
/// The reconstruction can compute the same values more efficiently as part of the density computation, see
/// [`Parameters::weighted_neighbor_counts`](crate::Parameters::weighted_neighbor_counts).
pub fn compute_weighted_neighbor_counts<R: Real>(
    particle_positions: &[Vector3<R>],
    particle_neighbor_lists: &[Vec<usize>],
    compact_support_radius: R,
    enable_multi_threading: bool,
    weighted_neighbor_counts: &mut Vec<R>,
) {
    profile!("compute_weighted_neighbor_counts");
    assert_eq!(particle_positions.len(), particle_neighbor_lists.len());

    let squared_support = compact_support_radius * compact_support_radius;
    let weighted_neighbor_count = |(x_i, neighbors): (&Vector3<R>, &Vec<usize>)| {
        neighbors
            .iter()
            .map(|&j| {
                let squared_distance = (x_i - particle_positions[j]).norm_squared();
                weighted_neighbor_count_contribution(squared_distance, squared_support)
            })
            .fold(R::zero(), R::add)
    };

    weighted_neighbor_counts.clear();
    if enable_multi_threading {
        particle_positions
            .par_iter()
            .zip(particle_neighbor_lists.par_iter())
            .map(weighted_neighbor_count)
            .collect_into_vec(weighted_neighbor_counts);
    } else {
        weighted_neighbor_counts.extend(
            particle_positions
                .iter()
                .zip(particle_neighbor_lists.iter())
                .map(weighted_neighbor_count),
        );
    }
}

/// Computes the densities (and optionally the weighted neighbor counts) of all particles selected by the filter from the squared distances to their neighbors
///
/// The squared distances of the neighbors of particle `i` are `squared_distances[offsets[i]..offsets[i + 1]]`
/// (as computed by the neighborhood search). If they are bitwise identical to `(x_j - x_i).norm_squared()` and in the
/// order of the neighborhood lists, the densities are identical to [`sequential_compute_particle_densities_filtered`]
/// and the weighted neighbor counts are identical to [`compute_weighted_neighbor_counts`] (see
/// [`weighted_neighbor_count_contribution`]).
pub(crate) fn sequential_compute_particle_densities_from_squared_distances_filtered<R: Real>(
    offsets: &[usize],
    squared_distances: &[R],
    compact_support_radius: R,
    particle_rest_mass: R,
    particle_densities: &mut Vec<R>,
    weighted_neighbor_counts: Option<&mut Vec<R>>,
    filter: impl Fn(usize) -> bool,
) {
    let num_particles = offsets.len() - 1;
    init_density_storage(particle_densities, num_particles);

    let kernel = CubicSplineKernel::new(compact_support_radius);
    let self_contribution = kernel.evaluate(R::zero());

    if let Some(weighted_neighbor_counts) = weighted_neighbor_counts {
        profile!("sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered");
        init_density_storage(weighted_neighbor_counts, num_particles);
        let squared_support = compact_support_radius * compact_support_radius;

        for i in (0..num_particles).filter(|&i| filter(i)) {
            let mut density = self_contribution;
            let mut weighted_neighbor_count = R::zero();
            for &squared_distance in &squared_distances[offsets[i]..offsets[i + 1]] {
                density += kernel.evaluate(squared_distance.sqrt());
                weighted_neighbor_count +=
                    weighted_neighbor_count_contribution(squared_distance, squared_support);
            }
            particle_densities[i] = density * particle_rest_mass;
            weighted_neighbor_counts[i] = weighted_neighbor_count;
        }
    } else {
        profile!("sequential_compute_particle_densities_filtered");
        for i in (0..num_particles).filter(|&i| filter(i)) {
            let mut density = self_contribution;
            for &squared_distance in &squared_distances[offsets[i]..offsets[i + 1]] {
                density += kernel.evaluate(squared_distance.sqrt());
            }
            particle_densities[i] = density * particle_rest_mass;
        }
    }
}

// --- Particle densities with SIMD instructions ---

/// Buffers of [`compute_particle_densities_simd`], can be reused for repeated computations (e.g. of many subdomains)
#[derive(Default)]
pub(crate) struct SimdDensityBuffers {
    /// Neighbor candidates of the particles in a cell
    candidates: CandidateBuffer,
    /// Per particle flag whether the values of the particle are computed (particles sorted by cell)
    is_selected: Vec<bool>,
    /// Densities of the particles sorted by cell
    densities: Vec<f32>,
    /// Weighted neighbor counts of the particles sorted by cell
    weighted_neighbor_counts: Vec<f32>,
}

/// Computes the densities (and optionally the weighted neighbor counts) of all particles selected by the filter with SIMD instructions and without neighborhood lists
///
/// The particles are sorted into a dense cell grid and the SPH sums of the particles of each cell are evaluated
/// over their common neighbor candidates (see [`simd_sums`](crate::simd_sums)). Except for rounding, the results
/// are identical to the computation with neighborhood lists. They are bit-identical on all architectures.
/// The values of particles that are not selected are unspecified.
///
/// Returns `false` without computing anything if there is no SIMD implementation for the CPU or for the real
/// type or if the domain is too large for a dense cell grid compared to the number of particles.
///
/// # Panics
/// Panics if a particle is outside of the domain.
#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_particle_densities_simd<I: Index, R: Real>(
    domain: &Aabb3d<R>,
    particle_positions: &[Vector3<R>],
    compact_support_radius: R,
    particle_rest_mass: R,
    grid_buffers: &mut DenseGridBuffers<R>,
    buffers: &mut SimdDensityBuffers,
    particle_densities: &mut Vec<R>,
    weighted_neighbor_counts: Option<&mut Vec<R>>,
    filter: impl Fn(usize) -> bool,
) -> bool {
    let (Some(&compact_support_radius_f32), Some(&particle_rest_mass)) = (
        try_cast_ref::<R, f32>(&compact_support_radius),
        try_cast_ref::<R, f32>(&particle_rest_mass),
    ) else {
        return false;
    };
    if detect_simd_support().is_none() {
        return false;
    }

    let grid = neighborhood_search_grid::<I, R>(domain, compact_support_radius);
    let Some(cells_per_dim) = grid_buffers.sort_particles(&grid, particle_positions) else {
        return false;
    };

    profile!("compute_particle_densities_simd");
    let num_particles = particle_positions.len();
    let SimdDensityBuffers {
        candidates,
        is_selected,
        densities: sorted_densities,
        weighted_neighbor_counts: sorted_weighted_neighbor_counts,
    } = buffers;
    // Only the values of selected particles are written by the operation
    is_selected.resize(num_particles, false);
    sorted_densities.resize(num_particles, 0.0);
    sorted_weighted_neighbor_counts.resize(num_particles, 0.0);
    for (particle_i, &slot) in grid_buffers.particle_slots.iter().enumerate() {
        is_selected[slot as usize] = filter(particle_i);
    }

    let finished = run_simd(ComputeDensities {
        cells_per_dim,
        cell_start: &grid_buffers.cell_start,
        positions: try_cast_slice(&grid_buffers.sorted_positions).expect("real type is f32"),
        is_selected,
        compact_support_radius: compact_support_radius_f32,
        particle_rest_mass,
        candidates,
        densities: sorted_densities,
        weighted_neighbor_counts: weighted_neighbor_counts
            .is_some()
            .then_some(sorted_weighted_neighbor_counts),
    });
    assert!(finished, "SIMD support was checked before");

    // Writes the values back in the original order of the particles
    let unsort_values = |values: &mut Vec<R>, sorted_values: &[f32]| {
        init_density_storage(values, num_particles);
        let values = try_cast_slice_mut::<R, f32>(values).expect("real type is f32");
        for (value, &slot) in values.iter_mut().zip(&grid_buffers.particle_slots) {
            *value = sorted_values[slot as usize];
        }
    };
    unsort_values(particle_densities, sorted_densities);
    if let Some(weighted_neighbor_counts) = weighted_neighbor_counts {
        unsort_values(weighted_neighbor_counts, sorted_weighted_neighbor_counts);
    }

    true
}

/// The vectorized part of [`compute_particle_densities_simd`], all particle data is sorted by cell
struct ComputeDensities<'a> {
    cells_per_dim: [usize; 3],
    /// Start of the particles of each cell (and the end of the last cell)
    cell_start: &'a [usize],
    positions: &'a [Vector3<f32>],
    is_selected: &'a [bool],
    compact_support_radius: f32,
    particle_rest_mass: f32,
    candidates: &'a mut CandidateBuffer,
    densities: &'a mut [f32],
    weighted_neighbor_counts: Option<&'a mut [f32]>,
}

impl SimdOperation for ComputeDensities<'_> {
    #[inline(always)]
    unsafe fn run<V: SimdF32x8>(mut self) {
        let kernel = CubicSplineKernelFusedF32::new(self.compact_support_radius);
        let [nx, ny, nz] = self.cells_per_dim;
        let flat_cell = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
        let adjacent = |i: usize, n: usize| i.saturating_sub(1)..=(i + 1).min(n - 1);

        for i in 0..nx {
            for j in 0..ny {
                // Most rows of cells are empty in domains with only a few particles
                if self.cell_start[flat_cell(i, j, 0)] == self.cell_start[flat_cell(i, j, nz)] {
                    continue;
                }
                for k in 0..nz {
                    let cell = flat_cell(i, j, k);
                    let particles = self.cell_start[cell]..self.cell_start[cell + 1];

                    // Bounding box of the selected particles in this cell
                    let mut bounds = None;
                    for p in particles.clone().filter(|&p| self.is_selected[p]) {
                        let x = &self.positions[p];
                        let [min, max] = bounds.unwrap_or([*x; 2]);
                        bounds = Some([min.inf(x), max.sup(x)]);
                    }
                    let Some(bounds) = bounds else {
                        continue;
                    };

                    // Cells k-1, k, k+1 of a column are contiguous in the sorted storage
                    let mut ranges = [(0, 0); 9];
                    let mut num_ranges = 0;
                    let k_range = adjacent(k, nz);
                    for i in adjacent(i, nx) {
                        for j in adjacent(j, ny) {
                            ranges[num_ranges] = (
                                self.cell_start[flat_cell(i, j, *k_range.start())],
                                self.cell_start[flat_cell(i, j, *k_range.end()) + 1],
                            );
                            num_ranges += 1;
                        }
                    }

                    // SAFETY: The instruction set extensions are supported (guaranteed by the caller)
                    unsafe {
                        self.candidates.gather::<V, false>(
                            self.positions,
                            &[],
                            &ranges[..num_ranges],
                            bounds,
                            self.compact_support_radius,
                        );
                        if self.weighted_neighbor_counts.is_some() {
                            self.evaluate_particles::<V, true>(particles, &kernel);
                        } else {
                            self.evaluate_particles::<V, false>(particles, &kernel);
                        }
                    }
                }
            }
        }
    }
}

impl ComputeDensities<'_> {
    /// Computes the values of the selected particles in the range from the collected candidates
    ///
    /// # Safety
    /// The CPU has to support the instruction set extensions of the vector type.
    #[inline(always)]
    unsafe fn evaluate_particles<V: SimdF32x8, const NEIGHBOR_COUNTS: bool>(
        &mut self,
        particles: Range<usize>,
        kernel: &CubicSplineKernelFusedF32,
    ) {
        let (c_outer, c_inner) = kernel.coefficients(self.particle_rest_mass);
        let squared_support = self.compact_support_radius * self.compact_support_radius;

        // SAFETY: The instruction set extensions are supported (guaranteed by the caller), the vectors of
        // the candidate buffer are only accessed up to their number
        unsafe {
            let support_kernel = SupportKernel::<V>::new(kernel);
            let squared_support_inv = V::splat(squared_support.recip());
            let one = V::splat(1.0);
            let zero = V::splat(0.0);

            for p in particles {
                if !self.is_selected[p] {
                    continue;
                }
                let x = &self.positions[p];
                let x = [V::splat(x.x), V::splat(x.y), V::splat(x.z)];

                let mut sum_outer = zero;
                let mut sum_inner = zero;
                let mut neighbor_count = zero;
                for i in 0..self.candidates.num_vectors() {
                    let d = self.candidates.squared_distances(i, x);
                    let (v, u) = support_kernel.terms(d);
                    sum_outer = v.mul(v).mul_add(v, sum_outer);
                    sum_inner = u.mul(u).mul_add(u, sum_inner);
                    if NEIGHBOR_COUNTS {
                        let weight = d.neg_mul_add(squared_support_inv, one).max_zero();
                        neighbor_count = neighbor_count.add(weight);
                    }
                }

                self.densities[p] = c_outer * sum_outer.sum() - c_inner * sum_inner.sum();
                if NEIGHBOR_COUNTS && let Some(counts) = &mut self.weighted_neighbor_counts {
                    // The particle itself is also a candidate (with a weight of exactly one)
                    counts[p] = neighbor_count.sum() - 1.0;
                }
            }
        }
    }
}

// --- Density maps ---

/// A sparse density map
///
/// The density map contains values for all points of the background grid where the density is not
/// trivially zero (which is the case when a point is outside the compact support of any particles).
#[derive(Clone, Debug)]
pub enum DensityMap<'a, I: Scalar + Eq + Hash, R: Scalar> {
    Standard(MapType<I, R>),
    DashMap(ReadDashMap<I, R, HashState>),
    Dense(Cow<'a, [R]>),
}

/// Owned version of [`DensityMap`] (with static lifetime)
pub type OwnedDensityMap<I, R> = DensityMap<'static, I, R>;

impl<I: Index, R: Real> Default for OwnedDensityMap<I, R> {
    fn default() -> Self {
        DensityMap::Standard(MapType::default())
    }
}

impl<I: Index, R: Real> From<MapType<I, R>> for OwnedDensityMap<I, R> {
    fn from(map: MapType<I, R>) -> Self {
        Self::Standard(map)
    }
}

impl<I: Index, R: Real> From<ParallelMapType<I, R>> for OwnedDensityMap<I, R> {
    fn from(map: ParallelMapType<I, R>) -> Self {
        Self::DashMap(map.into_read_only())
    }
}

impl<I: Index, R: Real> From<Vec<R>> for DensityMap<'static, I, R> {
    fn from(values: Vec<R>) -> Self {
        Self::Dense(values.into())
    }
}

impl<'a, I: Index, R: Real> From<&'a [R]> for DensityMap<'a, I, R> {
    fn from(values: &'a [R]) -> Self {
        Self::Dense(values.into())
    }
}

impl<'a, I: Index, R: Real> DensityMap<'a, I, R> {
    /// Converts the contained map into a vector of tuples of (flat_point_index, density)
    pub fn to_vec(&self) -> Vec<(I, R)> {
        match self {
            DensityMap::Standard(map) => map.iter().map(|(&i, &r)| (i, r)).collect(),
            DensityMap::DashMap(map) => map.iter().map(|(&i, &r)| (i, r)).collect(),
            DensityMap::Dense(values) => values
                .iter()
                .copied()
                .enumerate()
                .map(|(i, r)| (I::from_usize(i).unwrap(), r))
                .collect(),
        }
    }

    /// Returns the number of density entries
    pub fn len(&self) -> usize {
        match self {
            DensityMap::Standard(map) => map.len(),
            DensityMap::DashMap(map) => map.len(),
            DensityMap::Dense(values) => values.len(),
        }
    }

    /// Returns the density value at the specified flat point index
    pub fn get(&self, flat_point_index: I) -> Option<R> {
        match self {
            DensityMap::Standard(map) => map.get(&flat_point_index).copied(),
            DensityMap::DashMap(map) => map.get(&flat_point_index).copied(),
            DensityMap::Dense(values) => values.get(flat_point_index.to_usize()?).copied(),
        }
    }

    /// Calls a closure for each `(flat_point_index, density_value)` tuple in the map
    pub fn for_each<F: FnMut(I, R)>(&self, f: F) {
        let mut f = f;
        match self {
            DensityMap::Standard(map) => map.iter().for_each(|(&i, &r)| f(i, r)),
            DensityMap::DashMap(map) => map.iter().for_each(|(&i, &r)| f(i, r)),
            DensityMap::Dense(values) => values.iter().copied().enumerate().for_each(|(i, r)| {
                f(I::from_usize(i).unwrap(), r);
            }),
        }
    }
}

/// Computes a sparse density map for the fluid based on the specified background grid
#[inline(never)]
pub fn generate_sparse_density_map<I: Index, R: Real>(
    grid: &UniformGrid<I, R>,
    particle_positions: &[Vector3<R>],
    particle_densities: &[R],
    active_particles: Option<&[usize]>,
    particle_rest_mass: R,
    compact_support_radius: R,
    cube_size: R,
    allow_threading: bool,
    density_map: &mut DensityMap<I, R>,
) -> Result<(), DensityMapError<R>> {
    trace!(
        "Starting construction of sparse density map... (Input: {} particles)",
        if let Some(active_particles) = active_particles {
            active_particles.len()
        } else {
            particle_positions.len()
        }
    );

    if allow_threading {
        *density_map = parallel_generate_sparse_density_map(
            grid,
            particle_positions,
            particle_densities,
            active_particles,
            particle_rest_mass,
            compact_support_radius,
            cube_size,
        )?
    } else {
        *density_map = sequential_generate_sparse_density_map(
            grid,
            particle_positions,
            particle_densities,
            active_particles,
            particle_rest_mass,
            compact_support_radius,
            cube_size,
        )?
    }

    trace!(
        "Sparse density map was constructed. (Output: density map with {} grid point data entries)",
        density_map.len()
    );

    Ok(())
}

/// Computes a sparse density map for the fluid based on the specified background grid, sequential implementation
#[inline(never)]
pub fn sequential_generate_sparse_density_map<I: Index, R: Real>(
    grid: &UniformGrid<I, R>,
    particle_positions: &[Vector3<R>],
    particle_densities: &[R],
    active_particles: Option<&[usize]>,
    particle_rest_mass: R,
    compact_support_radius: R,
    cube_size: R,
) -> Result<OwnedDensityMap<I, R>, DensityMapError<R>> {
    profile!("sequential_generate_sparse_density_map");

    let mut sparse_densities = new_map();

    let density_map_generator = SparseDensityMapGenerator::try_new(
        grid,
        compact_support_radius,
        cube_size,
        particle_rest_mass,
    )?;

    let process_particle = |particle_data: (&Vector3<R>, R)| {
        let (particle, particle_density) = particle_data;
        density_map_generator.compute_particle_density_contribution(
            grid,
            &mut sparse_densities,
            particle,
            particle_density,
        );
    };

    match active_particles {
        None => particle_positions
            .iter()
            .zip(particle_densities.iter().copied())
            .for_each(process_particle),
        Some(indices) => indices
            .iter()
            .map(|&i| &particle_positions[i])
            .zip(indices.iter().map(|&i| particle_densities[i]))
            .for_each(process_particle),
    }

    Ok(sparse_densities.into())
}

/// Computes a sparse density map for the fluid based on the specified background grid, multi-threaded implementation
#[inline(never)]
pub fn parallel_generate_sparse_density_map<I: Index, R: Real>(
    grid: &UniformGrid<I, R>,
    particle_positions: &[Vector3<R>],
    particle_densities: &[R],
    active_particles: Option<&[usize]>,
    particle_rest_mass: R,
    compact_support_radius: R,
    cube_size: R,
) -> Result<OwnedDensityMap<I, R>, DensityMapError<R>> {
    profile!("parallel_generate_sparse_density_map");

    // Each thread will write to its own local density map
    let sparse_densities: ThreadLocal<RefCell<MapType<I, R>>> = ThreadLocal::new();

    // Generate thread local density maps
    {
        let density_map_generator = SparseDensityMapGenerator::try_new(
            grid,
            compact_support_radius,
            cube_size,
            particle_rest_mass,
        )?;

        profile!("generate thread local maps");

        match active_particles {
            // Process particles, when no list of active particles was provided
            None => {
                let chunk_size =
                    ChunkSize::new(&ParallelPolicy::default(), particle_positions.len())
                        .with_log("particles", "density map generation")
                        .chunk_size;

                particle_positions
                    .par_chunks(chunk_size)
                    .zip(particle_densities.par_chunks(chunk_size))
                    .for_each(|(position_chunk, density_chunk)| {
                        // Obtain mutable reference to thread local density map
                        let map = sparse_densities
                            .get_or(|| RefCell::new(MapType::with_hasher(HashState::default())));
                        let mut mut_map = map.borrow_mut();

                        let process_particle_map = |particle_data: (&Vector3<R>, R)| {
                            let (particle, particle_density) = particle_data;
                            density_map_generator.compute_particle_density_contribution(
                                grid,
                                &mut mut_map,
                                particle,
                                particle_density,
                            );
                        };

                        assert_eq!(position_chunk.len(), density_chunk.len());
                        position_chunk
                            .iter()
                            .zip(density_chunk.iter().copied())
                            .for_each(process_particle_map);
                    })
            }
            // Process particles, when only a subset is active
            Some(indices) => {
                let chunk_size = ChunkSize::new(&ParallelPolicy::default(), indices.len())
                    .with_log("active particles", "density map generation")
                    .chunk_size;

                indices.par_chunks(chunk_size).for_each(|index_chunk| {
                    // Obtain mutable reference to thread local density map
                    let map = sparse_densities
                        .get_or(|| RefCell::new(MapType::with_hasher(HashState::default())));
                    let mut mut_map = map.borrow_mut();

                    let process_particle_map = |particle_data: (&Vector3<R>, R)| {
                        let (particle, particle_density) = particle_data;
                        density_map_generator.compute_particle_density_contribution(
                            grid,
                            &mut mut_map,
                            particle,
                            particle_density,
                        );
                    };

                    index_chunk
                        .iter()
                        .map(|&i| (&particle_positions[i], particle_densities[i]))
                        .for_each(process_particle_map);
                });
            }
        }
    }

    // Merge the thread local density maps
    {
        profile!("merge thread local maps to global map");

        // Collect all thread local maps into a single vec
        let mut local_density_maps = sparse_densities
            .into_iter()
            .map(|m| m.into_inner())
            .collect::<Vec<_>>();

        info!(
            "Merging {} thread local density maps to a single global map...",
            local_density_maps.len()
        );

        // Merge local density maps in parallel by summing the density contributions
        let global_density_map = ParallelMapType::with_hasher(HashState::default());
        local_density_maps.par_iter_mut().for_each(|local_map| {
            for (idx, density) in local_map.drain() {
                *global_density_map.entry(idx).or_insert(R::zero()) += density;
            }
        });

        Ok(global_density_map.into())
    }
}

/// Internal helper type used to evaluate the density contribution for a particle
struct SparseDensityMapGenerator<I: Index, R: Real> {
    particle_rest_mass: R,
    half_supported_cells: I,
    supported_points: I,
    kernel_evaluation_radius_sq: R,
    kernel: CubicSplineKernel<R>,
    allowed_domain: Aabb3d<R>,
}

pub(crate) struct GridKernelExtents<I: Index, R: Real> {
    // The number of cells in each direction from a particle's cell that can be affected by its compact support
    pub half_supported_cells: I,
    // The total number of points per dimension that can be affected by a particle's compact support
    pub supported_points: I,
    // The resulting maximum kernel evaluation radius (more than the kernel compact support)
    pub kernel_evaluation_radius: R,
}

pub(crate) fn compute_kernel_evaluation_radius<I: Index, R: Real>(
    compact_support_radius: R,
    cube_size: R,
) -> GridKernelExtents<I, R> {
    assert!(
        compact_support_radius >= R::zero(),
        "compact support radius must be non-negative"
    );
    assert!(cube_size > R::zero(), "cube size must be positive");

    // The number of cells in each direction from a particle that can be affected by its compact support
    let half_supported_cells_real = (compact_support_radius / cube_size).ceil();
    // Convert to index type for cell and point indexing
    let half_supported_cells: I = half_supported_cells_real.to_index_unchecked();

    // The total number of cells per dimension that can be affected by a particle's compact support
    let supported_cells: I = half_supported_cells.times(2) + I::one();
    // The number of points corresponding to the number of supported cells
    let supported_points: I = I::one() + supported_cells;

    // Evaluate kernel in a smaller domain, points outside of this radius have to be assumed to be outside the iso-surface
    let kernel_evaluation_radius =
        cube_size * half_supported_cells_real * (R::one() + R::default_epsilon().sqrt());

    GridKernelExtents {
        half_supported_cells,
        supported_points,
        kernel_evaluation_radius,
    }
}

// TODO: Maybe remove allowed domain check? And require this is done before, using the active_particles array?
impl<I: Index, R: Real> SparseDensityMapGenerator<I, R> {
    fn try_new(
        grid: &UniformGrid<I, R>,
        compact_support_radius: R,
        cube_size: R,
        particle_rest_mass: R,
    ) -> Result<Self, DensityMapError<R>> {
        let GridKernelExtents {
            half_supported_cells,
            supported_points,
            kernel_evaluation_radius,
        } = compute_kernel_evaluation_radius(compact_support_radius, cube_size);

        // Pre-compute the kernel which can be queried using squared distances
        let kernel_evaluation_radius_sq = kernel_evaluation_radius * kernel_evaluation_radius;
        let kernel = CubicSplineKernel::new(compact_support_radius);

        // Shrink the allowed domain for particles by the kernel evaluation radius. This ensures that all cells/points
        // that are affected by a particle are actually part of the domain/grid, so it does not have to be checked in the loops below.
        // However, any particles inside of this margin, close to the border of the originally requested domain will be ignored.
        //
        // This also implies that this density map should always represent a closed surfaces.
        // If particles were closer to the AABB boundary than this margin, there could be holes in the resulting level-set.
        let allowed_domain = {
            let mut aabb = grid.aabb().clone();
            aabb.grow_uniformly(kernel_evaluation_radius.neg());
            aabb
        };

        if allowed_domain.is_degenerate() || !allowed_domain.is_consistent() {
            warn!(
                "The allowed domain of particles for a subdomain is inconsistent/degenerate: {:?}",
                allowed_domain
            );
            warn!(
                "No particles can be found in this domain. Increase the domain of the surface reconstruction to avoid this."
            );
            Err(DensityMapError::InvalidDomain {
                margin: kernel_evaluation_radius,
                domain: allowed_domain,
            })
        } else {
            Ok(Self {
                half_supported_cells,
                supported_points,
                kernel_evaluation_radius_sq,
                kernel,
                allowed_domain,
                particle_rest_mass,
            })
        }
    }

    /// Computes all density contributions of a particle to the background grid into the given map
    fn compute_particle_density_contribution(
        &self,
        grid: &UniformGrid<I, R>,
        sparse_densities: &mut MapType<I, R>,
        particle: &Vector3<R>,
        particle_density: R,
    ) {
        // Skip particles outside allowed domain
        if !self.allowed_domain.contains_point(particle) {
            return;
        }

        // Compute grid points affected by the particle
        let min_supported_point_ijk = {
            let cell_ijk = grid.enclosing_cell(particle);
            [
                cell_ijk[0] - self.half_supported_cells,
                cell_ijk[1] - self.half_supported_cells,
                cell_ijk[2] - self.half_supported_cells,
            ]
        };

        let max_supported_point_ijk = [
            min_supported_point_ijk[0] + self.supported_points,
            min_supported_point_ijk[1] + self.supported_points,
            min_supported_point_ijk[2] + self.supported_points,
        ];

        self.particle_support_loop(
            sparse_densities,
            grid,
            &min_supported_point_ijk,
            &max_supported_point_ijk,
            particle,
            particle_density,
        );
    }

    /// Loops over a cube of background grid points that are potentially in the support radius of the particle and evaluates density contributions
    #[inline(always)]
    fn particle_support_loop(
        &self,
        sparse_densities: &mut MapType<I, R>,
        grid: &UniformGrid<I, R>,
        min_supported_point_ijk: &[I; 3],
        max_supported_point_ijk: &[I; 3],
        particle: &Vector3<R>,
        particle_density: R,
    ) {
        // Compute the volume of this particle
        let particle_volume = self.particle_rest_mass / particle_density;

        // TODO: Check performance with just using multiplication
        let min_supported_point = grid.point_coordinates_array(min_supported_point_ijk);

        // dx, dy, dz are the deltas of the supported points as seen from the current particle position
        let mut dx = min_supported_point[0] - particle[0]
            // Subtract cell size because it will be added in the beginning of each loop iteration
            // this is done to avoid multiplications
            - grid.cell_size();

        // A range loop cannot be used here because the Step trait is unstable
        // but it is required for the Iter impl on Range
        // therefore a manual while loop has to be used

        // Loop over all points that might receive a density contribution from this particle
        let mut i = min_supported_point_ijk[0];
        while i != max_supported_point_ijk[0] {
            dx += grid.cell_size();
            let dxdx = dx * dx;

            let mut dy = min_supported_point[1] - particle[1] - grid.cell_size();
            let mut j = min_supported_point_ijk[1];
            while j != max_supported_point_ijk[1] {
                dy += grid.cell_size();
                let dydy = dy * dy;

                let mut dz = min_supported_point[2] - particle[2] - grid.cell_size();
                let mut k = min_supported_point_ijk[2];
                while k != max_supported_point_ijk[2] {
                    dz += grid.cell_size();
                    let dzdz = dz * dz;

                    let r_squared = dxdx + dydy + dzdz;
                    if r_squared < self.kernel_evaluation_radius_sq {
                        let density_contribution =
                            particle_volume * self.kernel.evaluate(r_squared.sqrt());

                        let flat_point_index = grid.flatten_point_indices(i, j, k);
                        *sparse_densities
                            .entry(flat_point_index)
                            .or_insert(R::zero()) += density_contribution;
                    }
                    k += I::one();
                }
                j += I::one();
            }
            i += I::one();
        }
    }
}

/// Converts a sparse density map (based on the implicit background grid) to a sparse hexahedral mesh with explicit coordinates for the cells' vertices.
#[inline(never)]
pub fn sparse_density_map_to_hex_mesh<I: Index, R: Real>(
    density_map: &DensityMap<I, R>,
    grid: &UniformGrid<I, R>,
    default_value: R,
) -> MeshWithData<R, HexMesh3d<R>> {
    profile!("sparse_density_map_to_hex_mesh");

    let mut mesh = HexMesh3d {
        vertices: Vec::new(),
        cells: Vec::new(),
    };
    let mut values = Vec::new();
    let mut cells = new_map();

    // Create vertices and cells for points with values
    density_map.for_each(|flat_point_index, point_value| {
        let point = grid.try_unflatten_point_index(flat_point_index).unwrap();
        let point_coords = grid.point_coordinates(&point);

        // Create vertex
        let vertex_index = mesh.vertices.len();
        mesh.vertices.push(point_coords);
        values.push(point_value);

        // Iterate over all cells that are adjacent to the point and store vertex index
        let neighborhood = grid.get_point_neighborhood(&point);
        for cell in grid.cells_adjacent_to_point(&neighborhood).iter().flatten() {
            let flat_cell_index = grid.flatten_cell_index(cell);

            let cell_connectivity_entry = cells
                .entry(flat_cell_index)
                .or_insert_with(|| [None, None, None, None, None, None, None, None]);

            let local_point_index = cell.local_point_index_of(point.index()).unwrap();
            cell_connectivity_entry[local_point_index] = Some(vertex_index);
        }
    });

    // Add missing vertices of cells using default values
    let mut additional_vertices = new_map();
    for (flat_cell_index, cell_vertices) in cells.iter_mut() {
        let cell = grid.try_unflatten_cell_index(*flat_cell_index).unwrap();

        for (local_point_index, vertex) in cell_vertices.iter_mut().enumerate() {
            if vertex.is_none() {
                // Map local point index to global index in grid
                let point = cell.global_point_index_of(local_point_index).unwrap();
                let flat_point_index = grid.flatten_point_index(&point);

                // Try to lookup the vertex associated with the point or create a new one with default value
                let vertex_entry =
                    additional_vertices
                        .entry(flat_point_index)
                        .or_insert_with(|| {
                            let point_coords = grid.point_coordinates(&point);
                            let vertex_index = mesh.vertices.len();
                            mesh.vertices.push(point_coords);
                            values.push(default_value);

                            vertex_index
                        });

                *vertex = Some(*vertex_entry);
            }
        }
    }

    // Add all cells to the mesh
    mesh.cells.reserve(cells.len());
    for cell_vertices in cells.values() {
        mesh.cells.push([
            cell_vertices[0].unwrap(),
            cell_vertices[1].unwrap(),
            cell_vertices[2].unwrap(),
            cell_vertices[3].unwrap(),
            cell_vertices[4].unwrap(),
            cell_vertices[5].unwrap(),
            cell_vertices[6].unwrap(),
            cell_vertices[7].unwrap(),
        ]);
    }

    MeshWithData::new(mesh).with_point_data(OwnedMeshAttribute::new_real_scalar(
        "density".to_string(),
        values,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neighborhood_search::neighborhood_search_naive;
    use crate::utils::{TestRng, hash_f32_values, simd_support_for_tests};

    const SUPPORT_RADIUS: f32 = 0.13;
    const REST_MASS: f32 = 0.7;

    /// Random particles in a unit cube with varying distance and some duplicates, shifted by the offset
    fn test_particles(n: usize, offset: Vector3<f32>) -> Vec<Vector3<f32>> {
        let mut rng = TestRng::new(4321);
        let mut particles: Vec<_> = (0..n)
            .map(|_| {
                let x = rng.next_f32();
                offset + Vector3::new(x * x, rng.next_f32(), rng.next_f32())
            })
            .collect();
        for i in 0..n / 50 {
            particles.push(particles[i * 7]);
        }
        particles
    }

    /// Computes the densities and weighted neighbor counts with SIMD
    fn compute_with_simd(
        particles: &[Vector3<f32>],
        neighbor_counts: bool,
        filter: impl Fn(usize) -> bool,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut domain = Aabb3d::par_from_points(particles);
        domain.grow_uniformly(0.5 * SUPPORT_RADIUS);
        let (mut densities, mut counts) = (Vec::new(), Vec::new());
        let computed = compute_particle_densities_simd::<i64, f32>(
            &domain,
            particles,
            SUPPORT_RADIUS,
            REST_MASS,
            &mut DenseGridBuffers::default(),
            &mut SimdDensityBuffers::default(),
            &mut densities,
            neighbor_counts.then_some(&mut counts),
            filter,
        );
        assert!(computed);
        (densities, counts)
    }

    #[test]
    fn test_simd_densities_match_neighborhood_lists() {
        if simd_support_for_tests("test_simd_densities_match_neighborhood_lists").is_none() {
            return;
        }
        for (n, offset) in [
            (1, Vector3::zeros()),
            (30, Vector3::zeros()),
            (3000, Vector3::new(-0.5, -0.4, -0.3)),
            (3000, Vector3::new(20.0, -10.0, 5.0)),
        ] {
            let particles = test_particles(n, offset);
            let filter = |i: usize| i % 5 != 1;
            let (densities, counts) = compute_with_simd(&particles, true, filter);
            assert_eq!(densities.len(), particles.len());
            assert_eq!(counts.len(), particles.len());

            // Reference in double precision
            let particles_f64: Vec<Vector3<f64>> = particles.iter().map(|p| p.cast()).collect();
            let (h, mass) = (SUPPORT_RADIUS as f64, REST_MASS as f64);
            let mut neighbors = Vec::new();
            neighborhood_search_naive(&particles_f64, h, &mut neighbors);
            let mut expected_densities = Vec::new();
            sequential_compute_particle_densities_filtered::<i64, f64, _>(
                &particles_f64,
                neighbors.as_slice(),
                h,
                mass,
                &mut expected_densities,
                filter,
            );
            let mut expected_counts = Vec::new();
            compute_weighted_neighbor_counts(
                &particles_f64,
                &neighbors,
                h,
                false,
                &mut expected_counts,
            );

            for i in 0..particles.len() {
                if !filter(i) {
                    continue;
                }
                let (density, expected) = (densities[i] as f64, expected_densities[i]);
                assert!(
                    (density - expected).abs() <= 2e-6 * expected,
                    "density {density} differs from {expected}"
                );
                let (count, expected) = (counts[i] as f64, expected_counts[i]);
                assert!(
                    (count - expected).abs() <= 2e-6 * (1.0 + expected),
                    "weighted neighbor count {count} differs from {expected}"
                );
            }

            // The densities do not depend on whether the weighted neighbor counts are computed
            let (same_densities, no_counts) = compute_with_simd(&particles, false, filter);
            assert_eq!(same_densities, densities);
            assert!(no_counts.is_empty());
        }
    }

    #[test]
    fn test_simd_densities_unsupported() {
        let particles = vec![Vector3::zeros(); 10];
        let compute = |half_extent: f64| {
            compute_particle_densities_simd::<i64, f64>(
                &Aabb3d::new(Vector3::repeat(-half_extent), Vector3::repeat(half_extent)),
                &particles,
                0.1,
                1.0,
                &mut DenseGridBuffers::default(),
                &mut SimdDensityBuffers::default(),
                &mut Vec::new(),
                None,
                |_| true,
            )
        };
        assert!(!compute(1.0), "there is no implementation for f64");

        // Too many cells for the dense cell grid
        let particles = vec![Vector3::zeros(); 10];
        assert!(!compute_particle_densities_simd::<i64, f32>(
            &Aabb3d::new(Vector3::repeat(-100.0), Vector3::repeat(100.0)),
            &particles,
            0.1,
            1.0,
            &mut DenseGridBuffers::default(),
            &mut SimdDensityBuffers::default(),
            &mut Vec::new(),
            None,
            |_| true,
        ));
    }

    #[test]
    fn test_simd_densities_identical_across_architectures() {
        if simd_support_for_tests("test_simd_densities_identical_across_architectures").is_none() {
            return;
        }
        let particles = test_particles(3000, Vector3::new(-0.5, 3.0, 0.1));
        let (densities, counts) = compute_with_simd(&particles, true, |i| i % 5 != 1);
        // Computed with NEON on aarch64 (Apple M5 Pro) and checked with AVX2 on x86_64 (AMD Ryzen 9 5950X)
        assert_eq!(
            (hash_f32_values(&densities), hash_f32_values(&counts)),
            (12020638885739208137, 3323739933663610238),
            "the SIMD densities differ from the values computed on other architectures"
        );
    }
}
