//! Neighborhood search based on spatial hashing or a dense cell grid
//!
//! This module provides sequential and parallel neighborhood search implementations. The algorithms
//! return per-particle neighborhood lists with indices of all particles that are within the given
//! radius of the particle. All implementations use a grid of cells with the search radius as edge length,
//! they differ in how the particles of the cells are stored:
//!  - Spatial hashing ([`neighborhood_search_spatial_hashing`], [`neighborhood_search_spatial_hashing_parallel`],
//!    [`neighborhood_search_spatial_hashing_flat`]): a hash map from the occupied cells to their particles.
//!    The memory usage only depends on the number of particles, which suits sparse particles in large domains.
//!  - Dense cell grid ([`neighborhood_search_dense_grid_flat`]): the particles are sorted by cell into a
//!    dense array of all cells of the domain. This avoids the hashing and reads the candidates of a particle
//!    from contiguous memory, which is considerably faster for compact particle distributions, but its
//!    memory usage grows with the volume of the domain (it falls back to spatial hashing for very sparse inputs).
//!
//! The flat variants store all neighbor lists in a single [`FlatNeighborhoodList`] and give identical
//! results (including the order of the neighbors).

use crate::uniform_grid::UniformGrid;
use crate::utils::UnsafeSlice;
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
use crate::utils::{SimdFeatures, detect_simd_support, try_cast_mut, try_cast_ref, try_cast_slice};
use crate::{Aabb3d, HashState, Index, MapType, ParallelMapType, Real, new_map, profile};
use nalgebra::Vector3;
use rayon::prelude::*;

// TODO: Replace some unwrap() calls with errors, e.g. if domain excludes some particles that are neighbors
// TODO: Check if input parameters are valid (valid domain, valid search radius)
// TODO: Write tests with sample data for neighborhood search

/// Performs a neighborhood search, returning the indices of all neighboring particles in the given search radius per particle
#[inline(never)]
pub fn search<I: Index, R: Real>(
    domain: &Aabb3d<R>,
    particle_positions: &[Vector3<R>],
    search_radius: R,
    enable_multi_threading: bool,
) -> Vec<Vec<usize>> {
    let mut particle_neighbor_lists = Vec::new();
    if enable_multi_threading {
        neighborhood_search_spatial_hashing_parallel::<I, R>(
            domain,
            particle_positions,
            search_radius,
            &mut particle_neighbor_lists,
        )
    } else {
        neighborhood_search_spatial_hashing::<I, R>(
            domain,
            particle_positions,
            search_radius,
            &mut particle_neighbor_lists,
        )
    }
    particle_neighbor_lists
}

/// Performs a neighborhood search inplace, stores the indices of all neighboring particles in the given search radius per particle in the given vector
#[inline(never)]
pub fn search_inplace<I: Index, R: Real>(
    domain: &Aabb3d<R>,
    particle_positions: &[Vector3<R>],
    search_radius: R,
    enable_multi_threading: bool,
    particle_neighbor_lists: &mut Vec<Vec<usize>>,
) {
    if enable_multi_threading {
        neighborhood_search_spatial_hashing_parallel::<I, R>(
            domain,
            particle_positions,
            search_radius,
            particle_neighbor_lists,
        )
    } else {
        neighborhood_search_spatial_hashing::<I, R>(
            domain,
            particle_positions,
            search_radius,
            particle_neighbor_lists,
        )
    }
}

/// Performs a naive neighborhood search with `O(N^2)` complexity, only recommended for testing
#[inline(never)]
pub fn neighborhood_search_naive<R: Real>(
    particle_positions: &[Vector3<R>],
    search_radius: R,
    neighborhood_list: &mut Vec<Vec<usize>>,
) {
    profile!("neighborhood_search_naive");

    init_neighborhood_list(neighborhood_list, particle_positions.len());
    let search_radius_squared = search_radius * search_radius;

    for (idx_i, pos_i) in particle_positions.iter().enumerate() {
        let neighbors_i = neighborhood_list.get_mut(idx_i).unwrap();
        for (idx_j, pos_j) in particle_positions.iter().enumerate() {
            let is_neighbor = (pos_j - pos_i).norm_squared() <= search_radius_squared;
            if is_neighbor && idx_j != idx_i {
                neighbors_i.push(idx_j);
            }
        }
    }
}

/// Allocates enough storage for the given number of particles and clears all existing neighborhood lists
fn init_neighborhood_list(neighborhood_list: &mut Vec<Vec<usize>>, new_len: usize) {
    profile!("init_neighborhood_list");

    let old_len = neighborhood_list.len();
    // Reset all neighbor lists that won't be truncated
    for particle_list in neighborhood_list.iter_mut().take(old_len.min(new_len)) {
        particle_list.clear();
    }

    // Ensure that length is correct
    neighborhood_list.resize_with(new_len, || Vec::with_capacity(15));
}

/// Allocates enough storage for the given number of particles and clears all existing neighborhood lists in parallel
fn par_init_neighborhood_list(neighborhood_list: &mut Vec<Vec<usize>>, new_len: usize) {
    let old_len = neighborhood_list.len();
    // Reset all neighbor lists that won't be truncated
    neighborhood_list
        .par_iter_mut()
        .with_min_len(8)
        .take(old_len.min(new_len))
        .for_each(|particle_list| {
            particle_list.clear();
        });

    // Ensure that length is correct
    neighborhood_list.resize_with(new_len, || Vec::with_capacity(15));
}

/// Performs a neighborhood search (sequential implementation)
///
/// Returns the indices of all neighboring particles in the given search radius per particle as a `Vec<Vec<usize>>`.
#[inline(never)]
pub fn neighborhood_search_spatial_hashing<I: Index, R: Real>(
    domain: &Aabb3d<R>,
    particle_positions: &[Vector3<R>],
    search_radius: R,
    neighborhood_list: &mut Vec<Vec<usize>>,
) {
    neighborhood_search_spatial_hashing_filtered::<I, R>(
        domain,
        particle_positions,
        search_radius,
        neighborhood_list,
        |_| true,
    )
}

/// Performs a neighborhood search (sequential implementation, with filter)
///
/// Returns the indices of all neighboring particles in the given search radius per particle as a `Vec<Vec<usize>>`.
/// The filter specifies which particles the neighbor lists should be computed for (`true`: compute neighbors).
/// Note that the particles that were filtered out will still appear in the neighbor lists of the particles that were not filtered out.
#[inline(never)]
pub fn neighborhood_search_spatial_hashing_filtered<I: Index, R: Real>(
    domain: &Aabb3d<R>,
    particle_positions: &[Vector3<R>],
    search_radius: R,
    neighborhood_list: &mut Vec<Vec<usize>>,
    filter: impl Fn(usize) -> bool,
) {
    // FIXME: Replace unwraps?
    profile!("neighborhood_search_spatial_hashing_filtered");

    assert!(
        search_radius > R::zero(),
        "Search radius for neighborhood search has to be positive!"
    );
    assert!(
        domain.is_consistent(),
        "Domain for neighborhood search has to be consistent!"
    );
    assert!(
        !domain.is_degenerate(),
        "Domain for neighborhood search cannot be degenerate!"
    );

    let search_radius_squared = search_radius * search_radius;

    // Create a new grid for neighborhood search
    let grid = UniformGrid::from_aabb(domain, search_radius)
        .expect("Failed to construct grid for neighborhood search!");
    // Map for spatially hashed storage of all particles (map from cell -> enclosed particles)
    let particles_per_cell =
        sequential_generate_cell_to_particle_map::<I, R>(&grid, particle_positions);

    // Build neighborhood lists cell by cell
    init_neighborhood_list(neighborhood_list, particle_positions.len());
    {
        profile!("calculate_particle_neighbors_seq");
        let mut potential_neighbor_particle_vecs = Vec::new();
        for (&flat_cell_index, particles) in &particles_per_cell {
            let current_cell = grid.try_unflatten_cell_index(flat_cell_index).unwrap();

            // Collect references to the particle lists of all existing adjacent cells and the cell itself
            potential_neighbor_particle_vecs.clear();
            potential_neighbor_particle_vecs.extend(
                grid.cells_adjacent_to_cell(&current_cell)
                    .chain(std::iter::once(current_cell))
                    .filter_map(|c| {
                        let flat_cell_index = grid.flatten_cell_index(&c);
                        particles_per_cell.get(&flat_cell_index)
                    }),
            );

            // Returns an iterator over all particles of all adjacent cells and the cell itself
            let potential_neighbor_particle_iter = || {
                potential_neighbor_particle_vecs
                    .iter()
                    .flat_map(|v| v.iter())
            };

            // Iterate over all particles of the current cell
            for &particle_i in particles {
                if !filter(particle_i) {
                    continue;
                }

                let pos_i = &particle_positions[particle_i];
                let particle_i_neighbors = &mut neighborhood_list[particle_i];

                // Check for neighborhood with all neighboring cells
                for &particle_j in potential_neighbor_particle_iter() {
                    if particle_i == particle_j {
                        continue;
                    }

                    let pos_j = &particle_positions[particle_j];
                    if (pos_j - pos_i).norm_squared() < search_radius_squared {
                        // A neighbor was found
                        particle_i_neighbors.push(particle_j);
                    }
                }
            }
        }
    }
}

/// Stores particle neighborhood lists contiguously in memory using a second offset array
///
/// The neighbors of particle `i` are `neighbors[offsets[i]..offsets[i + 1]]`. This is the output buffer
/// of the flat neighborhood searches (e.g. [`neighborhood_search_dense_grid_flat`]), which fill it in
/// place and reuse its allocations. Therefore, its fields are public and their consistency is not enforced.
/// The accessors have the same names and semantics as the ones of [`VertexVertexConnectivity`](crate::mesh::VertexVertexConnectivity),
/// which can be created from the two arrays without copying with
/// [`VertexVertexConnectivity::from_offsets_and_neighbors`](crate::mesh::VertexVertexConnectivity::from_offsets_and_neighbors).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlatNeighborhoodList {
    /// Offsets of the neighborhood lists of all particles (one more entry than the number of particles, the last entry is the total number of neighbors)
    pub offsets: Vec<usize>,
    /// Neighborhood lists of all particles
    pub neighbors: Vec<usize>,
}

impl Default for FlatNeighborhoodList {
    fn default() -> Self {
        Self {
            offsets: vec![0],
            neighbors: vec![],
        }
    }
}

impl FlatNeighborhoodList {
    /// Returns the total number of particles this list has neighborhood information about
    pub fn len(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Returns whether this list has neighborhood information about no particle
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns the neighborhood list of the given particle, panics if the particle index is out of bounds
    #[inline(always)]
    pub fn neighbors(&self, particle_i: usize) -> &[usize] {
        &self.neighbors[self.offsets[particle_i]..self.offsets[particle_i + 1]]
    }

    /// Returns the neighborhood list of the given particle or `None` if the particle index is out of bounds
    pub fn get_neighbors(&self, particle_i: usize) -> Option<&[usize]> {
        let start = *self.offsets.get(particle_i)?;
        let end = *self.offsets.get(particle_i + 1)?;
        self.neighbors.get(start..end)
    }

    /// Returns the mutable neighborhood list of the given particle or `None` if the particle index is out of bounds
    pub fn get_neighbors_mut(&mut self, particle_i: usize) -> Option<&mut [usize]> {
        let start = *self.offsets.get(particle_i)?;
        let end = *self.offsets.get(particle_i + 1)?;
        self.neighbors.get_mut(start..end)
    }

    /// Returns an iterator over the neighborhood lists of all particles
    pub fn iter(&self) -> impl ExactSizeIterator<Item = &[usize]> + '_ {
        self.offsets
            .windows(2)
            .map(|range| &self.neighbors[range[0]..range[1]])
    }

    /// Converts this flat neighbor list to its nested `Vec` representation
    pub fn to_vec_vec(&self) -> Vec<Vec<usize>> {
        self.iter().map(<[usize]>::to_vec).collect()
    }
}

impl std::ops::Index<usize> for FlatNeighborhoodList {
    type Output = [usize];

    /// Returns the neighborhood list of the given particle (see [`FlatNeighborhoodList::neighbors`])
    #[inline(always)]
    fn index(&self, particle_i: usize) -> &[usize] {
        self.neighbors(particle_i)
    }
}

/// Trait unifying different particle neighborhood list storage formats
pub trait NeighborhoodList {
    /// Returns the total number of particles this list has neighborhood information about
    fn len(&self) -> usize;
    /// Returns whether this list has neighborhood information about no particles
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Returns the neighborhood list of the given particle
    fn neighbors(&self, particle_i: usize) -> &[usize];
}

impl NeighborhoodList for FlatNeighborhoodList {
    fn len(&self) -> usize {
        self.len()
    }

    fn neighbors(&self, particle_i: usize) -> &[usize] {
        self.neighbors(particle_i)
    }
}

/// Implementation for `Vec<Vec<usize>>` and `[Vec<usize>]`
impl<T: AsRef<[Vec<usize>]> + ?Sized> NeighborhoodList for T {
    fn len(&self) -> usize {
        self.as_ref().len()
    }

    fn neighbors(&self, particle_i: usize) -> &[usize] {
        &self.as_ref()[particle_i]
    }
}

/// Performs a neighborhood search using spatial hashing (sequential implementation, returning a [`FlatNeighborhoodList`])
///
/// Returns the indices of all neighboring particles in the given search radius per particle as a [`FlatNeighborhoodList`].
/// See [`neighborhood_search_spatial_hashing_flat_filtered`] for the performance characteristics and
/// [`neighborhood_search_dense_grid_flat`] for an alternative implementation with identical results.
pub fn neighborhood_search_spatial_hashing_flat<I: Index, R: Real>(
    domain: &Aabb3d<R>,
    particle_positions: &[Vector3<R>],
    search_radius: R,
    neighborhood_list: &mut FlatNeighborhoodList,
) {
    profile!("neighborhood_search_spatial_hashing_flat");

    neighborhood_search_spatial_hashing_flat_filtered::<I, R>(
        domain,
        particle_positions,
        search_radius,
        neighborhood_list,
        |_| true,
    )
}

/// Performs a neighborhood search using spatial hashing (sequential implementation, with filter, returning a [`FlatNeighborhoodList`])
///
/// Returns the indices of all neighboring particles in the given search radius per particle as a [`FlatNeighborhoodList`].
/// The filter specifies which particles the neighbor lists should be computed for (`true`: compute neighbors).
/// Note that the particles that were filtered out will still appear in the neighbor lists of the particles that were not filtered out.
///
/// The particles are stored in a hash map from the occupied cells (with the search radius as edge length)
/// to the particles in the cell. Its memory usage only depends on the number of particles, so it is suited
/// for sparse particle distributions in large domains. The hash lookups and the scattered particle storage
/// make it slower than [`neighborhood_search_dense_grid_flat_filtered`] for compact particle distributions,
/// which gives identical results (including the order of the neighbors).
pub fn neighborhood_search_spatial_hashing_flat_filtered<I: Index, R: Real>(
    domain: &Aabb3d<R>,
    particle_positions: &[Vector3<R>],
    search_radius: R,
    neighborhood_list: &mut FlatNeighborhoodList,
    filter: impl Fn(usize) -> bool,
) {
    profile!("neighborhood_search_spatial_hashing_flat_filtered");

    let grid = init_flat_neighborhood_search(
        domain,
        particle_positions,
        search_radius,
        neighborhood_list,
        &mut Vec::new(),
    );
    collect_neighbors_spatial_hashing_flat_filtered::<I, R, true, false>(
        &grid,
        particle_positions,
        search_radius * search_radius,
        neighborhood_list,
        &mut Vec::new(),
        filter,
    );
}

/// Performs a neighborhood search using a dense cell grid (sequential implementation, returning a [`FlatNeighborhoodList`])
///
/// Returns the indices of all neighboring particles in the given search radius per particle as a [`FlatNeighborhoodList`].
/// See [`neighborhood_search_dense_grid_flat_filtered`] for the performance characteristics and
/// [`neighborhood_search_spatial_hashing_flat`] for an alternative implementation with identical results.
pub fn neighborhood_search_dense_grid_flat<I: Index, R: Real>(
    domain: &Aabb3d<R>,
    particle_positions: &[Vector3<R>],
    search_radius: R,
    neighborhood_list: &mut FlatNeighborhoodList,
) {
    profile!("neighborhood_search_dense_grid_flat");

    neighborhood_search_dense_grid_flat_filtered::<I, R>(
        domain,
        particle_positions,
        search_radius,
        neighborhood_list,
        |_| true,
    )
}

/// Performs a neighborhood search using a dense cell grid (sequential implementation, with filter, returning a [`FlatNeighborhoodList`])
///
/// Returns the indices of all neighboring particles in the given search radius per particle as a [`FlatNeighborhoodList`].
/// The filter specifies which particles the neighbor lists should be computed for (`true`: compute neighbors).
/// Note that the particles that were filtered out will still appear in the neighbor lists of the particles that were not filtered out.
///
/// The particles are sorted by their cell (with the search radius as edge length) into a dense array of
/// all cells of the domain, so the candidates of a particle are read from a few contiguous ranges of
/// memory without hashing. This makes it considerably faster than
/// [`neighborhood_search_spatial_hashing_flat_filtered`] for compact particle distributions, e.g. the
/// subdomains of the reconstruction, and gives identical results (including the order of the neighbors).
/// Its memory usage grows with the number of cells of the domain: if the domain has many more cells than
/// there are particles (sparse particles in a large domain), it falls back to spatial hashing.
pub fn neighborhood_search_dense_grid_flat_filtered<I: Index, R: Real>(
    domain: &Aabb3d<R>,
    particle_positions: &[Vector3<R>],
    search_radius: R,
    neighborhood_list: &mut FlatNeighborhoodList,
    filter: impl Fn(usize) -> bool,
) {
    neighborhood_search_dense_grid_flat_filtered_impl::<I, R, true, false>(
        domain,
        particle_positions,
        search_radius,
        neighborhood_list,
        &mut Vec::new(),
        &mut DenseGridBuffers::default(),
        false,
        filter,
    )
}

/// Buffers of the dense cell grid neighborhood search, can be reused for repeated searches (e.g. of many subdomains)
#[derive(Default)]
pub(crate) struct DenseGridBuffers<R: Real> {
    /// Cell of each particle
    particle_cells: Vec<[usize; 3]>,
    /// Start of the particles of each cell in the sorted storage (and the end of the last cell)
    cell_start: Vec<usize>,
    /// Insertion position of each cell during the sort
    cell_cursor: Vec<usize>,
    /// Particle positions sorted by cell
    sorted_positions: Vec<Vector3<R>>,
    /// Position of each particle in the sorted storage
    particle_slots: Vec<usize>,
}

/// Performs a neighborhood search like [`neighborhood_search_dense_grid_flat_filtered`] and additionally stores the squared distance of every neighbor
///
/// The squared distances are stored in the same order as `neighborhood_list.neighbors`, i.e. the squared
/// distances of the neighbors of particle `i` are `squared_distances[offsets[i]..offsets[i + 1]]`.
/// They are bitwise identical to `(x_j - x_i).norm_squared()` of the neighbor at `x_j` of the particle at `x_i`.
///
/// If `store_indices` is `false`, only the offsets `neighborhood_list.offsets` and the squared distances
/// are computed and `neighborhood_list.neighbors` is left empty.
#[allow(clippy::too_many_arguments)]
pub(crate) fn neighborhood_search_dense_grid_flat_filtered_with_squared_distances<
    I: Index,
    R: Real,
>(
    domain: &Aabb3d<R>,
    particle_positions: &[Vector3<R>],
    search_radius: R,
    neighborhood_list: &mut FlatNeighborhoodList,
    squared_distances: &mut Vec<R>,
    buffers: &mut DenseGridBuffers<R>,
    store_indices: bool,
    enable_simd: bool,
    filter: impl Fn(usize) -> bool,
) {
    if store_indices {
        neighborhood_search_dense_grid_flat_filtered_impl::<I, R, true, true>(
            domain,
            particle_positions,
            search_radius,
            neighborhood_list,
            squared_distances,
            buffers,
            enable_simd,
            filter,
        )
    } else {
        neighborhood_search_dense_grid_flat_filtered_impl::<I, R, false, true>(
            domain,
            particle_positions,
            search_radius,
            neighborhood_list,
            squared_distances,
            buffers,
            enable_simd,
            filter,
        )
    }
}

/// Checks the parameters of a flat neighborhood search, clears the output and returns the grid of the search
fn init_flat_neighborhood_search<I: Index, R: Real>(
    domain: &Aabb3d<R>,
    particle_positions: &[Vector3<R>],
    search_radius: R,
    neighborhood_list: &mut FlatNeighborhoodList,
    squared_distances: &mut Vec<R>,
) -> UniformGrid<I, R> {
    assert!(
        search_radius > R::zero(),
        "Search radius for neighborhood search has to be positive!"
    );
    assert!(
        domain.is_consistent(),
        "Domain for neighborhood search has to be consistent!"
    );
    assert!(
        !domain.is_degenerate(),
        "Domain for neighborhood search cannot be degenerate!"
    );

    neighborhood_list.offsets.clear();
    neighborhood_list
        .offsets
        .resize(particle_positions.len() + 1, 0);
    neighborhood_list.neighbors.clear();
    squared_distances.clear();

    // Create a new grid for neighborhood search
    UniformGrid::from_aabb(domain, search_radius)
        .expect("Failed to construct grid for neighborhood search!")
}

/// Implementation of the dense cell grid neighborhood search, stores the indices and/or the squared distances of the neighbors
#[allow(clippy::too_many_arguments)]
fn neighborhood_search_dense_grid_flat_filtered_impl<
    I: Index,
    R: Real,
    const STORE_INDICES: bool,
    const STORE_DISTANCES: bool,
>(
    domain: &Aabb3d<R>,
    particle_positions: &[Vector3<R>],
    search_radius: R,
    neighborhood_list: &mut FlatNeighborhoodList,
    squared_distances: &mut Vec<R>,
    buffers: &mut DenseGridBuffers<R>,
    enable_simd: bool,
    filter: impl Fn(usize) -> bool,
) {
    profile!("neighborhood_search_dense_grid_flat_filtered");

    let grid = init_flat_neighborhood_search(
        domain,
        particle_positions,
        search_radius,
        neighborhood_list,
        squared_distances,
    );
    let search_radius_squared = search_radius * search_radius;

    // Use a dense cell grid (counting sort of the particles by cell) if the number of cells is not
    // excessive compared to the number of particles, otherwise fall back to spatial hashing
    let n_cells = grid
        .cells_per_dim()
        .iter()
        .try_fold(1usize, |acc, n: &I| acc.checked_mul(n.to_usize()?));
    if let Some(n_cells) = n_cells
        && n_cells <= 8 * particle_positions.len() + (1 << 16)
    {
        collect_neighbors_dense_grid_flat_filtered::<I, R, STORE_INDICES, STORE_DISTANCES>(
            &grid,
            n_cells,
            particle_positions,
            search_radius_squared,
            neighborhood_list,
            squared_distances,
            buffers,
            enable_simd,
            filter,
        );
    } else {
        collect_neighbors_spatial_hashing_flat_filtered::<I, R, STORE_INDICES, STORE_DISTANCES>(
            &grid,
            particle_positions,
            search_radius_squared,
            neighborhood_list,
            squared_distances,
            filter,
        );
    }
}

/// Collects neighbors using spatial hashing (map from cell -> enclosed particles)
fn collect_neighbors_spatial_hashing_flat_filtered<
    I: Index,
    R: Real,
    const STORE_INDICES: bool,
    const STORE_DISTANCES: bool,
>(
    grid: &UniformGrid<I, R>,
    particle_positions: &[Vector3<R>],
    search_radius_squared: R,
    neighborhood_list: &mut FlatNeighborhoodList,
    squared_distances: &mut Vec<R>,
    filter: impl Fn(usize) -> bool,
) {
    // Map for spatially hashed storage of all particles (map from cell -> enclosed particles)
    let particles_per_cell =
        sequential_generate_cell_to_particle_map_with_positions::<I, R>(grid, particle_positions);

    profile!("collect particle neighbors");
    let mut cell_buffer = Vec::with_capacity(27);
    let mut candidate_buffer = Vec::with_capacity(1000);
    let mut n = 0;
    for (particle_i, pos_i) in particle_positions.iter().enumerate() {
        // Store start index of the current particle neighbor list
        neighborhood_list.offsets[particle_i] = n;

        if !filter(particle_i) {
            continue;
        }

        // Cell of the current particle
        let current_cell = grid.get_cell(grid.enclosing_cell(pos_i)).unwrap();

        // Collect indices of cells to check
        cell_buffer.clear();
        cell_buffer.extend(
            grid.cells_adjacent_to_cell(&current_cell)
                .chain(std::iter::once(current_cell))
                .map(|c| grid.flatten_cell_index(&c)),
        );

        // Compute the total number of particles that are neighbor candidates
        let num_candidates: usize = cell_buffer
            .iter()
            .filter_map(|c| particles_per_cell.get(c))
            .map(|(indices, _)| indices.len())
            .sum();
        candidate_buffer.resize(num_candidates, (0, R::zero()));

        // Compute distances to all neighbor candidates
        let mut counter = 0;
        cell_buffer
            .iter()
            .filter_map(|c| particles_per_cell.get(c))
            .for_each(|(indices, positions)| {
                for (&particle_j, pos_j) in indices.iter().zip(positions.iter()) {
                    candidate_buffer[counter] = (particle_j, (pos_j - pos_i).norm_squared());
                    counter += 1;
                }
            });

        // Filter for particles that are actually neighbors
        for &(idx, dist) in candidate_buffer
            .iter()
            .filter(|(idx, dist)| *idx != particle_i && *dist < search_radius_squared)
        {
            if STORE_INDICES {
                neighborhood_list.neighbors.push(idx);
            }
            if STORE_DISTANCES {
                squared_distances.push(dist);
            }
            n += 1;
        }
    }
    // Store end of the last neighbor list
    *neighborhood_list.offsets.last_mut().unwrap() = n;
}

/// Calls `visit(begin, end)` for the ranges of the sorted particle storage of the dense cell grid that contain the neighbor candidates of a particle
///
/// The candidates are all particles in the cell `[ci, cj, ck]` of the particle and its adjacent cells, except
/// the particle itself (at `slot` of the sorted storage). The cells are visited in the order of
/// [`UniformGrid::cells_adjacent_to_cell`] followed by the particle's own cell (z is the fastest varying
/// index, so the cells k-1, k, k+1 of a column are one contiguous range). Together with the stable sort
/// of the particles by cell, this makes the neighbor lists identical (including the order of the
/// neighbors) to the spatial hashing implementation.
#[inline(always)]
fn for_each_candidate_range(
    [nx, ny, nz]: [usize; 3],
    cell_start: &[usize],
    [ci, cj, ck]: [usize; 3],
    slot: usize,
    mut visit: impl FnMut(usize, usize),
) {
    // The cell ranges (and the buffers of the SIMD implementations sized by them) are only consistent for cells of the grid
    assert!(
        ci < nx && cj < ny && ck < nz,
        "cell of the particle has to be in the grid"
    );
    let flat_cell = |i: usize, j: usize, k: usize| (i * ny + j) * nz + k;
    let k_lo = ck.saturating_sub(1);
    let k_hi = (ck + 1).min(nz - 1);
    for i in ci.saturating_sub(1)..=(ci + 1).min(nx - 1) {
        for j in cj.saturating_sub(1)..=(cj + 1).min(ny - 1) {
            if i == ci && j == cj {
                // Own column: cells k-1 and k+1, the particle's own cell is visited last
                if ck > 0 {
                    let c = flat_cell(i, j, ck - 1);
                    visit(cell_start[c], cell_start[c + 1]);
                }
                if ck + 1 < nz {
                    let c = flat_cell(i, j, ck + 1);
                    visit(cell_start[c], cell_start[c + 1]);
                }
            } else {
                visit(
                    cell_start[flat_cell(i, j, k_lo)],
                    cell_start[flat_cell(i, j, k_hi) + 1],
                );
            }
        }
    }

    // The particle's own cell without the particle itself
    let c = flat_cell(ci, cj, ck);
    assert!(
        cell_start[c] <= slot && slot < cell_start[c + 1],
        "slot of the particle has to be in its cell"
    );
    visit(cell_start[c], slot);
    visit(slot + 1, cell_start[c + 1]);
}

/// Collects neighbors using a dense cell grid, the particles are sorted by cell using a (stable) counting sort
///
/// The resulting neighbor lists are identical (including the order of the neighbors) to the
/// spatial hashing based implementation (see [`for_each_candidate_range`]).
#[allow(clippy::too_many_arguments)]
fn collect_neighbors_dense_grid_flat_filtered<
    I: Index,
    R: Real,
    const STORE_INDICES: bool,
    const STORE_DISTANCES: bool,
>(
    grid: &UniformGrid<I, R>,
    n_cells: usize,
    particle_positions: &[Vector3<R>],
    search_radius_squared: R,
    neighborhood_list: &mut FlatNeighborhoodList,
    squared_distances: &mut Vec<R>,
    buffers: &mut DenseGridBuffers<R>,
    enable_simd: bool,
    filter: impl Fn(usize) -> bool,
) {
    let [nx, ny, nz] = grid.cells_per_dim().map(|n| n.to_usize().unwrap());
    let flat_cell = |ijk: [usize; 3]| (ijk[0] * ny + ijk[1]) * nz + ijk[2];

    // Counting sort of the particles by their enclosing cell
    {
        profile!("sort particles into dense cell grid");
        let DenseGridBuffers {
            particle_cells,
            cell_start,
            cell_cursor,
            sorted_positions,
            particle_slots,
        } = &mut *buffers;

        particle_cells.clear();
        particle_cells.reserve(particle_positions.len());
        // Number of particles per cell, shifted by one for the exclusive prefix sum
        cell_start.clear();
        cell_start.resize(n_cells + 1, 0);
        for particle in particle_positions {
            let cell = grid
                .get_cell(grid.enclosing_cell(particle))
                .expect("particle has to be inside of the neighborhood search domain");
            let ijk = cell.index().map(|i| i.to_usize().unwrap());
            cell_start[flat_cell(ijk) + 1] += 1;
            particle_cells.push(ijk);
        }
        for c in 0..n_cells {
            cell_start[c + 1] += cell_start[c];
        }

        cell_cursor.clear();
        cell_cursor.extend_from_slice(&cell_start[..n_cells]);
        // Padded by `SORTED_POSITIONS_PADDING` entries, so that the SIMD loop can load full vectors at the end
        // (all other entries are overwritten below, so only the padding has to be reset)
        let num_particles = particle_positions.len();
        sorted_positions.resize(num_particles + SORTED_POSITIONS_PADDING, Vector3::zeros());
        sorted_positions.truncate(num_particles + SORTED_POSITIONS_PADDING);
        sorted_positions[num_particles..].fill(Vector3::zeros());
        // Position of each particle in the sorted storage (every entry is overwritten below)
        particle_slots.resize(num_particles, 0);
        particle_slots.truncate(num_particles);
        for (particle_i, (particle, ijk)) in particle_positions
            .iter()
            .zip(particle_cells.iter())
            .enumerate()
        {
            let cursor = &mut cell_cursor[flat_cell(*ijk)];
            sorted_positions[*cursor] = *particle;
            particle_slots[particle_i] = *cursor;
            *cursor += 1;
        }
    }
    let particle_cells = buffers.particle_cells.as_slice();
    let cell_start = buffers.cell_start.as_slice();
    let sorted_positions = buffers.sorted_positions.as_slice();
    let particle_slots = buffers.particle_slots.as_slice();

    // SIMD implementations of the search that only stores the squared distances
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
    if !STORE_INDICES
        && STORE_DISTANCES
        && enable_simd
        && let Some(sorted_positions) = try_cast_slice::<_, Vector3<f32>>(sorted_positions)
        && let Some(particle_positions) = try_cast_slice::<_, Vector3<f32>>(particle_positions)
        && let Some(squared_distances) = try_cast_mut::<Vec<R>, Vec<f32>>(squared_distances)
        && let Some(&search_radius_squared) = try_cast_ref::<R, f32>(&search_radius_squared)
    {
        let offsets = &mut neighborhood_list.offsets;
        match detect_simd_support() {
            #[cfg(target_arch = "aarch64")]
            Some(SimdFeatures::Neon) => {
                profile!("collect particle neighbors");
                // SAFETY: NEON is supported
                unsafe {
                    collect_squared_distances_dense_grid_neon(
                        [nx, ny, nz],
                        cell_start,
                        particle_cells,
                        particle_slots,
                        sorted_positions,
                        particle_positions,
                        search_radius_squared,
                        offsets,
                        squared_distances,
                        filter,
                    )
                };
                return;
            }
            // Every CPU with AVX2 supports POPCNT, it is only checked for completeness
            #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
            Some(SimdFeatures::Avx2Fma) if is_x86_feature_detected!("popcnt") => {
                profile!("collect particle neighbors");
                // SAFETY: AVX2 and POPCNT are supported
                unsafe {
                    collect_squared_distances_dense_grid_avx2(
                        [nx, ny, nz],
                        &cell_start,
                        &particle_cells,
                        &particle_slots,
                        sorted_positions,
                        particle_positions,
                        search_radius_squared,
                        offsets,
                        squared_distances,
                        filter,
                    )
                };
                return;
            }
            _ => {}
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86")))]
    let _ = enable_simd;

    {
        profile!("collect particle neighbors");

        // Original index of each particle in the sorted storage (only needed by this scalar search)
        let mut sorted_indices = vec![0usize; particle_positions.len()];
        for (particle_i, &slot) in particle_slots.iter().enumerate() {
            sorted_indices[slot] = particle_i;
        }

        let FlatNeighborhoodList { offsets, neighbors } = neighborhood_list;

        // The neighbors are written without branching: every candidate is written to the next free
        // slot of the buffer, but the number of neighbors `n` is only incremented if the candidate
        // is actually a neighbor. The buffer is grown in advance to fit all candidates of a particle.
        let mut n = 0;
        // Current size of the buffers
        let mut buffer_len = 0;

        // Appends all particles of the sorted range `[begin, end)` within the search radius
        let collect_range = |neighbors: &mut [usize],
                             squared_distances: &mut [R],
                             n: &mut usize,
                             begin: usize,
                             end: usize,
                             pos_i: &Vector3<R>| {
            let mut count = *n;
            for (&particle_j, pos_j) in sorted_indices[begin..end]
                .iter()
                .zip(sorted_positions[begin..end].iter())
            {
                let dist_sq = (pos_j - pos_i).norm_squared();
                if STORE_INDICES {
                    neighbors[count] = particle_j;
                }
                if STORE_DISTANCES {
                    squared_distances[count] = dist_sq;
                }
                count += (dist_sq < search_radius_squared) as usize;
            }
            *n = count;
        };

        for (particle_i, pos_i) in particle_positions.iter().enumerate() {
            // Store start index of the current particle neighbor list
            offsets[particle_i] = n;

            if !filter(particle_i) {
                continue;
            }

            let [ci, cj, ck] = particle_cells[particle_i];
            let i_range = ci.saturating_sub(1)..=(ci + 1).min(nx - 1);
            let j_range = cj.saturating_sub(1)..=(cj + 1).min(ny - 1);
            let k_lo = ck.saturating_sub(1);
            let k_hi = (ck + 1).min(nz - 1);

            // Make sure that the buffer can hold all candidates of the adjacent cells
            let mut num_candidates = 0;
            for i in i_range.clone() {
                for j in j_range.clone() {
                    num_candidates += cell_start[flat_cell([i, j, k_hi]) + 1]
                        - cell_start[flat_cell([i, j, k_lo])];
                }
            }
            if buffer_len < n + num_candidates {
                buffer_len = (n + num_candidates).max(2 * buffer_len);
                if STORE_INDICES {
                    neighbors.resize(buffer_len, 0);
                }
                if STORE_DISTANCES {
                    squared_distances.resize(buffer_len, R::zero());
                }
            }

            for_each_candidate_range(
                [nx, ny, nz],
                cell_start,
                particle_cells[particle_i],
                particle_slots[particle_i],
                |begin, end| collect_range(neighbors, squared_distances, &mut n, begin, end, pos_i),
            );
        }
        // Store end of the last neighbor list
        if STORE_INDICES {
            neighbors.truncate(n);
        }
        if STORE_DISTANCES {
            squared_distances.truncate(n);
        }
        *offsets.last_mut().unwrap() = n;
    }
}

/// Number of additional entries of the sorted positions of [`collect_neighbors_dense_grid_flat_filtered`]
/// (one full vector of the widest SIMD implementation)
const SORTED_POSITIONS_PADDING: usize = 8;

/// Checks the invariants of the dense cell grid that the unchecked loads and stores of the SIMD searches rely on
///
/// The cell starts have to be non-decreasing and at most the number of particles, so that the ranges of
/// different cells are disjoint ranges of the sorted positions. Then the candidates of a particle fit into
/// a buffer for all candidates and every vector load starts within the sorted positions (which are padded
/// for full vectors). The cells of the particles and their slots in these cells are checked by [`for_each_candidate_range`].
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
fn assert_dense_grid_ranges(
    [nx, ny, nz]: [usize; 3],
    cell_start: &[usize],
    particle_slots: &[usize],
    sorted_positions: &[Vector3<f32>],
    particle_positions: &[Vector3<f32>],
) {
    let num_particles = particle_positions.len();
    assert!(sorted_positions.len() >= num_particles + SORTED_POSITIONS_PADDING);
    assert_eq!(cell_start.len(), nx * ny * nz + 1);
    assert_eq!(particle_slots.len(), num_particles);
    assert!(
        cell_start.windows(2).all(|w| w[0] <= w[1])
            && cell_start.last().is_some_and(|&end| end <= num_particles),
        "cell ranges have to be non-decreasing and within the sorted positions"
    );
}

/// For every 4 bit lane mask: byte shuffle that moves the selected `f32` lanes to the front (in ascending order)
#[cfg(target_arch = "aarch64")]
const COMPRESS_LANES_LUT_NEON: [[u8; 16]; 16] = {
    let mut lut = [[0u8; 16]; 16];
    let mut mask = 0;
    while mask < 16 {
        let mut out = 0;
        let mut lane = 0;
        while lane < 4 {
            if mask & (1 << lane) != 0 {
                let mut b = 0;
                while b < 4 {
                    lut[mask][4 * out + b] = (4 * lane + b) as u8;
                    b += 1;
                }
                out += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    lut
};

/// NEON implementation of [`collect_neighbors_dense_grid_flat_filtered`] that only stores the squared distances
///
/// The neighbors are visited in the same order as in the scalar implementation and the squared distances
/// are computed with the same operations (no fused multiply-add), so the results are identical. Four
/// candidates are tested at once, the squared distances of the neighbors among them are compacted with a
/// table lookup and stored as a full vector at the end of the output (the buffer has space for this).
/// Instead of comparing particle indices, the particle itself is excluded by skipping its slot in its own cell.
///
/// # Safety
/// The CPU has to support NEON (calling this function from code without the `neon` target feature is `unsafe`).
///
/// # Panics
/// Panics if the cell ranges or slots are inconsistent with the sorted positions (see [`assert_dense_grid_ranges`]).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn collect_squared_distances_dense_grid_neon(
    [nx, ny, nz]: [usize; 3],
    cell_start: &[usize],
    particle_cells: &[[usize; 3]],
    particle_slots: &[usize],
    sorted_positions: &[Vector3<f32>],
    particle_positions: &[Vector3<f32>],
    search_radius_squared: f32,
    offsets: &mut [usize],
    squared_distances: &mut Vec<f32>,
    filter: impl Fn(usize) -> bool,
) {
    use core::arch::aarch64::*;

    const LANES: usize = 4;
    const { assert!(SORTED_POSITIONS_PADDING >= LANES) };
    assert_dense_grid_ranges(
        [nx, ny, nz],
        cell_start,
        particle_slots,
        sorted_positions,
        particle_positions,
    );

    let positions_ptr = sorted_positions.as_ptr() as *const f32;
    let radius_sq = vdupq_n_f32(search_radius_squared);
    // SAFETY: The arrays have `LANES` values
    let lane_index = unsafe { vld1q_u32([0u32, 1, 2, 3].as_ptr()) };
    let lane_bit = unsafe { vld1q_u32([1u32, 2, 4, 8].as_ptr()) };

    // Appends the squared distances of all particles in the sorted range `[begin, end)` within the search radius
    let collect_range =
        |out: *mut f32, n: &mut usize, begin: usize, end: usize, pos_i: [float32x4_t; 3]| {
            let mut count = *n;
            let mut s = begin;
            while s < end {
                // SAFETY: `s < end <= particle_positions.len()` (see `assert_dense_grid_ranges`), so the
                // loaded positions are within the padding
                let p = unsafe { vld3q_f32(positions_ptr.add(3 * s)) };
                let dx = vsubq_f32(p.0, pos_i[0]);
                let dy = vsubq_f32(p.1, pos_i[1]);
                let dz = vsubq_f32(p.2, pos_i[2]);
                // Same operations as `norm_squared` of nalgebra: (dx * dx + dy * dy) + dz * dz
                let dist_sq = vaddq_f32(
                    vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dy, dy)),
                    vmulq_f32(dz, dz),
                );
                let in_range = vcltq_u32(lane_index, vdupq_n_u32((end - s).min(LANES) as u32));
                let is_neighbor = vandq_u32(vcltq_f32(dist_sq, radius_sq), in_range);
                let mask = vaddvq_u32(vandq_u32(is_neighbor, lane_bit)) as usize;
                // SAFETY: The table entry has 16 bytes
                let shuffle = unsafe { vld1q_u8(COMPRESS_LANES_LUT_NEON[mask].as_ptr()) };
                let compacted = vqtbl1q_u8(vreinterpretq_u8_f32(dist_sq), shuffle);
                // SAFETY: The buffer has space for all candidates of the particle plus one vector
                unsafe { vst1q_u8(out.add(count) as *mut u8, compacted) };
                count += mask.count_ones() as usize;
                s += LANES;
            }
            *n = count;
        };

    squared_distances.clear();
    let mut n = 0;
    for (particle_i, pos_i) in particle_positions.iter().enumerate() {
        offsets[particle_i] = n;

        if !filter(particle_i) {
            continue;
        }

        // Make sure that the buffer can hold all candidates of the particle plus one vector (the
        // vector stores below write at most one vector past the candidates of a range)
        let mut num_candidates = 0;
        for_each_candidate_range(
            [nx, ny, nz],
            cell_start,
            particle_cells[particle_i],
            particle_slots[particle_i],
            |begin, end| num_candidates += end - begin,
        );
        // SAFETY: The first `n` entries were written for the previous particles
        unsafe { squared_distances.set_len(n) };
        squared_distances.reserve(num_candidates + LANES);
        // The entries are written through this pointer into the spare capacity (no zero-filling)
        let out = squared_distances.as_mut_ptr();

        let pos_i = [
            vdupq_n_f32(pos_i.x),
            vdupq_n_f32(pos_i.y),
            vdupq_n_f32(pos_i.z),
        ];

        for_each_candidate_range(
            [nx, ny, nz],
            cell_start,
            particle_cells[particle_i],
            particle_slots[particle_i],
            |begin, end| collect_range(out, &mut n, begin, end, pos_i),
        );
    }
    // SAFETY: The first `n` entries were written by the vector stores
    unsafe { squared_distances.set_len(n) };
    *offsets.last_mut().unwrap() = n;
}

/// For every 8 bit lane mask: the indices of the selected `f32` lanes in ascending order (one byte per lane)
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
const COMPRESS_LANES_LUT_AVX2: [[u8; 8]; 256] = {
    let mut lut = [[0u8; 8]; 256];
    let mut mask = 0;
    while mask < 256 {
        let mut out = 0;
        let mut lane = 0;
        while lane < 8 {
            if mask & (1 << lane) != 0 {
                lut[mask][out] = lane as u8;
                out += 1;
            }
            lane += 1;
        }
        mask += 1;
    }
    lut
};

/// AVX2 implementation of [`collect_neighbors_dense_grid_flat_filtered`] that only stores the squared distances
///
/// Same approach as [`collect_squared_distances_dense_grid_neon`] with eight candidates at once: the
/// positions are deinterleaved with shuffles, the squared distances are computed with the same operations
/// as in the scalar implementation (no fused multiply-add) and the distances of the neighbors are compacted
/// with a lane permutation from a lookup table, so the results are identical.
///
/// # Safety
/// The CPU has to support AVX2 and POPCNT (calling this function from code without the `avx2` and `popcnt`
/// target features is `unsafe`).
///
/// # Panics
/// Panics if the cell ranges or slots are inconsistent with the sorted positions (see [`assert_dense_grid_ranges`]).
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2,popcnt")]
#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn collect_squared_distances_dense_grid_avx2(
    [nx, ny, nz]: [usize; 3],
    cell_start: &[usize],
    particle_cells: &[[usize; 3]],
    particle_slots: &[usize],
    sorted_positions: &[Vector3<f32>],
    particle_positions: &[Vector3<f32>],
    search_radius_squared: f32,
    offsets: &mut [usize],
    squared_distances: &mut Vec<f32>,
    filter: impl Fn(usize) -> bool,
) {
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;

    const LANES: usize = 8;
    const { assert!(SORTED_POSITIONS_PADDING >= LANES) };
    assert_dense_grid_ranges(
        [nx, ny, nz],
        cell_start,
        particle_slots,
        sorted_positions,
        particle_positions,
    );

    let positions_ptr = sorted_positions.as_ptr() as *const f32;
    let radius_sq = _mm256_set1_ps(search_radius_squared);

    // Appends the squared distances of all particles in the sorted range `[begin, end)` within the search radius
    let collect_range =
        |out: *mut f32, n: &mut usize, begin: usize, end: usize, pos_i: [__m256; 3]| {
            let mut count = *n;
            let mut s = begin;
            while s < end {
                // SAFETY: `s < end <= particle_positions.len()` (see `assert_dense_grid_ranges`), so the
                // loaded positions are within the padding
                let (m03, m14, m25) = unsafe {
                    let p = positions_ptr.add(3 * s);
                    // Points 0-3 in the lower and 4-7 in the upper 128 bit lane:
                    // m03 = [x0 y0 z0 x1], m14 = [y1 z1 x2 y2], m25 = [z2 x3 y3 z3] (per lane)
                    (
                        _mm256_loadu2_m128(p.add(12), p),
                        _mm256_loadu2_m128(p.add(16), p.add(4)),
                        _mm256_loadu2_m128(p.add(20), p.add(8)),
                    )
                };
                let xy = _mm256_shuffle_ps::<0b10_01_11_10>(m14, m25); // [x2 y2 x3 y3]
                let yz = _mm256_shuffle_ps::<0b01_00_10_01>(m03, m14); // [y0 z0 y1 z1]
                let x = _mm256_shuffle_ps::<0b10_00_11_00>(m03, xy); // [x0 x1 x2 x3]
                let y = _mm256_shuffle_ps::<0b11_01_10_00>(yz, xy); // [y0 y1 y2 y3]
                let z = _mm256_shuffle_ps::<0b11_00_11_01>(yz, m25); // [z0 z1 z2 z3]

                let dx = _mm256_sub_ps(x, pos_i[0]);
                let dy = _mm256_sub_ps(y, pos_i[1]);
                let dz = _mm256_sub_ps(z, pos_i[2]);
                // Same operations as `norm_squared` of nalgebra: (dx * dx + dy * dy) + dz * dz
                let dist_sq = _mm256_add_ps(
                    _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy)),
                    _mm256_mul_ps(dz, dz),
                );
                // Bit mask of the lanes in the range (8 lanes give all bits of the `u8`)
                let in_range = ((1u32 << (end - s).min(LANES)) - 1) as u8;
                let mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(dist_sq, radius_sq))
                    as u8
                    & in_range;
                let lut_entry = &COMPRESS_LANES_LUT_AVX2[mask as usize];
                // SAFETY: The table entry has 8 bytes
                let lane_indices = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(lut_entry.as_ptr().cast::<__m128i>())
                });
                let compacted = _mm256_permutevar8x32_ps(dist_sq, lane_indices);
                // SAFETY: The buffer has space for all candidates of the particle plus one vector
                unsafe { _mm256_storeu_ps(out.add(count), compacted) };
                count += mask.count_ones() as usize;
                s += LANES;
            }
            *n = count;
        };

    squared_distances.clear();
    let mut n = 0;
    for (particle_i, pos_i) in particle_positions.iter().enumerate() {
        offsets[particle_i] = n;

        if !filter(particle_i) {
            continue;
        }

        // Make sure that the buffer can hold all candidates of the particle plus one vector (the
        // vector stores below write at most one vector past the candidates of a range)
        let mut num_candidates = 0;
        for_each_candidate_range(
            [nx, ny, nz],
            cell_start,
            particle_cells[particle_i],
            particle_slots[particle_i],
            |begin, end| num_candidates += end - begin,
        );
        // SAFETY: The first `n` entries were written for the previous particles
        unsafe { squared_distances.set_len(n) };
        squared_distances.reserve(num_candidates + LANES);
        // The entries are written through this pointer into the spare capacity (no zero-filling)
        let out = squared_distances.as_mut_ptr();

        let pos_i = [
            _mm256_set1_ps(pos_i.x),
            _mm256_set1_ps(pos_i.y),
            _mm256_set1_ps(pos_i.z),
        ];

        for_each_candidate_range(
            [nx, ny, nz],
            cell_start,
            particle_cells[particle_i],
            particle_slots[particle_i],
            |begin, end| collect_range(out, &mut n, begin, end, pos_i),
        );
    }
    // SAFETY: The first `n` entries were written by the vector stores
    unsafe { squared_distances.set_len(n) };
    *offsets.last_mut().unwrap() = n;
}

/// Performs a neighborhood search (multithreaded implementation)
///
/// Returns the indices of all neighboring particles in the given search radius per particle as a `Vec<Vec<usize>>`.
#[inline(never)]
pub fn neighborhood_search_spatial_hashing_parallel<I: Index, R: Real>(
    domain: &Aabb3d<R>,
    particle_positions: &[Vector3<R>],
    search_radius: R,
    neighborhood_list: &mut Vec<Vec<usize>>,
) {
    profile!("neighborhood_search_spatial_hashing_parallel");

    assert!(
        search_radius > R::zero(),
        "Search radius for neighborhood search has to be positive!"
    );
    assert!(
        domain.is_consistent(),
        "Domain for neighborhood search has to be consistent!"
    );
    assert!(
        !domain.is_degenerate(),
        "Domain for neighborhood search cannot be degenerate!"
    );

    let search_radius_squared = search_radius * search_radius;

    // Create a new grid for neighborhood search
    let grid = UniformGrid::from_aabb(domain, search_radius)
        .expect("Failed to construct grid for neighborhood search!");

    // Map for spatially hashed storage of all particles (map from cell -> enclosed particles)
    let particles_per_cell_map =
        parallel_generate_cell_to_particle_map::<I, R>(&grid, particle_positions).into_read_only();
    let particles_per_cell_vec: Vec<(I, Vec<usize>)> = {
        profile!("cell_map_to_vec");
        particles_per_cell_map
            .iter()
            .map(|(&i, v)| (i, v.clone()))
            .collect::<Vec<_>>()
    };

    // Extract, per cell, the particle lists of all adjacent cells
    let adjacent_cell_particle_vecs = {
        profile!("get_cell_neighborhoods_par");
        particles_per_cell_vec
            .par_iter()
            .map(|(flat_cell_index, _)| {
                let current_cell = grid.try_unflatten_cell_index(*flat_cell_index).unwrap();

                // Collect references to the particle lists of all existing adjacent cells
                let potential_neighbor_particle_vecs: Vec<&Vec<usize>> = grid
                    .cells_adjacent_to_cell(&current_cell)
                    .filter_map(|c| {
                        let flat_cell_index = grid.flatten_cell_index(&c);
                        particles_per_cell_map.get(&flat_cell_index)
                    })
                    .collect();
                potential_neighbor_particle_vecs
            })
            .collect::<Vec<_>>()
    };

    // TODO: Compute the default capacity of neighborhood lists from rest volume of particles
    {
        profile!("init_neighbor_list_storage");
        par_init_neighborhood_list(neighborhood_list, particle_positions.len());
    }

    // We have to share the pointer to the neighborhood list storage between threads to avoid unnecessary copies and expensive merging.
    // SAFETY: In principle this can be done soundly because
    //  1. It is only UB when the pointer is actually dereferenced.
    //  2. When the pointer is incremented to disjoint locations before being dereferenced,
    //     there can only be one mutable reference to each entry in the storage which is not UB.
    // These conditions have to be guaranteed by the code that uses the pointer below.
    let neighborhood_list_mut_ptr = UnsafeSlice::new(neighborhood_list.as_mut_slice());

    {
        profile!("calculate_particle_neighbors_par");
        particles_per_cell_vec.par_iter().enumerate().for_each(
            |(cell_k, (_, cell_k_particles))| {
                // The particle lists of all cells adjacent to the current cell
                let cell_k_adjacent_particle_vecs = &adjacent_cell_particle_vecs[cell_k];

                let mut local_buffer = Vec::with_capacity(50);

                let neighborhood_test =
                    |pos_i: Vector3<R>, particle_j: usize, local_buffer: &mut Vec<usize>| {
                        let pos_j = particle_positions[particle_j];

                        // TODO: We might not be able to guarantee that this is symmetric.
                        //  Therefore, it might be possible that only one side of some neighborhood relationships gets detected.
                        if (pos_j - pos_i).norm_squared() < search_radius_squared {
                            // A neighbor was found
                            //particle_i_neighbors.push(particle_j);
                            local_buffer.push(particle_j);
                        }
                    };

                // Iterate over all particles of the current cell
                for (i, particle_i) in cell_k_particles.iter().copied().enumerate() {
                    let pos_i = particle_positions[particle_i];

                    // Check for neighborhood with particles of all adjacent cells
                    // Transitive neighborhood relationship is not handled explicitly.
                    // Instead, it will be handled when the cell of `particle_j` is processed.
                    cell_k_adjacent_particle_vecs
                        .iter()
                        .copied()
                        .flatten()
                        .copied()
                        .for_each(|particle_j| {
                            neighborhood_test(pos_i, particle_j, &mut local_buffer)
                        });

                    // Check particles of own cell until particle itself
                    cell_k_particles[..i]
                        .iter()
                        .copied()
                        .for_each(|particle_j| {
                            neighborhood_test(pos_i, particle_j, &mut local_buffer)
                        });

                    // Check particles of own cell after particle itself
                    cell_k_particles[i + 1..]
                        .iter()
                        .copied()
                        .for_each(|particle_j| {
                            neighborhood_test(pos_i, particle_j, &mut local_buffer)
                        });

                    if !local_buffer.is_empty() {
                        assert!(particle_i < neighborhood_list_mut_ptr.len());
                        // Get mutable reference to the neighborhood list of `particle_i`
                        // SAFETY: This is sound because
                        //  1. Here, we only write to neighborhood lists of particles in the current cell `cell_k`.
                        //  2. The particles of the current cell `cell_k` are only handled by this closure invocation in sequence.
                        //  3. The spatial hashing guarantees that a particle is stored only once and in a single cell.
                        // => We only dereference and write to strictly disjoint regions in memory
                        let particle_i_neighbors =
                            unsafe { neighborhood_list_mut_ptr.get_mut_unchecked(particle_i) };

                        particle_i_neighbors.extend(local_buffer.iter());
                        local_buffer.clear();
                    }
                }
            },
        );
    }
}

/// Stats of a neighborhood list
#[derive(Clone, Debug)]
pub struct NeighborhoodStats {
    /// A histogram over the count of particle neighbors per particle (e.g. `histogram[0]` -> count of particles without neighbors, `histogram[1]` -> count of particles with one neighbor, etc.)
    pub histogram: Vec<usize>,
    /// Number of particles that have neighbors
    pub particles_with_neighbors: usize,
    /// The size of the largest neighborhood
    pub max_neighbors: usize,
    /// Average number of neighbors per particle (excluding particles without neighbors)
    pub avg_neighbors: f64,
}

/// Computes stats (avg. neighbors, histogram) of the given neighborhood list
pub fn compute_neighborhood_stats(neighborhood_list: &[Vec<usize>]) -> NeighborhoodStats {
    let mut max_neighbors = 0;
    let mut total_neighbors = 0;
    let mut particles_with_neighbors = 0;
    let mut neighbor_histogram: Vec<usize> = vec![0; 1];

    for neighborhood in neighborhood_list.iter() {
        if !neighborhood.is_empty() {
            if neighbor_histogram.len() < neighborhood.len() + 1 {
                neighbor_histogram.resize(neighborhood.len() + 1, 0);
            }
            neighbor_histogram[neighborhood.len()] += 1;

            max_neighbors = max_neighbors.max(neighborhood.len());
            total_neighbors += neighborhood.len();
            particles_with_neighbors += 1;
        } else {
            neighbor_histogram[0] += 1;
        }
    }

    let avg_neighbors = total_neighbors as f64 / particles_with_neighbors as f64;

    /*
    println!(
        "Max neighbors: {}, Avg neighbors: {:.3}, particles with neighbors: {:.3}%",
        max_neighbors,
        avg_neighbors,
        (nonzero_neighborhoods as f64 / particle_positions.len() as f64) * 100.0
    );
    println!("Histogram:");
    for (i, &count) in neighbor_histogram.iter().enumerate() {
        println!("{:2} neighbors: {:10}", i, count);
    }
     */

    NeighborhoodStats {
        histogram: neighbor_histogram,
        particles_with_neighbors,
        max_neighbors,
        avg_neighbors,
    }
}

/// Generates a map for spatially hashed indices of all particles (map from cell -> enclosed particles)
#[inline(never)]
fn sequential_generate_cell_to_particle_map<I: Index, R: Real>(
    grid: &UniformGrid<I, R>,
    particle_positions: &[Vector3<R>],
) -> MapType<I, Vec<usize>> {
    profile!("sequential_generate_cell_to_particle_map");
    let mut particles_per_cell = new_map();

    // Compute average particle density for initial cell capacity
    let cell_dims = grid.cells_per_dim();
    let n_cells = cell_dims[0] * cell_dims[1] * cell_dims[2];
    let avg_density = particle_positions.len() / n_cells.to_usize().unwrap_or(1);

    // Assign all particles to enclosing cells
    for (particle_i, particle) in particle_positions.iter().enumerate() {
        let cell_ijk = grid.enclosing_cell(particle);
        let cell = grid.get_cell(cell_ijk).unwrap();
        let flat_cell_index = grid.flatten_cell_index(&cell);

        particles_per_cell
            .entry(flat_cell_index)
            .or_insert_with(|| Vec::with_capacity(avg_density))
            .push(particle_i);
    }

    particles_per_cell
}

/// Generates a map for spatially hashed indices and positions of all particles (map from cell -> enclosed particles)
#[inline(never)]
fn sequential_generate_cell_to_particle_map_with_positions<I: Index, R: Real>(
    grid: &UniformGrid<I, R>,
    particle_positions: &[Vector3<R>],
) -> MapType<I, (Vec<usize>, Vec<Vector3<R>>)> {
    profile!("sequential_generate_cell_to_particle_map_with_positions");
    let mut particles_per_cell = new_map();

    // Compute average particle density for initial cell capacity
    let cell_dims = grid.cells_per_dim();
    let n_cells = cell_dims[0] * cell_dims[1] * cell_dims[2];
    let avg_density = particle_positions.len() / n_cells.to_usize().unwrap_or(1);

    // Assign all particles to enclosing cells
    for (particle_i, particle) in particle_positions.iter().enumerate() {
        let cell_ijk = grid.enclosing_cell(particle);
        let cell = grid.get_cell(cell_ijk).unwrap();
        let flat_cell_index = grid.flatten_cell_index(&cell);

        let (cell_indices, cell_positions) = particles_per_cell
            .entry(flat_cell_index)
            .or_insert_with(|| {
                (
                    Vec::with_capacity(avg_density),
                    Vec::with_capacity(avg_density),
                )
            });
        cell_indices.push(particle_i);
        cell_positions.push(*particle);
    }

    particles_per_cell
}

#[inline(never)]
fn parallel_generate_cell_to_particle_map<I: Index, R: Real>(
    grid: &UniformGrid<I, R>,
    particle_positions: &[Vector3<R>],
) -> ParallelMapType<I, Vec<usize>> {
    profile!("parallel_generate_cell_to_particle_map");
    let particles_per_cell = ParallelMapType::with_hasher(HashState::default());

    // Assign all particles to enclosing cells
    particle_positions
        .par_iter()
        .enumerate()
        .for_each(|(particle_i, particle)| {
            let cell_ijk = grid.enclosing_cell(particle);
            let cell = grid.get_cell(cell_ijk).unwrap();
            let flat_cell_index = grid.flatten_cell_index(&cell);

            particles_per_cell
                .entry(flat_cell_index)
                .or_insert_with(Vec::new)
                .push(particle_i);
        });

    particles_per_cell
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::TestRng;

    /// Random particles (with some duplicates) for comparisons of the neighborhood search variants
    fn test_particles<R: Real>(n: usize) -> Vec<Vector3<R>> {
        let mut rng = TestRng::new(12345);
        let mut next = || R::from_f64(rng.next_f64()).unwrap();
        let mut particles: Vec<_> = (0..n)
            .map(|_| Vector3::new(next(), next(), next()))
            .collect();
        // Duplicate some particles, they have to be neighbors of each other
        for i in 0..n / 50 {
            particles.push(particles[i * 7]);
        }
        particles
    }

    fn check_squared_distances<R: Real>(simd: bool) {
        let particles = test_particles::<R>(5000);
        let search_radius = R::from_f64(0.1).unwrap();
        let mut domain = Aabb3d::par_from_points(&particles);
        domain.grow_uniformly(search_radius);
        let filter = |i: usize| i % 3 != 1;

        // Neighbor indices only (spatial hashing as reference)
        let mut reference = FlatNeighborhoodList::default();
        neighborhood_search_spatial_hashing_flat_filtered::<i64, R>(
            &domain,
            &particles,
            search_radius,
            &mut reference,
            filter,
        );

        // Neighbor indices only (dense cell grid), identical including the order of the neighbors
        let mut dense_grid = FlatNeighborhoodList::default();
        neighborhood_search_dense_grid_flat_filtered::<i64, R>(
            &domain,
            &particles,
            search_radius,
            &mut dense_grid,
            filter,
        );
        assert_eq!(dense_grid, reference);

        // Indices and squared distances (scalar implementation)
        let mut with_indices = FlatNeighborhoodList::default();
        let mut distances_with_indices = Vec::new();
        neighborhood_search_dense_grid_flat_filtered_with_squared_distances::<i64, R>(
            &domain,
            &particles,
            search_radius,
            &mut with_indices,
            &mut distances_with_indices,
            &mut DenseGridBuffers::default(),
            true,
            simd,
            filter,
        );

        // Squared distances only (SIMD implementation if supported)
        let mut without_indices = FlatNeighborhoodList::default();
        let mut distances_without_indices = Vec::new();
        neighborhood_search_dense_grid_flat_filtered_with_squared_distances::<i64, R>(
            &domain,
            &particles,
            search_radius,
            &mut without_indices,
            &mut distances_without_indices,
            &mut DenseGridBuffers::default(),
            false,
            simd,
            filter,
        );

        assert_eq!(with_indices.offsets, reference.offsets);
        assert_eq!(with_indices.neighbors, reference.neighbors);
        assert_eq!(without_indices.offsets, reference.offsets);
        assert!(without_indices.neighbors.is_empty());
        assert_eq!(distances_with_indices.len(), reference.neighbors.len());

        let mut num_neighbors = 0;
        for i in 0..particles.len() {
            if !filter(i) {
                assert!(reference.neighbors(i).is_empty());
            }
            let range = reference.offsets[i]..reference.offsets[i + 1];
            for (k, &j) in range.zip(reference.neighbors(i)) {
                let (d1, d2) = (distances_with_indices[k], distances_without_indices[k]);
                let expected = (particles[j] - particles[i]).norm_squared();
                // Bitwise comparison
                assert_eq!(
                    d1.to_f64().unwrap().to_bits(),
                    expected.to_f64().unwrap().to_bits()
                );
                assert_eq!(
                    d2.to_f64().unwrap().to_bits(),
                    expected.to_f64().unwrap().to_bits()
                );
                num_neighbors += 1;
            }
        }
        assert!(num_neighbors > 10 * particles.len() / 2);
    }

    #[test]
    fn test_squared_distances_identical_f32() {
        crate::utils::simd_support_for_tests("test_squared_distances_identical_f32");
        check_squared_distances::<f32>(true);
        check_squared_distances::<f32>(false);
    }

    #[test]
    fn test_squared_distances_identical_f64() {
        check_squared_distances::<f64>(true);
    }

    #[test]
    fn test_dense_grid_fallback_identical() {
        let particles = test_particles::<f32>(2000);
        let search_radius = 0.1;
        // A domain with many more cells than particles, the dense cell grid search falls back to spatial hashing
        let mut domain = Aabb3d::par_from_points(&particles);
        domain.grow_uniformly(10.0);
        let filter = |i: usize| i % 3 != 1;

        let mut reference = FlatNeighborhoodList::default();
        neighborhood_search_spatial_hashing_flat_filtered::<i64, f32>(
            &domain,
            &particles,
            search_radius,
            &mut reference,
            filter,
        );
        let mut dense_grid = FlatNeighborhoodList::default();
        neighborhood_search_dense_grid_flat_filtered::<i64, f32>(
            &domain,
            &particles,
            search_radius,
            &mut dense_grid,
            filter,
        );
        assert_eq!(dense_grid, reference);
        assert!(reference.neighbors.len() > particles.len());
    }
}
