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
        filter,
    )
}

/// Particles sorted by the cells of a dense cell grid, the buffers can be reused for repeated searches (e.g. of many subdomains)
///
/// The cells are flattened with z as the fastest varying index, so the cells `k-1, k, k+1` of a column of
/// cells are contiguous in the sorted storage. Only the smallest box of cells that contains all particles is
/// stored, so that the cost for a few particles in a large domain does not depend on the size of the domain.
#[derive(Default)]
pub(crate) struct DenseGridBuffers<R: Real> {
    /// Flat index of the cell of each particle
    particle_cells: Vec<u32>,
    /// Start of the particles of each cell in the sorted storage (and the end of the last cell)
    pub(crate) cell_start: Vec<usize>,
    /// Insertion position of each cell during the sort
    cell_cursor: Vec<usize>,
    /// Particle positions sorted by cell
    pub(crate) sorted_positions: Vec<Vector3<R>>,
    /// Position of each particle in the sorted storage
    pub(crate) particle_slots: Vec<u32>,
}

impl<R: Real> DenseGridBuffers<R> {
    /// Sorts the particles by their enclosing cell using a (stable) counting sort, returns the number of stored cells per dimension
    ///
    /// Returns `None` without sorting if the number of cells is excessive compared to the number of particles or
    /// if the cells or particles cannot be indexed with `u32`.
    ///
    /// # Panics
    /// Panics if a particle is outside of the grid.
    pub(crate) fn sort_particles<I: Index>(
        &mut self,
        grid: &UniformGrid<I, R>,
        particle_positions: &[Vector3<R>],
    ) -> Option<[usize; 3]> {
        grid.cells_per_dim()
            .iter()
            .try_fold(1usize, |acc, n: &I| acc.checked_mul(n.to_usize()?))
            .filter(|&n_cells| n_cells <= 8 * particle_positions.len() + (1 << 16))
            .filter(|&n_cells| n_cells.max(particle_positions.len()) <= u32::MAX as usize)?;

        profile!("sort particles into dense cell grid");
        let grid_cells_per_dim = grid.cells_per_dim().map(|n| n.to_usize().unwrap());
        let (min, cell_size) = (*grid.aabb().min(), grid.cell_size());
        let enclosing_cell = |particle: &Vector3<R>| {
            // Same as `UniformGrid::enclosing_cell`, but the coordinates are not negative inside of the domain, so
            // the conversion rounds down. This avoids `floor`, a function call on x86 without SSE4.1.
            let x = (particle - min) / cell_size;
            [0, 1, 2].map(|d| {
                (x[d] >= R::zero())
                    .then(|| x[d].to_usize())
                    .flatten()
                    .filter(|&i| i < grid_cells_per_dim[d])
                    .expect("particle has to be inside of the neighborhood search domain")
            })
        };

        // Box of the cells with particles. The cell index increases monotonically with the coordinate, so no particle
        // is in a cell before the cell of the minimum coordinates.
        let first_particle = particle_positions.first().copied().unwrap_or(min);
        let (lower, upper) = particle_positions
            .iter()
            .fold((first_particle, first_particle), |(lower, upper), x| {
                (lower.inf(x), upper.sup(x))
            });
        let (first_cell, last_cell) = (enclosing_cell(&lower), enclosing_cell(&upper));
        let cells_per_dim = [0, 1, 2].map(|d| last_cell[d] - first_cell[d] + 1);
        let [nx, ny, nz] = cells_per_dim;
        let n_cells = nx * ny * nz;

        let Self {
            particle_cells,
            cell_start,
            cell_cursor,
            sorted_positions,
            particle_slots,
        } = self;

        particle_cells.clear();
        particle_cells.reserve(particle_positions.len());
        // Number of particles per cell, shifted by one for the exclusive prefix sum
        cell_start.clear();
        cell_start.resize(n_cells + 1, 0);
        for particle in particle_positions {
            let ijk = enclosing_cell(particle);
            let [i, j, k] = [0, 1, 2].map(|d| ijk[d] - first_cell[d]);
            let cell = (i * ny + j) * nz + k;
            cell_start[cell + 1] += 1;
            particle_cells.push(cell as u32);
        }
        for c in 0..n_cells {
            cell_start[c + 1] += cell_start[c];
        }

        cell_cursor.clear();
        cell_cursor.extend_from_slice(&cell_start[..n_cells]);
        // Every entry of the sorted storage is overwritten below
        sorted_positions.resize(particle_positions.len(), Vector3::zeros());
        particle_slots.resize(particle_positions.len(), 0);
        for (particle_i, (particle, &cell)) in particle_positions
            .iter()
            .zip(particle_cells.iter())
            .enumerate()
        {
            let cursor = &mut cell_cursor[cell as usize];
            sorted_positions[*cursor] = *particle;
            particle_slots[particle_i] = *cursor as u32;
            *cursor += 1;
        }

        Some(cells_per_dim)
    }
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
            filter,
        )
    }
}

/// Checks the parameters of a neighborhood search and returns its grid of cells
pub(crate) fn neighborhood_search_grid<I: Index, R: Real>(
    domain: &Aabb3d<R>,
    search_radius: R,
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

    UniformGrid::from_aabb(domain, search_radius)
        .expect("Failed to construct grid for neighborhood search!")
}

/// Checks the parameters of a flat neighborhood search, clears the output and returns the grid of the search
fn init_flat_neighborhood_search<I: Index, R: Real>(
    domain: &Aabb3d<R>,
    particle_positions: &[Vector3<R>],
    search_radius: R,
    neighborhood_list: &mut FlatNeighborhoodList,
    squared_distances: &mut Vec<R>,
) -> UniformGrid<I, R> {
    let grid = neighborhood_search_grid(domain, search_radius);

    neighborhood_list.offsets.clear();
    neighborhood_list
        .offsets
        .resize(particle_positions.len() + 1, 0);
    neighborhood_list.neighbors.clear();
    squared_distances.clear();

    grid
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
    if let Some(cells_per_dim) = buffers.sort_particles(&grid, particle_positions) {
        collect_neighbors_dense_grid_flat_filtered::<R, STORE_INDICES, STORE_DISTANCES>(
            cells_per_dim,
            buffers,
            particle_positions,
            search_radius_squared,
            neighborhood_list,
            squared_distances,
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
    // The cell ranges are only consistent for cells of the grid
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

/// Collects neighbors using particles that were sorted into a dense cell grid
///
/// The resulting neighbor lists are identical (including the order of the neighbors) to the
/// spatial hashing based implementation (see [`for_each_candidate_range`]).
fn collect_neighbors_dense_grid_flat_filtered<
    R: Real,
    const STORE_INDICES: bool,
    const STORE_DISTANCES: bool,
>(
    [nx, ny, nz]: [usize; 3],
    grid: &DenseGridBuffers<R>,
    particle_positions: &[Vector3<R>],
    search_radius_squared: R,
    neighborhood_list: &mut FlatNeighborhoodList,
    squared_distances: &mut Vec<R>,
    filter: impl Fn(usize) -> bool,
) {
    let flat_cell = |ijk: [usize; 3]| (ijk[0] * ny + ijk[1]) * nz + ijk[2];
    let DenseGridBuffers {
        particle_cells,
        cell_start,
        sorted_positions,
        particle_slots,
        ..
    } = grid;

    profile!("collect particle neighbors");

    // Original index of each particle in the sorted storage (not needed by all users of the grid)
    let mut sorted_indices = vec![0usize; particle_positions.len()];
    for (particle_i, &slot) in particle_slots.iter().enumerate() {
        sorted_indices[slot as usize] = particle_i;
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

        let cell = particle_cells[particle_i] as usize;
        let [ci, cj, ck] = [cell / nz / ny, cell / nz % ny, cell % nz];
        let i_range = ci.saturating_sub(1)..=(ci + 1).min(nx - 1);
        let j_range = cj.saturating_sub(1)..=(cj + 1).min(ny - 1);
        let k_lo = ck.saturating_sub(1);
        let k_hi = (ck + 1).min(nz - 1);

        // Make sure that the buffer can hold all candidates of the adjacent cells
        let mut num_candidates = 0;
        for i in i_range.clone() {
            for j in j_range.clone() {
                num_candidates +=
                    cell_start[flat_cell([i, j, k_hi]) + 1] - cell_start[flat_cell([i, j, k_lo])];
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
            [ci, cj, ck],
            particle_slots[particle_i] as usize,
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

    fn check_squared_distances<R: Real>() {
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

        // Indices and squared distances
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
            filter,
        );

        // Squared distances only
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
        check_squared_distances::<f32>();
    }

    #[test]
    fn test_squared_distances_identical_f64() {
        check_squared_distances::<f64>();
    }

    /// The particles have to be sorted into the cells given by [`UniformGrid::enclosing_cell`], relative to the first cell with particles
    #[test]
    fn test_sort_particles_matches_enclosing_cell() {
        let h = 0.1_f32;
        let domain = Aabb3d::new(Vector3::repeat(-0.3), Vector3::new(1.0, 0.9, 1.1));
        let grid = UniformGrid::<i64, f32>::from_aabb(&domain, h).unwrap();
        let mut particles = test_particles::<f32>(2000);
        particles.retain(|p| domain.contains_point(p));
        // Particles on and next to the cell boundaries
        particles.push(*domain.min());
        for i in 1..12 {
            let x = grid.aabb().min().x + i as f32 * h;
            particles.extend([x.next_down(), x, x.next_up()].map(Vector3::repeat));
        }

        // All particles, only those in a small part of the domain, a single one and none
        let is_in_corner = |p: &&Vector3<f32>| p.x > 0.4 && p.y < 0.3 && p.z > 0.2;
        let in_corner = particles.iter().filter(is_in_corner).copied().collect();
        let single = vec![particles[17]];

        let mut buffers = DenseGridBuffers::default();
        for particles in [particles, in_corner, single, vec![]] {
            let cells = particles
                .iter()
                .map(|p| grid.enclosing_cell(p).map(|i| i as usize))
                .collect::<Vec<_>>();
            let first_cell = [0, 1, 2].map(|d| cells.iter().map(|c| c[d]).min().unwrap_or(0));
            let last_cell = [0, 1, 2].map(|d| cells.iter().map(|c| c[d]).max().unwrap_or(0));

            let cells_per_dim = buffers.sort_particles(&grid, &particles).unwrap();
            assert_eq!(
                cells_per_dim,
                [0, 1, 2].map(|d| last_cell[d] - first_cell[d] + 1)
            );
            let [nx, ny, nz] = cells_per_dim;
            assert_eq!(buffers.cell_start.len(), nx * ny * nz + 1);
            assert_eq!(buffers.particle_slots.len(), particles.len());

            let mut slots = vec![false; particles.len()];
            for ((particle, cell), &slot) in
                particles.iter().zip(&cells).zip(&buffers.particle_slots)
            {
                let slot = slot as usize;
                let [i, j, k] = [0, 1, 2].map(|d| cell[d] - first_cell[d]);
                let cell = (i * ny + j) * nz + k;
                assert!((buffers.cell_start[cell]..buffers.cell_start[cell + 1]).contains(&slot));
                assert_eq!(buffers.sorted_positions[slot], *particle);
                assert!(!std::mem::replace(&mut slots[slot], true));
            }
        }
    }

    #[test]
    #[should_panic(expected = "particle has to be inside of the neighborhood search domain")]
    fn test_sort_particles_below_domain() {
        let domain = Aabb3d::new(Vector3::zeros(), Vector3::repeat(1.0));
        let grid = UniformGrid::<i64, f32>::from_aabb(&domain, 0.1).unwrap();
        // Less than one cell below the lower bound (rounding towards zero would give a valid cell)
        let particles = [Vector3::new(0.5, -0.01, 0.5)];
        DenseGridBuffers::default().sort_particles(&grid, &particles);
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
