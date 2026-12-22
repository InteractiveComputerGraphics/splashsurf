//! Internal functions related to the subdomain-based parallel surface reconstruction
//!
//! Note that we do not guarantee API stability of these functions, they are only exposed for
//! testing and benchmarking purposes.
//!
//! # Consistency at subdomain boundaries
//!
//! The subdomains are reconstructed independently and in parallel without any synchronization. Their
//! surface patches can only be stitched together if neighboring subdomains agree exactly on everything
//! on their common boundary. This is ensured by computing all boundary values in both subdomains with
//! bit-identical floating point operations:
//! - Every particle gets its density from the subdomain that owns it (as a non-ghost particle), all other
//!   subdomains use this global value for their ghost particles
//!   (`compute_global_densities_and_neighbors`).
//! - Grid point coordinates are always computed from global grid point indices on the global marching
//!   cubes grid (`local_to_global_point_ijk`) and never from the local subdomain grid.
//! - The level-set values at a grid point are accumulated with the same operations in the same order by
//!   dense and sparse subdomains (see `density_grid_loop_sparse_auto`), with or without SIMD.
//! - Vertices on the boundary are interpolated on the global coordinates of their edge and identified by
//!   the subdomain where their edge lies on the min boundary (`globalize_local_edge`), so that the
//!   stitching can deduplicate them (`stitching`).
//!
//! The tests `test_boundary_vertices_identical_*` and `test_sparse_level_set_identical_to_dense` check
//! these properties.

use anyhow::{Context, anyhow};
use itertools::Itertools;
use log::{info, trace};
use nalgebra::Vector3;
use num_integer::Integer;
use num_traits::{FromPrimitive, NumCast};
use parking_lot::Mutex;
use rayon::prelude::*;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use thread_local::ThreadLocal;

use crate::density_map::{
    SimdDensityBuffers, compute_particle_densities_simd,
    sequential_compute_particle_densities_from_squared_distances_filtered,
};
use crate::kernel::{CubicSplineKernel, SymmetricKernel3d};
use crate::marching_cubes::marching_cubes_lut::marching_cubes_triangulation_iter;
use crate::mesh::{HexMesh3d, TriMesh3d};
use crate::neighborhood_search::{
    DenseGridBuffers, FlatNeighborhoodList,
    neighborhood_search_dense_grid_flat_filtered_with_squared_distances,
    neighborhood_search_spatial_hashing_parallel,
};
use crate::topology::Direction;
use crate::uniform_grid::{
    EdgeIndex, GridConstructionError, PointIndex, UniformCartesianCubeGrid3d,
};
use crate::utils::{
    self, UnsafeSlice, reserve_total, try_cast_mut, try_cast_ref, try_cast_slice,
    try_cast_slice_mut,
};
use crate::{
    Aabb3d, MapType, Parameters, RealConvert, SpatialDecomposition, SurfaceReconstruction, kernel,
    new_map, new_parallel_map, profile,
};
use crate::{Index, Real};

// TODO: Implement single-threaded processing

type GlobalIndex = i64;

/// Factor to enlarge the ghost particle margin and the squared compact support radius of the level-set
/// evaluation (i.e. by about 0.5% of the radius), so that no particles or grid points exactly on the
/// boundary of the kernel support are missed
const SUPPORT_MARGIN_FACTOR: f64 = 1.01;
/// Subdomains with at most `1 / SPARSE_LIMIT_DIVISOR` (i.e. 5%) of the particles of the largest subdomain are
/// processed as sparse subdomains
const SPARSE_LIMIT_DIVISOR: usize = 20;
/// Subdomains with at most this number of particles are always processed as sparse subdomains
const SPARSE_LIMIT_MIN_PARTICLES: usize = 100;

pub(crate) struct ParametersSubdomainGrid<I: Index, R: Real> {
    /// SPH particle radius (in simulation units)
    #[allow(unused)]
    pub particle_radius: R,
    /// Rest mass of each particle
    pub particle_rest_mass: R,
    /// SPH kernel compact support radius (in simulation units)
    pub compact_support_radius: R,
    /// Density value for the iso-surface
    pub surface_threshold: R,
    /// MC cube size (in simulation units)
    pub cube_size: R,
    /// Size of a subdomain in multiples of MC cubes
    pub subdomain_cubes: I,
    /// Margin for ghost particles around each subdomain
    pub ghost_particle_margin: R,
    /// Implicit global MC background grid (required to compute consistent float coordinates at domain boundaries)
    pub global_marching_cubes_grid: UniformCartesianCubeGrid3d<GlobalIndex, R>,
    /// Implicit subdomain grid
    pub subdomain_grid: UniformCartesianCubeGrid3d<I, R>,
    /// Chunk size for chunked parallel processing
    pub chunk_size: usize,
    /// Whether to return the global particle neighborhood list instead of only using per-domain lists internally
    pub global_neighborhood_list: bool,
    /// Whether to compute per particle weighted neighbor counts during the density computation
    pub weighted_neighbor_counts: bool,
}

impl<I: Index, R: Real> ParametersSubdomainGrid<I, R> {
    pub(crate) fn global_marching_cubes_grid(
        &self,
    ) -> Result<UniformCartesianCubeGrid3d<I, R>, GridConstructionError<I, R>> {
        let n_cells = self.global_marching_cubes_grid.cells_per_dim();
        UniformCartesianCubeGrid3d::new(
            self.global_marching_cubes_grid.aabb().min(),
            &[
                I::from(n_cells[0]).ok_or(GridConstructionError::IndexTypeTooSmallCellsPerDim)?,
                I::from(n_cells[1]).ok_or(GridConstructionError::IndexTypeTooSmallCellsPerDim)?,
                I::from(n_cells[2]).ok_or(GridConstructionError::IndexTypeTooSmallCellsPerDim)?,
            ],
            self.global_marching_cubes_grid.cell_size(),
        )
    }
}

/// Result of the subdomain decomposition procedure
pub(crate) struct Subdomains<I: Index> {
    // Flat subdomain coordinate indices (sorted)
    flat_subdomain_indices: Vec<I>,
    // Particles of each subdomain (including ghost particles)
    per_subdomain_particles: FlatLists,
}

/// Lists of indices stored in one array
///
/// Avoids an allocation per list: thousands of medium-sized allocations are slow to free with the default heap
/// of Windows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct FlatLists {
    /// Start of each list in `data` and the end of the last list
    offsets: Vec<usize>,
    data: Vec<usize>,
}

impl FlatLists {
    /// Builds the flat representation of the given lists
    fn from_lists(lists: &[Vec<usize>]) -> Self {
        let mut offsets = Vec::with_capacity(lists.len() + 1);
        offsets.push(0);
        let mut data = Vec::with_capacity(lists.iter().map(Vec::len).sum());
        for list in lists {
            data.extend_from_slice(list);
            offsets.push(data.len());
        }
        Self { offsets, data }
    }

    /// Number of lists
    pub(crate) fn len(&self) -> usize {
        self.offsets.len().saturating_sub(1)
    }

    /// Iterator over all lists
    pub(crate) fn iter(&self) -> impl Iterator<Item = &[usize]> {
        (0..self.len()).map(|i| &self[i])
    }

    /// Parallel iterator over all lists
    pub(crate) fn par_iter(&self) -> impl IndexedParallelIterator<Item = &[usize]> {
        (0..self.len()).into_par_iter().map(|i| &self[i])
    }
}

impl std::ops::Index<usize> for FlatLists {
    type Output = [usize];

    fn index(&self, i: usize) -> &[usize] {
        &self.data[self.offsets[i]..self.offsets[i + 1]]
    }
}

impl<I: Index> Subdomains<I> {
    /// Returns the positions of the subdomains in the order they should be processed in parallel
    ///
    /// The order is pseudo-random (by a hash of the flat subdomain index) but deterministic. Neighboring subdomains
    /// often have similar numbers of particles, so in sorted order, the subdomains with the most work are often
    /// processed at the end, leaving the other threads idle. Processing the subdomains with the most particles
    /// first was slower as well (probably as all threads then compete for memory bandwidth at the same time).
    fn processing_order(&self) -> Vec<usize> {
        let mut order = (0..self.flat_subdomain_indices.len()).collect::<Vec<_>>();
        order.sort_unstable_by_key(|&i| {
            let flat_index = self.flat_subdomain_indices[i].to_u64().unwrap_or(0);
            (
                flat_index.wrapping_mul(0x9E3779B97F4A7C15).rotate_left(32),
                i,
            )
        });
        order
    }
}

pub(crate) fn initialize_parameters<I: Index, R: Real>(
    parameters: &Parameters<R>,
    _particles: &[Vector3<R>],
    output_surface: &SurfaceReconstruction<I, R>,
) -> Result<ParametersSubdomainGrid<I, R>, anyhow::Error> {
    let chunk_size = 500;

    let SpatialDecomposition::UniformGrid(grid_parameters) = &parameters.spatial_decomposition
    else {
        return Err(anyhow!(
            "spatial decomposition parameters for uniform grid are missing"
        ));
    };

    // A subdomain will be a cube consisting of this number of MC cubes along each coordinate axis
    let subdomain_cubes_in = grid_parameters.subdomain_num_cubes_per_dim;
    let subdomain_cubes = I::from_u32(subdomain_cubes_in)
        .expect("number of subdomain cubes has to fit in index type");
    let subdomain_cubes_global = GlobalIndex::from_u32(subdomain_cubes_in)
        .expect("number of subdomain cubes has to fit in global index type");

    // Physical particle properties
    let particle_radius = parameters.particle_radius;
    let particle_rest_density = parameters.rest_density;
    let compact_support_radius = parameters.compact_support_radius;
    let cube_size = parameters.cube_size;
    let surface_threshold = parameters.iso_surface_threshold;

    let particle_rest_volume = kernel::Volume::cube_particle(particle_radius);
    let particle_rest_mass = particle_rest_volume * particle_rest_density;

    let ghost_particle_margin =
        (compact_support_radius / cube_size).ceil() * cube_size * SUPPORT_MARGIN_FACTOR.convert();

    // Compute information of ghost margin volume for debugging
    {
        let ghost_margin_cubes = I::from((ghost_particle_margin / cube_size).ceil())
            .expect("ghost margin cube count has to fit in index type");

        let vol_subdomain = subdomain_cubes
            .checked_cubed()
            .expect("number of cubes per subdomain has to be representable in index type");
        let vol_margin = (ghost_margin_cubes * I::two() + subdomain_cubes)
            .checked_cubed()
            .expect(
                "number of cubes per subdomain with margin has to be representable in index type",
            )
            - vol_subdomain;

        info!(
            "The ghost margin volume per subdomain is {:.2}% of the subdomain volume",
            (vol_margin.to_real().unwrap_or(R::one())
                / vol_subdomain.to_real().unwrap_or(R::one()))
                * 100.0.convert()
        );
        info!(
            "The ghost margin per subdomain is {:.2} MC cells or {:.2} subdomains wide",
            ghost_particle_margin / cube_size,
            ghost_particle_margin / (cube_size * subdomain_cubes.to_real_unchecked())
        );
    }

    // AABB of the particles
    let aabb = output_surface.grid.aabb();

    let global_mc_grid = UniformCartesianCubeGrid3d::<GlobalIndex, R>::new(
        aabb.min(),
        &output_surface
            .grid
            .cells_per_dim()
            .map(|c| <GlobalIndex as NumCast>::from(c).unwrap()),
        cube_size,
    )
    .context("construct initial global marching cubes cell grid")?;
    trace!("Initial global MC Grid: {:?}", global_mc_grid);

    // MC cubes along each coordinate axis of the entire global MC background grid
    let cells_per_dim = global_mc_grid.cells_per_dim();
    // Compute the number of subdomains along each coordinate axis
    let num_subdomains = [
        int_ceil_div(cells_per_dim[0], subdomain_cubes_global),
        int_ceil_div(cells_per_dim[1], subdomain_cubes_global),
        int_ceil_div(cells_per_dim[2], subdomain_cubes_global),
    ];

    let num_global_mc_cells = (|| -> Option<_> {
        Some([
            num_subdomains[0].checked_mul(subdomain_cubes_global)?,
            num_subdomains[1].checked_mul(subdomain_cubes_global)?,
            num_subdomains[2].checked_mul(subdomain_cubes_global)?,
        ])
    })()
    .context("compute global number of marching cubes cells per dimension")?;

    let global_mc_grid = UniformCartesianCubeGrid3d::<GlobalIndex, R>::new(
        global_mc_grid.aabb().min(),
        &num_global_mc_cells,
        cube_size,
    )
    .context("construct final global marching cubes cell grid")?;
    trace!("Global MC Grid: {:?}", global_mc_grid);
    // Report a grid that is too large for the SIMD level-set evaluation here instead of panicking in it
    crate::limits::check_simd_level_set_grid(&global_mc_grid, parameters.enable_simd)
        .context("the domain of the reconstruction is too large (are there particles far away from the fluid that should be filtered with a particle AABB?)")?;

    // Convert number of subdomains back to local index type
    let num_subdomains = (|| -> Option<_> {
        Some([
            I::from(num_subdomains[0])?,
            I::from(num_subdomains[1])?,
            I::from(num_subdomains[2])?,
        ])
    })()
    .context("convert number of subdomains per dimension to local index type")?;

    // Compute total number of subdomains
    let subdomain_count: I = (|| -> Option<_> {
        num_subdomains[0].checked_mul(&num_subdomains[1].checked_mul(&num_subdomains[2])?)
    })()
    .context("compute total number of subdomains")?;
    // Edge length of a subdomain in absolute units
    let subdomain_size = cube_size * subdomain_cubes.to_real_unchecked();
    // Background grid of the subdomains
    let subdomain_grid = UniformCartesianCubeGrid3d::<I, R>::new(
        global_mc_grid.aabb().min(),
        &num_subdomains,
        subdomain_size,
    )?;

    {
        let nc = subdomain_cubes;
        let [nx, ny, nz] = subdomain_grid.cells_per_dim();
        let [mc_x, mc_y, mc_z] = global_mc_grid.cells_per_dim();
        info!("Number of subdomains: {subdomain_count} ({nx}x{ny}x{nz})");
        info!(
            "Number of MC cells per subdomain: {} ({nc}x{nc}x{nc})",
            nc.cubed()
        );
        info!(
            "Number of MC cells globally: {} ({mc_x}x{mc_y}x{mc_z})",
            mc_x * mc_y * mc_z
        );
        trace!("Subdomain grid: {:?}", subdomain_grid);
    }

    Ok(ParametersSubdomainGrid {
        particle_radius,
        particle_rest_mass,
        compact_support_radius,
        surface_threshold,
        cube_size,
        subdomain_cubes,
        ghost_particle_margin,
        global_marching_cubes_grid: global_mc_grid,
        subdomain_grid,
        chunk_size,
        global_neighborhood_list: parameters.global_neighborhood_list,
        weighted_neighbor_counts: parameters.weighted_neighbor_counts,
    })
}

#[allow(unused)]
pub(crate) fn extract_narrow_band<I: Index, R: Real>(
    parameters: &ParametersSubdomainGrid<I, R>,
    particles: &[Vector3<R>],
) -> Vec<Vector3<R>> {
    profile!("Filter narrow band");

    let compact_support_radius = parameters.compact_support_radius;
    let ghost_particle_margin = (compact_support_radius / parameters.cube_size).ceil()
        * parameters.cube_size
        * SUPPORT_MARGIN_FACTOR.convert();

    // AABB of the particles
    let aabb = {
        let mut aabb = Aabb3d::<R>::par_from_points(particles);
        // Add some safety margin, this should be large enough such that all mesh vertices are guaranteed to be inside of it
        aabb.grow_uniformly(ghost_particle_margin);
        info!("Enlarged AABB: {:?}", aabb);
        aabb
    };

    let neighbor_lists = {
        profile!("Global neighborhood search");
        let mut neighbors = Vec::new();
        neighborhood_search_spatial_hashing_parallel::<GlobalIndex, _>(
            &aabb,
            particles,
            compact_support_radius,
            &mut neighbors,
        );
        neighbors
    };

    let narrow_band = {
        profile!("Identify narrow band");
        let surface_particle_neighbors = 30;
        let surface_particles = neighbor_lists
            .iter()
            .enumerate()
            .filter_map(|(i, nl)| (nl.len() < surface_particle_neighbors).then_some(i))
            .collect::<Vec<_>>();

        info!("");
        info!(
            "Number of pure \"surface particles\": {}",
            surface_particles.len()
        );

        let mut first_ring = surface_particles
            .iter()
            .copied()
            .flat_map(|i| neighbor_lists[i].iter().copied())
            .collect::<Vec<_>>();
        info!("First ring before dedup: {}", first_ring.len());
        {
            profile!("Dedup first ring");
            first_ring.sort_unstable();
            first_ring.dedup();
        }
        info!("First ring after dedup: {}", first_ring.len());

        let mut second_ring = first_ring
            .iter()
            .copied()
            .flat_map(|i| neighbor_lists[i].iter().copied())
            .collect::<Vec<_>>();
        info!("Second ring before dedup: {}", second_ring.len());
        {
            profile!("Dedup second ring");
            second_ring.sort_unstable();
            second_ring.dedup();
        }
        info!("Second ring after dedup: {}", second_ring.len());

        let mut narrow_band = surface_particles;
        narrow_band.append(&mut first_ring);
        narrow_band.append(&mut second_ring);
        info!("All before dedup: {}", narrow_band.len());
        {
            profile!("Dedup entire narrow band");
            narrow_band.sort_unstable();
            narrow_band.dedup();
        }
        info!(
            "All after dedup: {} ({:.3}%), interior particles: {}",
            narrow_band.len(),
            (narrow_band.len() as f64 / particles.len() as f64) * 100.0,
            particles.len() - narrow_band.len()
        );
        narrow_band
    };

    {
        profile!("Collect narrow band positions");

        narrow_band
            .into_iter()
            .map(|i| particles[i])
            .collect::<Vec<_>>()
    }
}

/// Upper limit for the number of entries of the dense per chunk subdomain counters of [`decomposition_dense`]
const MAX_DENSE_DECOMPOSITION_COUNTERS: usize = 1 << 26;

/// Performs the classification of the particles into subdomains (including ghost particles)
///
/// The subdomains are sorted by their flat index and the particles of each subdomain are sorted by
/// their index, independent of the number of threads.
pub(crate) fn decomposition<
    I: Index,
    R: Real,
    C: subdomain_classification::ParticleToSubdomainClassifier<I, R>,
>(
    parameters: &ParametersSubdomainGrid<I, R>,
    particles: &[Vector3<R>],
) -> Result<Subdomains<I>, anyhow::Error> {
    profile!("decomposition");
    info!("Starting classification of particles into subdomains.");

    let num_subdomains = parameters
        .subdomain_grid
        .cells_per_dim()
        .iter()
        .try_fold(1_usize, |acc, n| acc.checked_mul(n.to_usize()?));
    let num_chunks = utils::par_num_chunks(particles.len(), 2);

    match num_subdomains {
        Some(num_subdomains)
            if num_subdomains
                .checked_mul(num_chunks)
                .is_some_and(|n| n <= MAX_DENSE_DECOMPOSITION_COUNTERS)
                && particles.len() < u32::MAX as usize =>
        {
            Ok(decomposition_dense::<I, R, C>(
                parameters,
                particles,
                num_subdomains,
                num_chunks,
            ))
        }
        _ => Ok(decomposition_sparse::<I, R, C>(parameters, particles)),
    }
}

/// Classification of the particles into subdomains with dense counters per subdomain
///
/// The particles are split into chunks. First, each chunk counts its particles per subdomain, then
/// the counts are turned into the offsets of each chunk in the particle lists of the subdomains and
/// the particle indices are written to their final positions. No locks and no sorting are required,
/// as the chunks are processed in order of the particle indices.
fn decomposition_dense<
    I: Index,
    R: Real,
    C: subdomain_classification::ParticleToSubdomainClassifier<I, R>,
>(
    parameters: &ParametersSubdomainGrid<I, R>,
    particles: &[Vector3<R>],
    num_subdomains: usize,
    num_chunks: usize,
) -> Subdomains<I> {
    let chunk_size = particles.len().div_ceil(num_chunks).max(1);
    let flat_index = |subdomain: I| {
        subdomain
            .to_usize()
            .expect("flat subdomain index has to fit into usize")
    };

    /// Range of the particle list of a subdomain that is written by a chunk
    struct WriteRange {
        /// Flat index of the subdomain
        subdomain: usize,
        /// Next write offset of the chunk in the particle list of the subdomain
        next: u32,
        /// End (exclusive) of the write range of the chunk
        end: u32,
    }

    /// Subdomains of the particles of a chunk
    struct ChunkSubdomains {
        /// Number of particles per subdomain, later the position of the write range of each subdomain
        counters: Vec<u32>,
        /// Write ranges of the subdomains with particles of this chunk (sorted by subdomain)
        ranges: Vec<WriteRange>,
    }

    // Count the particles of each chunk per subdomain
    let mut chunks: Vec<ChunkSubdomains> = {
        profile!("classifying particles");
        particles
            .par_chunks(chunk_size)
            .map(|particle_chunk| {
                let mut counters = vec![0_u32; num_subdomains];
                let mut ranges = Vec::new();
                let mut classifier = C::new();
                for particle in particle_chunk {
                    classifier.classify_particle(
                        particle,
                        &parameters.subdomain_grid,
                        parameters.ghost_particle_margin,
                    );
                    for i in 0..classifier.len() {
                        let subdomain = flat_index(classifier.get(i));
                        if counters[subdomain] == 0 {
                            ranges.push(WriteRange {
                                subdomain,
                                next: 0,
                                end: 0,
                            });
                        }
                        counters[subdomain] += 1;
                    }
                }
                ranges.sort_unstable_by_key(|range| range.subdomain);
                ChunkSubdomains { counters, ranges }
            })
            .collect()
    };

    // All non-empty subdomains (sorted) and their position in this list
    let (flat_subdomain_indices, subdomain_positions, mut per_subdomain_particles) = {
        profile!("initializing flat subdomain data and index mapping");

        let mut non_empty = chunks
            .iter()
            .flat_map(|chunk| chunk.ranges.iter().map(|range| range.subdomain))
            .collect::<Vec<_>>();
        non_empty.sort_unstable();
        non_empty.dedup();

        let mut subdomain_positions = vec![u32::MAX; num_subdomains];
        for (position, &subdomain) in non_empty.iter().enumerate() {
            subdomain_positions[subdomain] = position as u32;
        }

        // Write ranges of the chunks in the particle lists of the subdomains (in chunk order)
        let mut subdomain_counts = vec![0_u32; non_empty.len()];
        for chunk in chunks.iter_mut() {
            for (position, range) in chunk.ranges.iter_mut().enumerate() {
                let count = chunk.counters[range.subdomain];
                let total = &mut subdomain_counts[subdomain_positions[range.subdomain] as usize];
                range.next = *total;
                range.end = *total + count;
                *total = range.end;
                // From now on, the counter of a subdomain is the position of its write range
                chunk.counters[range.subdomain] = position as u32;
            }
        }

        let flat_subdomain_indices = non_empty
            .iter()
            .map(|&subdomain| I::from_usize(subdomain).expect("subdomain index has to fit into I"))
            .collect::<Vec<_>>();
        // All particle lists are stored in one array
        let mut offsets = Vec::with_capacity(subdomain_counts.len() + 1);
        offsets.push(0);
        for &count in subdomain_counts.iter() {
            offsets.push(offsets.last().unwrap() + count as usize);
        }
        let per_subdomain_particles = FlatLists {
            data: Vec::with_capacity(*offsets.last().unwrap()),
            offsets,
        };
        (
            flat_subdomain_indices,
            subdomain_positions,
            per_subdomain_particles,
        )
    };

    {
        profile!("copying particles to subdomains");

        let offsets = &per_subdomain_particles.offsets;
        let total = *offsets.last().unwrap();
        let output =
            UnsafeSlice::new(&mut per_subdomain_particles.data.spare_capacity_mut()[..total]);

        particles
            .par_chunks(chunk_size)
            .zip(chunks.par_iter_mut())
            .enumerate()
            .for_each(|(chunk_idx, (particle_chunk, chunk))| {
                let ChunkSubdomains {
                    counters: range_positions,
                    ranges,
                } = chunk;
                let mut classifier = C::new();
                for (i, particle) in particle_chunk.iter().enumerate() {
                    let particle_idx = chunk_idx * chunk_size + i;
                    classifier.classify_particle(
                        particle,
                        &parameters.subdomain_grid,
                        parameters.ghost_particle_margin,
                    );
                    for i in 0..classifier.len() {
                        let subdomain = flat_index(classifier.get(i));
                        let range = &mut ranges[range_positions[subdomain] as usize];
                        // The particle has to be classified like in the counting pass above
                        assert!(
                            range.subdomain == subdomain && range.next < range.end,
                            "classification of particles is not deterministic"
                        );
                        let position = subdomain_positions[subdomain] as usize;
                        let list_start = offsets[position];
                        assert!(list_start + range.end as usize <= offsets[position + 1]);
                        // SAFETY: The offset is in the write range of this chunk (checked above), which is
                        // in bounds and disjoint to the write ranges of all other chunks (consecutive
                        // ranges of the particle list of the subdomain, the lists of the subdomains are
                        // consecutive ranges of the output)
                        unsafe { output.get_mut_unchecked(list_start + range.next as usize) }
                            .write(particle_idx);
                        range.next += 1;
                    }
                }
                // Every chunk has to fill its write ranges completely, so that each element is written
                // exactly once
                assert!(
                    ranges.iter().all(|range| range.next == range.end),
                    "classification of particles is not deterministic"
                );
            });
    }

    // SAFETY: The ranges of all chunks cover the counted particles of each subdomain and were completely written (checked above)
    unsafe {
        let total = *per_subdomain_particles.offsets.last().unwrap();
        per_subdomain_particles.data.set_len(total)
    };

    Subdomains {
        flat_subdomain_indices,
        per_subdomain_particles,
    }
}

/// Classification of the particles into subdomains with hash maps (for subdomain grids with too many subdomains for dense counters)
fn decomposition_sparse<
    I: Index,
    R: Real,
    C: subdomain_classification::ParticleToSubdomainClassifier<I, R>,
>(
    parameters: &ParametersSubdomainGrid<I, R>,
    particles: &[Vector3<R>],
) -> Subdomains<I> {
    // Count the number of particles and ghost particles per subdomain (with thread local counters)
    let per_subdomain_counter_tls = ThreadLocal::<RefCell<MapType<I, usize>>>::new();
    {
        profile!("classifying particles");

        particles
            .par_chunks(parameters.chunk_size)
            .for_each(|particle_chunk| {
                let mut per_subdomain_counter = per_subdomain_counter_tls
                    .get_or(|| RefCell::new(new_map()))
                    .borrow_mut();
                let mut classifier = C::new();

                for particle in particle_chunk.iter() {
                    classifier.classify_particle(
                        particle,
                        &parameters.subdomain_grid,
                        parameters.ghost_particle_margin,
                    );
                    for i in 0..classifier.len() {
                        let flat_subdomain_idx = classifier.get(i);
                        *per_subdomain_counter.entry(flat_subdomain_idx).or_insert(0) += 1;
                    }
                }
            });
    }

    // Merge all thread local subdomain particle counters
    let global_per_subdomain_counter = new_parallel_map();
    {
        profile!("merging TL per cell particle counters");

        let per_subdomain_counter_tls = per_subdomain_counter_tls
            .into_iter()
            .map(RefCell::into_inner)
            .collect::<Vec<_>>();

        per_subdomain_counter_tls
            .into_par_iter()
            .for_each(|per_cell_counter| {
                for (flat_cell_index, count) in per_cell_counter {
                    *global_per_subdomain_counter
                        .entry(flat_cell_index)
                        .or_insert(0) += count;
                }
            });
    }

    // Mapping from flat subdomain coordinate index to offset into contiguous subdomain storage
    let mut subdomain_compressed_indices = new_map();
    // Inverse mapping (offset to flat subdomain coordinate)
    let mut flat_subdomain_indices = vec![I::zero(); global_per_subdomain_counter.len()];

    let per_subdomain_particle_count: Vec<usize> = {
        profile!("initializing flat subdomain data and index mapping");

        // Sort the subdomains by their flat index for a deterministic order
        let mut sorted_counter = global_per_subdomain_counter.into_iter().collect::<Vec<_>>();
        sorted_counter.sort_unstable_by_key(|&(flat_cell_index, _)| flat_cell_index);
        sorted_counter
            .into_iter()
            .enumerate()
            .map(|(i, (flat_cell_index, particle_count))| {
                subdomain_compressed_indices.insert(flat_cell_index, i);
                flat_subdomain_indices[i] = flat_cell_index;
                particle_count
            })
            .collect()
    };

    let mut per_subdomain_particles = Vec::with_capacity(per_subdomain_particle_count.len());
    per_subdomain_particles.resize_with(per_subdomain_particle_count.len(), || {
        Mutex::new(Vec::new())
    });

    {
        profile!("copying particles to subdomains");

        particles
            .par_chunks(parameters.chunk_size)
            .enumerate()
            .for_each(|(chunk_idx, particle_chunk)| {
                let chunk_offset = chunk_idx * parameters.chunk_size;
                let mut classifier = C::new();
                for (particle_idx, particle) in particle_chunk.iter().enumerate() {
                    let particle_idx = chunk_offset + particle_idx;
                    classifier.classify_particle(
                        particle,
                        &parameters.subdomain_grid,
                        parameters.ghost_particle_margin,
                    );
                    for i in 0..classifier.len() {
                        let flat_subdomain_idx = classifier.get(i);

                        let compressed_subdomain_idx =
                            subdomain_compressed_indices[&flat_subdomain_idx];

                        // Lock the subdomain for writing
                        let mut subdomain_particles =
                            per_subdomain_particles[compressed_subdomain_idx].lock();
                        // Reserve full size of subdomain if it's still empty
                        if subdomain_particles.is_empty() {
                            let particle_count =
                                per_subdomain_particle_count[compressed_subdomain_idx];
                            subdomain_particles.reserve(particle_count);
                        }
                        // Add the particle to the subdomain
                        subdomain_particles.push(particle_idx);
                    }
                }
            });
    }

    // Remove mutexes
    let mut per_subdomain_particles = per_subdomain_particles
        .into_iter()
        .map(Mutex::into_inner)
        .collect::<Vec<_>>();

    // Sort subdomain particle sets by index so that overlapping particle regions of subdomains
    // will be in the same order
    {
        profile!("sort subdomain particles");
        per_subdomain_particles
            .par_iter_mut()
            .for_each(|particles| {
                //use rand::prelude::SliceRandom;
                //let mut rng = rand::thread_rng();
                //particles.shuffle(&mut rng)
                particles.sort_unstable();
            });
    }

    Subdomains {
        flat_subdomain_indices,
        per_subdomain_particles: FlatLists::from_lists(&per_subdomain_particles),
    }
}

/// Per particle results of [`compute_global_densities_and_neighbors`]
pub(crate) struct GlobalDensitiesAndNeighbors<R: Real> {
    /// Density of every particle
    pub densities: Vec<R>,
    /// Weighted neighbor count of every particle (only if `weighted_neighbor_counts` is enabled)
    pub weighted_neighbor_counts: Option<Vec<R>>,
    /// Neighborhood list of every particle (only if `global_neighborhood_list` is enabled)
    pub neighbors: Option<Vec<Vec<usize>>>,
}

pub(crate) fn compute_global_densities_and_neighbors<I: Index, R: Real>(
    parameters: &ParametersSubdomainGrid<I, R>,
    global_particles: &[Vector3<R>],
    subdomains: &Subdomains<I>,
    enable_simd: bool,
) -> GlobalDensitiesAndNeighbors<R> {
    profile!(parent, "compute_global_density_vector");
    info!("Starting computation of global density vector.");

    let compute_weighted_neighbor_counts = parameters.weighted_neighbor_counts;
    let global_particle_densities = ConcurrentReals::<R>::zeroed(global_particles.len());
    let global_weighted_neighbor_counts =
        ConcurrentReals::<R>::zeroed(if compute_weighted_neighbor_counts {
            global_particles.len()
        } else {
            0
        });
    // Only allocated if requested (one empty `Vec` per particle is already 24 bytes per particle)
    let global_neighbors = Mutex::new(if parameters.global_neighborhood_list {
        vec![Vec::new(); global_particles.len()]
    } else {
        Vec::new()
    });

    /// Thread local buffers for the density computation of a subdomain
    #[derive(Default)]
    struct DensityWorkspace<R: Real> {
        /// Particle positions of this subdomain
        subdomain_particles: Vec<Vector3<R>>,
        /// Per particle neighborhood lists
        neighborhood_lists: FlatNeighborhoodList,
        /// Squared distances of the neighbors (in the same order as the neighborhood lists)
        squared_distances: Vec<R>,
        /// Per particle density values of this subdomain
        particle_densities: Vec<R>,
        /// Per particle weighted neighbor counts of this subdomain
        weighted_neighbor_counts: Vec<R>,
        /// Per particle flag whether the particle is in the interior of this subdomain (non-ghost particle)
        is_inside: Vec<bool>,
        /// Buffers of the neighborhood search
        neighborhood_search_buffers: DenseGridBuffers<R>,
        /// Buffers of the SIMD density computation
        simd_density_buffers: SimdDensityBuffers,
    }

    let workspace_tls = ThreadLocal::<RefCell<DensityWorkspace<R>>>::new();

    subdomains
        .processing_order()
        .into_par_iter()
        .map(|i| {
            (
                subdomains.flat_subdomain_indices[i],
                &subdomains.per_subdomain_particles[i],
            )
        })
        .for_each(|(flat_subdomain_idx, subdomain_particle_indices)| {
            profile!("subdomain density computation", parent = parent);

            // Obtain thread local workspace and clear it
            let mut workspace = workspace_tls.get_or_default().borrow_mut();

            let DensityWorkspace {
                subdomain_particles,
                neighborhood_lists,
                squared_distances,
                particle_densities,
                weighted_neighbor_counts,
                is_inside,
                neighborhood_search_buffers,
                simd_density_buffers,
            } = &mut *workspace;

            let flat_subdomain_idx: I = flat_subdomain_idx;
            let subdomain_particle_indices: &[usize] = subdomain_particle_indices;

            // Collect all particle positions of this subdomain
            {
                profile!("collect subdomain data");
                gather_subdomain_data(
                    global_particles,
                    subdomain_particle_indices,
                    subdomain_particles,
                );
            }

            // Get the cell index and AABB of the subdomain
            let subdomain_idx = parameters
                .subdomain_grid
                .try_unflatten_cell_index(flat_subdomain_idx)
                .expect("Subdomain cell does not exist");
            let subdomain_aabb = parameters.subdomain_grid.cell_aabb(&subdomain_idx);

            // AABB used for neighborhood search, must encompass all particles, including ghost particles
            let margin_aabb = {
                let mut margin_aabb = subdomain_aabb.clone();
                // TODO: Verify if we can omit this extra margin?
                margin_aabb.grow_uniformly(parameters.ghost_particle_margin * 1.5.convert());
                margin_aabb
            };

            {
                profile!("initialize particle filter");
                is_inside.clear();
                reserve_total(is_inside, subdomain_particle_indices.len());
                is_inside.extend(
                    subdomain_particles
                        .iter()
                        .map(|p| subdomain_aabb.contains_point(p)),
                );
            }

            // If possible, compute the densities directly from the neighbor candidates (without neighbor lists)
            let computed_with_simd = enable_simd
                && compute_particle_densities_simd::<I, R>(
                    &margin_aabb,
                    subdomain_particles,
                    parameters.compact_support_radius,
                    parameters.particle_rest_mass,
                    neighborhood_search_buffers,
                    simd_density_buffers,
                    particle_densities,
                    compute_weighted_neighbor_counts.then_some(&mut *weighted_neighbor_counts),
                    |i| is_inside[i],
                );

            // The neighborhood search stores the squared distances of the neighbors, so the densities and
            // weighted neighbor counts can be computed without accessing the particle positions again.
            // The indices of the neighbors are only stored if the global neighborhood lists are requested.
            if !computed_with_simd || parameters.global_neighborhood_list {
                neighborhood_search_dense_grid_flat_filtered_with_squared_distances::<I, R>(
                    &margin_aabb,
                    subdomain_particles,
                    parameters.compact_support_radius,
                    neighborhood_lists,
                    squared_distances,
                    neighborhood_search_buffers,
                    parameters.global_neighborhood_list,
                    |i| is_inside[i],
                );
            }

            // Requesting the neighborhood lists should not change the densities, so they are only computed from
            // the lists if the SIMD implementation was not used
            if !computed_with_simd {
                sequential_compute_particle_densities_from_squared_distances_filtered(
                    &neighborhood_lists.offsets,
                    squared_distances,
                    parameters.compact_support_radius,
                    parameters.particle_rest_mass,
                    particle_densities,
                    compute_weighted_neighbor_counts.then_some(&mut *weighted_neighbor_counts),
                    |i| is_inside[i],
                );
            }

            // Write particle densities into global storage
            {
                profile!("update global density values");
                // Writes the values of particles inside the subdomain into the global storage (ghost particles have wrong values)
                let write_inside_values = |global_values: &ConcurrentReals<R>, values: &[R]| {
                    is_inside
                        .iter()
                        .copied()
                        .zip(subdomain_particle_indices.iter().copied().zip(values))
                        .filter(|(is_inside, _)| *is_inside)
                        .for_each(|(_, (particle_idx, &value))| {
                            global_values.store(particle_idx, value)
                        });
                };

                write_inside_values(&global_particle_densities, particle_densities);
                if compute_weighted_neighbor_counts {
                    write_inside_values(&global_weighted_neighbor_counts, weighted_neighbor_counts);
                }
            }

            // Write particle neighbor lists into global storage
            if parameters.global_neighborhood_list {
                profile!("update global neighbor list");
                // Lock global vector while this subdomain writes into it
                let mut global_neighbors = global_neighbors.lock();
                is_inside
                    .iter()
                    .copied()
                    .zip(
                        subdomain_particle_indices
                            .iter()
                            .copied()
                            .zip(neighborhood_lists.iter()),
                    )
                    // Update density values only for particles inside of the subdomain (ghost particles have wrong values)
                    .filter(|(is_inside, _)| *is_inside)
                    .for_each(|(_, (particle_idx, neighbors))| {
                        global_neighbors[particle_idx] = neighbors
                            .iter()
                            .copied()
                            .map(|local| subdomain_particle_indices[local])
                            .collect();
                    });
            }
        });

    GlobalDensitiesAndNeighbors {
        densities: global_particle_densities.into_vec(),
        weighted_neighbor_counts: compute_weighted_neighbor_counts
            .then(|| global_weighted_neighbor_counts.into_vec()),
        neighbors: parameters
            .global_neighborhood_list
            .then(|| global_neighbors.into_inner()),
    }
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
fn par_extend_by_offsets<T: Send, It: Iterator<Item = T>>(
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
        let written = chunk
            .iter_mut()
            .zip(items.by_ref())
            .map(|(slot, item)| slot.write(item))
            .count();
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

/// Values that can be written concurrently by multiple threads without locking
///
/// Each subdomain only writes the values of the particles inside of it (the subdomains are half-open boxes, so
/// every particle belongs to exactly one), so the writes of different subdomains are disjoint. Relaxed atomic
/// stores are used anyway, so the storage stays sound even if they were not. `Relaxed` is sufficient: the
/// values are only read by [`ConcurrentReals::into_vec`], which consumes the storage after the parallel loop,
/// and the end of a rayon loop already orders all writes of its tasks before the code after it.
struct ConcurrentReals<R: Real> {
    bits: ConcurrentBits,
    _marker: std::marker::PhantomData<R>,
}

/// The bits of the values of [`ConcurrentReals`] (depending on the size of the value type)
enum ConcurrentBits {
    U32(Vec<AtomicU32>),
    U64(Vec<AtomicU64>),
}

impl<R: Real> ConcurrentReals<R> {
    /// Allocates `n` values that are zero
    fn zeroed(n: usize) -> Self {
        assert_eq!(R::zero().to_f64(), Some(0.0));
        let bits = match size_of::<R>() {
            4 => ConcurrentBits::U32((0..n).map(|_| AtomicU32::new(0)).collect()),
            8 => ConcurrentBits::U64((0..n).map(|_| AtomicU64::new(0)).collect()),
            size => panic!("unsupported size of real type: {size} bytes"),
        };
        Self {
            bits,
            _marker: Default::default(),
        }
    }

    /// Stores the value at the given index
    #[inline(always)]
    fn store(&self, i: usize, value: R) {
        match &self.bits {
            ConcurrentBits::U32(bits) => bits[i].store(bytemuck::cast(value), Ordering::Relaxed),
            ConcurrentBits::U64(bits) => bits[i].store(bytemuck::cast(value), Ordering::Relaxed),
        }
    }

    /// Returns the stored values
    fn into_vec(self) -> Vec<R> {
        match self.bits {
            ConcurrentBits::U32(bits) => bits
                .into_iter()
                .map(|b| bytemuck::cast(b.into_inner()))
                .collect(),
            ConcurrentBits::U64(bits) => bits
                .into_iter()
                .map(|b| bytemuck::cast(b.into_inner()))
                .collect(),
        }
    }
}

/// The triangulation of a subdomain (borrowed from [`SurfacePatches`])
pub(crate) struct SurfacePatch<'a, I: Index, R: Real> {
    pub vertices: &'a [Vector3<R>],
    /// Triangles with local vertex indices (fit into `u32`, see [`PatchBuffers::triangles`])
    pub triangles: &'a [[u32; 3]],
    pub vertex_inside_count: usize,
    pub triangle_inside_count: usize,
    pub vertex_inside_flags: &'a [bool],
    pub triangle_inside_flags: &'a [bool],
    pub exterior_vertex_edge_indices: &'a [(I, EdgeIndex<I>)],
}

/// Buffers for the triangulation of a subdomain, the arrays of [`SurfacePatch`]
#[derive(Default)]
struct PatchBuffers<I: Index, R: Real> {
    vertices: Vec<Vector3<R>>,
    /// Triangles with local vertex indices
    ///
    /// A subdomain has at most one vertex per edge of its grid (checked in `triangulate_subdomain`), so the
    /// indices fit into `u32`. Half the size of `usize` indices, which matters as the patches of all subdomains
    /// are kept until the stitching, together with the global mesh.
    triangles: Vec<[u32; 3]>,
    vertex_inside_flags: Vec<bool>,
    triangle_inside_flags: Vec<bool>,
    exterior_vertex_edge_indices: Vec<(I, EdgeIndex<I>)>,
}

/// Append-only storage of slices in large chunks
///
/// Storing the arrays of all patches of a thread in a few large chunks instead of individual vectors avoids
/// thousands of medium-sized allocations, which are slow to free with the default heap of Windows (about
/// 100-300 ms per GB in blocks of 64 KiB, compared to about 1 ms on macOS).
struct ChunkedStorage<T> {
    chunks: Vec<Vec<T>>,
}

impl<T> Default for ChunkedStorage<T> {
    fn default() -> Self {
        Self { chunks: Vec::new() }
    }
}

/// Location of a slice in a [`ChunkedStorage`]
#[derive(Copy, Clone, Default)]
struct ChunkedSlice {
    chunk: u32,
    start: usize,
    len: usize,
}

impl<T: Copy> ChunkedStorage<T> {
    /// Minimum size of a chunk in bytes
    ///
    /// Larger than the default thresholds above which glibc (128 KiB) and the default heap of Windows (about
    /// 512 KiB) allocate directly from the operating system, so freeing a chunk returns it directly. Small
    /// compared to the patches of a thread (tens to hundreds of MiB for large inputs), so little memory is
    /// wasted at the end of the last chunk.
    const CHUNK_BYTES: usize = 2 * 1024 * 1024;

    /// Appends a copy of the slice to the storage and returns its location
    fn push(&mut self, data: &[T]) -> ChunkedSlice {
        if data.is_empty() {
            return ChunkedSlice::default();
        }
        let fits = self
            .chunks
            .last()
            .is_some_and(|chunk| chunk.capacity() - chunk.len() >= data.len());
        if !fits {
            let capacity = (Self::CHUNK_BYTES / size_of::<T>().max(1)).max(data.len());
            self.chunks.push(Vec::with_capacity(capacity));
        }
        let chunk = self.chunks.len() - 1;
        let storage = &mut self.chunks[chunk];
        let start = storage.len();
        storage.extend_from_slice(data);
        ChunkedSlice {
            chunk: chunk as u32,
            start,
            len: data.len(),
        }
    }

    fn get(&self, slice: ChunkedSlice) -> &[T] {
        if slice.len == 0 {
            return &[];
        }
        &self.chunks[slice.chunk as usize][slice.start..slice.start + slice.len]
    }
}

/// Storage of the patches triangulated by one thread
#[derive(Default)]
struct PatchStorage<I: Index, R: Real> {
    vertices: ChunkedStorage<Vector3<R>>,
    triangles: ChunkedStorage<[u32; 3]>,
    vertex_inside_flags: ChunkedStorage<bool>,
    triangle_inside_flags: ChunkedStorage<bool>,
    exterior_vertex_edge_indices: ChunkedStorage<(I, EdgeIndex<I>)>,
}

/// Location of a patch in the storage of the thread that triangulated it
#[derive(Copy, Clone)]
struct PatchLocation {
    storage: usize,
    vertices: ChunkedSlice,
    triangles: ChunkedSlice,
    vertex_inside_flags: ChunkedSlice,
    triangle_inside_flags: ChunkedSlice,
    exterior_vertex_edge_indices: ChunkedSlice,
    vertex_inside_count: usize,
    triangle_inside_count: usize,
}

impl<I: Index, R: Real> PatchStorage<I, R> {
    /// Copies the patch from the buffers into the storage
    fn push(
        &mut self,
        storage: usize,
        buffers: &PatchBuffers<I, R>,
        vertex_inside_count: usize,
        triangle_inside_count: usize,
    ) -> PatchLocation {
        PatchLocation {
            storage,
            vertices: self.vertices.push(&buffers.vertices),
            triangles: self.triangles.push(&buffers.triangles),
            vertex_inside_flags: self.vertex_inside_flags.push(&buffers.vertex_inside_flags),
            triangle_inside_flags: self
                .triangle_inside_flags
                .push(&buffers.triangle_inside_flags),
            exterior_vertex_edge_indices: self
                .exterior_vertex_edge_indices
                .push(&buffers.exterior_vertex_edge_indices),
            vertex_inside_count,
            triangle_inside_count,
        }
    }
}

/// The triangulations of all subdomains, stored in large chunks per thread
///
/// Which thread triangulated a patch (and the numbering of the storages) depends on the scheduling. The
/// stitching only accesses the patches through [`SurfacePatches::patches`] in the order of the subdomains, so
/// the stitched mesh does not depend on it (and on the number of threads).
pub(crate) struct SurfacePatches<I: Index, R: Real> {
    storages: Vec<PatchStorage<I, R>>,
    /// Locations of the patches in the order of the subdomains
    locations: Vec<PatchLocation>,
}

impl<I: Index, R: Real> SurfacePatches<I, R> {
    /// Returns all patches in the order of the subdomains
    pub(crate) fn patches(&self) -> Vec<SurfacePatch<'_, I, R>> {
        self.locations
            .iter()
            .map(|location| {
                let storage = &self.storages[location.storage];
                SurfacePatch {
                    vertices: storage.vertices.get(location.vertices),
                    triangles: storage.triangles.get(location.triangles),
                    vertex_inside_count: location.vertex_inside_count,
                    triangle_inside_count: location.triangle_inside_count,
                    vertex_inside_flags: storage
                        .vertex_inside_flags
                        .get(location.vertex_inside_flags),
                    triangle_inside_flags: storage
                        .triangle_inside_flags
                        .get(location.triangle_inside_flags),
                    exterior_vertex_edge_indices: storage
                        .exterior_vertex_edge_indices
                        .get(location.exterior_vertex_edge_indices),
                }
            })
            .collect()
    }
}

/// Returns the lower and upper subdomain grid vertex indices possibly influenced by the given particle (upper index is exclusive)
#[inline(always)]
fn particle_influence_aabb<I: Index, R: Real>(
    particle: &Vector3<R>,
    subdomain_mc_grid: &UniformCartesianCubeGrid3d<I, R>,
    cube_radius: I,
) -> ([I; 3], [I; 3]) {
    let extents = subdomain_mc_grid.points_per_dim();

    // Note: This assumes that enclosing_cell can return negative indices for ghost particles
    //  (they are outside the subdomain grid but part of the particle list).

    // Get grid cell containing particle
    let particle_cell = subdomain_mc_grid.enclosing_cell(particle);

    // Compute lower and upper bounds of the grid points possibly affected by the particle
    // We want to loop over the vertices of the enclosing cells plus all points in `cube_radius` distance from the cell

    let lower = [0, 1, 2].map(|i| {
        particle_cell[i]
            .saturating_sub(&cube_radius)
            .max(I::zero())
            .min(extents[i])
    });

    let upper = [0, 1, 2].map(|i| {
        // We add 2 because
        //  - we want to loop over all grid points of the cell (+1 for upper points) + the radius
        //  - the upper range limit is exclusive (+1)
        (particle_cell[i] + cube_radius + I::two())
            .min(extents[i])
            .max(I::zero())
    });

    (lower, upper)
}

/// Converts a local (subdomain) grid point index to a global grid point index
///
/// Coordinates of grid points have to be computed from the global index, see [consistency at subdomain boundaries](crate::dense_subdomains#consistency-at-subdomain-boundaries).
fn local_to_global_point_ijk<I: Index>(
    local_point_ijk: [I; 3],
    subdomain_ijk: [I; 3],
    cells_per_subdomain: [I; 3],
) -> [GlobalIndex; 3] {
    let local_point_ijk = local_point_ijk.map(|i| <GlobalIndex as NumCast>::from(i).unwrap());
    let subdomain_ijk = subdomain_ijk.map(|i| <GlobalIndex as NumCast>::from(i).unwrap());
    let cells_per_subdomain =
        cells_per_subdomain.map(|i| <GlobalIndex as NumCast>::from(i).unwrap());
    let [i, j, k] = local_point_ijk;

    [
        subdomain_ijk[0] * cells_per_subdomain[0] + i,
        subdomain_ijk[1] * cells_per_subdomain[1] + j,
        subdomain_ijk[2] * cells_per_subdomain[2] + k,
    ]
}

/// Parameters of the level-set evaluation of a subdomain (see [`density_grid_loop_auto`])
///
/// The level-set evaluation functions copy the grids into local variables before their hot loops: unlike
/// references loaded from the parameters, the compiler knows that the local copies are not modified by
/// the writes to the level-set grid (and the index cache).
#[derive(Clone, Debug)]
pub struct DensityGridLoopParameters<'a, I: Index, R: Real> {
    /// Marching cubes grid of the subdomain (the level-set values are stored for its points)
    pub subdomain_mc_grid: &'a UniformCartesianCubeGrid3d<I, R>,
    /// Index of the subdomain in the subdomain grid
    pub subdomain_ijk: [I; 3],
    /// Global marching cubes grid, the coordinates of the grid points are computed on this grid for
    /// identical values on the boundaries of neighboring subdomains
    pub global_mc_grid: &'a UniformCartesianCubeGrid3d<GlobalIndex, R>,
    /// Number of cells around the cell of a particle whose points are visited for the particle
    pub cube_radius: I,
    /// Squared compact support radius of the kernel enlarged by a small margin
    ///
    /// Only used by the scalar loops: the SIMD loops and the fused sparse evaluation rely on the exact zero
    /// contributions of [`CubicSplineKernelFusedF32`](kernel::CubicSplineKernelFusedF32) outside the support.
    pub squared_support_with_margin: R,
    /// Rest mass of the particles
    pub particle_rest_mass: R,
}

impl<'a, I: Index, R: Real> DensityGridLoopParameters<'a, I, R> {
    /// Returns these parameters with `i64` indices and `f32` values if `I` is `i64` and `R` is `f32`
    fn try_as_i64_f32(&self) -> Option<DensityGridLoopParameters<'a, i64, f32>> {
        Some(DensityGridLoopParameters {
            subdomain_mc_grid: try_cast_ref(self.subdomain_mc_grid)?,
            subdomain_ijk: *try_cast_ref(&self.subdomain_ijk)?,
            global_mc_grid: try_cast_ref(self.global_mc_grid)?,
            cube_radius: *try_cast_ref(&self.cube_radius)?,
            squared_support_with_margin: *try_cast_ref(&self.squared_support_with_margin)?,
            particle_rest_mass: *try_cast_ref(&self.particle_rest_mass)?,
        })
    }
}

/// Index cache and surface threshold for the level-set evaluation of a sparse subdomain
struct SparseCellCollection<'a, I, R> {
    /// Collects the cells adjacent to grid points above the surface threshold
    index_cache: &'a mut Vec<I>,
    /// Iso-surface threshold of the level-set function
    surface_threshold: R,
}

/// Evaluates the level-set function of a subdomain at the points of its marching cubes grid
///
/// For sparse subdomains, `sparse` collects the cells adjacent to grid points above the surface
/// threshold (only these cells are triangulated). If SIMD is enabled, the vectorized
/// implementations are used for `f32` values with `i64` indices (if supported by the CPU). Dense and
/// sparse subdomains always compute identical values on their common boundary.
fn evaluate_subdomain_levelset<I: Index, R: Real>(
    levelset_grid: &mut [R],
    sparse: Option<SparseCellCollection<I, R>>,
    subdomain_particles: &[Vector3<R>],
    subdomain_particle_densities: &[R],
    params: &DensityGridLoopParameters<I, R>,
    kernel: &CubicSplineKernel<R>,
    enable_simd: bool,
) {
    if enable_simd
        && let Some(params_f32) = params.try_as_i64_f32()
        && let Some(levelset_grid_f32) = try_cast_slice_mut::<R, f32>(levelset_grid)
        && let Some(particles_f32) = try_cast_slice::<Vector3<R>, Vector3<f32>>(subdomain_particles)
        && let Some(densities_f32) = try_cast_slice::<R, f32>(subdomain_particle_densities)
    {
        let kernel_f32 = CubicSplineKernel::new(kernel.compact_support_radius().to_f32().unwrap());
        match sparse {
            Some(SparseCellCollection {
                index_cache,
                surface_threshold,
            }) => density_grid_loop_sparse_auto(
                levelset_grid_f32,
                try_cast_mut::<Vec<I>, Vec<i64>>(index_cache).expect("index type has to be i64"),
                particles_f32,
                densities_f32,
                &params_f32,
                surface_threshold.to_f32().unwrap(),
                &kernel_f32,
            ),
            None => density_grid_loop_auto(
                levelset_grid_f32,
                particles_f32,
                densities_f32,
                &params_f32,
                &kernel_f32,
            ),
        }
    } else {
        match sparse {
            Some(SparseCellCollection {
                index_cache,
                surface_threshold,
            }) => density_grid_loop_sparse(
                levelset_grid,
                index_cache,
                subdomain_particles,
                subdomain_particle_densities,
                params,
                surface_threshold,
                kernel,
            ),
            None => density_grid_loop_scalar(
                levelset_grid,
                subdomain_particles,
                subdomain_particle_densities,
                params,
                kernel,
            ),
        }
    }
}

/// Panics if a level-set grid has fewer values than a subdomain grid with the given number of points per dimension
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
fn assert_levelset_grid_len(len: usize, points_per_dim: &[i64; 3]) {
    let num_points = points_per_dim
        .iter()
        .map(|&n| usize::try_from(n).expect("number of grid points has to be non-negative"))
        .try_fold(1_usize, usize::checked_mul)
        .expect("number of grid points has to fit into usize");
    assert!(
        len >= num_points,
        "level-set grid has {len} values but the subdomain grid has {num_points} points"
    );
}

/// Table of `f32` values that occupies whole blocks of 128 bytes (two cache lines on x86, one on Apple Silicon)
///
/// The SIMD level-set loops write and read small per-subdomain tables in their innermost loops. As ordinary
/// heap allocations, these tables could share cache lines with data that other threads write (false sharing),
/// depending on the state of the heap: then the loops of all threads were up to ~15% slower (AVX2 on a
/// Ryzen 9 5950X, NEON on an Apple M5 Pro). Tables that start at a 128-byte boundary and fill whole blocks of
/// 128 bytes have their cache lines to themselves (128 bytes also covers the adjacent-line prefetching of x86).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
struct CachePaddedTable {
    blocks: Vec<CacheBlock>,
    len: usize,
}

/// One block of 128 bytes of `f32` values
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
#[derive(Clone, Copy)]
#[repr(C, align(128))]
struct CacheBlock([f32; 32]);

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
impl CachePaddedTable {
    /// Allocates a table of `len` values initialized to `value`
    fn new(len: usize, value: f32) -> Self {
        Self {
            blocks: vec![CacheBlock([value; 32]); len.div_ceil(32)],
            len,
        }
    }

    /// Returns the values of the table
    fn as_mut_slice(&mut self) -> &mut [f32] {
        // SAFETY: `CacheBlock` consists of 32 `f32` values without padding and `len` is at most the number of values
        unsafe { std::slice::from_raw_parts_mut(self.blocks.as_mut_ptr().cast::<f32>(), self.len) }
    }
}

/// Dense level-set evaluation of a subdomain for `f32` values and `i64` indices, uses the SIMD
/// implementation supported by the CPU (AVX2 and FMA on x86, NEON on aarch64) or otherwise [`density_grid_loop_scalar`]
pub fn density_grid_loop_auto(
    levelset_grid: &mut [f32],
    subdomain_particles: &[Vector3<f32>],
    subdomain_particle_densities: &[f32],
    params: &DensityGridLoopParameters<i64, f32>,
    kernel: &CubicSplineKernel<f32>,
) {
    match utils::detect_simd_support() {
        // SAFETY: AVX2 and FMA are supported
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        Some(utils::SimdFeatures::Avx2Fma) => unsafe {
            density_grid_loop_avx(
                levelset_grid,
                subdomain_particles,
                subdomain_particle_densities,
                params,
                kernel,
            )
        },
        // SAFETY: NEON is supported
        #[cfg(target_arch = "aarch64")]
        Some(utils::SimdFeatures::Neon) => unsafe {
            density_grid_loop_neon(
                levelset_grid,
                subdomain_particles,
                subdomain_particle_densities,
                params,
                kernel,
            )
        },
        _ => density_grid_loop_scalar(
            levelset_grid,
            subdomain_particles,
            subdomain_particle_densities,
            params,
            kernel,
        ),
    }
}

/// Dense level-set evaluation of a subdomain: adds the contributions of all particles to the level-set values of the grid points in their kernel support
pub fn density_grid_loop_scalar<I: Index, R: Real, K: SymmetricKernel3d<R>>(
    levelset_grid: &mut [R],
    subdomain_particles: &[Vector3<R>],
    subdomain_particle_densities: &[R],
    params: &DensityGridLoopParameters<I, R>,
    kernel: &K,
) {
    let DensityGridLoopParameters {
        subdomain_mc_grid,
        ref subdomain_ijk,
        global_mc_grid,
        cube_radius,
        squared_support_with_margin,
        particle_rest_mass,
    } = *params;
    // Local copies of the grids (see `DensityGridLoopParameters`)
    let subdomain_mc_grid = &subdomain_mc_grid.clone();
    let global_mc_grid = &global_mc_grid.clone();
    profile!("density grid loop (scalar)");
    let mc_grid = subdomain_mc_grid;

    for (p_i, rho_i) in subdomain_particles
        .iter()
        .copied()
        .zip(subdomain_particle_densities.iter().copied())
    {
        let (lower, upper) = particle_influence_aabb(&p_i, mc_grid, cube_radius);

        // Loop over all grid points around the enclosing cell
        for i in I::range(lower[0], upper[0]).iter() {
            for j in I::range(lower[1], upper[1]).iter() {
                for k in I::range(lower[2], upper[2]).iter() {
                    let point_ijk = [i, j, k];
                    let local_point = mc_grid
                        .get_point(point_ijk)
                        .expect("point has to be part of the subdomain grid");

                    let mc_cells_per_subdomain = mc_grid.cells_per_dim();

                    // Use global coordinate calculation for consistency with neighboring domains
                    let global_point_ijk = local_to_global_point_ijk(
                        point_ijk,
                        *subdomain_ijk,
                        *mc_cells_per_subdomain,
                    );
                    let global_point = global_mc_grid
                        .get_point(global_point_ijk)
                        .expect("point has to be part of the global mc grid");
                    let point_coordinates = global_mc_grid.point_coordinates(&global_point);

                    let dx = p_i - point_coordinates;
                    let dx_norm_sq = dx.norm_squared();

                    if dx_norm_sq < squared_support_with_margin {
                        let v_i = particle_rest_mass / rho_i;
                        let r = dx_norm_sq.sqrt();
                        let w_ij = kernel.evaluate(r);
                        //let w_ij = kernel.evaluate(dx_norm_sq);

                        let interpolated_value = v_i * w_ij;

                        let flat_point_idx = mc_grid.flatten_point_index(&local_point);
                        let flat_point_idx = flat_point_idx.to_usize().unwrap();
                        levelset_grid[flat_point_idx] += interpolated_value;
                    }
                }
            }
        }
    }
}

/// Relative enlargement of the squared compact support radius used by the SIMD level-set loops to skip
/// grid points that are certainly outside the kernel support
///
/// The slack is orders of magnitude larger than the rounding error of the distance computations, so no
/// grid point with `dist_sq < support_sq` (as computed per lane) is ever skipped. Skipped points would
/// only receive exactly zero contributions, so the result is identical to visiting all points of the
/// influence AABB of a particle.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
const SUPPORT_SQ_RELATIVE_SLACK: f32 = 1e-4;

/// Slack (in units of cells) of the range of grid points of a plane that may be inside the kernel support,
/// covers the rounding errors of the range computation in the SIMD level-set loops
///
/// The rounding errors grow with the magnitude of the global grid indices (about `1e-3` cells for `10^4`
/// cells per dimension of the global grid).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
const ROW_RANGE_SLACK_CELLS: f32 = 0.05;

/// Position of the grid points of a subdomain on the global marching cubes grid
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
#[derive(Copy, Clone, Debug)]
struct SubdomainGridPoints {
    /// Coordinates of the first point of the global grid
    global_min: [f32; 3],
    /// Global index of the first grid point of the subdomain per dimension
    global_offset: [i64; 3],
    /// Edge length of the cells
    cube_size: f32,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
impl SubdomainGridPoints {
    /// Coordinate of the grid point with the given local index along the given axis
    ///
    /// Computed with the same operations as in the other level-set evaluations (from the global index),
    /// so that neighboring subdomains get identical coordinates.
    #[inline(always)]
    fn coordinate(&self, axis: usize, index: usize) -> f32 {
        (self.global_offset[axis] + index as i64) as f32 * self.cube_size + self.global_min[axis]
    }
}

/// Scalar constants of the SIMD level-set loops (shared by the NEON and AVX implementations)
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
struct SimdLoopConstants {
    /// Position of the grid points of the subdomain
    points: SubdomainGridPoints,
    /// Inverse of the cell size
    cube_size_inv: f32,
    /// Squared compact support radius enlarged by [`SUPPORT_SQ_RELATIVE_SLACK`]
    support_sq_conservative: f32,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
impl SimdLoopConstants {
    fn new(
        global_mc_grid: &UniformCartesianCubeGrid3d<GlobalIndex, f32>,
        subdomain_ijk: [i64; 3],
        cells_per_subdomain: [i64; 3],
        compact_support_radius: f32,
    ) -> Self {
        let cube_size = global_mc_grid.cell_size();
        let support_sq = compact_support_radius * compact_support_radius;
        Self {
            points: SubdomainGridPoints {
                global_min: (*global_mc_grid.aabb().min()).into(),
                global_offset: [0, 1, 2].map(|i| subdomain_ijk[i] * cells_per_subdomain[i]),
                cube_size,
            },
            cube_size_inv: 1.0 / cube_size,
            support_sq_conservative: support_sq * (1.0 + SUPPORT_SQ_RELATIVE_SLACK),
        }
    }
}

/// NEON implementation of the dense level-set evaluation of a subdomain (see [`density_grid_loop_auto`])
///
/// Always evaluates the cubic spline kernel with the compact support radius of the given kernel, in the
/// branch-free form of [`CubicSplineKernelFusedF32`](kernel::CubicSplineKernelFusedF32) (with fused
/// multiply-adds, so the values differ from [`density_grid_loop_scalar`] by rounding).
///
/// For every particle, all rows of a plane of grid points (constant x-index) are updated in the same
/// conservative range of grid points along z: the range of the row through the projection of the particle
/// onto the plane, which contains the ranges of all other rows of the plane. Rows and planes completely
/// outside the support are skipped. The rows are updated with full vectors without any lane masks: the
/// fused kernel gives exactly zero contributions for all grid points outside the support, so the visited
/// range does not change the result.
///
/// Two invariants make the rows without lane masks safe (the AVX2 loop relies on the same ones):
/// - The last vector of a row may extend up to `LANES - 1` points beyond the range of the row. Points that
///   are still in the row are outside the support and get exactly zero contributions. Points beyond the end
///   of the row are the first points of the next row (of the next plane after the last row of a plane): their
///   squared distances are read from the padding of the dz table, which is infinity, and the kernel gives
///   exactly `+0.0` for them (`sqrt(inf) = inf`, then `max(1 - inf, 0) = 0`). Adding `+0.0` does not change
///   a level-set value (no value is `-0.0`: they start at `+0.0` and only non-negative contributions are
///   added). This is only safe because a single thread owns the level-set grid of the subdomain and the
///   vectors stay inside the grid (rows ending at the end of the grid are updated point by point instead).
/// - The dz table holds the squared distances of the current particle for the first `num_k` points of its
///   influence AABB and infinity in `num_k..t + LANES`, where `t` is `num_k` rounded up to a multiple of
///   `LANES`. All reads stay below `t + LANES`. The vectorized computation of the distances writes up to
///   index `t`, and earlier particles with larger AABBs leave finite values behind, so the padding is
///   reset for every particle.
///
/// # Safety
/// The CPU has to support NEON. Calling this function from code without the `neon` target feature is
/// `unsafe`, use [`density_grid_loop_auto`] for a safe dispatch.
///
/// # Panics
/// Panics if the level-set grid has fewer values than the subdomain marching cubes grid has points.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
// Not inlined into the (generic) caller: there, the compiler keeps the constant vectors on the stack and
// reloads them in the hot loops
#[inline(never)]
pub fn density_grid_loop_neon(
    levelset_grid: &mut [f32],
    subdomain_particles: &[Vector3<f32>],
    subdomain_particle_densities: &[f32],
    params: &DensityGridLoopParameters<i64, f32>,
    kernel: &CubicSplineKernel<f32>,
) {
    let DensityGridLoopParameters {
        subdomain_mc_grid,
        ref subdomain_ijk,
        global_mc_grid,
        cube_radius,
        squared_support_with_margin: _,
        particle_rest_mass,
    } = *params;
    // Local copies of the grids (see `DensityGridLoopParameters`)
    let subdomain_mc_grid = &subdomain_mc_grid.clone();
    let global_mc_grid = &global_mc_grid.clone();
    use core::arch::aarch64::*;
    const LANES: usize = 4;

    // Ensure that we can safely compute global MC vertex positions via u32 indices per dimension
    assert!(
        global_mc_grid
            .points_per_dim()
            .iter()
            .copied()
            // The padded table of the grid z-coordinates below computes up to `LANES - 1` indices past the end
            .all(|p| p <= u32::MAX as i64 - LANES as i64),
        "global marching cubes grid has too many vertices per dimension ({:?}) to fit into u32 (max: {}) for density_grid_loop_neon",
        global_mc_grid.points_per_dim(),
        u32::MAX as i64 - LANES as i64
    );
    // The reconstruction checks this limit beforehand and returns an error (see `limits::check_simd_level_set_grid`)
    const _: () =
        assert!(crate::limits::MAX_GRID_POINTS_PER_DIM_NEON == u32::MAX as u64 - LANES as u64);

    profile!("density grid loop (neon)");
    let mc_grid = subdomain_mc_grid;
    let mc_points = mc_grid.points_per_dim();
    let dim_y = mc_points[1] as usize;
    let dim_z = mc_points[2] as usize;
    // The level-set values are accessed with unchecked vector loads and stores
    assert_levelset_grid_len(levelset_grid.len(), mc_points);
    let grid_len = levelset_grid.len();

    let fused = kernel::CubicSplineKernelFusedF32::new(kernel.compact_support_radius());
    // Rows with at least this squared distance to the particle only get contributions of the outer term of
    // the kernel (all grid points of a row are at least as far from the particle as its projection on the row)
    let outer_min_dxy_sq = fused.outer_min_squared_distance();

    let constants = SimdLoopConstants::new(
        global_mc_grid,
        *subdomain_ijk,
        *mc_grid.cells_per_dim(),
        kernel.compact_support_radius(),
    );
    let points = constants.points;
    let cube_size_inv = constants.cube_size_inv;
    let support_sq_conservative = constants.support_sq_conservative;

    // Preload constants used inside the hot loops
    const K_OFFSETS_ARR: [u32; LANES] = [0, 1, 2, 3];
    // SAFETY: The array has `LANES` values
    let k_offsets = unsafe { vld1q_u32(K_OFFSETS_ARR.as_ptr()) };
    let one = vdupq_n_f32(1.0);
    let half = vdupq_n_f32(0.5);
    let zero = vdupq_n_f32(0.0);
    let inv_h = vdupq_n_f32(fused.inv_h());

    // Table of the z-coordinates of all grid points of this subdomain along the z-axis (padded so
    // that full vectors can be loaded for every valid start index). This avoids recomputing the
    // coordinates for every particle and the values are bit-identical to computing them on the fly
    // (the global indices fit into u32, see the assertion above).
    let global_k_offset = points.global_offset[2] as u32;
    let min_z_v = vdupq_n_f32(points.global_min[2]);
    let mut grid_zs_storage = CachePaddedTable::new(dim_z + LANES, 0.0);
    let grid_zs_table = grid_zs_storage.as_mut_slice();
    for k in (0..dim_z).step_by(LANES) {
        let global_k = vaddq_u32(vdupq_n_u32(global_k_offset + k as u32), k_offsets);
        let grid_zs = vmlaq_n_f32(min_z_v, vcvtq_f32_u32(global_k), points.cube_size);
        // SAFETY: The table has space for a full vector at every multiple of `LANES` below `dim_z`
        unsafe { vst1q_f32(grid_zs_table.as_mut_ptr().add(k), grid_zs) };
    }

    // Squared distances in z-direction of the current particle to the grid points of its influence AABB
    // (at most `2 * cube_radius + 2` points, see `particle_influence_aabb`), padded with infinity (zero
    // contributions) for the vectors that extend beyond the AABB
    let max_aabb_points = 2 * cube_radius as usize + 2;
    let mut dz_sq_storage = CachePaddedTable::new(max_aabb_points + 2 * LANES, f32::INFINITY);
    let dz_sq_table = dz_sq_storage.as_mut_slice();
    let mut dy_sq_storage = CachePaddedTable::new(max_aabb_points, 0.0);
    let dy_sq_table = dy_sq_storage.as_mut_slice();

    for (p_i, rho_i) in subdomain_particles
        .iter()
        .copied()
        .zip(subdomain_particle_densities.iter().copied())
    {
        let v_i = particle_rest_mass / rho_i;
        let (c_outer, c_inner) = fused.coefficients(v_i);

        let (lower, upper) = particle_influence_aabb(&p_i, mc_grid, cube_radius);
        let lower = lower.map(|i| i as usize);
        let upper = upper.map(|i| i as usize);
        if lower[2] >= upper[2] {
            continue;
        }

        // Same operations (and rounding) as `dz * dz` with `dz = p_z - grid_z` per grid point
        let num_k = upper[2] - lower[2];
        let particle_zs = vdupq_n_f32(p_i[2]);
        let mut t = 0;
        while t < num_k {
            // SAFETY: Both tables have space for a full vector at every index below `num_k` (see above)
            unsafe {
                let grid_zs = vld1q_f32(grid_zs_table.as_ptr().add(lower[2] + t));
                let dzs = vsubq_f32(particle_zs, grid_zs);
                vst1q_f32(dz_sq_table.as_mut_ptr().add(t), vmulq_f32(dzs, dzs));
            }
            t += LANES;
        }
        // Reset the padding (overwritten by the last vector and by earlier particles with larger AABBs, see
        // the invariants in the documentation of `density_grid_loop_neon`)
        dz_sq_table[num_k..t + LANES].fill(f32::INFINITY);

        // Squared distances in y-direction of the particle to the grid points (the same for all planes)
        let num_j = upper[1] - lower[1];
        for (jj, dy_sq) in dy_sq_table[..num_j].iter_mut().enumerate() {
            let dy = p_i[1] - points.coordinate(1, lower[1] + jj);
            *dy_sq = dy * dy;
        }
        let dy_sq_table = &dy_sq_table[..num_j];

        // Position of the particle in z-direction (in units of cells, relative to the first grid point of
        // the subdomain)
        let z_cells =
            (p_i[2] - points.global_min[2]) * cube_size_inv - points.global_offset[2] as f32;

        let dz_sq_ptr = dz_sq_table.as_ptr();

        // Updates `num_vectors` vectors of grid points of the row starting at the flat index `row_start`,
        // beginning at the local z-index `k_begin`, with the squared distance `dxy_sq` of the row to the particle
        let update_row = |levelset_grid: &mut [f32],
                          row_start: usize,
                          k_begin: usize,
                          num_vectors: usize,
                          dxy_sq: f32,
                          inner: bool| {
            if row_start + k_begin + num_vectors * LANES <= grid_len {
                let dxy_sq_v = vdupq_n_f32(dxy_sq);
                // SAFETY: The vectors are inside the level-set grid (checked above) and inside the padded
                // table of squared distances (`k_begin + num_vectors * LANES <= upper[2] + LANES - 1`)
                unsafe {
                    let mut grid_ptr = levelset_grid.as_mut_ptr().add(row_start + k_begin);
                    let mut dz_sq_ptr = dz_sq_ptr.add(k_begin - lower[2]);
                    for _ in 0..num_vectors {
                        let dist_sq = vaddq_f32(dxy_sq_v, vld1q_f32(dz_sq_ptr));
                        let r = vsqrtq_f32(dist_sq);
                        let v = vmaxq_f32(vfmsq_f32(one, r, inv_h), zero);
                        let v3 = vmulq_f32(vmulq_f32(v, v), v);
                        let mut value = vfmaq_n_f32(vld1q_f32(grid_ptr), v3, c_outer);
                        if inner {
                            let u = vmaxq_f32(vsubq_f32(v, half), zero);
                            let u3 = vmulq_f32(vmulq_f32(u, u), u);
                            value = vfmsq_n_f32(value, u3, c_inner);
                        }
                        vst1q_f32(grid_ptr, value);
                        grid_ptr = grid_ptr.add(LANES);
                        dz_sq_ptr = dz_sq_ptr.add(LANES);
                    }
                }
            } else {
                // At the end of the grid, update the remaining grid points individually
                for k in k_begin..(k_begin + num_vectors * LANES).min(dim_z) {
                    let idx = row_start + k;
                    if idx < grid_len {
                        // SAFETY: The index is inside the padded table (see above)
                        let dist_sq = dxy_sq + unsafe { *dz_sq_ptr.add(k - lower[2]) };
                        levelset_grid[idx] =
                            fused.accumulate(levelset_grid[idx], dist_sq, c_outer, c_inner);
                    }
                }
            }
        };

        for i in lower[0]..upper[0] {
            let dx = p_i[0] - points.coordinate(0, i);
            let dx_sq = dx * dx;
            // Skip planes of grid points that are completely outside the kernel support
            if dx_sq >= support_sq_conservative {
                continue;
            }
            // Conservative range of grid points along z of the plane that may be inside the kernel support:
            // the range of the row through the projection of the particle onto the plane, which contains
            // the ranges of all other rows of the plane (the slack covers rounding errors)
            let dz_cells = (support_sq_conservative - dx_sq).sqrt() * cube_size_inv;
            let k_begin =
                ((z_cells - ROW_RANGE_SLACK_CELLS - dz_cells).ceil() as i64).max(lower[2] as i64);
            let k_end = ((z_cells + (ROW_RANGE_SLACK_CELLS + 1.0) + dz_cells).floor() as i64)
                .min(upper[2] as i64);
            if k_begin >= k_end {
                continue;
            }
            let k_begin = k_begin as usize;
            let num_vectors = (k_end as usize - k_begin).div_ceil(LANES);

            for (jj, &dy_sq) in dy_sq_table.iter().enumerate() {
                // Same operations (and rounding) as a per-point `dx * dx + dy * dy`
                let dxy_sq = dx_sq + dy_sq;
                // Skip rows of grid points that are completely outside the kernel support
                if dxy_sq >= support_sq_conservative {
                    continue;
                }
                let row_start = (i * dim_y + lower[1] + jj) * dim_z;
                // Separate calls, so that the compiler generates the loop without the inner term
                if dxy_sq >= outer_min_dxy_sq {
                    update_row(
                        levelset_grid,
                        row_start,
                        k_begin,
                        num_vectors,
                        dxy_sq,
                        false,
                    );
                } else {
                    update_row(levelset_grid, row_start, k_begin, num_vectors, dxy_sq, true);
                }
            }
        }
    }
}

/// AVX2 and FMA implementation of the dense level-set evaluation of a subdomain (see [`density_grid_loop_auto`])
///
/// Same algorithm and floating point operations as [`density_grid_loop_neon`] with eight lanes instead of
/// four: the branch-free form of [`CubicSplineKernelFusedF32`](kernel::CubicSplineKernelFusedF32), all
/// rows of a plane of grid points updated in the same conservative range along z without lane masks (with
/// the same invariants of the padded dz table and of vectors extending beyond the rows).
/// Both loops compute bit-identical level-set values (they differ from [`density_grid_loop_scalar`] by
/// rounding).
///
/// # Safety
/// The CPU has to support AVX2 and FMA. Calling this function from code without the `avx2` and `fma`
/// target features is `unsafe`, use [`density_grid_loop_auto`] for a safe dispatch.
///
/// # Panics
/// Panics if the level-set grid has fewer values than the subdomain marching cubes grid has points.
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2,fma")]
// Not inlined into the (generic) caller like the NEON loop (there, the compiler keeps the constant vectors
// on the stack and reloads them in the hot loops). In portable x86 builds, the target features already prevent
// inlining into callers without them, this keeps builds with `-C target-cpu=native` the same.
#[inline(never)]
pub fn density_grid_loop_avx(
    levelset_grid: &mut [f32],
    subdomain_particles: &[Vector3<f32>],
    subdomain_particle_densities: &[f32],
    params: &DensityGridLoopParameters<i64, f32>,
    kernel: &CubicSplineKernel<f32>,
) {
    let DensityGridLoopParameters {
        subdomain_mc_grid,
        ref subdomain_ijk,
        global_mc_grid,
        cube_radius,
        squared_support_with_margin: _,
        particle_rest_mass,
    } = *params;
    // Local copies of the grids (see `DensityGridLoopParameters`)
    let subdomain_mc_grid = &subdomain_mc_grid.clone();
    let global_mc_grid = &global_mc_grid.clone();
    #[cfg(target_arch = "x86")]
    use core::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::*;
    const LANES: usize = 8;

    // Ensure that we can safely compute global MC vertex positions via i32 indices per dimension
    assert!(
        global_mc_grid
            .points_per_dim()
            .iter()
            .copied()
            // The padded table of the grid z-coordinates below computes up to `LANES - 1` indices past the end
            .all(|p| p <= i32::MAX as i64 - LANES as i64),
        "global marching cubes grid has too many vertices per dimension ({:?}) to fit into i32 (max: {}) for density_grid_loop_avx",
        global_mc_grid.points_per_dim(),
        i32::MAX as i64 - LANES as i64
    );
    // The reconstruction checks this limit beforehand and returns an error (see `limits::check_simd_level_set_grid`)
    const _: () =
        assert!(crate::limits::MAX_GRID_POINTS_PER_DIM_AVX == i32::MAX as u64 - LANES as u64);

    profile!("density grid loop (avx)");
    let mc_grid = subdomain_mc_grid;
    let mc_points = mc_grid.points_per_dim();
    let dim_y = mc_points[1] as usize;
    let dim_z = mc_points[2] as usize;
    // The level-set values are accessed with unchecked vector loads and stores
    assert_levelset_grid_len(levelset_grid.len(), mc_points);
    let grid_len = levelset_grid.len();

    let fused = kernel::CubicSplineKernelFusedF32::new(kernel.compact_support_radius());
    // Rows with at least this squared distance to the particle only get contributions of the outer term of
    // the kernel (all grid points of a row are at least as far from the particle as its projection on the row)
    let outer_min_dxy_sq = fused.outer_min_squared_distance();

    let constants = SimdLoopConstants::new(
        global_mc_grid,
        *subdomain_ijk,
        *mc_grid.cells_per_dim(),
        kernel.compact_support_radius(),
    );
    let points = constants.points;
    let cube_size_inv = constants.cube_size_inv;
    let support_sq_conservative = constants.support_sq_conservative;

    // Preload constants used inside the hot loops
    let k_offsets = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    let one = _mm256_set1_ps(1.0);
    let half = _mm256_set1_ps(0.5);
    let zero = _mm256_setzero_ps();
    let inv_h = _mm256_set1_ps(fused.inv_h());

    // Table of the z-coordinates of all grid points of this subdomain along the z-axis (padded so
    // that full vectors can be loaded for every valid start index). This avoids recomputing the
    // coordinates for every particle and the values are bit-identical to computing them on the fly
    // (the global indices fit into i32, see the assertion above). Same operations as in the NEON loop
    // (without a fused multiply-add).
    let global_k_offset = points.global_offset[2] as i32;
    let min_z_v = _mm256_set1_ps(points.global_min[2]);
    let cube_size_v = _mm256_set1_ps(points.cube_size);
    let mut grid_zs_storage = CachePaddedTable::new(dim_z + LANES, 0.0);
    let grid_zs_table = grid_zs_storage.as_mut_slice();
    for k in (0..dim_z).step_by(LANES) {
        let global_k = _mm256_add_epi32(_mm256_set1_epi32(global_k_offset + k as i32), k_offsets);
        let grid_zs = _mm256_add_ps(
            min_z_v,
            _mm256_mul_ps(_mm256_cvtepi32_ps(global_k), cube_size_v),
        );
        // SAFETY: The table has space for a full vector at every multiple of `LANES` below `dim_z`
        unsafe { _mm256_storeu_ps(grid_zs_table.as_mut_ptr().add(k), grid_zs) };
    }

    // Squared distances in z-direction of the current particle to the grid points of its influence AABB
    // (at most `2 * cube_radius + 2` points, see `particle_influence_aabb`), padded with infinity (zero
    // contributions) for the vectors that extend beyond the AABB
    let max_aabb_points = 2 * cube_radius as usize + 2;
    let mut dz_sq_storage = CachePaddedTable::new(max_aabb_points + 2 * LANES, f32::INFINITY);
    let dz_sq_table = dz_sq_storage.as_mut_slice();
    let mut dy_sq_storage = CachePaddedTable::new(max_aabb_points, 0.0);
    let dy_sq_table = dy_sq_storage.as_mut_slice();

    for (p_i, rho_i) in subdomain_particles
        .iter()
        .copied()
        .zip(subdomain_particle_densities.iter().copied())
    {
        let v_i = particle_rest_mass / rho_i;
        let (c_outer, c_inner) = fused.coefficients(v_i);
        let c_outer_v = _mm256_set1_ps(c_outer);
        let c_inner_v = _mm256_set1_ps(c_inner);

        let (lower, upper) = particle_influence_aabb(&p_i, mc_grid, cube_radius);
        let lower = lower.map(|i| i as usize);
        let upper = upper.map(|i| i as usize);
        if lower[2] >= upper[2] {
            continue;
        }

        // Same operations (and rounding) as `dz * dz` with `dz = p_z - grid_z` per grid point
        let num_k = upper[2] - lower[2];
        let particle_zs = _mm256_set1_ps(p_i[2]);
        let mut t = 0;
        while t < num_k {
            // SAFETY: Both tables have space for a full vector at every index below `num_k` (see above)
            unsafe {
                let grid_zs = _mm256_loadu_ps(grid_zs_table.as_ptr().add(lower[2] + t));
                let dzs = _mm256_sub_ps(particle_zs, grid_zs);
                _mm256_storeu_ps(dz_sq_table.as_mut_ptr().add(t), _mm256_mul_ps(dzs, dzs));
            }
            t += LANES;
        }
        // Reset the padding (overwritten by the last vector and by earlier particles with larger AABBs, see
        // the invariants in the documentation of `density_grid_loop_neon`)
        dz_sq_table[num_k..t + LANES].fill(f32::INFINITY);

        // Squared distances in y-direction of the particle to the grid points (the same for all planes)
        let num_j = upper[1] - lower[1];
        for (jj, dy_sq) in dy_sq_table[..num_j].iter_mut().enumerate() {
            let dy = p_i[1] - points.coordinate(1, lower[1] + jj);
            *dy_sq = dy * dy;
        }
        let dy_sq_table = &dy_sq_table[..num_j];

        // Position of the particle in z-direction (in units of cells, relative to the first grid point of
        // the subdomain)
        let z_cells =
            (p_i[2] - points.global_min[2]) * cube_size_inv - points.global_offset[2] as f32;

        let dz_sq_ptr = dz_sq_table.as_ptr();

        // Updates `num_vectors` vectors of grid points of the row starting at the flat index `row_start`,
        // beginning at the local z-index `k_begin`, with the squared distance `dxy_sq` of the row to the particle
        let update_row = |levelset_grid: &mut [f32],
                          row_start: usize,
                          k_begin: usize,
                          num_vectors: usize,
                          dxy_sq: f32,
                          inner: bool| {
            if row_start + k_begin + num_vectors * LANES <= grid_len {
                let dxy_sq_v = _mm256_set1_ps(dxy_sq);
                // SAFETY: The vectors are inside the level-set grid (checked above) and inside the padded
                // table of squared distances (`k_begin + num_vectors * LANES <= upper[2] + LANES - 1`)
                unsafe {
                    let mut grid_ptr = levelset_grid.as_mut_ptr().add(row_start + k_begin);
                    let mut dz_sq_ptr = dz_sq_ptr.add(k_begin - lower[2]);
                    for _ in 0..num_vectors {
                        let dist_sq = _mm256_add_ps(dxy_sq_v, _mm256_loadu_ps(dz_sq_ptr));
                        let r = _mm256_sqrt_ps(dist_sq);
                        let v = _mm256_max_ps(_mm256_fnmadd_ps(r, inv_h, one), zero);
                        let v3 = _mm256_mul_ps(_mm256_mul_ps(v, v), v);
                        let mut value = _mm256_fmadd_ps(v3, c_outer_v, _mm256_loadu_ps(grid_ptr));
                        if inner {
                            let u = _mm256_max_ps(_mm256_sub_ps(v, half), zero);
                            let u3 = _mm256_mul_ps(_mm256_mul_ps(u, u), u);
                            value = _mm256_fnmadd_ps(u3, c_inner_v, value);
                        }
                        _mm256_storeu_ps(grid_ptr, value);
                        grid_ptr = grid_ptr.add(LANES);
                        dz_sq_ptr = dz_sq_ptr.add(LANES);
                    }
                }
            } else {
                // At the end of the grid, update the remaining grid points individually
                for k in k_begin..(k_begin + num_vectors * LANES).min(dim_z) {
                    let idx = row_start + k;
                    if idx < grid_len {
                        // SAFETY: The index is inside the padded table (see above)
                        let dist_sq = dxy_sq + unsafe { *dz_sq_ptr.add(k - lower[2]) };
                        levelset_grid[idx] =
                            fused.accumulate(levelset_grid[idx], dist_sq, c_outer, c_inner);
                    }
                }
            }
        };

        for i in lower[0]..upper[0] {
            let dx = p_i[0] - points.coordinate(0, i);
            let dx_sq = dx * dx;
            // Skip planes of grid points that are completely outside the kernel support
            if dx_sq >= support_sq_conservative {
                continue;
            }
            // Conservative range of grid points along z of the plane that may be inside the kernel support
            // (see `density_grid_loop_neon`)
            let dz_cells = (support_sq_conservative - dx_sq).sqrt() * cube_size_inv;
            let k_begin =
                ((z_cells - ROW_RANGE_SLACK_CELLS - dz_cells).ceil() as i64).max(lower[2] as i64);
            let k_end = ((z_cells + (ROW_RANGE_SLACK_CELLS + 1.0) + dz_cells).floor() as i64)
                .min(upper[2] as i64);
            if k_begin >= k_end {
                continue;
            }
            let k_begin = k_begin as usize;
            let num_vectors = (k_end as usize - k_begin).div_ceil(LANES);

            for (jj, &dy_sq) in dy_sq_table.iter().enumerate() {
                // Same operations (and rounding) as a per-point `dx * dx + dy * dy`
                let dxy_sq = dx_sq + dy_sq;
                // Skip rows of grid points that are completely outside the kernel support
                if dxy_sq >= support_sq_conservative {
                    continue;
                }
                let row_start = (i * dim_y + lower[1] + jj) * dim_z;
                // Separate calls, so that the compiler generates the loop without the inner term
                if dxy_sq >= outer_min_dxy_sq {
                    update_row(
                        levelset_grid,
                        row_start,
                        k_begin,
                        num_vectors,
                        dxy_sq,
                        false,
                    );
                } else {
                    update_row(levelset_grid, row_start, k_begin, num_vectors, dxy_sq, true);
                }
            }
        }
    }
}

/// Sparse level-set evaluation of a subdomain: like [`density_grid_loop_scalar`], but also collects the cells adjacent to grid points above the surface threshold in the index cache
pub fn density_grid_loop_sparse<I: Index, R: Real, K: SymmetricKernel3d<R>>(
    levelset_grid: &mut [R],
    index_cache: &mut Vec<I>,
    subdomain_particles: &[Vector3<R>],
    subdomain_particle_densities: &[R],
    params: &DensityGridLoopParameters<I, R>,
    surface_threshold: R,
    kernel: &K,
) {
    let DensityGridLoopParameters {
        global_mc_grid,
        squared_support_with_margin,
        ..
    } = *params;
    // Local copies of the grids (see `DensityGridLoopParameters`)
    let global_mc_grid = &global_mc_grid.clone();
    density_grid_loop_sparse_impl(
        levelset_grid,
        index_cache,
        subdomain_particles,
        subdomain_particle_densities,
        params,
        surface_threshold,
        |value, p_i, global_point_ijk, v_i| {
            // Use global coordinate calculation for consistency with neighboring domains
            let global_point = global_mc_grid
                .get_point(global_point_ijk)
                .expect("point has to be part of the global mc grid");
            let point_coordinates = global_mc_grid.point_coordinates(&global_point);

            let dx = p_i - point_coordinates;
            let dx_norm_sq = dx.norm_squared();

            if dx_norm_sq < squared_support_with_margin {
                let r = dx_norm_sq.sqrt();
                let w_ij = kernel.evaluate(r);
                *value += v_i * w_ij;
                true
            } else {
                false
            }
        },
    );
}

/// Sparse level-set evaluation using the same operations for each grid point as the SIMD implementation of the dense level-set evaluation (if supported)
///
/// Neighboring dense and sparse subdomains have to compute identical values at the grid points on
/// their common boundary for a consistent stitching of their surface patches. Therefore, the level-set
/// contributions are computed with exactly the same floating point operations as by
/// [`density_grid_loop_auto`]: the same fused kernel, coordinate and distance computations. If no SIMD support is detected, this is equivalent to
/// [`density_grid_loop_sparse`] (just like [`density_grid_loop_auto`] falls back to [`density_grid_loop_scalar`]).
/// See also [consistency at subdomain boundaries](crate::dense_subdomains#consistency-at-subdomain-boundaries).
pub(crate) fn density_grid_loop_sparse_auto(
    levelset_grid: &mut [f32],
    index_cache: &mut Vec<i64>,
    subdomain_particles: &[Vector3<f32>],
    subdomain_particle_densities: &[f32],
    params: &DensityGridLoopParameters<i64, f32>,
    surface_threshold: f32,
    kernel: &CubicSplineKernel<f32>,
) {
    match utils::detect_simd_support() {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is supported
        Some(utils::SimdFeatures::Neon) => unsafe {
            density_grid_loop_sparse_neon(
                levelset_grid,
                index_cache,
                subdomain_particles,
                subdomain_particle_densities,
                params,
                surface_threshold,
                kernel,
            )
        },
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        // SAFETY: AVX2 and FMA are supported
        Some(utils::SimdFeatures::Avx2Fma) => unsafe {
            density_grid_loop_sparse_avx(
                levelset_grid,
                index_cache,
                subdomain_particles,
                subdomain_particle_densities,
                params,
                surface_threshold,
                kernel,
            )
        },
        _ => density_grid_loop_sparse(
            levelset_grid,
            index_cache,
            subdomain_particles,
            subdomain_particle_densities,
            params,
            surface_threshold,
            kernel,
        ),
    }
}

/// [`density_grid_loop_sparse_auto`] with the NEON kernel
///
/// # Safety
/// The CPU has to support NEON (calling this function from code without this target feature is `unsafe`).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn density_grid_loop_sparse_neon(
    levelset_grid: &mut [f32],
    index_cache: &mut Vec<i64>,
    subdomain_particles: &[Vector3<f32>],
    subdomain_particle_densities: &[f32],
    params: &DensityGridLoopParameters<i64, f32>,
    surface_threshold: f32,
    kernel: &CubicSplineKernel<f32>,
) {
    density_grid_loop_sparse_fused(
        levelset_grid,
        index_cache,
        subdomain_particles,
        subdomain_particle_densities,
        params,
        surface_threshold,
        kernel,
    )
}

/// [`density_grid_loop_sparse_auto`] with the AVX2 and FMA target features
///
/// Compiled with these target features, so that the fused multiply-adds are inlined into the loop.
/// Otherwise, every `f32::mul_add` calls `fmaf` of the C library.
///
/// # Safety
/// The CPU has to support AVX2 and FMA (calling this function from code without these target features is `unsafe`).
#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[target_feature(enable = "avx2,fma")]
fn density_grid_loop_sparse_avx(
    levelset_grid: &mut [f32],
    index_cache: &mut Vec<i64>,
    subdomain_particles: &[Vector3<f32>],
    subdomain_particle_densities: &[f32],
    params: &DensityGridLoopParameters<i64, f32>,
    surface_threshold: f32,
    kernel: &CubicSplineKernel<f32>,
) {
    density_grid_loop_sparse_fused(
        levelset_grid,
        index_cache,
        subdomain_particles,
        subdomain_particle_densities,
        params,
        surface_threshold,
        kernel,
    )
}

/// Sparse level-set evaluation with the fused kernel, with the same operations for each grid point as [`density_grid_loop_neon`] and [`density_grid_loop_avx`]
///
/// Always inlined, so that it is compiled with the target features of the caller.
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64", target_arch = "x86"))]
#[inline(always)]
fn density_grid_loop_sparse_fused(
    levelset_grid: &mut [f32],
    index_cache: &mut Vec<i64>,
    subdomain_particles: &[Vector3<f32>],
    subdomain_particle_densities: &[f32],
    params: &DensityGridLoopParameters<i64, f32>,
    surface_threshold: f32,
    kernel: &CubicSplineKernel<f32>,
) {
    // Local copy of the grid (see `DensityGridLoopParameters`)
    let global_mc_grid = &params.global_mc_grid.clone();
    let global_min = *global_mc_grid.aabb().min();
    let cube_size = global_mc_grid.cell_size();
    let support = kernel.compact_support_radius();
    let support_sq = support * support;

    let fused = kernel::CubicSplineKernelFusedF32::new(support);
    density_grid_loop_sparse_impl(
        levelset_grid,
        index_cache,
        subdomain_particles,
        subdomain_particle_densities,
        params,
        surface_threshold,
        |value, p_i, global_point_ijk, v_i| {
            // Same operations as in the dense SIMD loops
            let grid_x = global_point_ijk[0] as f32 * cube_size + global_min[0];
            let grid_y = global_point_ijk[1] as f32 * cube_size + global_min[1];
            let grid_z = global_min[2] + global_point_ijk[2] as f32 * cube_size;
            let dx = p_i[0] - grid_x;
            let dy = p_i[1] - grid_y;
            let dz = p_i[2] - grid_z;
            let dxy_sq = dx * dx + dy * dy;
            let dist_sq = dxy_sq + dz * dz;
            // The dense loops also visit points outside the support, which get exactly zero contributions
            if dist_sq < support_sq {
                let (c_outer, c_inner) = fused.coefficients(v_i);
                *value = fused.accumulate(*value, dist_sq, c_outer, c_inner);
                true
            } else {
                false
            }
        },
    )
}

/// Loops over the grid points around each particle and calls `update(value, particle, global_point_ijk, particle_volume)`
/// for each of them, the function returns whether it changed the value. The cells adjacent to grid points
/// above the surface threshold are collected in the index cache.
///
/// Always inlined, so that `update` is compiled with the target features of the caller.
#[inline(always)]
fn density_grid_loop_sparse_impl<I: Index, R: Real>(
    levelset_grid: &mut [R],
    index_cache: &mut Vec<I>,
    subdomain_particles: &[Vector3<R>],
    subdomain_particle_densities: &[R],
    params: &DensityGridLoopParameters<I, R>,
    surface_threshold: R,
    mut update: impl FnMut(&mut R, &Vector3<R>, [GlobalIndex; 3], R) -> bool,
) {
    let DensityGridLoopParameters {
        subdomain_mc_grid,
        ref subdomain_ijk,
        cube_radius,
        particle_rest_mass,
        ..
    } = *params;
    // Local copies of the grids (see `DensityGridLoopParameters`)
    let subdomain_mc_grid = &subdomain_mc_grid.clone();
    profile!("density grid loop (sparse)");
    let mc_grid = subdomain_mc_grid;
    let mc_cells_per_subdomain = mc_grid.cells_per_dim();

    for (p_i, rho_i) in subdomain_particles
        .iter()
        .copied()
        .zip(subdomain_particle_densities.iter().copied())
    {
        let v_i = particle_rest_mass / rho_i;
        let (lower, upper) = particle_influence_aabb(&p_i, mc_grid, cube_radius);

        // Loop over all grid points around the enclosing cell
        for i in I::range(lower[0], upper[0]).iter() {
            for j in I::range(lower[1], upper[1]).iter() {
                for k in I::range(lower[2], upper[2]).iter() {
                    let point_ijk = [i, j, k];
                    let local_point = mc_grid
                        .get_point(point_ijk)
                        .expect("point has to be part of the subdomain grid");

                    // Use global coordinates for consistency with neighboring domains
                    let global_point_ijk = local_to_global_point_ijk(
                        point_ijk,
                        *subdomain_ijk,
                        *mc_cells_per_subdomain,
                    );

                    let flat_point_idx = mc_grid.flatten_point_index(&local_point);
                    let flat_point_idx = flat_point_idx.to_usize().unwrap();
                    let old_value = levelset_grid[flat_point_idx];
                    // The contributions are non-negative and the grid starts at zero, so the values only grow.
                    // It is therefore enough to collect the adjacent cells once, when a point crosses the
                    // threshold (or on its first update if it is above the threshold from the start). The
                    // cache is sorted and deduplicated afterwards, so the resulting set of cells is the same.
                    if update(
                        &mut levelset_grid[flat_point_idx],
                        &p_i,
                        global_point_ijk,
                        v_i,
                    ) && levelset_grid[flat_point_idx] > surface_threshold
                        && (old_value <= surface_threshold || old_value == R::zero())
                    {
                        for c in mc_grid
                            .cells_adjacent_to_point(&mc_grid.get_point_neighborhood(&local_point))
                            .iter()
                            .flatten()
                        {
                            let flat_cell_index = mc_grid.flatten_cell_index(c);
                            index_cache.push(flat_cell_index);
                        }
                    }
                }
            }
        }
    }
}

/// Thread local buffers for the reconstruction of a subdomain
#[derive(Default)]
struct SubdomainWorkspace<I: Index, R: Real> {
    /// Particle positions of this subdomain
    subdomain_particles: Vec<Vector3<R>>,
    /// Per particle density values of this subdomain
    subdomain_particle_densities: Vec<R>,
    /// Cache for the level-set values
    levelset_grid: Vec<R>,
    /// Cache for indices
    index_cache: Vec<I>,
    /// Cache for edge to vertex mapping (sentinel value u32::MAX)
    edge_to_vertex: Vec<u32>,
    /// Keeps track of the flattened edge indices that have been written to, for fast clearing
    edge_to_vertex_clearing: Vec<usize>,
    /// Inside flags of the points of each row of the level-set grid as bits
    row_bits: Vec<u128>,
    /// Buffers for the triangulation of the current subdomain
    patch_buffers: PatchBuffers<I, R>,
    /// Storage of all patches triangulated with this workspace
    patch_storage: PatchStorage<I, R>,
    /// Index of `patch_storage` in [`SurfacePatches`] (in the order in which the workspaces were created, which
    /// depends on the scheduling but not the result, see [`SurfacePatches`])
    storage_index: usize,
}

/// Returns a unique identifier for an edge of a subdomain that is used for the stitching
///
/// Edges on the max boundary of a subdomain are translated to the neighboring subdomain where they lie on
/// the min boundary, so that both subdomains identify the edge in the same way (see [consistency at subdomain boundaries](crate::dense_subdomains#consistency-at-subdomain-boundaries)).
fn globalize_local_edge<I: Index, R: Real>(
    mc_grid: &UniformCartesianCubeGrid3d<I, R>,
    subdomain_grid: &UniformCartesianCubeGrid3d<I, R>,
    subdomain_index: I,
    local_edge: &EdgeIndex<I>,
) -> (I, EdgeIndex<I>) {
    // We globalize the boundary edge index by translating the local edge index to the subdomain
    // where it lies on the lower boundary of that domain.

    let max_mc_point_index = mc_grid.points_per_dim().map(|i| i - I::one());
    let max_subdomain_index = subdomain_grid
        .cells_per_dim()
        .map(|i| i.saturating_sub(&I::one()).max(I::zero()));

    // Check along which axes this edge is on the max boundary
    let is_max = local_edge.axis().orthogonal_axes().map(|orth_axis| {
        if local_edge.origin().index()[orth_axis.dim()] == max_mc_point_index[orth_axis.dim()] {
            // We are on the max side of this domain along the axis
            true
        } else {
            // We are either
            //  - On the min side of this domain along the axis
            //  - Somewhere in the middle (in this case this axis is irrelevant)
            false
        }
    });

    if !is_max[0] && !is_max[1] {
        // Edge is already in the correct subdomain
        (subdomain_index, *local_edge)
    } else {
        // We have to translate to the neighboring subdomain (+1 in all directions where is_max == true)
        let subdomain_cell = subdomain_grid
            .try_unflatten_cell_index(subdomain_index)
            .expect("invalid subdomain index");

        let mut target_subdomain_ijk = *subdomain_cell.index();
        let mut target_local_origin_ijk = *local_edge.origin().index();

        // Obtain index of new subdomain and new origin point
        for (&orth_axis, &is_max) in local_edge
            .axis()
            .orthogonal_axes()
            .iter()
            .zip(is_max.iter())
        {
            if is_max {
                // Clamp the step to the subdomain grid because we are not interested in subdomains outside the grid
                // (globalization is not needed on the outermost boundary of the entire problem domain)
                target_subdomain_ijk[orth_axis.dim()] = (target_subdomain_ijk[orth_axis.dim()]
                    + I::one())
                .min(max_subdomain_index[orth_axis.dim()]);
                // Move origin point from max boundary to min boundary
                target_local_origin_ijk[orth_axis.dim()] = I::zero();
            }
        }

        let target_subdomain = subdomain_grid
            .get_cell(target_subdomain_ijk)
            .expect("target subdomain has to exist");
        let flat_target_subdomain = subdomain_grid.flatten_cell_index(&target_subdomain);

        // We re-use the same marching cubes domain here because the domain is anyway rectangular,
        // therefore this shift gives the same result
        let new_local_edge = mc_grid
            .get_edge(target_local_origin_ijk, local_edge.axis())
            .expect("failed to translate edge");

        (flat_target_subdomain, new_local_edge)
    }
}

/// Local coordinates of the origin point and the axis of each local edge of a cell
///
/// Same numbering of the local edges as [`CellIndex::global_edge_index_of`](crate::uniform_grid::CellIndex::global_edge_index_of)
/// (checked by a test).
const CELL_LOCAL_EDGE_ORIGINS: [([usize; 3], usize); 12] = [
    ([0, 0, 0], 0),
    ([1, 0, 0], 1),
    ([0, 1, 0], 0),
    ([0, 0, 0], 1),
    ([0, 0, 1], 0),
    ([1, 0, 1], 1),
    ([0, 1, 1], 0),
    ([0, 0, 1], 1),
    ([0, 0, 0], 2),
    ([1, 0, 0], 2),
    ([1, 1, 0], 2),
    ([0, 1, 0], 2),
];

/// Triangulates the level-set function of a subdomain with marching cubes
///
/// Sparse subdomains only triangulate the cells in the index cache, dense subdomains all cells with grid points
/// inside and outside of the surface (in the order of their indices).
fn triangulate_subdomain<I: Index, R: Real>(
    parameters: &ParametersSubdomainGrid<I, R>,
    workspace: &mut SubdomainWorkspace<I, R>,
    mc_grid: &UniformCartesianCubeGrid3d<I, R>,
    subdomain_ijk: [I; 3],
    flat_subdomain_idx: I,
    sparse: bool,
) -> PatchLocation {
    let SubdomainWorkspace {
        levelset_grid,
        index_cache,
        edge_to_vertex,
        edge_to_vertex_clearing,
        row_bits,
        patch_buffers,
        patch_storage,
        storage_index,
        ..
    } = workspace;
    let num_points = mc_grid
        .points_per_dim()
        .iter()
        .map(|n| n.to_usize().unwrap())
        .product::<usize>();

    let PatchBuffers {
        vertices,
        triangles,
        vertex_inside_flags,
        triangle_inside_flags,
        exterior_vertex_edge_indices,
    } = patch_buffers;
    vertices.clear();
    triangles.clear();
    vertex_inside_flags.clear();
    triangle_inside_flags.clear();
    exterior_vertex_edge_indices.clear();

    let mut vertex_inside_count = 0;
    let mut triangle_inside_count = 0;

    let total_edges = num_points * 3;
    // Every edge has at most one vertex, so the local vertex indices fit into `u32` (`u32::MAX` marks edges
    // without a vertex)
    assert!(
        total_edges < u32::MAX as usize,
        "subdomain has too many edges for u32 vertex indices"
    );
    if edge_to_vertex.len() < total_edges {
        edge_to_vertex.resize(total_edges, u32::MAX);
    }
    for &idx in edge_to_vertex_clearing.iter() {
        edge_to_vertex[idx] = u32::MAX;
    }
    edge_to_vertex_clearing.clear();

    let global_mc_grid = &parameters.global_marching_cubes_grid;
    // Offsets of the flat edge indices (`3 * flat origin point + axis`) of the local edges of a cell
    // relative to `3 * flat index of the first point of the cell`
    let local_edge_offsets = {
        let [_, py, pz] = mc_grid.points_per_dim().map(|n| n.to_usize().unwrap());
        CELL_LOCAL_EDGE_ORIGINS
            .map(|(coords, axis)| (coords[0] * py * pz + coords[1] * pz + coords[2]) * 3 + axis)
    };

    // Triangulates a cell. With `case = Some((first point, inside flags))`, the flat index of the first
    // point of the cell and the inside flags of its corners (bit `c` for local point `c`) are given by the
    // caller, and the flat indices of the edges are computed with `local_edge_offsets`. Otherwise, they are
    // computed from the cell index. The cell index is only unflattened if a new vertex is created.
    let mut triangulate_cell = |flat_cell_idx: I, case: Option<(usize, usize)>| {
        let mut cell = None;
        let vertices_inside = match case {
            Some((_, bits)) => std::array::from_fn(|c| (bits >> c) & 1 == 1),
            None => {
                let cell = cell.insert(mc_grid.try_unflatten_cell_index(flat_cell_idx).unwrap());
                let mut vertices_inside = [true; 8];
                let mut any_inside = false;
                for (local_point_index, vertex_inside) in vertices_inside.iter_mut().enumerate() {
                    let point = cell.global_point_index_of(local_point_index).unwrap();
                    let flat_point_idx = mc_grid.flatten_point_index(&point);
                    let flat_point_idx = flat_point_idx.to_usize().unwrap();
                    // Get value of density map
                    let density_value = levelset_grid[flat_point_idx];
                    // Update inside/outside surface flag
                    *vertex_inside = density_value > parameters.surface_threshold;
                    any_inside |= *vertex_inside;
                }

                if !any_inside {
                    // No vertices inside surface, skip triangulation
                    return;
                }
                vertices_inside
            }
        };

        for triangle in marching_cubes_triangulation_iter(&vertices_inside) {
            let mut global_triangle = [0; 3];
            for (v_idx, local_edge_index) in triangle.iter().copied().enumerate() {
                let flat_edge_idx = match case {
                    Some((first_point, _)) => {
                        3 * first_point + local_edge_offsets[local_edge_index as usize]
                    }
                    None => {
                        let edge = cell
                            .as_ref()
                            .unwrap()
                            .global_edge_index_of(local_edge_index as usize)
                            .unwrap();
                        mc_grid
                            .flatten_point_index(edge.origin())
                            .to_usize()
                            .unwrap()
                            * 3
                            + edge.axis().dim()
                    }
                };
                let mut vertex_index = edge_to_vertex[flat_edge_idx];
                if vertex_index == u32::MAX {
                    let cell = cell.get_or_insert_with(|| {
                        mc_grid.try_unflatten_cell_index(flat_cell_idx).unwrap()
                    });
                    let edge = cell
                        .global_edge_index_of(local_edge_index as usize)
                        .unwrap();
                    // TODO: Nonlinear interpolation

                    // Compute the coordinates of the edge end points on the global grid (like the
                    // level-set evaluation), so that neighboring subdomains compute bit-identical
                    // positions for the vertices on their common boundary
                    let global_point_coordinates = |point: &PointIndex<I>| {
                        global_mc_grid.point_coordinates_array(&local_to_global_point_ijk(
                            *point.index(),
                            subdomain_ijk,
                            *mc_grid.cells_per_dim(),
                        ))
                    };
                    let origin_coords = global_point_coordinates(edge.origin());
                    let target_coords = global_point_coordinates(&edge.target());

                    let flat_origin_idx = mc_grid
                        .flatten_point_index(edge.origin())
                        .to_usize()
                        .unwrap();
                    let flat_target_idx = mc_grid
                        .flatten_point_index(&edge.target())
                        .to_usize()
                        .unwrap();

                    let origin_value = levelset_grid[flat_origin_idx];
                    let target_value = levelset_grid[flat_target_idx];

                    let alpha = (parameters.surface_threshold - origin_value)
                        / (target_value - origin_value);
                    let interpolated_coords =
                        origin_coords * (R::one() - alpha) + target_coords * alpha;
                    let vertex_coords = interpolated_coords;

                    vertices.push(vertex_coords);
                    vertex_index = (vertices.len() - 1) as u32;
                    edge_to_vertex[flat_edge_idx] = vertex_index;
                    edge_to_vertex_clearing.push(flat_edge_idx);

                    let is_interior_vertex = !mc_grid.is_boundary_edge(&edge);
                    vertex_inside_count += is_interior_vertex as usize;
                    vertex_inside_flags.push(is_interior_vertex);

                    if !is_interior_vertex {
                        exterior_vertex_edge_indices.push(globalize_local_edge(
                            mc_grid,
                            &parameters.subdomain_grid,
                            flat_subdomain_idx,
                            &edge,
                        ));
                    }
                }

                global_triangle[v_idx] = vertex_index;
            }

            let all_tri_vertices_inside = global_triangle
                .iter()
                .copied()
                .all(|v_idx| vertex_inside_flags[v_idx as usize]);

            triangles.push(global_triangle);
            triangle_inside_count += all_tri_vertices_inside as usize;
            triangle_inside_flags.push(all_tri_vertices_inside);
        }
    };

    {
        profile!("mc triangulation loop");

        if sparse {
            index_cache.sort_unstable();
            for flat_cell_idx in index_cache.iter().copied().dedup() {
                triangulate_cell(flat_cell_idx, None);
            }
        } else {
            // Only cells with grid points inside and outside of the surface produce triangles, all
            // other cells are skipped without computing their indices (the order of the remaining
            // cells is unchanged)
            let [cx, cy, cz] = mc_grid.cells_per_dim().map(|n| n.to_usize().unwrap());
            let [px, py, pz] = mc_grid.points_per_dim().map(|n| n.to_usize().unwrap());
            let threshold = parameters.surface_threshold;
            if pz <= u128::BITS as usize {
                // Inside flags of the points of each row (along z) as bits: the cells with corners inside
                // and outside of the surface are found with bit operations on four neighboring rows, and
                // the inside flags of their corners are taken from the bits (instead of the level-set values)
                row_bits.clear();
                row_bits.extend(levelset_grid[..num_points].chunks_exact(pz).map(|row| {
                    row.iter().enumerate().fold(0_u128, |bits, (k, &v)| {
                        bits | (((v > threshold) as u128) << k)
                    })
                }));
                debug_assert_eq!(row_bits.len(), px * py);
                let cell_mask = (1_u128 << cz) - 1;
                for i in 0..cx {
                    for j in 0..cy {
                        let r00 = row_bits[i * py + j];
                        let r01 = row_bits[i * py + j + 1];
                        let r10 = row_bits[(i + 1) * py + j];
                        let r11 = row_bits[(i + 1) * py + j + 1];
                        let any = r00 | r01 | r10 | r11;
                        let all = r00 & r01 & r10 & r11;
                        // Bit k: cell k has a corner inside (any) and not all corners inside (all)
                        let mut mixed = (any | (any >> 1)) & !(all & (all >> 1)) & cell_mask;
                        let cell_base = (i * cy + j) * cz;
                        let first_point = (i * py + j) * pz;
                        while mixed != 0 {
                            let k = mixed.trailing_zeros() as usize;
                            mixed &= mixed - 1;
                            // Inside flags of the corners in the local point order of a cell
                            let (a, b, c, d) = (r00 >> k, r10 >> k, r11 >> k, r01 >> k);
                            let bits = ((a & 1)
                                | (b & 1) << 1
                                | (c & 1) << 2
                                | (d & 1) << 3
                                | (a >> 1 & 1) << 4
                                | (b >> 1 & 1) << 5
                                | (c >> 1 & 1) << 6
                                | (d >> 1 & 1) << 7)
                                as usize;
                            triangulate_cell(
                                I::from_usize(cell_base + k).unwrap(),
                                Some((first_point + k, bits)),
                            );
                        }
                    }
                }
            } else {
                let point_inside = levelset_grid[..num_points]
                    .iter()
                    .map(|&v| (v > threshold) as u8)
                    .collect::<Vec<_>>();
                for i in 0..cx {
                    for j in 0..cy {
                        let p00 = (i * py + j) * pz;
                        let p01 = p00 + pz;
                        let p10 = p00 + py * pz;
                        let p11 = p10 + pz;
                        let cell_base = (i * cy + j) * cz;
                        for k in 0..cz {
                            let num_inside = point_inside[p00 + k]
                                + point_inside[p00 + k + 1]
                                + point_inside[p01 + k]
                                + point_inside[p01 + k + 1]
                                + point_inside[p10 + k]
                                + point_inside[p10 + k + 1]
                                + point_inside[p11 + k]
                                + point_inside[p11 + k + 1];
                            if num_inside != 0 && num_inside != 8 {
                                triangulate_cell(I::from_usize(cell_base + k).unwrap(), None);
                            }
                        }
                    }
                }
            }
        }
    }

    patch_storage.push(
        *storage_index,
        patch_buffers,
        vertex_inside_count,
        triangle_inside_count,
    )
}

/// Evaluates the level-set function and triangulates it in every subdomain, returns the patches in subdomain order
pub(crate) fn reconstruct_subdomains<I: Index, R: Real>(
    parameters: &ParametersSubdomainGrid<I, R>,
    global_particles: &[Vector3<R>],
    global_particle_densities: &[R],
    subdomains: &Subdomains<I>,
    enable_simd: bool,
) -> SurfacePatches<I, R> {
    profile!(parent, "reconstruction");

    let squared_support = parameters.compact_support_radius * parameters.compact_support_radius;
    // Add a margin so that we don't exclude grid points that are just on the kernel boundary
    let squared_support_with_margin = squared_support * SUPPORT_MARGIN_FACTOR.convert();
    // Compute radial distance in terms of grid points we have to evaluate for each particle
    let cube_radius = I::from((parameters.compact_support_radius / parameters.cube_size).ceil())
        .expect("kernel radius in cubes has to fit in index type");
    // Kernel
    let kernel = CubicSplineKernel::new(parameters.compact_support_radius);
    //let kernel = DiscreteSquaredDistanceCubicKernel::new::<f64>(1000, parameters.compact_support_radius);

    let mc_total_points = (parameters.subdomain_cubes + I::one()).cubed();

    assert!(
        mc_total_points.to_usize().is_some(),
        "number of mc cubes per subdomain must be fit into usize"
    );

    let max_particles = subdomains
        .per_subdomain_particles
        .iter()
        .map(|p| p.len())
        .max()
        .unwrap_or(0);
    info!("Largest subdomain has {} particles.", max_particles);

    // Maximum number of particles such that a subdomain will be considered "sparse"
    let sparse_limit = (max_particles / SPARSE_LIMIT_DIVISOR).max(SPARSE_LIMIT_MIN_PARTICLES);
    info!(
        "Subdomains with {} or less particles will be considered sparse.",
        sparse_limit
    );

    info!("Starting reconstruction (level-set evaluation and local triangulation).");

    let workspace_tls = ThreadLocal::<RefCell<SubdomainWorkspace<I, R>>>::new();
    // Each workspace stores the patches of its thread, the storages are numbered in the order of creation
    let num_storages = std::sync::atomic::AtomicUsize::new(0);

    let reconstruct_patch = |flat_subdomain_idx: I,
                             subdomain_particle_indices: &[usize],
                             sparse: bool| {
        let mut workspace = workspace_tls
            .get_or(|| {
                RefCell::new(SubdomainWorkspace {
                    storage_index: num_storages.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
                    ..Default::default()
                })
            })
            .borrow_mut();
        let workspace = &mut *workspace;

        // Collect all particle positions and densities of this subdomain
        gather_subdomain_data(
            global_particles,
            subdomain_particle_indices,
            &mut workspace.subdomain_particles,
        );
        gather_subdomain_data(
            global_particle_densities,
            subdomain_particle_indices,
            &mut workspace.subdomain_particle_densities,
        );

        // Get the cell index and AABB of the subdomain
        let subdomain_idx = parameters
            .subdomain_grid
            .try_unflatten_cell_index(flat_subdomain_idx)
            .expect("Subdomain cell does not exist");
        let subdomain_aabb = parameters.subdomain_grid.cell_aabb(&subdomain_idx);

        let mc_grid = UniformCartesianCubeGrid3d::new(
            subdomain_aabb.min(),
            &[parameters.subdomain_cubes; 3],
            parameters.cube_size,
        )
        .unwrap();

        workspace.levelset_grid.fill(R::zero());
        workspace
            .levelset_grid
            .resize(mc_total_points.to_usize().unwrap(), R::zero());
        workspace.index_cache.clear();

        let levelset_params = DensityGridLoopParameters {
            subdomain_mc_grid: &mc_grid,
            subdomain_ijk: *subdomain_idx.index(),
            global_mc_grid: &parameters.global_marching_cubes_grid,
            cube_radius,
            squared_support_with_margin,
            particle_rest_mass: parameters.particle_rest_mass,
        };
        evaluate_subdomain_levelset(
            &mut workspace.levelset_grid,
            sparse.then_some(SparseCellCollection {
                index_cache: &mut workspace.index_cache,
                surface_threshold: parameters.surface_threshold,
            }),
            &workspace.subdomain_particles,
            &workspace.subdomain_particle_densities,
            &levelset_params,
            &kernel,
            enable_simd,
        );

        triangulate_subdomain(
            parameters,
            workspace,
            &mc_grid,
            *subdomain_idx.index(),
            flat_subdomain_idx,
            sparse,
        )
    };

    // The patches are reconstructed in the processing order and then returned in the order of the subdomains
    let processing_order = subdomains.processing_order();
    let mut patches_in_processing_order = Vec::with_capacity(processing_order.len());
    processing_order
        .par_iter()
        .map(|&i| {
            (
                subdomains.flat_subdomain_indices[i],
                &subdomains.per_subdomain_particles[i],
            )
        })
        .map(|(flat_subdomain_idx, subdomain_particle_indices)| {
            // TODO: Decision should consider size of compact support radius in relation to subdomain
            //  If support radius is huge, the dense method might be better even for few particles
            if subdomain_particle_indices.len() <= sparse_limit {
                profile!("subdomain reconstruction (sparse)", parent = parent);
                reconstruct_patch(flat_subdomain_idx, subdomain_particle_indices, true)
            } else {
                profile!("subdomain reconstruction (dense)", parent = parent);
                reconstruct_patch(flat_subdomain_idx, subdomain_particle_indices, false)
            }
        })
        .collect_into_vec(&mut patches_in_processing_order);

    let mut locations = vec![None; processing_order.len()];
    for (&i, location) in processing_order.iter().zip(patches_in_processing_order) {
        locations[i] = Some(location);
    }
    let locations = locations
        .into_iter()
        .map(|location| location.expect("every subdomain has a patch"))
        .collect();

    let mut storages = (0..num_storages.into_inner())
        .map(|_| None)
        .collect::<Vec<_>>();
    for workspace in workspace_tls {
        let workspace = workspace.into_inner();
        storages[workspace.storage_index] = Some(workspace.patch_storage);
    }
    SurfacePatches {
        storages: storages
            .into_iter()
            .map(|storage| storage.expect("every workspace has a storage"))
            .collect(),
        locations,
    }
}

pub(crate) fn stitching<I: Index, R: Real>(patches: SurfacePatches<I, R>) -> TriMesh3d<R> {
    profile!("stitching");
    let surface_patches = patches.patches();
    info!("Starting stitching of subdomain meshes to global mesh.");

    // Calculate offsets of interior vertices and triangles
    let vert_and_tri_offsets = {
        profile!("surface patch offset scan");

        std::iter::once((0, 0))
            .chain(surface_patches.iter().scan((0, 0), |offsets, patch| {
                let (vert_offset, tri_offset) = offsets;
                *vert_offset += patch.vertex_inside_count;
                *tri_offset += patch.triangle_inside_count;
                Some(*offsets)
            }))
            .collect::<Vec<_>>()
    };

    let (total_interior_vert_count, total_interior_tri_count) = vert_and_tri_offsets
        .last()
        .copied()
        .expect("there has to be at least one entry in the offset list");

    // Upper bound for the number of (deduplicated) exterior vertices and exact number of exterior triangles
    let (max_exterior_vert_count, exterior_tri_count) =
        surface_patches.iter().fold((0, 0), |(verts, tris), patch| {
            (
                verts + (patch.vertices.len() - patch.vertex_inside_count),
                tris + (patch.triangles.len() - patch.triangle_inside_count),
            )
        });

    // Allocate the final storage up front: interior vertices/triangles of all patches come first
    // (at the precomputed offsets), followed by the deduplicated exterior vertices and exterior triangles
    let mut vertices = Vec::with_capacity(total_interior_vert_count + max_exterior_vert_count);
    let mut triangles = Vec::with_capacity(total_interior_tri_count + exterior_tri_count);

    // Mapping from local vertex indices of each patch to global vertex indices (the mappings of all patches
    // are stored in one array, the mapping of patch `i` starts at `mapping_offsets[i]`)
    let mapping_offsets = std::iter::once(0)
        .chain(surface_patches.iter().scan(0, |offset, patch| {
            *offset += patch.vertices.len();
            Some(*offset)
        }))
        .collect::<Vec<_>>();
    let mut local_to_global_vertex_mappings = vec![0; *mapping_offsets.last().unwrap()];
    let mapping_of_patch = |i: usize| mapping_offsets[i]..mapping_offsets[i + 1];

    {
        profile!("copy interior verts/tris");

        // Split the (uninitialized) interior storage into the disjoint chunks of the individual
        // patches. This avoids initializing the large output buffers twice.
        let mut vertex_chunks = Vec::with_capacity(surface_patches.len());
        let mut triangle_chunks = Vec::with_capacity(surface_patches.len());
        let mut mapping_chunks = Vec::with_capacity(surface_patches.len());
        {
            let mut remaining_mappings = local_to_global_vertex_mappings.as_mut_slice();
            let mut remaining_vertices =
                &mut vertices.spare_capacity_mut()[..total_interior_vert_count];
            let mut remaining_triangles =
                &mut triangles.spare_capacity_mut()[..total_interior_tri_count];
            for patch in surface_patches.iter() {
                let (chunk, rest) =
                    std::mem::take(&mut remaining_vertices).split_at_mut(patch.vertex_inside_count);
                vertex_chunks.push(chunk);
                remaining_vertices = rest;

                let (chunk, rest) = std::mem::take(&mut remaining_triangles)
                    .split_at_mut(patch.triangle_inside_count);
                triangle_chunks.push(chunk);
                remaining_triangles = rest;

                let (chunk, rest) =
                    std::mem::take(&mut remaining_mappings).split_at_mut(patch.vertices.len());
                mapping_chunks.push(chunk);
                remaining_mappings = rest;
            }
        }

        // Copy the interior vertices and triangles of all patches in parallel
        surface_patches
            .par_iter()
            .zip(vert_and_tri_offsets.par_iter())
            .zip(vertex_chunks.into_par_iter())
            .zip(triangle_chunks.into_par_iter())
            .zip(mapping_chunks.into_par_iter())
            .for_each(
                |(
                    (((patch, &(global_vertex_offset, _)), out_verts), out_tris),
                    local_to_global_vertex_mapping,
                )| {
                    // Entries of exterior vertices are filled in during deduplication below

                    // Copy all interior vertices into global storage
                    let mut verts_written = 0;
                    patch
                        .vertices
                        .iter()
                        .zip(patch.vertex_inside_flags.iter())
                        .enumerate()
                        // Skip all exterior vertices
                        .filter_map(|(i, (v, is_interior))| is_interior.then_some((i, v)))
                        .zip(out_verts.iter_mut())
                        .for_each(|((old_local_idx, vert), out_vert)| {
                            out_vert.write(*vert);
                            local_to_global_vertex_mapping[old_local_idx] =
                                global_vertex_offset + verts_written;
                            verts_written += 1;
                        });

                    // Copy all interior triangles into global storage (they only reference interior vertices)
                    let mut tris_written = 0;
                    patch
                        .triangles
                        .iter()
                        .zip(patch.triangle_inside_flags.iter())
                        // Skip all exterior triangles
                        .filter_map(|(tri, is_interior)| is_interior.then_some(tri))
                        .zip(out_tris.iter_mut())
                        .for_each(|(tri, out_tri)| {
                            out_tri.write(tri.map(|local_vert| {
                                local_to_global_vertex_mapping[local_vert as usize]
                            }));
                            tris_written += 1;
                        });

                    // Required for soundness of `set_len` below: every slot has to be initialized
                    assert_eq!(verts_written, out_verts.len());
                    assert_eq!(tris_written, out_tris.len());
                },
            );

        // SAFETY: The capacity was reserved above and all interior slots were initialized by the
        // patches (the chunks cover the full interior range and the asserts above ensure that each
        // chunk was written completely).
        unsafe {
            vertices.set_len(total_interior_vert_count);
            triangles.set_len(total_interior_tri_count);
        }
    }

    {
        profile!("deduplicate exterior verts");

        // Exterior vertices that lie on the same (globalized) edge have to be merged into one vertex.
        // The deduplicated vertices are numbered in the order of their first occurrence when visiting
        // all exterior vertices in patch order and in local vertex order within each patch.

        // Offsets of the exterior vertex occurrences of each patch in this global visiting order
        let occurrence_offsets = std::iter::once(0)
            .chain(surface_patches.iter().scan(0, |offset, patch| {
                *offset += patch.vertices.len() - patch.vertex_inside_count;
                Some(*offset)
            }))
            .collect::<Vec<_>>();
        let occurrence_count = *occurrence_offsets.last().unwrap();

        // Local vertex index of each occurrence
        let mut occurrence_local_vertex = Vec::new();
        par_extend_by_offsets(
            &mut occurrence_local_vertex,
            &occurrence_offsets,
            |patch_idx| {
                surface_patches[patch_idx]
                    .vertex_inside_flags
                    .iter()
                    .enumerate()
                    .filter_map(|(i, is_interior)| (!is_interior).then_some(i))
            },
        );

        // Sort the occurrences by their edge (and by their position for occurrences of the same edge)
        let mut sorted_occurrences = Vec::new();
        par_extend_by_offsets(&mut sorted_occurrences, &occurrence_offsets, |patch_idx| {
            let offset = occurrence_offsets[patch_idx];
            // For each exterior vertex there is a corresponding globalized edge index
            surface_patches[patch_idx]
                .exterior_vertex_edge_indices
                .iter()
                .copied()
                .enumerate()
                .map(move |(k, edge_index)| (edge_index, offset + k))
        });
        sorted_occurrences.par_sort_unstable();

        // First occurrence of the edge of each occurrence
        let mut first_occurrence = vec![0; occurrence_count];
        let mut group_first = 0;
        for (i, &(edge_index, occurrence)) in sorted_occurrences.iter().enumerate() {
            if i == 0 || sorted_occurrences[i - 1].0 != edge_index {
                group_first = occurrence;
            }
            first_occurrence[occurrence] = group_first;
        }
        drop(sorted_occurrences);

        // Assign global indices in visiting order (first occurrences always precede the others)
        let mut occurrence_global_index = vec![0; occurrence_count];
        for (patch_idx, patch) in surface_patches.iter().enumerate() {
            let local_to_global_vertex_mapping =
                &mut local_to_global_vertex_mappings[mapping_of_patch(patch_idx)];
            for occurrence in occurrence_offsets[patch_idx]..occurrence_offsets[patch_idx + 1] {
                let local_vertex = occurrence_local_vertex[occurrence];
                let first = first_occurrence[occurrence];
                let global_index = if first == occurrence {
                    // Exterior vertices come after all interior vertices in the mesh
                    vertices.push(patch.vertices[local_vertex]);
                    vertices.len() - 1
                } else {
                    occurrence_global_index[first]
                };
                occurrence_global_index[occurrence] = global_index;
                local_to_global_vertex_mapping[local_vertex] = global_index;
            }
        }
    }

    {
        profile!("copy exterior tris");

        // Insert the exterior triangles in patch order
        let exterior_tri_offsets = std::iter::once(0)
            .chain(surface_patches.iter().scan(0, |offset, patch| {
                *offset += patch.triangles.len() - patch.triangle_inside_count;
                Some(*offset)
            }))
            .collect::<Vec<_>>();
        par_extend_by_offsets(&mut triangles, &exterior_tri_offsets, |patch_idx| {
            let patch = &surface_patches[patch_idx];
            let local_to_global_vertex_mapping =
                &local_to_global_vertex_mappings[mapping_of_patch(patch_idx)];
            patch
                .triangles
                .iter()
                .zip(patch.triangle_inside_flags.iter())
                // Skip all interior triangles
                .filter_map(|(tri, is_interior)| (!is_interior).then_some(tri))
                .map(|tri| {
                    tri.map(|local_vert| local_to_global_vertex_mapping[local_vert as usize])
                })
        });
    }

    drop(surface_patches);
    {
        profile!("free surface patches");
        // The storages consist of large allocations, which are freed faster in parallel on Windows
        patches.storages.into_par_iter().for_each(drop);
    }

    TriMesh3d {
        vertices,
        triangles,
    }
}

pub(crate) mod subdomain_classification {
    use super::*;

    /// Trait for assignment of particles to their subdomains
    ///
    /// The classification has to be deterministic: classifying the same particle with the same subdomain
    /// grid and margin has to result in the same subdomains on every call and for every instance of the
    /// classifier. `decomposition_dense` counts the particles per subdomain in a first pass and writes
    /// them in a second pass, it panics if the classifications of the two passes differ.
    pub trait ParticleToSubdomainClassifier<I: Index, R: Real> {
        /// Constructs a new classifier of this type
        fn new() -> Self;
        /// Classifies a particle into all subdomains it belongs to
        fn classify_particle(
            &mut self,
            particle: &Vector3<R>,
            subdomain_grid: &UniformCartesianCubeGrid3d<I, R>,
            ghost_particle_margin: R,
        );
        /// Returns the number of subdomains that were assigned to a particle in the last call to `classify_particle`
        fn len(&self) -> usize;
        /// Returns the `i`-th subdomain assigned to a particle in the last call to `classify_particle`
        fn get(&self, i: usize) -> I;
    }

    /// Classifier that assign a particle to its "owning" subdomain and all subdomains where it's a ghost particle
    pub struct GhostMarginClassifier<I: Index> {
        subdomains: Vec<I>,
    }

    impl<I: Index, R: Real> ParticleToSubdomainClassifier<I, R> for GhostMarginClassifier<I> {
        fn new() -> Self {
            GhostMarginClassifier {
                subdomains: Vec::with_capacity(27),
            }
        }

        fn classify_particle(
            &mut self,
            particle: &Vector3<R>,
            subdomain_grid: &UniformCartesianCubeGrid3d<I, R>,
            ghost_particle_margin: R,
        ) {
            self.subdomains.clear();
            ghost_particle_classification(
                particle,
                subdomain_grid,
                ghost_particle_margin,
                &mut self.subdomains,
            )
        }

        #[inline(always)]
        fn len(&self) -> usize {
            self.subdomains.len()
        }

        #[inline(always)]
        fn get(&self, i: usize) -> I {
            self.subdomains[i]
        }
    }

    /// Assigns a particle into the subdomain that contains it and all subdomains where it's a ghost particle.
    fn ghost_particle_classification<I: Index, R: Real>(
        particle: &Vector3<R>,
        subdomain_grid: &UniformCartesianCubeGrid3d<I, R>,
        ghost_particle_margin: R,
        subdomains: &mut Vec<I>,
    ) {
        // Find the owning subdomain of the particle
        let subdomain_ijk = subdomain_grid.enclosing_cell(particle);
        // Make sure particle is part of computational domain
        if subdomain_grid.get_cell(subdomain_ijk).is_none() {
            // TODO: When/why does this occur?
            return;
        }

        let dx = subdomain_grid.cell_size();

        // The number of subdomains that have to be checked in each direction
        let subdomain_radius = I::from((ghost_particle_margin / dx).ceil())
            .and_then(|i| i.to_i32())
            .expect(
                "ghost particle margin relative to subdomains has to fit in index type and i32",
            );

        // Get corner points spanning the owning subdomain
        let subdomain_aabb = subdomain_grid.cell_aabb(
            &subdomain_grid
                .get_cell(subdomain_ijk)
                .expect("Subdomain has to be part of grid"),
        );
        let min_corner = subdomain_aabb.min();
        let max_corner = subdomain_aabb.max();

        // Checks whether the current particle is within the ghost particle margin of the half plane reached by the given step and along an axis
        let is_in_ghost_margin_single_dim = |step: i32, axis: usize| -> bool {
            let step_offset_real = R::from(step.abs() - 1).unwrap();
            if step > 0 {
                ((max_corner[axis] + step_offset_real * dx) - particle[axis])
                    < ghost_particle_margin
            } else if step < 0 {
                (particle[axis] - (min_corner[axis] - step_offset_real * dx))
                    < ghost_particle_margin
            } else {
                // step == 0
                true
            }
        };

        // Checks whether the current particle is within the ghost particle margin of the neighbor subdomain reached by the given steps
        let is_in_ghost_margin = |x_step: i32, y_step: i32, z_step: i32| -> bool {
            is_in_ghost_margin_single_dim(x_step, 0)
                && is_in_ghost_margin_single_dim(y_step, 1)
                && is_in_ghost_margin_single_dim(z_step, 2)
        };

        let checked_apply_step = |index: I, step: i32| -> Option<I> {
            let direction = if step > 0 {
                Some(Direction::Positive)
            } else if step < 0 {
                Some(Direction::Negative)
            } else {
                None
            };
            direction
                .map(|d| d.checked_apply_step(index, I::from(step.abs()).unwrap()))
                .unwrap_or(Some(index))
        };

        let checked_apply_step_ijk =
            |ijk: [I; 3], x_step: i32, y_step: i32, z_step: i32| -> Option<[I; 3]> {
                Some([
                    checked_apply_step(ijk[0], x_step)?,
                    checked_apply_step(ijk[1], y_step)?,
                    checked_apply_step(ijk[2], z_step)?,
                ])
            };

        if subdomain_radius == 1 {
            // Only the direct neighbors can be reached: determine the steps per axis for which the particle
            // is in the ghost margin first, then visit the same subdomains in the same order as below
            let steps_in_margin = |axis: usize| {
                [-1, 0, 1].map(|step| is_in_ghost_margin_single_dim(step, axis).then_some(step))
            };
            let [x_steps, y_steps, z_steps] = [0, 1, 2].map(steps_in_margin);
            for i in x_steps.into_iter().flatten() {
                for j in y_steps.into_iter().flatten() {
                    for k in z_steps.into_iter().flatten() {
                        if let Some(neighbor_subdomain_ijk) =
                            checked_apply_step_ijk(subdomain_ijk, i, j, k)
                            && let Some(cell) = subdomain_grid.get_cell(neighbor_subdomain_ijk)
                        {
                            subdomains.push(subdomain_grid.flatten_cell_index(&cell));
                        }
                    }
                }
            }
            return;
        }

        let r = subdomain_radius;
        for i in -r..=r {
            for j in -r..=r {
                for k in -r..=r {
                    // Check if the particle is in the ghost particle margin of the subdomain i,j,k
                    let in_ghost_margin = is_in_ghost_margin(i, j, k);

                    if in_ghost_margin
                        && let Some(neighbor_subdomain_ijk) =
                            checked_apply_step_ijk(subdomain_ijk, i, j, k)
                        && let Some(cell) = subdomain_grid.get_cell(neighbor_subdomain_ijk)
                    {
                        subdomains.push(subdomain_grid.flatten_cell_index(&cell));
                    }
                }
            }
        }
    }
}

pub(crate) mod debug {
    use super::*;

    /// Prints statistics of the given list of subdomains
    #[allow(unused)]
    pub(crate) fn subdomain_stats<I: Index, R: Real>(
        parameters: &ParametersSubdomainGrid<I, R>,
        particles: &[Vector3<R>],
        subdomains: &Subdomains<I>,
    ) {
        profile!("subdomain stats");
        info!("Statistics");

        let per_subdomain_particle_count = subdomains
            .per_subdomain_particles
            .iter()
            .map(|p| p.len())
            .collect::<Vec<_>>();

        info!(
            "Occupied subdomains: {}",
            per_subdomain_particle_count.len()
        );

        /*
        info!("Printing subdomain particle counts:");
        for subdomain in subdomains.per_subdomain_particles.iter() {
            info!("{}", subdomain.lock().len());
        }
        */

        info!("Smallest Subdomains:");
        for i in 0..11 {
            let c = per_subdomain_particle_count
                .iter()
                .copied()
                .filter(|c| *c == i)
                .count();

            info!(
                "Number of subdomains with {} particles: {} ({:.2}% of number of subdomains)",
                i,
                c,
                (c as f64 / per_subdomain_particle_count.len() as f64) * 100.0
            );
        }

        info!("Other stats:");
        for n in [10, 50, 100, 500, 1000, 2000, 10000] {
            let c = per_subdomain_particle_count
                .iter()
                .copied()
                .filter(|c| *c <= n)
                .count();

            info!(
                "Number of subdomains with {} or fewer particles: {} ({:.2}% of number of subdomains)",
                n,
                c,
                (c as f64 / per_subdomain_particle_count.len() as f64) * 100.0
            );
        }

        {
            let mut per_subdomain_particle_count = per_subdomain_particle_count.clone();
            per_subdomain_particle_count.sort();

            {
                let largest_subdomain_particle_count =
                    per_subdomain_particle_count[per_subdomain_particle_count.len() - 1];
                info!("Largest subdomain has {largest_subdomain_particle_count} particles");

                for f in [0.95, 0.9, 0.8, 0.75, 0.5, 0.1] {
                    let c = per_subdomain_particle_count
                        .iter()
                        .copied()
                        .filter(|c| *c >= (f * largest_subdomain_particle_count as f64) as usize)
                        .count();

                    let n = per_subdomain_particle_count
                        .iter()
                        .copied()
                        .filter(|c| *c >= (f * largest_subdomain_particle_count as f64) as usize)
                        .sum::<usize>();

                    info!(
                        "Number of subdomains with {} or more particles ({}% of largest subdomain): {} ({:.2}% of number of subdomains), in sum {} particles ({:.2}% of all particles)",
                        (f * largest_subdomain_particle_count as f64) as usize,
                        f * 100.0,
                        c,
                        (c as f64 / per_subdomain_particle_count.len() as f64) * 100.0,
                        n,
                        100.0 * (n as f64 / particles.len() as f64)
                    );
                }
            }

            info!("Largest subdomains:");
            for i in 0..10 {
                if let Some(&count) =
                    per_subdomain_particle_count.get(per_subdomain_particle_count.len() - 1 - i)
                {
                    info!(
                        "{} particles ({:.2}% of all particles)",
                        count,
                        100.0 * (count as f64 / particles.len() as f64)
                    );
                }
            }
        }
    }

    #[allow(unused)]
    pub(crate) fn subdomains_to_hexmesh<I: Index, R: Real>(
        parameters: &ParametersSubdomainGrid<I, R>,
        subdomains: &Subdomains<I>,
    ) -> HexMesh3d<R> {
        let mut hexmesh = HexMesh3d::default();
        let subdomain_grid = &parameters.subdomain_grid;

        // Loop over all non-empty subdomains
        for &flat_subdomain_idx in &subdomains.flat_subdomain_indices {
            let subdomain_ijk = subdomain_grid
                .try_unflatten_cell_index(flat_subdomain_idx as I)
                .unwrap();
            let [i, j, k] = *subdomain_ijk.index();

            let vertex_offset = hexmesh.vertices.len();

            {
                let mut push_vertex = |abc: [i8; 3]| {
                    let [a, b, c] = abc;
                    hexmesh.vertices.push(
                        subdomain_grid.point_coordinates(
                            &subdomain_grid
                                .get_point([
                                    i + I::from(a).unwrap(),
                                    j + I::from(b).unwrap(),
                                    k + I::from(c).unwrap(),
                                ])
                                .unwrap(),
                        ),
                    );
                };

                push_vertex([0, 0, 0]);
                push_vertex([1, 0, 0]);
                push_vertex([1, 1, 0]);
                push_vertex([0, 1, 0]);
                push_vertex([0, 0, 1]);
                push_vertex([1, 0, 1]);
                push_vertex([1, 1, 1]);
                push_vertex([0, 1, 1]);
            }

            hexmesh.cells.push([
                vertex_offset,
                vertex_offset + 1,
                vertex_offset + 2,
                vertex_offset + 3,
                vertex_offset + 4,
                vertex_offset + 5,
                vertex_offset + 6,
                vertex_offset + 7,
            ]);
        }

        hexmesh
    }

    /// Counts subdomains with only ghost particles and no particles in interior
    #[allow(unused)]
    pub(crate) fn count_no_owned_particles_subdomains<I: Index, R: Real>(
        parameters: &ParametersSubdomainGrid<I, R>,
        particles: &[Vector3<R>],
        subdomains: &Subdomains<I>,
    ) -> usize {
        profile!(parent, "count_no_owned_particles_subdomains");

        let no_owned_particles_counter = AtomicUsize::new(0);

        subdomains
            .flat_subdomain_indices
            .par_iter()
            .copied()
            .zip(subdomains.per_subdomain_particles.par_iter())
            .for_each(|(flat_subdomain_idx, subdomain_particle_indices)| {
                profile!("inner subdomain_tasks", parent = parent);

                let flat_subdomain_idx: I = flat_subdomain_idx;
                let subdomain_particle_indices: &[usize] = subdomain_particle_indices;

                // Collect all particle positions of this subdomain
                let subdomain_particles = subdomain_particle_indices
                    .iter()
                    .copied()
                    .map(|idx| particles[idx])
                    .collect::<Vec<_>>();

                // Get the cell index and AABB of the subdomain
                let subdomain_idx = parameters
                    .subdomain_grid
                    .try_unflatten_cell_index(flat_subdomain_idx)
                    .expect("Subdomain cell does not exist");
                let subdomain_aabb = parameters.subdomain_grid.cell_aabb(&subdomain_idx);

                // Count the number of owned (non-ghost particles) of this domain
                let non_ghost_particle_count = subdomain_particles
                    .iter()
                    .filter(|p| subdomain_aabb.contains_point(*p))
                    .count();
                if non_ghost_particle_count == 0 {
                    no_owned_particles_counter.fetch_add(1, Ordering::AcqRel);
                }
            });

        no_owned_particles_counter.into_inner()
    }
}

/// Performs integer division and rounds the result up if there is a remainder
fn int_ceil_div<T: Integer + Copy>(numerator: T, denominator: T) -> T {
    numerator / denominator + (numerator % denominator).min(T::one())
}

/// Gathers particle related data from global storage to subdomain storage
fn gather_subdomain_data<T: Copy>(
    global_data: &[T],
    subdomain_particle_indices: &[usize],
    subdomain_data: &mut Vec<T>,
) {
    subdomain_data.clear();
    reserve_total(subdomain_data, subdomain_particle_indices.len());
    subdomain_data.extend(
        subdomain_particle_indices
            .iter()
            .copied()
            .map(|idx| global_data[idx]),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::TestRng;

    /// Slices of all sizes (empty, small, larger than a chunk) are stored and returned unchanged
    #[test]
    fn test_chunked_storage() {
        let mut storage = ChunkedStorage::<u64>::default();
        let chunk_len = ChunkedStorage::<u64>::CHUNK_BYTES / size_of::<u64>();
        let lens = [0, 3, chunk_len - 2, 5, 0, 2 * chunk_len + 1, 1, chunk_len];
        let data = lens
            .iter()
            .enumerate()
            .map(|(i, &len)| {
                (0..len as u64)
                    .map(|v| v * 31 + i as u64)
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let slices = data.iter().map(|d| storage.push(d)).collect::<Vec<_>>();
        for (d, &slice) in data.iter().zip(&slices) {
            assert_eq!(storage.get(slice), d.as_slice());
        }
        // A slice that does not fit into the current chunk starts a new one (no chunk grows beyond its capacity)
        assert!(storage.chunks.iter().all(|c| c.len() <= c.capacity()));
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

    /// Values of both sizes are stored and returned bit for bit
    #[test]
    fn test_concurrent_reals() {
        fn check<R: Real>(values: &[R]) {
            let reals = ConcurrentReals::<R>::zeroed(values.len() + 1);
            values
                .par_iter()
                .enumerate()
                .for_each(|(i, &v)| reals.store(i, v));
            let mut expected = values.to_vec();
            expected.push(R::zero());
            assert!(
                reals
                    .into_vec()
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_f64().unwrap().to_bits() == b.to_f64().unwrap().to_bits())
            );
        }
        check::<f32>(&[1.5, -0.0, f32::MAX, 1e-40]);
        check::<f64>(&[1.5, -0.0, f64::MAX, 1e-310]);
    }

    /// The decomposition with dense counters has to produce the same subdomains as the decomposition
    /// with hash maps (sorted by flat index, with the particles sorted by index), for any number of chunks
    #[test]
    fn test_decomposition_dense_identical_to_sparse() {
        let particle_radius = 0.025_f32;
        // Particles in random order
        let mut rng = TestRng::new(1234);
        let mut random = || rng.next_f32();
        let particles: Vec<Vector3<f32>> = (0..20000)
            .map(|_| Vector3::new(random(), random(), random()) * 1.5)
            .collect();

        // Subdomains of 8 cubes: the ghost margin reaches only the direct neighbors, with 3 cubes also the next ones
        for subdomain_num_cubes_per_dim in [8, 3] {
            let mut parameters = Parameters::new_relative(particle_radius, 4.0, 1.0);
            parameters.spatial_decomposition =
                SpatialDecomposition::UniformGrid(crate::GridDecompositionParameters {
                    subdomain_num_cubes_per_dim,
                    auto_disable: false,
                });
            let output_surface = SurfaceReconstruction::<i64, f32> {
                grid: crate::grid_for_reconstruction(
                    &particles,
                    parameters.particle_radius,
                    parameters.compact_support_radius,
                    parameters.cube_size,
                    None,
                    true,
                )
                .unwrap(),
                ..Default::default()
            };
            let parameters =
                initialize_parameters(&parameters, &particles, &output_surface).unwrap();
            let num_subdomains = parameters
                .subdomain_grid
                .cells_per_dim()
                .iter()
                .product::<i64>() as usize;

            let sparse = decomposition_sparse::<
                i64,
                f32,
                subdomain_classification::GhostMarginClassifier<i64>,
            >(&parameters, &particles);
            assert!(sparse.flat_subdomain_indices.len() > 100);
            assert!(
                sparse
                    .per_subdomain_particles
                    .iter()
                    .map(<[usize]>::len)
                    .sum::<usize>()
                    > 2 * particles.len(),
                "test should cover ghost particles"
            );

            for num_chunks in [1, 7, 64] {
                let dense = decomposition_dense::<
                    i64,
                    f32,
                    subdomain_classification::GhostMarginClassifier<i64>,
                >(&parameters, &particles, num_subdomains, num_chunks);
                assert_eq!(dense.flat_subdomain_indices, sparse.flat_subdomain_indices);
                assert_eq!(
                    dense.per_subdomain_particles,
                    sparse.per_subdomain_particles
                );
            }
        }
    }

    /// Reconstructs the surface patches of random particles with small subdomains and checks that all
    /// subdomains sharing a boundary vertex compute bit-identical positions for it, so that the stitched
    /// mesh does not depend on which copy of the vertex is kept (see [consistency at subdomain boundaries](crate::dense_subdomains#consistency-at-subdomain-boundaries))
    fn check_boundary_vertices_identical<R: Real>(enable_simd: bool) {
        let particle_radius = R::from_f64(0.025).unwrap();
        let mut rng = TestRng::new(4321);
        let mut random = || R::from_f64(rng.next_f32() as f64 * 1.5).unwrap();
        let particles: Vec<Vector3<R>> = (0..10000)
            .map(|_| Vector3::new(random(), random(), random()))
            .collect();

        for subdomain_num_cubes_per_dim in [8, 3] {
            let mut parameters = Parameters::new_relative(
                particle_radius,
                R::from_f64(4.0).unwrap(),
                R::from_f64(0.75).unwrap(),
            );
            parameters.enable_simd = enable_simd;
            parameters.spatial_decomposition =
                SpatialDecomposition::UniformGrid(crate::GridDecompositionParameters {
                    subdomain_num_cubes_per_dim,
                    auto_disable: false,
                });
            let output_surface = SurfaceReconstruction::<i64, R> {
                grid: crate::grid_for_reconstruction(
                    &particles,
                    parameters.particle_radius,
                    parameters.compact_support_radius,
                    parameters.cube_size,
                    None,
                    true,
                )
                .unwrap(),
                ..Default::default()
            };
            let parameters =
                initialize_parameters(&parameters, &particles, &output_surface).unwrap();

            let subdomains = decomposition::<
                i64,
                R,
                subdomain_classification::GhostMarginClassifier<i64>,
            >(&parameters, &particles)
            .unwrap();
            let densities = compute_global_densities_and_neighbors(
                &parameters,
                &particles,
                &subdomains,
                enable_simd,
            )
            .densities;
            let patches = reconstruct_subdomains(
                &parameters,
                &particles,
                &densities,
                &subdomains,
                enable_simd,
            );

            // All occurrences of exterior vertices sorted by their globalized edge
            let mut occurrences = patches
                .patches()
                .iter()
                .flat_map(|patch| {
                    patch
                        .vertex_inside_flags
                        .iter()
                        .enumerate()
                        .filter(|&(_, is_interior)| !is_interior)
                        .zip(patch.exterior_vertex_edge_indices.iter())
                        .map(|((v, _), edge)| (*edge, patch.vertices[v]))
                })
                .collect::<Vec<_>>();
            occurrences.sort_by_key(|a| a.0);

            let mut num_shared = 0;
            for pair in occurrences.windows(2) {
                if pair[0].0 == pair[1].0 {
                    num_shared += 1;
                    assert_eq!(
                        pair[0].1, pair[1].1,
                        "subdomains computed different positions for a shared boundary vertex"
                    );
                }
            }
            assert!(
                num_shared > 1000,
                "test should cover many shared boundary vertices"
            );
        }
    }

    #[test]
    fn test_boundary_vertices_identical_f32() {
        utils::simd_support_for_tests("test_boundary_vertices_identical_f32");
        check_boundary_vertices_identical::<f32>(false);
        check_boundary_vertices_identical::<f32>(true);
    }

    #[test]
    fn test_boundary_vertices_identical_f64() {
        check_boundary_vertices_identical::<f64>(false);
    }

    /// The flat edge indices and the corner order of the bit-based triangulation of dense subdomains have to
    /// match the local numbering of the cell points and edges of the grid
    #[test]
    fn test_cell_local_edge_origins() {
        let grid = UniformCartesianCubeGrid3d::<i64, f32>::new(
            &Vector3::new(0.3, -1.2, 0.5),
            &[4, 5, 7],
            0.1,
        )
        .unwrap();
        let [_, py, pz] = grid.points_per_dim().map(|n| n as usize);
        let local_edge_offsets = CELL_LOCAL_EDGE_ORIGINS
            .map(|(coords, axis)| (coords[0] * py * pz + coords[1] * pz + coords[2]) * 3 + axis);
        // Local point order of the corners assumed for the inside bits of the cells (rows `(i, j)`,
        // `(i + 1, j)`, `(i + 1, j + 1)`, `(i, j + 1)` at `k` and `k + 1`)
        let corner_offsets = [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ];

        for flat_cell_idx in 0..grid.cells_per_dim().iter().product::<i64>() {
            let cell = grid.try_unflatten_cell_index(flat_cell_idx).unwrap();
            let first_point = grid.flatten_point_index(&cell.global_point_index_of(0).unwrap());
            for (c, offset) in corner_offsets.iter().enumerate() {
                let point = cell.global_point_index_of(c).unwrap();
                let expected = [0, 1, 2].map(|d| cell.index()[d] + offset[d]);
                assert_eq!(
                    point.index(),
                    &expected,
                    "corner {c} of cell {flat_cell_idx}"
                );
            }
            for (local_edge, offset) in local_edge_offsets.iter().enumerate() {
                let edge = cell.global_edge_index_of(local_edge).unwrap();
                let flat_edge_idx =
                    grid.flatten_point_index(edge.origin()) as usize * 3 + edge.axis().dim();
                assert_eq!(
                    3 * first_point as usize + offset,
                    flat_edge_idx,
                    "edge {local_edge} of cell {flat_cell_idx}"
                );
            }
        }
    }

    /// Compares the dense level-set evaluation with the sparse evaluation of the same subdomain bit for bit
    ///
    /// The sparse evaluation visits every grid point of the influence AABB of every particle and evaluates the
    /// kernel per point with the same operations (and rounding) as the dense SIMD loops. It therefore also
    /// serves as a plain reference for the optimizations of the dense loops (skipped planes and rows,
    /// the conservative ranges of the rows of a plane, the full vectors extending beyond the rows, the scalar
    /// fallback at the end of the grid and the rows evaluated without the inner term of the kernel).
    ///
    /// Returns the dense level-set values.
    fn check_sparse_level_set_identical_to_dense(
        cube_size_factor: f32,
        cubes_per_subdomain: i64,
        subdomain_ijk: [i64; 3],
        global_min: Vector3<f32>,
        seed: u64,
    ) -> Vec<f32> {
        let particle_radius = 0.011_f32;
        let compact_support_radius = 4.0 * particle_radius;
        let cube_size = cube_size_factor * particle_radius;

        // Global grid with one more subdomain per dimension than needed for the subdomain (and at least three)
        let global_mc_grid = UniformCartesianCubeGrid3d::<GlobalIndex, f32>::new(
            &global_min,
            &subdomain_ijk.map(|i| (i + 2).max(3) * cubes_per_subdomain),
            cube_size,
        )
        .unwrap();
        let subdomain_min = global_min
            + Vector3::from(subdomain_ijk.map(|i| (i * cubes_per_subdomain) as f32 * cube_size));
        let mc_grid = UniformCartesianCubeGrid3d::<i64, f32>::new(
            &subdomain_min,
            &[cubes_per_subdomain; 3],
            cube_size,
        )
        .unwrap();

        // Jittered particles covering the subdomain and its margin (about five particles per kernel
        // support volume), plus particles around the last grid point of the subdomain, so that the
        // rows at the end of the level-set grid are updated
        let extent = cubes_per_subdomain as f32 * cube_size;
        let margin_extent = extent + 2.0 * compact_support_radius;
        // (no `powi` in the setup: it is not guaranteed to round the same way in debug and release builds,
        // which would change the inputs of `test_simd_level_set_identical_across_architectures`)
        let support_volume = 4.0 / 3.0
            * std::f32::consts::PI
            * (compact_support_radius * compact_support_radius * compact_support_radius);
        let num_particles = (5.0 * (margin_extent * margin_extent * margin_extent) / support_volume)
            .ceil() as usize;
        let mut rng = TestRng::new(seed);
        let mut random = || rng.next_f32();
        let mut particles: Vec<Vector3<f32>> = (0..num_particles)
            .map(|_| {
                subdomain_min + Vector3::new(random(), random(), random()) * margin_extent
                    - Vector3::repeat(compact_support_radius)
            })
            .collect();
        let subdomain_max = subdomain_min + Vector3::repeat(extent);
        particles.extend((0..20).map(|_| {
            subdomain_max
                + (Vector3::new(random(), random(), random()) * 2.0 - Vector3::repeat(1.0))
                    * cube_size
        }));
        let densities: Vec<f32> = (0..particles.len())
            .map(|_| 900.0 + 200.0 * random())
            .collect();
        let particle_rest_mass = 4.0 / 3.0
            * std::f32::consts::PI
            * (particle_radius * particle_radius * particle_radius)
            * 1000.0;

        let kernel = CubicSplineKernel::new(compact_support_radius);
        let cube_radius = (compact_support_radius / cube_size).ceil() as i64;
        let squared_support_with_margin = compact_support_radius * compact_support_radius * 1.01;
        let num_points = ((cubes_per_subdomain + 1) as usize).pow(3);

        let params = DensityGridLoopParameters {
            subdomain_mc_grid: &mc_grid,
            subdomain_ijk,
            global_mc_grid: &global_mc_grid,
            cube_radius,
            squared_support_with_margin,
            particle_rest_mass,
        };

        let mut dense = vec![0.0_f32; num_points];
        density_grid_loop_auto(&mut dense, &particles, &densities, &params, &kernel);

        let mut sparse = vec![0.0_f32; num_points];
        let mut index_cache = Vec::new();
        density_grid_loop_sparse_auto(
            &mut sparse,
            &mut index_cache,
            &particles,
            &densities,
            &params,
            0.6,
            &kernel,
        );

        let config = format!(
            "cube size {cube_size_factor} particle radii, {cubes_per_subdomain} cubes per subdomain, subdomain {subdomain_ijk:?}"
        );
        assert!(
            dense.iter().filter(|&&v| v > 0.0).count() > num_points * 9 / 10,
            "test should cover most grid points ({config})"
        );
        assert!(
            dense[num_points - 1] > 0.0,
            "test should cover the last grid point ({config})"
        );
        for (i, (d, s)) in dense.iter().zip(sparse.iter()).enumerate() {
            assert_eq!(
                d.to_bits(),
                s.to_bits(),
                "level-set values differ at grid point {i}: dense {d}, sparse {s} ({config})"
            );
        }
        dense
    }

    /// The sparse level-set evaluation has to produce bit-identical values to the dense evaluation
    /// (with SIMD if supported), so that neighboring dense and sparse subdomains agree on their boundary
    /// (see [consistency at subdomain boundaries](crate::dense_subdomains#consistency-at-subdomain-boundaries)).
    /// Covers several cube sizes (rows of one to several SIMD vectors), numbers of grid points per row that
    /// are not multiples of the vector widths, subdomains far from the origin and subdomains with large
    /// global grid indices (where the range computation of the rows has the largest rounding errors).
    #[test]
    fn test_sparse_level_set_identical_to_dense() {
        // Without SIMD support, only the scalar evaluations are compared
        utils::simd_support_for_tests("test_sparse_level_set_identical_to_dense");
        let near_origin = Vector3::new(-0.31_f32, 0.17, -1.03);
        let far_from_origin = Vector3::new(95.7_f32, -48.3, 12.1);
        let mut seed = 4242;
        for cube_size_factor in [0.5, 0.75, 1.0, 1.5] {
            for cubes_per_subdomain in [16, 13] {
                for (subdomain_ijk, global_min) in
                    [([1, 1, 1], near_origin), ([2, 0, 1], far_from_origin)]
                {
                    check_sparse_level_set_identical_to_dense(
                        cube_size_factor,
                        cubes_per_subdomain,
                        subdomain_ijk,
                        global_min,
                        seed,
                    );
                    seed += 1;
                }
            }
        }
        for cube_size_factor in [0.5, 0.75, 1.5] {
            for subdomain_ijk in [[7000, 3, 20], [5, 20_000, 9], [2, 1, 70_000]] {
                check_sparse_level_set_identical_to_dense(
                    cube_size_factor,
                    13,
                    subdomain_ijk,
                    near_origin,
                    seed,
                );
                seed += 1;
            }
        }
    }

    /// The dense SIMD level-set evaluations (NEON on aarch64, AVX2 on x86) have to compute the same values
    /// on all architectures, compared with a hash of the values computed on one of them
    ///
    /// Together with the scalar parts of the reconstruction, this makes the meshes of the default `f32`
    /// reconstruction (with SIMD) identical on aarch64 and on x86 with AVX2 and FMA. Without SIMD support,
    /// the scalar loops compute different values (by rounding) and the test is skipped.
    #[test]
    fn test_simd_level_set_identical_across_architectures() {
        if utils::simd_support_for_tests("test_simd_level_set_identical_across_architectures")
            .is_none()
        {
            return;
        }
        let mut all_values = Vec::new();
        let mut seed = 77;
        for cube_size_factor in [0.75, 1.5] {
            for (subdomain_ijk, global_min) in [
                ([1, 1, 1], Vector3::new(-0.31_f32, 0.17, -1.03)),
                ([2, 0, 1], Vector3::new(95.7_f32, -48.3, 12.1)),
                ([7000, 3, 20], Vector3::new(-0.31_f32, 0.17, -1.03)),
            ] {
                let values = check_sparse_level_set_identical_to_dense(
                    cube_size_factor,
                    13,
                    subdomain_ijk,
                    global_min,
                    seed,
                );
                all_values.extend(values);
                seed += 1;
            }
        }
        // Computed with NEON on aarch64 (Apple M5 Pro) and checked with AVX2 on x86_64 (AMD Ryzen 9 5950X)
        assert_eq!(
            utils::hash_f32_values(&all_values),
            0x73cc_1183_6101_1b0a,
            "the SIMD level-set values differ from the values computed on other architectures"
        );
    }
}
