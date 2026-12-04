//! Functions for post-processing of surface meshes (decimation, smoothing, etc.)

use crate::halfedge_mesh::{CollapseAccess, HalfEdgeTriMesh, IllegalHalfEdgeCollapse};
use crate::mesh::{
    Mesh3d, MixedTriQuadMesh3d, TriMesh3d, TriMesh3dExt, TriangleOrQuadCell,
    VertexVertexConnectivity,
};
use crate::topology::{Axis, DirectedAxis, Direction};
use crate::uniform_grid::UniformCartesianCubeGrid3d;
use crate::utils::{UnsafeSlice, par_true_indices};
use crate::{Index, MapType, Real, SetType, profile};
use log::{debug, info, warn};
use nalgebra::Vector3;
use rayon::prelude::*;
use std::ops::IndexMut;

/// Laplacian Smoothing with feature weights
///
/// Move each vertex towards the mean position of its neighbors.
/// Factor beta in \[0;1] proportional to the amount of smoothing (for beta=1 each vertex is placed at the mean position).
/// Additionally, feature weights can be specified to apply a varying amount of smoothing over the mesh.
///
/// The vertex connectivity (e.g. from [`Mesh3d::vertex_vertex_connectivity`] or returned by [`marching_cubes_cleanup`])
/// and the weights need one entry per vertex of the mesh, panics otherwise.
pub fn par_laplacian_smoothing_inplace<R: Real>(
    mesh: &mut TriMesh3d<R>,
    vertex_connectivity: &VertexVertexConnectivity,
    iterations: usize,
    beta: R,
    weights: &[R],
) {
    profile!("laplacian_smoothing");
    assert_eq!(
        vertex_connectivity.len(),
        mesh.vertices.len(),
        "the vertex connectivity has to contain one entry per vertex of the mesh"
    );
    assert_eq!(
        weights.len(),
        mesh.vertices.len(),
        "there has to be one smoothing weight per vertex of the mesh"
    );

    if iterations == 0 {
        return;
    }
    // Every iteration reads the positions from one buffer and writes the new positions into the other
    // one (both initially contain the input positions). The buffers alternate such that the last iteration
    // writes into the vertices of the mesh, so that the mesh keeps its storage (e.g. for views of it in
    // the Python bindings).
    let mut buffer = mesh.vertices.clone();

    for iteration in 0..iterations {
        profile!("laplacian_smoothing iter");

        let (output, vertex_buffer) = if (iterations - iteration) % 2 == 1 {
            (mesh.vertices.as_mut_slice(), buffer.as_slice())
        } else {
            (buffer.as_mut_slice(), mesh.vertices.as_slice())
        };

        output.par_iter_mut().enumerate().for_each(|(i, vertex_i)| {
            // Position of the vertex after the previous iteration
            let vertex_old = vertex_buffer[i];

            // Vertices without neighbors are not moved
            let neighbors = vertex_connectivity.neighbors(i);
            if neighbors.is_empty() {
                *vertex_i = vertex_old;
                return;
            }

            // Compute mean position of neighboring vertices
            let mut vertex_sum = Vector3::zeros();
            for &j in neighbors {
                vertex_sum += vertex_buffer[j as usize];
            }
            vertex_sum /= R::from_usize(neighbors.len()).unwrap();

            let beta_eff = beta * weights[i];
            *vertex_i = vertex_old.scale(R::one() - beta_eff) + vertex_sum.scale(beta_eff);
        });
    }
}

/// Laplacian smoothing of a normal field
///
/// Every iteration replaces each normal by the normalized sum of the normals of its neighbors. Zero
/// normals (e.g. of vertices without a defined normal) do not contribute to the sum, and if the sum is
/// zero (e.g. for vertices without neighbors), the smoothed normal is the zero vector.
///
/// The vertex connectivity needs one entry per normal (i.e. per vertex of the mesh), panics otherwise.
pub fn par_laplacian_smoothing_normals_inplace<R: Real>(
    normals: &mut [Vector3<R>],
    vertex_connectivity: &VertexVertexConnectivity,
    iterations: usize,
) {
    profile!("par_laplacian_smoothing_normals_inplace");
    assert_eq!(
        vertex_connectivity.len(),
        normals.len(),
        "the vertex connectivity has to contain one entry per normal"
    );

    let mut normals_buffer_vec = vec![Vector3::zeros(); normals.len()];
    let mut normals_old = normals_buffer_vec.as_mut_slice();
    let mut normals_smoothed = normals;

    let mut buffer_contains_output = false;
    for _ in 0..iterations {
        profile!("smoothing iteration");

        std::mem::swap(&mut normals_old, &mut normals_smoothed);
        buffer_contains_output = !buffer_contains_output;

        // After the first swap, normals_smoothed points to the temporary buffer which will be used
        // to store the smoothed normals below. This alternates every iteration.

        normals_smoothed
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, normal_i)| {
                *normal_i = Vector3::zeros();
                for &j in vertex_connectivity.neighbors(i) {
                    let normal_j = normals_old[j as usize];
                    *normal_i += normal_j;
                }
                // Sums of zero length stay zero instead of becoming NaN
                normal_i.try_normalize_mut(R::zero());
            });
    }

    if buffer_contains_output {
        // normals_smoothed points to temporary buffer, copy back to original slice
        normals_old.copy_from_slice(normals_smoothed);
    }
}

/// Mesh simplification designed for marching cubes surfaces meshes inspired by the "Compact Contouring"/"Mesh displacement" approach by Doug Moore and Joe Warren
///
/// See Moore and Warren: ["Mesh Displacement: An Improved Contouring Method for Trivariate Data"](https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.49.5214&rep=rep1&type=pdf) (1991)
/// or Moore and Warren: "Compact Isocontours from Sampled Data" in "Graphics Gems III" (1992).
///
/// Returns the vertex-vertex connectivity of the simplified mesh.
///
/// Iterations with many collapse candidates perform their collapses in parallel in spatial blocks of the grid,
/// smaller ones sequentially in index order. The result is deterministic and does not depend on the number of
/// threads, but the parallel collapses are performed in a different order than the sequential ones, so for large
/// meshes the result differs slightly from a purely sequential cleanup.
pub fn marching_cubes_cleanup<I: Index, R: Real>(
    mesh: &mut TriMesh3d<R>,
    grid: &UniformCartesianCubeGrid3d<I, R>,
    max_rel_snap_distance: Option<R>,
    max_iter: usize,
    keep_vertices: bool,
) -> VertexVertexConnectivity {
    marching_cubes_cleanup_impl(
        mesh,
        grid,
        max_rel_snap_distance,
        max_iter,
        keep_vertices,
        Some(CleanupBlocks::default()),
    )
    .0
}

/// Spatial blocks for the parallel collapses of the [`marching_cubes_cleanup`]
///
/// The grid points are divided into cubic blocks of `block_size` points per axis. Every vertex belongs
/// to the block of its nearest grid point. The blocks are processed in eight phases (by the parity of
/// their block coordinates), in each phase all blocks run in parallel. A block processes its collapse
/// candidates in index order, as long as all affected vertices (the closed one-rings of the vertices
/// of the collapsed edges) lie in the block extended by `margin` grid points per side. Two blocks of
/// the same phase are at least one block apart, so their extended regions are disjoint if
/// `2 * margin <= block_size`. Candidates that would affect vertices further away are deferred to a
/// final sequential pass. As the neighbors of a marching cubes vertex have a nearest grid point at most
/// one grid point away per axis, a margin of two grid points avoids almost all deferrals.
#[derive(Copy, Clone, Debug)]
pub(crate) struct CleanupBlocks {
    /// Edge length of the blocks in grid points
    block_size: u32,
    /// Number of grid points by which the region of a block extends beyond the block on each side
    margin: u32,
    /// Iterations with fewer collapse candidates are performed sequentially
    min_candidates: usize,
}

impl Default for CleanupBlocks {
    fn default() -> Self {
        Self {
            block_size: 64,
            margin: 2,
            min_candidates: 16384,
        }
    }
}

/// Statistics of the [`marching_cubes_cleanup`] (for tests and logging)
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct CleanupStats {
    /// Number of candidates that were processed in parallel blocks
    parallel_candidates: usize,
    /// Number of candidates of the parallel blocks that were deferred to the sequential pass
    deferred_candidates: usize,
}

/// A block of the parallel cleanup with its collapse candidates
struct CleanupBlock {
    /// Block coordinates
    block: [u32; 3],
    /// Range of the candidates of the block in the sorted candidates
    candidates: std::ops::Range<usize>,
}

/// Implementation of [`marching_cubes_cleanup`], performs the collapses in parallel blocks if `blocks` is given
pub(crate) fn marching_cubes_cleanup_impl<I: Index, R: Real>(
    mesh: &mut TriMesh3d<R>,
    grid: &UniformCartesianCubeGrid3d<I, R>,
    max_rel_snap_distance: Option<R>,
    max_iter: usize,
    keep_vertices: bool,
    blocks: Option<CleanupBlocks>,
) -> (VertexVertexConnectivity, CleanupStats) {
    profile!("marching_cubes_cleanup");
    let mut stats = CleanupStats::default();

    let max_snap_distance_sq =
        max_rel_snap_distance.map(|factor| (factor * grid.cell_size()).powi(2));

    // The blocks of the parallel collapses use `u32` coordinates of the grid points, the collapses on
    // larger grids (e.g. with particles far away from the fluid) are performed sequentially
    let blocks = blocks.filter(|_| {
        grid.points_per_dim()
            .iter()
            .all(|n| n.to_u64().is_some_and(|n| n <= u64::from(u32::MAX)))
    });

    let nearest_grid_point = nearest_grid_points(&mesh.vertices, grid);

    let (tri_mesh, vertex_map) = {
        profile!("mesh displacement");
        let mut mesh = HalfEdgeTriMesh::from(std::mem::take(mesh));

        // Tracks per vertex how many collapsed vertices contributed to its position
        let mut vertex_sum_count = vec![1_usize; mesh.vertices.len()];
        // Buffer for vertices that should get collapsed
        let mut vertex_buffer = Vec::new();
        // Coordinates of the nearest grid points of all vertices (only computed if needed)
        let mut grid_point_coords = None;

        let displacement = Displacement {
            grid,
            nearest_grid_point: &nearest_grid_point,
            max_snap_distance_sq,
        };

        // Collapse candidates of the previous iteration
        let mut previous_candidates: Option<Vec<usize>> = None;

        for _ in 0..max_iter {
            profile!("mesh displacement iteration");

            // Only vertices with a neighbor that has the same nearest grid point can trigger a collapse.
            // This property cannot be gained during an iteration: a collapse of `w` into `u` only replaces
            // a neighbor `w` by `u` which has the same nearest grid point as `w`. Therefore, visiting only
            // these candidates (in the same order) gives exactly the same result as visiting all vertices.
            // For the same reason, the candidates of an iteration are a subset of the candidates of the
            // previous iteration, so only the first iteration has to check all vertices.
            let candidates = {
                profile!("find collapse candidates");
                let is_candidate = |v0: usize| {
                    mesh.is_valid_vertex(v0)
                        && mesh
                            .vertex_one_ring(v0)
                            .any(|v1| nearest_grid_point[v0] == nearest_grid_point[v1])
                };
                let new_candidates = match previous_candidates.take() {
                    None => {
                        let flags = (0..mesh.vertices.len())
                            .into_par_iter()
                            .map(is_candidate)
                            .collect::<Vec<_>>();
                        par_true_indices(&flags)
                    }
                    Some(previous) => previous
                        .into_par_iter()
                        .filter(|&v0| is_candidate(v0))
                        .collect(),
                };
                previous_candidates.insert(new_candidates)
            };

            let mut collapse_count = 0;

            let blocks = blocks.filter(|b| candidates.len() >= b.min_candidates);
            let deferred = if let Some(blocks) = blocks {
                let grid_point_coords = grid_point_coords
                    .get_or_insert_with(|| grid_point_coordinates(grid, &nearest_grid_point));
                // Lists of the candidates of the blocks (grouped by the eight phases)
                if let Some((sorted_candidates, phases)) =
                    sort_candidates_into_blocks(candidates, grid_point_coords, &blocks)
                {
                    profile!("parallel collapses");
                    let (size, margin) = (blocks.block_size, blocks.margin);
                    let mut deferred = Vec::new();
                    for phase in phases {
                        // SAFETY: a block only accesses mesh elements and vertex sum counts owned by vertices in
                        // its extended region (checked by `in_region` before modifying the mesh), the extended regions of
                        // the blocks of a phase are disjoint (they are at least one block apart)
                        let results = unsafe {
                            mesh.parallel_collapses(
                                &mut vertex_sum_count,
                                &phase,
                                |block, view, vertex_sum_count| {
                                    // Bounds of the extended region (in `u64` to avoid overflows at the end of the `u32` range)
                                    let lower = block.block.map(|b| {
                                        (u64::from(b) * u64::from(size))
                                            .saturating_sub(u64::from(margin))
                                    });
                                    let upper = block.block.map(|b| {
                                        u64::from(b) * u64::from(size)
                                            + u64::from(size)
                                            + u64::from(margin)
                                    });
                                    let in_region = |v: usize| {
                                        let p = grid_point_coords[v];
                                        (0..3).all(|a| {
                                            let p = u64::from(p[a]);
                                            p >= lower[a] && p < upper[a]
                                        })
                                    };
                                    let mut vertex_buffer = Vec::new();
                                    let mut deferred = Vec::new();
                                    let mut count = 0;
                                    for &v0 in &sorted_candidates[block.candidates.clone()] {
                                        match displacement.process_candidate(
                                            view,
                                            v0 as usize,
                                            vertex_sum_count,
                                            &mut vertex_buffer,
                                            Some(in_region),
                                        ) {
                                            Some(n) => count += n,
                                            None => deferred.push(v0),
                                        }
                                    }
                                    (count, deferred)
                                },
                            )
                        };
                        for (count, block_deferred) in results {
                            collapse_count += count;
                            deferred.extend(block_deferred);
                        }
                    }
                    stats.parallel_candidates += sorted_candidates.len();
                    stats.deferred_candidates += deferred.len();
                    debug!(
                        "Mesh cleanup: {} of {} candidates were deferred from the parallel blocks to the sequential pass",
                        deferred.len(),
                        sorted_candidates.len()
                    );
                    deferred
                } else {
                    candidates.iter().map(|&v| v as u32).collect()
                }
            } else {
                candidates.iter().map(|&v| v as u32).collect()
            };

            {
                profile!("sequential collapses");
                for v0 in deferred {
                    collapse_count += displacement
                        .process_candidate(
                            &mut mesh,
                            v0 as usize,
                            &mut vertex_sum_count,
                            &mut vertex_buffer,
                            None::<fn(usize) -> bool>,
                        )
                        .expect("collapses without region restriction are never deferred");
                }
            }

            if collapse_count == 0 {
                break;
            }
        }

        mesh.into_parts(keep_vertices)
    };

    *mesh = tri_mesh;
    (vertex_map, stats)
}

/// Returns the flat index of the nearest grid point of each vertex
fn nearest_grid_points<I: Index, R: Real>(
    vertices: &[Vector3<R>],
    grid: &UniformCartesianCubeGrid3d<I, R>,
) -> Vec<I> {
    profile!("determine nearest grid points");
    let half_dx = grid.cell_size() / (R::one() + R::one());
    vertices
        .par_iter()
        .map(|v| {
            // TODO: Move this to uniform grid
            let cell_ijk = grid.enclosing_cell(v);
            let min_point = grid.get_point(cell_ijk).unwrap();
            let min_coord = grid.point_coordinates(&min_point);

            let mut nearest_point = min_point;
            if (v.x - min_coord.x) > half_dx {
                nearest_point = grid
                    .get_point_neighbor(
                        &nearest_point,
                        DirectedAxis::new(Axis::X, Direction::Positive),
                    )
                    .unwrap()
            }
            if (v.y - min_coord.y) > half_dx {
                nearest_point = grid
                    .get_point_neighbor(
                        &nearest_point,
                        DirectedAxis::new(Axis::Y, Direction::Positive),
                    )
                    .unwrap()
            }
            if (v.z - min_coord.z) > half_dx {
                nearest_point = grid
                    .get_point_neighbor(
                        &nearest_point,
                        DirectedAxis::new(Axis::Z, Direction::Positive),
                    )
                    .unwrap()
            }

            grid.flatten_point_index(&nearest_point)
        })
        .collect()
}

/// Returns the coordinates of the nearest grid point of each vertex
fn grid_point_coordinates<I: Index, R: Real>(
    grid: &UniformCartesianCubeGrid3d<I, R>,
    nearest_grid_point: &[I],
) -> Vec<[u32; 3]> {
    profile!("grid point coordinates");
    nearest_grid_point
        .par_iter()
        .map(|&p| {
            let point = grid
                .try_unflatten_point_index(p)
                .expect("nearest grid point must be part of the grid");
            point.index().map(|i| {
                i.to_u32()
                    .expect("grid point index must be non-negative and fit into u32 (checked for the blocks)")
            })
        })
        .collect()
}

/// Sorts the candidates by block and returns them with the blocks of the eight phases, returns `None` if there are too many blocks
///
/// The blocks are ordered by phase and block coordinates, the candidates of a block keep their order.
fn sort_candidates_into_blocks(
    candidates: &[usize],
    grid_point_coords: &[[u32; 3]],
    blocks: &CleanupBlocks,
) -> Option<(Vec<u32>, Vec<Vec<CleanupBlock>>)> {
    profile!("sort candidates into blocks");
    let size = blocks.block_size;
    assert!(
        size >= 1 && 2 * blocks.margin as u64 <= size as u64,
        "the extended regions of the blocks of a phase must be disjoint"
    );
    let n = candidates.len();
    assert!(n <= u32::MAX as usize, "too many collapse candidates");

    let block_of = |v: usize| grid_point_coords[v].map(|p| p / size);

    // Number of blocks per axis (spanned by the candidates) and how many of them have even/odd coordinates
    let max_block = candidates.par_iter().map(|&v| block_of(v)).reduce(
        || [0; 3],
        |a, b| [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])],
    );
    let parity_counts = max_block.map(|b| {
        let n = b as u64 + 1;
        [n.div_ceil(2), n / 2]
    });

    // Blocks are ordered by phase (parity of the block coordinates), then by block coordinates
    let mut phase_offsets = [0_u64; 9];
    for phase in 0..8 {
        let blocks_in_phase = (0..3)
            .map(|a| parity_counts[a][(phase >> a) & 1])
            .product::<u64>();
        phase_offsets[phase + 1] = phase_offsets[phase] + blocks_in_phase;
    }
    let num_blocks = phase_offsets[8];
    if num_blocks > u32::MAX as u64 {
        return None;
    }
    let num_blocks = num_blocks as usize;
    let rank_of = |b: [u32; 3]| -> u32 {
        let p = b.map(|c| (c & 1) as usize);
        let q = b.map(|c| (c >> 1) as u64);
        let phase = p[0] | (p[1] << 1) | (p[2] << 2);
        (phase_offsets[phase]
            + (q[0] * parity_counts[1][p[1]] + q[1]) * parity_counts[2][p[2]]
            + q[2]) as u32
    };
    let ranks = candidates
        .par_iter()
        .map(|&v| rank_of(block_of(v)))
        .collect::<Vec<_>>();

    // Sorted candidates and the start of the candidates of each block (in sorted order of the blocks)
    let (sorted_candidates, block_starts) = if num_blocks <= 4 * n + (1 << 20) {
        counting_sort_by_rank(candidates, &ranks, num_blocks)
    } else {
        // Many blocks with few candidates per block
        comparison_sort_by_rank(candidates, &ranks)
    };

    let mut phases: Vec<Vec<CleanupBlock>> = (0..8).map(|_| Vec::new()).collect();
    for (i, &(rank, start)) in block_starts.iter().enumerate() {
        let end = block_starts.get(i + 1).map_or(n, |&(_, end)| end as usize);
        let phase = phase_offsets.partition_point(|&o| o <= rank as u64) - 1;
        phases[phase].push(CleanupBlock {
            block: block_of(sorted_candidates[start as usize] as usize),
            candidates: start as usize..end,
        });
    }

    Some((sorted_candidates, phases))
}

/// Sorts the candidates by their ranks (keeps the order of candidates with the same rank), returns the sorted candidates and the rank and start of each non-empty rank
///
/// Gives the same result as [`counting_sort_by_rank`] for candidates in increasing order.
fn comparison_sort_by_rank(candidates: &[usize], ranks: &[u32]) -> (Vec<u32>, Vec<(u32, u32)>) {
    let mut keys = ranks
        .par_iter()
        .zip(candidates.par_iter())
        .map(|(&r, &v)| ((r as u64) << 32) | v as u64)
        .collect::<Vec<_>>();
    keys.par_sort_unstable();
    let mut block_starts = Vec::new();
    for (i, k) in keys.iter().enumerate() {
        if i == 0 || keys[i - 1] >> 32 != k >> 32 {
            block_starts.push(((k >> 32) as u32, i as u32));
        }
    }
    (
        keys.into_par_iter().map(|k| k as u32).collect(),
        block_starts,
    )
}

/// Stable counting sort of the candidates by their ranks, returns the sorted candidates and the rank and start of each non-empty rank
fn counting_sort_by_rank(
    candidates: &[usize],
    ranks: &[u32],
    num_ranks: usize,
) -> (Vec<u32>, Vec<(u32, u32)>) {
    let n = candidates.len();
    // The candidates are processed in contiguous chunks (the result does not depend on the chunks)
    let num_chunks = rayon::current_num_threads()
        .min((4 * n + (1 << 20)) / num_ranks.max(1))
        .min(n.div_ceil(1 << 14))
        .max(1);
    let chunk_len = n.div_ceil(num_chunks).max(1);

    // Number of candidates per rank and chunk
    let mut offsets = ranks
        .par_chunks(chunk_len)
        .map(|chunk| {
            let mut counts = vec![0_u32; num_ranks];
            for &r in chunk {
                counts[r as usize] += 1;
            }
            counts
        })
        .collect::<Vec<_>>();

    // Exclusive prefix sum in the order (rank, chunk) gives the start of each rank in each chunk
    const RANK_RANGE: usize = 1 << 12;
    let mut rank_starts = vec![0_u32; num_ranks];
    rank_starts
        .par_chunks_mut(RANK_RANGE)
        .enumerate()
        .for_each(|(i, totals)| {
            let first = i * RANK_RANGE;
            for chunk_counts in &offsets {
                for (total, &count) in totals.iter_mut().zip(&chunk_counts[first..]) {
                    *total += count;
                }
            }
        });
    let mut block_starts = Vec::new();
    let mut sum = 0_u32;
    for (r, start) in rank_starts.iter_mut().enumerate() {
        let count = *start;
        *start = sum;
        if count > 0 {
            block_starts.push((r as u32, sum));
        }
        sum += count;
    }
    {
        // Every task updates its own range of ranks of the offsets of all chunks
        let mut range_offsets = (0..num_ranks.div_ceil(RANK_RANGE))
            .map(|_| Vec::with_capacity(offsets.len()))
            .collect::<Vec<Vec<&mut [u32]>>>();
        for chunk_offsets in offsets.iter_mut() {
            for (range, part) in range_offsets
                .iter_mut()
                .zip(chunk_offsets.chunks_mut(RANK_RANGE))
            {
                range.push(part);
            }
        }
        rank_starts
            .par_chunks_mut(RANK_RANGE)
            .zip(range_offsets.into_par_iter())
            .for_each(|(starts, range_offsets)| {
                for chunk_offsets in range_offsets {
                    for (start, offset) in starts.iter_mut().zip(chunk_offsets) {
                        let count = *offset;
                        *offset = *start;
                        *start += count;
                    }
                }
            });
    }

    let mut sorted = vec![0_u32; n];
    {
        let sorted = UnsafeSlice::new(&mut sorted);
        ranks
            .par_chunks(chunk_len)
            .zip(candidates.par_chunks(chunk_len))
            .zip(offsets.par_iter_mut())
            .for_each(|((ranks, candidates), offsets)| {
                for (&r, &v) in ranks.iter().zip(candidates) {
                    let i = &mut offsets[r as usize];
                    assert!((*i as usize) < n);
                    // SAFETY: every pair of rank and chunk writes to its own range of the output (prefix sum
                    // of the counts), the index is in bounds
                    unsafe { *sorted.get_mut_unchecked(*i as usize) = v as u32 };
                    *i += 1;
                }
            });
    }

    (sorted, block_starts)
}

/// Parameters of the mesh displacement (collapses of vertices with the same nearest grid point)
struct Displacement<'a, I: Index, R: Real> {
    grid: &'a UniformCartesianCubeGrid3d<I, R>,
    nearest_grid_point: &'a [I],
    max_snap_distance_sq: Option<R>,
}

impl<I: Index, R: Real> Displacement<'_, I, R> {
    /// Collapses all neighbors of `v0` with the same nearest grid point into `v0`, returns the number of collapses
    ///
    /// Returns `None` without modifying the mesh if the collapses could affect vertices outside of
    /// the given region (except for the vertex `v0` itself, which has to be in the region).
    #[inline(always)]
    fn process_candidate<M: CollapseAccess<R>>(
        &self,
        mesh: &mut M,
        v0: usize,
        vertex_sum_count: &mut impl IndexMut<usize, Output = usize>,
        vertex_buffer: &mut Vec<usize>,
        region: Option<impl Fn(usize) -> bool>,
    ) -> Option<usize> {
        let nearest_grid_point = self.nearest_grid_point;
        if !mesh.is_valid_vertex_(v0) {
            return Some(0);
        }

        // Neighbors with the same nearest grid point
        vertex_buffer.clear();
        let mut one_ring_in_region = true;
        for v1 in mesh.one_ring(v0) {
            if let Some(in_region) = &region {
                one_ring_in_region &= in_region(v1);
            }
            if nearest_grid_point[v0] == nearest_grid_point[v1] {
                vertex_buffer.push(v1);
            }
        }
        if vertex_buffer.is_empty() {
            return Some(0);
        }

        // All vertices that the collapses can access have to be in the region
        if !one_ring_in_region {
            return None;
        }

        if let Some(max_snap_distance_sq) = self.max_snap_distance_sq {
            let grid_point = self
                .grid
                .try_unflatten_point_index(nearest_grid_point[v0])
                .map(|p| self.grid.point_coordinates(&p));
            match grid_point {
                // Check if this vertex is close enough to the grid vertex
                Some(grid_point)
                    if (mesh.vertex(v0) - grid_point).norm_squared() <= max_snap_distance_sq =>
                {
                    // Ensure that other vertex is close enough to grid vertex
                    vertex_buffer.retain(|&v1| {
                        (mesh.vertex(v1) - grid_point).norm_squared() <= max_snap_distance_sq
                    });
                }
                _ => vertex_buffer.clear(),
            }
        }

        if let Some(in_region) = &region
            && !vertex_buffer
                .iter()
                .all(|&v1| mesh.one_ring(v1).all(in_region))
        {
            return None;
        }

        let mut collapse_count = 0;
        for &v1 in vertex_buffer.iter() {
            if mesh.is_valid_vertex_(v1)
                && let Some(he) = mesh.find_half_edge(v1, v0)
                && mesh.check_collapse(he).is_ok()
            {
                mesh.collapse(he);
                collapse_count += 1;

                // Move to averaged position
                let pos_v0 = mesh.vertex(v0);
                let pos_v1 = mesh.vertex(v1);

                let (n0, n1) = (vertex_sum_count[v0], vertex_sum_count[v1]);

                let n_new = n0 + n1;
                let pos_new = (pos_v0.scale(R::from_usize(n0).unwrap())
                    + pos_v1.scale(R::from_usize(n1).unwrap()))
                .unscale(R::from_usize(n_new).unwrap());

                vertex_sum_count[v0] = n_new;
                mesh.set_vertex(v0, pos_new);
            }
        }

        Some(collapse_count)
    }
}

pub fn decimation<R: Real>(
    mesh: &mut TriMesh3d<R>,
    keep_vertices: bool,
) -> VertexVertexConnectivity {
    profile!("decimation");

    let mut half_edge_mesh = HalfEdgeTriMesh::from(std::mem::take(mesh));
    merge_barnacle_configurations(&mut half_edge_mesh);

    {
        profile!("convert mesh back");
        let (new_mesh, vertex_map) = half_edge_mesh.into_parts(keep_vertices);
        *mesh = new_mesh;
        vertex_map
    }
}

pub fn merge_barnacle_configurations<R: Real>(mesh: &mut HalfEdgeTriMesh<R>) {
    profile!("merge_barnacle_configurations");

    merge_single_barnacle_configurations_he(mesh);
    merge_double_barnacle_configurations_he(mesh);
}

#[allow(unused)]
fn find_small_triangles<R: Real>(mesh: &HalfEdgeTriMesh<R>, area_limit: R) -> Vec<usize> {
    profile!("find_small_triangles");
    let zero_sized_triangles = mesh
        .triangles
        .par_iter()
        .enumerate()
        .filter(|(i, _)| mesh.is_valid_triangle(*i))
        .filter(|(_, tri)| mesh.tri_area_ijk::<R>(tri) <= area_limit)
        .map(|(i, _)| i)
        .collect::<Vec<_>>();
    info!(
        "Found {} small sized triangles (area <= {})",
        zero_sized_triangles.len(),
        area_limit
    );
    zero_sized_triangles
}

#[allow(unused)]
fn find_bad_triangles<R: Real>(mesh: &HalfEdgeTriMesh<R>, max_aspect_ratio: R) -> Vec<usize> {
    profile!("find_bad_triangles");
    let mut ars = mesh
        .triangles
        .par_iter()
        .enumerate()
        .filter(|(i, _)| mesh.is_valid_triangle(*i))
        .filter(|(_, tri)| mesh.tri_area_ijk::<R>(tri) > R::default_epsilon())
        .map(|(i, tri)| {
            let aspect_ratio = mesh.tri_aspect_ratio::<R>(tri);
            (i, aspect_ratio)
        })
        .filter(|(_, ar)| *ar >= max_aspect_ratio)
        .collect::<Vec<_>>();
    ars.par_sort_unstable_by(|a, b| {
        let a: R = a.1;
        let b: R = b.1;
        a.to_f32()
            .unwrap()
            .total_cmp(&b.to_f32().unwrap())
            .reverse()
    });
    dbg!(&ars[0..10.min(ars.len())]);
    println!(
        "Found {} triangles with bad aspect ratio (>= {})",
        ars.len(),
        max_aspect_ratio
    );
    ars.into_iter().map(|(i, _)| i).collect()
}

#[allow(unused)]
fn process_triangle_collapse_queue<R: Real>(
    mesh: &mut HalfEdgeTriMesh<R>,
    triangles: impl Iterator<Item = usize>,
) -> (Vec<usize>, usize) {
    let mut processed = 0;
    let remaining = triangles
        .flat_map(|tri_idx| {
            if !mesh.is_valid_triangle(tri_idx) {
                return None;
            }

            let tri = mesh.triangles[tri_idx];

            let mut last_res = None;
            let mut from = 0;
            let mut to = 0;
            // Try to find an edge of the triangle that can be collapsed
            for i in 0..3 {
                from = tri[i];
                to = tri[(i + 1) % 3];

                if let Some(he) = mesh.half_edge(from, to) {
                    last_res = Some(mesh.try_half_edge_collapse(he));
                    if let Some(Ok(_)) = last_res {
                        processed += 1;
                        return None;
                    }
                } else {
                    warn!(
                        "Invalid collapse: Half-edge missing (from {} to {})",
                        from, to
                    );
                    return None;
                }
            }

            match last_res {
                Some(Err(IllegalHalfEdgeCollapse::IntersectionOfOneRing)) => Some(tri_idx),
                Some(Err(e)) => {
                    warn!("Invalid collapse: {:?} (from {} to {})", e, from, to);
                    None
                }
                _ => None,
            }
        })
        .collect();

    (remaining, processed)
}

#[allow(unused)]
fn process_triangle_collapse_queue_iterative<R: Real>(
    mesh: &mut HalfEdgeTriMesh<R>,
    triangles: impl Iterator<Item = usize>,
) -> usize {
    profile!("process_triangle_collapse_queue_iterative");
    let (mut remaining, mut processed) = process_triangle_collapse_queue(mesh, triangles);
    let mut iter = 1;
    info!(
        "{} collapse operations remaining after pass {}",
        remaining.len(),
        iter
    );
    while !remaining.is_empty() && iter < 5 {
        iter += 1;
        let (remaining_new, processed_new) =
            process_triangle_collapse_queue(mesh, remaining.into_iter());
        remaining = remaining_new;
        processed += processed_new;
        info!(
            "{} collapse operations remaining after pass {}",
            remaining.len(),
            iter
        );
    }

    processed
}

fn process_collapse_queue<R: Real>(
    mesh: &mut HalfEdgeTriMesh<R>,
    collapses: impl Iterator<Item = (usize, usize)>,
) -> SetType<(usize, usize)> {
    collapses
        .flat_map(|(from, to)| {
            if let Some(he) = mesh.half_edge(from, to) {
                match mesh.try_half_edge_collapse(he) {
                    Ok(_) => None,
                    Err(IllegalHalfEdgeCollapse::IntersectionOfOneRing) => Some((from, to)),
                    Err(e) => {
                        warn!("Invalid collapse: {:?} (from {} to {})", e, from, to);
                        None
                    }
                }
            } else {
                warn!(
                    "Invalid collapse: Half-edge missing (from {} to {})",
                    from, to
                );
                None
            }
        })
        .collect()
}

fn process_collapse_queue_iterative<R: Real>(
    mesh: &mut HalfEdgeTriMesh<R>,
    collapses: impl Iterator<Item = (usize, usize)>,
) {
    profile!("process_collapse_queue_iterative");
    let mut remaining = process_collapse_queue(mesh, collapses);
    let mut iter = 1;
    info!(
        "{} collapse operations remaining after pass {}",
        remaining.len(),
        iter
    );
    while !remaining.is_empty() && iter < 5 {
        iter += 1;
        remaining = process_collapse_queue(mesh, remaining.into_iter());
        info!(
            "{} collapse operations remaining after pass {}",
            remaining.len(),
            iter
        );
    }
}

pub fn merge_single_barnacle_configurations_he<R: Real>(mesh: &mut HalfEdgeTriMesh<R>) {
    profile!("merge_single_barnacle_configurations");

    //let vertex_map = &mesh.vertex_map;

    let half_edge_collapses = {
        profile!("find candidates");

        let mut candidates = mesh
            .vertices
            .par_iter()
            .enumerate()
            .filter_map(|(i, _v_i)| {
                (mesh.vertex_one_ring_len(i) == 4
                    && mesh
                        .vertex_one_ring(i)
                        .map(|j| mesh.vertex_one_ring_len(j))
                        .all(|len| (4..=6).contains(&len))
                    && mesh
                        .vertex_one_ring(i)
                        .map(|j| mesh.vertex_one_ring_len(j))
                        .sum::<usize>()
                        == 20)
                    .then_some(i)
            })
            .collect::<SetType<_>>();

        info!("Found {} single barnacle candidates", candidates.len());

        let invalid_candidates = candidates
            .par_iter()
            .copied()
            .filter_map(|c| {
                mesh.vertex_one_ring(c)
                    .any(|i| candidates.contains(&i))
                    .then_some(c)
            })
            .collect::<Vec<_>>();
        info!(
            "Filtered out {} adjacent candidates",
            invalid_candidates.len()
        );
        invalid_candidates.into_iter().for_each(|c| {
            candidates.remove(&c);
        });

        /*
        let mut max_angles = candidates
            .iter()
            .copied()
            .map(|c| {
                let mut max_angle = R::zero();
                for j in mesh.vertex_one_ring(c) {
                    if let Some(he) = mesh.half_edge(j, c) {
                        if let Ok(_) = mesh.is_collapse_ok(he) {
                            max_angle =
                                max_angle.max(mesh.half_edge_collapse_max_normal_change(he));
                            println!("max_angle: {}", max_angle);
                        }
                    }
                }
                println!(
                    "max angle change for config {}: {}\n\n",
                    c,
                    max_angle.to_f32().unwrap().to_degrees()
                );
                (c, max_angle.to_f32().unwrap().to_degrees())
            })
            .collect::<Vec<_>>();
        max_angles.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
        dbg!(max_angles);
         */

        let half_edge_collapses = candidates
            .iter()
            .copied()
            .flat_map(|c| mesh.vertex_one_ring(c).map(move |i| (i, c)))
            .collect::<MapType<usize, usize>>();

        info!("Enqueued {} collapse operations", half_edge_collapses.len());

        half_edge_collapses
    };

    process_collapse_queue_iterative(mesh, half_edge_collapses.iter().map(|(i, j)| (*i, *j)));
}

pub fn merge_double_barnacle_configurations_he<R: Real>(mesh: &mut HalfEdgeTriMesh<R>) {
    profile!("merge_double_barnacle_configurations");

    let is_center_candidate = |i: usize| -> bool {
        if mesh.vertex_one_ring_len(i) == 5 {
            let mut neighbor_count =
                std::array::from_fn(|j| mesh.vertex_one_ring_len(mesh.vertex_one_ring_ith(i, j)));
            neighbor_count.sort_unstable();
            neighbor_count == [5, 5, 5, 6, 6]
        } else {
            false
        }
    };

    let half_edge_collapses = {
        profile!("find candidates");

        let sorted_pair = |i: usize, j: usize| -> (usize, usize) {
            let a = i.min(j);
            let b = j.max(i);
            (a, b)
        };

        let mut candidate_pairs = mesh
            .vertices
            .par_iter()
            .enumerate()
            .filter_map(|(i, _v_i)| {
                if is_center_candidate(i) {
                    let mut count = 0;
                    let mut other = 0;

                    // Identify the second center vertex of the double config
                    for j in mesh.vertex_one_ring(i) {
                        if is_center_candidate(j) {
                            count += 1;
                            other = j;
                        }
                    }

                    // Sort the candidate pair to avoid duplicates
                    (count == 1).then_some(sorted_pair(i, other))
                } else {
                    None
                }
            })
            .collect::<SetType<_>>();

        info!("Found {} double barnacle candidates", candidate_pairs.len(),);

        // First filter out any candidate pair with one vertex of the pair being part of another pair
        // This allows to make a unique vertex -> pair mapping in the next step
        {
            let is_double_candidate_overlapping = |i: usize, j: usize| {
                let pair = sorted_pair(i, j);
                mesh.vertex_one_ring(i).any(|k| {
                    let other_pair = sorted_pair(i, k);
                    // Only filter out one side of the adjacency
                    let is_smaller = other_pair < pair;
                    k != j && is_smaller && candidate_pairs.contains(&other_pair)
                })
            };

            let invalid_candidates = candidate_pairs
                .par_iter()
                .copied()
                .filter_map(|(i, j)| {
                    (is_double_candidate_overlapping(i, j) || is_double_candidate_overlapping(j, i))
                        .then_some((i, j))
                })
                .collect::<Vec<_>>();
            info!(
                "Filtered out {} overlapping candidates",
                invalid_candidates.len()
            );

            invalid_candidates.into_iter().for_each(|c| {
                candidate_pairs.remove(&c);
            });
        }

        // Filter out any candidate pairs whose neighbors overlap with another candidate pair
        {
            // Collect unique mapping of all center vertices to their candidate pair
            let mut candidate_to_pair_map = MapType::default();
            for (i, j) in candidate_pairs.iter().copied() {
                candidate_to_pair_map.insert(i, sorted_pair(i, j));
                candidate_to_pair_map.insert(j, sorted_pair(i, j));
            }

            // Checks if any neighbor of `i` has a neighbor that belongs to a different candidate pair than `(i,j)`
            let is_double_candidate_adjacent = |i: usize, j: usize| -> bool {
                let pair = sorted_pair(i, j);
                mesh.vertex_one_ring(i)
                    .filter(|k| *k != j)
                    .flat_map(|k| mesh.vertex_one_ring(k).filter(move |&l| l != i && l != j))
                    .any(|l| {
                        if let Some(other_pair) = candidate_to_pair_map.get(&l) {
                            return *other_pair < pair;
                        }
                        false
                    })
            };

            let invalid_candidates = candidate_pairs
                .par_iter()
                .copied()
                .filter_map(|(i, j)| {
                    (is_double_candidate_adjacent(i, j) || is_double_candidate_adjacent(j, i))
                        .then_some((i, j))
                })
                .collect::<Vec<_>>();
            info!(
                "Filtered out {} adjacent neighbor candidates",
                invalid_candidates.len()
            );

            invalid_candidates.into_iter().for_each(|c| {
                candidate_pairs.remove(&c);
            });
        }

        // Collect the actual half-edge collapses to perform
        let mut half_edge_collapses = MapType::default();
        for (i, j) in candidate_pairs {
            let mut insert_replacement = |i: usize, j: usize, k: usize| {
                if k != j {
                    if mesh.vertex_one_ring(k).all(|l| l != j)
                        || (mesh.vertices[k] - mesh.vertices[i]).norm()
                            <= (mesh.vertices[k] - mesh.vertices[j]).norm()
                    {
                        half_edge_collapses.insert(k, i);
                    } else {
                        half_edge_collapses.insert(k, j);
                    }
                }
            };

            for k in mesh.vertex_one_ring(i) {
                insert_replacement(i, j, k);
            }

            for k in mesh.vertex_one_ring(j) {
                insert_replacement(j, i, k);
            }
        }

        info!("Enqueued {} collapse operations", half_edge_collapses.len());

        half_edge_collapses
    };

    process_collapse_queue_iterative(mesh, half_edge_collapses.iter().map(|(i, j)| (*i, *j)));
}

/// Merges triangles sharing an edge to quads if they fulfill the given criteria
pub fn convert_tris_to_quads<R: Real>(
    mesh: &TriMesh3d<R>,
    non_squareness_limit: R,
    normal_angle_limit: R,
    max_interior_angle: R,
) -> MixedTriQuadMesh3d<R> {
    profile!("tri_to_quad");

    let vert_tri_map = mesh.vertex_cell_connectivity();
    let tri_normals = mesh
        .triangles
        .par_iter()
        .map(|tri| {
            let v0 = &mesh.vertices[tri[0]];
            let v1 = &mesh.vertices[tri[1]];
            let v2 = &mesh.vertices[tri[2]];
            (v1 - v0).cross(&(v2 - v1)).normalize()
        })
        .collect::<Vec<_>>();

    let min_dot = normal_angle_limit.cos();
    let max_non_squareness = non_squareness_limit;
    let sqrt_two = R::from_float(2.0_f64.sqrt());

    let tris_to_quad = |tri_i: &[usize; 3], tri_j: &[usize; 3]| -> [usize; 4] {
        let mut quad = [0, 0, 0, 0];
        let missing_vertex: usize = tri_j.iter().copied().find(|v| !tri_i.contains(v)).unwrap();

        quad[0] = tri_i[0];
        if tri_j.contains(&tri_i[0]) {
            if tri_j.contains(&tri_i[1]) {
                quad[1] = missing_vertex;
                quad[2] = tri_i[1];
                quad[3] = tri_i[2];
            } else {
                quad[1] = tri_i[1];
                quad[2] = tri_i[2];
                quad[3] = missing_vertex;
            }
        } else if tri_j.contains(&tri_i[1]) {
            quad[1] = tri_i[1];
            quad[2] = missing_vertex;
            quad[3] = tri_i[2];
        } else {
            panic!("this should not happen");
        }

        quad
    };

    /// Computes the interior angle of a quad at vertex v_center with the quad given by [v_prev, v_center, v_next, v_opp]
    fn quad_interior_angle<R: Real>(
        v_center: &Vector3<R>,
        v_prev: &Vector3<R>,
        v_next: &Vector3<R>,
        v_opp: &Vector3<R>,
    ) -> R {
        let d_prev = v_prev - v_center;
        let d_middle = v_opp - v_center;
        let d_next = v_next - v_center;

        let l_prev = d_prev.norm();
        let l_middle = d_middle.norm();
        let l_next = d_next.norm();

        let angle_prev = (d_prev.dot(&d_middle)).unscale(l_prev * l_middle).acos();
        let angle_next = (d_middle.dot(&d_next)).unscale(l_middle * l_next).acos();

        angle_prev + angle_next
    }

    let quad_candidates = mesh
        .triangles
        .par_iter()
        .enumerate()
        .filter_map(|(i, tri_i)| {
            for &vert in tri_i {
                // Loop over all triangles of all vertices of the triangle from iterator chain
                for &j in &vert_tri_map[vert] {
                    // Skip triangle from iterator chain and make sure that we process every triangle pair only once
                    if j <= i {
                        continue;
                    } else {
                        let tri_j = &mesh.triangles[j];
                        let mut recurring_verts = 0;
                        let mut other_vert = 0;
                        for &v in tri_j {
                            if tri_i.contains(&v) {
                                recurring_verts += 1;
                                if v != vert {
                                    other_vert = v;
                                }
                            }
                        }

                        // Found triangle pair with shared edge
                        if recurring_verts == 2 {
                            let mut convert = false;
                            let mut quality = R::one();

                            // Check "squareness" of the two triangles
                            {
                                let quad = tris_to_quad(tri_i, tri_j);

                                // Compute diagonal edge length
                                let diag = (mesh.vertices[vert] - mesh.vertices[other_vert]).norm();
                                let max_length = (diag / sqrt_two) * max_non_squareness;
                                let min_length = (diag / sqrt_two) * max_non_squareness.recip();

                                let v0 = mesh.vertices[quad[0]];
                                let v1 = mesh.vertices[quad[1]];
                                let v2 = mesh.vertices[quad[2]];
                                let v3 = mesh.vertices[quad[3]];

                                let d0 = v1 - v0;
                                let d1 = v2 - v1;
                                let d2 = v3 - v2;
                                let d3 = v0 - v3;

                                let edge_ls = [d0.norm(), d1.norm(), d2.norm(), d3.norm()];

                                let angles = [
                                    quad_interior_angle(&v0, &v3, &v1, &v2),
                                    quad_interior_angle(&v1, &v0, &v2, &v3),
                                    quad_interior_angle(&v2, &v3, &v1, &v0),
                                    quad_interior_angle(&v3, &v2, &v0, &v1),
                                ];

                                if edge_ls
                                    .iter()
                                    .all(|&edge_l| edge_l <= max_length && edge_l >= min_length)
                                    && angles.iter().all(|&angle| angle <= max_interior_angle)
                                {
                                    convert = true;

                                    let mut longest = edge_ls[0];
                                    let mut shortest = edge_ls[0];

                                    for l in edge_ls {
                                        longest = longest.max(l);
                                        shortest = shortest.min(l);
                                    }

                                    quality = shortest / longest;
                                }
                            }

                            // Check normal deviation of triangles
                            if convert {
                                let dot_i_j = tri_normals[i].dot(&tri_normals[j]);
                                convert = dot_i_j >= min_dot;
                            }

                            if convert {
                                // Return the two triangle indices that should be merged
                                return Some(((i, j), quality));
                            }
                        }
                    }
                }
            }

            None
        })
        .collect::<MapType<_, _>>();

    info!(
        "Number of quad conversion candidates: {}",
        quad_candidates.len()
    );

    let mut triangles_to_remove = SetType::default();
    let mut filtered_candidates = SetType::default();
    for ((i, j), _q) in quad_candidates {
        // TODO: If triangle already exists in list, compare quality

        if !triangles_to_remove.contains(&i) && !triangles_to_remove.contains(&j) {
            triangles_to_remove.insert(i);
            triangles_to_remove.insert(j);

            filtered_candidates.insert((i, j));
        }
    }

    let quads: Vec<[usize; 4]> = filtered_candidates
        .par_iter()
        .copied()
        .map(|(i, j)| {
            let tri_i = &mesh.triangles[i];
            let tri_j = &mesh.triangles[j];
            tris_to_quad(tri_i, tri_j)
        })
        .collect::<_>();

    let filtered_triangles = mesh
        .triangles
        .par_iter()
        .copied()
        .enumerate()
        .filter_map(|(i, tri)| (!triangles_to_remove.contains(&i)).then_some(tri))
        .collect::<Vec<_>>();

    info!("Before conversion: {} triangles", mesh.triangles.len());
    info!(
        "After conversion: {} triangles, {} quads, {} total cells ({:.2}% fewer)",
        filtered_triangles.len(),
        quads.len(),
        filtered_triangles.len() + quads.len(),
        (((mesh.triangles.len() - (filtered_triangles.len() + quads.len())) as f64)
            / (mesh.triangles.len() as f64))
            * 100.0
    );

    let mut cells = Vec::with_capacity(filtered_triangles.len() + quads.len());
    cells.extend(filtered_triangles.into_iter().map(TriangleOrQuadCell::Tri));
    cells.extend(quads.into_iter().map(TriangleOrQuadCell::Quad));

    MixedTriQuadMesh3d {
        vertices: mesh.vertices.clone(),
        cells,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::TestRng;
    use crate::{Parameters, reconstruct_surface};

    /// The mesh keeps the storage of its vertices (e.g. for views of it in the Python bindings) and every
    /// iteration uses the positions of the previous iteration
    #[test]
    fn test_laplacian_smoothing_keeps_vertex_storage() {
        let mesh = TriMesh3d::<f64> {
            vertices: vec![
                Vector3::new(0.0, 0.0, 0.0),
                Vector3::new(1.0, 0.1, 0.0),
                Vector3::new(0.2, 1.0, 0.1),
                Vector3::new(0.1, 0.3, 1.2),
            ],
            triangles: vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
        };
        let connectivity = mesh.vertex_vertex_connectivity();
        let weights = vec![1.0; mesh.vertices.len()];

        for iterations in 0..5 {
            // Reference: with `beta = 1` every vertex is moved to the mean of its neighbors
            let mut expected = mesh.vertices.clone();
            for _ in 0..iterations {
                let previous = expected.clone();
                for (i, v) in expected.iter_mut().enumerate() {
                    let neighbors = connectivity.neighbors(i);
                    *v = neighbors
                        .iter()
                        .map(|&j| previous[j as usize])
                        .sum::<Vector3<f64>>()
                        / neighbors.len() as f64;
                }
            }

            let mut smoothed = mesh.clone();
            let storage = smoothed.vertices.as_ptr();
            par_laplacian_smoothing_inplace(
                &mut smoothed,
                &connectivity,
                iterations,
                1.0,
                &weights,
            );
            assert_eq!(
                smoothed.vertices.as_ptr(),
                storage,
                "{iterations} iterations"
            );
            assert_eq!(smoothed.vertices, expected, "{iterations} iterations");
        }
    }

    /// Every iteration blends the positions of the previous iteration with the mean of their neighbors
    #[test]
    fn test_laplacian_smoothing_matches_reference() {
        // Tetrahedron with an additional isolated vertex
        let vertices = vec![
            Vector3::new(0.0, 0.0, 0.0),
            Vector3::new(1.0, 0.1, 0.0),
            Vector3::new(0.2, 1.0, 0.1),
            Vector3::new(0.1, 0.3, 1.2),
            Vector3::new(2.0, 2.0, 2.0),
        ];
        let triangles = vec![[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];
        let mesh = TriMesh3d::<f64> {
            vertices,
            triangles,
        };
        let connectivity = mesh.vertex_vertex_connectivity();
        let weights = [0.5, 0.3, 1.0, 0.0, 0.7];
        let beta = 0.9;

        for iterations in 0..5 {
            // Reference: every iteration blends the previous positions with the mean of their neighbors
            let mut expected = mesh.vertices.clone();
            for _ in 0..iterations {
                let previous = expected.clone();
                for (i, v) in expected.iter_mut().enumerate() {
                    let neighbors = connectivity.neighbors(i);
                    if !neighbors.is_empty() {
                        let mean = neighbors
                            .iter()
                            .map(|&j| previous[j as usize])
                            .sum::<Vector3<f64>>()
                            / neighbors.len() as f64;
                        let beta_eff = beta * weights[i];
                        *v = previous[i] * (1.0 - beta_eff) + mean * beta_eff;
                    }
                }
            }

            let mut smoothed = mesh.clone();
            par_laplacian_smoothing_inplace(
                &mut smoothed,
                &connectivity,
                iterations,
                beta,
                &weights,
            );

            for (v, e) in smoothed.vertices.iter().zip(&expected) {
                assert!(
                    (v - e).norm() < 1e-12,
                    "{iterations} iterations: {v:?} != {e:?}"
                );
            }
            // Isolated vertices are not moved
            assert_eq!(smoothed.vertices[4], Vector3::new(2.0, 2.0, 2.0));
        }
    }

    #[test]
    fn test_normal_smoothing_ignores_zero_normals() {
        // Path 0 - 1 - 2 and an isolated vertex 3, vertex 1 has no defined normal
        let connectivity =
            VertexVertexConnectivity::from(vec![vec![1], vec![0, 2], vec![1], vec![]]);
        let mut normals = vec![
            Vector3::new(0.0, 0.0, 2.0),
            Vector3::zeros(),
            Vector3::new(0.0, 3.0, 0.0),
            Vector3::new(1.0, 0.0, 0.0),
        ];
        par_laplacian_smoothing_normals_inplace(&mut normals, &connectivity, 1);

        assert_eq!(normals[0], Vector3::zeros());
        assert!((normals[1] - Vector3::new(0.0, 3.0, 2.0) / 13.0f64.sqrt()).norm() < 1e-15);
        assert_eq!(normals[2], Vector3::zeros());
        assert_eq!(normals[3], Vector3::zeros());
        assert!(normals.iter().all(|n| n.iter().all(|x| x.is_finite())));
    }

    /// Reconstructs a closed surface of two overlapping spheres of jittered particles
    fn test_reconstruction() -> crate::SurfaceReconstruction<i64, f64> {
        let particle_radius = 0.025;
        let spacing = 2.0 * particle_radius;
        let centers = [Vector3::new(0.0, 0.0, 0.0), Vector3::new(0.7, 0.3, 0.1)];
        let sphere_radius = 0.5;

        // Simple deterministic pseudo-random jitter
        let mut rng = TestRng::new(12345);
        let mut rand = move || rng.next_f64() - 0.5;

        let n = 30;
        let mut particles = Vec::new();
        for i in -n..=n {
            for j in -n..=n {
                for k in -n..=2 * n {
                    let p = Vector3::new(i as f64, j as f64, k as f64 * 0.5) * spacing;
                    if centers.iter().any(|c| (p - c).norm() < sphere_radius) {
                        particles.push(p + Vector3::new(rand(), rand(), rand()) * 0.4 * spacing);
                    }
                }
            }
        }

        let parameters = Parameters::new_relative(particle_radius, 4.0, 0.5);
        reconstruct_surface::<i64, f64>(&particles, &parameters).unwrap()
    }

    /// Runs the cleanup on a copy of the mesh with the given blocks and number of threads
    fn cleanup(
        reconstruction: &crate::SurfaceReconstruction<i64, f64>,
        snap: Option<f64>,
        blocks: Option<CleanupBlocks>,
        threads: usize,
    ) -> (TriMesh3d<f64>, VertexVertexConnectivity, CleanupStats) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let mut mesh = reconstruction.mesh.clone();
            let (connectivity, stats) = marching_cubes_cleanup_impl(
                &mut mesh,
                &reconstruction.grid,
                snap,
                5,
                false,
                blocks,
            );
            (mesh, connectivity, stats)
        })
    }

    /// Checks that the mesh is a closed two-manifold with a connectivity consistent to its triangles
    fn assert_valid_closed_mesh(mesh: &TriMesh3d<f64>, connectivity: &VertexVertexConnectivity) {
        let mut edges = MapType::default();
        for tri in &mesh.triangles {
            assert!(tri.iter().all(|&v| v < mesh.vertices.len()));
            assert!(tri[0] != tri[1] && tri[1] != tri[2] && tri[2] != tri[0]);
            for (a, b) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
                assert!(
                    edges.insert((a, b), ()).is_none(),
                    "duplicate directed edge"
                );
            }
        }
        for &(a, b) in edges.keys() {
            assert!(edges.contains_key(&(b, a)), "edge without opposite edge");
        }

        assert_eq!(connectivity.len(), mesh.vertices.len());
        let mut expected = vec![Vec::new(); mesh.vertices.len()];
        for &(a, b) in edges.keys() {
            expected[a].push(b as u32);
        }
        for (v, expected) in expected.iter_mut().enumerate() {
            let mut neighbors = connectivity.neighbors(v).to_vec();
            neighbors.sort_unstable();
            expected.sort_unstable();
            assert_eq!(&neighbors, expected);
        }
    }

    #[test]
    fn test_counting_sort_identical_to_comparison_sort() {
        let mut rng = TestRng::new(7);
        let mut rand = move |n: u64| rng.next_below(n);
        for (n, num_ranks) in [(0, 1), (1, 1), (100, 7), (100_000, 50), (200_000, 300_000)] {
            let mut candidates = (0..n).map(|_| rand(4 * n + 1) as usize).collect::<Vec<_>>();
            candidates.sort_unstable();
            candidates.dedup();
            let ranks = candidates
                .iter()
                .map(|_| rand(num_ranks) as u32)
                .collect::<Vec<_>>();
            let expected = comparison_sort_by_rank(&candidates, &ranks);
            for threads in [1, 3, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let result =
                    pool.install(|| counting_sort_by_rank(&candidates, &ranks, num_ranks as usize));
                assert_eq!(result, expected);
            }
        }
    }

    #[test]
    fn test_cleanup_single_block_identical_to_sequential() {
        let reconstruction = test_reconstruction();
        for snap in [None, Some(0.5)] {
            let sequential = cleanup(&reconstruction, snap, None, 4);
            let single_block = CleanupBlocks {
                block_size: 1 << 30,
                margin: 0,
                min_candidates: 0,
            };
            let parallel = cleanup(&reconstruction, snap, Some(single_block), 4);
            assert!(parallel.2.parallel_candidates > 0);
            assert_eq!(parallel.2.deferred_candidates, 0);
            assert_eq!(sequential.0.vertices, parallel.0.vertices);
            assert_eq!(sequential.0.triangles, parallel.0.triangles);
            assert_eq!(sequential.1, parallel.1);
            assert_valid_closed_mesh(&sequential.0, &sequential.1);
        }
    }

    #[test]
    fn test_cleanup_small_blocks_deterministic() {
        let reconstruction = test_reconstruction();
        assert!(reconstruction.mesh.vertices.len() > 10000);
        for snap in [None, Some(0.5)] {
            let sequential = cleanup(&reconstruction, snap, None, 4);
            for (block_size, margin) in [(2, 0), (3, 0), (4, 1), (32, 2)] {
                let blocks = CleanupBlocks {
                    block_size,
                    margin,
                    min_candidates: 0,
                };
                let reference = cleanup(&reconstruction, snap, Some(blocks), 1);
                assert!(reference.2.parallel_candidates > 0);
                if margin == 0 {
                    assert!(reference.2.deferred_candidates > 0);
                }
                assert_valid_closed_mesh(&reference.0, &reference.1);
                // The blocks only change the order of the collapses
                let num_vertices = |m: &TriMesh3d<f64>| m.vertices.len() as f64;
                assert!(
                    (num_vertices(&reference.0) / num_vertices(&sequential.0) - 1.0).abs() < 0.01
                );

                for threads in [3, 8] {
                    let result = cleanup(&reconstruction, snap, Some(blocks), threads);
                    assert_eq!(reference.0.vertices, result.0.vertices);
                    assert_eq!(reference.0.triangles, result.0.triangles);
                    assert_eq!(reference.1, result.1);
                }
            }
        }
    }
}
