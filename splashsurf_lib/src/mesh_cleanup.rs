//! Implementation of the mesh cleanup for marching cubes meshes, see [`marching_cubes_cleanup`](crate::postprocessing::marching_cubes_cleanup)
//!
//! The cleanup collapses all neighboring vertices with the same nearest grid point (a *cluster*) into a single
//! vertex. Small meshes are processed sequentially in a [`HalfEdgeTriMesh`] of the whole mesh. Building this
//! data structure for a large mesh and collapsing its edges is bound by the memory bandwidth, so large meshes
//! are processed in [spatial blocks](CleanupBlocks) that fit into the cache instead.
//!
//! # Overview
//! The entry point is [`marching_cubes_cleanup_impl`]. It determines the [nearest grid point](nearest_grid_points) of
//! every vertex and calls [`cleanup_sequentially`] or [`cleanup_in_blocks`]. Both perform the collapses with
//! [`Displacement::collapse_into`]. The cleanup in blocks consists of the following steps:
//!  1. **Assignment to blocks** ([`BlockGrid`], [`rank_blocks`], [`BlockTriangles`]): every vertex belongs to the block
//!     of its nearest grid point, so a cluster is never split between blocks. Every block gets a list of all
//!     triangles with at least one of its vertices.
//!  2. **Processing of the blocks** ([`process_blocks`], [`BlockMesh`]): each block builds a small half-edge mesh of its
//!     triangles, performs all collapses that do not affect vertices of other blocks, and marks the clusters that
//!     are not finished because of this. The result is stored in two parts ([`PartBuffers`], [`PartStorage`]): the
//!     *interior* is final, the *border* contains everything that can be changed by the next step.
//!  3. **Processing of the borders** ([`process_borders`], [`BorderState`]): the unfinished clusters (a few percent of the
//!     vertices) are processed in the same way in a few rounds with shifted blocks. Only the triangles around
//!     these clusters are required. The rounds only record which vertices were merged ([`MergedVertices`]).
//!  4. **Update of the borders** ([`merge_borders`]): the triangles and the vertex connectivity of the border of each block
//!     are updated for the merged vertices.
//!  5. **Final mesh** ([`assemble_mesh`]): all parts are concatenated and the vertices are renumbered.
//!
//! # Independence of the blocks
//! The blocks can be processed at the same time without seeing the changes of each other:
//!  - A collapse is only performed if all vertices in the one-rings of the merged vertices belong to the block (i.e. none
//!    is [`Foreign`](VertexKind::Foreign)). All triangles that are changed by the collapse are therefore only changed by
//!    this block, and the check whether the collapse is legal is based on complete one-rings.
//!  - In the rounds for the borders, vertices that are not part of an unfinished cluster are
//!    [`Static`](VertexKind::Static). They may occur in several blocks, but they are neither merged nor moved. Their lists of
//!    neighbors are only updated at the end (see [`merge_border`]).
//!  - Every triangle is returned by exactly one block: by the block of its first vertex when the parts of the mesh are
//!    collected and by the block of its first unfinished vertex in the rounds for the borders.
//!
//! The results of the blocks are always combined in the order of the blocks and never depend on the scheduling,
//! so the output is deterministic and does not depend on the number of threads.

use crate::chunked_storage::{ChunkedSlice, ChunkedStorage, PerThread};
use crate::halfedge_mesh::HalfEdgeTriMesh;
use crate::mesh::{TriMesh3d, VertexVertexConnectivity};
use crate::uniform_grid::UniformCartesianCubeGrid3d;
use crate::utils::{
    UnsafeSlice, as_atomic_u32, par_extend_by_offsets, par_for_each_range_mut,
    par_offsets_from_lengths, par_true_indices,
};
use crate::{Index, MapType, Real, profile};
use log::debug;
use nalgebra::Vector3;
use rayon::prelude::*;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// Spatial blocks for the parallel [mesh cleanup](self)
///
/// The default sizes were chosen based on timings of large meshes. They only affect the order of the collapses.
#[derive(Copy, Clone, Debug)]
pub(crate) struct CleanupBlocks {
    /// Edge length of the cubic blocks in grid points: the half-edge mesh of a block should fit into the cache of a
    /// thread, but smaller blocks have more clusters at their borders
    pub block_size: u32,
    /// Meshes with fewer vertices are processed sequentially as a whole (they consist of only a few blocks)
    pub min_vertices: usize,
    /// The clusters at the borders are processed in a single block if they have fewer triangles in total
    pub min_border_triangles: usize,
}

impl Default for CleanupBlocks {
    fn default() -> Self {
        Self {
            block_size: 64,
            min_vertices: 1 << 15,
            min_border_triangles: 20_000,
        }
    }
}

/// Statistics of the parallel [mesh cleanup](self) (for tests and logging)
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct CleanupStats {
    /// Number of blocks with vertices (zero if the mesh was processed sequentially)
    pub blocks: usize,
    /// Number of vertices in clusters at the borders of the blocks
    pub border_vertices: usize,
    /// Number of rounds for the clusters at the borders of the blocks
    pub border_rounds: usize,
}

/// Implementation of [`marching_cubes_cleanup`](crate::postprocessing::marching_cubes_cleanup), processes the mesh in blocks if `blocks` is given
pub(crate) fn marching_cubes_cleanup_impl<I: Index, R: Real>(
    mesh: &mut TriMesh3d<R>,
    grid: &UniformCartesianCubeGrid3d<I, R>,
    max_rel_snap_distance: Option<R>,
    max_iter: usize,
    keep_vertices: bool,
    blocks: Option<CleanupBlocks>,
) -> (VertexVertexConnectivity, CleanupStats) {
    profile!("marching_cubes_cleanup");

    // Fail early with a clear message if the mesh is too large for the compact indices
    if let Err(err) = crate::limits::check_half_edge_mesh(mesh.vertices.len(), mesh.triangles.len())
    {
        panic!("{err}");
    }

    let nearest_grid_point = nearest_grid_points(&mesh.vertices, grid);
    let displacement = Displacement {
        grid,
        max_snap_distance_sq: max_rel_snap_distance
            .map(|factor| (factor * grid.cell_size()).powi(2)),
        max_iter,
    };

    if let Some(blocks) = blocks
        && mesh.vertices.len() >= blocks.min_vertices
        && max_iter > 0
    {
        if let Some(result) = cleanup_in_blocks(
            mesh,
            &nearest_grid_point,
            &displacement,
            keep_vertices,
            &blocks,
        ) {
            return result;
        }
        debug!("Mesh cleanup: the mesh cannot be processed in blocks, processing it sequentially");
    }

    let connectivity =
        cleanup_sequentially(mesh, &nearest_grid_point, &displacement, keep_vertices);
    (connectivity, CleanupStats::default())
}

/// Cleanup of the whole mesh in index order of the vertices
fn cleanup_sequentially<I: Index, R: Real>(
    mesh: &mut TriMesh3d<R>,
    nearest_grid_point: &[I],
    displacement: &Displacement<I, R>,
    keep_vertices: bool,
) -> VertexVertexConnectivity {
    profile!("mesh displacement");
    let mut he_mesh = HalfEdgeTriMesh::from(std::mem::take(mesh));

    // Tracks per vertex how many collapsed vertices contributed to its position
    let mut vertex_sum_count = vec![1_u32; he_mesh.vertices.len()];
    // Buffer for vertices that should get collapsed
    let mut vertex_buffer = Vec::new();
    // Collapse candidates of the previous iteration
    let mut previous_candidates: Option<Vec<usize>> = None;

    for _ in 0..displacement.max_iter {
        profile!("mesh displacement iteration");

        // Only vertices with a neighbor that has the same nearest grid point can trigger a collapse.
        // This property cannot be gained during an iteration: a collapse of `w` into `u` only replaces
        // a neighbor `w` by `u` which has the same nearest grid point as `w`. Therefore, visiting only
        // these candidates (in the same order) gives exactly the same result as visiting all vertices.
        // For the same reason, the candidates of an iteration are a subset of the candidates of the
        // previous iteration, so only the first iteration has to check all vertices.
        let candidates: Vec<usize> = {
            profile!("find collapse candidates");
            let is_candidate = |v0: usize| {
                he_mesh.is_valid_vertex(v0)
                    && he_mesh
                        .vertex_one_ring(v0)
                        .any(|v1| nearest_grid_point[v0] == nearest_grid_point[v1])
            };
            match previous_candidates.take() {
                None => {
                    let flags = (0..he_mesh.vertices.len())
                        .into_par_iter()
                        .map(is_candidate)
                        .collect::<Vec<_>>();
                    par_true_indices(&flags)
                }
                Some(previous) => previous
                    .into_par_iter()
                    .filter(|&v0| is_candidate(v0))
                    .collect(),
            }
        };

        let mut collapse_count = 0;
        for &v0 in &candidates {
            collapse_count += displacement
                .collapse_into(
                    &mut he_mesh,
                    nearest_grid_point,
                    &mut vertex_sum_count,
                    v0,
                    &mut vertex_buffer,
                    |_| true,
                )
                .expect("collapses without restrictions are never blocked");
        }
        if collapse_count == 0 {
            break;
        }
        previous_candidates = Some(candidates);
    }

    let connectivity;
    (*mesh, connectivity) = he_mesh.into_parts(keep_vertices);
    connectivity
}

/// Cleanup of the mesh in spatial blocks (see the [module documentation](self))
///
/// Returns `None` without modifying the mesh if it cannot be processed in blocks: if it is not manifold, has
/// vertices without triangles or if the grid has too many blocks.
fn cleanup_in_blocks<I: Index, R: Real>(
    mesh: &mut TriMesh3d<R>,
    nearest_grid_point: &[I],
    displacement: &Displacement<I, R>,
    keep_vertices: bool,
    blocks: &CleanupBlocks,
) -> Option<(VertexVertexConnectivity, CleanupStats)> {
    let grid = displacement.grid;
    let num_vertices = mesh.vertices.len();

    // 1. Assignment to blocks
    let block_grid = BlockGrid::new(grid, blocks.block_size, 0)?;
    let (rank_of, num_blocks) = rank_blocks(num_vertices, block_grid.num_blocks()?, |v| {
        block_grid.block_of(grid, nearest_grid_point[v])
    });
    let block_triangles = BlockTriangles::new(&mesh.triangles, &rank_of, num_blocks);

    // 2. Processing of the blocks
    // Used for the local vertex indices of the blocks and later for the new vertex indices
    let mut index_buffer = vec![0_u32; num_vertices];
    let workspaces = PerThread::<BlockMesh<I, R>>::default();
    let ProcessedBlocks {
        storages: block_storages,
        parts,
        unfinished_sum_count,
    } = process_blocks(
        mesh,
        nearest_grid_point,
        displacement,
        &rank_of,
        &block_triangles,
        &mut index_buffer,
        &workspaces,
    )?;
    drop((rank_of, block_triangles));
    // Interior and border of each block
    let parts: Vec<[MeshPart<R>; 2]> = parts
        .into_iter()
        .map(|parts| parts.map(|part| PartStorage::get(&block_storages, part)))
        .collect();

    // 3. Processing of the borders (from here on, the mesh is modified)
    let mut positions = std::mem::take(&mut mesh.vertices);
    {
        let positions = UnsafeSlice::new(&mut positions);
        parts.par_iter().for_each(|[_, border]| {
            for (&v, position) in border.vertex_indices.iter().zip(border.positions) {
                assert!((v as usize) < positions.len());
                // SAFETY: In bounds (checked above). No index occurs twice in all borders: the parts of a block
                // only contain vertices of the block (`rank_of[v] == block`), and `build_block_mesh` adds each of
                // them only once to the mesh of its block (due to `local_plus_one`).
                unsafe { *positions.get_mut_unchecked(v as usize) = *position };
            }
        });
    }

    let mut state = BorderState {
        nearest_grid_point,
        positions,
        unfinished_sum_count,
        merged: MergedVertices {
            parents: vec![0; num_vertices],
        },
    };
    let border_vertices = parts
        .par_iter()
        .flat_map_iter(|[_, border]| border.vertex_indices)
        .filter(|&&v| state.is_unfinished(v))
        .count();
    let border_triangles = parts
        .par_iter()
        .flat_map_iter(|[_, border]| border.triangles)
        .filter(|tri| state.has_unfinished_vertex(tri))
        .copied()
        .collect();
    let border_rounds = process_borders(
        &mut state,
        border_triangles,
        displacement,
        blocks,
        &workspaces,
    );
    let BorderState {
        positions, merged, ..
    } = state;
    let stats = CleanupStats {
        blocks: num_blocks,
        border_vertices,
        border_rounds,
    };
    debug!(
        "Mesh cleanup: {} blocks, {} vertices in clusters at the borders of blocks were processed in {} rounds",
        stats.blocks, stats.border_vertices, stats.border_rounds
    );

    // 4. Update of the borders
    let (border_storages, borders) = merge_borders(&parts, &merged, &positions, &workspaces);
    let parts: Vec<MeshPart<R>> = parts
        .iter()
        .zip(borders)
        .flat_map(|(&[interior, _], border)| [interior, PartStorage::get(&border_storages, border)])
        .collect();

    // 5. Final mesh
    let connectivity = assemble_mesh(mesh, &parts, positions, index_buffer, keep_vertices);

    {
        profile!("free memory");
        // Freeing large allocations is expensive (unmapping of the memory)
        drop(parts);
        rayon::join(
            || workspaces.into_values().into_par_iter().for_each(drop),
            || {
                block_storages
                    .into_par_iter()
                    .chain(border_storages)
                    .for_each(drop)
            },
        );
    }
    Some((connectivity, stats))
}

// --- Clusters and their collapses (used by the sequential cleanup and by the blocks) ---

/// Returns the flat index of the nearest grid point of each vertex
fn nearest_grid_points<I: Index, R: Real>(
    vertices: &[Vector3<R>],
    grid: &UniformCartesianCubeGrid3d<I, R>,
) -> Vec<I> {
    profile!("determine nearest grid points");
    vertices
        .par_iter()
        .map(|v| {
            let point = grid
                .nearest_point(v)
                .expect("mesh vertices must be inside of the grid");
            grid.flatten_point_index(&point)
        })
        .collect()
}

/// Parameters of the mesh displacement (collapses of vertices with the same nearest grid point)
struct Displacement<'a, I: Index, R: Real> {
    grid: &'a UniformCartesianCubeGrid3d<I, R>,
    /// Maximum squared distance to the nearest grid point of vertices that may be collapsed
    max_snap_distance_sq: Option<R>,
    max_iter: usize,
}

impl<I: Index, R: Real> Displacement<'_, I, R> {
    /// Collapses all neighbors of `v0` with the same nearest grid point into `v0`, returns the number of collapses
    ///
    /// Returns `None` without modifying the mesh if one of the affected vertices (the neighbors of `v0` and of
    /// the vertices to collapse) must not be modified according to the given function. Otherwise,
    /// `vertex_buffer` contains the vertices that were selected for a collapse. The collapse of some of them may have been
    /// illegal, they are still valid in this case.
    #[inline(always)]
    fn collapse_into(
        &self,
        mesh: &mut HalfEdgeTriMesh<R>,
        nearest_grid_point: &[I],
        vertex_sum_count: &mut [u32],
        v0: usize,
        vertex_buffer: &mut Vec<usize>,
        can_modify: impl Fn(usize) -> bool,
    ) -> Option<usize> {
        vertex_buffer.clear();
        if !mesh.is_valid_vertex(v0) {
            return Some(0);
        }

        // Neighbors with the same nearest grid point
        let mut can_modify_one_ring = true;
        for v1 in mesh.vertex_one_ring(v0) {
            can_modify_one_ring &= can_modify(v1);
            if nearest_grid_point[v0] == nearest_grid_point[v1] {
                vertex_buffer.push(v1);
            }
        }
        if vertex_buffer.is_empty() {
            return Some(0);
        }
        if !can_modify_one_ring {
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
                    if (mesh.vertices[v0] - grid_point).norm_squared() <= max_snap_distance_sq =>
                {
                    // Ensure that other vertex is close enough to grid vertex
                    vertex_buffer.retain(|&v1| {
                        (mesh.vertices[v1] - grid_point).norm_squared() <= max_snap_distance_sq
                    });
                }
                _ => vertex_buffer.clear(),
            }
        }

        if !vertex_buffer
            .iter()
            .all(|&v1| mesh.vertex_one_ring(v1).all(&can_modify))
        {
            return None;
        }

        let mut collapse_count = 0;
        for &v1 in vertex_buffer.iter() {
            if mesh.is_valid_vertex(v1)
                && let Some(he) = mesh.half_edge(v1, v0)
                && mesh.try_half_edge_collapse(he).is_ok()
            {
                collapse_count += 1;

                // Move to averaged position
                let pos_v0 = mesh.vertices[v0];
                let pos_v1 = mesh.vertices[v1];

                let (n0, n1) = (vertex_sum_count[v0], vertex_sum_count[v1]);

                let n_new = n0 + n1;
                let pos_new = (pos_v0.scale(R::from_u32(n0).unwrap())
                    + pos_v1.scale(R::from_u32(n1).unwrap()))
                .unscale(R::from_u32(n_new).unwrap());

                vertex_sum_count[v0] = n_new;
                mesh.vertices[v0] = pos_new;
            }
        }

        Some(collapse_count)
    }
}

// --- Assignment of the vertices and triangles to blocks ---

/// Cubic blocks of grid points
struct BlockGrid {
    /// Edge length of the blocks in grid points
    block_size: u64,
    /// Number of grid points by which the blocks are shifted along each axis (to the negative direction)
    shift: u64,
    /// Number of blocks per axis
    dims: [u64; 3],
}

impl BlockGrid {
    /// Divides the grid into blocks, returns `None` if the number of blocks is too large for `u64`
    fn new<I: Index, R: Real>(
        grid: &UniformCartesianCubeGrid3d<I, R>,
        block_size: u32,
        shift: u32,
    ) -> Option<Self> {
        let (block_size, shift) = (u64::from(block_size), u64::from(shift));
        let mut dims = [0; 3];
        for (dim, points) in dims.iter_mut().zip(grid.points_per_dim()) {
            *dim = points.to_u64()?.checked_add(shift)?.div_ceil(block_size);
        }
        let block_grid = Self {
            block_size,
            shift,
            dims,
        };
        block_grid.num_blocks().map(|_| block_grid)
    }

    /// Total number of blocks, `None` if it does not fit into `u64`
    fn num_blocks(&self) -> Option<u64> {
        let [x, y, z] = self.dims;
        x.checked_mul(y)?.checked_mul(z)
    }

    /// Returns the index of the block of a grid point
    fn block_of<I: Index, R: Real>(
        &self,
        grid: &UniformCartesianCubeGrid3d<I, R>,
        grid_point: I,
    ) -> u64 {
        let point = grid
            .try_unflatten_point_index(grid_point)
            .expect("nearest grid point must be part of the grid");
        let [x, y, z] = point.index().map(|i| {
            let i = i.to_u64().expect("grid point index must be non-negative");
            (i + self.shift) / self.block_size
        });
        (x * self.dims[1] + y) * self.dims[2] + z
    }
}

/// Returns the rank of the block of each vertex among the blocks with vertices, and the number of these blocks
fn rank_blocks(
    num_vertices: usize,
    num_blocks: u64,
    block_of: impl Fn(usize) -> u64 + Sync,
) -> (Vec<u32>, usize) {
    profile!("determine blocks of vertices");
    // The memory for the lookup table should be at most proportional to the size of the mesh
    if num_blocks <= (4 * num_vertices as u64 + (1 << 20)).min(u64::from(u32::MAX)) {
        // Lookup table of all blocks, first used to mark the blocks with vertices
        let mut table = vec![0_u32; num_blocks as usize];
        let mut ranks: Vec<u32> = {
            let used = as_atomic_u32(&mut table);
            (0..num_vertices)
                .into_par_iter()
                .map(|v| {
                    let block = block_of(v);
                    let used = &used[block as usize];
                    // Avoid writes to shared cache lines
                    if used.load(Relaxed) == 0 {
                        used.store(1, Relaxed);
                    }
                    block as u32
                })
                .collect()
        };
        let mut num_used = 0;
        for entry in &mut table {
            let is_used = *entry;
            *entry = num_used;
            num_used += is_used;
        }
        ranks
            .par_iter_mut()
            .for_each(|block| *block = table[*block as usize]);
        (ranks, num_used as usize)
    } else {
        // Few vertices in a huge grid
        let blocks: Vec<u64> = (0..num_vertices).into_par_iter().map(&block_of).collect();
        let mut used = blocks.clone();
        used.par_sort_unstable();
        used.dedup();
        let ranks = blocks
            .par_iter()
            .map(|block| used.binary_search(block).unwrap() as u32)
            .collect();
        (ranks, used.len())
    }
}

/// Lists of the triangles of each block
struct BlockTriangles {
    /// Start of the list of each block, followed by the total number of entries
    offsets: Vec<usize>,
    /// Triangle indices of all lists (in increasing order per list)
    triangles: Vec<u32>,
}

impl BlockTriangles {
    /// Collects all triangles with at least one vertex in each block, `rank_of` is the block of each vertex
    fn new(triangles: &[[usize; 3]], rank_of: &[u32], num_blocks: usize) -> Self {
        profile!("sort triangles into blocks");

        // Calls the function for all (distinct) blocks of a triangle
        fn for_each_block(tri: &[usize; 3], rank_of: &[u32], mut f: impl FnMut(usize)) {
            let [a, b, c] = tri.map(|v| rank_of[v]);
            f(a as usize);
            if b != a {
                f(b as usize);
            }
            if c != a && c != b {
                f(c as usize);
            }
        }

        // Counting sort of contiguous chunks of the triangles (the result does not depend on the chunks). Every chunk
        // has one counter per block and the prefix sum of the counters is sequential, so there are fewer chunks if
        // the blocks contain only a few triangles (e.g. for spray).
        let max_counters = triangles.len() / 4 + (1 << 16);
        let num_chunks = (4 * rayon::current_num_threads())
            .min(max_counters / num_blocks.max(1))
            .max(1);
        let chunk_len = triangles.len().div_ceil(num_chunks).max(1);

        let mut cursors: Vec<Vec<u32>> = triangles
            .par_chunks(chunk_len)
            .map(|chunk| {
                let mut counts = vec![0_u32; num_blocks];
                for tri in chunk {
                    for_each_block(tri, rank_of, |block| counts[block] += 1);
                }
                counts
            })
            .collect();

        // Replace the counts by the start of the entries of each block and chunk. The number of entries fits
        // into `u32`, as the number of half-edges (three per triangle) was checked before.
        let mut offsets = Vec::with_capacity(num_blocks + 1);
        let mut sum = 0_usize;
        for block in 0..num_blocks {
            offsets.push(sum);
            for chunk in &mut cursors {
                let count = chunk[block];
                chunk[block] = sum as u32;
                sum += count as usize;
            }
        }
        offsets.push(sum);
        assert!(sum <= u32::MAX as usize, "too many triangles");

        let mut lists = vec![0_u32; sum];
        {
            let lists = as_atomic_u32(&mut lists);
            triangles
                .par_chunks(chunk_len)
                .zip(cursors.par_iter_mut())
                .enumerate()
                .for_each(|(chunk_idx, (chunk, cursors))| {
                    for (i, tri) in chunk.iter().enumerate() {
                        let tri_idx = (chunk_idx * chunk_len + i) as u32;
                        for_each_block(tri, rank_of, |block| {
                            lists[cursors[block] as usize].store(tri_idx, Relaxed);
                            cursors[block] += 1;
                        });
                    }
                });
        }

        Self {
            offsets,
            triangles: lists,
        }
    }

    fn num_blocks(&self) -> usize {
        self.offsets.len() - 1
    }

    fn of_block(&self, block: usize) -> &[u32] {
        &self.triangles[self.offsets[block]..self.offsets[block + 1]]
    }
}

// --- Processing of the blocks ---

/// Result of [`process_blocks`]
struct ProcessedBlocks<R: Real> {
    storages: Vec<PartStorage<R>>,
    /// Location of the interior and the border of each block in the storages
    parts: Vec<[PartLocation; 2]>,
    /// See [`BorderState::unfinished_sum_count`]
    unfinished_sum_count: Vec<u32>,
}

/// Performs the collapses inside of all blocks in parallel, every vertex is part of the result of only one block
///
/// The mesh is not modified. Returns `None` if it is not manifold or has vertices without triangles. The
/// `index_buffer` (one entry per vertex) has to be filled with zeros and is overwritten.
fn process_blocks<I: Index, R: Real>(
    mesh: &TriMesh3d<R>,
    nearest_grid_point: &[I],
    displacement: &Displacement<I, R>,
    rank_of: &[u32],
    block_triangles: &BlockTriangles,
    index_buffer: &mut [u32],
    workspaces: &PerThread<BlockMesh<I, R>>,
) -> Option<ProcessedBlocks<R>> {
    profile!("process blocks");
    let num_vertices = mesh.vertices.len();
    let mut unfinished_sum_count = vec![0_u32; num_vertices];
    let storages = PerThread::<PartStorage<R>>::default();

    let results: Option<Vec<_>> = {
        let local_plus_one = as_atomic_u32(index_buffer);
        let unfinished_sum_count = as_atomic_u32(&mut unfinished_sum_count);
        (0..block_triangles.num_blocks())
            .into_par_iter()
            .with_max_len(1)
            .map(|block| {
                workspaces.with(|_, workspace| {
                    let num_own_vertices = build_block_mesh(
                        workspace,
                        mesh,
                        nearest_grid_point,
                        block as u32,
                        rank_of,
                        block_triangles.of_block(block),
                        local_plus_one,
                    );
                    if !workspace.mesh.rebuild_half_edges() {
                        return None;
                    }
                    workspace.collapse_clusters(displacement, |_, _| {});
                    for (v, _) in workspace
                        .is_unfinished
                        .iter()
                        .enumerate()
                        .filter(|(_, is_unfinished)| **is_unfinished)
                    {
                        unfinished_sum_count[workspace.global[v] as usize]
                            .store(workspace.sum_count[v], Relaxed);
                    }
                    workspace.collect_parts();
                    let parts = storages.with(|index, storage| {
                        [
                            storage.push(index, &workspace.interior),
                            storage.push(index, &workspace.border),
                        ]
                    });
                    Some((parts, num_own_vertices))
                })
            })
            .collect()
    };
    let results = results?;
    if results.iter().map(|(_, n)| n).sum::<usize>() != num_vertices {
        // Some vertices are not part of a triangle
        return None;
    }

    Some(ProcessedBlocks {
        storages: storages.into_values(),
        parts: results.into_iter().map(|(parts, _)| parts).collect(),
        unfinished_sum_count,
    })
}

/// Collects the vertices and triangles of a block (without the half-edges), returns the number of vertices that belong to the block
///
/// The entries of the vertices of the block in `local_plus_one` have to be zero and are overwritten.
fn build_block_mesh<I: Index, R: Real>(
    block_mesh: &mut BlockMesh<I, R>,
    mesh: &TriMesh3d<R>,
    nearest_grid_point: &[I],
    block: u32,
    rank_of: &[u32],
    triangles: &[u32],
    local_plus_one: &[AtomicU32],
) -> usize {
    let mut num_own_vertices = 0;
    block_mesh.clear();
    for &t in triangles {
        let tri = mesh.triangles[t as usize].map(|v| {
            let is_own = rank_of[v] == block;
            // A lookup in the array is faster but the array is only available for the vertices of the block
            let existing = if is_own {
                local_plus_one[v].load(Relaxed).checked_sub(1)
            } else {
                block_mesh.local.get(&(v as u32)).copied()
            };
            let local = existing.unwrap_or_else(|| {
                let kind = if is_own {
                    VertexKind::Own
                } else {
                    VertexKind::Foreign
                };
                let local = block_mesh.add_vertex(
                    v as u32,
                    kind,
                    mesh.vertices[v],
                    nearest_grid_point[v],
                    1,
                );
                if is_own {
                    num_own_vertices += 1;
                    local_plus_one[v].store(local + 1, Relaxed);
                } else {
                    block_mesh.local.insert(v as u32, local);
                }
                local
            });
            local as usize
        });
        block_mesh.mesh.triangles.push(tri);
    }
    num_own_vertices
}

/// The mesh of a block and buffers for its processing (reused for all blocks processed by a thread)
#[derive(Default)]
struct BlockMesh<I: Index, R: Real> {
    /// All triangles with at least one vertex of the block (complete one-rings only for the vertices of the block)
    mesh: HalfEdgeTriMesh<R>,
    /// Index in the input mesh for each vertex
    global: Vec<u32>,
    /// Index in this mesh of vertices of the input mesh
    local: MapType<u32, u32>,
    kind: Vec<VertexKind>,
    nearest_grid_point: Vec<I>,
    /// Number of vertices of the input mesh that contributed to the position of each vertex
    sum_count: Vec<u32>,
    /// Whether each vertex is part of a cluster that is not finished due to vertices of other blocks
    is_unfinished: Vec<bool>,
    // Buffers
    vertex_buffer: Vec<usize>,
    candidates: Vec<usize>,
    cluster: Vec<usize>,
    visited: Vec<bool>,
    interior: PartBuffers<R>,
    border: PartBuffers<R>,
}

impl<I: Index, R: Real> BlockMesh<I, R> {
    /// Removes all vertices and triangles
    fn clear(&mut self) {
        self.mesh.vertices.clear();
        self.mesh.triangles.clear();
        self.global.clear();
        self.local.clear();
        self.kind.clear();
        self.nearest_grid_point.clear();
        self.sum_count.clear();
    }

    /// Adds a vertex and returns its index, the triangles have to be added separately
    #[inline(always)]
    fn add_vertex(
        &mut self,
        global: u32,
        kind: VertexKind,
        position: Vector3<R>,
        nearest_grid_point: I,
        sum_count: u32,
    ) -> u32 {
        self.global.push(global);
        self.kind.push(kind);
        self.mesh.vertices.push(position);
        self.nearest_grid_point.push(nearest_grid_point);
        self.sum_count.push(sum_count);
        (self.global.len() - 1) as u32
    }

    /// Performs all collapses of vertices of the block that do not affect vertices of other blocks
    ///
    /// Calls `on_merge` with the indices (in the input mesh) of each removed vertex and the vertex it was
    /// merged into. Afterwards, `is_unfinished` marks the clusters which require further collapses.
    fn collapse_clusters(
        &mut self,
        displacement: &Displacement<I, R>,
        mut on_merge: impl FnMut(u32, u32),
    ) {
        let Self {
            mesh,
            global,
            kind,
            nearest_grid_point,
            sum_count,
            vertex_buffer,
            candidates,
            ..
        } = self;

        candidates.clear();
        candidates.extend((0..kind.len()).filter(|&v| {
            kind[v] == VertexKind::Own
                && mesh
                    .vertex_one_ring(v)
                    .any(|w| nearest_grid_point[w] == nearest_grid_point[v])
        }));
        for _ in 0..displacement.max_iter {
            let mut collapse_count = 0;
            candidates.retain(|&v| {
                let Some(count) = displacement.collapse_into(
                    mesh,
                    nearest_grid_point,
                    sum_count,
                    v,
                    vertex_buffer,
                    |w| kind[w] != VertexKind::Foreign,
                ) else {
                    return false;
                };
                collapse_count += count;
                if count > 0 {
                    for &w in vertex_buffer.iter().filter(|&&w| !mesh.is_valid_vertex(w)) {
                        on_merge(global[w], global[v]);
                    }
                }
                // Without other vertices in the cluster, there is nothing left to do
                !vertex_buffer.is_empty()
            });
            if collapse_count == 0 {
                break;
            }
        }

        self.mark_unfinished_clusters();
    }

    /// Marks all vertices of clusters that have more than one vertex and a neighbor in another block
    ///
    /// Clusters are always marked as a whole, as all of their vertices have to be available with their complete
    /// one-rings to continue with the collapses in another block. Clusters without neighbors in other
    /// blocks are finished: their remaining collapses are illegal or exceed the snap distance (or the maximum number of
    /// iterations was reached).
    fn mark_unfinished_clusters(&mut self) {
        let Self {
            mesh,
            kind,
            nearest_grid_point,
            is_unfinished,
            cluster,
            visited,
            ..
        } = self;
        let n = kind.len();
        is_unfinished.clear();
        is_unfinished.resize(n, false);
        visited.clear();
        visited.resize(n, false);

        for v in 0..n {
            if kind[v] != VertexKind::Own || visited[v] || !mesh.is_valid_vertex(v) {
                continue;
            }
            visited[v] = true;
            cluster.clear();
            cluster.push(v);
            let mut has_foreign_neighbor = false;
            let mut next = 0;
            while let Some(&u) = cluster.get(next) {
                next += 1;
                for w in mesh.vertex_one_ring(u) {
                    if nearest_grid_point[w] == nearest_grid_point[u] {
                        if !visited[w] {
                            visited[w] = true;
                            cluster.push(w);
                        }
                    } else {
                        has_foreign_neighbor |= kind[w] == VertexKind::Foreign;
                    }
                }
            }
            if has_foreign_neighbor && cluster.len() > 1 {
                for &u in cluster.iter() {
                    is_unfinished[u] = true;
                }
            }
        }
    }

    /// Whether the vertex can be modified by the rounds for the borders
    #[inline(always)]
    fn is_modified_later(&self, v: usize) -> bool {
        self.is_unfinished[v] || self.kind[v] == VertexKind::Foreign
    }

    /// Copies the remaining mesh of the block into the buffers for the interior and the border
    fn collect_parts(&mut self) {
        let mut interior = std::mem::take(&mut self.interior);
        let mut border = std::mem::take(&mut self.border);
        interior.clear();
        border.clear();

        for v in 0..self.kind.len() {
            if self.kind[v] != VertexKind::Own || !self.mesh.is_valid_vertex(v) {
                continue;
            }
            let is_border = self.is_modified_later(v)
                || self
                    .mesh
                    .vertex_one_ring(v)
                    .any(|w| self.is_modified_later(w));
            let part = if is_border {
                &mut border
            } else {
                &mut interior
            };
            part.push_vertex(
                self.global[v],
                self.mesh.vertices[v],
                self.mesh.vertex_one_ring(v).map(|w| self.global[w]),
            );
        }
        for (t, tri) in self.mesh.triangles.iter().enumerate() {
            // Every triangle belongs to the block of its first vertex
            if self.kind[tri[0]] == VertexKind::Own && self.mesh.is_valid_triangle(t) {
                let part = if tri.iter().any(|&v| self.is_modified_later(v)) {
                    &mut border
                } else {
                    &mut interior
                };
                part.triangles.push(tri.map(|v| self.global[v]));
            }
        }

        self.interior = interior;
        self.border = border;
    }
}

/// Role of a vertex in the mesh of a block
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum VertexKind {
    /// Vertex that is not part of an unfinished cluster (only for the borders)
    Static,
    /// Vertex that belongs to the block
    Own,
    /// Vertex that belongs to another block, which may modify it at the same time
    Foreign,
}

// --- Parts of the resulting mesh ---

/// Buffers for a part of the resulting mesh, all indices refer to the vertices of the input mesh
#[derive(Default)]
struct PartBuffers<R: Real> {
    vertex_indices: Vec<u32>,
    positions: Vec<Vector3<R>>,
    /// Number of neighbors of each vertex
    num_neighbors: Vec<u32>,
    /// Concatenated neighbors of all vertices
    neighbors: Vec<u32>,
    triangles: Vec<[u32; 3]>,
}

impl<R: Real> PartBuffers<R> {
    fn clear(&mut self) {
        self.vertex_indices.clear();
        self.positions.clear();
        self.num_neighbors.clear();
        self.neighbors.clear();
        self.triangles.clear();
    }

    fn push_vertex(
        &mut self,
        index: u32,
        position: Vector3<R>,
        neighbors: impl Iterator<Item = u32>,
    ) {
        let start = self.neighbors.len();
        self.neighbors.extend(neighbors);
        self.vertex_indices.push(index);
        self.positions.push(position);
        self.num_neighbors
            .push((self.neighbors.len() - start) as u32);
    }
}

/// Storage of the parts of the resulting mesh computed by one thread
#[derive(Default)]
struct PartStorage<R: Real> {
    vertex_indices: ChunkedStorage<u32>,
    positions: ChunkedStorage<Vector3<R>>,
    num_neighbors: ChunkedStorage<u32>,
    neighbors: ChunkedStorage<u32>,
    triangles: ChunkedStorage<[u32; 3]>,
}

impl<R: Real> PartStorage<R> {
    /// Copies the part from the buffers into the storage
    fn push(&mut self, storage: usize, part: &PartBuffers<R>) -> PartLocation {
        PartLocation {
            storage,
            vertex_indices: self.vertex_indices.push(&part.vertex_indices),
            positions: self.positions.push(&part.positions),
            num_neighbors: self.num_neighbors.push(&part.num_neighbors),
            neighbors: self.neighbors.push(&part.neighbors),
            triangles: self.triangles.push(&part.triangles),
        }
    }

    fn get(storages: &[Self], location: PartLocation) -> MeshPart<'_, R> {
        let storage = &storages[location.storage];
        MeshPart {
            vertex_indices: storage.vertex_indices.get(location.vertex_indices),
            positions: storage.positions.get(location.positions),
            num_neighbors: storage.num_neighbors.get(location.num_neighbors),
            neighbors: storage.neighbors.get(location.neighbors),
            triangles: storage.triangles.get(location.triangles),
        }
    }
}

/// Location of a part of the resulting mesh in the storage of the thread that computed it
#[derive(Copy, Clone)]
struct PartLocation {
    storage: usize,
    vertex_indices: ChunkedSlice,
    positions: ChunkedSlice,
    num_neighbors: ChunkedSlice,
    neighbors: ChunkedSlice,
    triangles: ChunkedSlice,
}

/// A part of the resulting mesh (borrowed from its [`PartStorage`]), see [`PartBuffers`]
#[derive(Copy, Clone)]
struct MeshPart<'a, R: Real> {
    vertex_indices: &'a [u32],
    positions: &'a [Vector3<R>],
    num_neighbors: &'a [u32],
    neighbors: &'a [u32],
    triangles: &'a [[u32; 3]],
}

// --- Clusters at the borders of the blocks ---

/// Performs the collapses of the clusters at the borders of the blocks, returns the number of rounds
///
/// The triangles have to be all triangles around the unfinished clusters. Every round processes them in blocks
/// that are shifted compared to the previous round, so most clusters are in the interior of a block in one of the
/// rounds. The last round uses a single block, so no unfinished clusters remain.
fn process_borders<I: Index, R: Real>(
    state: &mut BorderState<I, R>,
    mut triangles: Vec<[u32; 3]>,
    displacement: &Displacement<I, R>,
    blocks: &CleanupBlocks,
    workspaces: &PerThread<BlockMesh<I, R>>,
) -> usize {
    profile!("process borders");
    let grid = displacement.grid;

    // Shift of the blocks in the first rounds
    let size = blocks.block_size;
    let shifts = [size / 2, size / 4, 3 * (size / 4)];

    let mut rounds = 0;
    while !triangles.is_empty() {
        let shift = shifts
            .get(rounds)
            .filter(|_| triangles.len() >= blocks.min_border_triangles);
        let block_grid = shift.and_then(|&shift| BlockGrid::new(grid, size, shift));
        let nearest_grid_point = state.nearest_grid_point;
        let block_of = |v: u32| match &block_grid {
            Some(block_grid) => block_grid.block_of(grid, nearest_grid_point[v as usize]),
            None => 0,
        };

        let results: Vec<BorderBlockResult<R>> = state
            .sort_triangles_by_block(&triangles, block_of)
            .chunk_by(|a, b| a.0 == b.0)
            .collect::<Vec<_>>()
            .into_par_iter()
            .with_max_len(1)
            .map(|entries| {
                let block = entries[0].0;
                let block_triangles = entries.iter().map(|&(_, t)| triangles[t as usize]);
                workspaces.with(|_, workspace| {
                    state.build_block_mesh(workspace, block_triangles, |v| block_of(v) == block);
                    process_border_block(workspace, displacement)
                })
            })
            .collect();

        for result in &results {
            state.apply(result);
        }
        triangles = results
            .iter()
            .flat_map(|result| &result.triangles)
            .filter(|tri| state.has_unfinished_vertex(tri))
            .copied()
            .collect();
        rounds += 1;
    }
    rounds
}

/// Performs the collapses in a block of a round for the borders
fn process_border_block<I: Index, R: Real>(
    block_mesh: &mut BlockMesh<I, R>,
    displacement: &Displacement<I, R>,
) -> BorderBlockResult<R> {
    let is_manifold = block_mesh.mesh.rebuild_half_edges();
    assert!(is_manifold, "legal collapses keep the mesh manifold");
    let mut merged = Vec::new();
    block_mesh.collapse_clusters(displacement, |v, target| merged.push((v, target)));

    let (mesh, global, kind) = (&block_mesh.mesh, &block_mesh.global, &block_mesh.kind);
    let mut removed = Vec::new();
    let mut vertices = Vec::new();
    for v in 0..global.len() {
        if !mesh.is_valid_vertex(v) {
            // Includes merged vertices, they are overwritten with the vertex they were merged into
            removed.push(global[v]);
        } else if kind[v] == VertexKind::Own {
            let is_unfinished = block_mesh.is_unfinished[v];
            let sum_count = if is_unfinished {
                block_mesh.sum_count[v]
            } else {
                0
            };
            vertices.push((global[v], mesh.vertices[v], sum_count));
        }
    }
    let triangles = mesh
        .triangles
        .iter()
        .enumerate()
        .filter(|&(t, tri)| {
            // Every triangle is returned by the block of its first unfinished vertex
            let first = tri.iter().find(|&&v| kind[v] != VertexKind::Static);
            mesh.is_valid_triangle(t)
                && first.is_some_and(|&v| kind[v] == VertexKind::Own)
                && tri.iter().any(|&v| block_mesh.is_modified_later(v))
        })
        .map(|(_, tri)| tri.map(|v| global[v]))
        .collect();

    BorderBlockResult {
        removed,
        merged,
        vertices,
        triangles,
    }
}

/// Result of a block in a round for the borders, all indices refer to the vertices of the input mesh
struct BorderBlockResult<R: Real> {
    /// Vertices that were removed without replacement
    removed: Vec<u32>,
    /// Vertices that were merged into another vertex
    merged: Vec<(u32, u32)>,
    /// Remaining vertices with their positions and the new value of [`BorderState::unfinished_sum_count`]
    vertices: Vec<(u32, Vector3<R>, u32)>,
    /// Triangles for the next round
    triangles: Vec<[u32; 3]>,
}

/// State of the vertices during the rounds for the borders, all vectors have one entry per vertex of the input mesh
struct BorderState<'a, I: Index, R: Real> {
    nearest_grid_point: &'a [I],
    positions: Vec<Vector3<R>>,
    /// Number of vertices of the input mesh that contributed to each vertex of an unfinished cluster, zero for
    /// all other vertices
    unfinished_sum_count: Vec<u32>,
    merged: MergedVertices,
}

impl<I: Index, R: Real> BorderState<'_, I, R> {
    /// Whether the vertex is part of an unfinished cluster
    #[inline(always)]
    fn is_unfinished(&self, v: u32) -> bool {
        self.unfinished_sum_count[v as usize] > 0
    }

    /// Whether the triangle is required to continue with the unfinished clusters
    fn has_unfinished_vertex(&self, tri: &[u32; 3]) -> bool {
        tri.iter().any(|&v| self.is_unfinished(v))
    }

    /// Assigns the triangles to the blocks of their unfinished vertices, returns the sorted pairs of blocks and triangle indices
    fn sort_triangles_by_block(
        &self,
        triangles: &[[u32; 3]],
        block_of: impl Fn(u32) -> u64 + Sync,
    ) -> Vec<(u64, u32)> {
        let mut entries: Vec<(u64, u32)> = triangles
            .par_iter()
            .enumerate()
            .flat_map_iter(|(t, tri)| {
                let blocks = tri.map(|v| self.is_unfinished(v).then(|| block_of(v)));
                (0..3).filter_map(move |i| {
                    let block = blocks[i]?;
                    (!blocks[..i].contains(&Some(block))).then_some((block, t as u32))
                })
            })
            .collect();
        entries.par_sort_unstable();
        entries
    }

    /// Collects the vertices and triangles of a block (without the half-edges), the counterpart of [`build_block_mesh`] for the borders
    fn build_block_mesh(
        &self,
        block_mesh: &mut BlockMesh<I, R>,
        triangles: impl Iterator<Item = [u32; 3]>,
        is_in_block: impl Fn(u32) -> bool,
    ) {
        block_mesh.clear();
        for tri in triangles {
            let tri = tri.map(|v| {
                if let Some(&local) = block_mesh.local.get(&v) {
                    return local as usize;
                }
                let kind = if !self.is_unfinished(v) {
                    VertexKind::Static
                } else if is_in_block(v) {
                    VertexKind::Own
                } else {
                    VertexKind::Foreign
                };
                let local = block_mesh.add_vertex(
                    v,
                    kind,
                    self.positions[v as usize],
                    self.nearest_grid_point[v as usize],
                    self.unfinished_sum_count[v as usize],
                );
                block_mesh.local.insert(v, local);
                local as usize
            });
            block_mesh.mesh.triangles.push(tri);
        }
    }

    /// Updates the vertices with the result of a block
    fn apply(&mut self, result: &BorderBlockResult<R>) {
        for &v in &result.removed {
            self.merged.parents[v as usize] = MergedVertices::REMOVED;
        }
        for &(v, target) in &result.merged {
            self.merged.parents[v as usize] = target + 1;
        }
        for &(v, position, sum_count) in &result.vertices {
            self.positions[v as usize] = position;
            self.unfinished_sum_count[v as usize] = sum_count;
        }
    }
}

/// The vertices merged by the rounds for the borders of the blocks
struct MergedVertices {
    /// Zero for unchanged vertices, [`Self::REMOVED`] for removed vertices, otherwise one plus the index of the
    /// vertex this vertex was merged into (which can be merged into another vertex itself)
    ///
    /// Most vertices are unchanged and never accessed, so most of the zero-initialized memory is never touched.
    parents: Vec<u32>,
}

impl MergedVertices {
    const REMOVED: u32 = u32::MAX;

    /// Returns the vertex that replaces the given vertex, `None` if it was removed without replacement
    #[inline(always)]
    fn resolve(&self, mut v: u32) -> Option<u32> {
        loop {
            match self.parents[v as usize] {
                0 => return Some(v),
                Self::REMOVED => return None,
                parent => v = parent - 1,
            }
        }
    }
}

/// Updates the borders of all blocks with [`merge_border`], returns the storages and the location of each new border
fn merge_borders<I: Index, R: Real>(
    parts: &[[MeshPart<R>; 2]],
    merged: &MergedVertices,
    positions: &[Vector3<R>],
    workspaces: &PerThread<BlockMesh<I, R>>,
) -> (Vec<PartStorage<R>>, Vec<PartLocation>) {
    profile!("merge borders");
    let storages = PerThread::<PartStorage<R>>::default();
    let borders = parts
        .par_iter()
        .map(|[_, border]| {
            workspaces.with(|_, workspace| {
                merge_border(border, merged, positions, &mut workspace.border);
                storages.with(|index, storage| storage.push(index, &workspace.border))
            })
        })
        .collect();
    (storages.into_values(), borders)
}

/// Updates the border of a block for the vertices merged by [`process_borders`]
fn merge_border<R: Real>(
    border: &MeshPart<R>,
    merged: &MergedVertices,
    positions: &[Vector3<R>],
    out: &mut PartBuffers<R>,
) {
    out.clear();

    // Range of the neighbors of each vertex
    let mut start = 0;
    let neighbor_ranges = border
        .num_neighbors
        .iter()
        .map(|&n| {
            let range = start..start + n as usize;
            start = range.end;
            range
        })
        .collect::<Vec<_>>();

    // Merged vertices of the border (as local index) sorted by the vertices that replace them. As vertices are only
    // merged with vertices of their cluster, both are part of the border of the same block.
    let mut replaced = border
        .vertex_indices
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| {
            let target = merged.resolve(v)?;
            (target != v).then_some((target, i))
        })
        .collect::<Vec<_>>();
    replaced.sort_unstable();

    for (i, &v) in border.vertex_indices.iter().enumerate() {
        if merged.resolve(v) != Some(v) {
            continue;
        }
        // The neighbors of a vertex are the neighbors of all vertices that were merged into it
        let first = replaced.partition_point(|&(target, _)| target < v);
        let sources = replaced[first..]
            .iter()
            .take_while(|&&(target, _)| target == v)
            .map(|&(_, i)| i);
        let start = out.neighbors.len();
        for source in std::iter::once(i).chain(sources) {
            for &w in &border.neighbors[neighbor_ranges[source].clone()] {
                if let Some(w) = merged.resolve(w)
                    && w != v
                    && !out.neighbors[start..].contains(&w)
                {
                    out.neighbors.push(w);
                }
            }
        }
        out.vertex_indices.push(v);
        out.positions.push(positions[v as usize]);
        out.num_neighbors.push((out.neighbors.len() - start) as u32);
    }

    out.triangles
        .extend(border.triangles.iter().filter_map(|&[a, b, c]| {
            let (a, b, c) = (merged.resolve(a)?, merged.resolve(b)?, merged.resolve(c)?);
            (a != b && b != c && c != a).then_some([a, b, c])
        }));
}

// --- Final mesh ---

/// Concatenates the parts to the final mesh, returns its vertex connectivity
///
/// If all vertices of the input mesh are kept, `positions` have to be their positions. The remaining
/// vertices are numbered in the order of the parts otherwise. The initial values of `index_buffer` (one entry per
/// vertex of the input mesh) are ignored.
fn assemble_mesh<R: Real>(
    mesh: &mut TriMesh3d<R>,
    parts: &[MeshPart<R>],
    mut positions: Vec<Vector3<R>>,
    mut index_buffer: Vec<u32>,
    keep_vertices: bool,
) -> VertexVertexConnectivity {
    profile!("assemble mesh");
    let vertex_offsets = par_offsets_from_lengths(parts.len(), |p| parts[p].vertex_indices.len());
    let triangle_offsets = par_offsets_from_lengths(parts.len(), |p| parts[p].triangles.len());
    let neighbor_offsets = par_offsets_from_lengths(parts.len(), |p| parts[p].neighbors.len());
    let num_vertices = vertex_offsets[parts.len()];
    let num_neighbors = neighbor_offsets[parts.len()];

    // New index of each remaining vertex
    {
        let new_index = as_atomic_u32(&mut index_buffer);
        parts
            .par_iter()
            .zip(&vertex_offsets)
            .for_each(|(part, &offset)| {
                for (i, &v) in part.vertex_indices.iter().enumerate() {
                    new_index[v as usize].store((offset + i) as u32, Relaxed);
                }
            });
    }
    let new_index = |v: u32| index_buffer[v as usize];

    // Start of the neighbors of each remaining vertex
    let mut offsets = Vec::with_capacity(num_vertices + 1);
    par_extend_by_offsets(&mut offsets, &vertex_offsets, |p| {
        parts[p]
            .num_neighbors
            .iter()
            .scan(neighbor_offsets[p], |next, &n| {
                let offset = *next;
                *next += n as usize;
                Some(offset)
            })
    });
    offsets.push(num_neighbors);

    // The storage of the triangles is reused as there are never more triangles than before
    mesh.triangles.truncate(triangle_offsets[parts.len()]);

    if !keep_vertices {
        mesh.vertices = Vec::new();
        par_extend_by_offsets(&mut mesh.vertices, &vertex_offsets, |p| {
            parts[p].positions.iter().copied()
        });
        par_for_each_range_mut(&mut mesh.triangles, &triangle_offsets, |p, out| {
            for (out, tri) in out.iter_mut().zip(parts[p].triangles) {
                *out = tri.map(|v| new_index(v) as usize);
            }
        });
        let mut neighbors = Vec::new();
        par_extend_by_offsets(&mut neighbors, &neighbor_offsets, |p| {
            parts[p].neighbors.iter().map(|&v| new_index(v))
        });
        VertexVertexConnectivity::from_offsets_and_neighbors(offsets, neighbors)
    } else {
        par_for_each_range_mut(&mut mesh.triangles, &triangle_offsets, |p, out| {
            for (out, tri) in out.iter_mut().zip(parts[p].triangles) {
                *out = tri.map(|v| v as usize);
            }
        });

        // Remaining vertices and their neighbors in the order of the parts
        let mut remaining: Vec<u32> = Vec::new();
        par_extend_by_offsets(&mut remaining, &vertex_offsets, |p| {
            parts[p].vertex_indices.iter().copied()
        });
        let mut part_neighbors: Vec<u32> = Vec::new();
        par_extend_by_offsets(&mut part_neighbors, &neighbor_offsets, |p| {
            parts[p].neighbors.iter().copied()
        });
        for part in parts {
            for (&v, position) in part.vertex_indices.iter().zip(part.positions) {
                positions[v as usize] = *position;
            }
        }

        // Neighbors of all vertices of the input mesh in their original order, removed vertices have none
        let neighbors_of = |v: usize| {
            // The entries of removed vertices are outdated (local indices from the processing of the blocks), so an
            // entry is only valid if it refers back to the vertex
            let i = index_buffer[v] as usize;
            if remaining.get(i) == Some(&(v as u32)) {
                &part_neighbors[offsets[i]..offsets[i + 1]]
            } else {
                &[]
            }
        };
        let all_offsets = par_offsets_from_lengths(positions.len(), |v| neighbors_of(v).len());
        let mut neighbors = vec![0; num_neighbors];
        par_for_each_range_mut(&mut neighbors, &all_offsets, |v, out| {
            out.copy_from_slice(neighbors_of(v))
        });
        mesh.vertices = positions;
        VertexVertexConnectivity::from_offsets_and_neighbors(all_offsets, neighbors)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mesh::Mesh3d;
    use crate::utils::TestRng;
    use crate::{Parameters, reconstruct_surface};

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

    /// Blocks of the given size, also for small meshes and few triangles at the borders
    fn small_blocks(block_size: u32) -> CleanupBlocks {
        CleanupBlocks {
            block_size,
            min_vertices: 0,
            min_border_triangles: 0,
        }
    }

    /// Number of neighboring vertices with the same nearest grid point (which could not be collapsed)
    fn num_remaining_pairs(
        connectivity: &VertexVertexConnectivity,
        nearest_grid_point: &[i64],
    ) -> usize {
        (0..connectivity.len())
            .flat_map(|v| connectivity.neighbors(v).iter().map(move |&w| (v, w)))
            .filter(|&(v, w)| nearest_grid_point[v] == nearest_grid_point[w as usize])
            .count()
    }

    #[test]
    fn test_rank_blocks() {
        let mut rng = TestRng::new(3);
        for (n, num_blocks) in [(0, 1), (1, 1), (1000, 7), (1000, 5000), (20_000, 100)] {
            let blocks = (0..n)
                .map(|_| rng.next_below(num_blocks))
                .collect::<Vec<_>>();
            let mut used = blocks.clone();
            used.sort_unstable();
            used.dedup();
            let expected = blocks
                .iter()
                .map(|b| used.iter().position(|u| u == b).unwrap() as u32)
                .collect::<Vec<_>>();
            // The number of blocks in the grid only decides between the lookup table and sorting
            for num_grid_blocks in [num_blocks, u64::MAX] {
                assert_eq!(
                    rank_blocks(n, num_grid_blocks, |v| blocks[v]),
                    (expected.clone(), used.len())
                );
            }
        }
    }

    #[test]
    fn test_block_triangles() {
        let mut rng = TestRng::new(5);
        for (num_triangles, num_blocks) in [(0, 0), (1, 3), (1000, 1), (5000, 40), (1000, 3000)] {
            let num_vertices = 3000;
            let rank_of = (0..num_vertices)
                .map(|_| rng.next_below(num_blocks.max(1)) as u32)
                .collect::<Vec<_>>();
            let triangles = (0..num_triangles)
                .map(|_| [0; 3].map(|_| rng.next_below(num_vertices) as usize))
                .collect::<Vec<_>>();
            let lists = BlockTriangles::new(&triangles, &rank_of, num_blocks as usize);
            for block in 0..num_blocks as usize {
                let expected = (0..triangles.len() as u32)
                    .filter(|&t| {
                        triangles[t as usize]
                            .iter()
                            .any(|&v| rank_of[v] as usize == block)
                    })
                    .collect::<Vec<_>>();
                assert_eq!(lists.of_block(block), expected);
            }
        }
    }

    /// Without borders, only the order of the collapses differs from the sequential cleanup
    #[test]
    fn test_cleanup_single_block() {
        let reconstruction = test_reconstruction();
        for snap in [None, Some(0.5)] {
            let sequential = cleanup(&reconstruction, snap, None, 4);
            assert_eq!(sequential.2.blocks, 0);
            assert_valid_closed_mesh(&sequential.0, &sequential.1);

            let result = cleanup(&reconstruction, snap, Some(small_blocks(1 << 30)), 4);
            assert_eq!(result.2.blocks, 1);
            assert_eq!(result.2.border_vertices, 0);
            assert_eq!(result.2.border_rounds, 0);
            assert_valid_closed_mesh(&result.0, &result.1);
            let num_vertices = |m: &TriMesh3d<f64>| m.vertices.len() as f64;
            assert!((num_vertices(&result.0) / num_vertices(&sequential.0) - 1.0).abs() < 0.002);
        }
    }

    #[test]
    fn test_cleanup_small_blocks_deterministic() {
        let reconstruction = test_reconstruction();
        assert!(reconstruction.mesh.vertices.len() > 10000);
        for snap in [None, Some(0.5)] {
            let sequential = cleanup(&reconstruction, snap, None, 4);
            // Block size and minimum number of triangles for several rounds at the borders
            for (block_size, min_border_triangles) in [(1, 0), (3, 0), (8, usize::MAX), (32, 0)] {
                let blocks = CleanupBlocks {
                    min_border_triangles,
                    ..small_blocks(block_size)
                };
                let reference = cleanup(&reconstruction, snap, Some(blocks), 1);
                assert!(reference.2.blocks > 1);
                assert!(reference.2.border_vertices > 0);
                assert!(reference.2.border_rounds > 0);
                if min_border_triangles == usize::MAX {
                    assert_eq!(reference.2.border_rounds, 1);
                }
                assert_valid_closed_mesh(&reference.0, &reference.1);
                // The blocks only change the order of the collapses
                let num_vertices = |m: &TriMesh3d<f64>| m.vertices.len() as f64;
                assert!(
                    (num_vertices(&reference.0) / num_vertices(&sequential.0) - 1.0).abs() < 0.01
                );

                let result = cleanup(&reconstruction, snap, Some(blocks), 8);
                assert_eq!(reference.0.vertices, result.0.vertices);
                assert_eq!(reference.0.triangles, result.0.triangles);
                assert_eq!(reference.1, result.1);
            }
        }
    }

    /// With `keep_vertices`, the result is the same mesh with the vertex indices of the input mesh
    #[test]
    fn test_cleanup_keep_vertices() {
        let reconstruction = test_reconstruction();
        let input = &reconstruction.mesh;
        let nearest = nearest_grid_points(&input.vertices, &reconstruction.grid);
        for blocks in [None, Some(small_blocks(4)), Some(small_blocks(32))] {
            let run = |keep_vertices| {
                let mut mesh = input.clone();
                let (connectivity, _) = marching_cubes_cleanup_impl(
                    &mut mesh,
                    &reconstruction.grid,
                    None,
                    5,
                    keep_vertices,
                    blocks,
                );
                (mesh, connectivity)
            };
            let (compact, compact_connectivity) = run(false);
            let (kept, kept_connectivity) = run(true);
            assert_eq!(kept.vertices.len(), input.vertices.len());
            assert_eq!(kept_connectivity.len(), input.vertices.len());
            assert_eq!(kept.triangles.len(), compact.triangles.len());

            // Both variants return the triangles in the same order
            let mut index_in_input = vec![usize::MAX; compact.vertices.len()];
            for (a, b) in compact.triangles.iter().zip(&kept.triangles) {
                for i in 0..3 {
                    let index = &mut index_in_input[a[i]];
                    assert!(*index == usize::MAX || *index == b[i]);
                    *index = b[i];
                }
            }
            let mut is_used = vec![false; input.vertices.len()];
            for (v, &k) in index_in_input.iter().enumerate() {
                assert!(!std::mem::replace(&mut is_used[k], true));
                assert_eq!(compact.vertices[v], kept.vertices[k]);
                let neighbors = compact_connectivity
                    .neighbors(v)
                    .iter()
                    .map(|&w| index_in_input[w as usize] as u32)
                    .collect::<Vec<_>>();
                assert_eq!(neighbors, kept_connectivity.neighbors(k));
            }
            for k in (0..is_used.len()).filter(|&k| !is_used[k]) {
                assert!(kept_connectivity.neighbors(k).is_empty());
            }

            // Almost all clusters are collapsed into a single vertex
            let remaining = num_remaining_pairs(&kept_connectivity, &nearest);
            assert!(remaining < input.vertices.len() / 200, "{remaining} pairs");
        }
    }

    /// Clusters that end up as a single vertex are placed at the mean position of their vertices
    ///
    /// A cluster consists of all connected vertices of the input mesh with the same nearest grid point.
    #[test]
    fn test_cleanup_vertex_positions() {
        let reconstruction = test_reconstruction();
        let (input, grid) = (&reconstruction.mesh, &reconstruction.grid);
        let nearest = nearest_grid_points(&input.vertices, grid);
        let connectivity = input.vertex_vertex_connectivity();
        let grid_point_distance = |v: usize| {
            let point = grid.try_unflatten_point_index(nearest[v]).unwrap();
            (input.vertices[v] - grid.point_coordinates(&point)).norm()
        };

        // Clusters of the input mesh
        let mut clusters: Vec<Vec<usize>> = Vec::new();
        let mut visited = vec![false; input.vertices.len()];
        for v in 0..input.vertices.len() {
            if std::mem::replace(&mut visited[v], true) {
                continue;
            }
            let mut cluster = vec![v];
            let mut next = 0;
            while let Some(&u) = cluster.get(next) {
                next += 1;
                for w in connectivity.neighbors(u).iter().map(|&w| w as usize) {
                    if nearest[w] == nearest[v] && !std::mem::replace(&mut visited[w], true) {
                        cluster.push(w);
                    }
                }
            }
            clusters.push(cluster);
        }

        // Marching cubes vertices are at most half a cell away from their nearest grid point
        for snap in [None, Some(0.3)] {
            let max_distance = snap.map_or(f64::MAX, |snap| snap * grid.cell_size());
            for blocks in [
                None,
                Some(small_blocks(1)),
                Some(small_blocks(3)),
                Some(small_blocks(32)),
            ] {
                let mut mesh = input.clone();
                let (connectivity, _) =
                    marching_cubes_cleanup_impl(&mut mesh, grid, snap, 5, true, blocks);

                let mut num_merged = 0;
                for cluster in &clusters {
                    // Removed vertices have no neighbors
                    let (remaining, removed): (Vec<usize>, Vec<usize>) = cluster
                        .iter()
                        .partition(|&&v| !connectivity.neighbors(v).is_empty());
                    for &v in &removed {
                        assert!(grid_point_distance(v) <= max_distance);
                    }
                    // Vertices that are too far away from the grid point or without a partner are not moved
                    for &v in &remaining {
                        if removed.is_empty() || grid_point_distance(v) > max_distance {
                            assert_eq!(mesh.vertices[v], input.vertices[v]);
                        }
                    }
                    if !removed.is_empty()
                        && let [v] = remaining[..]
                    {
                        let sum = cluster
                            .iter()
                            .map(|&v| input.vertices[v])
                            .sum::<Vector3<_>>();
                        let mean = sum / cluster.len() as f64;
                        assert!(
                            (mesh.vertices[v] - mean).norm() < 1e-10,
                            "vertex {v} is not at the mean position (snap: {snap:?}, blocks: {blocks:?})"
                        );
                        num_merged += 1;
                    }
                }
                assert!(num_merged > 1000, "{num_merged} merged clusters");
            }
        }
    }

    /// Meshes that are not supported by the blocks are processed sequentially, open meshes are supported
    #[test]
    fn test_cleanup_unsupported_and_open_meshes() {
        let reconstruction = test_reconstruction();
        let run = |mesh: &TriMesh3d<f64>, blocks| {
            let mut mesh = mesh.clone();
            let (connectivity, stats) = marching_cubes_cleanup_impl(
                &mut mesh,
                &reconstruction.grid,
                None,
                5,
                false,
                blocks,
            );
            (mesh, connectivity, stats)
        };

        // Vertex without triangles
        let mut isolated_vertex = reconstruction.mesh.clone();
        isolated_vertex
            .vertices
            .push(reconstruction.mesh.vertices[0]);
        // Two triangles with the same directed edges
        let mut non_manifold = reconstruction.mesh.clone();
        non_manifold.triangles.push(non_manifold.triangles[0]);
        for mesh in [isolated_vertex, non_manifold] {
            let expected = run(&mesh, None);
            let result = run(&mesh, Some(small_blocks(16)));
            assert_eq!(result.2.blocks, 0);
            assert_eq!(result.0.vertices, expected.0.vertices);
            assert_eq!(result.0.triangles, expected.0.triangles);
            assert_eq!(result.1, expected.1);
        }

        // Mesh with a boundary: every directed edge is still unique and the boundary has the same length
        let mut open = reconstruction.mesh.clone();
        open.triangles
            .retain(|tri| tri.iter().all(|&v| open.vertices[v].x < 0.3));
        let mut index = vec![usize::MAX; open.vertices.len()];
        let mut vertices = Vec::new();
        for v in open.triangles.iter_mut().flatten() {
            if index[*v] == usize::MAX {
                index[*v] = vertices.len();
                vertices.push(open.vertices[*v]);
            }
            *v = index[*v];
        }
        open.vertices = vertices;
        let num_boundary_edges = |mesh: &TriMesh3d<f64>| {
            let edges = mesh
                .triangles
                .iter()
                .flat_map(|&[a, b, c]| [(a, b), (b, c), (c, a)])
                .collect::<crate::SetType<_>>();
            assert_eq!(edges.len(), 3 * mesh.triangles.len());
            edges
                .iter()
                .filter(|&&(a, b)| !edges.contains(&(b, a)))
                .count()
        };
        assert!(num_boundary_edges(&open) > 0);
        for block_size in [4, 16] {
            let result = run(&open, Some(small_blocks(block_size)));
            assert!(result.2.blocks > 1);
            assert!(result.0.vertices.len() < open.vertices.len());
            assert!(num_boundary_edges(&result.0) > 0);
            assert!(num_boundary_edges(&result.0) <= num_boundary_edges(&open));
        }
    }
}
