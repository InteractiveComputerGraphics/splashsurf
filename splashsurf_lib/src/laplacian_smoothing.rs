//! Implementation of the Laplacian smoothing of vertex positions and normals, see [`LaplacianSmoother`]
//!
//! Every iteration of the smoothing replaces the value of each vertex by a combination of its previous value
//! and the values of its neighbors. Sweeping over the whole mesh once per iteration is bound by the memory
//! bandwidth for large meshes. These are therefore split into [tiles](SmoothingTiles) that fit into the cache:
//!  1. A tile consists of a contiguous range of vertices and the rings of vertices around it (its *ghosts*).
//!  2. Several iterations are performed at once on a local copy of the values of a tile. The values of the
//!     outermost ring cannot be updated, so every iteration leaves one more ring with outdated values. With one
//!     ring per iteration, the values of the vertices of the tile itself are still exact at the end.
//!  3. Only the values of the vertices of the tile itself are written back.
//!
//! Some vertices are computed redundantly by several tiles, but the result is identical to that of the sweeps
//! over the whole mesh. This only pays off if vertices with similar indices are close to each other on the
//! mesh, as in the meshes of the subdomain reconstruction and the mesh cleanup, and if there are enough threads
//! to exceed the memory bandwidth. Otherwise, the whole mesh is swept.
//!
//! # Overview
//! The methods of the [`LaplacianSmoother`] only define the update rule of a vertex. The iterations are performed by
//! [`smooth_whole_mesh`] or [`SmoothingTiles::smooth`]. The [`TileBuilder`] creates the tiles on first use, the parameters in
//! [`Tiling`] determine when they are used.

use crate::chunked_storage::{ChunkedSlice, ChunkedStorage, PerThread};
use crate::mesh::VertexVertexConnectivity;
use crate::{MapType, Real, profile};
use log::debug;
use nalgebra::Vector3;
use rayon::prelude::*;
use std::ops::Range;
use std::sync::OnceLock;

/// Laplacian smoothing of vertex positions and normals of a mesh
///
/// For large meshes, the smoother may prepare an auxiliary data structure from the vertex connectivity when it is
/// used for the first time (depending on the number of threads and the CPU). Smoothing several quantities of the
/// same mesh (e.g. the vertex positions and the normals) with the same smoother is therefore faster than separate calls of
/// [`par_laplacian_smoothing_inplace`](crate::postprocessing::par_laplacian_smoothing_inplace) and
/// [`par_laplacian_smoothing_normals_inplace`](crate::postprocessing::par_laplacian_smoothing_normals_inplace).
/// The results are identical.
pub struct LaplacianSmoother<'a> {
    connectivity: &'a VertexVertexConnectivity,
    tiling: Tiling,
    /// The tiles of the mesh after they were first required, the inner option is `None` if the mesh is not suitable for tiles
    tiles: OnceLock<Option<SmoothingTiles>>,
}

impl<'a> LaplacianSmoother<'a> {
    /// Creates a smoother for a mesh with the given vertex connectivity (e.g. from [`Mesh3d::vertex_vertex_connectivity`](crate::mesh::Mesh3d::vertex_vertex_connectivity) or returned by [`marching_cubes_cleanup`](crate::postprocessing::marching_cubes_cleanup))
    pub fn new(connectivity: &'a VertexVertexConnectivity) -> Self {
        Self::with_tiling(connectivity, Tiling::default())
    }

    fn with_tiling(connectivity: &'a VertexVertexConnectivity, tiling: Tiling) -> Self {
        Self {
            connectivity,
            tiling,
            tiles: OnceLock::new(),
        }
    }

    /// Moves each vertex towards the mean position of its neighbors
    ///
    /// The factor `beta` in \[0;1] is proportional to the amount of smoothing (for `beta=1` each vertex is placed
    /// at the mean position). The weights additionally scale the amount of smoothing per vertex. Vertices
    /// without neighbors are not moved.
    ///
    /// Panics if there is not exactly one position and one weight per vertex of the connectivity.
    pub fn smooth_vertices<R: Real>(
        &self,
        vertices: &mut [Vector3<R>],
        iterations: usize,
        beta: R,
        weights: &[R],
    ) {
        profile!("smooth vertices");
        assert_eq!(
            self.connectivity.len(),
            vertices.len(),
            "the vertex connectivity has to contain one entry per vertex of the mesh"
        );
        assert_eq!(
            weights.len(),
            vertices.len(),
            "there has to be one smoothing weight per vertex of the mesh"
        );

        self.smooth(vertices, iterations, |vertex, position, neighbors| {
            if neighbors.count == 0 {
                return position;
            }
            let mean_position = neighbors.sum / R::from_usize(neighbors.count).unwrap();
            let beta_eff = beta * weights[vertex];
            position.scale(R::one() - beta_eff) + mean_position.scale(beta_eff)
        });
    }

    /// Replaces each normal by the normalized sum of the normals of its neighbors
    ///
    /// Zero normals (e.g. of vertices without a defined normal) do not contribute to the sum, and if the sum is
    /// zero (e.g. for vertices without neighbors), the smoothed normal is the zero vector.
    ///
    /// Panics if there is not exactly one normal per vertex of the connectivity.
    pub fn smooth_normals<R: Real>(&self, normals: &mut [Vector3<R>], iterations: usize) {
        profile!("smooth normals");
        assert_eq!(
            self.connectivity.len(),
            normals.len(),
            "the vertex connectivity has to contain one entry per normal"
        );

        self.smooth(normals, iterations, |_, _, neighbors| {
            let mut normal = neighbors.sum;
            // Sums of zero length stay zero instead of becoming NaN
            normal.try_normalize_mut(R::zero());
            normal
        });
    }

    /// Performs the iterations with the given update rule, which computes the new value of a vertex from its index, its previous value and the previous values of its neighbors
    fn smooth<R: Real>(
        &self,
        values: &mut [Vector3<R>],
        iterations: usize,
        update: impl Fn(usize, Vector3<R>, NeighborSum<R>) -> Vector3<R> + Sync,
    ) {
        if let Some(tiles) = self.tiles(iterations) {
            tiles.smooth(values, iterations, update);
        } else {
            smooth_whole_mesh(self.connectivity, values, iterations, update);
        }
    }

    /// Returns the tiles if they pay off for the mesh and the number of iterations
    fn tiles(&self, iterations: usize) -> Option<&SmoothingTiles> {
        if self.connectivity.len() < self.tiling.min_vertices
            || iterations < self.tiling.iterations_per_round
            || rayon::current_num_threads() < self.tiling.min_threads
        {
            return None;
        }
        if let Some(tiles) = self.tiles.get() {
            return tiles.as_ref();
        }
        // Not built inside of `get_or_init`: while a thread waits for the parallel tasks, it may start another task that
        // uses the same smoother and would wait for the initialization forever
        let tiles = SmoothingTiles::new(self.connectivity, &self.tiling);
        self.tiles.get_or_init(|| tiles).as_ref()
    }
}

/// Values of the neighbors of a vertex before an iteration
struct NeighborSum<R: Real> {
    sum: Vector3<R>,
    count: usize,
}

impl<R: Real> NeighborSum<R> {
    #[inline(always)]
    fn new(values: &[Vector3<R>], neighbors: impl ExactSizeIterator<Item = usize>) -> Self {
        Self {
            count: neighbors.len(),
            sum: neighbors.map(|j| values[j]).sum(),
        }
    }
}

/// Calls the function for each round with the values of the previous round (input) and the storage for its results (output)
///
/// Input and output alternate between the given values and a temporary buffer, such that the last round writes
/// its results into the given values.
fn for_each_double_buffered<T: Copy + Send + Sync>(
    values: &mut [T],
    rounds: usize,
    mut f: impl FnMut(usize, &[T], &mut [T]),
) {
    if rounds == 0 {
        return;
    }
    let mut buffer = values.par_iter().copied().collect::<Vec<_>>();
    for round in 0..rounds {
        if (rounds - round) % 2 == 1 {
            f(round, &buffer, values);
        } else {
            f(round, values, &mut buffer);
        }
    }
}

/// Smoothing with one sweep over the whole mesh per iteration
fn smooth_whole_mesh<R: Real>(
    connectivity: &VertexVertexConnectivity,
    values: &mut [Vector3<R>],
    iterations: usize,
    update: impl Fn(usize, Vector3<R>, NeighborSum<R>) -> Vector3<R> + Sync,
) {
    for_each_double_buffered(values, iterations, |_, input, output| {
        profile!("smoothing iteration");
        output.par_iter_mut().enumerate().for_each(|(i, value)| {
            let neighbors = connectivity.neighbors(i).iter().map(|&j| j as usize);
            *value = update(i, input[i], NeighborSum::new(input, neighbors));
        });
    });
}

// --- Smoothing in tiles ---

/// Parameters of the [tiles](SmoothingTiles) for the smoothing
#[derive(Copy, Clone, Debug)]
struct Tiling {
    /// Number of vertices per tile, without the ghosts (there has to be space for the ghosts in the `u16` range of the local indices)
    tile_size: usize,
    /// Maximum number of iterations performed at once on a tile, i.e. the number of rings of ghosts
    iterations_per_round: usize,
    /// The tiles are not used with fewer threads, because the sweeps over the whole mesh are not bound by the memory bandwidth then
    min_threads: usize,
    /// Smaller meshes are not split into tiles, the default is about the size up to which the mesh fits into the L3 cache
    min_vertices: usize,
    /// The tiles are not used if they contain more vertices (including the ghosts) than this multiple of the vertices of the mesh
    max_redundancy: usize,
}

impl Default for Tiling {
    fn default() -> Self {
        Self {
            // Tuned for a desktop CPU with 512 KiB of L2 cache per core
            tile_size: 1 << 14,
            iterations_per_round: 5,
            // Measured on a desktop CPU with two memory channels. The memory bandwidth of Apple Silicon is
            // sufficient for all of its cores, so building the tiles never pays off there.
            min_threads: if cfg!(all(target_vendor = "apple", target_arch = "aarch64")) {
                usize::MAX
            } else {
                6
            },
            min_vertices: 1 << 20,
            max_redundancy: 2,
        }
    }
}

/// Partition of a mesh into tiles that are [smoothed independently](self) for a few iterations
struct SmoothingTiles {
    tiling: Tiling,
    tiles: Vec<Tile>,
    /// Storages for the data of the tiles
    storages: Vec<TileStorage>,
}

impl SmoothingTiles {
    /// Splits the mesh into tiles, returns `None` if its vertices are not ordered suitably or have too many neighbors
    fn new(connectivity: &VertexVertexConnectivity, tiling: &Tiling) -> Option<Self> {
        profile!("build smoothing tiles");
        let num_vertices = connectivity.len();
        let builders = PerThread::<TileBuilder>::default();
        let tiles = (0..num_vertices.div_ceil(tiling.tile_size))
            .into_par_iter()
            .with_max_len(1)
            .map(|i| {
                let start = i * tiling.tile_size;
                let end = (start + tiling.tile_size).min(num_vertices);
                builders.with(|storage, builder| {
                    builder.build(
                        connectivity,
                        start..end,
                        tiling.iterations_per_round,
                        storage,
                    )
                })
            })
            .collect::<Option<Vec<_>>>();

        let tiles = tiles.filter(|tiles| {
            let num_local = tiles.iter().map(Tile::num_local_vertices).sum::<usize>();
            num_local <= tiling.max_redundancy * num_vertices
        });
        if tiles.is_none() {
            debug!("Laplacian smoothing: the mesh is not suitable for tiles");
        }

        Some(Self {
            tiling: *tiling,
            tiles: tiles?,
            storages: builders
                .into_values()
                .into_iter()
                .map(|builder| builder.storage)
                .collect(),
        })
    }

    /// Performs the iterations with the given update rule, see [`LaplacianSmoother::smooth`]
    fn smooth<R: Real>(
        &self,
        values: &mut [Vector3<R>],
        iterations: usize,
        update: impl Fn(usize, Vector3<R>, NeighborSum<R>) -> Vector3<R> + Sync,
    ) {
        let rounds = iterations.div_ceil(self.tiling.iterations_per_round);
        let buffers = PerThread::<TileBuffers<R>>::default();
        for_each_double_buffered(values, rounds, |round, input, output| {
            profile!("smoothing round");
            // Distributes the iterations evenly over the rounds
            let round_iterations = (iterations + round) / rounds;
            output
                .par_chunks_mut(self.tiling.tile_size)
                .zip(&self.tiles)
                .with_max_len(1)
                .for_each(|(output, tile)| {
                    buffers.with(|_, buffers| {
                        let storage = &self.storages[tile.storage];
                        tile.smooth(storage, input, output, round_iterations, buffers, &update);
                    });
                });
        });
    }
}

/// Contiguous range of vertices and the rings of ghosts around it
///
/// The local indices of the vertices start with the own vertices of the tile, followed by the ghosts ring by ring.
struct Tile {
    /// The own vertices of the tile
    vertices: Range<usize>,
    /// Number of local vertices up to and including each ring, starting with the number of own vertices
    ring_ends: Vec<usize>,
    /// Index of the storage with the following data
    storage: usize,
    ghosts: ChunkedSlice,
    neighbor_counts: ChunkedSlice,
    neighbors: ChunkedSlice,
}

impl Tile {
    fn num_local_vertices(&self) -> usize {
        self.ring_ends.last().copied().unwrap_or(0)
    }

    /// Performs the iterations for the vertices of this tile, reads the values of the whole mesh and writes the values of the own vertices
    fn smooth<R: Real>(
        &self,
        storage: &TileStorage,
        input: &[Vector3<R>],
        output: &mut [Vector3<R>],
        iterations: usize,
        TileBuffers { current, next }: &mut TileBuffers<R>,
        update: impl Fn(usize, Vector3<R>, NeighborSum<R>) -> Vector3<R>,
    ) {
        let num_own = self.vertices.len();
        let ghosts = storage.ghosts.get(self.ghosts);
        let neighbor_counts = storage.neighbor_counts.get(self.neighbor_counts);

        // Only the rings that are required for the number of iterations
        let required_ghosts = &ghosts[..self.ring_ends[iterations] - num_own];
        current.clear();
        current.extend_from_slice(&input[self.vertices.clone()]);
        current.extend(required_ghosts.iter().map(|&i| input[i as usize]));
        next.clear();
        next.resize(current.len(), Vector3::zeros());

        // The outermost ring with valid values is lost in every iteration
        for ring in (0..iterations).rev() {
            let vertices = self
                .vertices
                .clone()
                .chain(ghosts.iter().map(|&i| i as usize));
            let mut remaining_neighbors = storage.neighbors.get(self.neighbors);
            for (local, vertex) in vertices.take(self.ring_ends[ring]).enumerate() {
                let (neighbors, remaining) =
                    remaining_neighbors.split_at(neighbor_counts[local] as usize);
                remaining_neighbors = remaining;
                let neighbors = neighbors.iter().map(|&j| j as usize);
                next[local] = update(vertex, current[local], NeighborSum::new(current, neighbors));
            }
            std::mem::swap(current, next);
        }
        output.copy_from_slice(&current[..num_own]);
    }
}

/// Values of the local vertices of a tile before and after an iteration
struct TileBuffers<R: Real> {
    current: Vec<Vector3<R>>,
    next: Vec<Vector3<R>>,
}

impl<R: Real> Default for TileBuffers<R> {
    fn default() -> Self {
        Self {
            current: Vec::new(),
            next: Vec::new(),
        }
    }
}

/// Compact storage for the data of many tiles
#[derive(Default)]
struct TileStorage {
    /// Vertex indices of the ghosts
    ghosts: ChunkedStorage<u32>,
    /// Number of neighbors of all local vertices, except for the outermost ring
    neighbor_counts: ChunkedStorage<u8>,
    /// Local indices of the neighbors of these vertices
    neighbors: ChunkedStorage<u16>,
}

/// Builds the tiles processed by a thread
#[derive(Default)]
struct TileBuilder {
    storage: TileStorage,
    /// Local indices of the ghosts of the current tile
    local_indices: MapType<u32, u16>,
    // Buffers for the data of the current tile, see `TileStorage`
    ghosts: Vec<u32>,
    neighbor_counts: Vec<u8>,
    neighbors: Vec<u16>,
}

impl TileBuilder {
    /// Builds the tile of the given vertices, returns `None` if it has too many vertices or neighbors for the compact storage
    fn build(
        &mut self,
        connectivity: &VertexVertexConnectivity,
        vertices: Range<usize>,
        num_rings: usize,
        storage: usize,
    ) -> Option<Tile> {
        self.local_indices.clear();
        self.ghosts.clear();
        self.neighbor_counts.clear();
        self.neighbors.clear();

        // The neighbors of the vertices of each ring form the next ring
        let mut ring_ends = vec![vertices.len()];
        let mut ring = 0..vertices.len();
        for _ in 0..num_rings {
            for local in ring.clone() {
                let vertex = match local.checked_sub(vertices.len()) {
                    None => vertices.start + local,
                    Some(ghost) => self.ghosts[ghost] as usize,
                };
                let neighbors = connectivity.neighbors(vertex);
                self.neighbor_counts
                    .push(u8::try_from(neighbors.len()).ok()?);
                for &neighbor in neighbors {
                    let local_neighbor = self.local_index(&vertices, neighbor)?;
                    self.neighbors.push(local_neighbor);
                }
            }
            ring = ring.end..vertices.len() + self.ghosts.len();
            ring_ends.push(ring.end);
        }

        Some(Tile {
            vertices,
            ring_ends,
            storage,
            ghosts: self.storage.ghosts.push(&self.ghosts),
            neighbor_counts: self.storage.neighbor_counts.push(&self.neighbor_counts),
            neighbors: self.storage.neighbors.push(&self.neighbors),
        })
    }

    /// Returns the local index of a vertex in the current tile, adds it as a ghost if it is not part of the tile yet
    fn local_index(&mut self, own_vertices: &Range<usize>, vertex: u32) -> Option<u16> {
        if own_vertices.contains(&(vertex as usize)) {
            return u16::try_from(vertex as usize - own_vertices.start).ok();
        }
        if let Some(&local) = self.local_indices.get(&vertex) {
            return Some(local);
        }
        let local = u16::try_from(own_vertices.len() + self.ghosts.len()).ok()?;
        self.local_indices.insert(vertex, local);
        self.ghosts.push(vertex);
        Some(local)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utils::TestRng;

    /// Small tiles for test meshes
    const TEST_TILING: Tiling = Tiling {
        tile_size: 256,
        iterations_per_round: 3,
        min_threads: 0,
        min_vertices: 0,
        max_redundancy: 3,
    };

    /// Never uses tiles
    const NO_TILING: Tiling = Tiling {
        min_vertices: usize::MAX,
        ..TEST_TILING
    };

    /// Random values and connectivity of a grid of triangles, the last vertex is isolated and the vertices are renumbered by the given function
    fn test_grid(
        size: usize,
        renumber: impl Fn(usize) -> usize,
    ) -> (VertexVertexConnectivity, Vec<Vector3<f32>>) {
        let mut neighbors = vec![Vec::new(); size * size + 1];
        for (i, j) in (0..size).flat_map(|i| (0..size).map(move |j| (i, j))) {
            let vertex = i * size + j;
            let edges = [
                (j + 1 < size).then_some(vertex + 1),
                (i + 1 < size).then_some(vertex + size),
                (i + 1 < size && j + 1 < size).then_some(vertex + size + 1),
            ];
            for other in edges.into_iter().flatten() {
                let (a, b) = (renumber(vertex), renumber(other));
                neighbors[a].push(b);
                neighbors[b].push(a);
            }
        }
        let mut rng = TestRng::new(42);
        let values = neighbors
            .iter()
            .map(|_| Vector3::from_fn(|_, _| rng.next_f64() as f32 - 0.5))
            .collect();
        (VertexVertexConnectivity::from(neighbors), values)
    }

    /// Smooths the values as positions and as normals
    fn smooth(
        smoother: &LaplacianSmoother,
        values: &[Vector3<f32>],
        iterations: usize,
    ) -> [Vec<Vector3<f32>>; 2] {
        let weights = (0..values.len())
            .map(|i| (i % 11) as f32 / 10.0)
            .collect::<Vec<_>>();
        let mut positions = values.to_vec();
        smoother.smooth_vertices(&mut positions, iterations, 0.9, &weights);
        let mut normals = values.to_vec();
        smoother.smooth_normals(&mut normals, iterations);
        [positions, normals]
    }

    /// Smoothing in tiles gives exactly the same values as sweeps over the whole mesh, for any number of iterations and threads
    #[test]
    fn test_tiles_match_whole_mesh() {
        let (connectivity, values) = test_grid(60, |i| i);
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            pool.install(|| {
                let tiled = LaplacianSmoother::with_tiling(&connectivity, TEST_TILING);
                let whole = LaplacianSmoother::with_tiling(&connectivity, NO_TILING);
                for iterations in 0..=10 {
                    assert_eq!(
                        smooth(&tiled, &values, iterations),
                        smooth(&whole, &values, iterations),
                        "{iterations} iterations, {threads} threads"
                    );
                }
                assert!(matches!(tiled.tiles.get(), Some(Some(_))));
                assert!(whole.tiles.get().is_none());
            });
        }
    }

    /// The default size of the tiles has to work for meshes with a suitable vertex order
    #[test]
    fn test_default_tiling_matches_whole_mesh() {
        let (connectivity, values) = test_grid(400, |i| i);
        let tiling = Tiling {
            min_threads: 0,
            min_vertices: 0,
            ..Tiling::default()
        };
        let tiled = LaplacianSmoother::with_tiling(&connectivity, tiling);
        let whole = LaplacianSmoother::with_tiling(&connectivity, NO_TILING);
        assert_eq!(smooth(&tiled, &values, 7), smooth(&whole, &values, 7));
        assert!(matches!(tiled.tiles.get(), Some(Some(_))));
    }

    /// The same smoother can be used by several tasks at the same time
    #[test]
    fn test_concurrent_smoothing() {
        let (connectivity, values) = test_grid(60, |i| i);
        let whole = LaplacianSmoother::with_tiling(&connectivity, NO_TILING);
        let expected = smooth(&whole, &values, 6);
        let tiled = LaplacianSmoother::with_tiling(&connectivity, TEST_TILING);
        (0..16).into_par_iter().for_each(|_| {
            assert_eq!(smooth(&tiled, &values, 6), expected);
        });
    }

    /// Meshes with unsuitable vertex order or too many neighbors per vertex are smoothed without tiles
    #[test]
    fn test_unsuitable_meshes_fall_back_to_whole_mesh() {
        // Neighboring vertices are far apart in memory (1607 is coprime to the number of vertices in the grid)
        let size = 60;
        let scattered = test_grid(size, |i| (i * 1607) % (size * size));

        // All vertices of the fan are connected to its center
        let num_vertices = 1000;
        let mut neighbors = vec![vec![0]; num_vertices];
        neighbors[0] = (1..num_vertices).collect();
        let fan = (
            VertexVertexConnectivity::from(neighbors),
            test_grid(size, |i| i).1[..num_vertices].to_vec(),
        );

        for (connectivity, values) in [scattered, fan] {
            let smoother = LaplacianSmoother::with_tiling(&connectivity, TEST_TILING);
            let whole = LaplacianSmoother::with_tiling(&connectivity, NO_TILING);
            assert_eq!(smooth(&smoother, &values, 5), smooth(&whole, &values, 5));
            assert!(matches!(smoother.tiles.get(), Some(None)));
        }
    }

    /// The tiles are not built for small meshes, few iterations and few threads
    #[test]
    fn test_tiles_are_only_built_if_required() {
        let (connectivity, values) = test_grid(20, |i| i);
        let smoother = LaplacianSmoother::with_tiling(&connectivity, TEST_TILING);
        smooth(&smoother, &values, TEST_TILING.iterations_per_round - 1);
        assert!(smoother.tiles.get().is_none());

        let smoother = LaplacianSmoother::new(&connectivity);
        smooth(&smoother, &values, 10);
        assert!(smoother.tiles.get().is_none());

        let tiling = Tiling {
            min_threads: 3,
            ..TEST_TILING
        };
        for (threads, expect_tiles) in [(2, false), (3, true)] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let smoother = LaplacianSmoother::with_tiling(&connectivity, tiling);
            pool.install(|| smooth(&smoother, &values, 10));
            assert_eq!(smoother.tiles.get().is_some(), expect_tiles);
        }
    }
}
