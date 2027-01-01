## Main

The following changes are present in the `main` branch of the repository and are not yet part of a release:

 - N/A

## Version 0.16.0

### Headliners

 - About twice as fast again, with about half the peak memory: the "canyon" scene (13.4M particles) with the recommended post-processing is 1.8x faster on an Apple M5 Pro (1.81 s to 0.99 s, see [BENCHMARKS](BENCHMARKS.md)) and 2.1x faster on an AMD Ryzen 9 5950X (4.04 s to 1.93 s), the plain reconstruction is 2.1–2.3x faster. The peak memory drops from 6.4 GB to 2.8 GB on the M5 Pro
 - Much faster reconstruction of spray and other scenes with many isolated particles: 200 thousand isolated particles are 20x faster on the Ryzen (11.1 s to 0.56 s) and 5.3x faster on the M5 Pro (1.34 s to 0.25 s)
 - Identical results across platforms: in single precision, the deterministic subdomain-grid reconstruction now gives the same mesh on x86 (with AVX2 and FMA) and aarch64. The meshes differ slightly from version 0.15.0 (see below)
 - Blender add-on: point clouds as input, motion blur of the fluid in Cycles, interpolation of color attributes and up to 19x faster transfer of large surfaces into Blender

### New features

 - Lib: Add `postprocessing::LaplacianSmoother` to smooth several quantities of the same mesh (e.g. vertex positions and normals) faster than with separate function calls
 - Lib: Add `SphInterpolator::new_for_points` for a fixed set of interpolation points, which skips particles that are not close to any of them
 - Lib: Add `SphInterpolator::with_simd` to disable the SIMD interpolation (enabled by default)
 - Lib: Add `UniformGrid::nearest_point` to get the grid point that is nearest to a position
 - Lib: Add `write_mesh_vtk` to write meshes directly to legacy VTK files, without converting them to `vtkio` types

### Breaking changes

 - All: The reconstruction returns an error if the iso surface threshold is negative or not finite
 - Lib: The level-set evaluation functions of the `dense_subdomains` module (exposed for benchmarks without stability guarantees) take the new `LevelSetGrid`, the NEON, AVX2 and sparse variants were removed (use `density_grid_loop_auto`)
 - Lib: Deprecate `limits::MAX_GRID_POINTS_PER_DIM_NEON` and `limits::MAX_GRID_POINTS_PER_DIM_AVX`, the SIMD level-set evaluation no longer limits the size of the grid

### Performance

 - All: The canyon scene (13.4M particles, `-c=0.75`) with the recommended post-processing takes 0.99 s instead of 1.81 s on an Apple M5 Pro (−45%) and 1.93 s instead of 4.04 s on an AMD Ryzen 9 5950X (−52%). The plain reconstruction takes 0.61 s instead of 1.25 s (−52%) and 0.93 s instead of 2.10 s (−56%). See [BENCHMARKS](BENCHMARKS.md) for the effect of the individual changes
 - All: Lower peak memory: on the M5 Pro, 2.8 GB instead of 6.4 GB for the canyon scene with post-processing and 1.8 GB instead of 3.5 GB without

Surface reconstruction (subdomain grid):
 - Lib: Faster level-set evaluation with a branch-free SIMD kernel, shared by NEON and AVX2 (50% less time on the M5 Pro, 52% less on the Ryzen)
 - Lib: Faster particle densities with SIMD, evaluated directly over the common neighbor candidates of all particles in a grid cell instead of building neighborhood lists (45% and 59% less time)
 - Lib: Much faster reconstruction of scenes with many almost empty subdomains (e.g. spray), as only the parts of the level-set grid that are reached by particles are processed. 200 thousand isolated particles take 0.25 s instead of 1.34 s on the M5 Pro and 0.56 s instead of 11.1 s on the Ryzen
 - Lib: About 1.6–1.8x faster reconstruction in double precision
 - Lib: Faster triangulation that finds the cells crossing the surface with bit masks (about a third less time)
 - Lib: The subdomains reuse their memory, write their densities without a lock and are stitched together in parallel directly in the final mesh

Post-processing:
 - Lib: Faster `marching_cubes_cleanup` of large meshes, which are processed in spatial blocks that fit into the cache (29% less time on the M5 Pro, 54% less on the Ryzen)
 - Lib: Faster interpolation of scalar quantities (e.g. smoothing weights) with SIMD in single precision (65% and 57% less time)
 - Lib: Faster Laplacian smoothing of large meshes in tiles that fit into the cache, on CPUs where it is limited by the memory bandwidth (52% less time on the Ryzen, not used on Apple Silicon)
 - Lib: Faster `par_vertex_normals` without a temporary vector of all triangle normals

Output:
 - Lib: About 1.5–2x faster writing of legacy VTK files with byte-identical output, encoded in parallel while the file is written

### Changed results and behavior

 - All: Reconstructed meshes differ slightly from version 0.15.0: the SIMD computations round differently (by far less than the difference between single and double precision) and the cleanup of large meshes performs the collapses in a different order. The results are still deterministic and in single precision now identical on x86 (with AVX2 and FMA) and aarch64
 - Lib: `marching_cubes_cleanup` with `keep_vertices`: the positions of the removed vertices (not used by any triangle) are now unspecified for large meshes
 - Lib: The rounding of scalar quantities interpolated with SIMD can depend on the other interpolation points of the same call

### Bug fixes

 - CLI: Interpolating an integer attribute (e.g. particle IDs of a BGEO file) results in an error message before the reconstruction instead of a panic
 - Py: `reconstruction_pipeline` raises a `TypeError` for attributes to interpolate that are not arrays with the data type of the particles, e.g. integers. Previously, `uint64` attributes (which were documented as supported) caused a panic and all others were ignored
 - Py: `reconstruction_pipeline` raises a `ValueError` if an attribute to interpolate does not have one value per particle or is a 2D array that is neither N×3 nor N×1 (previously a panic). N×1 arrays are interpolated as scalars

### Other changes

 - Lib: The SIMD code of the level-set evaluation, the densities and the interpolation uses the new dependency [`fearless_simd`](https://github.com/linebender/fearless_simd), which avoids most of the `unsafe` code. On x86 it requires all extensions of the x86-64-v3 level, which every CPU with AVX2 and FMA should support (virtual machines may hide some of them)
 - All: Update itertools to 0.16 and walkdir to 3
 - Py: The wheels no longer contain the sources of the documentation

## Version 0.15.0

### Headliners

 - Much faster reconstruction and post-processing with lower peak memory usage: the "canyon" scene (13.4M particles) with the recommended post-processing is 6.4x faster on an Apple M5 Pro (11.4 s to 1.78 s, see [BENCHMARKS](BENCHMARKS.md)) and 7.2x faster on an AMD Ryzen 9 5950X (28.8 s to 3.97 s), the plain reconstruction is 2–2.5x faster
 - Deterministic output: the subdomain-grid reconstruction (the default except for small domains), including the post-processing of the CLI, gives identical results for repeated runs and any number of threads
 - Python: `reconstruct_surface` now takes all lengths in absolute units as documented (breaking, see below)
 - Rust library: the vertex connectivity and the half-edge mesh use compact flat storage with 32-bit indices (breaking, with documented size limits in the new `limits` module), MSRV 1.95

### Breaking changes

 - Py: `reconstruct_surface` takes all lengths in absolute units as documented, like the Rust library: `smoothing_length` was replaced by `compact_support_radius` (passing `smoothing_length` raises a `TypeError`) and `cube_size` is no longer multiplied by the particle radius. Migration: `compact_support_radius=2 * smoothing_length * particle_radius` and `cube_size=cube_size * particle_radius`. `reconstruction_pipeline` still uses multiples of the particle radius like the CLI
 - CLI: The `reconstruction_pipeline` (also of the Python bindings) no longer returns the global neighborhood lists when smoothing weights are enabled (the weights are computed from the new weighted neighbor counts), and the raw mesh of the returned reconstruction is only set if it was requested (`output_raw_mesh`), as documented
 - All: Raise MSRV to 1.95 (the previous MSRV 1.88 was already not satisfiable due to dependencies), the MSRV is now checked in CI
 - Lib: `Parameters` has the new field `weighted_neighbor_counts` and is `#[non_exhaustive]`: create it with `Parameters::new` or `Parameters::new_relative` and set the public fields afterwards
 - Lib: The vertex-vertex connectivity is the new flat type `mesh::VertexVertexConnectivity` instead of `Vec<Vec<usize>>` (returned by `postprocessing::marching_cubes_cleanup`, `postprocessing::decimation`, `HalfEdgeTriMesh::into_parts` and `Mesh3d::vertex_vertex_connectivity`, also for implementations overriding it, and taken by the Laplacian smoothing functions). Its `u32` neighbor indices limit it to `limits::MAX_CONNECTIVITY_VERTICES` (about 4.29 billion) vertices. Migration: it supports indexing, iteration, `to_vec_vec()` and conversion from `Vec<Vec<usize>>` and iterators of neighbor lists
 - Lib: `HalfEdgeTriMesh::half_edges` is no longer a public field (use the methods `half_edges`, `half_edge_at` and `num_half_edges`) and `opposite_mut` was removed. Meshes are limited to `u32::MAX - 1` vertices, triangles and half-edges (about 1.43 billion triangles for closed meshes, see `limits::MAX_HALF_EDGE_MESH_ELEMENTS`), larger meshes panic
 - Lib: `par_laplacian_smoothing_inplace` and `par_laplacian_smoothing_normals_inplace` panic with a descriptive message if the connectivity (or the weights) do not have one entry per vertex (previously an index out of bounds panic, or silently accepted for longer inputs)
 - Lib: `FlatNeighborhoodList::neighbor_ptr` was renamed to `offsets` and `FlatNeighborhoodList::to_vec_vec` takes `&self`
 - Lib: `neighborhood_search::compute_neigborhood_stats` was renamed to `compute_neighborhood_stats` and accepts a slice of neighbor lists
 - Lib: `SphInterpolator::new` panics if the compact support radius is not positive
 - Lib: `mesh::vtk_helper::mesh_to_unstructured_grid` requires the cell type of the mesh to be `Sync`
 - Lib: The `Real` trait no longer requires `num_traits::Bounded` (it was only needed by the removed R-tree), use `RealField::max_value` and `min_value` instead
 - Lib: The level-set evaluation functions of the `dense_subdomains` module (exposed for benchmarks without stability guarantees) take a `DensityGridLoopParameters`, the SIMD versions take a `CubicSplineKernel<f32>` and the NEON and AVX2 versions panic if the level-set grid is too small for the subdomain grid

### Changed results and behavior

 - Lib: Fix the Laplacian smoothing of the mesh (`postprocessing::par_laplacian_smoothing_inplace`, used by the CLI for `--mesh-smoothing-iters`): from the second iteration on, the new vertex positions blended the mean of the neighbors with the positions from two iterations before instead of the previous iteration (`V_k = (1 - beta) V_{k-2} + beta mean(V_{k-1})`). This made no difference for vertices with an effective smoothing factor of 1 (i.e. `beta = 1` without smoothing weights), but with smoothing weights below 1 high-frequency noise was damped much less than intended. The smoothed meshes change: on the canyon scene with the recommended parameters, vertices move by 2% of the particle radius on average and by up to 39% (mostly in regions with low smoothing weights, where the surface moves slightly inwards). In addition, vertices without neighbors are no longer moved (previously they were pulled towards the origin for smoothing factors above 0, which only affected meshes with kept isolated vertices)
 - CLI: The default of `--mesh-smoothing-weights-normalization` (also of the Python `reconstruction_pipeline` and the Blender add-on) changes from 13 to 15. Together with the smoothing fix above, this keeps the results of the recommended parameters close to the previous ones: on the canyon scene, vertices move by 0.85% of the particle radius on average and by up to 14% compared to the previous version (with 13: 2% and up to 39%)
 - Lib: The subdomain-grid reconstruction is deterministic: its output (including the post-processing of the CLI) is identical for repeated runs and any number of threads. Because of the new order of the subdomains, the vertex and triangle order of the output mesh changes. The determinism of the reconstruction approaches is documented in the library, CLI help and READMEs
 - CLI: Fix the inverted `--subdomain-grid-auto-disable` flag: small domains (at most 20% larger than `--subdomain-cubes` along every axis) now use the global approach by default as documented (like in the Python bindings). Its output is not deterministic, use `--subdomain-grid-auto-disable=off` to always use the subdomain grid
 - Lib: Vertices without a defined normal get the zero vector instead of NaN in the area-weighted normals, the SPH normals and the normal smoothing (which previously spread NaN normals to the neighboring vertices). On the canyon scene this affected fewer than 0.01% of the vertices
 - Lib: The mesh cleanup (`marching_cubes_cleanup`) performs the collapses of large iterations (at least 16384 candidates) in parallel in a deterministic but different order, which slightly changes the resulting mesh (99.9% identical vertices on the canyon scene, same triangle quality). Smaller meshes give identical results
 - Lib: Bit-identical vertex positions on the boundaries between subdomains: the marching cubes vertices are interpolated between grid point coordinates computed on the global grid. Vertex positions may differ at floating point rounding level (the topology is unchanged), which can slightly change the results of the post-processing
 - Lib: Bit-identical level-set values at the boundaries between dense and sparse subdomains with SIMD enabled (sparse subdomains now use the same SIMD kernel, the AVX2 evaluation uses fused multiply-add for all grid points of a row). Results of sparse subdomains may differ at floating point rounding level
 - Lib: Deterministic area-weighted vertex normals (`par_vertex_normals`), bit-identical to the sequential `vertex_normals`
 - Lib: Results of the `SphInterpolator` (SPH normals, attribute interpolation, smoothing weights) may differ at floating point rounding level due to a different summation order
 - Lib: `par_laplacian_smoothing_inplace` keeps the vertex storage of the mesh (previously replaced for an odd number of iterations, so that vertex arrays of the Python bindings obtained before `laplacian_smoothing_parallel` referred to freed memory)
 - Py: Document that the arrays of meshes and attributes (e.g. `TriMesh3d.vertices`) are views of the mesh data, which `marching_cubes_cleanup` and `barnacle_decimation` replace (invalidating arrays obtained before)
 - Py: `laplacian_smoothing_parallel` and `laplacian_smoothing_normals_parallel` raise a `ValueError` if the connectivity (or the weights) do not have one entry per vertex. `VertexVertexConnectivity` stores the flat connectivity, `copy_connectivity` and `take_connectivity` return lists as before
 - CLI: `reconstruction_pipeline` no longer panics for an empty list of attributes to interpolate and no longer builds the SPH interpolator and the vertex connectivity for the normals if no normals are computed
 - Lib: Reading XYZ files reports read errors instead of silently ending the input
 - Lib: The subdomain-grid reconstruction no longer keeps outdated `particle_neighbors` when an output is reused without `global_neighborhood_list`
 - Lib: Fix the log message of the automatic disabling of the subdomain grid

### New features

 - Lib: Add `Parameters::weighted_neighbor_counts` to compute per-particle weighted neighbor counts during the density computation (returned in `SurfaceReconstruction::particle_weighted_neighbor_counts`), without global neighborhood lists. `density_map::compute_weighted_neighbor_counts` and `weighted_neighbor_count_contribution` compute them from existing neighborhood lists
 - Py: Add the `weighted_neighbor_counts` argument of `reconstruct_surface` and `SurfaceReconstruction.particle_weighted_neighbor_counts`, document the returned data of `reconstruction_pipeline`
 - Lib: Add the flat neighborhood searches `neighborhood_search_dense_grid_flat` and `neighborhood_search_dense_grid_flat_filtered` (used by the subdomain-grid reconstruction): a dense cell grid instead of spatial hashing, considerably faster for compact particle distributions, with identical results. The spatial hashing searches remain available for sparse particles in large domains
 - Lib: The new module `limits` collects the size limits of the data structures with 32-bit indices, with checks (`check_half_edge_mesh`, `check_vertex_connectivity`). The subdomain-grid reconstruction returns an error instead of panicking if the domain is too large for the SIMD level-set evaluation, and the mesh cleanup falls back to sequential collapses for very large grids
 - CLI: The `reconstruction_pipeline` checks the size limits of the enabled post-processing directly after the reconstruction and returns an error naming the steps to disable
 - Lib: `mesh::VertexVertexConnectivity` stores the neighbor lists of all vertices in a single flat array, with checked access (`get_neighbors`) and access to the flat storage (`offsets`, `flat_neighbors`, `into_offsets_and_neighbors`)
 - Py: `marching_cubes_cleanup` returns the `VertexVertexConnectivity` of the simplified mesh (like `barnacle_decimation`), so it can be reused for the smoothing
 - Py: `VertexVertexConnectivity` returns the flat connectivity as numpy arrays `(offsets, neighbors)` with `copy_flat_connectivity` and `take_flat_connectivity` (without creating a Python list per vertex) and supports `len`
 - Lib: `FlatNeighborhoodList` has the same accessors as `VertexVertexConnectivity` and implements `Clone`, `Debug`, `PartialEq` and `Eq`
 - Lib: Add the iterator `HalfEdgeTriMesh::half_edges` and implement `PartialEq` and `Eq` for `HalfEdge`
 - Lib: `NeighborhoodList` has a provided `is_empty` method

### Performance improvements

The following changes only improve the performance and give identical results (except where noted above).

Surface reconstruction (subdomain grid):
 - Lib: Faster level-set evaluation and triangulation: the NEON and AVX2 evaluations skip grid points outside of the kernel support, precompute grid coordinates, handle the end of every row with a masked vector operation and evaluate only the outer piece of the cubic spline for distant rows. The triangulation skips cells that do not cross the surface early, and sparse subdomains collect the cells of a grid point only once (about half the time for sparse subdomains)
 - Lib: Faster neighborhood search and density computation: a dense cell grid per subdomain instead of spatial hashing, branch-free neighbor collection and kernel evaluation, stored squared distances (no second pass over the positions), and NEON and AVX2 searches testing four or eight candidates at once
 - Lib: The global neighborhood lists are only allocated if requested (previously about 320 MB for 13.4M particles, lowering the peak memory)
 - Lib: Faster decomposition into subdomains with dense per-chunk counters instead of a concurrent hash map (with a fallback for very large grids), copying the particles directly to their final position
 - Lib: Faster stitching by copying interior data in parallel and deduplicating boundary vertices by sorting instead of hashing

Post-processing:
 - Lib: Much faster mesh cleanup (`marching_cubes_cleanup`), which also benefits the barnacle decimation and other users of `HalfEdgeTriMesh`:
   - the edge collapses are performed in parallel in spatial blocks (cubes of 64 grid points, processed in eight phases by the parity of their coordinates), collapses crossing block margins are deferred to a final sequential pass
   - later iterations only re-check the collapse candidates of the previous iteration, vertices that cannot be collapsed are skipped, removed elements are tracked in flag arrays instead of hash sets and the collapse checks are cheaper
   - the half-edge mesh of closed, manifold meshes is built in parallel and converted back in parallel
   - half-edges are stored compactly with 32-bit indices (16 instead of 56 bytes) and the outgoing half-edges in a single flat array
 - Lib: Much faster construction and queries of the `SphInterpolator` (smoothing weights, SPH normals, attribute interpolation): the single-threaded R-tree was replaced by a parallel, sorted cell grid (removes the `rstar` dependency)
 - CLI: Much faster smoothing weights (`--mesh-smoothing-weights=on`) with lower peak memory, using the weighted neighbor counts instead of global neighborhood lists. They are only computed if the mesh is smoothed or the weights are written out (about 8% faster for the Python `reconstruction_pipeline` without smoothing, where they are enabled by default)
 - Lib: Faster mesh and normal smoothing with the flat `VertexVertexConnectivity` (half the memory traffic, no freeing of a `Vec` per vertex)
 - Lib: About 10x faster `TriMesh3d::vertex_vertex_connectivity` (used by the CLI for the smoothing with `--mesh-cleanup=off`), computed in parallel with the same neighbor order
 - Lib: Faster area-weighted vertex normals (`par_vertex_normals`) with offsets computed in parallel
 - CLI: The `reconstruction_pipeline` no longer copies the mesh for the post-processing unless the raw mesh is requested, and `--output-raw-mesh=on` writes the raw mesh without a copy

Input and output:
 - Lib: About 5x faster reading of XYZ files, in parallel chunks directly into the returned particles
 - Lib: About 2x faster writing of VTK files: encoded into a reserved buffer and written in chunks of 4 MiB, meshes are converted to `vtkio` types in parallel

### Other changes

 - All: Update itertools to 0.15 and parking_lot to 0.13
 - Py: Link the Python documentation on Read the Docs in the READMEs, build it with Rust 1.95

## Version 0.14.2

 - All: Remove `-C target-cpu=native` from the default build configuration (`.cargo/config.toml`), so builds from this repository (e.g. Python wheels, conda packages) run on all CPUs of the target architecture. To optimize for the local CPU, set `RUSTFLAGS="-C target-cpu=native"` explicitly (#243)
 - Lib: Run the AVX2 kernel test and benchmark based on runtime CPU feature detection instead of compile-time target features
 - Lib: Replace the hash map used for the edge to vertex mapping in the marching cubes triangulation of the subdomain-grid reconstruction with a reusable dense array (about 12-25% faster triangulation, 3-5% faster subdomain-grid reconstruction overall)
 - Py: Upgrade to PyO3 0.30, rust-numpy 0.30 and pyo3-stub-gen 0.23 (regenerated type stubs)
 - Py: Fix `build.rs` never adding the libpython rpath (e.g. needed for the stub generator) due to a wrong environment variable check, use `pyo3_build_config::add_libpython_rpath_link_args` instead. Also add the macOS extension module link arguments, so the module can be built with plain `cargo build` outside of maturin
 - Py: Add Python 3.13, 3.14 and 3.15 classifiers, bump maturin in the development environment to 1.16
 - CI: Fix pytest job after `ubuntu-latest` moved to Ubuntu 26.04 (no Miniconda), move macOS jobs from the retired `macos-14` runner to `macos-15`

## Version 0.14.1

 - Upgrades to dependencies to fix deprecation warnings (vtkio, PyO3)

## Version 0.14.0

 - Lib: Implement AVX and NEON variants of f32 cubic spline kernel
 - Lib: Implement AVX and NEON variants of particle to grid levelset evaluation in subdomain-based reconstruction
 - CLI: Add `--simd=on/off` CLI flag to enable/disable use of SIMD in kernels and levelset evaluation if supported by the CPU
 - Py: Add `simd` argument to `reconstruction_pipeline` and `reconstruct_surface` to enable/disable use of SIMD in kernels and levelset evaluation if supported by the CPU

## Version 0.13.0

 - Py: Major refactor of the Python bindings, interface is much simpler and more "pythonic"
   - Unified separate F64/F32 classes and functions and infer data type automatically
   - Nearly all inputs, outputs and attributes are now zero-copy (e.g. mesh vertices and faces can be accessed as attributes without copies)
 - Py: Add a function for a plain marching cubes reconstruction from a contiguous 3D array without any SPH interpolation
 - Lib: Add support for "dense" `DensityMap` (borrowed & owned) as input for the marching cubes triangulation, useful for the Python bindings
 - Lib: Replace usage of `DiscreteSquaredDistanceCubicKernel` by standard `CubicSplineKernel` for SPH interpolation (no noticeable performance difference)
 - Lib: Enforce that `Index` types are signed integers implementing the `num_traits::Signed` trait. Currently, the reconstruction does not work (correctly) with unsigned integers.
 - Lib: Make most fields of `SurfaceReconstruction` public, remove previous getter functions
 - CLI: Add some tests for the `reconstruction_pipeline` function
 - CLI: Fix post-processing when particle AABB filtering is enabled
 - Lib: Support subdomain "ghost particle" margins to be up to the size of the subdomain itself (previously limited to half the size)
 - CLI/Lib: Option to automatically disable subdomain decomposition for very small grids
 - Lib: Support for borrowed data in `MeshAttribute`, avoids copies in CLI and Python package

## Version 0.12.0

This release adds Python bindings for the CLI and library, see [README](pysplashsurf/README.md) for more details.

 - CLI: Add a library target to the `splashsurf` crate to allow using high-level CLI functions from other crates
 - CLI: Add an argument `--mesh-cleanup-snap-dist` to limit the snapping distance along cube edges (relative to marching cube size) of the marching cubes cleanup step (default is to snap without limit)
 - CLI: Enable mesh cleanup by default if smoothing is enabled

## Version 0.11.0

 - CLI: Add a switch `--check_mesh_orientation` to check if the mesh orientation is consistent (i.e. vertex normals have the same orientation as all adjacent face normals)
 - CLI: Support for reading point/particle attributes (integers, floats and vectors of floats) from BGEO files
 - Lib: Remove octree-based domain decomposition (superseded by regular grid subdivision approach `--subdomain-grid`)
 - CLI: Set `--subdomain-grid=on` by default
 - CLI: Remove all arguments for octree-based domain decomposition
 - CLI: Remove options to output some debug files (octree grid, density map, etc.)
 - Lib: Fixed a rare bug where the "density map" did not always contain a full zero one-ring around the function values (See https://github.com/InteractiveComputerGraphics/splashsurf/issues/215)

## Version 0.10.0

This release implements ["Weighted Laplacian Smoothing for Surface Reconstruction of Particle-based Fluids" (Löschner, Böttcher, Jeske, Bender; 2023)](https://animation.rwth-aachen.de/publication/0583/), mesh cleanup based on ["Mesh Displacement: An Improved Contouring Method for Trivariate Data" (Moore, Warren; 1991)](https://citeseerx.ist.psu.edu/viewdoc/download?doi=10.1.1.49.5214&rep=rep1&type=pdf) and a new, more efficient domain decomposition (see README.md for more details).

 - Lib: Implement new spatial decomposition based on a regular grid of subdomains (subdomains are dense marching cubes grids)
 - CLI: Make new spatial decomposition available in CLI with `--subdomain-grid=on`
 - Lib: Implement weighted Laplacian smoothing to remove bumps from surfaces according to paper "Weighted Laplacian Smoothing for Surface Reconstruction of Particle-based Fluids" (Löschner, Böttcher, Jeske, Bender 2023)
 - CLI: Add arguments to enable and control weighted Laplacian smoothing `--mesh-smoothing-iters=...`, `--mesh-smoothing-weights=on` etc.
 - Lib: Implement `marching_cubes_cleanup` function: a marching cubes "mesh cleanup" decimation inspired by "Mesh Displacement: An Improved Contouring Method for Trivariate Data" (Moore, Warren 1991)
 - CLI: Add argument to enable mesh cleanup: `--mesh-cleanup=on`
 - Lib: Add functions to `TriMesh3d` to find non-manifold edges and vertices
 - CLI: Add arguments to check if output meshes are manifold (no non-manifold edges and vertices): `--mesh-check-manifold=on`, `--mesh-check-closed=on`
 - Lib: Support for mixed triangle and quad meshes
 - Lib: Implement `convert_tris_to_quads` function: greedily merge triangles to quads if they fulfill certain criteria (maximum angle in quad, "squareness" of the quad, angle between triangle normals)
 - CLI: Add arguments to enable and control triangle to quad conversion with `--generate-quads=on` etc.
 - Lib: Support for reading and writing PLY meshes (`MixedTriQuadMesh3d`)
 - CLI: Support for filtering input particles using an AABB with `--particle-aabb-min`/`--particle-aabb-max`
 - CLI: Support for clamping the triangle mesh using an AABB with `--mesh-aabb-min`/`--mesh-aabb-max`

## Version 0.9.3

 - CLI: Make input filename/input sequence pattern a positional argument instead of separate arguments, arguments `--input-file` and `--input-sequence` are removed
 - CLI: Introduce some short arguments: `-r` for `--particle-radius`, `-l` for `--smoothing-length`, `-c` for `--cube-size`, `-t` for `--surface-threshold`
 - CLI: Add arguments `-s`/`--start-index` and `-e`/`--end-index` to specify the first and last index to process for a sequence of files
 - CLI: Process sequences of files in natural sort order instead of alphabetical order
 - CLI: Show progress bar when reconstructing a sequence of files

## Version 0.9.2

 - Lib: In the `UniformCartesianCubeGrid3d::from_aabb` constructor, re-align the min-coordinate of the AABB to multiples of the cube size by default. This way multiple frames of an animation will be automatically consistent in terms of marching cubes grid alignment without having to manually specify an AABB for the entire simulation.

## Version 0.9.1

 - CLI: Fix bug where no input sequence files were found if the sequence pattern path did not contain any "parent" path (e.g. `file_{}.vtk` instead of `./file_{}.vtk`) 

## Version 0.9.0

 - Upgrade to Rust edition 2021
 - Lib: Update to `nalgebra` 0.32.1
 - Lib: Support for writing particles as JSON
 - Lib: Support for writing particles as BGEO
 - CLI: Support for new writers in `convert` subcommand
 - Lib: Rename `AxisAlignedBoundingBox*d` typedefs to `Aabb3d` and `Aabb2d` 
 - Lib: Support reading VTU (VTK XML) files
 - CLI: Support reconstruction of particles from VTU (VTK XML) files, including attributes
 - CLI: Support for specifying an output pattern (e.g. "surface_{}.obj") using `--output-file`/`-o` when processing sequences of files, this allows to specify a different output format than VTK for sequences (which was the only available output format for sequences before)
 - CLI: Files belonging to a sequence are now detected by treating the placeholder "{}" as a "(\d+)" regex (i.e. any number of digits) and sorting the matching files lexicographically (previously, the tool just counted up from 1) 

## Version 0.8.0

- Lib: Update to `nalgebra` 0.29
- Lib: All the particle/mesh file IO code was moved from the `splashsurf` binary crate to the `splashsurf_lib` crate. They are behind the optional `io` feature flag. This allows using the IO code in tests of the library itself (previously the code was duplicated). But these functions may also be helpful to library users building their own pipeline if they wan to to quickly test code by e.g. loading particle data from files.
- Lib: Replace some unsafe blocks by using `bytemuck` instead
- Lib: Redesign the API for SPH kernel functions
- Lib: Add module `sph_interpolation` for the interpolation of normals, scalar fields and vector fields to arbitrary points using SPH based interpolation
- CLI: The `--output-normals=on/off` argument was renamed to `--normals=on/off`
- CLI: Add command line switch `--sph-normals=on/off` (enabled by default) to toggle whether to use SPH interpolation (instead of area weighted triangle normals) to compute normals when `--normals` is on
- CLI: Support for writing surfaces meshes (including normals) to OBJ files directly from the `reconstruct` subcommand (previously this was only supported for the `convert` subcommand) (See https://github.com/InteractiveComputerGraphics/splashsurf/pull/29)
- CLI: Support for specifying names of point attribute fields via the argument `--interpolate-attributes=...` that should be interpolated to the reconstructed surface. Currently it is only possible to load these fields from VTK files and the interpolated values can also only be written if the output file format is VTK.
- CLI: All `on/off` arguments now require using an equal sign to set them. Primarily, this was done to prevent the CLI from accepting empty values which would be replaced by the respective default arguments. E.g. previously `--normals` was equivalent to the default `--normals=off` which is quite confusing. Now the default is only applied when the argument is not provided at all while `--normals` results in an error and `--normals=on` can be used to override the default.

## Version 0.7.0

 - Lib: Fix a bug that caused the neighborhood search results to be incomplete
 - Lib: Update to `nalgebra` 0.27. with const generics and removed usage of `nalgebra` types that are deprecated
 - Lib: Add a "naive" `O(n^2)` neighborhood search for testing purposes
 - Lib: Rename other neighborhood search functions to `neighborhood_search_spatial_hashing` and `neighborhood_search_spatial_hashing_parallel`
 - CLI: Add a command line option `--output-normals=on/off` to the `reconstruct` sub-command to write mesh normals to the output file. Note that currently the normals are only computed using an area weighted average of triangle normals.
 - CLI: Change the `convert` sub-command to allow both conversion of particle files and conversion of mesh formats. Instead of using the `--input` option you now have to either use the `--particles` or `--mesh` option to specify the input file depending on whether you want to convert a particle or mesh file. For particles `VTK, BGEO, PLY, XYZ, JSON -> VTK, PLY` is supported. For meshes only `VTK, PLY -> OBJ` is supported.
 - CLI: Add JSON files as supported particle input file
 - CLI: Change the command line option to specify a sequence of input files from `--input-sequence-pattern` to `--input-sequence`

## Version 0.6.1

 - Lib: Add docs.rs metadata to manifest to document all features and to build only for a single target

## Version 0.6.0

This release fixes a couple of bugs that may lead to inconsistent surface reconstructions when using domain decomposition (i.e. reconstructions with artificial bumps exactly at the subdomain boundaries, especially on flat surfaces). Currently there are no other known bugs and the domain decomposed approach appears to be really fast and robust.

In addition, the CLI now reports more detailed timing statistics for multi-threaded reconstructions.

Otherwise, this release contains just some small changes to command line parameters.

 - Lib: Add a `ParticleDensityComputationStrategy` enum to the `SpatialDecompositionParameters` struct. In order for domain decomposition to work consistently, the per particle densities have to be evaluated to a consistent value between domains. This is especially important for the ghost particles. Previously, this resulted inconsistent density values on boundaries if the ghost particle margin was not at least 2x the compact support radius (as this ensures that the inner ghost particles actually have the correct density). This option is now still available as the `IndependentSubdomains` strategy. The preferred way, that avoids the 2x ghost particle margin is the `SynchronizeSubdomains` where the density values of the particles in the subdomains are first collected into a global storage. This can be faster as the previous method as this avoids having to collect a double-width ghost particle layer. In addition there is the "playing it safe" option, the `Global` strategy, where the particle densities are computed in a completely global step before any domain decomposition. This approach however is *really* slow for large quantities of particles. For more information, read the documentation on the `ParticleDensityComputationStrategy` enum.
 - Lib: Fix bug where the workspace storage was not cleared correctly leading to inconsistent results depending on the sequence of processed subdomains
 - Lib: Fix bug in the octree splitting where ghost particles of a parent node were actually classified as non-ghost particles in the child node, leading to many subsequent splits
 - Lib: Change AABB's `contains_point` method such that it now considers the AABB as "open" to its max value, i.e. it checks if the point is in the half-open set `[min, max[`
 - Lib: Implemented an own `profile!` macro that also works in multi-threaded code, i.e. with together with `rayon`
 - CLI: The CLI now also prints detailed profiling/timing output when running in parallel with domain decomposition thanks to the new `profile` macro
 - CLI: Add `--domain-min` and `--domain-max` flags to the `convert` sub-command that allows to filter out particles
 - CLI: Remove the `--splash-detection-radius` flag as it did not work for a couple of releases
 - Lib: Update to [`vtkio`](https://github.com/elrnv/vtkio) 0.6.0

## Version 0.5.1

 - Lib: Fixed bug in triangulation that resulted in at most 4 out 5 possible triangles being emitted. This resulted in holes in surface meshes in some cases.

## Version 0.5.0

The biggest new feature is a domain decomposed approach for the surface reconstruction by performing a spatial decomposition of the particle set with an octree.
The resulting local patches can then be processed in parallel (leaving a single layer of boundary cells per patch untriangulated to avoid incompatible boundaries).
Afterward, a stitching procedure walks the octree back upwards and merges the octree leaves by averaging density values on the boundaries. 
As the library uses task based parallelism, a task for stitching can be enqueued as soon as all children of an octree node are processed.
Depending on the number of available threads and the particle data, this approach results in a speedup of 4-10x in comparison to the global parallel approach in selected benchmarks.
At the moment, this domain decomposition approach is only available when allowing to parallelize over particles using the `--mt-particles` flag.

 - CLI: The CLI now uses subcommands, the reconstruction is now run using the `reconstruct` subcommand
 - CLI: Added a `convert` subcommand to convert between particle formats. All supported input formats can be read but only output to VTK is currently supported.
 - CLI: Add flags to enable/disable spatial decomposition and control octree usage
 - CLI: Add flag to control number of threads for the worker thread pool
 - CLI: Add flags for quiet/verbose output
 - CLI: Use `on/off` switches for various command line parameters instead of boolean flags that can only be used to set something to `true`
 - CLI: Support for reading uncompressed BGEO files (previously only compressed BGEO files were supported)
 - Lib: Implement domain decomposed reconstruction approach using octree spatial decomposition, the leaves of the octree are processed in parallel.
 - Lib: Implement stitching of local meshes resulting from the domain decomposed reconstruction. 
   The resulting meshes appear to be closed (without boundary) in limited testing with a couple of examples if the old global implementation also resulted also in a closed mesh.
 - Lib: Introduce thread local "workspaces" to reuse allocated memory. The workspace will be stored in the `SurfaceReconstruction` result object and can be reused to reduce allocations in subsequent surface reconstructions.
 - Lib: Fix winding order of triangles generated by marching cubes such that triangle normals will actually point outwards from the surface
 - Lib: Add benchmarks using Criterion
 - Lib: Add functions to approximate the vertex normals and vertex normal directions based on are-weighted averages of the adjacent triangles
 - Lib: Reduce severity of most log messages
 - Lib: Replace term `kernel_radius` with `compact_support_radius` to make it less ambiguous
 - Updated dependencies

### Breaking changes
 - CLI: The CLI now requires specifying subcommands. The reconstruction is now run using the `reconstruct` subcommand
 - CLI: The input file now has to be provided with the `-i` or `--input-file` flag and is not a positional argument anymore
 - CLI: Replace the `--kernel-radius` parameter with the more common term `--smoothing-length`, it holds that `compact_support_radius = 2.0 * smoothing_length`
 - CLI: Other small changes in parameter naming, please refer to the `--help` function
 - Lib: Several library API changes

### Regressions
 - "Splash detection" currently does nothing
 - The density map is currently not returned by the reconstruction

## Version 0.4.0

 - CLI: Add support for reading BGEO files
 - Lib: Allow passing in an existing `SurfaceReconstruction` to reuse allocated memory (currently only memory for the resulting surface mesh is reused) (https://github.com/InteractiveComputerGraphics/splashsurf/pull/7)
 - Lib: Add `Default` trait bound to `Index` and `Real` types
 - Updated dependencies

## Version 0.3.0

 - Lib: Move `vtkio` convenience trait implementations in `splashsurf_lib` behind a non-default feature flag (flag `vtk-extras`). Flag is enabled in the CLI crate.
 - Lib: Move `coarse_prof` usage in `splashsurf_lib` behind a non-default feature flag (flag `profiling`). Flag is enabled in the CLI crate.
 - Re-export `vtkio` from lib if feature is enabled and use this from CLI
 - Re-export `coarse_prof` from lib if feature is enabled and use this from CLI 
 - Lib: Instead of directly writing into a global density map (`dashmap`) in parallel, use thread local density maps (`HashMap`s) which are then merged in a second step (in parallel, into a `dashmap`). Improves performance of the test scene in the readme from 20 seconds to 12 seconds.
 - Lib: Fix bug which forced some parts in the library to divided work into 8 chunks, preventing use of more threads

## Version 0.2.0

 - CLI: Add support for reading PLY files (https://github.com/InteractiveComputerGraphics/splashsurf/pull/1)
 - Update dependencies
 - Re-export `nalgebra` from lib, use this from CLI

## Version 0.1.0

 - Initial release
