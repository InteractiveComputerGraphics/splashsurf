## Main

The following changes are present in the `main` branch of the repository and are not yet part of a release:

 - All: Raise MSRV to 1.95 (the previous MSRV 1.88 was already not satisfiable due to dependencies requiring 1.89), the MSRV is now checked in CI
 - Lib: Faster neighborhood search for the particle density computation in the subdomain-grid reconstruction using a dense cell grid instead of spatial hashing (identical results)
 - Lib: Faster NEON level-set evaluation by skipping grid points outside of the kernel support and precomputing grid coordinates (identical results)
 - Lib: Faster stitching of the subdomain meshes in the subdomain-grid reconstruction by copying interior data in parallel and deduplicating boundary vertices by sorting instead of hashing (identical results)
 - Lib: Much faster construction and queries of the `SphInterpolator` (used for SPH normals, attribute interpolation and weighted smoothing) by replacing the single-threaded R-tree with a parallel, sorted cell grid. Results may differ at floating point rounding level due to a different summation order. Removes the `rstar` dependency
 - Lib: Faster mesh cleanup (`marching_cubes_cleanup`) by skipping vertices that cannot be collapsed and cheaper half-edge mesh operations (flag arrays instead of hash sets for removed elements, fewer allocations), which also benefits the barnacle decimation (identical results)
 - Lib: Add the option `Parameters::compute_weighted_neighbor_counts` to compute per particle weighted neighbor counts (returned in `SurfaceReconstruction::particle_weighted_neighbor_counts`) as part of the density computation. In the subdomain-grid reconstruction they are computed from the per-subdomain neighborhood lists, so no global neighborhood lists are required. **Breaking:** `Parameters` has a new field
 - CLI: Much faster computation of the smoothing weights (`--mesh-smoothing-weights=on`) with lower peak memory usage by using the weighted neighbor counts from the reconstruction instead of global neighborhood lists (identical results). The `reconstruction_pipeline` no longer implicitly returns the global neighborhood lists when smoothing weights are enabled
 - Py: Add the `weighted_neighbor_counts` argument to `reconstruct_surface` and the `particle_weighted_neighbor_counts` property to `SurfaceReconstruction` (regenerated type stubs)
 - Lib: Faster neighborhood search and density computation in the subdomain-grid reconstruction by avoiding unpredictable branches: neighbors are collected without branching on the distance test, and the cubic spline kernel evaluates both pieces of the spline and selects the result (identical results)
 - Lib: Faster mesh cleanup (`marching_cubes_cleanup`) and other users of `HalfEdgeTriMesh` (e.g. barnacle decimation): parallel construction of the half-edge mesh for closed, manifold meshes (falls back to the sequential construction otherwise), parallel removal of deleted elements when converting back to a triangle mesh and cheaper checks of edge collapses (identical results)
 - Lib: Store the half-edges of `HalfEdgeTriMesh` compactly with 32-bit indices (16 instead of 56 bytes per half-edge), which speeds up the mesh cleanup by about 18% and reduces the memory of the half-edges by about 70% (identical results). Meshes are limited to `u32::MAX - 1` vertices, triangles and half-edges (about 1.43 billion triangles for closed meshes), larger meshes cause a panic. **Breaking:** the field `HalfEdgeTriMesh::half_edges` is no longer public (use the new methods `half_edge_at` and `num_half_edges`) and `HalfEdgeTriMesh::opposite_mut` was removed
 - Lib: About 2x faster reading of XYZ files (read at once and converted in parallel, read errors are now reported instead of silently ending the input) and writing of VTK files (encoded into memory and written in chunks of 4 MiB, parallel conversion of meshes to `vtkio` types, `mesh_to_unstructured_grid` now requires the cell type to be `Sync`). Identical results
 - Lib: Faster SPH interpolation (e.g. for the smoothing weights, SPH normals and attribute interpolation): per-column index of the non-empty cells of the interpolation grid instead of a search over all cells, branch-free collection of the neighboring particles and faster construction of the grid (identical results)
 - CLI: Free the vertex connectivity after post-processing in parallel and add profiling scopes for the copy of the mesh before the cleanup and for freeing the connectivity (the profiling output of the post-processing is now complete)
 - Lib: Faster level-set evaluation and marching cubes triangulation of dense subdomains in the subdomain-grid reconstruction: the NEON level-set evaluation updates the remaining grid points of a row with a masked vector operation instead of a scalar loop, and the triangulation skips cells without grid points on both sides of the surface before computing their indices (identical results)
 - Lib: Consistent level-set values at the boundaries between dense and sparse subdomains in the subdomain-grid reconstruction with SIMD enabled: the level-set evaluation of sparse subdomains now uses the same operations and SIMD kernel as the evaluation of dense subdomains and computes bit-identical values (previously the scalar kernel could differ at floating point rounding level, so that neighboring subdomains could disagree whether a shared grid point is inside or outside of the surface). In addition, the AVX level-set evaluation of dense subdomains now also uses fused multiply-add for the remaining grid points of a row, like for the rest of the row. Results of former sparse subdomains may differ at floating point rounding level
 - Lib: Faster particle density computation in the subdomain-grid reconstruction: the neighborhood search stores the squared distances of the neighbors, so the densities and weighted neighbor counts are computed without accessing the particle positions again, the neighbor indices are only stored if the global neighborhood lists are requested, and with SIMD enabled, the NEON neighborhood search tests four neighbor candidates at once (identical results)
 - Lib: Faster mesh cleanup, barnacle decimation and mesh smoothing by storing the vertex connectivity in flat arrays instead of a separate `Vec` per vertex: the outgoing half-edges of all vertices of `HalfEdgeTriMesh` are stored in a single array and the vertex-vertex connectivity is returned as the new type `mesh::VertexVertexConnectivity` (identical results). **Breaking:** `marching_cubes_cleanup`, `decimation`, `HalfEdgeTriMesh::into_parts` and `Mesh3d::vertex_vertex_connectivity` return a `VertexVertexConnectivity` instead of `Vec<Vec<usize>>` (use `neighbors(i)` or `to_vec_vec()`), and `par_laplacian_smoothing_inplace` and `par_laplacian_smoothing_normals_inplace` take a `&VertexVertexConnectivity` (it can be converted from `&[Vec<usize>]`)
 - Py: `VertexVertexConnectivity` stores the flat connectivity internally, `copy_connectivity` and `take_connectivity` convert it into lists as before (the docstring of `take_connectivity` no longer claims zero-copy, the conversion to Python lists always copied the data)
 - Lib: Faster construction and queries of the `SphInterpolator` (used for the smoothing weights, SPH normals and attribute interpolation): the particles are first distributed in parallel to buckets of neighboring cells and each bucket is sorted separately instead of sorting all particles at once, and consecutive interpolation points in the same cell reuse the particle ranges of the neighboring cells instead of searching them again (identical results)
 - Lib: Faster decomposition of the particles into subdomains in the subdomain-grid reconstruction: each chunk of particles counts its particles per subdomain in a dense array instead of a concurrent hash map, and the particles are then copied directly to their final position in the subdomain arrays (falls back to the previous hash map approach if the dense counters would need too much memory). The subdomains are now sorted by their index and processed in a fixed pseudo-random order, so the subdomain-grid reconstruction is deterministic (identical output for repeated runs and any number of threads, except for area-weighted normals with multi-threading). Previously, the order of the subdomains depended on the hash map and thread timing. Because of the new order, the vertex and triangle order of the output mesh changes
 - Lib: Bit-identical positions of the vertices on the boundaries between subdomains in the subdomain-grid reconstruction: the marching cubes vertices are now interpolated between grid point coordinates computed on the global grid (like in the level-set evaluation) instead of relative to the origin of each subdomain. Previously, neighboring subdomains could compute positions of their shared vertices that differed at floating point rounding level, and the stitched mesh used the position of the first subdomain. The topology of the mesh is unchanged, but vertex positions may differ at floating point rounding level, which can also slightly change the results of post-processing like the mesh cleanup
 - Lib: Deterministic area-weighted vertex normals (`par_vertex_normals`, used by the CLI for `--normals=on` without SPH normals): instead of summing the triangle normals in thread-local arrays (in an order depending on the scheduling of the threads, with one array of the size of the mesh per thread), every vertex sums the normals of its adjacent triangles in the order of the triangle indices. The result is now bit-identical to the sequential `vertex_normals` and independent of the number of threads (previously it could differ at floating point rounding level between runs). With this change, the output of the subdomain-grid reconstruction including all post-processing of the CLI is deterministic
 - CLI: Fix the inverted `--subdomain-grid-auto-disable` flag: the spatial decomposition was never disabled automatically with the default `on`, but was disabled for small domains with `off`. Now small domains (at most 20% larger than `--subdomain-cubes` along every axis) use the global approach by default as documented (like in the Python bindings). Note that the output of the global approach is not deterministic, use `--subdomain-grid-auto-disable=off` to always use the subdomain-grid approach
 - Lib: Faster mesh cleanup (`marching_cubes_cleanup`) by performing the edge collapses in parallel: the vertices are assigned to cubic blocks of 64 grid points by their nearest grid point and the blocks are processed in eight phases (by the parity of their block coordinates), in each phase all blocks in parallel. A block only performs collapses whose affected vertices lie within the block extended by a margin of two grid points, other collapses are deferred to a final sequential pass. The result is deterministic and independent of the number of threads, but the collapses are performed in a different order than before, which slightly changes the resulting mesh (on the canyon scene 99.9% of the vertices are identical, with the same triangle quality). Meshes with fewer than 16384 collapse candidates are processed sequentially as before (identical results)
 - Lib: Faster parallel construction of `HalfEdgeTriMesh` from closed, manifold meshes (used by the mesh cleanup and the barnacle decimation) with less temporary memory: the half-edge index of each directed edge is computed in place of the numbering of the half-edge pairs (4 instead of 8 bytes per directed edge), the vertex connectivity reuses the storage of the opposite edges, the prefix sum of the vertex buckets is computed in parallel and a redundant check for duplicate directed edges was removed (identical results)
 - Lib: Faster level-set evaluation of sparse subdomains in the subdomain-grid reconstruction (about half the time): the cells adjacent to a grid point are collected only once, when the point crosses the surface threshold, instead of after every update of a point above the threshold (identical results)
 - Lib: About 2x faster reading of XYZ files: the file is read in parallel chunks directly into the memory of the returned particles instead of into a separate buffer that is converted afterwards (identical results)
 - CLI: The `reconstruction_pipeline` no longer copies the mesh for the post-processing unless the raw mesh is requested (`output_raw_mesh`), the post-processing works on the mesh of the reconstruction directly (identical results). As documented, the mesh of the returned raw reconstruction is now only set if the raw mesh was requested (previously it was also kept when the mesh was modified by the post-processing)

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
