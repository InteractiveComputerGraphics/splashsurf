## Main

The following changes are present in the `main` branch of the repository and are not yet part of a release. Most of them are performance improvements of the reconstruction and the post-processing (the "canyon" scene with 13.4M particles is about 7x faster with the recommended post-processing on an Apple M5 Pro, see [BENCHMARKS](BENCHMARKS.md)).

### Breaking changes

 - All: Raise MSRV to 1.95 (the previous MSRV 1.88 was already not satisfiable due to dependencies requiring 1.89), the MSRV is now checked in CI
 - Lib: `Parameters` has the new field `weighted_neighbor_counts` and is now marked as `#[non_exhaustive]`, so that future parameters can be added without breaking changes. It can no longer be created with a struct expression outside of the library: use `Parameters::new` or `Parameters::new_relative` and set the public fields afterwards
 - Lib: The vertex-vertex connectivity is returned as the new flat type `mesh::VertexVertexConnectivity` instead of `Vec<Vec<usize>>` by `postprocessing::marching_cubes_cleanup`, `postprocessing::decimation`, `HalfEdgeTriMesh::into_parts` and `Mesh3d::vertex_vertex_connectivity` (this also affects implementations of `Mesh3d` that override this method), and `postprocessing::par_laplacian_smoothing_inplace` and `par_laplacian_smoothing_normals_inplace` take a `&VertexVertexConnectivity`. The neighbor indices are stored as `u32` (the neighbor lists are `&[u32]`), so a connectivity can only be built for meshes with at most `limits::MAX_CONNECTIVITY_VERTICES` (about 4.29 billion) vertices. Migration: the connectivity supports indexing (`connectivity[i]`), iteration (`for neighbors in &connectivity`), `to_vec_vec()` (with `usize` indices) and conversions from `Vec<Vec<usize>>`, `&[Vec<usize>]` and iterators of neighbor lists (`collect()`)
 - Lib: The field `HalfEdgeTriMesh::half_edges` is no longer public (use the new methods `half_edges`, `half_edge_at` and `num_half_edges`) and `HalfEdgeTriMesh::opposite_mut` was removed. Meshes are limited to `u32::MAX - 1` vertices, triangles and half-edges (about 1.43 billion triangles for closed meshes, see `limits::MAX_HALF_EDGE_MESH_ELEMENTS`), larger meshes cause a panic
 - Lib: The field `neighbor_ptr` of `neighborhood_search::FlatNeighborhoodList` was renamed to `offsets` (consistent with `mesh::VertexVertexConnectivity`) and `FlatNeighborhoodList::to_vec_vec` takes `&self`
 - Lib: The level-set evaluation functions of the `dense_subdomains` module (exposed for benchmarks, without stability guarantees) take the grids and parameters of a subdomain as `DensityGridLoopParameters`, the SIMD versions take a `CubicSplineKernel<f32>` (they always evaluated the cubic spline kernel) and the NEON and AVX2 versions panic if the level-set grid has fewer values than the subdomain grid has points
 - Lib: `mesh::vtk_helper::mesh_to_unstructured_grid` requires the cell type of the mesh to be `Sync`
 - Lib: `SphInterpolator::new` panics if the compact support radius is not positive
 - Lib: `postprocessing::par_laplacian_smoothing_inplace` and `par_laplacian_smoothing_normals_inplace` panic with a descriptive message if the vertex connectivity (or the weights) do not have one entry per vertex (previously this caused an index out of bounds panic or was silently accepted for longer inputs)
 - CLI: The `reconstruction_pipeline` no longer implicitly returns the global neighborhood lists (`particle_neighbors` of the raw reconstruction) when smoothing weights are enabled, the smoothing weights are computed from the new weighted neighbor counts instead. As documented, the mesh of the returned raw reconstruction is now only set if the raw mesh was requested (`output_raw_mesh`), previously it was also kept when the post-processing modified the mesh. Both also apply to `reconstruction_pipeline` of the Python bindings
 - Py: `reconstruct_surface` takes all lengths in absolute units as documented, like the Rust library: the argument `smoothing_length` was replaced by `compact_support_radius` and `cube_size` is no longer multiplied by the particle radius. Previously, both were interpreted as multiples of the particle radius, contrary to the documentation. Calls with `smoothing_length` now raise a `TypeError`. Migration: pass `compact_support_radius=2 * smoothing_length * particle_radius` and `cube_size=cube_size * particle_radius` (e.g. `compact_support_radius=4.0 * r` and `cube_size=0.5 * r` instead of `smoothing_length=2.0` and `cube_size=0.5`). `reconstruction_pipeline` still uses multiples of the particle radius like the CLI

### Changed results and behavior

 - Lib: The subdomain-grid reconstruction is now deterministic, i.e. its output is identical for repeated runs and any number of threads (including the post-processing of the CLI). Previously, the order of the subdomains depended on a hash map and thread timing. Because of the new order, the vertex and triangle order of the output mesh changes
 - Lib: Bit-identical positions of the vertices on the boundaries between subdomains in the subdomain-grid reconstruction: the marching cubes vertices are now interpolated between grid point coordinates computed on the global grid (like in the level-set evaluation) instead of relative to the origin of each subdomain. Previously, neighboring subdomains could compute positions of their shared vertices that differed at floating point rounding level, and the stitched mesh used the position of the first subdomain. The topology of the mesh is unchanged, but vertex positions may differ at floating point rounding level, which can also slightly change the results of post-processing like the mesh cleanup
 - Lib: Consistent level-set values at the boundaries between dense and sparse subdomains in the subdomain-grid reconstruction with SIMD enabled: the level-set evaluation of sparse subdomains now uses the same operations and SIMD kernel as the evaluation of dense subdomains and computes bit-identical values (previously the scalar kernel could differ at floating point rounding level, so that neighboring subdomains could disagree whether a shared grid point is inside or outside of the surface). In addition, the AVX2 level-set evaluation of dense subdomains now also uses fused multiply-add for the remaining grid points of a row, like for the rest of the row. Results of former sparse subdomains may differ at floating point rounding level
 - Lib: The mesh cleanup (`marching_cubes_cleanup`) performs the edge collapses of iterations with at least 16384 collapse candidates in parallel in spatial blocks (see below). The result is deterministic and independent of the number of threads, but the collapses are performed in a different order than before, which slightly changes the resulting mesh (on the canyon scene 99.9% of the vertices are identical, with the same triangle quality). Smaller meshes are processed sequentially as before (identical results)
 - Lib: Deterministic area-weighted vertex normals (`par_vertex_normals`, used by the CLI for `--normals=on` without SPH normals): every vertex sums the normals of its adjacent triangles in the order of the triangle indices instead of summing in thread-local arrays (in an order depending on the scheduling of the threads, with one array of the size of the mesh per thread). The result is now bit-identical to the sequential `vertex_normals` and independent of the number of threads
 - Lib: Vertices without a defined normal get the zero vector instead of NaN: in the area-weighted vertex normals (`TriMesh3d::vertex_normals` and `par_vertex_normals`, e.g. if all adjacent triangles are degenerate or their normals cancel out like for two triangles back to back), in the SPH normals (`SphInterpolator::interpolate_normals`, if the density gradient vanishes) and in the normal smoothing (`postprocessing::par_laplacian_smoothing_normals_inplace`, if the normals of all neighbors sum to zero). Previously, the normal smoothing also spread NaN normals to the neighboring vertices in every iteration. On the canyon scene this affected fewer than 0.01% of the vertices (579 of 7.7 million with normal smoothing, in tiny droplets collapsed by the mesh cleanup), all other normals are bit-identical
 - Lib: Results of the `SphInterpolator` (used for SPH normals, attribute interpolation and the smoothing weights) may differ at floating point rounding level due to a different summation order of the new cell grid (see below)
 - Lib: The subdomain-grid reconstruction no longer keeps outdated neighborhood lists in `SurfaceReconstruction::particle_neighbors` when an output is reused for a reconstruction without `global_neighborhood_list`
 - Lib: Reading XYZ files reports read errors instead of silently ending the input
 - Lib: Fix the log message of the automatic disabling of the subdomain grid, which always stated that the domain is larger than the subdomain size with margin
 - Lib: Document the determinism of the reconstruction approaches (library documentation, `SpatialDecomposition`, `GridDecompositionParameters::auto_disable`, CLI help and READMEs) and when the neighborhood lists and weighted neighbor counts are returned
 - CLI: Fix the inverted `--subdomain-grid-auto-disable` flag: the spatial decomposition was never disabled automatically with the default `on`, but was disabled for small domains with `off`. Now small domains (at most 20% larger than `--subdomain-cubes` along every axis) use the global approach by default as documented (like in the Python bindings). Note that the output of the global approach is not deterministic, use `--subdomain-grid-auto-disable=off` to always use the subdomain-grid approach
 - CLI: `reconstruction_pipeline` no longer panics if attributes are given with an empty list of attributes to interpolate. The SPH interpolator and the vertex connectivity are no longer built for the SPH normals and the normal smoothing if no normals are computed (`--normals=off`)
 - Py: Document that the arrays of meshes and attributes (e.g. `TriMesh3d.vertices`) are views of the mesh data and that `marching_cubes_cleanup` and `barnacle_decimation` replace this data, so that arrays obtained before these calls become invalid
 - Lib: `postprocessing::par_laplacian_smoothing_inplace` writes the result into the vertex storage of the mesh, previously the mesh got a new vertex storage for an odd number of iterations. With the Python bindings, arrays of the vertices obtained before `laplacian_smoothing_parallel` referred to freed memory in this case, now they contain the smoothed positions (the results are unchanged)
 - Py: `laplacian_smoothing_parallel` and `laplacian_smoothing_normals_parallel` raise a `ValueError` if the vertex connectivity (or the weights) do not have one entry per vertex. `VertexVertexConnectivity` stores the flat connectivity internally, `copy_connectivity` and `take_connectivity` convert it into lists as before

### New features

 - Lib: Add the option `Parameters::weighted_neighbor_counts` to compute per particle weighted neighbor counts (returned in `SurfaceReconstruction::particle_weighted_neighbor_counts`) as part of the density computation. In the subdomain-grid reconstruction they are computed from the per-subdomain neighborhood lists, so no global neighborhood lists are required. The functions `density_map::compute_weighted_neighbor_counts` and `weighted_neighbor_count_contribution` compute them from existing neighborhood lists
 - Lib: The new `mesh::VertexVertexConnectivity` stores the neighbor lists of all vertices in a single flat array (see the breaking changes above), with checked access (`get_neighbors`), access to the flat storage (`offsets`, `flat_neighbors`, `into_offsets_and_neighbors`)
 - Lib: `FlatNeighborhoodList` provides the same accessors as `VertexVertexConnectivity` (`is_empty`, `neighbors`, indexing, an exact-size iterator) and implements `Clone`, `Debug`, `PartialEq` and `Eq`. Its iterator no longer depends on an out-of-bounds lookup to end
 - Lib: Add `HalfEdgeTriMesh::half_edges` (iterator over all half-edges) and implement `PartialEq` and `Eq` for `HalfEdge`
 - Lib: The new module `limits` collects the size limits of the data structures with 32-bit indices (`HalfEdgeTriMesh`, `VertexVertexConnectivity` and the level-set evaluation with SIMD) with functions to check them beforehand (`check_half_edge_mesh`, `check_vertex_connectivity`). The subdomain-grid reconstruction returns an error instead of panicking if the domain is too large for the level-set evaluation with SIMD (more than about 2.1 billion grid points along an axis with AVX2, 4.29 billion with NEON, e.g. due to particles far away from the fluid), and the mesh cleanup performs the collapses sequentially instead of panicking if the grid has more than `u32::MAX` points along an axis
 - CLI: The `reconstruction_pipeline` checks the size limits of the enabled post-processing steps directly after the reconstruction and returns an error (naming the steps that have to be disabled) instead of panicking during the post-processing
 - Py: `marching_cubes_cleanup` returns the `VertexVertexConnectivity` of the simplified mesh (like `barnacle_decimation`) instead of `None`, so it can be used for the smoothing without computing it again
 - Lib: The trait `neighborhood_search::NeighborhoodList` has a provided `is_empty` method and `neighborhood_search::compute_neigborhood_stats` accepts a slice of neighbor lists instead of `&Vec`
 - Py: Add the `weighted_neighbor_counts` argument to `reconstruct_surface` and the `particle_weighted_neighbor_counts` property to `SurfaceReconstruction`, document the returned data of `reconstruction_pipeline` (regenerated type stubs)

### Performance improvements

The following changes only improve the performance and give identical results (except where noted in the sections above).

Surface reconstruction (subdomain grid):
 - Lib: Faster decomposition of the particles into subdomains: each chunk of particles counts its particles per subdomain in a dense array instead of a concurrent hash map, and the particles are then copied directly to their final position in the subdomain arrays (falls back to the previous hash map approach if the dense counters would need too much memory). The subdomains are processed in a fixed pseudo-random order
 - Lib: Faster neighborhood search and particle density computation: a dense cell grid per subdomain instead of spatial hashing, neighbors are collected without branching on the distance test, the cubic spline kernel evaluates both pieces of the spline and selects the result, the neighborhood search stores the squared distances of the neighbors (so the densities and weighted neighbor counts are computed without accessing the particle positions again), the neighbor indices are only stored if the global neighborhood lists are requested, and with SIMD enabled, the NEON and AVX2 neighborhood searches test four or eight neighbor candidates at once (writing the squared distances into the spare capacity of the output without zero-filling it first)
 - Lib: Faster level-set evaluation and marching cubes triangulation: the NEON and AVX2 level-set evaluations skip grid points outside of the kernel support, precompute grid coordinates (including the squared distances in y-direction per particle), update the remaining grid points of every row with a masked vector operation instead of a scalar loop (without a hard to predict branch per row) and evaluate only the outer piece of the cubic spline for rows of grid points farther than half the compact support radius from the particle (decided by an exact threshold of the squared distance instead of a square root per row), the triangulation of dense subdomains skips cells without grid points on both sides of the surface before computing their indices, and sparse subdomains collect the cells adjacent to a grid point only once, when the point crosses the surface threshold, instead of after every update (about half the time for sparse subdomains)
 - Lib: The global neighborhood lists of the subdomain grid approach are only allocated if they are requested (previously an empty list per particle was always allocated, about 320 MB for 13.4M particles, which also lowers the peak memory)
 - Lib: Faster stitching of the subdomain meshes by copying interior data in parallel and deduplicating boundary vertices by sorting instead of hashing

Post-processing:
 - Lib: Faster mesh cleanup (`marching_cubes_cleanup`), which also benefits the barnacle decimation and other users of `HalfEdgeTriMesh`:
   - only the first iteration checks all vertices for collapse candidates, later iterations only re-check the candidates of the previous iteration (vertices cannot become candidates through collapses)
   - vertices that cannot be collapsed are skipped, removed elements are tracked in flag arrays instead of hash sets, and checks of edge collapses are cheaper
   - the half-edge mesh of closed, manifold meshes is constructed in parallel with little temporary memory (falls back to the sequential construction otherwise), and removed elements are dropped in parallel when converting back to a triangle mesh
   - half-edges are stored compactly with 32-bit indices (16 instead of 56 bytes per half-edge, about 70% less memory for the half-edges) and the outgoing half-edges of all vertices are stored in a single flat array
   - the edge collapses are performed in parallel: the vertices are assigned to cubic blocks of 64 grid points by their nearest grid point and the blocks are processed in eight phases (by the parity of their block coordinates), in each phase all blocks in parallel. A block only performs collapses whose affected vertices lie within the block extended by a margin of two grid points, other collapses are deferred to a final sequential pass
 - Lib: Faster mesh smoothing and normal smoothing with the flat `VertexVertexConnectivity` (with 32-bit neighbor indices, which halves the memory traffic of the connectivity), which also avoids the costly freeing of a separate `Vec` per vertex
 - Lib: Faster area-weighted vertex normals (`par_vertex_normals`): the offsets of the adjacent triangles of the vertices are computed in parallel
 - Lib: About 10x faster vertex-vertex connectivity of triangle meshes (`TriMesh3d::vertex_vertex_connectivity`, also when called through `MeshWithData` or `Cow`), which is used by the CLI for the mesh smoothing and normal smoothing with `--mesh-cleanup=off`: it is computed in parallel with the same order of the neighbors as before
 - Lib: Much faster construction and queries of the `SphInterpolator` (used for the smoothing weights, SPH normals and attribute interpolation): the single-threaded R-tree was replaced by a parallel, sorted cell grid (removes the `rstar` dependency). The particles are distributed in parallel to buckets of neighboring cells that are sorted separately, a per-column index of the non-empty cells replaces a search over all cells, neighbors are collected without branching, and consecutive interpolation points in the same cell reuse the particle ranges of the neighboring cells
 - CLI: Much faster computation of the smoothing weights (`--mesh-smoothing-weights=on`) with lower peak memory usage by using the weighted neighbor counts from the reconstruction instead of global neighborhood lists
 - CLI: The `reconstruction_pipeline` only builds the `SphInterpolator` and computes the smoothing weights if they are used, i.e. if the mesh is smoothed (`mesh_smoothing_iters` > 0) or the weights are written out (`output_mesh_smoothing_weights`). Previously, they were computed whenever `mesh_smoothing_weights` was enabled, which is the default of the Python `reconstruction_pipeline` (about 8% faster on the canyon scene without smoothing). The weighted neighbor counts are still returned as documented
 - CLI: The `reconstruction_pipeline` no longer copies the mesh for the post-processing unless the raw mesh is requested (`output_raw_mesh`), the post-processing works on the mesh of the reconstruction directly
 - CLI: `--output-raw-mesh=on` writes the raw mesh without copying it first

Input and output:
 - Lib: About 5x faster reading of XYZ files: the file is read in parallel chunks directly into the memory of the returned particles
 - Lib: About 2x faster writing of VTK files: the file is encoded into memory (reserved up front from the size of the data) and written in chunks of 4 MiB, and meshes are converted to `vtkio` types in parallel (vector attributes like normals by a single copy)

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
