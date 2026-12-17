# Benchmark history

This file records full timing logs of the `splashsurf` CLI for a reference scene to track the performance across versions.
The newest entry is at the top.
For a shorter example of the surface reconstruction without post-processing see the [benchmark example](README.md#benchmark-example) in the README.

All entries use the "canyon" scene with 13353401 particles and the recommended post-processing settings from the [weighted surface smoothing](README.md#weighted-surface-smoothing) section:
```
splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
```

Notes:
 - The input data of the canyon scene is currently not publicly available.
 - The binaries are release builds (`cargo build --release`) without `-C target-cpu=native`.
 - Each entry shows the run closest to the median total time out of 10 runs. The entries were measured in sessions that ran the binaries of all commits interleaved (alternating order per round). The Mac is about 10% faster during the first minutes of sustained load, so new measurements should start after a few minutes of warm-up runs. Timings of different machines are not comparable, so new entries should be measured on the same machine as the previous ones whenever possible (and old versions can be re-measured for a new machine).
 - To add a new entry, follow the corresponding step in the [release checklist](RELEASE_CHECKLIST.md).

## Unreleased (faster level-set evaluation, triangulation and VTK writing)

Measured on 2026-12-17 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Port the fused per-plane level-set loop to AVX2".
Total: **1.47 s** (median of 10 runs, range 1.45 s to 1.66 s).

Changes since v0.15.0: branch-free level-set evaluation of dense subdomains with fused multiply-adds (the values change at the rounding level of `f32`), triangulation of dense subdomains with bit masks of the cells that cross the surface, and parallel encoding of VTK files (see [CHANGELOG](CHANGELOG.md)). In the same session, the binary of the "v0.15.0 development (refinements of the level-set evaluation, cleanup and I/O)" entry took 1.79 s (median of 10 runs, interleaved with the runs of this entry). In a second session interleaved with v0.15.0, this binary took 1.49 s and v0.15.0 1.83 s.

<details>
<summary>Full log</summary>

```
[21:31:24.804][INFO] target/release/splashsurf v0.15.0 (splashsurf)
[21:31:24.805][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:31:24.805][INFO] Using single precision (f32) for surface reconstruction.
[21:31:24.805][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:31:24.815][INFO] Successfully read dataset with 13353401 particle positions.
[21:31:24.815][INFO] Vectorization enabled with support detected for NEON instructions.
[21:31:24.817][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:31:24.817][INFO] Using subdomain grid: max domain extent (9691) > cubes per subdomain + 20% (76).
[21:31:24.817][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[21:31:24.817][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[21:31:24.817][INFO] Number of subdomains: 642960 (94x45x152)
[21:31:24.817][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:31:24.817][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[21:31:24.817][INFO] Starting classification of particles into subdomains.
[21:31:24.858][INFO] Starting computation of global density vector.
[21:31:25.025][INFO] Largest subdomain has 29220 particles.
[21:31:25.025][INFO] Subdomains with 1461 or less particles will be considered sparse.
[21:31:25.025][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:31:25.556][INFO] Starting stitching of subdomain meshes to global mesh.
[21:31:25.608][INFO] Global mesh has 12281068 vertices and 24555340 triangles.
[21:31:25.608][INFO] Post-processing: Performing mesh cleanup
[21:31:25.949][INFO] Post-processing: Cleanup reduced number of vertices to 62.98% and number of triangles to 62.97% of original mesh.
[21:31:25.949][INFO] Post-processing: Initializing interpolator...
[21:31:25.949][INFO] Constructing global acceleration structure for SPH interpolation to 7734003 vertices...
[21:31:25.985][INFO] Post-processing: Computing smoothing weights...
[21:31:26.094][INFO] Post-processing: Smoothing mesh...
[21:31:26.151][INFO] Post-processing: Computing surface normals...
[21:31:26.151][INFO] Using area weighted triangle normals for surface normals
[21:31:26.173][INFO] Post-processing: Smoothing normals...
[21:31:26.207][INFO] Writing mesh with 7734003 vertices and 15462090 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:31:26.276][INFO] Successfully wrote mesh to file.
[21:31:26.276][INFO] Successfully finished processing all inputs.
[21:31:26.276][INFO] Timings:
[21:31:26.276][INFO] reconstruct subcommand: 100.00%, 1471.61ms avg, 1 call (total: 1.472s)
[21:31:26.276][INFO]   surface reconstruction: 100.00%, 1471.58ms avg, 1 call (total: 1.472s)
[21:31:26.276][INFO]     loading particle positions: 0.71%, 10.43ms avg, 1 call (total: 0.010s)
[21:31:26.276][INFO]     compute minimum enclosing aabb: 0.10%, 1.53ms avg, 1 call (total: 0.002s)
[21:31:26.276][INFO]     surface reconstruction subdomain-grid: 53.76%, 791.12ms avg, 1 call (total: 0.791s)
[21:31:26.276][INFO]       decomposition: 5.24%, 41.45ms avg, 1 call (total: 0.041s)
[21:31:26.276][INFO]         classifying particles: 41.08%, 17.03ms avg, 1 call (total: 0.017s)
[21:31:26.276][INFO]         initializing flat subdomain data and index mapping: 2.27%, 0.94ms avg, 1 call (total: 0.001s)
[21:31:26.276][INFO]         copying particles to subdomains: 56.59%, 23.46ms avg, 1 call (total: 0.023s)
[21:31:26.276][INFO]       compute_global_density_vector: 21.05%, 166.51ms avg, 1 call (total: 0.167s)
[21:31:26.276][INFO]         subdomain density computation: ≈100.00%, 0.76ms avg, 3886 calls (total: 2.945s)
[21:31:26.276][INFO]           collect subdomain data: 1.17%, 0.01ms avg, 3886 calls (total: 0.035s)
[21:31:26.276][INFO]           initialize particle filter: 0.89%, 0.01ms avg, 3886 calls (total: 0.026s)
[21:31:26.276][INFO]           neighborhood_search_dense_grid_flat_filtered: 74.81%, 0.57ms avg, 3886 calls (total: 2.203s)
[21:31:26.276][INFO]             sort particles into dense cell grid: 5.73%, 0.03ms avg, 3886 calls (total: 0.126s)
[21:31:26.276][INFO]             collect particle neighbors: 93.95%, 0.53ms avg, 3886 calls (total: 2.070s)
[21:31:26.276][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 18.67%, 0.14ms avg, 3886 calls (total: 0.550s)
[21:31:26.276][INFO]           update global density values: 4.30%, 0.03ms avg, 3886 calls (total: 0.127s)
[21:31:26.276][INFO]       reconstruction: 67.11%, 530.93ms avg, 1 call (total: 0.531s)
[21:31:26.276][INFO]         subdomain reconstruction (dense): ≈90.50%, 4.85ms avg, 1760 calls (total: 8.543s)
[21:31:26.276][INFO]           density grid loop (neon): 86.39%, 4.19ms avg, 1760 calls (total: 7.381s)
[21:31:26.276][INFO]           mc triangulation loop: 12.88%, 0.63ms avg, 1760 calls (total: 1.101s)
[21:31:26.276][INFO]         subdomain reconstruction (sparse): ≈9.50%, 0.42ms avg, 2126 calls (total: 0.897s)
[21:31:26.276][INFO]           density grid loop (sparse): 73.74%, 0.31ms avg, 2126 calls (total: 0.662s)
[21:31:26.276][INFO]           mc triangulation loop: 23.64%, 0.10ms avg, 2126 calls (total: 0.212s)
[21:31:26.276][INFO]       stitching: 6.45%, 51.05ms avg, 1 call (total: 0.051s)
[21:31:26.276][INFO]         surface patch offset scan: 0.05%, 0.03ms avg, 1 call (total: 0.000s)
[21:31:26.276][INFO]         copy interior verts/tris: 40.73%, 20.79ms avg, 1 call (total: 0.021s)
[21:31:26.276][INFO]         deduplicate exterior verts: 38.73%, 19.77ms avg, 1 call (total: 0.020s)
[21:31:26.276][INFO]         copy exterior tris: 13.70%, 6.99ms avg, 1 call (total: 0.007s)
[21:31:26.276][INFO]     postprocessing: 40.73%, 599.42ms avg, 1 call (total: 0.599s)
[21:31:26.276][INFO]       marching_cubes_cleanup: 56.85%, 340.77ms avg, 1 call (total: 0.341s)
[21:31:26.276][INFO]         determine nearest grid points: 2.39%, 8.15ms avg, 1 call (total: 0.008s)
[21:31:26.276][INFO]         mesh displacement: 97.61%, 332.62ms avg, 1 call (total: 0.333s)
[21:31:26.276][INFO]           construct_half_edge_mesh: 44.39%, 147.63ms avg, 1 call (total: 0.148s)
[21:31:26.276][INFO]             sort edges by vertex: 23.61%, 34.86ms avg, 1 call (total: 0.035s)
[21:31:26.276][INFO]             find opposite edges: 30.71%, 45.34ms avg, 1 call (total: 0.045s)
[21:31:26.276][INFO]             number half-edges: 9.56%, 14.11ms avg, 1 call (total: 0.014s)
[21:31:26.276][INFO]             create half-edges: 20.45%, 30.19ms avg, 1 call (total: 0.030s)
[21:31:26.276][INFO]             collect vertex connectivity: 15.62%, 23.06ms avg, 1 call (total: 0.023s)
[21:31:26.277][INFO]           mesh displacement iteration: 37.46%, 31.15ms avg, 4 calls (total: 0.125s)
[21:31:26.277][INFO]             find collapse candidates: 19.97%, 6.22ms avg, 4 calls (total: 0.025s)
[21:31:26.277][INFO]             grid point coordinates: 1.70%, 2.12ms avg, 1 call (total: 0.002s)
[21:31:26.277][INFO]             sort candidates into blocks: 7.38%, 9.20ms avg, 1 call (total: 0.009s)
[21:31:26.277][INFO]             parallel collapses: 69.81%, 86.98ms avg, 1 call (total: 0.087s)
[21:31:26.277][INFO]             sequential collapses: 1.12%, 0.35ms avg, 4 calls (total: 0.001s)
[21:31:26.277][INFO]           into_parts: 17.82%, 59.26ms avg, 1 call (total: 0.059s)
[21:31:26.277][INFO]       initialize interpolator: 6.04%, 36.23ms avg, 1 call (total: 0.036s)
[21:31:26.277][INFO]         build sorted cell grid: 99.95%, 36.21ms avg, 1 call (total: 0.036s)
[21:31:26.277][INFO]       compute smoothing weights: 18.24%, 109.34ms avg, 1 call (total: 0.109s)
[21:31:26.277][INFO]         interpolate weighted neighbor counts: 99.27%, 108.53ms avg, 1 call (total: 0.109s)
[21:31:26.277][INFO]           interpolate_quantity_inplace: 100.00%, 108.53ms avg, 1 call (total: 0.109s)
[21:31:26.277][INFO]       mesh smoothing: 9.45%, 56.66ms avg, 1 call (total: 0.057s)
[21:31:26.277][INFO]         laplacian_smoothing: 99.91%, 56.61ms avg, 1 call (total: 0.057s)
[21:31:26.277][INFO]           laplacian_smoothing iter: 93.34%, 3.52ms avg, 15 calls (total: 0.053s)
[21:31:26.277][INFO]       compute normals: 9.40%, 56.33ms avg, 1 call (total: 0.056s)
[21:31:26.277][INFO]         mesh.par_vertex_normals: 39.34%, 22.16ms avg, 1 call (total: 0.022s)
[21:31:26.277][INFO]         par_laplacian_smoothing_normals_inplace: 60.49%, 34.07ms avg, 1 call (total: 0.034s)
[21:31:26.277][INFO]           smoothing iteration: 98.35%, 3.35ms avg, 10 calls (total: 0.034s)
[21:31:26.277][INFO]     write surface mesh to file: 4.69%, 68.99ms avg, 1 call (total: 0.069s)
[21:31:26.277][INFO]       write_vtk: 99.91%, 68.93ms avg, 1 call (total: 0.069s)
[21:31:26.277][INFO]         convert to vtk data set: 12.49%, 8.61ms avg, 1 call (total: 0.009s)
[21:31:26.277][INFO]         encode vtk file: 31.01%, 21.37ms avg, 1 call (total: 0.021s)
[21:31:26.277][INFO]         write file: 56.44%, 38.90ms avg, 1 call (total: 0.039s)
[21:31:26.277][INFO] Finished at 2026-12-17T21:31:26.277110+01:00.
```

</details>

## v0.15.0

Measured on 2026-12-17 on an Apple M5 Pro (18 cores, macOS 27.2), interleaved with the binary of the entry above.
Total: **1.83 s** (median of 10 runs, range 1.78 s to 1.87 s).

Changes since the previous entry: fixes and cleanups before the release, among them the corrected weighted Laplacian smoothing and its new default weight normalization (see [CHANGELOG](CHANGELOG.md)). The 0.15.0 changelog quotes the 1.78 s of the previous entry.

<details>
<summary>Full log</summary>

```
[21:48:36.876][INFO] target/release/splashsurf v0.15.0 (splashsurf)
[21:48:36.876][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:48:36.876][INFO] Using single precision (f32) for surface reconstruction.
[21:48:36.876][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:48:36.888][INFO] Successfully read dataset with 13353401 particle positions.
[21:48:36.888][INFO] Vectorization enabled with support detected for NEON instructions.
[21:48:36.890][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:48:36.890][INFO] Using subdomain grid: max domain extent (9691) > cubes per subdomain + 20% (76).
[21:48:36.890][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[21:48:36.890][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[21:48:36.890][INFO] Number of subdomains: 642960 (94x45x152)
[21:48:36.890][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:48:36.890][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[21:48:36.890][INFO] Starting classification of particles into subdomains.
[21:48:36.934][INFO] Starting computation of global density vector.
[21:48:37.106][INFO] Largest subdomain has 29220 particles.
[21:48:37.106][INFO] Subdomains with 1461 or less particles will be considered sparse.
[21:48:37.106][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:48:37.932][INFO] Starting stitching of subdomain meshes to global mesh.
[21:48:37.987][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[21:48:37.987][INFO] Post-processing: Performing mesh cleanup
[21:48:38.331][INFO] Post-processing: Cleanup reduced number of vertices to 62.98% and number of triangles to 62.97% of original mesh.
[21:48:38.331][INFO] Post-processing: Initializing interpolator...
[21:48:38.331][INFO] Constructing global acceleration structure for SPH interpolation to 7734009 vertices...
[21:48:38.366][INFO] Post-processing: Computing smoothing weights...
[21:48:38.476][INFO] Post-processing: Smoothing mesh...
[21:48:38.533][INFO] Post-processing: Computing surface normals...
[21:48:38.533][INFO] Using area weighted triangle normals for surface normals
[21:48:38.555][INFO] Post-processing: Smoothing normals...
[21:48:38.590][INFO] Writing mesh with 7734009 vertices and 15462102 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:48:38.708][INFO] Successfully wrote mesh to file.
[21:48:38.708][INFO] Successfully finished processing all inputs.
[21:48:38.708][INFO] Timings:
[21:48:38.708][INFO] reconstruct subcommand: 100.00%, 1831.81ms avg, 1 call (total: 1.832s)
[21:48:38.708][INFO]   surface reconstruction: 100.00%, 1831.76ms avg, 1 call (total: 1.832s)
[21:48:38.708][INFO]     loading particle positions: 0.66%, 12.16ms avg, 1 call (total: 0.012s)
[21:48:38.708][INFO]     compute minimum enclosing aabb: 0.08%, 1.54ms avg, 1 call (total: 0.002s)
[21:48:38.708][INFO]     surface reconstruction subdomain-grid: 59.90%, 1097.21ms avg, 1 call (total: 1.097s)
[21:48:38.708][INFO]       decomposition: 4.01%, 44.03ms avg, 1 call (total: 0.044s)
[21:48:38.708][INFO]         classifying particles: 37.09%, 16.33ms avg, 1 call (total: 0.016s)
[21:48:38.708][INFO]         initializing flat subdomain data and index mapping: 2.50%, 1.10ms avg, 1 call (total: 0.001s)
[21:48:38.708][INFO]         copying particles to subdomains: 60.37%, 26.58ms avg, 1 call (total: 0.027s)
[21:48:38.708][INFO]       compute_global_density_vector: 15.67%, 171.95ms avg, 1 call (total: 0.172s)
[21:48:38.708][INFO]         subdomain density computation: ≈100.00%, 0.78ms avg, 3886 calls (total: 3.047s)
[21:48:38.708][INFO]           collect subdomain data: 1.15%, 0.01ms avg, 3886 calls (total: 0.035s)
[21:48:38.708][INFO]           initialize particle filter: 0.87%, 0.01ms avg, 3886 calls (total: 0.027s)
[21:48:38.708][INFO]           neighborhood_search_dense_grid_flat_filtered: 74.96%, 0.59ms avg, 3886 calls (total: 2.284s)
[21:48:38.708][INFO]             sort particles into dense cell grid: 5.87%, 0.03ms avg, 3886 calls (total: 0.134s)
[21:48:38.708][INFO]             collect particle neighbors: 93.82%, 0.55ms avg, 3886 calls (total: 2.143s)
[21:48:38.708][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 18.38%, 0.14ms avg, 3886 calls (total: 0.560s)
[21:48:38.708][INFO]           update global density values: 4.48%, 0.04ms avg, 3886 calls (total: 0.136s)
[21:48:38.708][INFO]       reconstruction: 75.34%, 826.62ms avg, 1 call (total: 0.827s)
[21:48:38.708][INFO]         subdomain reconstruction (sparse): ≈6.91%, 0.48ms avg, 2126 calls (total: 1.015s)
[21:48:38.708][INFO]           density grid loop (sparse): 76.00%, 0.36ms avg, 2126 calls (total: 0.772s)
[21:48:38.708][INFO]           mc triangulation loop: 21.60%, 0.10ms avg, 2126 calls (total: 0.219s)
[21:48:38.708][INFO]         subdomain reconstruction (dense): ≈93.09%, 7.77ms avg, 1760 calls (total: 13.676s)
[21:48:38.708][INFO]           density grid loop (neon): 86.87%, 6.75ms avg, 1760 calls (total: 11.881s)
[21:48:38.708][INFO]           mc triangulation loop: 12.66%, 0.98ms avg, 1760 calls (total: 1.732s)
[21:48:38.708][INFO]       stitching: 4.86%, 53.36ms avg, 1 call (total: 0.053s)
[21:48:38.708][INFO]         surface patch offset scan: 0.05%, 0.03ms avg, 1 call (total: 0.000s)
[21:48:38.708][INFO]         copy interior verts/tris: 41.48%, 22.13ms avg, 1 call (total: 0.022s)
[21:48:38.708][INFO]         deduplicate exterior verts: 38.85%, 20.73ms avg, 1 call (total: 0.021s)
[21:48:38.708][INFO]         copy exterior tris: 19.04%, 10.16ms avg, 1 call (total: 0.010s)
[21:48:38.708][INFO]     postprocessing: 32.93%, 603.27ms avg, 1 call (total: 0.603s)
[21:48:38.708][INFO]       marching_cubes_cleanup: 57.11%, 344.50ms avg, 1 call (total: 0.345s)
[21:48:38.708][INFO]         determine nearest grid points: 2.37%, 8.17ms avg, 1 call (total: 0.008s)
[21:48:38.708][INFO]         mesh displacement: 97.63%, 336.33ms avg, 1 call (total: 0.336s)
[21:48:38.708][INFO]           construct_half_edge_mesh: 45.34%, 152.48ms avg, 1 call (total: 0.152s)
[21:48:38.708][INFO]             sort edges by vertex: 25.21%, 38.44ms avg, 1 call (total: 0.038s)
[21:48:38.708][INFO]             find opposite edges: 30.39%, 46.34ms avg, 1 call (total: 0.046s)
[21:48:38.708][INFO]             number half-edges: 9.57%, 14.59ms avg, 1 call (total: 0.015s)
[21:48:38.708][INFO]             create half-edges: 19.49%, 29.72ms avg, 1 call (total: 0.030s)
[21:48:38.708][INFO]             collect vertex connectivity: 15.28%, 23.31ms avg, 1 call (total: 0.023s)
[21:48:38.708][INFO]           mesh displacement iteration: 36.25%, 30.48ms avg, 4 calls (total: 0.122s)
[21:48:38.708][INFO]             find collapse candidates: 19.97%, 6.09ms avg, 4 calls (total: 0.024s)
[21:48:38.708][INFO]             grid point coordinates: 1.56%, 1.90ms avg, 1 call (total: 0.002s)
[21:48:38.708][INFO]             sort candidates into blocks: 7.58%, 9.24ms avg, 1 call (total: 0.009s)
[21:48:38.708][INFO]             parallel collapses: 69.77%, 85.07ms avg, 1 call (total: 0.085s)
[21:48:38.708][INFO]             sequential collapses: 1.11%, 0.34ms avg, 4 calls (total: 0.001s)
[21:48:38.708][INFO]           into_parts: 18.06%, 60.75ms avg, 1 call (total: 0.061s)
[21:48:38.708][INFO]       initialize interpolator: 5.79%, 34.93ms avg, 1 call (total: 0.035s)
[21:48:38.708][INFO]         build sorted cell grid: 99.95%, 34.91ms avg, 1 call (total: 0.035s)
[21:48:38.708][INFO]       compute smoothing weights: 18.23%, 110.00ms avg, 1 call (total: 0.110s)
[21:48:38.708][INFO]         interpolate weighted neighbor counts: 98.74%, 108.61ms avg, 1 call (total: 0.109s)
[21:48:38.708][INFO]           interpolate_quantity_inplace: 100.00%, 108.61ms avg, 1 call (total: 0.109s)
[21:48:38.708][INFO]       mesh smoothing: 9.37%, 56.50ms avg, 1 call (total: 0.056s)
[21:48:38.708][INFO]         laplacian_smoothing: 99.90%, 56.44ms avg, 1 call (total: 0.056s)
[21:48:38.708][INFO]           laplacian_smoothing iter: 93.19%, 3.51ms avg, 15 calls (total: 0.053s)
[21:48:38.708][INFO]       compute normals: 9.49%, 57.27ms avg, 1 call (total: 0.057s)
[21:48:38.708][INFO]         mesh.par_vertex_normals: 38.34%, 21.96ms avg, 1 call (total: 0.022s)
[21:48:38.708][INFO]         par_laplacian_smoothing_normals_inplace: 61.47%, 35.21ms avg, 1 call (total: 0.035s)
[21:48:38.708][INFO]           smoothing iteration: 98.39%, 3.46ms avg, 10 calls (total: 0.035s)
[21:48:38.708][INFO]     write surface mesh to file: 6.41%, 117.48ms avg, 1 call (total: 0.117s)
[21:48:38.708][INFO]       write_vtk: 99.95%, 117.41ms avg, 1 call (total: 0.117s)
[21:48:38.708][INFO]         convert to vtk data set: 7.26%, 8.53ms avg, 1 call (total: 0.009s)
[21:48:38.708][INFO]         encode vtk file: 60.70%, 71.27ms avg, 1 call (total: 0.071s)
[21:48:38.708][INFO]         write file: 32.02%, 37.59ms avg, 1 call (total: 0.038s)
[21:48:38.708][INFO] Finished at 2026-12-17T21:48:38.708527+01:00.
```

</details>

## v0.15.0 development (refinements of the level-set evaluation, cleanup and I/O)

Measured on 2026-12-05 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Keep the vertex storage of the mesh in the Laplacian smoothing" (the binary still reports version 0.14.2).
Total: **1.78 s** (median of 10 runs, range 1.76 s to 1.85 s).

Changes since the previous entry: faster parallel construction of the half-edge mesh, faster level-set evaluation of sparse subdomains and of distant rows in the NEON loop, later cleanup iterations only re-check the previous collapse candidates, global neighborhood lists only if requested, parallel XYZ reading, fewer copies of the mesh and of the VTK data, and zero instead of NaN normals (see [CHANGELOG](CHANGELOG.md)). The x86-only changes (AVX2 ports) do not affect this machine.

<details>
<summary>Full log</summary>

```
[22:19:50.454][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[22:19:50.454][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[22:19:50.454][INFO] Using single precision (f32) for surface reconstruction.
[22:19:50.454][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[22:19:50.464][INFO] Successfully read dataset with 13353401 particle positions.
[22:19:50.464][INFO] Vectorization enabled with support detected for NEON instructions.
[22:19:50.466][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[22:19:50.466][INFO] Using subdomain grid: max domain extent (9691) > cubes per subdomain + 20% (76).
[22:19:50.466][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[22:19:50.466][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[22:19:50.466][INFO] Number of subdomains: 642960 (94x45x152)
[22:19:50.466][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[22:19:50.466][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[22:19:50.466][INFO] Starting classification of particles into subdomains.
[22:19:50.506][INFO] Starting computation of global density vector.
[22:19:50.675][INFO] Largest subdomain has 29220 particles.
[22:19:50.675][INFO] Subdomains with 1461 or less particles will be considered sparse.
[22:19:50.675][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[22:19:51.444][INFO] Starting stitching of subdomain meshes to global mesh.
[22:19:51.497][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[22:19:51.497][INFO] Post-processing: Performing mesh cleanup
[22:19:51.852][INFO] Post-processing: Cleanup reduced number of vertices to 62.98% and number of triangles to 62.97% of original mesh.
[22:19:51.852][INFO] Post-processing: Initializing interpolator...
[22:19:51.852][INFO] Constructing global acceleration structure for SPH interpolation to 7734009 vertices...
[22:19:51.886][INFO] Post-processing: Computing smoothing weights...
[22:19:51.993][INFO] Post-processing: Smoothing mesh...
[22:19:52.055][INFO] Post-processing: Computing surface normals...
[22:19:52.055][INFO] Using area weighted triangle normals for surface normals
[22:19:52.079][INFO] Post-processing: Smoothing normals...
[22:19:52.116][INFO] Writing mesh with 7734009 vertices and 15462102 cells to "out/canyon_13353401_particles_surface.vtk"...
[22:19:52.227][INFO] Successfully wrote mesh to file.
[22:19:52.227][INFO] Successfully finished processing all inputs.
[22:19:52.227][INFO] Timings:
[22:19:52.227][INFO] reconstruct subcommand: 100.00%, 1773.02ms avg, 1 call (total: 1.773s)
[22:19:52.227][INFO]   surface reconstruction: 100.00%, 1772.99ms avg, 1 call (total: 1.773s)
[22:19:52.227][INFO]     loading particle positions: 0.57%, 10.11ms avg, 1 call (total: 0.010s)
[22:19:52.227][INFO]     compute minimum enclosing aabb: 0.09%, 1.68ms avg, 1 call (total: 0.002s)
[22:19:52.227][INFO]     surface reconstruction subdomain-grid: 58.15%, 1031.00ms avg, 1 call (total: 1.031s)
[22:19:52.227][INFO]       decomposition: 3.83%, 39.54ms avg, 1 call (total: 0.040s)
[22:19:52.227][INFO]         classifying particles: 41.45%, 16.39ms avg, 1 call (total: 0.016s)
[22:19:52.227][INFO]         initializing flat subdomain data and index mapping: 2.24%, 0.88ms avg, 1 call (total: 0.001s)
[22:19:52.227][INFO]         copying particles to subdomains: 56.27%, 22.25ms avg, 1 call (total: 0.022s)
[22:19:52.227][INFO]       compute_global_density_vector: 16.38%, 168.89ms avg, 1 call (total: 0.169s)
[22:19:52.227][INFO]         subdomain density computation: ≈100.00%, 0.77ms avg, 3886 calls (total: 2.993s)
[22:19:52.227][INFO]           collect subdomain data: 1.15%, 0.01ms avg, 3886 calls (total: 0.034s)
[22:19:52.227][INFO]           initialize particle filter: 0.87%, 0.01ms avg, 3886 calls (total: 0.026s)
[22:19:52.227][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 73.99%, 0.57ms avg, 3886 calls (total: 2.215s)
[22:19:52.227][INFO]             sort particles into dense cell grid: 5.76%, 0.03ms avg, 3886 calls (total: 0.128s)
[22:19:52.227][INFO]             collect particle neighbors: 93.92%, 0.54ms avg, 3886 calls (total: 2.080s)
[22:19:52.227][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 18.27%, 0.14ms avg, 3886 calls (total: 0.547s)
[22:19:52.227][INFO]           update global density values: 5.56%, 0.04ms avg, 3886 calls (total: 0.167s)
[22:19:52.227][INFO]       reconstruction: 74.60%, 769.10ms avg, 1 call (total: 0.769s)
[22:19:52.227][INFO]         subdomain reconstruction (dense): ≈93.09%, 7.23ms avg, 1760 calls (total: 12.733s)
[22:19:52.227][INFO]           density grid loop (neon): 86.62%, 6.27ms avg, 1760 calls (total: 11.029s)
[22:19:52.227][INFO]           mc triangulation loop: 12.90%, 0.93ms avg, 1760 calls (total: 1.643s)
[22:19:52.227][INFO]         subdomain reconstruction (sparse): ≈6.91%, 0.44ms avg, 2126 calls (total: 0.945s)
[22:19:52.227][INFO]           density grid loop (sparse): 75.54%, 0.34ms avg, 2126 calls (total: 0.714s)
[22:19:52.227][INFO]           mc triangulation loop: 22.02%, 0.10ms avg, 2126 calls (total: 0.208s)
[22:19:52.227][INFO]       stitching: 5.07%, 52.31ms avg, 1 call (total: 0.052s)
[22:19:52.227][INFO]         surface patch offset scan: 0.05%, 0.02ms avg, 1 call (total: 0.000s)
[22:19:52.227][INFO]         copy interior verts/tris: 42.90%, 22.44ms avg, 1 call (total: 0.022s)
[22:19:52.227][INFO]         deduplicate exterior verts: 37.88%, 19.82ms avg, 1 call (total: 0.020s)
[22:19:52.227][INFO]         copy exterior tris: 18.67%, 9.77ms avg, 1 call (total: 0.010s)
[22:19:52.227][INFO]     postprocessing: 34.89%, 618.59ms avg, 1 call (total: 0.619s)
[22:19:52.227][INFO]       marching_cubes_cleanup: 57.41%, 355.14ms avg, 1 call (total: 0.355s)
[22:19:52.228][INFO]         determine nearest grid points: 2.46%, 8.74ms avg, 1 call (total: 0.009s)
[22:19:52.228][INFO]         mesh displacement: 97.54%, 346.40ms avg, 1 call (total: 0.346s)
[22:19:52.228][INFO]           construct_half_edge_mesh: 44.07%, 152.64ms avg, 1 call (total: 0.153s)
[22:19:52.228][INFO]             sort edges by vertex: 23.64%, 36.08ms avg, 1 call (total: 0.036s)
[22:19:52.228][INFO]             find opposite edges: 29.68%, 45.30ms avg, 1 call (total: 0.045s)
[22:19:52.228][INFO]             number half-edges: 9.65%, 14.73ms avg, 1 call (total: 0.015s)
[22:19:52.228][INFO]             create half-edges: 21.57%, 32.93ms avg, 1 call (total: 0.033s)
[22:19:52.228][INFO]             collect vertex connectivity: 15.43%, 23.55ms avg, 1 call (total: 0.024s)
[22:19:52.228][INFO]           mesh displacement iteration: 38.13%, 33.02ms avg, 4 calls (total: 0.132s)
[22:19:52.228][INFO]             find collapse candidates: 18.92%, 6.25ms avg, 4 calls (total: 0.025s)
[22:19:52.228][INFO]             grid point coordinates: 1.66%, 2.19ms avg, 1 call (total: 0.002s)
[22:19:52.228][INFO]             sort candidates into blocks: 8.11%, 10.72ms avg, 1 call (total: 0.011s)
[22:19:52.228][INFO]             parallel collapses: 70.23%, 92.76ms avg, 1 call (total: 0.093s)
[22:19:52.228][INFO]             sequential collapses: 1.07%, 0.35ms avg, 4 calls (total: 0.001s)
[22:19:52.228][INFO]           into_parts: 17.48%, 60.54ms avg, 1 call (total: 0.061s)
[22:19:52.228][INFO]       initialize interpolator: 5.43%, 33.60ms avg, 1 call (total: 0.034s)
[22:19:52.228][INFO]         build sorted cell grid: 99.95%, 33.59ms avg, 1 call (total: 0.034s)
[22:19:52.228][INFO]       compute smoothing weights: 17.27%, 106.83ms avg, 1 call (total: 0.107s)
[22:19:52.228][INFO]         interpolate weighted neighbor counts: 98.98%, 105.74ms avg, 1 call (total: 0.106s)
[22:19:52.228][INFO]           interpolate_quantity_inplace: 100.00%, 105.74ms avg, 1 call (total: 0.106s)
[22:19:52.228][INFO]       mesh smoothing: 10.09%, 62.42ms avg, 1 call (total: 0.062s)
[22:19:52.228][INFO]         laplacian_smoothing: 99.94%, 62.38ms avg, 1 call (total: 0.062s)
[22:19:52.228][INFO]           laplacian_smoothing iter: 94.16%, 3.92ms avg, 15 calls (total: 0.059s)
[22:19:52.228][INFO]       compute normals: 9.79%, 60.55ms avg, 1 call (total: 0.061s)
[22:19:52.228][INFO]         mesh.par_vertex_normals: 38.89%, 23.55ms avg, 1 call (total: 0.024s)
[22:19:52.228][INFO]         par_laplacian_smoothing_normals_inplace: 60.95%, 36.90ms avg, 1 call (total: 0.037s)
[22:19:52.228][INFO]           smoothing iteration: 98.48%, 3.63ms avg, 10 calls (total: 0.036s)
[22:19:52.228][INFO]     write surface mesh to file: 6.29%, 111.53ms avg, 1 call (total: 0.112s)
[22:19:52.228][INFO]       write_vtk: 99.93%, 111.45ms avg, 1 call (total: 0.111s)
[22:19:52.228][INFO]         convert to vtk data set: 8.75%, 9.76ms avg, 1 call (total: 0.010s)
[22:19:52.228][INFO]         encode vtk file: 59.21%, 65.99ms avg, 1 call (total: 0.066s)
[22:19:52.228][INFO]         write file: 32.02%, 35.68ms avg, 1 call (total: 0.036s)
[22:19:52.228][INFO] Finished at 2026-12-05T22:19:52.228111+01:00.
```

</details>

## v0.15.0 development (parallel mesh cleanup)

Measured on 2026-12-04 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Perform the collapses of the mesh cleanup in parallel" (the binary still reports version 0.14.2).
Total: **2.27 s** (median of 10 runs, range 2.24 s to 2.35 s).

Changes since the previous entry: the edge collapses of the mesh cleanup are performed in parallel in spatial blocks, plus bit-identical vertex positions on subdomain boundaries, deterministic area-weighted normals and the fixed `--subdomain-grid-auto-disable` flag (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[21:14:19.682][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[21:14:19.683][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:14:19.683][INFO] Using single precision (f32) for surface reconstruction.
[21:14:19.683][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:14:19.707][INFO] Successfully read dataset with 13353401 particle positions.
[21:14:19.707][INFO] Vectorization enabled with support detected for NEON instructions.
[21:14:19.709][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:14:19.709][INFO] Enabling decomposition: true. Max domain extent (9691) > cubes per subdomain + 20% (76)
[21:14:19.709][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[21:14:19.709][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[21:14:19.709][INFO] Number of subdomains: 642960 (94x45x152)
[21:14:19.709][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:14:19.709][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[21:14:19.709][INFO] Starting classification of particles into subdomains.
[21:14:19.754][INFO] Starting computation of global density vector.
[21:14:19.963][INFO] Largest subdomain has 29220 particles.
[21:14:19.963][INFO] Subdomains with 1461 or less particles will be considered sparse.
[21:14:19.963][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:14:21.093][INFO] Starting stitching of subdomain meshes to global mesh.
[21:14:21.139][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[21:14:21.144][INFO] Post-processing: Performing mesh cleanup
[21:14:21.553][INFO] Post-processing: Cleanup reduced number of vertices to 62.98% and number of triangles to 62.97% of original mesh.
[21:14:21.553][INFO] Post-processing: Initializing interpolator...
[21:14:21.553][INFO] Constructing global acceleration structure for SPH interpolation to 7734009 vertices...
[21:14:21.583][INFO] Post-processing: Computing smoothing weights...
[21:14:21.694][INFO] Post-processing: Smoothing mesh...
[21:14:21.757][INFO] Post-processing: Computing surface normals...
[21:14:21.757][INFO] Using area weighted triangle normals for surface normals
[21:14:21.799][INFO] Post-processing: Smoothing normals...
[21:14:21.839][INFO] Writing mesh with 7734009 vertices and 15462102 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:14:21.965][INFO] Successfully wrote mesh to file.
[21:14:21.965][INFO] Successfully finished processing all inputs.
[21:14:21.965][INFO] Timings:
[21:14:21.965][INFO] reconstruct subcommand: 100.00%, 2281.94ms avg, 1 call (total: 2.282s)
[21:14:21.965][INFO]   surface reconstruction: 100.00%, 2281.91ms avg, 1 call (total: 2.282s)
[21:14:21.965][INFO]     loading particle positions: 1.07%, 24.48ms avg, 1 call (total: 0.024s)
[21:14:21.965][INFO]     compute minimum enclosing aabb: 0.09%, 2.08ms avg, 1 call (total: 0.002s)
[21:14:21.965][INFO]     surface reconstruction subdomain-grid: 62.86%, 1434.36ms avg, 1 call (total: 1.434s)
[21:14:21.965][INFO]       decomposition: 3.14%, 44.97ms avg, 1 call (total: 0.045s)
[21:14:21.965][INFO]         classifying particles: 44.11%, 19.84ms avg, 1 call (total: 0.020s)
[21:14:21.965][INFO]         initializing flat subdomain data and index mapping: 2.18%, 0.98ms avg, 1 call (total: 0.001s)
[21:14:21.965][INFO]         copying particles to subdomains: 53.66%, 24.13ms avg, 1 call (total: 0.024s)
[21:14:21.965][INFO]       compute_global_density_vector: 14.54%, 208.57ms avg, 1 call (total: 0.209s)
[21:14:21.965][INFO]         subdomain density computation: ≈100.00%, 0.85ms avg, 3886 calls (total: 3.304s)
[21:14:21.965][INFO]           collect subdomain data: 1.03%, 0.01ms avg, 3886 calls (total: 0.034s)
[21:14:21.965][INFO]           initialize particle filter: 0.82%, 0.01ms avg, 3886 calls (total: 0.027s)
[21:14:21.965][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 76.68%, 0.65ms avg, 3886 calls (total: 2.534s)
[21:14:21.965][INFO]             sort particles into dense cell grid: 5.93%, 0.04ms avg, 3886 calls (total: 0.150s)
[21:14:21.965][INFO]             collect particle neighbors: 93.76%, 0.61ms avg, 3886 calls (total: 2.376s)
[21:14:21.965][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 17.07%, 0.15ms avg, 3886 calls (total: 0.564s)
[21:14:21.965][INFO]           update global density values: 4.25%, 0.04ms avg, 3886 calls (total: 0.141s)
[21:14:21.965][INFO]       reconstruction: 78.79%, 1130.09ms avg, 1 call (total: 1.130s)
[21:14:21.965][INFO]         subdomain reconstruction (dense): ≈90.92%, 10.42ms avg, 1760 calls (total: 18.344s)
[21:14:21.965][INFO]           density grid loop (neon): 90.69%, 9.45ms avg, 1760 calls (total: 16.636s)
[21:14:21.965][INFO]           mc triangulation loop: 8.96%, 0.93ms avg, 1760 calls (total: 1.644s)
[21:14:21.965][INFO]         subdomain reconstruction (sparse): ≈9.08%, 0.86ms avg, 2126 calls (total: 1.832s)
[21:14:21.965][INFO]           density grid loop (sparse): 49.01%, 0.42ms avg, 2126 calls (total: 0.898s)
[21:14:21.965][INFO]           mc triangulation loop: 49.59%, 0.43ms avg, 2126 calls (total: 0.908s)
[21:14:21.965][INFO]       stitching: 3.17%, 45.47ms avg, 1 call (total: 0.045s)
[21:14:21.965][INFO]         surface patch offset scan: 0.05%, 0.02ms avg, 1 call (total: 0.000s)
[21:14:21.965][INFO]         copy interior verts/tris: 43.32%, 19.70ms avg, 1 call (total: 0.020s)
[21:14:21.965][INFO]         deduplicate exterior verts: 34.87%, 15.86ms avg, 1 call (total: 0.016s)
[21:14:21.965][INFO]         copy exterior tris: 21.14%, 9.61ms avg, 1 call (total: 0.010s)
[21:14:21.965][INFO]     postprocessing: 30.49%, 695.81ms avg, 1 call (total: 0.696s)
[21:14:21.965][INFO]       copy mesh for cleanup: 6.14%, 42.72ms avg, 1 call (total: 0.043s)
[21:14:21.965][INFO]       marching_cubes_cleanup: 52.65%, 366.37ms avg, 1 call (total: 0.366s)
[21:14:21.965][INFO]         determine nearest grid points: 2.07%, 7.60ms avg, 1 call (total: 0.008s)
[21:14:21.965][INFO]         mesh displacement: 97.92%, 358.77ms avg, 1 call (total: 0.359s)
[21:14:21.965][INFO]           construct_half_edge_mesh: 49.57%, 177.83ms avg, 1 call (total: 0.178s)
[21:14:21.965][INFO]             sort edges by vertex: 25.05%, 44.55ms avg, 1 call (total: 0.045s)
[21:14:21.965][INFO]             find opposite edges: 27.45%, 48.82ms avg, 1 call (total: 0.049s)
[21:14:21.965][INFO]             number half-edges: 18.98%, 33.76ms avg, 1 call (total: 0.034s)
[21:14:21.965][INFO]             create half-edges: 14.95%, 26.59ms avg, 1 call (total: 0.027s)
[21:14:21.965][INFO]             collect vertex connectivity: 13.55%, 24.10ms avg, 1 call (total: 0.024s)
[21:14:21.965][INFO]           mesh displacement iteration: 36.79%, 33.00ms avg, 4 calls (total: 0.132s)
[21:14:21.965][INFO]             find collapse candidates: 29.64%, 9.78ms avg, 4 calls (total: 0.039s)
[21:14:21.965][INFO]             grid point coordinates: 7.55%, 9.97ms avg, 1 call (total: 0.010s)
[21:14:21.965][INFO]             sort candidates into blocks: 7.35%, 9.70ms avg, 1 call (total: 0.010s)
[21:14:21.965][INFO]             parallel collapses: 53.98%, 71.24ms avg, 1 call (total: 0.071s)
[21:14:21.965][INFO]             sequential collapses: 1.48%, 0.49ms avg, 4 calls (total: 0.002s)
[21:14:21.965][INFO]           into_parts: 13.40%, 48.08ms avg, 1 call (total: 0.048s)
[21:14:21.965][INFO]       initialize interpolator: 4.27%, 29.74ms avg, 1 call (total: 0.030s)
[21:14:21.965][INFO]         build sorted cell grid: 99.95%, 29.72ms avg, 1 call (total: 0.030s)
[21:14:21.965][INFO]       compute smoothing weights: 16.02%, 111.45ms avg, 1 call (total: 0.111s)
[21:14:21.965][INFO]         interpolate weighted neighbor counts: 97.45%, 108.61ms avg, 1 call (total: 0.109s)
[21:14:21.965][INFO]           interpolate_quantity_inplace: 99.99%, 108.60ms avg, 1 call (total: 0.109s)
[21:14:21.965][INFO]       mesh smoothing: 9.02%, 62.77ms avg, 1 call (total: 0.063s)
[21:14:21.965][INFO]         laplacian_smoothing: 99.89%, 62.70ms avg, 1 call (total: 0.063s)
[21:14:21.965][INFO]           laplacian_smoothing iter: 93.86%, 3.92ms avg, 15 calls (total: 0.059s)
[21:14:21.965][INFO]       compute normals: 11.88%, 82.65ms avg, 1 call (total: 0.083s)
[21:14:21.965][INFO]         mesh.par_vertex_normals: 50.82%, 42.00ms avg, 1 call (total: 0.042s)
[21:14:21.965][INFO]         par_laplacian_smoothing_normals_inplace: 43.66%, 36.08ms avg, 1 call (total: 0.036s)
[21:14:21.965][INFO]           smoothing iteration: 98.72%, 3.56ms avg, 10 calls (total: 0.036s)
[21:14:21.965][INFO]     write surface mesh to file: 5.48%, 125.10ms avg, 1 call (total: 0.125s)
[21:14:21.965][INFO]       write_vtk: 99.93%, 125.02ms avg, 1 call (total: 0.125s)
[21:14:21.965][INFO]         convert to vtk data set: 18.75%, 23.44ms avg, 1 call (total: 0.023s)
[21:14:21.965][INFO]         encode vtk file: 55.75%, 69.69ms avg, 1 call (total: 0.070s)
[21:14:21.965][INFO]         write file: 25.48%, 31.86ms avg, 1 call (total: 0.032s)
[21:14:21.965][INFO] Finished at 2026-12-04T21:14:21.965352+01:00.
```

</details>

## v0.15.0 development (faster subdomain decomposition)

Measured on 2026-12-04 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up the decomposition into subdomains" (the binary still reports version 0.14.2).
Total: **2.69 s** (median of 10 runs, range 2.66 s to 2.75 s).

Changes since the previous entry: faster decomposition of the particles into subdomains with dense per-chunk counters, and the subdomains are processed and stitched in a fixed order (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[21:16:28.026][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[21:16:28.026][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:16:28.026][INFO] Using single precision (f32) for surface reconstruction.
[21:16:28.026][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:16:28.050][INFO] Successfully read dataset with 13353401 particle positions.
[21:16:28.050][INFO] Vectorization enabled with support detected for NEON instructions.
[21:16:28.051][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:16:28.051][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[21:16:28.051][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[21:16:28.051][INFO] Number of subdomains: 642960 (94x45x152)
[21:16:28.051][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:16:28.051][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[21:16:28.051][INFO] Starting classification of particles into subdomains.
[21:16:28.088][INFO] Starting computation of global density vector.
[21:16:28.290][INFO] Largest subdomain has 29220 particles.
[21:16:28.290][INFO] Subdomains with 1461 or less particles will be considered sparse.
[21:16:28.290][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:16:29.410][INFO] Starting stitching of subdomain meshes to global mesh.
[21:16:29.459][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[21:16:29.464][INFO] Post-processing: Performing mesh cleanup
[21:16:30.317][INFO] Post-processing: Cleanup reduced number of vertices to 62.97% and number of triangles to 62.97% of original mesh.
[21:16:30.317][INFO] Post-processing: Initializing interpolator...
[21:16:30.317][INFO] Constructing global acceleration structure for SPH interpolation to 7733995 vertices...
[21:16:30.347][INFO] Post-processing: Computing smoothing weights...
[21:16:30.452][INFO] Post-processing: Smoothing mesh...
[21:16:30.513][INFO] Post-processing: Computing surface normals...
[21:16:30.513][INFO] Using area weighted triangle normals for surface normals
[21:16:30.549][INFO] Post-processing: Smoothing normals...
[21:16:30.588][INFO] Writing mesh with 7733995 vertices and 15462074 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:16:30.714][INFO] Successfully wrote mesh to file.
[21:16:30.714][INFO] Successfully finished processing all inputs.
[21:16:30.714][INFO] Timings:
[21:16:30.714][INFO] reconstruct subcommand: 100.00%, 2687.84ms avg, 1 call (total: 2.688s)
[21:16:30.714][INFO]   surface reconstruction: 100.00%, 2687.82ms avg, 1 call (total: 2.688s)
[21:16:30.714][INFO]     loading particle positions: 0.88%, 23.66ms avg, 1 call (total: 0.024s)
[21:16:30.714][INFO]     compute minimum enclosing aabb: 0.06%, 1.49ms avg, 1 call (total: 0.001s)
[21:16:30.714][INFO]     surface reconstruction subdomain-grid: 52.54%, 1412.10ms avg, 1 call (total: 1.412s)
[21:16:30.714][INFO]       decomposition: 2.61%, 36.91ms avg, 1 call (total: 0.037s)
[21:16:30.714][INFO]         classifying particles: 46.18%, 17.05ms avg, 1 call (total: 0.017s)
[21:16:30.714][INFO]         initializing flat subdomain data and index mapping: 2.43%, 0.90ms avg, 1 call (total: 0.001s)
[21:16:30.714][INFO]         copying particles to subdomains: 51.32%, 18.94ms avg, 1 call (total: 0.019s)
[21:16:30.714][INFO]       compute_global_density_vector: 14.25%, 201.22ms avg, 1 call (total: 0.201s)
[21:16:30.714][INFO]         subdomain density computation: ≈100.00%, 0.82ms avg, 3886 calls (total: 3.201s)
[21:16:30.714][INFO]           collect subdomain data: 1.01%, 0.01ms avg, 3886 calls (total: 0.032s)
[21:16:30.714][INFO]           initialize particle filter: 0.82%, 0.01ms avg, 3886 calls (total: 0.026s)
[21:16:30.714][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 77.17%, 0.64ms avg, 3886 calls (total: 2.470s)
[21:16:30.714][INFO]             sort particles into dense cell grid: 5.61%, 0.04ms avg, 3886 calls (total: 0.139s)
[21:16:30.714][INFO]             collect particle neighbors: 94.08%, 0.60ms avg, 3886 calls (total: 2.324s)
[21:16:30.714][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 17.22%, 0.14ms avg, 3886 calls (total: 0.551s)
[21:16:30.714][INFO]           update global density values: 3.62%, 0.03ms avg, 3886 calls (total: 0.116s)
[21:16:30.714][INFO]       reconstruction: 79.36%, 1120.67ms avg, 1 call (total: 1.121s)
[21:16:30.714][INFO]         subdomain reconstruction (sparse): ≈8.83%, 0.83ms avg, 2126 calls (total: 1.756s)
[21:16:30.714][INFO]           density grid loop (sparse): 48.92%, 0.40ms avg, 2126 calls (total: 0.859s)
[21:16:30.714][INFO]           mc triangulation loop: 49.73%, 0.41ms avg, 2126 calls (total: 0.873s)
[21:16:30.714][INFO]         subdomain reconstruction (dense): ≈91.17%, 10.30ms avg, 1760 calls (total: 18.125s)
[21:16:30.714][INFO]           density grid loop (neon): 90.90%, 9.36ms avg, 1760 calls (total: 16.475s)
[21:16:30.714][INFO]           mc triangulation loop: 8.77%, 0.90ms avg, 1760 calls (total: 1.590s)
[21:16:30.714][INFO]       stitching: 3.37%, 47.66ms avg, 1 call (total: 0.048s)
[21:16:30.714][INFO]         surface patch offset scan: 0.05%, 0.02ms avg, 1 call (total: 0.000s)
[21:16:30.714][INFO]         copy interior verts/tris: 40.99%, 19.54ms avg, 1 call (total: 0.020s)
[21:16:30.714][INFO]         deduplicate exterior verts: 36.47%, 17.38ms avg, 1 call (total: 0.017s)
[21:16:30.714][INFO]         copy exterior tris: 21.93%, 10.45ms avg, 1 call (total: 0.010s)
[21:16:30.714][INFO]     postprocessing: 41.82%, 1123.97ms avg, 1 call (total: 1.124s)
[21:16:30.714][INFO]       copy mesh for cleanup: 4.20%, 47.24ms avg, 1 call (total: 0.047s)
[21:16:30.714][INFO]       marching_cubes_cleanup: 71.76%, 806.52ms avg, 1 call (total: 0.807s)
[21:16:30.714][INFO]         determine nearest grid points: 0.97%, 7.86ms avg, 1 call (total: 0.008s)
[21:16:30.714][INFO]         mesh displacement: 99.02%, 798.65ms avg, 1 call (total: 0.799s)
[21:16:30.714][INFO]           construct_half_edge_mesh: 22.99%, 183.59ms avg, 1 call (total: 0.184s)
[21:16:30.714][INFO]             sort edges by vertex: 24.67%, 45.29ms avg, 1 call (total: 0.045s)
[21:16:30.714][INFO]             find opposite edges: 26.37%, 48.42ms avg, 1 call (total: 0.048s)
[21:16:30.714][INFO]             number half-edges: 19.54%, 35.87ms avg, 1 call (total: 0.036s)
[21:16:30.714][INFO]             create half-edges: 16.65%, 30.58ms avg, 1 call (total: 0.031s)
[21:16:30.714][INFO]             collect vertex connectivity: 12.76%, 23.43ms avg, 1 call (total: 0.023s)
[21:16:30.714][INFO]           mesh displacement iteration: 71.00%, 141.75ms avg, 4 calls (total: 0.567s)
[21:16:30.714][INFO]             find collapse candidates: 6.84%, 9.70ms avg, 4 calls (total: 0.039s)
[21:16:30.714][INFO]           into_parts: 5.91%, 47.17ms avg, 1 call (total: 0.047s)
[21:16:30.714][INFO]       initialize interpolator: 2.66%, 29.88ms avg, 1 call (total: 0.030s)
[21:16:30.714][INFO]         build sorted cell grid: 99.95%, 29.87ms avg, 1 call (total: 0.030s)
[21:16:30.714][INFO]       compute smoothing weights: 9.35%, 105.12ms avg, 1 call (total: 0.105s)
[21:16:30.714][INFO]         interpolate weighted neighbor counts: 97.33%, 102.31ms avg, 1 call (total: 0.102s)
[21:16:30.714][INFO]           interpolate_quantity_inplace: 100.00%, 102.31ms avg, 1 call (total: 0.102s)
[21:16:30.714][INFO]       mesh smoothing: 5.39%, 60.55ms avg, 1 call (total: 0.061s)
[21:16:30.714][INFO]         laplacian_smoothing: 99.90%, 60.48ms avg, 1 call (total: 0.060s)
[21:16:30.714][INFO]           laplacian_smoothing iter: 92.46%, 3.73ms avg, 15 calls (total: 0.056s)
[21:16:30.714][INFO]       compute normals: 6.63%, 74.57ms avg, 1 call (total: 0.075s)
[21:16:30.714][INFO]         mesh.par_vertex_normals: 48.80%, 36.39ms avg, 1 call (total: 0.036s)
[21:16:30.714][INFO]         par_laplacian_smoothing_normals_inplace: 46.77%, 34.87ms avg, 1 call (total: 0.035s)
[21:16:30.714][INFO]           smoothing iteration: 98.77%, 3.44ms avg, 10 calls (total: 0.034s)
[21:16:30.714][INFO]     write surface mesh to file: 4.71%, 126.53ms avg, 1 call (total: 0.127s)
[21:16:30.714][INFO]       write_vtk: 99.94%, 126.46ms avg, 1 call (total: 0.126s)
[21:16:30.714][INFO]         convert to vtk data set: 18.53%, 23.44ms avg, 1 call (total: 0.023s)
[21:16:30.714][INFO]         encode vtk file: 55.88%, 70.67ms avg, 1 call (total: 0.071s)
[21:16:30.714][INFO]         write file: 25.57%, 32.34ms avg, 1 call (total: 0.032s)
[21:16:30.714][INFO] Finished at 2026-12-04T21:16:30.714829+01:00.
```

</details>

## v0.15.0 development (faster SPH interpolator)

Measured on 2026-12-04 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up building and querying the SPH interpolator" (the binary still reports version 0.14.2).
Total: **2.71 s** (median of 10 runs, range 2.70 s to 2.79 s).

Changes since the previous entry: faster construction of the sorted cell grid of the SPH interpolator with buckets of cells and reuse of the neighbor cell ranges between interpolation points in the same cell (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[21:09:02.482][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[21:09:02.482][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:09:02.482][INFO] Using single precision (f32) for surface reconstruction.
[21:09:02.482][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:09:02.505][INFO] Successfully read dataset with 13353401 particle positions.
[21:09:02.505][INFO] Vectorization enabled with support detected for NEON instructions.
[21:09:02.506][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:09:02.506][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[21:09:02.506][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[21:09:02.506][INFO] Number of subdomains: 642960 (94x45x152)
[21:09:02.506][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:09:02.506][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[21:09:02.506][INFO] Starting classification of particles into subdomains.
[21:09:02.566][INFO] Starting computation of global density vector.
[21:09:02.767][INFO] Largest subdomain has 29220 particles.
[21:09:02.767][INFO] Subdomains with 1461 or less particles will be considered sparse.
[21:09:02.767][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:09:03.874][INFO] Starting stitching of subdomain meshes to global mesh.
[21:09:03.916][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[21:09:03.920][INFO] Post-processing: Performing mesh cleanup
[21:09:04.795][INFO] Post-processing: Cleanup reduced number of vertices to 62.97% and number of triangles to 62.97% of original mesh.
[21:09:04.795][INFO] Post-processing: Initializing interpolator...
[21:09:04.795][INFO] Constructing global acceleration structure for SPH interpolation to 7733995 vertices...
[21:09:04.824][INFO] Post-processing: Computing smoothing weights...
[21:09:04.931][INFO] Post-processing: Smoothing mesh...
[21:09:04.993][INFO] Post-processing: Computing surface normals...
[21:09:04.993][INFO] Using area weighted triangle normals for surface normals
[21:09:05.030][INFO] Post-processing: Smoothing normals...
[21:09:05.070][INFO] Writing mesh with 7733995 vertices and 15462074 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:09:05.196][INFO] Successfully wrote mesh to file.
[21:09:05.196][INFO] Successfully finished processing all inputs.
[21:09:05.196][INFO] Timings:
[21:09:05.196][INFO] reconstruct subcommand: 100.00%, 2713.95ms avg, 1 call (total: 2.714s)
[21:09:05.196][INFO]   surface reconstruction: 100.00%, 2713.93ms avg, 1 call (total: 2.714s)
[21:09:05.196][INFO]     loading particle positions: 0.85%, 23.06ms avg, 1 call (total: 0.023s)
[21:09:05.196][INFO]     compute minimum enclosing aabb: 0.05%, 1.47ms avg, 1 call (total: 0.001s)
[21:09:05.196][INFO]     surface reconstruction subdomain-grid: 52.09%, 1413.69ms avg, 1 call (total: 1.414s)
[21:09:05.196][INFO]       decomposition: 4.20%, 59.35ms avg, 1 call (total: 0.059s)
[21:09:05.196][INFO]         classifying particles: 31.33%, 18.59ms avg, 1 call (total: 0.019s)
[21:09:05.196][INFO]         merging TL per cell particle counters: 0.70%, 0.42ms avg, 1 call (total: 0.000s)
[21:09:05.196][INFO]         initializing flat subdomain data and index mapping: 0.21%, 0.13ms avg, 1 call (total: 0.000s)
[21:09:05.196][INFO]         copying particles to subdomains: 57.04%, 33.86ms avg, 1 call (total: 0.034s)
[21:09:05.196][INFO]         sort subdomain particles: 10.65%, 6.32ms avg, 1 call (total: 0.006s)
[21:09:05.196][INFO]       compute_global_density_vector: 14.23%, 201.21ms avg, 1 call (total: 0.201s)
[21:09:05.196][INFO]         subdomain density computation: ≈100.00%, 0.83ms avg, 3886 calls (total: 3.235s)
[21:09:05.196][INFO]           collect subdomain data: 1.00%, 0.01ms avg, 3886 calls (total: 0.032s)
[21:09:05.196][INFO]           initialize particle filter: 0.82%, 0.01ms avg, 3886 calls (total: 0.027s)
[21:09:05.196][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 77.03%, 0.64ms avg, 3886 calls (total: 2.492s)
[21:09:05.196][INFO]             sort particles into dense cell grid: 5.40%, 0.03ms avg, 3886 calls (total: 0.135s)
[21:09:05.196][INFO]             collect particle neighbors: 94.32%, 0.60ms avg, 3886 calls (total: 2.350s)
[21:09:05.196][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 17.33%, 0.14ms avg, 3886 calls (total: 0.561s)
[21:09:05.196][INFO]           update global density values: 3.68%, 0.03ms avg, 3886 calls (total: 0.119s)
[21:09:05.196][INFO]       reconstruction: 78.33%, 1107.37ms avg, 1 call (total: 1.107s)
[21:09:05.196][INFO]         subdomain reconstruction (dense): ≈91.11%, 10.22ms avg, 1760 calls (total: 17.993s)
[21:09:05.196][INFO]           density grid loop (neon): 90.70%, 9.27ms avg, 1760 calls (total: 16.319s)
[21:09:05.196][INFO]           mc triangulation loop: 8.96%, 0.92ms avg, 1760 calls (total: 1.612s)
[21:09:05.196][INFO]         subdomain reconstruction (sparse): ≈8.89%, 0.83ms avg, 2126 calls (total: 1.755s)
[21:09:05.196][INFO]           density grid loop (sparse): 48.81%, 0.40ms avg, 2126 calls (total: 0.857s)
[21:09:05.196][INFO]           mc triangulation loop: 49.94%, 0.41ms avg, 2126 calls (total: 0.876s)
[21:09:05.196][INFO]       stitching: 2.86%, 40.44ms avg, 1 call (total: 0.040s)
[21:09:05.196][INFO]         surface patch offset scan: 0.08%, 0.03ms avg, 1 call (total: 0.000s)
[21:09:05.196][INFO]         copy interior verts/tris: 36.43%, 14.73ms avg, 1 call (total: 0.015s)
[21:09:05.196][INFO]         deduplicate exterior verts: 38.80%, 15.69ms avg, 1 call (total: 0.016s)
[21:09:05.196][INFO]         copy exterior tris: 24.01%, 9.71ms avg, 1 call (total: 0.010s)
[21:09:05.196][INFO]     postprocessing: 42.38%, 1150.13ms avg, 1 call (total: 1.150s)
[21:09:05.196][INFO]       copy mesh for cleanup: 3.74%, 42.97ms avg, 1 call (total: 0.043s)
[21:09:05.196][INFO]       marching_cubes_cleanup: 72.33%, 831.92ms avg, 1 call (total: 0.832s)
[21:09:05.196][INFO]         determine nearest grid points: 0.95%, 7.94ms avg, 1 call (total: 0.008s)
[21:09:05.196][INFO]         mesh displacement: 99.05%, 823.98ms avg, 1 call (total: 0.824s)
[21:09:05.196][INFO]           construct_half_edge_mesh: 22.36%, 184.20ms avg, 1 call (total: 0.184s)
[21:09:05.196][INFO]             sort edges by vertex: 24.19%, 44.56ms avg, 1 call (total: 0.045s)
[21:09:05.196][INFO]             find opposite edges: 26.27%, 48.39ms avg, 1 call (total: 0.048s)
[21:09:05.196][INFO]             number half-edges: 19.40%, 35.73ms avg, 1 call (total: 0.036s)
[21:09:05.196][INFO]             create half-edges: 16.62%, 30.61ms avg, 1 call (total: 0.031s)
[21:09:05.196][INFO]             collect vertex connectivity: 13.52%, 24.90ms avg, 1 call (total: 0.025s)
[21:09:05.196][INFO]           mesh displacement iteration: 71.77%, 147.85ms avg, 4 calls (total: 0.591s)
[21:09:05.196][INFO]             find collapse candidates: 6.77%, 10.01ms avg, 4 calls (total: 0.040s)
[21:09:05.196][INFO]           into_parts: 5.76%, 47.50ms avg, 1 call (total: 0.047s)
[21:09:05.196][INFO]       initialize interpolator: 2.52%, 29.03ms avg, 1 call (total: 0.029s)
[21:09:05.196][INFO]         build sorted cell grid: 99.95%, 29.02ms avg, 1 call (total: 0.029s)
[21:09:05.196][INFO]       compute smoothing weights: 9.30%, 106.95ms avg, 1 call (total: 0.107s)
[21:09:05.196][INFO]         interpolate weighted neighbor counts: 97.34%, 104.11ms avg, 1 call (total: 0.104s)
[21:09:05.196][INFO]           interpolate_quantity_inplace: 100.00%, 104.11ms avg, 1 call (total: 0.104s)
[21:09:05.196][INFO]       mesh smoothing: 5.42%, 62.30ms avg, 1 call (total: 0.062s)
[21:09:05.196][INFO]         laplacian_smoothing: 99.91%, 62.24ms avg, 1 call (total: 0.062s)
[21:09:05.196][INFO]           laplacian_smoothing iter: 93.00%, 3.86ms avg, 15 calls (total: 0.058s)
[21:09:05.196][INFO]       compute normals: 6.68%, 76.85ms avg, 1 call (total: 0.077s)
[21:09:05.196][INFO]         mesh.par_vertex_normals: 47.20%, 36.27ms avg, 1 call (total: 0.036s)
[21:09:05.196][INFO]         par_laplacian_smoothing_normals_inplace: 47.01%, 36.12ms avg, 1 call (total: 0.036s)
[21:09:05.196][INFO]           smoothing iteration: 98.83%, 3.57ms avg, 10 calls (total: 0.036s)
[21:09:05.196][INFO]     write surface mesh to file: 4.62%, 125.49ms avg, 1 call (total: 0.125s)
[21:09:05.196][INFO]       write_vtk: 99.94%, 125.42ms avg, 1 call (total: 0.125s)
[21:09:05.196][INFO]         convert to vtk data set: 19.43%, 24.38ms avg, 1 call (total: 0.024s)
[21:09:05.196][INFO]         encode vtk file: 54.57%, 68.44ms avg, 1 call (total: 0.068s)
[21:09:05.196][INFO]         write file: 25.98%, 32.59ms avg, 1 call (total: 0.033s)
[21:09:05.196][INFO] Finished at 2026-12-04T21:09:05.196571+01:00.
```

</details>

## v0.15.0 development (flat vertex connectivity)

Measured on 2026-12-04 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Store the vertex connectivity in flat arrays" (the binary still reports version 0.14.2).
Total: **2.80 s** (median of 10 runs, range 2.76 s to 2.87 s).

Changes since the previous entry: flat storage of the vertex connectivity in the half-edge mesh and of the vertex-vertex connectivity used for smoothing (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[21:09:06.919][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[21:09:06.920][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:09:06.920][INFO] Using single precision (f32) for surface reconstruction.
[21:09:06.920][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:09:06.944][INFO] Successfully read dataset with 13353401 particle positions.
[21:09:06.944][INFO] Vectorization enabled with support detected for NEON instructions.
[21:09:06.946][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:09:06.946][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[21:09:06.946][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[21:09:06.946][INFO] Number of subdomains: 642960 (94x45x152)
[21:09:06.946][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:09:06.946][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[21:09:06.946][INFO] Starting classification of particles into subdomains.
[21:09:07.007][INFO] Starting computation of global density vector.
[21:09:07.208][INFO] Largest subdomain has 29220 particles.
[21:09:07.209][INFO] Subdomains with 1461 or less particles will be considered sparse.
[21:09:07.209][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:09:08.318][INFO] Starting stitching of subdomain meshes to global mesh.
[21:09:08.362][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[21:09:08.366][INFO] Post-processing: Performing mesh cleanup
[21:09:09.247][INFO] Post-processing: Cleanup reduced number of vertices to 62.97% and number of triangles to 62.97% of original mesh.
[21:09:09.247][INFO] Post-processing: Initializing interpolator...
[21:09:09.247][INFO] Constructing global acceleration structure for SPH interpolation to 7733995 vertices...
[21:09:09.296][INFO] Post-processing: Computing smoothing weights...
[21:09:09.444][INFO] Post-processing: Smoothing mesh...
[21:09:09.506][INFO] Post-processing: Computing surface normals...
[21:09:09.506][INFO] Using area weighted triangle normals for surface normals
[21:09:09.543][INFO] Post-processing: Smoothing normals...
[21:09:09.583][INFO] Writing mesh with 7733995 vertices and 15462074 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:09:09.708][INFO] Successfully wrote mesh to file.
[21:09:09.708][INFO] Successfully finished processing all inputs.
[21:09:09.708][INFO] Timings:
[21:09:09.708][INFO] reconstruct subcommand: 100.00%, 2788.56ms avg, 1 call (total: 2.789s)
[21:09:09.708][INFO]   surface reconstruction: 100.00%, 2788.53ms avg, 1 call (total: 2.789s)
[21:09:09.708][INFO]     loading particle positions: 0.88%, 24.65ms avg, 1 call (total: 0.025s)
[21:09:09.708][INFO]     compute minimum enclosing aabb: 0.05%, 1.29ms avg, 1 call (total: 0.001s)
[21:09:09.708][INFO]     surface reconstruction subdomain-grid: 50.95%, 1420.62ms avg, 1 call (total: 1.421s)
[21:09:09.708][INFO]       decomposition: 4.32%, 61.43ms avg, 1 call (total: 0.061s)
[21:09:09.708][INFO]         classifying particles: 30.23%, 18.57ms avg, 1 call (total: 0.019s)
[21:09:09.708][INFO]         merging TL per cell particle counters: 0.67%, 0.41ms avg, 1 call (total: 0.000s)
[21:09:09.708][INFO]         initializing flat subdomain data and index mapping: 0.20%, 0.12ms avg, 1 call (total: 0.000s)
[21:09:09.708][INFO]         copying particles to subdomains: 58.32%, 35.83ms avg, 1 call (total: 0.036s)
[21:09:09.708][INFO]         sort subdomain particles: 10.52%, 6.46ms avg, 1 call (total: 0.006s)
[21:09:09.708][INFO]       compute_global_density_vector: 14.18%, 201.42ms avg, 1 call (total: 0.201s)
[21:09:09.708][INFO]         subdomain density computation: ≈100.00%, 0.83ms avg, 3886 calls (total: 3.241s)
[21:09:09.708][INFO]           collect subdomain data: 1.00%, 0.01ms avg, 3886 calls (total: 0.032s)
[21:09:09.708][INFO]           initialize particle filter: 0.82%, 0.01ms avg, 3886 calls (total: 0.027s)
[21:09:09.708][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 77.08%, 0.64ms avg, 3886 calls (total: 2.498s)
[21:09:09.708][INFO]             sort particles into dense cell grid: 5.52%, 0.04ms avg, 3886 calls (total: 0.138s)
[21:09:09.708][INFO]             collect particle neighbors: 94.21%, 0.61ms avg, 3886 calls (total: 2.353s)
[21:09:09.708][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 17.36%, 0.14ms avg, 3886 calls (total: 0.563s)
[21:09:09.708][INFO]           update global density values: 3.60%, 0.03ms avg, 3886 calls (total: 0.117s)
[21:09:09.708][INFO]       reconstruction: 78.09%, 1109.32ms avg, 1 call (total: 1.109s)
[21:09:09.708][INFO]         subdomain reconstruction (dense): ≈90.97%, 10.24ms avg, 1760 calls (total: 18.014s)
[21:09:09.708][INFO]           density grid loop (neon): 90.87%, 9.30ms avg, 1760 calls (total: 16.369s)
[21:09:09.708][INFO]           mc triangulation loop: 8.79%, 0.90ms avg, 1760 calls (total: 1.583s)
[21:09:09.708][INFO]         subdomain reconstruction (sparse): ≈9.03%, 0.84ms avg, 2126 calls (total: 1.787s)
[21:09:09.708][INFO]           density grid loop (sparse): 48.41%, 0.41ms avg, 2126 calls (total: 0.865s)
[21:09:09.708][INFO]           mc triangulation loop: 50.35%, 0.42ms avg, 2126 calls (total: 0.900s)
[21:09:09.708][INFO]       stitching: 3.04%, 43.23ms avg, 1 call (total: 0.043s)
[21:09:09.708][INFO]         surface patch offset scan: 0.08%, 0.04ms avg, 1 call (total: 0.000s)
[21:09:09.708][INFO]         copy interior verts/tris: 41.36%, 17.88ms avg, 1 call (total: 0.018s)
[21:09:09.708][INFO]         deduplicate exterior verts: 36.23%, 15.66ms avg, 1 call (total: 0.016s)
[21:09:09.708][INFO]         copy exterior tris: 21.73%, 9.39ms avg, 1 call (total: 0.009s)
[21:09:09.708][INFO]     postprocessing: 43.65%, 1217.18ms avg, 1 call (total: 1.217s)
[21:09:09.708][INFO]       copy mesh for cleanup: 3.59%, 43.73ms avg, 1 call (total: 0.044s)
[21:09:09.708][INFO]       marching_cubes_cleanup: 68.73%, 836.62ms avg, 1 call (total: 0.837s)
[21:09:09.708][INFO]         determine nearest grid points: 0.94%, 7.90ms avg, 1 call (total: 0.008s)
[21:09:09.708][INFO]         mesh displacement: 99.06%, 828.72ms avg, 1 call (total: 0.829s)
[21:09:09.708][INFO]           construct_half_edge_mesh: 22.39%, 185.53ms avg, 1 call (total: 0.186s)
[21:09:09.708][INFO]             sort edges by vertex: 24.19%, 44.88ms avg, 1 call (total: 0.045s)
[21:09:09.708][INFO]             find opposite edges: 26.55%, 49.26ms avg, 1 call (total: 0.049s)
[21:09:09.708][INFO]             number half-edges: 22.09%, 40.98ms avg, 1 call (total: 0.041s)
[21:09:09.708][INFO]             create half-edges: 14.25%, 26.44ms avg, 1 call (total: 0.026s)
[21:09:09.708][INFO]             collect vertex connectivity: 12.92%, 23.97ms avg, 1 call (total: 0.024s)
[21:09:09.708][INFO]           mesh displacement iteration: 71.83%, 148.83ms avg, 4 calls (total: 0.595s)
[21:09:09.708][INFO]             find collapse candidates: 6.82%, 10.15ms avg, 4 calls (total: 0.041s)
[21:09:09.708][INFO]           into_parts: 5.67%, 46.97ms avg, 1 call (total: 0.047s)
[21:09:09.708][INFO]       initialize interpolator: 4.02%, 48.98ms avg, 1 call (total: 0.049s)
[21:09:09.708][INFO]         build sorted cell grid: 99.97%, 48.96ms avg, 1 call (total: 0.049s)
[21:09:09.708][INFO]       compute smoothing weights: 12.17%, 148.11ms avg, 1 call (total: 0.148s)
[21:09:09.708][INFO]         interpolate weighted neighbor counts: 98.11%, 145.31ms avg, 1 call (total: 0.145s)
[21:09:09.708][INFO]           interpolate_quantity_inplace: 100.00%, 145.31ms avg, 1 call (total: 0.145s)
[21:09:09.708][INFO]       mesh smoothing: 5.11%, 62.24ms avg, 1 call (total: 0.062s)
[21:09:09.708][INFO]         laplacian_smoothing: 99.91%, 62.18ms avg, 1 call (total: 0.062s)
[21:09:09.708][INFO]           laplacian_smoothing iter: 95.36%, 3.95ms avg, 15 calls (total: 0.059s)
[21:09:09.708][INFO]       compute normals: 6.36%, 77.38ms avg, 1 call (total: 0.077s)
[21:09:09.708][INFO]         mesh.par_vertex_normals: 48.19%, 37.29ms avg, 1 call (total: 0.037s)
[21:09:09.708][INFO]         par_laplacian_smoothing_normals_inplace: 46.44%, 35.94ms avg, 1 call (total: 0.036s)
[21:09:09.708][INFO]           smoothing iteration: 98.84%, 3.55ms avg, 10 calls (total: 0.036s)
[21:09:09.708][INFO]     write surface mesh to file: 4.47%, 124.72ms avg, 1 call (total: 0.125s)
[21:09:09.708][INFO]       write_vtk: 99.95%, 124.66ms avg, 1 call (total: 0.125s)
[21:09:09.708][INFO]         convert to vtk data set: 19.48%, 24.28ms avg, 1 call (total: 0.024s)
[21:09:09.708][INFO]         encode vtk file: 54.35%, 67.76ms avg, 1 call (total: 0.068s)
[21:09:09.708][INFO]         write file: 26.15%, 32.60ms avg, 1 call (total: 0.033s)
[21:09:09.708][INFO] Finished at 2026-12-04T21:09:09.708930+01:00.
```

</details>

## v0.15.0 development (faster particle density computation)

Measured on 2026-12-04 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up the particle density computation with a NEON neighbor search" (the binary still reports version 0.14.2).
Total: **3.05 s** (median of 10 runs, range 2.99 s to 3.13 s).

Changes since the previous entry: consistent level-set values at the boundaries between dense and sparse subdomains (no measurable performance impact) and a faster neighborhood search for the particle densities that stores the squared distances of the neighbors and tests four candidates at once with NEON (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[21:24:11.824][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[21:24:11.824][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:24:11.824][INFO] Using single precision (f32) for surface reconstruction.
[21:24:11.824][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:24:11.847][INFO] Successfully read dataset with 13353401 particle positions.
[21:24:11.847][INFO] Vectorization enabled with support detected for NEON instructions.
[21:24:11.848][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:24:11.848][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[21:24:11.848][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[21:24:11.848][INFO] Number of subdomains: 642960 (94x45x152)
[21:24:11.848][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:24:11.848][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[21:24:11.848][INFO] Starting classification of particles into subdomains.
[21:24:11.908][INFO] Starting computation of global density vector.
[21:24:12.109][INFO] Largest subdomain has 29220 particles.
[21:24:12.109][INFO] Subdomains with 1461 or less particles will be considered sparse.
[21:24:12.109][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:24:13.217][INFO] Starting stitching of subdomain meshes to global mesh.
[21:24:13.263][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[21:24:13.267][INFO] Post-processing: Performing mesh cleanup
[21:24:14.216][INFO] Post-processing: Cleanup reduced number of vertices to 62.97% and number of triangles to 62.97% of original mesh.
[21:24:14.216][INFO] Post-processing: Initializing interpolator...
[21:24:14.216][INFO] Constructing global acceleration structure for SPH interpolation to 7733995 vertices...
[21:24:14.265][INFO] Post-processing: Computing smoothing weights...
[21:24:14.414][INFO] Post-processing: Smoothing mesh...
[21:24:14.540][INFO] Post-processing: Computing surface normals...
[21:24:14.540][INFO] Using area weighted triangle normals for surface normals
[21:24:14.576][INFO] Post-processing: Smoothing normals...
[21:24:14.727][INFO] Writing mesh with 7733995 vertices and 15462074 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:24:14.862][INFO] Successfully wrote mesh to file.
[21:24:14.862][INFO] Successfully finished processing all inputs.
[21:24:14.862][INFO] Timings:
[21:24:14.863][INFO] reconstruct subcommand: 100.00%, 3038.38ms avg, 1 call (total: 3.038s)
[21:24:14.863][INFO]   surface reconstruction: 100.00%, 3038.35ms avg, 1 call (total: 3.038s)
[21:24:14.863][INFO]     loading particle positions: 0.76%, 23.10ms avg, 1 call (total: 0.023s)
[21:24:14.863][INFO]     compute minimum enclosing aabb: 0.04%, 1.25ms avg, 1 call (total: 0.001s)
[21:24:14.863][INFO]     surface reconstruction subdomain-grid: 46.71%, 1419.13ms avg, 1 call (total: 1.419s)
[21:24:14.863][INFO]       decomposition: 4.17%, 59.25ms avg, 1 call (total: 0.059s)
[21:24:14.863][INFO]         classifying particles: 31.17%, 18.47ms avg, 1 call (total: 0.018s)
[21:24:14.863][INFO]         merging TL per cell particle counters: 0.66%, 0.39ms avg, 1 call (total: 0.000s)
[21:24:14.863][INFO]         initializing flat subdomain data and index mapping: 0.20%, 0.12ms avg, 1 call (total: 0.000s)
[21:24:14.863][INFO]         copying particles to subdomains: 57.18%, 33.88ms avg, 1 call (total: 0.034s)
[21:24:14.863][INFO]         sort subdomain particles: 10.73%, 6.35ms avg, 1 call (total: 0.006s)
[21:24:14.863][INFO]       compute_global_density_vector: 14.22%, 201.86ms avg, 1 call (total: 0.202s)
[21:24:14.863][INFO]         subdomain density computation: ≈100.00%, 0.84ms avg, 3886 calls (total: 3.250s)
[21:24:14.863][INFO]           collect subdomain data: 1.02%, 0.01ms avg, 3886 calls (total: 0.033s)
[21:24:14.863][INFO]           initialize particle filter: 0.83%, 0.01ms avg, 3886 calls (total: 0.027s)
[21:24:14.863][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 76.71%, 0.64ms avg, 3886 calls (total: 2.493s)
[21:24:14.863][INFO]             sort particles into dense cell grid: 5.38%, 0.03ms avg, 3886 calls (total: 0.134s)
[21:24:14.863][INFO]             collect particle neighbors: 94.31%, 0.61ms avg, 3886 calls (total: 2.351s)
[21:24:14.863][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 17.37%, 0.15ms avg, 3886 calls (total: 0.565s)
[21:24:14.863][INFO]           update global density values: 3.93%, 0.03ms avg, 3886 calls (total: 0.128s)
[21:24:14.863][INFO]       reconstruction: 78.05%, 1107.58ms avg, 1 call (total: 1.108s)
[21:24:14.863][INFO]         subdomain reconstruction (dense): ≈91.00%, 10.21ms avg, 1760 calls (total: 17.971s)
[21:24:14.863][INFO]           density grid loop (neon): 90.85%, 9.28ms avg, 1760 calls (total: 16.326s)
[21:24:14.863][INFO]           mc triangulation loop: 8.81%, 0.90ms avg, 1760 calls (total: 1.583s)
[21:24:14.863][INFO]         subdomain reconstruction (sparse): ≈9.00%, 0.84ms avg, 2126 calls (total: 1.776s)
[21:24:14.863][INFO]           density grid loop (sparse): 48.80%, 0.41ms avg, 2126 calls (total: 0.867s)
[21:24:14.863][INFO]           mc triangulation loop: 49.43%, 0.41ms avg, 2126 calls (total: 0.878s)
[21:24:14.863][INFO]       stitching: 3.18%, 45.16ms avg, 1 call (total: 0.045s)
[21:24:14.863][INFO]         surface patch offset scan: 0.08%, 0.04ms avg, 1 call (total: 0.000s)
[21:24:14.863][INFO]         copy interior verts/tris: 43.58%, 19.68ms avg, 1 call (total: 0.020s)
[21:24:14.863][INFO]         deduplicate exterior verts: 34.47%, 15.57ms avg, 1 call (total: 0.016s)
[21:24:14.863][INFO]         copy exterior tris: 21.35%, 9.64ms avg, 1 call (total: 0.010s)
[21:24:14.863][INFO]     postprocessing: 48.04%, 1459.70ms avg, 1 call (total: 1.460s)
[21:24:14.863][INFO]       copy mesh for cleanup: 2.94%, 42.88ms avg, 1 call (total: 0.043s)
[21:24:14.863][INFO]       marching_cubes_cleanup: 62.05%, 905.72ms avg, 1 call (total: 0.906s)
[21:24:14.863][INFO]         determine nearest grid points: 0.87%, 7.87ms avg, 1 call (total: 0.008s)
[21:24:14.863][INFO]         mesh displacement: 99.13%, 897.85ms avg, 1 call (total: 0.898s)
[21:24:14.863][INFO]           construct_half_edge_mesh: 20.95%, 188.13ms avg, 1 call (total: 0.188s)
[21:24:14.863][INFO]             sort edges by vertex: 24.15%, 45.43ms avg, 1 call (total: 0.045s)
[21:24:14.863][INFO]             find opposite edges: 26.31%, 49.50ms avg, 1 call (total: 0.049s)
[21:24:14.863][INFO]             number half-edges: 18.21%, 34.25ms avg, 1 call (total: 0.034s)
[21:24:14.863][INFO]             create half-edges: 14.07%, 26.48ms avg, 1 call (total: 0.026s)
[21:24:14.863][INFO]             collect vertex connectivity: 17.25%, 32.46ms avg, 1 call (total: 0.032s)
[21:24:14.863][INFO]           mesh displacement iteration: 71.01%, 159.39ms avg, 4 calls (total: 0.638s)
[21:24:14.863][INFO]             find collapse candidates: 8.76%, 13.96ms avg, 4 calls (total: 0.056s)
[21:24:14.863][INFO]           into_parts: 7.94%, 71.26ms avg, 1 call (total: 0.071s)
[21:24:14.863][INFO]       initialize interpolator: 3.37%, 49.17ms avg, 1 call (total: 0.049s)
[21:24:14.863][INFO]         build sorted cell grid: 99.97%, 49.15ms avg, 1 call (total: 0.049s)
[21:24:14.863][INFO]       compute smoothing weights: 10.17%, 148.38ms avg, 1 call (total: 0.148s)
[21:24:14.863][INFO]         interpolate weighted neighbor counts: 98.05%, 145.48ms avg, 1 call (total: 0.145s)
[21:24:14.863][INFO]           interpolate_quantity_inplace: 100.00%, 145.48ms avg, 1 call (total: 0.145s)
[21:24:14.863][INFO]       mesh smoothing: 8.64%, 126.17ms avg, 1 call (total: 0.126s)
[21:24:14.863][INFO]         laplacian_smoothing: 99.97%, 126.13ms avg, 1 call (total: 0.126s)
[21:24:14.863][INFO]           laplacian_smoothing iter: 96.41%, 8.11ms avg, 15 calls (total: 0.122s)
[21:24:14.863][INFO]       compute normals: 8.07%, 117.77ms avg, 1 call (total: 0.118s)
[21:24:14.863][INFO]         mesh.par_vertex_normals: 30.40%, 35.80ms avg, 1 call (total: 0.036s)
[21:24:14.863][INFO]         par_laplacian_smoothing_normals_inplace: 67.15%, 79.08ms avg, 1 call (total: 0.079s)
[21:24:14.863][INFO]           smoothing iteration: 99.48%, 7.87ms avg, 10 calls (total: 0.079s)
[21:24:14.863][INFO]       free vertex connectivity: 4.76%, 69.51ms avg, 1 call (total: 0.070s)
[21:24:14.863][INFO]     write surface mesh to file: 4.45%, 135.10ms avg, 1 call (total: 0.135s)
[21:24:14.863][INFO]       write_vtk: 99.94%, 135.02ms avg, 1 call (total: 0.135s)
[21:24:14.863][INFO]         convert to vtk data set: 17.82%, 24.06ms avg, 1 call (total: 0.024s)
[21:24:14.863][INFO]         encode vtk file: 49.96%, 67.45ms avg, 1 call (total: 0.067s)
[21:24:14.863][INFO]         write file: 32.20%, 43.48ms avg, 1 call (total: 0.043s)
[21:24:14.863][INFO] Finished at 2026-12-04T21:24:14.863581+01:00.
```

</details>

## v0.15.0 development (faster level-set evaluation and marching cubes)

Measured on 2026-12-04 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up level-set evaluation and marching cubes of dense subdomains" (the binary still reports version 0.14.2).
Total: **3.21 s** (median of 10 runs, range 3.12 s to 3.29 s).

Changes since the previous entry: masked vector update instead of a scalar remainder loop in the NEON level-set evaluation and skipping of cells without surface in the marching cubes triangulation of dense subdomains (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[21:09:21.311][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[21:09:21.311][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:09:21.311][INFO] Using single precision (f32) for surface reconstruction.
[21:09:21.311][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:09:21.335][INFO] Successfully read dataset with 13353401 particle positions.
[21:09:21.335][INFO] Vectorization enabled with support detected for NEON instructions.
[21:09:21.336][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:09:21.336][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[21:09:21.336][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[21:09:21.336][INFO] Number of subdomains: 642960 (94x45x152)
[21:09:21.336][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:09:21.336][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[21:09:21.336][INFO] Starting classification of particles into subdomains.
[21:09:21.395][INFO] Starting computation of global density vector.
[21:09:21.719][INFO] Largest subdomain has 29220 particles.
[21:09:21.719][INFO] Subdomains with 1461 or less particles will be considered sparse.
[21:09:21.719][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:09:22.837][INFO] Starting stitching of subdomain meshes to global mesh.
[21:09:22.885][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[21:09:22.889][INFO] Post-processing: Performing mesh cleanup
[21:09:23.854][INFO] Post-processing: Cleanup reduced number of vertices to 62.97% and number of triangles to 62.97% of original mesh.
[21:09:23.854][INFO] Post-processing: Initializing interpolator...
[21:09:23.854][INFO] Constructing global acceleration structure for SPH interpolation to 7733996 vertices...
[21:09:23.905][INFO] Post-processing: Computing smoothing weights...
[21:09:24.058][INFO] Post-processing: Smoothing mesh...
[21:09:24.184][INFO] Post-processing: Computing surface normals...
[21:09:24.184][INFO] Using area weighted triangle normals for surface normals
[21:09:24.220][INFO] Post-processing: Smoothing normals...
[21:09:24.375][INFO] Writing mesh with 7733996 vertices and 15462076 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:09:24.509][INFO] Successfully wrote mesh to file.
[21:09:24.509][INFO] Successfully finished processing all inputs.
[21:09:24.509][INFO] Timings:
[21:09:24.509][INFO] reconstruct subcommand: 100.00%, 3197.45ms avg, 1 call (total: 3.197s)
[21:09:24.509][INFO]   surface reconstruction: 100.00%, 3197.42ms avg, 1 call (total: 3.197s)
[21:09:24.509][INFO]     loading particle positions: 0.72%, 23.12ms avg, 1 call (total: 0.023s)
[21:09:24.509][INFO]     compute minimum enclosing aabb: 0.04%, 1.27ms avg, 1 call (total: 0.001s)
[21:09:24.509][INFO]     surface reconstruction subdomain-grid: 48.58%, 1553.19ms avg, 1 call (total: 1.553s)
[21:09:24.509][INFO]       decomposition: 3.78%, 58.68ms avg, 1 call (total: 0.059s)
[21:09:24.509][INFO]         classifying particles: 31.31%, 18.37ms avg, 1 call (total: 0.018s)
[21:09:24.509][INFO]         merging TL per cell particle counters: 0.66%, 0.39ms avg, 1 call (total: 0.000s)
[21:09:24.509][INFO]         initializing flat subdomain data and index mapping: 0.18%, 0.11ms avg, 1 call (total: 0.000s)
[21:09:24.509][INFO]         copying particles to subdomains: 57.26%, 33.60ms avg, 1 call (total: 0.034s)
[21:09:24.509][INFO]         sort subdomain particles: 10.52%, 6.18ms avg, 1 call (total: 0.006s)
[21:09:24.509][INFO]       compute_global_density_vector: 20.89%, 324.53ms avg, 1 call (total: 0.325s)
[21:09:24.509][INFO]         subdomain density computation: ≈100.00%, 1.39ms avg, 3886 calls (total: 5.417s)
[21:09:24.509][INFO]           collect subdomain data: 0.59%, 0.01ms avg, 3886 calls (total: 0.032s)
[21:09:24.509][INFO]           initialize particle filter: 0.49%, 0.01ms avg, 3886 calls (total: 0.027s)
[21:09:24.509][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 65.25%, 0.91ms avg, 3886 calls (total: 3.535s)
[21:09:24.509][INFO]             sort particles into dense cell grid: 3.53%, 0.03ms avg, 3886 calls (total: 0.125s)
[21:09:24.509][INFO]             collect particle neighbors: 96.30%, 0.88ms avg, 3886 calls (total: 3.404s)
[21:09:24.509][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 31.65%, 0.44ms avg, 3886 calls (total: 1.715s)
[21:09:24.509][INFO]           update global density values: 1.94%, 0.03ms avg, 3886 calls (total: 0.105s)
[21:09:24.509][INFO]       reconstruction: 72.00%, 1118.29ms avg, 1 call (total: 1.118s)
[21:09:24.509][INFO]         subdomain reconstruction (dense): ≈90.71%, 10.26ms avg, 1760 calls (total: 18.057s)
[21:09:24.509][INFO]           density grid loop (neon): 90.90%, 9.33ms avg, 1760 calls (total: 16.414s)
[21:09:24.509][INFO]           mc triangulation loop: 8.76%, 0.90ms avg, 1760 calls (total: 1.582s)
[21:09:24.509][INFO]         subdomain reconstruction (sparse): ≈9.29%, 0.87ms avg, 2126 calls (total: 1.850s)
[21:09:24.509][INFO]           density grid loop (sparse): 50.28%, 0.44ms avg, 2126 calls (total: 0.930s)
[21:09:24.509][INFO]           mc triangulation loop: 47.93%, 0.42ms avg, 2126 calls (total: 0.887s)
[21:09:24.509][INFO]       stitching: 2.99%, 46.42ms avg, 1 call (total: 0.046s)
[21:09:24.509][INFO]         surface patch offset scan: 0.07%, 0.03ms avg, 1 call (total: 0.000s)
[21:09:24.509][INFO]         copy interior verts/tris: 42.31%, 19.64ms avg, 1 call (total: 0.020s)
[21:09:24.509][INFO]         deduplicate exterior verts: 33.30%, 15.46ms avg, 1 call (total: 0.015s)
[21:09:24.509][INFO]         copy exterior tris: 23.74%, 11.02ms avg, 1 call (total: 0.011s)
[21:09:24.509][INFO]     postprocessing: 46.48%, 1486.14ms avg, 1 call (total: 1.486s)
[21:09:24.509][INFO]       copy mesh for cleanup: 2.94%, 43.66ms avg, 1 call (total: 0.044s)
[21:09:24.509][INFO]       marching_cubes_cleanup: 61.99%, 921.22ms avg, 1 call (total: 0.921s)
[21:09:24.509][INFO]         determine nearest grid points: 0.84%, 7.75ms avg, 1 call (total: 0.008s)
[21:09:24.509][INFO]         mesh displacement: 99.16%, 913.47ms avg, 1 call (total: 0.913s)
[21:09:24.509][INFO]           construct_half_edge_mesh: 21.33%, 194.85ms avg, 1 call (total: 0.195s)
[21:09:24.509][INFO]             sort edges by vertex: 25.85%, 50.37ms avg, 1 call (total: 0.050s)
[21:09:24.509][INFO]             find opposite edges: 24.88%, 48.48ms avg, 1 call (total: 0.048s)
[21:09:24.509][INFO]             number half-edges: 19.62%, 38.24ms avg, 1 call (total: 0.038s)
[21:09:24.509][INFO]             create half-edges: 14.39%, 28.05ms avg, 1 call (total: 0.028s)
[21:09:24.509][INFO]             collect vertex connectivity: 15.24%, 29.70ms avg, 1 call (total: 0.030s)
[21:09:24.509][INFO]           mesh displacement iteration: 70.65%, 161.34ms avg, 4 calls (total: 0.645s)
[21:09:24.509][INFO]             find collapse candidates: 8.96%, 14.46ms avg, 4 calls (total: 0.058s)
[21:09:24.509][INFO]           into_parts: 7.93%, 72.40ms avg, 1 call (total: 0.072s)
[21:09:24.509][INFO]       initialize interpolator: 3.44%, 51.16ms avg, 1 call (total: 0.051s)
[21:09:24.509][INFO]         build sorted cell grid: 99.97%, 51.14ms avg, 1 call (total: 0.051s)
[21:09:24.510][INFO]       compute smoothing weights: 10.31%, 153.18ms avg, 1 call (total: 0.153s)
[21:09:24.510][INFO]         interpolate weighted neighbor counts: 98.45%, 150.81ms avg, 1 call (total: 0.151s)
[21:09:24.510][INFO]           interpolate_quantity_inplace: 100.00%, 150.81ms avg, 1 call (total: 0.151s)
[21:09:24.510][INFO]       mesh smoothing: 8.44%, 125.40ms avg, 1 call (total: 0.125s)
[21:09:24.510][INFO]         laplacian_smoothing: 99.96%, 125.34ms avg, 1 call (total: 0.125s)
[21:09:24.510][INFO]           laplacian_smoothing iter: 97.72%, 8.17ms avg, 15 calls (total: 0.122s)
[21:09:24.510][INFO]       compute normals: 8.03%, 119.40ms avg, 1 call (total: 0.119s)
[21:09:24.510][INFO]         mesh.par_vertex_normals: 29.85%, 35.64ms avg, 1 call (total: 0.036s)
[21:09:24.510][INFO]         par_laplacian_smoothing_normals_inplace: 66.74%, 79.69ms avg, 1 call (total: 0.080s)
[21:09:24.510][INFO]           smoothing iteration: 99.46%, 7.93ms avg, 10 calls (total: 0.079s)
[21:09:24.510][INFO]       free vertex connectivity: 4.84%, 71.98ms avg, 1 call (total: 0.072s)
[21:09:24.510][INFO]     write surface mesh to file: 4.18%, 133.63ms avg, 1 call (total: 0.134s)
[21:09:24.510][INFO]       write_vtk: 99.82%, 133.39ms avg, 1 call (total: 0.133s)
[21:09:24.510][INFO]         convert to vtk data set: 17.41%, 23.23ms avg, 1 call (total: 0.023s)
[21:09:24.510][INFO]         encode vtk file: 50.28%, 67.07ms avg, 1 call (total: 0.067s)
[21:09:24.510][INFO]         write file: 32.28%, 43.06ms avg, 1 call (total: 0.043s)
[21:09:24.510][INFO] Finished at 2026-12-04T21:09:24.510051+01:00.
```

</details>

## v0.15.0 development (faster SPH interpolation)

Measured on 2026-12-04 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up SPH interpolation and freeing of the vertex connectivity" (the binary still reports version 0.14.2).
Total: **3.56 s** (median of 10 runs, range 3.47 s to 3.67 s).

Changes since the previous entry: faster SPH interpolation (column index for the sorted cell grid, branch-free collection of neighbors, faster construction) and parallel freeing of the vertex connectivity after post-processing (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[21:09:26.346][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[21:09:26.346][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:09:26.346][INFO] Using single precision (f32) for surface reconstruction.
[21:09:26.346][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:09:26.371][INFO] Successfully read dataset with 13353401 particle positions.
[21:09:26.371][INFO] Vectorization enabled with support detected for NEON instructions.
[21:09:26.372][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:09:26.372][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[21:09:26.372][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[21:09:26.372][INFO] Number of subdomains: 642960 (94x45x152)
[21:09:26.372][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:09:26.372][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[21:09:26.372][INFO] Starting classification of particles into subdomains.
[21:09:26.429][INFO] Starting computation of global density vector.
[21:09:26.752][INFO] Largest subdomain has 29220 particles.
[21:09:26.752][INFO] Subdomains with 1461 or less particles will be considered sparse.
[21:09:26.752][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:09:28.229][INFO] Starting stitching of subdomain meshes to global mesh.
[21:09:28.280][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[21:09:28.284][INFO] Post-processing: Performing mesh cleanup
[21:09:29.241][INFO] Post-processing: Cleanup reduced number of vertices to 62.97% and number of triangles to 62.97% of original mesh.
[21:09:29.241][INFO] Post-processing: Initializing interpolator...
[21:09:29.241][INFO] Constructing global acceleration structure for SPH interpolation to 7733996 vertices...
[21:09:29.290][INFO] Post-processing: Computing smoothing weights...
[21:09:29.439][INFO] Post-processing: Smoothing mesh...
[21:09:29.565][INFO] Post-processing: Computing surface normals...
[21:09:29.565][INFO] Using area weighted triangle normals for surface normals
[21:09:29.602][INFO] Post-processing: Smoothing normals...
[21:09:29.752][INFO] Writing mesh with 7733996 vertices and 15462076 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:09:29.883][INFO] Successfully wrote mesh to file.
[21:09:29.883][INFO] Successfully finished processing all inputs.
[21:09:29.883][INFO] Timings:
[21:09:29.883][INFO] reconstruct subcommand: 100.00%, 3536.87ms avg, 1 call (total: 3.537s)
[21:09:29.883][INFO]   surface reconstruction: 100.00%, 3536.85ms avg, 1 call (total: 3.537s)
[21:09:29.883][INFO]     loading particle positions: 0.69%, 24.31ms avg, 1 call (total: 0.024s)
[21:09:29.883][INFO]     compute minimum enclosing aabb: 0.04%, 1.27ms avg, 1 call (total: 0.001s)
[21:09:29.883][INFO]     surface reconstruction subdomain-grid: 54.06%, 1911.86ms avg, 1 call (total: 1.912s)
[21:09:29.883][INFO]       decomposition: 3.00%, 57.35ms avg, 1 call (total: 0.057s)
[21:09:29.883][INFO]         classifying particles: 31.63%, 18.14ms avg, 1 call (total: 0.018s)
[21:09:29.883][INFO]         merging TL per cell particle counters: 0.82%, 0.47ms avg, 1 call (total: 0.000s)
[21:09:29.883][INFO]         initializing flat subdomain data and index mapping: 0.21%, 0.12ms avg, 1 call (total: 0.000s)
[21:09:29.883][INFO]         copying particles to subdomains: 56.29%, 32.28ms avg, 1 call (total: 0.032s)
[21:09:29.883][INFO]         sort subdomain particles: 11.00%, 6.31ms avg, 1 call (total: 0.006s)
[21:09:29.883][INFO]       compute_global_density_vector: 16.86%, 322.35ms avg, 1 call (total: 0.322s)
[21:09:29.883][INFO]         subdomain density computation: ≈100.00%, 1.39ms avg, 3886 calls (total: 5.397s)
[21:09:29.883][INFO]           collect subdomain data: 0.61%, 0.01ms avg, 3886 calls (total: 0.033s)
[21:09:29.883][INFO]           initialize particle filter: 0.50%, 0.01ms avg, 3886 calls (total: 0.027s)
[21:09:29.884][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 65.31%, 0.91ms avg, 3886 calls (total: 3.525s)
[21:09:29.884][INFO]             sort particles into dense cell grid: 3.57%, 0.03ms avg, 3886 calls (total: 0.126s)
[21:09:29.884][INFO]             collect particle neighbors: 96.25%, 0.87ms avg, 3886 calls (total: 3.392s)
[21:09:29.884][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 31.63%, 0.44ms avg, 3886 calls (total: 1.707s)
[21:09:29.884][INFO]           update global density values: 1.88%, 0.03ms avg, 3886 calls (total: 0.102s)
[21:09:29.884][INFO]       reconstruction: 77.28%, 1477.57ms avg, 1 call (total: 1.478s)
[21:09:29.884][INFO]         subdomain reconstruction (sparse): ≈7.03%, 0.87ms avg, 2126 calls (total: 1.851s)
[21:09:29.884][INFO]           density grid loop (sparse): 50.36%, 0.44ms avg, 2126 calls (total: 0.932s)
[21:09:29.884][INFO]           mc triangulation loop: 48.05%, 0.42ms avg, 2126 calls (total: 0.889s)
[21:09:29.884][INFO]         subdomain reconstruction (dense): ≈92.97%, 13.91ms avg, 1760 calls (total: 24.481s)
[21:09:29.884][INFO]           density grid loop (neon): 81.55%, 11.34ms avg, 1760 calls (total: 19.965s)
[21:09:29.884][INFO]           mc triangulation loop: 18.19%, 2.53ms avg, 1760 calls (total: 4.453s)
[21:09:29.884][INFO]       stitching: 2.25%, 43.10ms avg, 1 call (total: 0.043s)
[21:09:29.884][INFO]         surface patch offset scan: 0.08%, 0.04ms avg, 1 call (total: 0.000s)
[21:09:29.884][INFO]         copy interior verts/tris: 49.65%, 21.40ms avg, 1 call (total: 0.021s)
[21:09:29.884][INFO]         deduplicate exterior verts: 35.00%, 15.08ms avg, 1 call (total: 0.015s)
[21:09:29.884][INFO]         copy exterior tris: 14.67%, 6.32ms avg, 1 call (total: 0.006s)
[21:09:29.884][INFO]     postprocessing: 41.51%, 1468.23ms avg, 1 call (total: 1.468s)
[21:09:29.884][INFO]       copy mesh for cleanup: 2.92%, 42.88ms avg, 1 call (total: 0.043s)
[21:09:29.884][INFO]       marching_cubes_cleanup: 62.28%, 914.38ms avg, 1 call (total: 0.914s)
[21:09:29.884][INFO]         determine nearest grid points: 0.89%, 8.11ms avg, 1 call (total: 0.008s)
[21:09:29.884][INFO]         mesh displacement: 99.11%, 906.27ms avg, 1 call (total: 0.906s)
[21:09:29.884][INFO]           construct_half_edge_mesh: 21.49%, 194.74ms avg, 1 call (total: 0.195s)
[21:09:29.884][INFO]             sort edges by vertex: 22.37%, 43.57ms avg, 1 call (total: 0.044s)
[21:09:29.884][INFO]             find opposite edges: 25.26%, 49.20ms avg, 1 call (total: 0.049s)
[21:09:29.884][INFO]             number half-edges: 18.84%, 36.69ms avg, 1 call (total: 0.037s)
[21:09:29.884][INFO]             create half-edges: 16.26%, 31.67ms avg, 1 call (total: 0.032s)
[21:09:29.884][INFO]             collect vertex connectivity: 17.25%, 33.59ms avg, 1 call (total: 0.034s)
[21:09:29.884][INFO]           mesh displacement iteration: 70.59%, 159.94ms avg, 4 calls (total: 0.640s)
[21:09:29.884][INFO]             find collapse candidates: 8.72%, 13.94ms avg, 4 calls (total: 0.056s)
[21:09:29.884][INFO]           into_parts: 7.82%, 70.87ms avg, 1 call (total: 0.071s)
[21:09:29.884][INFO]       initialize interpolator: 3.31%, 48.55ms avg, 1 call (total: 0.049s)
[21:09:29.884][INFO]         build sorted cell grid: 99.97%, 48.53ms avg, 1 call (total: 0.049s)
[21:09:29.884][INFO]       compute smoothing weights: 10.18%, 149.44ms avg, 1 call (total: 0.149s)
[21:09:29.884][INFO]         interpolate weighted neighbor counts: 98.15%, 146.68ms avg, 1 call (total: 0.147s)
[21:09:29.884][INFO]           interpolate_quantity_inplace: 100.00%, 146.67ms avg, 1 call (total: 0.147s)
[21:09:29.884][INFO]       mesh smoothing: 8.57%, 125.89ms avg, 1 call (total: 0.126s)
[21:09:29.884][INFO]         laplacian_smoothing: 99.96%, 125.84ms avg, 1 call (total: 0.126s)
[21:09:29.884][INFO]           laplacian_smoothing iter: 97.67%, 8.19ms avg, 15 calls (total: 0.123s)
[21:09:29.884][INFO]       compute normals: 8.05%, 118.26ms avg, 1 call (total: 0.118s)
[21:09:29.884][INFO]         mesh.par_vertex_normals: 31.02%, 36.68ms avg, 1 call (total: 0.037s)
[21:09:29.884][INFO]         par_laplacian_smoothing_normals_inplace: 66.50%, 78.65ms avg, 1 call (total: 0.079s)
[21:09:29.884][INFO]           smoothing iteration: 99.47%, 7.82ms avg, 10 calls (total: 0.078s)
[21:09:29.884][INFO]       free vertex connectivity: 4.68%, 68.71ms avg, 1 call (total: 0.069s)
[21:09:29.884][INFO]     write surface mesh to file: 3.71%, 131.10ms avg, 1 call (total: 0.131s)
[21:09:29.884][INFO]       write_vtk: 99.94%, 131.02ms avg, 1 call (total: 0.131s)
[21:09:29.884][INFO]         convert to vtk data set: 16.87%, 22.10ms avg, 1 call (total: 0.022s)
[21:09:29.884][INFO]         encode vtk file: 51.24%, 67.14ms avg, 1 call (total: 0.067s)
[21:09:29.884][INFO]         write file: 31.87%, 41.76ms avg, 1 call (total: 0.042s)
[21:09:29.884][INFO] Finished at 2026-12-04T21:09:29.884150+01:00.
```

</details>

## v0.15.0 development (faster file input and output)

Measured on 2026-12-04 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up reading XYZ files and writing VTK files" (the binary still reports version 0.14.2).
Total: **3.72 s** (median of 10 runs, range 3.66 s to 3.84 s).

Changes since the previous entry: faster reading of the XYZ particle file and writing of the VTK mesh file (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[21:09:32.058][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[21:09:32.058][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:09:32.058][INFO] Using single precision (f32) for surface reconstruction.
[21:09:32.058][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:09:32.082][INFO] Successfully read dataset with 13353401 particle positions.
[21:09:32.082][INFO] Vectorization enabled with support detected for NEON instructions.
[21:09:32.084][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:09:32.084][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[21:09:32.084][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[21:09:32.084][INFO] Number of subdomains: 642960 (94x45x152)
[21:09:32.084][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:09:32.084][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[21:09:32.084][INFO] Starting classification of particles into subdomains.
[21:09:32.143][INFO] Starting computation of global density vector.
[21:09:32.468][INFO] Largest subdomain has 29220 particles.
[21:09:32.468][INFO] Subdomains with 1461 or less particles will be considered sparse.
[21:09:32.468][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:09:33.948][INFO] Starting stitching of subdomain meshes to global mesh.
[21:09:33.993][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[21:09:33.998][INFO] Post-processing: Performing mesh cleanup
[21:09:34.959][INFO] Post-processing: Cleanup reduced number of vertices to 62.97% and number of triangles to 62.97% of original mesh.
[21:09:34.959][INFO] Post-processing: Initializing interpolator...
[21:09:34.959][INFO] Constructing global acceleration structure for SPH interpolation to 7733996 vertices...
[21:09:35.017][INFO] Post-processing: Computing smoothing weights...
[21:09:35.266][INFO] Post-processing: Smoothing mesh...
[21:09:35.392][INFO] Post-processing: Computing surface normals...
[21:09:35.392][INFO] Using area weighted triangle normals for surface normals
[21:09:35.430][INFO] Post-processing: Smoothing normals...
[21:09:35.640][INFO] Writing mesh with 7733996 vertices and 15462076 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:09:35.772][INFO] Successfully wrote mesh to file.
[21:09:35.772][INFO] Successfully finished processing all inputs.
[21:09:35.772][INFO] Timings:
[21:09:35.773][INFO] reconstruct subcommand: 100.00%, 3714.46ms avg, 1 call (total: 3.714s)
[21:09:35.773][INFO]   surface reconstruction: 100.00%, 3714.43ms avg, 1 call (total: 3.714s)
[21:09:35.773][INFO]     loading particle positions: 0.66%, 24.34ms avg, 1 call (total: 0.024s)
[21:09:35.773][INFO]     compute minimum enclosing aabb: 0.04%, 1.66ms avg, 1 call (total: 0.002s)
[21:09:35.773][INFO]     surface reconstruction subdomain-grid: 51.52%, 1913.68ms avg, 1 call (total: 1.914s)
[21:09:35.773][INFO]       decomposition: 3.10%, 59.32ms avg, 1 call (total: 0.059s)
[21:09:35.773][INFO]         classifying particles: 32.90%, 19.51ms avg, 1 call (total: 0.020s)
[21:09:35.773][INFO]         merging TL per cell particle counters: 0.47%, 0.28ms avg, 1 call (total: 0.000s)
[21:09:35.773][INFO]         initializing flat subdomain data and index mapping: 0.20%, 0.12ms avg, 1 call (total: 0.000s)
[21:09:35.773][INFO]         copying particles to subdomains: 55.35%, 32.83ms avg, 1 call (total: 0.033s)
[21:09:35.773][INFO]         sort subdomain particles: 11.01%, 6.53ms avg, 1 call (total: 0.007s)
[21:09:35.773][INFO]       compute_global_density_vector: 16.95%, 324.32ms avg, 1 call (total: 0.324s)
[21:09:35.773][INFO]         subdomain density computation: ≈100.00%, 1.39ms avg, 3886 calls (total: 5.419s)
[21:09:35.773][INFO]           collect subdomain data: 0.59%, 0.01ms avg, 3886 calls (total: 0.032s)
[21:09:35.773][INFO]           initialize particle filter: 0.49%, 0.01ms avg, 3886 calls (total: 0.027s)
[21:09:35.773][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 65.17%, 0.91ms avg, 3886 calls (total: 3.532s)
[21:09:35.773][INFO]             sort particles into dense cell grid: 3.54%, 0.03ms avg, 3886 calls (total: 0.125s)
[21:09:35.773][INFO]             collect particle neighbors: 96.28%, 0.88ms avg, 3886 calls (total: 3.400s)
[21:09:35.773][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 31.63%, 0.44ms avg, 3886 calls (total: 1.714s)
[21:09:35.773][INFO]           update global density values: 2.05%, 0.03ms avg, 3886 calls (total: 0.111s)
[21:09:35.773][INFO]       reconstruction: 77.36%, 1480.38ms avg, 1 call (total: 1.480s)
[21:09:35.773][INFO]         subdomain reconstruction (dense): ≈92.95%, 13.90ms avg, 1760 calls (total: 24.456s)
[21:09:35.773][INFO]           density grid loop (neon): 81.59%, 11.34ms avg, 1760 calls (total: 19.953s)
[21:09:35.773][INFO]           mc triangulation loop: 18.16%, 2.52ms avg, 1760 calls (total: 4.441s)
[21:09:35.773][INFO]         subdomain reconstruction (sparse): ≈7.05%, 0.87ms avg, 2126 calls (total: 1.854s)
[21:09:35.773][INFO]           density grid loop (sparse): 50.40%, 0.44ms avg, 2126 calls (total: 0.935s)
[21:09:35.773][INFO]           mc triangulation loop: 48.01%, 0.42ms avg, 2126 calls (total: 0.890s)
[21:09:35.773][INFO]       stitching: 2.33%, 44.50ms avg, 1 call (total: 0.044s)
[21:09:35.773][INFO]         surface patch offset scan: 0.08%, 0.04ms avg, 1 call (total: 0.000s)
[21:09:35.773][INFO]         copy interior verts/tris: 39.54%, 17.59ms avg, 1 call (total: 0.018s)
[21:09:35.773][INFO]         deduplicate exterior verts: 34.32%, 15.27ms avg, 1 call (total: 0.015s)
[21:09:35.773][INFO]         copy exterior tris: 14.11%, 6.28ms avg, 1 call (total: 0.006s)
[21:09:35.773][INFO]     postprocessing: 44.20%, 1641.75ms avg, 1 call (total: 1.642s)
[21:09:35.773][INFO]       marching_cubes_cleanup: 55.85%, 916.86ms avg, 1 call (total: 0.917s)
[21:09:35.773][INFO]         determine nearest grid points: 0.86%, 7.91ms avg, 1 call (total: 0.008s)
[21:09:35.773][INFO]         mesh displacement: 99.14%, 908.94ms avg, 1 call (total: 0.909s)
[21:09:35.773][INFO]           construct_half_edge_mesh: 21.41%, 194.61ms avg, 1 call (total: 0.195s)
[21:09:35.773][INFO]             sort edges by vertex: 24.70%, 48.07ms avg, 1 call (total: 0.048s)
[21:09:35.773][INFO]             find opposite edges: 25.13%, 48.90ms avg, 1 call (total: 0.049s)
[21:09:35.773][INFO]             number half-edges: 18.14%, 35.30ms avg, 1 call (total: 0.035s)
[21:09:35.773][INFO]             create half-edges: 15.63%, 30.41ms avg, 1 call (total: 0.030s)
[21:09:35.773][INFO]             collect vertex connectivity: 16.40%, 31.91ms avg, 1 call (total: 0.032s)
[21:09:35.773][INFO]           mesh displacement iteration: 70.51%, 160.23ms avg, 4 calls (total: 0.641s)
[21:09:35.773][INFO]             find collapse candidates: 8.72%, 13.97ms avg, 4 calls (total: 0.056s)
[21:09:35.773][INFO]           into_parts: 7.98%, 72.49ms avg, 1 call (total: 0.072s)
[21:09:35.773][INFO]       initialize interpolator: 3.55%, 58.35ms avg, 1 call (total: 0.058s)
[21:09:35.773][INFO]         build sorted cell grid: 99.97%, 58.34ms avg, 1 call (total: 0.058s)
[21:09:35.773][INFO]       compute smoothing weights: 15.16%, 248.93ms avg, 1 call (total: 0.249s)
[21:09:35.773][INFO]         interpolate weighted neighbor counts: 98.93%, 246.27ms avg, 1 call (total: 0.246s)
[21:09:35.773][INFO]           interpolate_quantity_inplace: 100.00%, 246.27ms avg, 1 call (total: 0.246s)
[21:09:35.773][INFO]       mesh smoothing: 7.63%, 125.22ms avg, 1 call (total: 0.125s)
[21:09:35.773][INFO]         laplacian_smoothing: 99.96%, 125.17ms avg, 1 call (total: 0.125s)
[21:09:35.773][INFO]           laplacian_smoothing iter: 96.56%, 8.06ms avg, 15 calls (total: 0.121s)
[21:09:35.773][INFO]       compute normals: 7.30%, 119.90ms avg, 1 call (total: 0.120s)
[21:09:35.773][INFO]         mesh.par_vertex_normals: 32.04%, 38.42ms avg, 1 call (total: 0.038s)
[21:09:35.773][INFO]         par_laplacian_smoothing_normals_inplace: 64.36%, 77.17ms avg, 1 call (total: 0.077s)
[21:09:35.773][INFO]           smoothing iteration: 99.46%, 7.67ms avg, 10 calls (total: 0.077s)
[21:09:35.773][INFO]     write surface mesh to file: 3.58%, 132.92ms avg, 1 call (total: 0.133s)
[21:09:35.773][INFO]       write_vtk: 99.95%, 132.86ms avg, 1 call (total: 0.133s)
[21:09:35.773][INFO]         convert to vtk data set: 20.47%, 27.20ms avg, 1 call (total: 0.027s)
[21:09:35.773][INFO]         encode vtk file: 47.78%, 63.48ms avg, 1 call (total: 0.063s)
[21:09:35.773][INFO]         write file: 31.73%, 42.15ms avg, 1 call (total: 0.042s)
[21:09:35.773][INFO] Finished at 2026-12-04T21:09:35.773216+01:00.
```

</details>

## v0.15.0 development (compact half-edges)

Measured on 2026-12-04 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Store half-edges compactly with 32-bit indices" (the binary still reports version 0.14.2).
Total: **3.96 s** (median of 10 runs, range 3.90 s to 4.12 s).

Changes since the previous entry: compact storage of the half-edges of `HalfEdgeTriMesh` with 32-bit indices, which speeds up the mesh cleanup (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[21:09:37.949][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[21:09:37.949][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:09:37.949][INFO] Using single precision (f32) for surface reconstruction.
[21:09:37.949][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:09:37.997][INFO] Successfully read dataset with 13353401 particle positions.
[21:09:37.997][INFO] Vectorization enabled with support detected for NEON instructions.
[21:09:37.999][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:09:37.999][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[21:09:37.999][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[21:09:37.999][INFO] Number of subdomains: 642960 (94x45x152)
[21:09:37.999][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:09:37.999][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[21:09:37.999][INFO] Starting classification of particles into subdomains.
[21:09:38.053][INFO] Starting computation of global density vector.
[21:09:38.376][INFO] Largest subdomain has 29220 particles.
[21:09:38.376][INFO] Subdomains with 1461 or less particles will be considered sparse.
[21:09:38.376][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:09:39.879][INFO] Starting stitching of subdomain meshes to global mesh.
[21:09:39.929][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[21:09:39.933][INFO] Post-processing: Performing mesh cleanup
[21:09:40.887][INFO] Post-processing: Cleanup reduced number of vertices to 62.97% and number of triangles to 62.97% of original mesh.
[21:09:40.887][INFO] Post-processing: Initializing interpolator...
[21:09:40.887][INFO] Constructing global acceleration structure for SPH interpolation to 7733996 vertices...
[21:09:40.947][INFO] Post-processing: Computing smoothing weights...
[21:09:41.196][INFO] Post-processing: Smoothing mesh...
[21:09:41.320][INFO] Post-processing: Computing surface normals...
[21:09:41.320][INFO] Using area weighted triangle normals for surface normals
[21:09:41.356][INFO] Post-processing: Smoothing normals...
[21:09:41.565][INFO] Writing mesh with 7733996 vertices and 15462076 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:09:41.904][INFO] Successfully wrote mesh to file.
[21:09:41.904][INFO] Successfully finished processing all inputs.
[21:09:41.904][INFO] Timings:
[21:09:41.904][INFO] reconstruct subcommand: 100.00%, 3954.84ms avg, 1 call (total: 3.955s)
[21:09:41.904][INFO]   surface reconstruction: 100.00%, 3954.81ms avg, 1 call (total: 3.955s)
[21:09:41.904][INFO]     loading particle positions: 1.21%, 47.74ms avg, 1 call (total: 0.048s)
[21:09:41.904][INFO]     compute minimum enclosing aabb: 0.05%, 2.10ms avg, 1 call (total: 0.002s)
[21:09:41.904][INFO]     surface reconstruction subdomain-grid: 48.90%, 1934.07ms avg, 1 call (total: 1.934s)
[21:09:41.904][INFO]       decomposition: 2.80%, 54.15ms avg, 1 call (total: 0.054s)
[21:09:41.904][INFO]         classifying particles: 34.36%, 18.61ms avg, 1 call (total: 0.019s)
[21:09:41.904][INFO]         merging TL per cell particle counters: 0.73%, 0.40ms avg, 1 call (total: 0.000s)
[21:09:41.904][INFO]         initializing flat subdomain data and index mapping: 0.19%, 0.10ms avg, 1 call (total: 0.000s)
[21:09:41.904][INFO]         copying particles to subdomains: 54.15%, 29.32ms avg, 1 call (total: 0.029s)
[21:09:41.904][INFO]         sort subdomain particles: 10.50%, 5.69ms avg, 1 call (total: 0.006s)
[21:09:41.904][INFO]       compute_global_density_vector: 16.69%, 322.72ms avg, 1 call (total: 0.323s)
[21:09:41.904][INFO]         subdomain density computation: ≈100.00%, 1.39ms avg, 3886 calls (total: 5.383s)
[21:09:41.904][INFO]           collect subdomain data: 0.59%, 0.01ms avg, 3886 calls (total: 0.032s)
[21:09:41.904][INFO]           initialize particle filter: 0.49%, 0.01ms avg, 3886 calls (total: 0.027s)
[21:09:41.904][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 65.33%, 0.90ms avg, 3886 calls (total: 3.517s)
[21:09:41.904][INFO]             sort particles into dense cell grid: 3.86%, 0.03ms avg, 3886 calls (total: 0.136s)
[21:09:41.904][INFO]             collect particle neighbors: 95.94%, 0.87ms avg, 3886 calls (total: 3.374s)
[21:09:41.904][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 31.68%, 0.44ms avg, 3886 calls (total: 1.705s)
[21:09:41.904][INFO]           update global density values: 1.84%, 0.03ms avg, 3886 calls (total: 0.099s)
[21:09:41.904][INFO]       reconstruction: 77.74%, 1503.56ms avg, 1 call (total: 1.504s)
[21:09:41.904][INFO]         subdomain reconstruction (sparse): ≈6.90%, 0.87ms avg, 2126 calls (total: 1.846s)
[21:09:41.904][INFO]           density grid loop (sparse): 50.27%, 0.44ms avg, 2126 calls (total: 0.928s)
[21:09:41.904][INFO]           mc triangulation loop: 48.13%, 0.42ms avg, 2126 calls (total: 0.889s)
[21:09:41.904][INFO]         subdomain reconstruction (dense): ≈93.10%, 14.15ms avg, 1760 calls (total: 24.908s)
[21:09:41.904][INFO]           density grid loop (neon): 81.73%, 11.57ms avg, 1760 calls (total: 20.357s)
[21:09:41.904][INFO]           mc triangulation loop: 17.99%, 2.55ms avg, 1760 calls (total: 4.481s)
[21:09:41.904][INFO]       stitching: 2.50%, 48.44ms avg, 1 call (total: 0.048s)
[21:09:41.904][INFO]         surface patch offset scan: 0.09%, 0.04ms avg, 1 call (total: 0.000s)
[21:09:41.904][INFO]         copy interior verts/tris: 42.62%, 20.64ms avg, 1 call (total: 0.021s)
[21:09:41.904][INFO]         deduplicate exterior verts: 33.16%, 16.06ms avg, 1 call (total: 0.016s)
[21:09:41.904][INFO]         copy exterior tris: 12.97%, 6.28ms avg, 1 call (total: 0.006s)
[21:09:41.904][INFO]     postprocessing: 41.25%, 1631.25ms avg, 1 call (total: 1.631s)
[21:09:41.904][INFO]       marching_cubes_cleanup: 55.81%, 910.43ms avg, 1 call (total: 0.910s)
[21:09:41.904][INFO]         determine nearest grid points: 0.86%, 7.84ms avg, 1 call (total: 0.008s)
[21:09:41.904][INFO]         mesh displacement: 99.14%, 902.59ms avg, 1 call (total: 0.903s)
[21:09:41.904][INFO]           construct_half_edge_mesh: 21.21%, 191.48ms avg, 1 call (total: 0.191s)
[21:09:41.904][INFO]             sort edges by vertex: 24.53%, 46.96ms avg, 1 call (total: 0.047s)
[21:09:41.904][INFO]             find opposite edges: 25.68%, 49.17ms avg, 1 call (total: 0.049s)
[21:09:41.904][INFO]             number half-edges: 16.97%, 32.49ms avg, 1 call (total: 0.032s)
[21:09:41.904][INFO]             create half-edges: 15.59%, 29.85ms avg, 1 call (total: 0.030s)
[21:09:41.904][INFO]             collect vertex connectivity: 17.23%, 33.00ms avg, 1 call (total: 0.033s)
[21:09:41.904][INFO]           mesh displacement iteration: 70.78%, 159.70ms avg, 4 calls (total: 0.639s)
[21:09:41.904][INFO]             find collapse candidates: 8.69%, 13.88ms avg, 4 calls (total: 0.056s)
[21:09:41.904][INFO]           into_parts: 7.91%, 71.40ms avg, 1 call (total: 0.071s)
[21:09:41.904][INFO]       initialize interpolator: 3.67%, 59.80ms avg, 1 call (total: 0.060s)
[21:09:41.904][INFO]         build sorted cell grid: 99.97%, 59.78ms avg, 1 call (total: 0.060s)
[21:09:41.904][INFO]       compute smoothing weights: 15.30%, 249.56ms avg, 1 call (total: 0.250s)
[21:09:41.904][INFO]         interpolate weighted neighbor counts: 98.98%, 247.02ms avg, 1 call (total: 0.247s)
[21:09:41.904][INFO]           interpolate_quantity_inplace: 100.00%, 247.02ms avg, 1 call (total: 0.247s)
[21:09:41.904][INFO]       mesh smoothing: 7.59%, 123.80ms avg, 1 call (total: 0.124s)
[21:09:41.904][INFO]         laplacian_smoothing: 99.97%, 123.76ms avg, 1 call (total: 0.124s)
[21:09:41.904][INFO]           laplacian_smoothing iter: 97.78%, 8.07ms avg, 15 calls (total: 0.121s)
[21:09:41.904][INFO]       compute normals: 7.15%, 116.71ms avg, 1 call (total: 0.117s)
[21:09:41.904][INFO]         mesh.par_vertex_normals: 30.73%, 35.86ms avg, 1 call (total: 0.036s)
[21:09:41.904][INFO]         par_laplacian_smoothing_normals_inplace: 66.75%, 77.90ms avg, 1 call (total: 0.078s)
[21:09:41.904][INFO]           smoothing iteration: 99.46%, 7.75ms avg, 10 calls (total: 0.077s)
[21:09:41.904][INFO]     write surface mesh to file: 8.59%, 339.59ms avg, 1 call (total: 0.340s)
[21:09:41.904][INFO]       write_vtk: 99.86%, 339.13ms avg, 1 call (total: 0.339s)
[21:09:41.904][INFO] Finished at 2026-12-04T21:09:41.904646+01:00.
```

</details>

## v0.15.0 development (parallel half-edge mesh construction)

Measured on 2026-12-04 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up mesh cleanup by constructing the half-edge mesh in parallel" (the binary still reports version 0.14.2).
Total: **4.14 s** (median of 10 runs, range 4.08 s to 4.32 s).

Changes since the previous entry: parallel construction of the half-edge mesh and parallel garbage collection in the mesh cleanup (`marching_cubes_cleanup`), cheaper edge collapses (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[21:17:14.072][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[21:17:14.072][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:17:14.072][INFO] Using single precision (f32) for surface reconstruction.
[21:17:14.072][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:17:14.121][INFO] Successfully read dataset with 13353401 particle positions.
[21:17:14.121][INFO] Vectorization enabled with support detected for NEON instructions.
[21:17:14.123][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:17:14.123][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[21:17:14.123][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[21:17:14.123][INFO] Number of subdomains: 642960 (94x45x152)
[21:17:14.123][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:17:14.123][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[21:17:14.123][INFO] Starting classification of particles into subdomains.
[21:17:14.179][INFO] Starting computation of global density vector.
[21:17:14.496][INFO] Largest subdomain has 29220 particles.
[21:17:14.496][INFO] Subdomains with 1461 or less particles will be considered sparse.
[21:17:14.496][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:17:15.975][INFO] Starting stitching of subdomain meshes to global mesh.
[21:17:16.023][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[21:17:16.028][INFO] Post-processing: Performing mesh cleanup
[21:17:17.145][INFO] Post-processing: Cleanup reduced number of vertices to 62.97% and number of triangles to 62.97% of original mesh.
[21:17:17.145][INFO] Post-processing: Initializing interpolator...
[21:17:17.145][INFO] Constructing global acceleration structure for SPH interpolation to 7733996 vertices...
[21:17:17.206][INFO] Post-processing: Computing smoothing weights...
[21:17:17.458][INFO] Post-processing: Smoothing mesh...
[21:17:17.582][INFO] Post-processing: Computing surface normals...
[21:17:17.582][INFO] Using area weighted triangle normals for surface normals
[21:17:17.623][INFO] Post-processing: Smoothing normals...
[21:17:17.853][INFO] Writing mesh with 7733996 vertices and 15462076 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:17:18.198][INFO] Successfully wrote mesh to file.
[21:17:18.198][INFO] Successfully finished processing all inputs.
[21:17:18.198][INFO] Timings:
[21:17:18.198][INFO] reconstruct subcommand: 100.00%, 4126.06ms avg, 1 call (total: 4.126s)
[21:17:18.198][INFO]   surface reconstruction: 100.00%, 4126.03ms avg, 1 call (total: 4.126s)
[21:17:18.198][INFO]     loading particle positions: 1.19%, 48.94ms avg, 1 call (total: 0.049s)
[21:17:18.198][INFO]     compute minimum enclosing aabb: 0.05%, 2.24ms avg, 1 call (total: 0.002s)
[21:17:18.198][INFO]     surface reconstruction subdomain-grid: 46.16%, 1904.59ms avg, 1 call (total: 1.905s)
[21:17:18.198][INFO]       decomposition: 2.94%, 55.92ms avg, 1 call (total: 0.056s)
[21:17:18.198][INFO]         classifying particles: 32.14%, 17.97ms avg, 1 call (total: 0.018s)
[21:17:18.198][INFO]         merging TL per cell particle counters: 0.69%, 0.39ms avg, 1 call (total: 0.000s)
[21:17:18.198][INFO]         initializing flat subdomain data and index mapping: 0.17%, 0.10ms avg, 1 call (total: 0.000s)
[21:17:18.198][INFO]         copying particles to subdomains: 56.24%, 31.45ms avg, 1 call (total: 0.031s)
[21:17:18.198][INFO]         sort subdomain particles: 10.68%, 5.97ms avg, 1 call (total: 0.006s)
[21:17:18.198][INFO]       compute_global_density_vector: 16.66%, 317.35ms avg, 1 call (total: 0.317s)
[21:17:18.198][INFO]         subdomain density computation: ≈100.00%, 1.37ms avg, 3886 calls (total: 5.315s)
[21:17:18.198][INFO]           collect subdomain data: 0.60%, 0.01ms avg, 3886 calls (total: 0.032s)
[21:17:18.198][INFO]           initialize particle filter: 0.50%, 0.01ms avg, 3886 calls (total: 0.026s)
[21:17:18.198][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 65.15%, 0.89ms avg, 3886 calls (total: 3.463s)
[21:17:18.198][INFO]             sort particles into dense cell grid: 3.56%, 0.03ms avg, 3886 calls (total: 0.123s)
[21:17:18.198][INFO]             collect particle neighbors: 96.25%, 0.86ms avg, 3886 calls (total: 3.333s)
[21:17:18.198][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 31.80%, 0.43ms avg, 3886 calls (total: 1.690s)
[21:17:18.198][INFO]           update global density values: 1.89%, 0.03ms avg, 3886 calls (total: 0.100s)
[21:17:18.198][INFO]       reconstruction: 77.65%, 1478.88ms avg, 1 call (total: 1.479s)
[21:17:18.198][INFO]         subdomain reconstruction (sparse): ≈6.96%, 0.86ms avg, 2126 calls (total: 1.838s)
[21:17:18.198][INFO]           density grid loop (sparse): 50.40%, 0.44ms avg, 2126 calls (total: 0.926s)
[21:17:18.198][INFO]           mc triangulation loop: 48.07%, 0.42ms avg, 2126 calls (total: 0.883s)
[21:17:18.198][INFO]         subdomain reconstruction (dense): ≈93.04%, 13.96ms avg, 1760 calls (total: 24.569s)
[21:17:18.198][INFO]           density grid loop (neon): 81.87%, 11.43ms avg, 1760 calls (total: 20.115s)
[21:17:18.198][INFO]           mc triangulation loop: 17.87%, 2.49ms avg, 1760 calls (total: 4.391s)
[21:17:18.198][INFO]       stitching: 2.47%, 47.07ms avg, 1 call (total: 0.047s)
[21:17:18.198][INFO]         surface patch offset scan: 0.07%, 0.03ms avg, 1 call (total: 0.000s)
[21:17:18.198][INFO]         copy interior verts/tris: 39.24%, 18.47ms avg, 1 call (total: 0.018s)
[21:17:18.198][INFO]         deduplicate exterior verts: 34.67%, 16.32ms avg, 1 call (total: 0.016s)
[21:17:18.198][INFO]         copy exterior tris: 13.80%, 6.50ms avg, 1 call (total: 0.006s)
[21:17:18.198][INFO]     postprocessing: 44.24%, 1825.28ms avg, 1 call (total: 1.825s)
[21:17:18.198][INFO]       marching_cubes_cleanup: 58.76%, 1072.57ms avg, 1 call (total: 1.073s)
[21:17:18.198][INFO]         determine nearest grid points: 0.74%, 7.92ms avg, 1 call (total: 0.008s)
[21:17:18.198][INFO]         mesh displacement: 99.26%, 1064.66ms avg, 1 call (total: 1.065s)
[21:17:18.198][INFO]           construct_half_edge_mesh: 20.88%, 222.29ms avg, 1 call (total: 0.222s)
[21:17:18.198][INFO]             sort edges by vertex: 20.53%, 45.63ms avg, 1 call (total: 0.046s)
[21:17:18.198][INFO]             find opposite edges: 21.90%, 48.67ms avg, 1 call (total: 0.049s)
[21:17:18.198][INFO]             number half-edges: 13.98%, 31.08ms avg, 1 call (total: 0.031s)
[21:17:18.198][INFO]             create half-edges: 27.73%, 61.64ms avg, 1 call (total: 0.062s)
[21:17:18.198][INFO]             collect vertex connectivity: 15.85%, 35.24ms avg, 1 call (total: 0.035s)
[21:17:18.198][INFO]           mesh displacement iteration: 71.13%, 189.32ms avg, 4 calls (total: 0.757s)
[21:17:18.198][INFO]             find collapse candidates: 14.24%, 26.96ms avg, 4 calls (total: 0.108s)
[21:17:18.198][INFO]           into_parts: 7.91%, 84.22ms avg, 1 call (total: 0.084s)
[21:17:18.198][INFO]       initialize interpolator: 3.34%, 60.91ms avg, 1 call (total: 0.061s)
[21:17:18.198][INFO]         build sorted cell grid: 99.98%, 60.89ms avg, 1 call (total: 0.061s)
[21:17:18.198][INFO]       compute smoothing weights: 13.80%, 251.84ms avg, 1 call (total: 0.252s)
[21:17:18.198][INFO]         interpolate weighted neighbor counts: 98.90%, 249.08ms avg, 1 call (total: 0.249s)
[21:17:18.198][INFO]           interpolate_quantity_inplace: 100.00%, 249.08ms avg, 1 call (total: 0.249s)
[21:17:18.198][INFO]       mesh smoothing: 6.79%, 123.94ms avg, 1 call (total: 0.124s)
[21:17:18.198][INFO]         laplacian_smoothing: 99.97%, 123.90ms avg, 1 call (total: 0.124s)
[21:17:18.198][INFO]           laplacian_smoothing iter: 97.35%, 8.04ms avg, 15 calls (total: 0.121s)
[21:17:18.198][INFO]       compute normals: 6.70%, 122.20ms avg, 1 call (total: 0.122s)
[21:17:18.198][INFO]         mesh.par_vertex_normals: 33.24%, 40.62ms avg, 1 call (total: 0.041s)
[21:17:18.198][INFO]         par_laplacian_smoothing_normals_inplace: 63.92%, 78.12ms avg, 1 call (total: 0.078s)
[21:17:18.198][INFO]           smoothing iteration: 99.30%, 7.76ms avg, 10 calls (total: 0.078s)
[21:17:18.198][INFO]     write surface mesh to file: 8.36%, 344.93ms avg, 1 call (total: 0.345s)
[21:17:18.198][INFO]       write_vtk: 99.83%, 344.36ms avg, 1 call (total: 0.344s)
[21:17:18.198][INFO] Finished at 2026-12-04T21:17:18.198611+01:00.
```

</details>

## v0.15.0 development (branch-free neighbor collection and kernel evaluation)

Measured on 2026-12-04 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up neighbor search and density computation by avoiding branches" (the binary still reports version 0.14.2).
Total: **4.72 s** (median of 10 runs, range 4.69 s to 4.90 s).

Changes since the previous entry: branch-free collection of the particle neighbors and branch-free evaluation of the cubic spline kernel in the density computation (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[21:24:51.213][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[21:24:51.213][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:24:51.213][INFO] Using single precision (f32) for surface reconstruction.
[21:24:51.213][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:24:51.261][INFO] Successfully read dataset with 13353401 particle positions.
[21:24:51.261][INFO] Vectorization enabled with support detected for NEON instructions.
[21:24:51.263][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:24:51.263][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[21:24:51.263][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[21:24:51.263][INFO] Number of subdomains: 642960 (94x45x152)
[21:24:51.263][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:24:51.263][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[21:24:51.263][INFO] Starting classification of particles into subdomains.
[21:24:51.322][INFO] Starting computation of global density vector.
[21:24:51.644][INFO] Largest subdomain has 29220 particles.
[21:24:51.644][INFO] Subdomains with 1461 or less particles will be considered sparse.
[21:24:51.644][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:24:53.139][INFO] Starting stitching of subdomain meshes to global mesh.
[21:24:53.187][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[21:24:53.192][INFO] Post-processing: Performing mesh cleanup
[21:24:54.893][INFO] Post-processing: Cleanup reduced number of vertices to 62.97% and number of triangles to 62.97% of original mesh.
[21:24:54.894][INFO] Post-processing: Initializing interpolator...
[21:24:54.894][INFO] Constructing global acceleration structure for SPH interpolation to 7733996 vertices...
[21:24:54.951][INFO] Post-processing: Computing smoothing weights...
[21:24:55.199][INFO] Post-processing: Smoothing mesh...
[21:24:55.322][INFO] Post-processing: Computing surface normals...
[21:24:55.322][INFO] Using area weighted triangle normals for surface normals
[21:24:55.363][INFO] Post-processing: Smoothing normals...
[21:24:55.583][INFO] Writing mesh with 7733996 vertices and 15462076 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:24:55.936][INFO] Successfully wrote mesh to file.
[21:24:55.936][INFO] Successfully finished processing all inputs.
[21:24:55.936][INFO] Timings:
[21:24:55.936][INFO] reconstruct subcommand: 100.00%, 4722.85ms avg, 1 call (total: 4.723s)
[21:24:55.936][INFO]   surface reconstruction: 100.00%, 4722.82ms avg, 1 call (total: 4.723s)
[21:24:55.936][INFO]     loading particle positions: 1.02%, 47.97ms avg, 1 call (total: 0.048s)
[21:24:55.936][INFO]     compute minimum enclosing aabb: 0.05%, 2.33ms avg, 1 call (total: 0.002s)
[21:24:55.936][INFO]     surface reconstruction subdomain-grid: 40.83%, 1928.17ms avg, 1 call (total: 1.928s)
[21:24:55.936][INFO]       decomposition: 3.05%, 58.81ms avg, 1 call (total: 0.059s)
[21:24:55.936][INFO]         classifying particles: 30.82%, 18.12ms avg, 1 call (total: 0.018s)
[21:24:55.936][INFO]         merging TL per cell particle counters: 0.69%, 0.40ms avg, 1 call (total: 0.000s)
[21:24:55.936][INFO]         initializing flat subdomain data and index mapping: 0.15%, 0.09ms avg, 1 call (total: 0.000s)
[21:24:55.936][INFO]         copying particles to subdomains: 57.47%, 33.80ms avg, 1 call (total: 0.034s)
[21:24:55.936][INFO]         sort subdomain particles: 10.81%, 6.36ms avg, 1 call (total: 0.006s)
[21:24:55.936][INFO]       compute_global_density_vector: 16.70%, 321.99ms avg, 1 call (total: 0.322s)
[21:24:55.936][INFO]         subdomain density computation: ≈100.00%, 1.39ms avg, 3886 calls (total: 5.392s)
[21:24:55.936][INFO]           collect subdomain data: 0.58%, 0.01ms avg, 3886 calls (total: 0.031s)
[21:24:55.936][INFO]           initialize particle filter: 0.50%, 0.01ms avg, 3886 calls (total: 0.027s)
[21:24:55.936][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 64.83%, 0.90ms avg, 3886 calls (total: 3.496s)
[21:24:55.936][INFO]             sort particles into dense cell grid: 3.54%, 0.03ms avg, 3886 calls (total: 0.124s)
[21:24:55.936][INFO]             collect particle neighbors: 96.28%, 0.87ms avg, 3886 calls (total: 3.366s)
[21:24:55.936][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 32.28%, 0.45ms avg, 3886 calls (total: 1.741s)
[21:24:55.936][INFO]           update global density values: 1.74%, 0.02ms avg, 3886 calls (total: 0.094s)
[21:24:55.936][INFO]       reconstruction: 77.53%, 1494.83ms avg, 1 call (total: 1.495s)
[21:24:55.936][INFO]         subdomain reconstruction (dense): ≈93.04%, 14.08ms avg, 1760 calls (total: 24.788s)
[21:24:55.936][INFO]           density grid loop (neon): 81.75%, 11.51ms avg, 1760 calls (total: 20.264s)
[21:24:55.936][INFO]           mc triangulation loop: 18.00%, 2.53ms avg, 1760 calls (total: 4.461s)
[21:24:55.936][INFO]         subdomain reconstruction (sparse): ≈6.96%, 0.87ms avg, 2126 calls (total: 1.854s)
[21:24:55.936][INFO]           density grid loop (sparse): 50.11%, 0.44ms avg, 2126 calls (total: 0.929s)
[21:24:55.936][INFO]           mc triangulation loop: 47.81%, 0.42ms avg, 2126 calls (total: 0.886s)
[21:24:55.936][INFO]       stitching: 2.46%, 47.36ms avg, 1 call (total: 0.047s)
[21:24:55.936][INFO]         surface patch offset scan: 0.08%, 0.04ms avg, 1 call (total: 0.000s)
[21:24:55.936][INFO]         copy interior verts/tris: 42.35%, 20.06ms avg, 1 call (total: 0.020s)
[21:24:55.936][INFO]         deduplicate exterior verts: 32.91%, 15.59ms avg, 1 call (total: 0.016s)
[21:24:55.936][INFO]         copy exterior tris: 13.03%, 6.17ms avg, 1 call (total: 0.006s)
[21:24:55.936][INFO]     postprocessing: 50.64%, 2391.71ms avg, 1 call (total: 2.392s)
[21:24:55.936][INFO]       marching_cubes_cleanup: 69.36%, 1658.90ms avg, 1 call (total: 1.659s)
[21:24:55.936][INFO]         determine nearest grid points: 0.49%, 8.08ms avg, 1 call (total: 0.008s)
[21:24:55.936][INFO]         mesh displacement: 99.51%, 1650.81ms avg, 1 call (total: 1.651s)
[21:24:55.936][INFO]           construct_half_edge_mesh: 35.96%, 593.56ms avg, 1 call (total: 0.594s)
[21:24:55.936][INFO]           mesh displacement iteration: 54.27%, 223.96ms avg, 4 calls (total: 0.896s)
[21:24:55.936][INFO]             find collapse candidates: 13.36%, 29.92ms avg, 4 calls (total: 0.120s)
[21:24:55.936][INFO]       initialize interpolator: 2.38%, 57.04ms avg, 1 call (total: 0.057s)
[21:24:55.936][INFO]         build sorted cell grid: 99.98%, 57.03ms avg, 1 call (total: 0.057s)
[21:24:55.936][INFO]       compute smoothing weights: 10.37%, 248.10ms avg, 1 call (total: 0.248s)
[21:24:55.936][INFO]         interpolate weighted neighbor counts: 98.79%, 245.10ms avg, 1 call (total: 0.245s)
[21:24:55.936][INFO]           interpolate_quantity_inplace: 100.00%, 245.10ms avg, 1 call (total: 0.245s)
[21:24:55.936][INFO]       mesh smoothing: 5.15%, 123.20ms avg, 1 call (total: 0.123s)
[21:24:55.936][INFO]         laplacian_smoothing: 99.97%, 123.16ms avg, 1 call (total: 0.123s)
[21:24:55.936][INFO]           laplacian_smoothing iter: 96.56%, 7.93ms avg, 15 calls (total: 0.119s)
[21:24:55.936][INFO]       compute normals: 5.13%, 122.76ms avg, 1 call (total: 0.123s)
[21:24:55.936][INFO]         mesh.par_vertex_normals: 33.20%, 40.76ms avg, 1 call (total: 0.041s)
[21:24:55.936][INFO]         par_laplacian_smoothing_normals_inplace: 63.36%, 77.78ms avg, 1 call (total: 0.078s)
[21:24:55.936][INFO]           smoothing iteration: 99.47%, 7.74ms avg, 10 calls (total: 0.077s)
[21:24:55.936][INFO]     write surface mesh to file: 7.47%, 352.60ms avg, 1 call (total: 0.353s)
[21:24:55.936][INFO]       write_vtk: 99.98%, 352.52ms avg, 1 call (total: 0.353s)
[21:24:55.937][INFO] Finished at 2026-12-04T21:24:55.936686+01:00.
```

</details>

## v0.15.0 development (weighted neighbor counts during the density computation)

Measured on 2026-12-04 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Compute weighted neighbor counts during the density computation" (the binary still reports version 0.14.2).
Total: **4.97 s** (median of 10 runs, range 4.90 s to 5.16 s).

Changes since the previous entry: the weighted neighbor counts for the smoothing weights are computed from the per-subdomain neighborhood lists during the density computation instead of requiring global neighborhood lists, which also reduces the peak memory usage from about 16.1 GB to 11.3 GB (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[21:02:22.915][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[21:02:22.915][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:02:22.915][INFO] Using single precision (f32) for surface reconstruction.
[21:02:22.915][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:02:22.963][INFO] Successfully read dataset with 13353401 particle positions.
[21:02:22.963][INFO] Vectorization enabled with support detected for NEON instructions.
[21:02:22.965][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:02:22.965][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[21:02:22.965][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[21:02:22.965][INFO] Number of subdomains: 642960 (94x45x152)
[21:02:22.965][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:02:22.965][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[21:02:22.965][INFO] Starting classification of particles into subdomains.
[21:02:23.023][INFO] Starting computation of global density vector.
[21:02:23.610][INFO] Largest subdomain has 29220 particles.
[21:02:23.610][INFO] Subdomains with 1461 or less particles will be considered sparse.
[21:02:23.610][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:02:25.070][INFO] Starting stitching of subdomain meshes to global mesh.
[21:02:25.117][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[21:02:25.121][INFO] Post-processing: Performing mesh cleanup
[21:02:26.817][INFO] Post-processing: Cleanup reduced number of vertices to 62.97% and number of triangles to 62.97% of original mesh.
[21:02:26.817][INFO] Post-processing: Initializing interpolator...
[21:02:26.817][INFO] Constructing global acceleration structure for SPH interpolation to 7733996 vertices...
[21:02:26.874][INFO] Post-processing: Computing smoothing weights...
[21:02:27.133][INFO] Post-processing: Smoothing mesh...
[21:02:27.258][INFO] Post-processing: Computing surface normals...
[21:02:27.258][INFO] Using area weighted triangle normals for surface normals
[21:02:27.291][INFO] Post-processing: Smoothing normals...
[21:02:27.519][INFO] Writing mesh with 7733996 vertices and 15462076 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:02:27.884][INFO] Successfully wrote mesh to file.
[21:02:27.884][INFO] Successfully finished processing all inputs.
[21:02:27.884][INFO] Timings:
[21:02:27.884][INFO] reconstruct subcommand: 100.00%, 4969.62ms avg, 1 call (total: 4.970s)
[21:02:27.884][INFO]   surface reconstruction: 100.00%, 4969.60ms avg, 1 call (total: 4.970s)
[21:02:27.884][INFO]     loading particle positions: 0.96%, 47.82ms avg, 1 call (total: 0.048s)
[21:02:27.885][INFO]     compute minimum enclosing aabb: 0.04%, 1.90ms avg, 1 call (total: 0.002s)
[21:02:27.885][INFO]     surface reconstruction subdomain-grid: 43.40%, 2156.93ms avg, 1 call (total: 2.157s)
[21:02:27.885][INFO]       decomposition: 2.72%, 58.59ms avg, 1 call (total: 0.059s)
[21:02:27.885][INFO]         classifying particles: 30.90%, 18.10ms avg, 1 call (total: 0.018s)
[21:02:27.885][INFO]         merging TL per cell particle counters: 0.67%, 0.39ms avg, 1 call (total: 0.000s)
[21:02:27.885][INFO]         initializing flat subdomain data and index mapping: 0.15%, 0.09ms avg, 1 call (total: 0.000s)
[21:02:27.885][INFO]         copying particles to subdomains: 57.33%, 33.59ms avg, 1 call (total: 0.034s)
[21:02:27.885][INFO]         sort subdomain particles: 10.89%, 6.38ms avg, 1 call (total: 0.006s)
[21:02:27.885][INFO]       compute_global_density_vector: 27.22%, 587.03ms avg, 1 call (total: 0.587s)
[21:02:27.885][INFO]         subdomain density computation: ≈100.00%, 2.58ms avg, 3886 calls (total: 10.035s)
[21:02:27.885][INFO]           collect subdomain data: 0.29%, 0.01ms avg, 3886 calls (total: 0.029s)
[21:02:27.885][INFO]           initialize particle filter: 0.26%, 0.01ms avg, 3886 calls (total: 0.026s)
[21:02:27.885][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 78.98%, 2.04ms avg, 3886 calls (total: 7.925s)
[21:02:27.885][INFO]             sort particles into dense cell grid: 1.62%, 0.03ms avg, 3886 calls (total: 0.128s)
[21:02:27.885][INFO]             collect particle neighbors: 98.30%, 2.00ms avg, 3886 calls (total: 7.790s)
[21:02:27.885][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 18.85%, 0.49ms avg, 3886 calls (total: 1.891s)
[21:02:27.885][INFO]           update global density values: 1.60%, 0.04ms avg, 3886 calls (total: 0.161s)
[21:02:27.885][INFO]       reconstruction: 67.68%, 1459.76ms avg, 1 call (total: 1.460s)
[21:02:27.885][INFO]         subdomain reconstruction (dense): ≈92.92%, 13.71ms avg, 1760 calls (total: 24.124s)
[21:02:27.885][INFO]           density grid loop (neon): 81.54%, 11.18ms avg, 1760 calls (total: 19.671s)
[21:02:27.885][INFO]           mc triangulation loop: 18.19%, 2.49ms avg, 1760 calls (total: 4.389s)
[21:02:27.885][INFO]         subdomain reconstruction (sparse): ≈7.08%, 0.86ms avg, 2126 calls (total: 1.837s)
[21:02:27.885][INFO]           density grid loop (sparse): 50.51%, 0.44ms avg, 2126 calls (total: 0.928s)
[21:02:27.885][INFO]           mc triangulation loop: 47.80%, 0.41ms avg, 2126 calls (total: 0.878s)
[21:02:27.885][INFO]       stitching: 2.15%, 46.38ms avg, 1 call (total: 0.046s)
[21:02:27.885][INFO]         surface patch offset scan: 0.08%, 0.04ms avg, 1 call (total: 0.000s)
[21:02:27.885][INFO]         copy interior verts/tris: 41.97%, 19.47ms avg, 1 call (total: 0.019s)
[21:02:27.885][INFO]         deduplicate exterior verts: 33.67%, 15.62ms avg, 1 call (total: 0.016s)
[21:02:27.885][INFO]         copy exterior tris: 12.90%, 5.98ms avg, 1 call (total: 0.006s)
[21:02:27.885][INFO]     postprocessing: 48.25%, 2397.72ms avg, 1 call (total: 2.398s)
[21:02:27.885][INFO]       marching_cubes_cleanup: 68.88%, 1651.61ms avg, 1 call (total: 1.652s)
[21:02:27.885][INFO]         determine nearest grid points: 0.47%, 7.82ms avg, 1 call (total: 0.008s)
[21:02:27.885][INFO]         mesh displacement: 99.53%, 1643.79ms avg, 1 call (total: 1.644s)
[21:02:27.885][INFO]           construct_half_edge_mesh: 36.26%, 596.01ms avg, 1 call (total: 0.596s)
[21:02:27.885][INFO]           mesh displacement iteration: 53.87%, 221.37ms avg, 4 calls (total: 0.885s)
[21:02:27.885][INFO]             find collapse candidates: 13.52%, 29.94ms avg, 4 calls (total: 0.120s)
[21:02:27.885][INFO]       initialize interpolator: 2.36%, 56.62ms avg, 1 call (total: 0.057s)
[21:02:27.885][INFO]         build sorted cell grid: 99.97%, 56.61ms avg, 1 call (total: 0.057s)
[21:02:27.885][INFO]       compute smoothing weights: 10.81%, 259.25ms avg, 1 call (total: 0.259s)
[21:02:27.885][INFO]         interpolate weighted neighbor counts: 99.00%, 256.66ms avg, 1 call (total: 0.257s)
[21:02:27.885][INFO]           interpolate_quantity_inplace: 100.00%, 256.66ms avg, 1 call (total: 0.257s)
[21:02:27.885][INFO]       mesh smoothing: 5.20%, 124.79ms avg, 1 call (total: 0.125s)
[21:02:27.885][INFO]         laplacian_smoothing: 99.96%, 124.74ms avg, 1 call (total: 0.125s)
[21:02:27.885][INFO]           laplacian_smoothing iter: 96.74%, 8.04ms avg, 15 calls (total: 0.121s)
[21:02:27.885][INFO]       compute normals: 4.77%, 114.33ms avg, 1 call (total: 0.114s)
[21:02:27.885][INFO]         mesh.par_vertex_normals: 29.35%, 33.56ms avg, 1 call (total: 0.034s)
[21:02:27.885][INFO]         par_laplacian_smoothing_normals_inplace: 66.93%, 76.52ms avg, 1 call (total: 0.077s)
[21:02:27.885][INFO]           smoothing iteration: 99.49%, 7.61ms avg, 10 calls (total: 0.076s)
[21:02:27.885][INFO]     write surface mesh to file: 7.35%, 365.17ms avg, 1 call (total: 0.365s)
[21:02:27.885][INFO]       write_vtk: 99.91%, 364.85ms avg, 1 call (total: 0.365s)
[21:02:27.885][INFO] Finished at 2026-12-04T21:02:27.885171+01:00.
```

</details>

## v0.15.0 development (faster mesh cleanup)

Measured on 2026-12-04 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up marching cubes mesh cleanup" (the binary still reports version 0.14.2).
Total: **5.61 s** (median of 10 runs, range 5.52 s to 5.82 s).

Changes since the previous entry: faster mesh cleanup (`marching_cubes_cleanup`) by skipping vertices that cannot be collapsed and cheaper half-edge mesh operations (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[21:25:06.080][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[21:25:06.080][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:25:06.080][INFO] Using single precision (f32) for surface reconstruction.
[21:25:06.080][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:25:06.128][INFO] Successfully read dataset with 13353401 particle positions.
[21:25:06.128][INFO] Vectorization enabled with support detected for NEON instructions.
[21:25:06.131][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:25:06.131][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[21:25:06.131][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[21:25:06.131][INFO] Number of subdomains: 642960 (94x45x152)
[21:25:06.131][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:25:06.131][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[21:25:06.131][INFO] Starting classification of particles into subdomains.
[21:25:06.189][INFO] Starting computation of global density vector.
[21:25:07.091][INFO] Largest subdomain has 29220 particles.
[21:25:07.091][INFO] Subdomains with 1461 or less particles will be considered sparse.
[21:25:07.091][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:25:08.536][INFO] Starting stitching of subdomain meshes to global mesh.
[21:25:08.584][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[21:25:08.584][INFO] Post-processing: Performing mesh cleanup
[21:25:10.299][INFO] Post-processing: Cleanup reduced number of vertices to 62.97% and number of triangles to 62.97% of original mesh.
[21:25:10.299][INFO] Post-processing: Initializing interpolator...
[21:25:10.299][INFO] Constructing global acceleration structure for SPH interpolation to 7733996 vertices...
[21:25:10.357][INFO] Post-processing: Computing smoothing weights...
[21:25:10.667][INFO] Post-processing: Smoothing mesh...
[21:25:10.792][INFO] Post-processing: Computing surface normals...
[21:25:10.792][INFO] Using area weighted triangle normals for surface normals
[21:25:10.835][INFO] Post-processing: Smoothing normals...
[21:25:11.073][INFO] Writing mesh with 7733996 vertices and 15462076 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:25:11.438][INFO] Successfully wrote mesh to file.
[21:25:11.694][INFO] Successfully finished processing all inputs.
[21:25:11.694][INFO] Timings:
[21:25:11.694][INFO] reconstruct subcommand: 100.00%, 5613.28ms avg, 1 call (total: 5.613s)
[21:25:11.694][INFO]   surface reconstruction: 100.00%, 5613.22ms avg, 1 call (total: 5.613s)
[21:25:11.694][INFO]     loading particle positions: 0.85%, 47.83ms avg, 1 call (total: 0.048s)
[21:25:11.694][INFO]     compute minimum enclosing aabb: 0.05%, 2.65ms avg, 1 call (total: 0.003s)
[21:25:11.694][INFO]     surface reconstruction subdomain-grid: 43.71%, 2453.36ms avg, 1 call (total: 2.453s)
[21:25:11.694][INFO]       decomposition: 2.36%, 57.96ms avg, 1 call (total: 0.058s)
[21:25:11.694][INFO]         classifying particles: 30.82%, 17.86ms avg, 1 call (total: 0.018s)
[21:25:11.694][INFO]         merging TL per cell particle counters: 0.67%, 0.39ms avg, 1 call (total: 0.000s)
[21:25:11.694][INFO]         initializing flat subdomain data and index mapping: 0.16%, 0.10ms avg, 1 call (total: 0.000s)
[21:25:11.694][INFO]         copying particles to subdomains: 56.98%, 33.03ms avg, 1 call (total: 0.033s)
[21:25:11.694][INFO]         sort subdomain particles: 11.32%, 6.56ms avg, 1 call (total: 0.007s)
[21:25:11.694][INFO]       compute_global_density_vector: 36.75%, 901.72ms avg, 1 call (total: 0.902s)
[21:25:11.694][INFO]         subdomain density computation: ≈100.00%, 4.06ms avg, 3886 calls (total: 15.782s)
[21:25:11.694][INFO]           collect subdomain data: 0.20%, 0.01ms avg, 3886 calls (total: 0.032s)
[21:25:11.694][INFO]           initialize particle filter: 0.16%, 0.01ms avg, 3886 calls (total: 0.025s)
[21:25:11.694][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 47.34%, 1.92ms avg, 3886 calls (total: 7.471s)
[21:25:11.694][INFO]             sort particles into dense cell grid: 1.75%, 0.03ms avg, 3886 calls (total: 0.131s)
[21:25:11.694][INFO]             collect particle neighbors: 98.16%, 1.89ms avg, 3886 calls (total: 7.333s)
[21:25:11.694][INFO]           sequential_compute_particle_densities_filtered: 10.10%, 0.41ms avg, 3886 calls (total: 1.594s)
[21:25:11.694][INFO]           update global density values: 0.23%, 0.01ms avg, 3886 calls (total: 0.037s)
[21:25:11.694][INFO]           update global neighbor list: 41.93%, 1.70ms avg, 3886 calls (total: 6.617s)
[21:25:11.694][INFO]       reconstruction: 58.93%, 1445.76ms avg, 1 call (total: 1.446s)
[21:25:11.694][INFO]         subdomain reconstruction (dense): ≈92.95%, 13.61ms avg, 1760 calls (total: 23.961s)
[21:25:11.694][INFO]           density grid loop (neon): 81.19%, 11.05ms avg, 1760 calls (total: 19.454s)
[21:25:11.694][INFO]           mc triangulation loop: 18.54%, 2.52ms avg, 1760 calls (total: 4.443s)
[21:25:11.694][INFO]         subdomain reconstruction (sparse): ≈7.05%, 0.85ms avg, 2126 calls (total: 1.816s)
[21:25:11.694][INFO]           density grid loop (sparse): 50.35%, 0.43ms avg, 2126 calls (total: 0.914s)
[21:25:11.694][INFO]           mc triangulation loop: 48.07%, 0.41ms avg, 2126 calls (total: 0.873s)
[21:25:11.694][INFO]       stitching: 1.91%, 46.82ms avg, 1 call (total: 0.047s)
[21:25:11.694][INFO]         surface patch offset scan: 0.07%, 0.03ms avg, 1 call (total: 0.000s)
[21:25:11.694][INFO]         copy interior verts/tris: 44.32%, 20.75ms avg, 1 call (total: 0.021s)
[21:25:11.694][INFO]         deduplicate exterior verts: 32.71%, 15.32ms avg, 1 call (total: 0.015s)
[21:25:11.694][INFO]         copy exterior tris: 13.10%, 6.13ms avg, 1 call (total: 0.006s)
[21:25:11.694][INFO]     postprocessing: 44.33%, 2488.50ms avg, 1 call (total: 2.488s)
[21:25:11.694][INFO]       marching_cubes_cleanup: 67.18%, 1671.89ms avg, 1 call (total: 1.672s)
[21:25:11.694][INFO]         determine nearest grid points: 0.47%, 7.87ms avg, 1 call (total: 0.008s)
[21:25:11.694][INFO]         mesh displacement: 99.53%, 1664.02ms avg, 1 call (total: 1.664s)
[21:25:11.694][INFO]           construct_half_edge_mesh: 35.81%, 595.81ms avg, 1 call (total: 0.596s)
[21:25:11.694][INFO]           mesh displacement iteration: 54.18%, 225.40ms avg, 4 calls (total: 0.902s)
[21:25:11.694][INFO]             find collapse candidates: 13.27%, 29.92ms avg, 4 calls (total: 0.120s)
[21:25:11.694][INFO]       initialize interpolator: 2.33%, 57.93ms avg, 1 call (total: 0.058s)
[21:25:11.694][INFO]         build sorted cell grid: 99.97%, 57.91ms avg, 1 call (total: 0.058s)
[21:25:11.694][INFO]       compute smoothing weights: 12.43%, 309.37ms avg, 1 call (total: 0.309s)
[21:25:11.694][INFO]         interpolate weighted neighbor counts: 86.79%, 268.50ms avg, 1 call (total: 0.269s)
[21:25:11.694][INFO]           interpolate_quantity_inplace: 100.00%, 268.50ms avg, 1 call (total: 0.268s)
[21:25:11.694][INFO]       mesh smoothing: 5.04%, 125.50ms avg, 1 call (total: 0.125s)
[21:25:11.694][INFO]         laplacian_smoothing: 99.97%, 125.46ms avg, 1 call (total: 0.125s)
[21:25:11.694][INFO]           laplacian_smoothing iter: 96.51%, 8.07ms avg, 15 calls (total: 0.121s)
[21:25:11.694][INFO]       compute normals: 5.00%, 124.54ms avg, 1 call (total: 0.125s)
[21:25:11.694][INFO]         mesh.par_vertex_normals: 34.07%, 42.44ms avg, 1 call (total: 0.042s)
[21:25:11.694][INFO]         par_laplacian_smoothing_normals_inplace: 63.49%, 79.07ms avg, 1 call (total: 0.079s)
[21:25:11.694][INFO]           smoothing iteration: 99.35%, 7.86ms avg, 10 calls (total: 0.079s)
[21:25:11.694][INFO]     write surface mesh to file: 6.51%, 365.63ms avg, 1 call (total: 0.366s)
[21:25:11.694][INFO]       write_vtk: 99.93%, 365.36ms avg, 1 call (total: 0.365s)
[21:25:11.694][INFO] Finished at 2026-12-04T21:25:11.694312+01:00.
```

</details>

## v0.15.0 development (sorted cell grid for SPH interpolation)

Measured on 2026-12-04 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Replace R-tree in SphInterpolator by a sorted cell grid" (the binary still reports version 0.14.2).
Total: **8.24 s** (median of 10 runs, range 8.08 s to 8.42 s).

Changes since the previous entry: a sorted cell grid instead of an R-tree for the SPH interpolation (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[21:02:38.919][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[21:02:38.919][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:02:38.919][INFO] Using single precision (f32) for surface reconstruction.
[21:02:38.919][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:02:38.967][INFO] Successfully read dataset with 13353401 particle positions.
[21:02:38.967][INFO] Vectorization enabled with support detected for NEON instructions.
[21:02:38.969][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:02:38.969][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[21:02:38.969][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[21:02:38.969][INFO] Number of subdomains: 642960 (94x45x152)
[21:02:38.969][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:02:38.969][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[21:02:38.969][INFO] Starting classification of particles into subdomains.
[21:02:39.026][INFO] Starting computation of global density vector.
[21:02:39.931][INFO] Largest subdomain has 29220 particles.
[21:02:39.931][INFO] Subdomains with 1461 or less particles will be considered sparse.
[21:02:39.931][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:02:41.366][INFO] Starting stitching of subdomain meshes to global mesh.
[21:02:41.411][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[21:02:41.411][INFO] Post-processing: Performing mesh cleanup
[21:02:45.858][INFO] Post-processing: Cleanup reduced number of vertices to 62.97% and number of triangles to 62.97% of original mesh.
[21:02:45.858][INFO] Post-processing: Initializing interpolator...
[21:02:45.858][INFO] Constructing global acceleration structure for SPH interpolation to 7733996 vertices...
[21:02:45.913][INFO] Post-processing: Computing smoothing weights...
[21:02:46.217][INFO] Post-processing: Smoothing mesh...
[21:02:46.328][INFO] Post-processing: Computing surface normals...
[21:02:46.328][INFO] Using area weighted triangle normals for surface normals
[21:02:46.364][INFO] Post-processing: Smoothing normals...
[21:02:46.558][INFO] Writing mesh with 7733996 vertices and 15462076 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:02:46.910][INFO] Successfully wrote mesh to file.
[21:02:47.161][INFO] Successfully finished processing all inputs.
[21:02:47.161][INFO] Timings:
[21:02:47.166][INFO] reconstruct subcommand: 100.00%, 8241.46ms avg, 1 call (total: 8.241s)
[21:02:47.166][INFO]   surface reconstruction: 100.00%, 8241.39ms avg, 1 call (total: 8.241s)
[21:02:47.166][INFO]     loading particle positions: 0.58%, 47.95ms avg, 1 call (total: 0.048s)
[21:02:47.166][INFO]     compute minimum enclosing aabb: 0.03%, 2.16ms avg, 1 call (total: 0.002s)
[21:02:47.166][INFO]     surface reconstruction subdomain-grid: 29.63%, 2441.99ms avg, 1 call (total: 2.442s)
[21:02:47.166][INFO]       decomposition: 2.33%, 57.00ms avg, 1 call (total: 0.057s)
[21:02:47.166][INFO]         classifying particles: 30.96%, 17.65ms avg, 1 call (total: 0.018s)
[21:02:47.166][INFO]         merging TL per cell particle counters: 0.58%, 0.33ms avg, 1 call (total: 0.000s)
[21:02:47.166][INFO]         initializing flat subdomain data and index mapping: 0.16%, 0.09ms avg, 1 call (total: 0.000s)
[21:02:47.166][INFO]         copying particles to subdomains: 57.04%, 32.52ms avg, 1 call (total: 0.033s)
[21:02:47.166][INFO]         sort subdomain particles: 11.21%, 6.39ms avg, 1 call (total: 0.006s)
[21:02:47.166][INFO]       compute_global_density_vector: 37.04%, 904.53ms avg, 1 call (total: 0.905s)
[21:02:47.166][INFO]         subdomain density computation: ≈100.00%, 4.06ms avg, 3886 calls (total: 15.782s)
[21:02:47.166][INFO]           collect subdomain data: 0.20%, 0.01ms avg, 3886 calls (total: 0.032s)
[21:02:47.166][INFO]           initialize particle filter: 0.16%, 0.01ms avg, 3886 calls (total: 0.025s)
[21:02:47.166][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 47.51%, 1.93ms avg, 3886 calls (total: 7.498s)
[21:02:47.166][INFO]             sort particles into dense cell grid: 1.75%, 0.03ms avg, 3886 calls (total: 0.131s)
[21:02:47.166][INFO]             collect particle neighbors: 98.16%, 1.89ms avg, 3886 calls (total: 7.360s)
[21:02:47.166][INFO]           sequential_compute_particle_densities_filtered: 10.14%, 0.41ms avg, 3886 calls (total: 1.600s)
[21:02:47.166][INFO]           update global density values: 0.24%, 0.01ms avg, 3886 calls (total: 0.038s)
[21:02:47.166][INFO]           update global neighbor list: 41.71%, 1.69ms avg, 3886 calls (total: 6.584s)
[21:02:47.166][INFO]       reconstruction: 58.77%, 1435.23ms avg, 1 call (total: 1.435s)
[21:02:47.166][INFO]         subdomain reconstruction (dense): ≈92.87%, 13.52ms avg, 1760 calls (total: 23.790s)
[21:02:47.166][INFO]           density grid loop (neon): 81.48%, 11.01ms avg, 1760 calls (total: 19.385s)
[21:02:47.166][INFO]           mc triangulation loop: 18.25%, 2.47ms avg, 1760 calls (total: 4.342s)
[21:02:47.166][INFO]         subdomain reconstruction (sparse): ≈7.13%, 0.86ms avg, 2126 calls (total: 1.827s)
[21:02:47.166][INFO]           density grid loop (sparse): 50.25%, 0.43ms avg, 2126 calls (total: 0.918s)
[21:02:47.166][INFO]           mc triangulation loop: 47.66%, 0.41ms avg, 2126 calls (total: 0.871s)
[21:02:47.166][INFO]       stitching: 1.81%, 44.20ms avg, 1 call (total: 0.044s)
[21:02:47.166][INFO]         surface patch offset scan: 0.08%, 0.03ms avg, 1 call (total: 0.000s)
[21:02:47.166][INFO]         copy interior verts/tris: 39.80%, 17.59ms avg, 1 call (total: 0.018s)
[21:02:47.166][INFO]         deduplicate exterior verts: 35.16%, 15.54ms avg, 1 call (total: 0.016s)
[21:02:47.166][INFO]         copy exterior tris: 13.88%, 6.14ms avg, 1 call (total: 0.006s)
[21:02:47.166][INFO]     postprocessing: 62.45%, 5146.71ms avg, 1 call (total: 5.147s)
[21:02:47.166][INFO]       marching_cubes_cleanup: 85.57%, 4403.83ms avg, 1 call (total: 4.404s)
[21:02:47.166][INFO]         determine nearest grid points: 0.18%, 7.82ms avg, 1 call (total: 0.008s)
[21:02:47.166][INFO]         mesh displacement: 99.82%, 4396.02ms avg, 1 call (total: 4.396s)
[21:02:47.166][INFO]           construct_half_edge_mesh: 23.11%, 1015.75ms avg, 1 call (total: 1.016s)
[21:02:47.166][INFO]           mesh displacement iteration: 68.52%, 753.09ms avg, 4 calls (total: 3.012s)
[21:02:47.166][INFO]       initialize interpolator: 1.07%, 55.23ms avg, 1 call (total: 0.055s)
[21:02:47.166][INFO]         build sorted cell grid: 99.98%, 55.22ms avg, 1 call (total: 0.055s)
[21:02:47.166][INFO]       compute smoothing weights: 5.92%, 304.43ms avg, 1 call (total: 0.304s)
[21:02:47.166][INFO]         interpolate weighted neighbor counts: 86.83%, 264.33ms avg, 1 call (total: 0.264s)
[21:02:47.166][INFO]           interpolate_quantity_inplace: 99.99%, 264.31ms avg, 1 call (total: 0.264s)
[21:02:47.166][INFO]       mesh smoothing: 2.14%, 110.05ms avg, 1 call (total: 0.110s)
[21:02:47.166][INFO]         laplacian_smoothing: 99.96%, 110.01ms avg, 1 call (total: 0.110s)
[21:02:47.166][INFO]           laplacian_smoothing iter: 97.45%, 7.15ms avg, 15 calls (total: 0.107s)
[21:02:47.166][INFO]       compute normals: 2.13%, 109.77ms avg, 1 call (total: 0.110s)
[21:02:47.166][INFO]         mesh.par_vertex_normals: 33.09%, 36.33ms avg, 1 call (total: 0.036s)
[21:02:47.166][INFO]         par_laplacian_smoothing_normals_inplace: 64.30%, 70.59ms avg, 1 call (total: 0.071s)
[21:02:47.166][INFO]           smoothing iteration: 99.43%, 7.02ms avg, 10 calls (total: 0.070s)
[21:02:47.166][INFO]     write surface mesh to file: 4.27%, 352.23ms avg, 1 call (total: 0.352s)
[21:02:47.166][INFO]       write_vtk: 99.98%, 352.16ms avg, 1 call (total: 0.352s)
[21:02:47.166][INFO] Finished at 2026-12-04T21:02:47.166518+01:00.
```

</details>

## v0.15.0 development (before the SphInterpolator change)

Measured on 2026-12-04 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up stitching of subdomain meshes" (the binary still reports version 0.14.2).
Total: **11.05 s** (median of 10 runs, range 10.87 s to 11.41 s).

Changes since the previous entry: faster neighborhood search, NEON level-set evaluation and stitching in the subdomain-grid reconstruction (see [CHANGELOG](CHANGELOG.md)).
With these settings, the total time is dominated by the post-processing, in particular by the mesh cleanup and by building the R-tree for the SPH interpolation.

<details>
<summary>Full log</summary>

```
[21:18:08.584][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[21:18:08.585][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:18:08.585][INFO] Using single precision (f32) for surface reconstruction.
[21:18:08.585][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:18:08.632][INFO] Successfully read dataset with 13353401 particle positions.
[21:18:08.632][INFO] Vectorization enabled with support detected for NEON instructions.
[21:18:08.635][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:18:08.635][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[21:18:08.635][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[21:18:08.635][INFO] Number of subdomains: 642960 (94x45x152)
[21:18:08.635][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:18:08.635][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[21:18:08.635][INFO] Starting classification of particles into subdomains.
[21:18:08.692][INFO] Starting computation of global density vector.
[21:18:09.593][INFO] Largest subdomain has 29220 particles.
[21:18:09.593][INFO] Subdomains with 1461 or less particles will be considered sparse.
[21:18:09.593][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:18:10.994][INFO] Starting stitching of subdomain meshes to global mesh.
[21:18:11.040][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[21:18:11.040][INFO] Post-processing: Performing mesh cleanup
[21:18:15.543][INFO] Post-processing: Cleanup reduced number of vertices to 62.97% and number of triangles to 62.97% of original mesh.
[21:18:15.543][INFO] Post-processing: Initializing interpolator...
[21:18:15.543][INFO] Constructing global acceleration structure for SPH interpolation to 7733996 vertices...
[21:18:17.970][INFO] Post-processing: Computing smoothing weights...
[21:18:18.607][INFO] Post-processing: Smoothing mesh...
[21:18:18.723][INFO] Post-processing: Computing surface normals...
[21:18:18.723][INFO] Using area weighted triangle normals for surface normals
[21:18:18.761][INFO] Post-processing: Smoothing normals...
[21:18:19.049][INFO] Writing mesh with 7733996 vertices and 15462076 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:18:19.404][INFO] Successfully wrote mesh to file.
[21:18:19.610][INFO] Successfully finished processing all inputs.
[21:18:19.610][INFO] Timings:
[21:18:19.615][INFO] reconstruct subcommand: 100.00%, 11025.24ms avg, 1 call (total: 11.025s)
[21:18:19.615][INFO]   surface reconstruction: 100.00%, 11025.18ms avg, 1 call (total: 11.025s)
[21:18:19.615][INFO]     loading particle positions: 0.43%, 47.75ms avg, 1 call (total: 0.048s)
[21:18:19.615][INFO]     compute minimum enclosing aabb: 0.02%, 2.29ms avg, 1 call (total: 0.002s)
[21:18:19.615][INFO]     surface reconstruction subdomain-grid: 21.82%, 2405.56ms avg, 1 call (total: 2.406s)
[21:18:19.615][INFO]       decomposition: 2.38%, 57.33ms avg, 1 call (total: 0.057s)
[21:18:19.615][INFO]         classifying particles: 30.65%, 17.58ms avg, 1 call (total: 0.018s)
[21:18:19.615][INFO]         merging TL per cell particle counters: 0.61%, 0.35ms avg, 1 call (total: 0.000s)
[21:18:19.615][INFO]         initializing flat subdomain data and index mapping: 0.16%, 0.09ms avg, 1 call (total: 0.000s)
[21:18:19.615][INFO]         copying particles to subdomains: 57.56%, 33.00ms avg, 1 call (total: 0.033s)
[21:18:19.615][INFO]         sort subdomain particles: 10.96%, 6.28ms avg, 1 call (total: 0.006s)
[21:18:19.615][INFO]       compute_global_density_vector: 37.45%, 900.88ms avg, 1 call (total: 0.901s)
[21:18:19.615][INFO]         subdomain density computation: ≈100.00%, 4.06ms avg, 3886 calls (total: 15.774s)
[21:18:19.615][INFO]           collect subdomain data: 0.20%, 0.01ms avg, 3886 calls (total: 0.032s)
[21:18:19.615][INFO]           initialize particle filter: 0.16%, 0.01ms avg, 3886 calls (total: 0.025s)
[21:18:19.615][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 46.14%, 1.87ms avg, 3886 calls (total: 7.278s)
[21:18:19.615][INFO]             sort particles into dense cell grid: 1.78%, 0.03ms avg, 3886 calls (total: 0.130s)
[21:18:19.615][INFO]             collect particle neighbors: 98.12%, 1.84ms avg, 3886 calls (total: 7.141s)
[21:18:19.615][INFO]           sequential_compute_particle_densities_filtered: 9.71%, 0.39ms avg, 3886 calls (total: 1.532s)
[21:18:19.615][INFO]           update global density values: 0.23%, 0.01ms avg, 3886 calls (total: 0.036s)
[21:18:19.615][INFO]           update global neighbor list: 43.53%, 1.77ms avg, 3886 calls (total: 6.867s)
[21:18:19.615][INFO]       reconstruction: 58.25%, 1401.27ms avg, 1 call (total: 1.401s)
[21:18:19.615][INFO]         subdomain reconstruction (dense): ≈93.06%, 13.21ms avg, 1760 calls (total: 23.252s)
[21:18:19.615][INFO]           density grid loop (neon): 81.86%, 10.82ms avg, 1760 calls (total: 19.035s)
[21:18:19.615][INFO]           mc triangulation loop: 17.87%, 2.36ms avg, 1760 calls (total: 4.155s)
[21:18:19.615][INFO]         subdomain reconstruction (sparse): ≈6.94%, 0.82ms avg, 2126 calls (total: 1.735s)
[21:18:19.615][INFO]           density grid loop (sparse): 50.39%, 0.41ms avg, 2126 calls (total: 0.874s)
[21:18:19.615][INFO]           mc triangulation loop: 48.10%, 0.39ms avg, 2126 calls (total: 0.835s)
[21:18:19.615][INFO]       stitching: 1.87%, 45.02ms avg, 1 call (total: 0.045s)
[21:18:19.615][INFO]         surface patch offset scan: 0.08%, 0.04ms avg, 1 call (total: 0.000s)
[21:18:19.615][INFO]         copy interior verts/tris: 40.45%, 18.21ms avg, 1 call (total: 0.018s)
[21:18:19.615][INFO]         deduplicate exterior verts: 35.46%, 15.96ms avg, 1 call (total: 0.016s)
[21:18:19.615][INFO]         copy exterior tris: 13.63%, 6.14ms avg, 1 call (total: 0.006s)
[21:18:19.615][INFO]     postprocessing: 72.64%, 8009.11ms avg, 1 call (total: 8.009s)
[21:18:19.615][INFO]       marching_cubes_cleanup: 55.69%, 4459.99ms avg, 1 call (total: 4.460s)
[21:18:19.615][INFO]         determine nearest grid points: 0.18%, 7.85ms avg, 1 call (total: 0.008s)
[21:18:19.615][INFO]         mesh displacement: 99.82%, 4452.15ms avg, 1 call (total: 4.452s)
[21:18:19.615][INFO]           construct_half_edge_mesh: 22.73%, 1012.18ms avg, 1 call (total: 1.012s)
[21:18:19.615][INFO]           mesh displacement iteration: 68.96%, 767.50ms avg, 4 calls (total: 3.070s)
[21:18:19.615][INFO]       initialize interpolator: 30.30%, 2427.13ms avg, 1 call (total: 2.427s)
[21:18:19.615][INFO]         build R-tree: 99.46%, 2414.14ms avg, 1 call (total: 2.414s)
[21:18:19.615][INFO]       compute smoothing weights: 7.94%, 636.11ms avg, 1 call (total: 0.636s)
[21:18:19.615][INFO]         interpolate weighted neighbor counts: 93.72%, 596.19ms avg, 1 call (total: 0.596s)
[21:18:19.615][INFO]           interpolate_quantity_inplace: 100.00%, 596.17ms avg, 1 call (total: 0.596s)
[21:18:19.615][INFO]       mesh smoothing: 1.46%, 116.57ms avg, 1 call (total: 0.117s)
[21:18:19.615][INFO]         laplacian_smoothing: 99.95%, 116.51ms avg, 1 call (total: 0.117s)
[21:18:19.615][INFO]           laplacian_smoothing iter: 93.49%, 7.26ms avg, 15 calls (total: 0.109s)
[21:18:19.615][INFO]       compute normals: 1.41%, 112.53ms avg, 1 call (total: 0.113s)
[21:18:19.615][INFO]         mesh.par_vertex_normals: 33.55%, 37.76ms avg, 1 call (total: 0.038s)
[21:18:19.615][INFO]         par_laplacian_smoothing_normals_inplace: 64.03%, 72.06ms avg, 1 call (total: 0.072s)
[21:18:19.615][INFO]           smoothing iteration: 99.46%, 7.17ms avg, 10 calls (total: 0.072s)
[21:18:19.615][INFO]     write surface mesh to file: 3.22%, 355.07ms avg, 1 call (total: 0.355s)
[21:18:19.615][INFO]       write_vtk: 99.98%, 354.99ms avg, 1 call (total: 0.355s)
[21:18:19.616][INFO] Finished at 2026-12-04T21:18:19.615446+01:00.
```

</details>

## v0.14.2

Measured on 2026-12-04 on an Apple M5 Pro (18 cores, macOS 27.2).
Total: **11.43 s** (median of 10 runs, range 11.27 s to 11.74 s).

<details>
<summary>Full log</summary>

```
[21:18:50.787][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[21:18:50.787][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:18:50.787][INFO] Using single precision (f32) for surface reconstruction.
[21:18:50.787][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:18:50.834][INFO] Successfully read dataset with 13353401 particle positions.
[21:18:50.834][INFO] Vectorization enabled with support detected for NEON instructions.
[21:18:50.836][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:18:50.836][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[21:18:50.836][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[21:18:50.836][INFO] Number of subdomains: 642960 (94x45x152)
[21:18:50.836][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:18:50.836][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[21:18:50.836][INFO] Starting classification of particles into subdomains.
[21:18:50.892][INFO] Starting computation of global density vector.
[21:18:51.837][INFO] Largest subdomain has 29220 particles.
[21:18:51.837][INFO] Subdomains with 1461 or less particles will be considered sparse.
[21:18:51.837][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:18:53.466][INFO] Starting stitching of subdomain meshes to global mesh.
[21:18:53.609][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[21:18:53.610][INFO] Post-processing: Performing mesh cleanup
[21:18:58.093][INFO] Post-processing: Cleanup reduced number of vertices to 62.97% and number of triangles to 62.97% of original mesh.
[21:18:58.093][INFO] Post-processing: Initializing interpolator...
[21:18:58.093][INFO] Constructing global acceleration structure for SPH interpolation to 7733996 vertices...
[21:19:00.514][INFO] Post-processing: Computing smoothing weights...
[21:19:01.154][INFO] Post-processing: Smoothing mesh...
[21:19:01.270][INFO] Post-processing: Computing surface normals...
[21:19:01.270][INFO] Using area weighted triangle normals for surface normals
[21:19:01.312][INFO] Post-processing: Smoothing normals...
[21:19:01.604][INFO] Writing mesh with 7733996 vertices and 15462076 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:19:01.963][INFO] Successfully wrote mesh to file.
[21:19:02.191][INFO] Successfully finished processing all inputs.
[21:19:02.191][INFO] Timings:
[21:19:02.191][INFO] reconstruct subcommand: 100.00%, 11404.48ms avg, 1 call (total: 11.404s)
[21:19:02.191][INFO]   surface reconstruction: 100.00%, 11404.40ms avg, 1 call (total: 11.404s)
[21:19:02.191][INFO]     loading particle positions: 0.42%, 47.64ms avg, 1 call (total: 0.048s)
[21:19:02.191][INFO]     compute minimum enclosing aabb: 0.02%, 1.89ms avg, 1 call (total: 0.002s)
[21:19:02.191][INFO]     surface reconstruction subdomain-grid: 24.32%, 2773.24ms avg, 1 call (total: 2.773s)
[21:19:02.191][INFO]       decomposition: 2.00%, 55.50ms avg, 1 call (total: 0.056s)
[21:19:02.191][INFO]         classifying particles: 32.21%, 17.88ms avg, 1 call (total: 0.018s)
[21:19:02.191][INFO]         merging TL per cell particle counters: 0.79%, 0.44ms avg, 1 call (total: 0.000s)
[21:19:02.191][INFO]         initializing flat subdomain data and index mapping: 0.16%, 0.09ms avg, 1 call (total: 0.000s)
[21:19:02.191][INFO]         copying particles to subdomains: 55.97%, 31.06ms avg, 1 call (total: 0.031s)
[21:19:02.191][INFO]         sort subdomain particles: 10.81%, 6.00ms avg, 1 call (total: 0.006s)
[21:19:02.191][INFO]       compute_global_density_vector: 34.09%, 945.26ms avg, 1 call (total: 0.945s)
[21:19:02.191][INFO]         subdomain density computation: ≈100.00%, 4.24ms avg, 3886 calls (total: 16.466s)
[21:19:02.191][INFO]           collect subdomain data: 0.18%, 0.01ms avg, 3886 calls (total: 0.030s)
[21:19:02.191][INFO]           initialize particle filter: 0.15%, 0.01ms avg, 3886 calls (total: 0.024s)
[21:19:02.191][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 65.10%, 2.76ms avg, 3886 calls (total: 10.720s)
[21:19:02.191][INFO]             sequential_generate_cell_to_particle_map_with_positions: 6.89%, 0.19ms avg, 3886 calls (total: 0.739s)
[21:19:02.191][INFO]             collect particle neighbors: 91.90%, 2.54ms avg, 3886 calls (total: 9.851s)
[21:19:02.191][INFO]           sequential_compute_particle_densities_filtered: 9.22%, 0.39ms avg, 3886 calls (total: 1.518s)
[21:19:02.191][INFO]           update global density values: 0.21%, 0.01ms avg, 3886 calls (total: 0.034s)
[21:19:02.191][INFO]           update global neighbor list: 25.11%, 1.06ms avg, 3886 calls (total: 4.135s)
[21:19:02.191][INFO]       reconstruction: 58.72%, 1628.56ms avg, 1 call (total: 1.629s)
[21:19:02.191][INFO]         subdomain reconstruction (dense): ≈93.71%, 15.45ms avg, 1760 calls (total: 27.184s)
[21:19:02.191][INFO]           density grid loop (neon): 83.75%, 12.94ms avg, 1760 calls (total: 22.766s)
[21:19:02.191][INFO]           mc triangulation loop: 16.01%, 2.47ms avg, 1760 calls (total: 4.353s)
[21:19:02.191][INFO]         subdomain reconstruction (sparse): ≈6.29%, 0.86ms avg, 2126 calls (total: 1.826s)
[21:19:02.191][INFO]           density grid loop (sparse): 50.63%, 0.43ms avg, 2126 calls (total: 0.924s)
[21:19:02.191][INFO]           mc triangulation loop: 47.80%, 0.41ms avg, 2126 calls (total: 0.873s)
[21:19:02.191][INFO]       stitching: 4.91%, 136.20ms avg, 1 call (total: 0.136s)
[21:19:02.192][INFO]         surface patch offset scan: 0.02%, 0.03ms avg, 1 call (total: 0.000s)
[21:19:02.192][INFO]         copy interior verts/tris and deduplicate exterior verts: 90.56%, 123.34ms avg, 1 call (total: 0.123s)
[21:19:02.192][INFO]     postprocessing: 70.09%, 7993.90ms avg, 1 call (total: 7.994s)
[21:19:02.192][INFO]       marching_cubes_cleanup: 55.20%, 4412.47ms avg, 1 call (total: 4.412s)
[21:19:02.192][INFO]         determine nearest grid points: 0.20%, 8.64ms avg, 1 call (total: 0.009s)
[21:19:02.192][INFO]         mesh displacement: 99.80%, 4403.83ms avg, 1 call (total: 4.404s)
[21:19:02.192][INFO]           construct_half_edge_mesh: 23.03%, 1014.06ms avg, 1 call (total: 1.014s)
[21:19:02.192][INFO]           mesh displacement iteration: 68.94%, 759.02ms avg, 4 calls (total: 3.036s)
[21:19:02.192][INFO]       initialize interpolator: 30.28%, 2420.31ms avg, 1 call (total: 2.420s)
[21:19:02.192][INFO]         build R-tree: 99.46%, 2407.32ms avg, 1 call (total: 2.407s)
[21:19:02.192][INFO]       compute smoothing weights: 8.01%, 640.42ms avg, 1 call (total: 0.640s)
[21:19:02.192][INFO]         interpolate weighted neighbor counts: 93.69%, 600.00ms avg, 1 call (total: 0.600s)
[21:19:02.192][INFO]           interpolate_quantity_inplace: 100.00%, 599.98ms avg, 1 call (total: 0.600s)
[21:19:02.192][INFO]       mesh smoothing: 1.44%, 115.44ms avg, 1 call (total: 0.115s)
[21:19:02.192][INFO]         laplacian_smoothing: 99.93%, 115.36ms avg, 1 call (total: 0.115s)
[21:19:02.192][INFO]           laplacian_smoothing iter: 93.47%, 7.19ms avg, 15 calls (total: 0.108s)
[21:19:02.192][INFO]       compute normals: 1.46%, 116.48ms avg, 1 call (total: 0.116s)
[21:19:02.192][INFO]         mesh.par_vertex_normals: 36.47%, 42.48ms avg, 1 call (total: 0.042s)
[21:19:02.192][INFO]         par_laplacian_smoothing_normals_inplace: 60.90%, 70.94ms avg, 1 call (total: 0.071s)
[21:19:02.192][INFO]           smoothing iteration: 99.45%, 7.06ms avg, 10 calls (total: 0.071s)
[21:19:02.192][INFO]     write surface mesh to file: 3.15%, 359.73ms avg, 1 call (total: 0.360s)
[21:19:02.192][INFO]       write_vtk: 99.96%, 359.59ms avg, 1 call (total: 0.360s)
[21:19:02.192][INFO] Finished at 2026-12-04T21:19:02.192132+01:00.
```

</details>
