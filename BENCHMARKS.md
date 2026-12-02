# Benchmark history

This file records full timing logs of the `splashsurf` CLI for a reference scene to track the performance across versions.
The newest entry is at the top.
For a shorter example of the surface reconstruction without post-processing see the [benchmark example](README.md#benchmark-example) in the README.

All entries use the "canyon" scene with 13353401 particles and the recommended post-processing settings from the [weighted surface smoothing](README.md#weighted-surface-smoothing) section:
```
splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=1.5 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
```

Notes:
 - The input data of the canyon scene is currently not publicly available.
 - The binaries are release builds (`cargo build --release`) without `-C target-cpu=native`.
 - Each entry shows the run with the median total time out of 5 runs. Timings of different machines are not comparable, so new entries should be measured on the same machine as the previous ones whenever possible (and old versions can be re-measured for a new machine).
 - To add a new entry, follow the corresponding step in the [release checklist](RELEASE_CHECKLIST.md).

## Unreleased (parallel mesh cleanup)

Measured on 2026-12-02 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Perform the collapses of the mesh cleanup in parallel" (the binary still reports version 0.14.2).
Total: **0.75 s** (median of 5 runs, range 0.73 s to 0.75 s).

Changes since the previous entry: the edge collapses of the mesh cleanup are performed in parallel in spatial blocks, plus bit-identical vertex positions on subdomain boundaries, deterministic area-weighted normals and the fixed `--subdomain-grid-auto-disable` flag (see [CHANGELOG](CHANGELOG.md)).
The runs were interleaved with runs of the previous commit, which took 0.85 s (median) in the same session.

<details>
<summary>Full log</summary>

```
[23:25:19.721][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[23:25:19.721][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=1.5 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[23:25:19.721][INFO] Using single precision (f32) for surface reconstruction.
[23:25:19.721][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[23:25:19.743][INFO] Successfully read dataset with 13353401 particle positions.
[23:25:19.743][INFO] Vectorization enabled with support detected for NEON instructions.
[23:25:19.744][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[23:25:19.744][INFO] Enabling decomposition: true. Max domain extent (4846) > cubes per subdomain + 20% (76)
[23:25:19.744][INFO] The ghost margin volume per subdomain is 42.38% of the subdomain volume
[23:25:19.744][INFO] The ghost margin per subdomain is 3.03 MC cells or 0.05 subdomains wide
[23:25:19.744][INFO] Number of subdomains: 82156 (47x23x76)
[23:25:19.744][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[23:25:19.744][INFO] Number of MC cells globally: 21536702464 (3008x1472x4864)
[23:25:19.744][INFO] Starting classification of particles into subdomains.
[23:25:19.772][INFO] Starting computation of global density vector.
[23:25:19.962][INFO] Largest subdomain has 167861 particles.
[23:25:19.962][INFO] Subdomains with 8393 or less particles will be considered sparse.
[23:25:19.962][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[23:25:20.196][INFO] Starting stitching of subdomain meshes to global mesh.
[23:25:20.211][INFO] Global mesh has 3037970 vertices and 6069264 triangles.
[23:25:20.216][INFO] Post-processing: Performing mesh cleanup
[23:25:20.339][INFO] Post-processing: Cleanup reduced number of vertices to 62.99% and number of triangles to 62.97% of original mesh.
[23:25:20.339][INFO] Post-processing: Initializing interpolator...
[23:25:20.339][INFO] Constructing global acceleration structure for SPH interpolation to 1913492 vertices...
[23:25:20.369][INFO] Post-processing: Computing smoothing weights...
[23:25:20.398][INFO] Post-processing: Smoothing mesh...
[23:25:20.412][INFO] Post-processing: Computing surface normals...
[23:25:20.413][INFO] Using area weighted triangle normals for surface normals
[23:25:20.421][INFO] Post-processing: Smoothing normals...
[23:25:20.432][INFO] Writing mesh with 1913492 vertices and 3821904 cells to "out/canyon_13353401_particles_surface.vtk"...
[23:25:20.469][INFO] Successfully wrote mesh to file.
[23:25:20.469][INFO] Successfully finished processing all inputs.
[23:25:20.469][INFO] Timings:
[23:25:20.469][INFO] reconstruct subcommand: 100.00%, 747.96ms avg, 1 call (total: 0.748s)
[23:25:20.469][INFO]   surface reconstruction: 99.99%, 747.92ms avg, 1 call (total: 0.748s)
[23:25:20.469][INFO]     loading particle positions: 2.93%, 21.88ms avg, 1 call (total: 0.022s)
[23:25:20.469][INFO]     compute minimum enclosing aabb: 0.18%, 1.31ms avg, 1 call (total: 0.001s)
[23:25:20.469][INFO]     surface reconstruction subdomain-grid: 63.02%, 471.34ms avg, 1 call (total: 0.471s)
[23:25:20.469][INFO]       decomposition: 5.88%, 27.70ms avg, 1 call (total: 0.028s)
[23:25:20.469][INFO]         classifying particles: 46.86%, 12.98ms avg, 1 call (total: 0.013s)
[23:25:20.469][INFO]         initializing flat subdomain data and index mapping: 0.87%, 0.24ms avg, 1 call (total: 0.000s)
[23:25:20.469][INFO]         copying particles to subdomains: 52.20%, 14.46ms avg, 1 call (total: 0.014s)
[23:25:20.469][INFO]       compute_global_density_vector: 40.36%, 190.22ms avg, 1 call (total: 0.190s)
[23:25:20.469][INFO]         subdomain density computation: ≈100.00%, 2.27ms avg, 1275 calls (total: 2.898s)
[23:25:20.469][INFO]           collect subdomain data: 0.78%, 0.02ms avg, 1275 calls (total: 0.023s)
[23:25:20.469][INFO]           initialize particle filter: 0.56%, 0.01ms avg, 1275 calls (total: 0.016s)
[23:25:20.469][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 78.81%, 1.79ms avg, 1275 calls (total: 2.284s)
[23:25:20.469][INFO]             sort particles into dense cell grid: 5.32%, 0.10ms avg, 1275 calls (total: 0.122s)
[23:25:20.469][INFO]             collect particle neighbors: 94.49%, 1.69ms avg, 1275 calls (total: 2.158s)
[23:25:20.469][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 17.44%, 0.40ms avg, 1275 calls (total: 0.505s)
[23:25:20.469][INFO]           update global density values: 2.34%, 0.05ms avg, 1275 calls (total: 0.068s)
[23:25:20.469][INFO]       reconstruction: 49.62%, 233.86ms avg, 1 call (total: 0.234s)
[23:25:20.469][INFO]         subdomain reconstruction (sparse): ≈18.56%, 0.76ms avg, 962 calls (total: 0.732s)
[23:25:20.469][INFO]           density grid loop (sparse): 52.72%, 0.40ms avg, 962 calls (total: 0.386s)
[23:25:20.469][INFO]           mc triangulation loop: 45.66%, 0.35ms avg, 962 calls (total: 0.334s)
[23:25:20.469][INFO]         subdomain reconstruction (dense): ≈81.44%, 10.26ms avg, 313 calls (total: 3.212s)
[23:25:20.469][INFO]           density grid loop (neon): 90.00%, 9.24ms avg, 313 calls (total: 2.891s)
[23:25:20.469][INFO]           mc triangulation loop: 9.17%, 0.94ms avg, 313 calls (total: 0.294s)
[23:25:20.469][INFO]       stitching: 3.15%, 14.83ms avg, 1 call (total: 0.015s)
[23:25:20.469][INFO]         surface patch offset scan: 0.08%, 0.01ms avg, 1 call (total: 0.000s)
[23:25:20.469][INFO]         copy interior verts/tris: 59.57%, 8.83ms avg, 1 call (total: 0.009s)
[23:25:20.469][INFO]         deduplicate exterior verts: 27.74%, 4.11ms avg, 1 call (total: 0.004s)
[23:25:20.469][INFO]         copy exterior tris: 11.84%, 1.76ms avg, 1 call (total: 0.002s)
[23:25:20.469][INFO]     postprocessing: 28.97%, 216.69ms avg, 1 call (total: 0.217s)
[23:25:20.469][INFO]       copy mesh for cleanup: 5.28%, 11.44ms avg, 1 call (total: 0.011s)
[23:25:20.469][INFO]       marching_cubes_cleanup: 51.74%, 112.12ms avg, 1 call (total: 0.112s)
[23:25:20.469][INFO]         determine nearest grid points: 1.43%, 1.60ms avg, 1 call (total: 0.002s)
[23:25:20.469][INFO]         mesh displacement: 98.19%, 110.08ms avg, 1 call (total: 0.110s)
[23:25:20.469][INFO]           construct_half_edge_mesh: 52.35%, 57.62ms avg, 1 call (total: 0.058s)
[23:25:20.469][INFO]             sort edges by vertex: 33.29%, 19.18ms avg, 1 call (total: 0.019s)
[23:25:20.469][INFO]             find opposite edges: 22.10%, 12.74ms avg, 1 call (total: 0.013s)
[23:25:20.469][INFO]             number half-edges: 27.42%, 15.80ms avg, 1 call (total: 0.016s)
[23:25:20.469][INFO]             create half-edges: 7.07%, 4.07ms avg, 1 call (total: 0.004s)
[23:25:20.469][INFO]             collect vertex connectivity: 10.11%, 5.82ms avg, 1 call (total: 0.006s)
[23:25:20.469][INFO]           mesh displacement iteration: 37.07%, 13.60ms avg, 3 calls (total: 0.041s)
[23:25:20.469][INFO]             find collapse candidates: 22.18%, 3.02ms avg, 3 calls (total: 0.009s)
[23:25:20.469][INFO]             grid point coordinates: 3.71%, 1.52ms avg, 1 call (total: 0.002s)
[23:25:20.469][INFO]             sort candidates into blocks: 5.52%, 2.25ms avg, 1 call (total: 0.002s)
[23:25:20.469][INFO]             parallel collapses: 62.13%, 25.35ms avg, 1 call (total: 0.025s)
[23:25:20.469][INFO]             sequential collapses: 6.42%, 0.87ms avg, 3 calls (total: 0.003s)
[23:25:20.469][INFO]           into_parts: 10.40%, 11.45ms avg, 1 call (total: 0.011s)
[23:25:20.469][INFO]       initialize interpolator: 13.82%, 29.95ms avg, 1 call (total: 0.030s)
[23:25:20.469][INFO]         build sorted cell grid: 99.95%, 29.94ms avg, 1 call (total: 0.030s)
[23:25:20.469][INFO]       compute smoothing weights: 13.20%, 28.61ms avg, 1 call (total: 0.029s)
[23:25:20.469][INFO]         interpolate weighted neighbor counts: 98.57%, 28.20ms avg, 1 call (total: 0.028s)
[23:25:20.469][INFO]           interpolate_quantity_inplace: 99.99%, 28.20ms avg, 1 call (total: 0.028s)
[23:25:20.469][INFO]       mesh smoothing: 6.73%, 14.59ms avg, 1 call (total: 0.015s)
[23:25:20.469][INFO]         laplacian_smoothing: 99.74%, 14.55ms avg, 1 call (total: 0.015s)
[23:25:20.469][INFO]           laplacian_smoothing iter: 93.40%, 0.91ms avg, 15 calls (total: 0.014s)
[23:25:20.469][INFO]       compute normals: 9.00%, 19.50ms avg, 1 call (total: 0.019s)
[23:25:20.469][INFO]         mesh.par_vertex_normals: 44.75%, 8.72ms avg, 1 call (total: 0.009s)
[23:25:20.469][INFO]         par_laplacian_smoothing_normals_inplace: 51.13%, 9.97ms avg, 1 call (total: 0.010s)
[23:25:20.469][INFO]           smoothing iteration: 98.96%, 0.99ms avg, 10 calls (total: 0.010s)
[23:25:20.469][INFO]     write surface mesh to file: 4.85%, 36.27ms avg, 1 call (total: 0.036s)
[23:25:20.469][INFO]       write_vtk: 99.81%, 36.20ms avg, 1 call (total: 0.036s)
[23:25:20.469][INFO]         convert to vtk data set: 16.91%, 6.12ms avg, 1 call (total: 0.006s)
[23:25:20.469][INFO]         encode vtk file: 42.78%, 15.49ms avg, 1 call (total: 0.015s)
[23:25:20.469][INFO]         write file: 40.22%, 14.56ms avg, 1 call (total: 0.015s)
[23:25:20.469][INFO] Finished at 2026-12-02T23:25:20.469797+01:00.
```

</details>

## Unreleased (faster subdomain decomposition)

Measured on 2026-12-02 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up the decomposition into subdomains" (the binary still reports version 0.14.2).
Total: **0.87 s** (median of 5 runs, range 0.86 s to 0.89 s).

Changes since the previous entry: faster decomposition of the particles into subdomains with dense per-chunk counters, and the subdomains are processed and stitched in a fixed order (see [CHANGELOG](CHANGELOG.md)).
The runs were interleaved with runs of the previous commit, which took 0.92 s (median) in the same session.

<details>
<summary>Full log</summary>

```
[20:34:37.205][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[20:34:37.206][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=1.5 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[20:34:37.206][INFO] Using single precision (f32) for surface reconstruction.
[20:34:37.206][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[20:34:37.227][INFO] Successfully read dataset with 13353401 particle positions.
[20:34:37.227][INFO] Vectorization enabled with support detected for NEON instructions.
[20:34:37.228][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[20:34:37.228][INFO] The ghost margin volume per subdomain is 42.38% of the subdomain volume
[20:34:37.228][INFO] The ghost margin per subdomain is 3.03 MC cells or 0.05 subdomains wide
[20:34:37.228][INFO] Number of subdomains: 82156 (47x23x76)
[20:34:37.229][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[20:34:37.229][INFO] Number of MC cells globally: 21536702464 (3008x1472x4864)
[20:34:37.229][INFO] Starting classification of particles into subdomains.
[20:34:37.257][INFO] Starting computation of global density vector.
[20:34:37.456][INFO] Largest subdomain has 167861 particles.
[20:34:37.456][INFO] Subdomains with 8393 or less particles will be considered sparse.
[20:34:37.456][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[20:34:37.693][INFO] Starting stitching of subdomain meshes to global mesh.
[20:34:37.708][INFO] Global mesh has 3037970 vertices and 6069264 triangles.
[20:34:37.713][INFO] Post-processing: Performing mesh cleanup
[20:34:37.950][INFO] Post-processing: Cleanup reduced number of vertices to 62.99% and number of triangles to 62.97% of original mesh.
[20:34:37.950][INFO] Post-processing: Initializing interpolator...
[20:34:37.950][INFO] Constructing global acceleration structure for SPH interpolation to 1913502 vertices...
[20:34:37.979][INFO] Post-processing: Computing smoothing weights...
[20:34:38.008][INFO] Post-processing: Smoothing mesh...
[20:34:38.023][INFO] Post-processing: Computing surface normals...
[20:34:38.023][INFO] Using area weighted triangle normals for surface normals
[20:34:38.032][INFO] Post-processing: Smoothing normals...
[20:34:38.042][INFO] Writing mesh with 1913502 vertices and 3821924 cells to "out/canyon_13353401_particles_surface.vtk"...
[20:34:38.076][INFO] Successfully wrote mesh to file.
[20:34:38.077][INFO] Successfully finished processing all inputs.
[20:34:38.077][INFO] Timings:
[20:34:38.077][INFO] reconstruct subcommand: 100.00%, 871.01ms avg, 1 call (total: 0.871s)
[20:34:38.077][INFO]   surface reconstruction: 99.99%, 870.96ms avg, 1 call (total: 0.871s)
[20:34:38.077][INFO]     loading particle positions: 2.48%, 21.60ms avg, 1 call (total: 0.022s)
[20:34:38.077][INFO]     compute minimum enclosing aabb: 0.15%, 1.27ms avg, 1 call (total: 0.001s)
[20:34:38.077][INFO]     surface reconstruction subdomain-grid: 55.64%, 484.57ms avg, 1 call (total: 0.485s)
[20:34:38.077][INFO]       decomposition: 5.89%, 28.52ms avg, 1 call (total: 0.029s)
[20:34:38.077][INFO]         classifying particles: 44.95%, 12.82ms avg, 1 call (total: 0.013s)
[20:34:38.077][INFO]         initializing flat subdomain data and index mapping: 0.80%, 0.23ms avg, 1 call (total: 0.000s)
[20:34:38.077][INFO]         copying particles to subdomains: 54.18%, 15.45ms avg, 1 call (total: 0.015s)
[20:34:38.077][INFO]       compute_global_density_vector: 40.97%, 198.55ms avg, 1 call (total: 0.199s)
[20:34:38.077][INFO]         subdomain density computation: ≈100.00%, 2.32ms avg, 1275 calls (total: 2.956s)
[20:34:38.077][INFO]           collect subdomain data: 0.73%, 0.02ms avg, 1275 calls (total: 0.022s)
[20:34:38.077][INFO]           initialize particle filter: 0.58%, 0.01ms avg, 1275 calls (total: 0.017s)
[20:34:38.077][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 78.86%, 1.83ms avg, 1275 calls (total: 2.331s)
[20:34:38.077][INFO]             sort particles into dense cell grid: 5.31%, 0.10ms avg, 1275 calls (total: 0.124s)
[20:34:38.077][INFO]             collect particle neighbors: 94.50%, 1.73ms avg, 1275 calls (total: 2.203s)
[20:34:38.077][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 17.45%, 0.40ms avg, 1275 calls (total: 0.516s)
[20:34:38.077][INFO]           update global density values: 2.29%, 0.05ms avg, 1275 calls (total: 0.068s)
[20:34:38.077][INFO]       reconstruction: 49.08%, 237.84ms avg, 1 call (total: 0.238s)
[20:34:38.077][INFO]         subdomain reconstruction (sparse): ≈18.53%, 0.78ms avg, 962 calls (total: 0.749s)
[20:34:38.077][INFO]           density grid loop (sparse): 52.19%, 0.41ms avg, 962 calls (total: 0.391s)
[20:34:38.077][INFO]           mc triangulation loop: 45.99%, 0.36ms avg, 962 calls (total: 0.344s)
[20:34:38.077][INFO]         subdomain reconstruction (dense): ≈81.47%, 10.51ms avg, 313 calls (total: 3.291s)
[20:34:38.077][INFO]           density grid loop (neon): 90.17%, 9.48ms avg, 313 calls (total: 2.968s)
[20:34:38.077][INFO]           mc triangulation loop: 9.04%, 0.95ms avg, 313 calls (total: 0.298s)
[20:34:38.077][INFO]       stitching: 3.03%, 14.66ms avg, 1 call (total: 0.015s)
[20:34:38.077][INFO]         surface patch offset scan: 0.08%, 0.01ms avg, 1 call (total: 0.000s)
[20:34:38.077][INFO]         copy interior verts/tris: 58.33%, 8.55ms avg, 1 call (total: 0.009s)
[20:34:38.077][INFO]         deduplicate exterior verts: 27.64%, 4.05ms avg, 1 call (total: 0.004s)
[20:34:38.077][INFO]         copy exterior tris: 13.13%, 1.92ms avg, 1 call (total: 0.002s)
[20:34:38.077][INFO]     postprocessing: 37.75%, 328.78ms avg, 1 call (total: 0.329s)
[20:34:38.077][INFO]       copy mesh for cleanup: 3.38%, 11.11ms avg, 1 call (total: 0.011s)
[20:34:38.077][INFO]       marching_cubes_cleanup: 68.59%, 225.50ms avg, 1 call (total: 0.226s)
[20:34:38.077][INFO]         determine nearest grid points: 0.79%, 1.79ms avg, 1 call (total: 0.002s)
[20:34:38.077][INFO]         mesh displacement: 99.18%, 223.67ms avg, 1 call (total: 0.224s)
[20:34:38.077][INFO]           construct_half_edge_mesh: 24.76%, 55.38ms avg, 1 call (total: 0.055s)
[20:34:38.077][INFO]             sort edges by vertex: 31.46%, 17.42ms avg, 1 call (total: 0.017s)
[20:34:38.077][INFO]             find opposite edges: 23.61%, 13.08ms avg, 1 call (total: 0.013s)
[20:34:38.077][INFO]             number half-edges: 28.88%, 15.99ms avg, 1 call (total: 0.016s)
[20:34:38.077][INFO]             create half-edges: 7.33%, 4.06ms avg, 1 call (total: 0.004s)
[20:34:38.077][INFO]             collect vertex connectivity: 8.70%, 4.82ms avg, 1 call (total: 0.005s)
[20:34:38.077][INFO]           mesh displacement iteration: 70.12%, 52.28ms avg, 3 calls (total: 0.157s)
[20:34:38.077][INFO]             find collapse candidates: 5.65%, 2.95ms avg, 3 calls (total: 0.009s)
[20:34:38.077][INFO]           into_parts: 5.03%, 11.25ms avg, 1 call (total: 0.011s)
[20:34:38.077][INFO]       initialize interpolator: 9.02%, 29.67ms avg, 1 call (total: 0.030s)
[20:34:38.077][INFO]         build sorted cell grid: 99.95%, 29.66ms avg, 1 call (total: 0.030s)
[20:34:38.077][INFO]       compute smoothing weights: 8.73%, 28.70ms avg, 1 call (total: 0.029s)
[20:34:38.077][INFO]         interpolate weighted neighbor counts: 98.15%, 28.17ms avg, 1 call (total: 0.028s)
[20:34:38.077][INFO]           interpolate_quantity_inplace: 99.99%, 28.17ms avg, 1 call (total: 0.028s)
[20:34:38.077][INFO]       mesh smoothing: 4.66%, 15.31ms avg, 1 call (total: 0.015s)
[20:34:38.077][INFO]         laplacian_smoothing: 99.75%, 15.27ms avg, 1 call (total: 0.015s)
[20:34:38.077][INFO]           laplacian_smoothing iter: 95.76%, 0.97ms avg, 15 calls (total: 0.015s)
[20:34:38.077][INFO]       compute normals: 5.44%, 17.88ms avg, 1 call (total: 0.018s)
[20:34:38.077][INFO]         mesh.par_vertex_normals: 46.27%, 8.27ms avg, 1 call (total: 0.008s)
[20:34:38.077][INFO]         par_laplacian_smoothing_normals_inplace: 48.28%, 8.63ms avg, 1 call (total: 0.009s)
[20:34:38.077][INFO]           smoothing iteration: 98.72%, 0.85ms avg, 10 calls (total: 0.009s)
[20:34:38.077][INFO]     write surface mesh to file: 3.91%, 34.07ms avg, 1 call (total: 0.034s)
[20:34:38.077][INFO]       write_vtk: 99.74%, 33.99ms avg, 1 call (total: 0.034s)
[20:34:38.077][INFO]         convert to vtk data set: 16.75%, 5.69ms avg, 1 call (total: 0.006s)
[20:34:38.077][INFO]         encode vtk file: 48.20%, 16.38ms avg, 1 call (total: 0.016s)
[20:34:38.077][INFO]         write file: 34.97%, 11.89ms avg, 1 call (total: 0.012s)
[20:34:38.077][INFO] Finished at 2026-12-02T20:34:38.077312+01:00.
```

</details>

## Unreleased (faster SPH interpolator)

Measured on 2026-12-02 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up building and querying the SPH interpolator" (the binary still reports version 0.14.2).
Total: **0.89 s** (median of 5 runs, range 0.88 s to 0.91 s).

Changes since the previous entry: faster construction of the sorted cell grid of the SPH interpolator with buckets of cells and reuse of the neighbor cell ranges between interpolation points in the same cell (see [CHANGELOG](CHANGELOG.md)).
The runs were interleaved with runs of the previous commit, which took 0.92 s (median) in the same session.

<details>
<summary>Full log</summary>

```
[19:48:17.799][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[19:48:17.799][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=1.5 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[19:48:17.799][INFO] Using single precision (f32) for surface reconstruction.
[19:48:17.799][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[19:48:17.821][INFO] Successfully read dataset with 13353401 particle positions.
[19:48:17.821][INFO] Vectorization enabled with support detected for NEON instructions.
[19:48:17.822][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[19:48:17.822][INFO] The ghost margin volume per subdomain is 42.38% of the subdomain volume
[19:48:17.822][INFO] The ghost margin per subdomain is 3.03 MC cells or 0.05 subdomains wide
[19:48:17.822][INFO] Number of subdomains: 82156 (47x23x76)
[19:48:17.822][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[19:48:17.822][INFO] Number of MC cells globally: 21536702464 (3008x1472x4864)
[19:48:17.822][INFO] Starting classification of particles into subdomains.
[19:48:17.882][INFO] Starting computation of global density vector.
[19:48:18.074][INFO] Largest subdomain has 167861 particles.
[19:48:18.074][INFO] Subdomains with 8393 or less particles will be considered sparse.
[19:48:18.074][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[19:48:18.302][INFO] Starting stitching of subdomain meshes to global mesh.
[19:48:18.316][INFO] Global mesh has 3037970 vertices and 6069264 triangles.
[19:48:18.321][INFO] Post-processing: Performing mesh cleanup
[19:48:18.553][INFO] Post-processing: Cleanup reduced number of vertices to 62.99% and number of triangles to 62.97% of original mesh.
[19:48:18.553][INFO] Post-processing: Initializing interpolator...
[19:48:18.553][INFO] Constructing global acceleration structure for SPH interpolation to 1913502 vertices...
[19:48:18.583][INFO] Post-processing: Computing smoothing weights...
[19:48:18.613][INFO] Post-processing: Smoothing mesh...
[19:48:18.632][INFO] Post-processing: Computing surface normals...
[19:48:18.632][INFO] Using area weighted triangle normals for surface normals
[19:48:18.642][INFO] Post-processing: Smoothing normals...
[19:48:18.654][INFO] Writing mesh with 1913502 vertices and 3821924 cells to "out/canyon_13353401_particles_surface.vtk"...
[19:48:18.686][INFO] Successfully wrote mesh to file.
[19:48:18.687][INFO] Successfully finished processing all inputs.
[19:48:18.687][INFO] Timings:
[19:48:18.687][INFO] reconstruct subcommand: 100.00%, 888.03ms avg, 1 call (total: 0.888s)
[19:48:18.687][INFO]   surface reconstruction: 99.99%, 887.97ms avg, 1 call (total: 0.888s)
[19:48:18.687][INFO]     loading particle positions: 2.48%, 22.01ms avg, 1 call (total: 0.022s)
[19:48:18.687][INFO]     compute minimum enclosing aabb: 0.16%, 1.42ms avg, 1 call (total: 0.001s)
[19:48:18.687][INFO]     surface reconstruction subdomain-grid: 56.14%, 498.53ms avg, 1 call (total: 0.499s)
[19:48:18.687][INFO]       decomposition: 12.05%, 60.07ms avg, 1 call (total: 0.060s)
[19:48:18.687][INFO]         classifying particles: 25.48%, 15.31ms avg, 1 call (total: 0.015s)
[19:48:18.687][INFO]         merging TL per cell particle counters: 0.35%, 0.21ms avg, 1 call (total: 0.000s)
[19:48:18.687][INFO]         initializing flat subdomain data and index mapping: 0.07%, 0.04ms avg, 1 call (total: 0.000s)
[19:48:18.687][INFO]         copying particles to subdomains: 62.04%, 37.27ms avg, 1 call (total: 0.037s)
[19:48:18.687][INFO]         sort subdomain particles: 11.99%, 7.21ms avg, 1 call (total: 0.007s)
[19:48:18.687][INFO]       compute_global_density_vector: 38.42%, 191.53ms avg, 1 call (total: 0.192s)
[19:48:18.687][INFO]         subdomain density computation: ≈100.00%, 2.24ms avg, 1275 calls (total: 2.858s)
[19:48:18.687][INFO]           collect subdomain data: 0.78%, 0.02ms avg, 1275 calls (total: 0.022s)
[19:48:18.687][INFO]           initialize particle filter: 0.56%, 0.01ms avg, 1275 calls (total: 0.016s)
[19:48:18.687][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 79.20%, 1.78ms avg, 1275 calls (total: 2.264s)
[19:48:18.687][INFO]             sort particles into dense cell grid: 5.20%, 0.09ms avg, 1275 calls (total: 0.118s)
[19:48:18.687][INFO]             collect particle neighbors: 94.59%, 1.68ms avg, 1275 calls (total: 2.141s)
[19:48:18.687][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 17.36%, 0.39ms avg, 1275 calls (total: 0.496s)
[19:48:18.687][INFO]           update global density values: 2.03%, 0.05ms avg, 1275 calls (total: 0.058s)
[19:48:18.687][INFO]       reconstruction: 45.73%, 228.00ms avg, 1 call (total: 0.228s)
[19:48:18.687][INFO]         subdomain reconstruction (dense): ≈81.38%, 10.20ms avg, 313 calls (total: 3.192s)
[19:48:18.687][INFO]           density grid loop (neon): 89.95%, 9.17ms avg, 313 calls (total: 2.871s)
[19:48:18.687][INFO]           mc triangulation loop: 9.25%, 0.94ms avg, 313 calls (total: 0.295s)
[19:48:18.687][INFO]         subdomain reconstruction (sparse): ≈18.62%, 0.76ms avg, 962 calls (total: 0.731s)
[19:48:18.687][INFO]           density grid loop (sparse): 51.98%, 0.39ms avg, 962 calls (total: 0.380s)
[19:48:18.687][INFO]           mc triangulation loop: 46.21%, 0.35ms avg, 962 calls (total: 0.338s)
[19:48:18.687][INFO]       stitching: 2.88%, 14.34ms avg, 1 call (total: 0.014s)
[19:48:18.687][INFO]         surface patch offset scan: 0.11%, 0.02ms avg, 1 call (total: 0.000s)
[19:48:18.687][INFO]         copy interior verts/tris: 58.64%, 8.41ms avg, 1 call (total: 0.008s)
[19:48:18.687][INFO]         deduplicate exterior verts: 28.20%, 4.05ms avg, 1 call (total: 0.004s)
[19:48:18.687][INFO]         copy exterior tris: 12.29%, 1.76ms avg, 1 call (total: 0.002s)
[19:48:18.687][INFO]     postprocessing: 37.51%, 333.06ms avg, 1 call (total: 0.333s)
[19:48:18.687][INFO]       copy mesh for cleanup: 2.94%, 9.81ms avg, 1 call (total: 0.010s)
[19:48:18.687][INFO]       marching_cubes_cleanup: 66.81%, 222.54ms avg, 1 call (total: 0.223s)
[19:48:18.687][INFO]         determine nearest grid points: 0.83%, 1.84ms avg, 1 call (total: 0.002s)
[19:48:18.687][INFO]         mesh displacement: 99.05%, 220.42ms avg, 1 call (total: 0.220s)
[19:48:18.687][INFO]           construct_half_edge_mesh: 24.65%, 54.34ms avg, 1 call (total: 0.054s)
[19:48:18.687][INFO]             sort edges by vertex: 31.82%, 17.29ms avg, 1 call (total: 0.017s)
[19:48:18.687][INFO]             find opposite edges: 22.74%, 12.36ms avg, 1 call (total: 0.012s)
[19:48:18.687][INFO]             number half-edges: 28.70%, 15.59ms avg, 1 call (total: 0.016s)
[19:48:18.687][INFO]             create half-edges: 7.61%, 4.14ms avg, 1 call (total: 0.004s)
[19:48:18.687][INFO]             collect vertex connectivity: 9.11%, 4.95ms avg, 1 call (total: 0.005s)
[19:48:18.687][INFO]           mesh displacement iteration: 70.24%, 51.61ms avg, 3 calls (total: 0.155s)
[19:48:18.687][INFO]             find collapse candidates: 5.82%, 3.01ms avg, 3 calls (total: 0.009s)
[19:48:18.687][INFO]           into_parts: 5.02%, 11.07ms avg, 1 call (total: 0.011s)
[19:48:18.687][INFO]       initialize interpolator: 9.01%, 30.01ms avg, 1 call (total: 0.030s)
[19:48:18.687][INFO]         build sorted cell grid: 99.95%, 30.00ms avg, 1 call (total: 0.030s)
[19:48:18.687][INFO]       compute smoothing weights: 8.83%, 29.41ms avg, 1 call (total: 0.029s)
[19:48:18.687][INFO]         interpolate weighted neighbor counts: 97.90%, 28.79ms avg, 1 call (total: 0.029s)
[19:48:18.687][INFO]           interpolate_quantity_inplace: 99.99%, 28.79ms avg, 1 call (total: 0.029s)
[19:48:18.687][INFO]       mesh smoothing: 5.69%, 18.94ms avg, 1 call (total: 0.019s)
[19:48:18.687][INFO]         laplacian_smoothing: 99.77%, 18.90ms avg, 1 call (total: 0.019s)
[19:48:18.687][INFO]           laplacian_smoothing iter: 96.60%, 1.22ms avg, 15 calls (total: 0.018s)
[19:48:18.687][INFO]       compute normals: 6.58%, 21.92ms avg, 1 call (total: 0.022s)
[19:48:18.687][INFO]         mesh.par_vertex_normals: 45.39%, 9.95ms avg, 1 call (total: 0.010s)
[19:48:18.687][INFO]         par_laplacian_smoothing_normals_inplace: 49.57%, 10.87ms avg, 1 call (total: 0.011s)
[19:48:18.687][INFO]           smoothing iteration: 99.02%, 1.08ms avg, 10 calls (total: 0.011s)
[19:48:18.687][INFO]     write surface mesh to file: 3.65%, 32.44ms avg, 1 call (total: 0.032s)
[19:48:18.687][INFO]       write_vtk: 99.80%, 32.38ms avg, 1 call (total: 0.032s)
[19:48:18.687][INFO]         convert to vtk data set: 16.88%, 5.46ms avg, 1 call (total: 0.005s)
[19:48:18.687][INFO]         encode vtk file: 48.52%, 15.71ms avg, 1 call (total: 0.016s)
[19:48:18.687][INFO]         write file: 34.49%, 11.17ms avg, 1 call (total: 0.011s)
[19:48:18.687][INFO] Finished at 2026-12-02T19:48:18.687542+01:00.
```

</details>

## Unreleased (flat vertex connectivity)

Measured on 2026-12-02 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Store the vertex connectivity in flat arrays" (the binary still reports version 0.14.2).
Total: **0.91 s** (median of 5 runs, range 0.91 s to 0.93 s).

Changes since the previous entry: flat storage of the vertex connectivity in the half-edge mesh and of the vertex-vertex connectivity used for smoothing (see [CHANGELOG](CHANGELOG.md)).
The runs were interleaved with runs of the previous commit, which took 0.98 s (median) in the same session.

<details>
<summary>Full log</summary>

```
[19:04:30.749][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[19:04:30.749][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=1.5 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[19:04:30.749][INFO] Using single precision (f32) for surface reconstruction.
[19:04:30.749][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[19:04:30.771][INFO] Successfully read dataset with 13353401 particle positions.
[19:04:30.771][INFO] Vectorization enabled with support detected for NEON instructions.
[19:04:30.773][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[19:04:30.773][INFO] The ghost margin volume per subdomain is 42.38% of the subdomain volume
[19:04:30.773][INFO] The ghost margin per subdomain is 3.03 MC cells or 0.05 subdomains wide
[19:04:30.773][INFO] Number of subdomains: 82156 (47x23x76)
[19:04:30.773][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[19:04:30.773][INFO] Number of MC cells globally: 21536702464 (3008x1472x4864)
[19:04:30.773][INFO] Starting classification of particles into subdomains.
[19:04:30.835][INFO] Starting computation of global density vector.
[19:04:31.019][INFO] Largest subdomain has 167861 particles.
[19:04:31.019][INFO] Subdomains with 8393 or less particles will be considered sparse.
[19:04:31.019][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[19:04:31.249][INFO] Starting stitching of subdomain meshes to global mesh.
[19:04:31.263][INFO] Global mesh has 3037970 vertices and 6069264 triangles.
[19:04:31.267][INFO] Post-processing: Performing mesh cleanup
[19:04:31.500][INFO] Post-processing: Cleanup reduced number of vertices to 62.99% and number of triangles to 62.97% of original mesh.
[19:04:31.500][INFO] Post-processing: Initializing interpolator...
[19:04:31.500][INFO] Constructing global acceleration structure for SPH interpolation to 1913502 vertices...
[19:04:31.551][INFO] Post-processing: Computing smoothing weights...
[19:04:31.591][INFO] Post-processing: Smoothing mesh...
[19:04:31.608][INFO] Post-processing: Computing surface normals...
[19:04:31.608][INFO] Using area weighted triangle normals for surface normals
[19:04:31.618][INFO] Post-processing: Smoothing normals...
[19:04:31.631][INFO] Writing mesh with 1913502 vertices and 3821924 cells to "out/canyon_13353401_particles_surface.vtk"...
[19:04:31.663][INFO] Successfully wrote mesh to file.
[19:04:31.664][INFO] Successfully finished processing all inputs.
[19:04:31.664][INFO] Timings:
[19:04:31.664][INFO] reconstruct subcommand: 100.00%, 914.83ms avg, 1 call (total: 0.915s)
[19:04:31.664][INFO]   surface reconstruction: 100.00%, 914.79ms avg, 1 call (total: 0.915s)
[19:04:31.664][INFO]     loading particle positions: 2.39%, 21.85ms avg, 1 call (total: 0.022s)
[19:04:31.664][INFO]     compute minimum enclosing aabb: 0.17%, 1.56ms avg, 1 call (total: 0.002s)
[19:04:31.664][INFO]     surface reconstruction subdomain-grid: 54.11%, 494.96ms avg, 1 call (total: 0.495s)
[19:04:31.664][INFO]       decomposition: 12.65%, 62.61ms avg, 1 call (total: 0.063s)
[19:04:31.664][INFO]         classifying particles: 23.43%, 14.67ms avg, 1 call (total: 0.015s)
[19:04:31.664][INFO]         merging TL per cell particle counters: 0.39%, 0.24ms avg, 1 call (total: 0.000s)
[19:04:31.664][INFO]         initializing flat subdomain data and index mapping: 0.06%, 0.04ms avg, 1 call (total: 0.000s)
[19:04:31.664][INFO]         copying particles to subdomains: 64.40%, 40.32ms avg, 1 call (total: 0.040s)
[19:04:31.664][INFO]         sort subdomain particles: 11.64%, 7.29ms avg, 1 call (total: 0.007s)
[19:04:31.664][INFO]       compute_global_density_vector: 37.09%, 183.56ms avg, 1 call (total: 0.184s)
[19:04:31.664][INFO]         subdomain density computation: ≈100.00%, 2.22ms avg, 1275 calls (total: 2.830s)
[19:04:31.664][INFO]           collect subdomain data: 0.84%, 0.02ms avg, 1275 calls (total: 0.024s)
[19:04:31.664][INFO]           initialize particle filter: 0.56%, 0.01ms avg, 1275 calls (total: 0.016s)
[19:04:31.664][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 79.01%, 1.75ms avg, 1275 calls (total: 2.236s)
[19:04:31.664][INFO]             sort particles into dense cell grid: 5.34%, 0.09ms avg, 1275 calls (total: 0.119s)
[19:04:31.664][INFO]             collect particle neighbors: 94.46%, 1.66ms avg, 1275 calls (total: 2.112s)
[19:04:31.664][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 17.21%, 0.38ms avg, 1275 calls (total: 0.487s)
[19:04:31.664][INFO]           update global density values: 2.31%, 0.05ms avg, 1275 calls (total: 0.065s)
[19:04:31.664][INFO]       reconstruction: 46.50%, 230.15ms avg, 1 call (total: 0.230s)
[19:04:31.664][INFO]         subdomain reconstruction (dense): ≈81.35%, 10.01ms avg, 313 calls (total: 3.134s)
[19:04:31.664][INFO]           density grid loop (neon): 90.00%, 9.01ms avg, 313 calls (total: 2.820s)
[19:04:31.664][INFO]           mc triangulation loop: 9.15%, 0.92ms avg, 313 calls (total: 0.287s)
[19:04:31.664][INFO]         subdomain reconstruction (sparse): ≈18.65%, 0.75ms avg, 962 calls (total: 0.718s)
[19:04:31.664][INFO]           density grid loop (sparse): 51.83%, 0.39ms avg, 962 calls (total: 0.372s)
[19:04:31.664][INFO]           mc triangulation loop: 46.67%, 0.35ms avg, 962 calls (total: 0.335s)
[19:04:31.664][INFO]       stitching: 2.83%, 14.02ms avg, 1 call (total: 0.014s)
[19:04:31.664][INFO]         surface patch offset scan: 0.08%, 0.01ms avg, 1 call (total: 0.000s)
[19:04:31.664][INFO]         copy interior verts/tris: 58.32%, 8.18ms avg, 1 call (total: 0.008s)
[19:04:31.664][INFO]         deduplicate exterior verts: 29.03%, 4.07ms avg, 1 call (total: 0.004s)
[19:04:31.664][INFO]         copy exterior tris: 11.78%, 1.65ms avg, 1 call (total: 0.002s)
[19:04:31.664][INFO]     postprocessing: 39.69%, 363.11ms avg, 1 call (total: 0.363s)
[19:04:31.664][INFO]       copy mesh for cleanup: 2.71%, 9.84ms avg, 1 call (total: 0.010s)
[19:04:31.664][INFO]       marching_cubes_cleanup: 61.33%, 222.69ms avg, 1 call (total: 0.223s)
[19:04:31.664][INFO]         determine nearest grid points: 0.79%, 1.76ms avg, 1 call (total: 0.002s)
[19:04:31.664][INFO]         mesh displacement: 99.07%, 220.63ms avg, 1 call (total: 0.221s)
[19:04:31.664][INFO]           construct_half_edge_mesh: 25.24%, 55.68ms avg, 1 call (total: 0.056s)
[19:04:31.664][INFO]             sort edges by vertex: 33.40%, 18.60ms avg, 1 call (total: 0.019s)
[19:04:31.664][INFO]             find opposite edges: 22.60%, 12.58ms avg, 1 call (total: 0.013s)
[19:04:31.664][INFO]             number half-edges: 27.35%, 15.23ms avg, 1 call (total: 0.015s)
[19:04:31.664][INFO]             create half-edges: 7.34%, 4.08ms avg, 1 call (total: 0.004s)
[19:04:31.664][INFO]             collect vertex connectivity: 9.30%, 5.18ms avg, 1 call (total: 0.005s)
[19:04:31.664][INFO]           mesh displacement iteration: 69.81%, 51.34ms avg, 3 calls (total: 0.154s)
[19:04:31.664][INFO]             find collapse candidates: 5.64%, 2.89ms avg, 3 calls (total: 0.009s)
[19:04:31.664][INFO]           into_parts: 4.87%, 10.74ms avg, 1 call (total: 0.011s)
[19:04:31.664][INFO]       initialize interpolator: 13.90%, 50.45ms avg, 1 call (total: 0.050s)
[19:04:31.664][INFO]         build sorted cell grid: 99.97%, 50.44ms avg, 1 call (total: 0.050s)
[19:04:31.664][INFO]       compute smoothing weights: 11.24%, 40.83ms avg, 1 call (total: 0.041s)
[19:04:31.664][INFO]         interpolate weighted neighbor counts: 98.61%, 40.26ms avg, 1 call (total: 0.040s)
[19:04:31.664][INFO]           interpolate_quantity_inplace: 99.99%, 40.26ms avg, 1 call (total: 0.040s)
[19:04:31.664][INFO]       mesh smoothing: 4.44%, 16.13ms avg, 1 call (total: 0.016s)
[19:04:31.664][INFO]         laplacian_smoothing: 99.67%, 16.08ms avg, 1 call (total: 0.016s)
[19:04:31.664][INFO]           laplacian_smoothing iter: 95.66%, 1.03ms avg, 15 calls (total: 0.015s)
[19:04:31.664][INFO]       compute normals: 6.26%, 22.72ms avg, 1 call (total: 0.023s)
[19:04:31.664][INFO]         mesh.par_vertex_normals: 43.84%, 9.96ms avg, 1 call (total: 0.010s)
[19:04:31.664][INFO]         par_laplacian_smoothing_normals_inplace: 50.85%, 11.55ms avg, 1 call (total: 0.012s)
[19:04:31.664][INFO]           smoothing iteration: 99.06%, 1.14ms avg, 10 calls (total: 0.011s)
[19:04:31.664][INFO]     write surface mesh to file: 3.60%, 32.89ms avg, 1 call (total: 0.033s)
[19:04:31.664][INFO]       write_vtk: 99.77%, 32.82ms avg, 1 call (total: 0.033s)
[19:04:31.664][INFO]         convert to vtk data set: 19.33%, 6.34ms avg, 1 call (total: 0.006s)
[19:04:31.664][INFO]         encode vtk file: 48.94%, 16.06ms avg, 1 call (total: 0.016s)
[19:04:31.664][INFO]         write file: 31.64%, 10.38ms avg, 1 call (total: 0.010s)
[19:04:31.664][INFO] Finished at 2026-12-02T19:04:31.664629+01:00.
```

</details>

## Unreleased (faster particle density computation)

Measured on 2026-12-02 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up the particle density computation with a NEON neighbor search" (the binary still reports version 0.14.2).
Total: **0.99 s** (median of 5 runs, range 0.98 s to 1.01 s).

Changes since the previous entry: consistent level-set values at the boundaries between dense and sparse subdomains (no measurable performance impact) and a faster neighborhood search for the particle densities that stores the squared distances of the neighbors and tests four candidates at once with NEON (see [CHANGELOG](CHANGELOG.md)).
The runs were interleaved with runs of the previous commit with a BENCHMARKS entry, which took 1.11 s (median) in the same session.

<details>
<summary>Full log</summary>

```
[18:06:11.069][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[18:06:11.070][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=1.5 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[18:06:11.070][INFO] Using single precision (f32) for surface reconstruction.
[18:06:11.070][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[18:06:11.107][INFO] Successfully read dataset with 13353401 particle positions.
[18:06:11.108][INFO] Vectorization enabled with support detected for NEON instructions.
[18:06:11.109][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[18:06:11.109][INFO] The ghost margin volume per subdomain is 42.38% of the subdomain volume
[18:06:11.109][INFO] The ghost margin per subdomain is 3.03 MC cells or 0.05 subdomains wide
[18:06:11.109][INFO] Number of subdomains: 82156 (47x23x76)
[18:06:11.109][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[18:06:11.109][INFO] Number of MC cells globally: 21536702464 (3008x1472x4864)
[18:06:11.109][INFO] Starting classification of particles into subdomains.
[18:06:11.170][INFO] Starting computation of global density vector.
[18:06:11.360][INFO] Largest subdomain has 167861 particles.
[18:06:11.360][INFO] Subdomains with 8393 or less particles will be considered sparse.
[18:06:11.360][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[18:06:11.585][INFO] Starting stitching of subdomain meshes to global mesh.
[18:06:11.600][INFO] Global mesh has 3037970 vertices and 6069264 triangles.
[18:06:11.605][INFO] Post-processing: Performing mesh cleanup
[18:06:11.857][INFO] Post-processing: Cleanup reduced number of vertices to 62.99% and number of triangles to 62.97% of original mesh.
[18:06:11.857][INFO] Post-processing: Initializing interpolator...
[18:06:11.857][INFO] Constructing global acceleration structure for SPH interpolation to 1913502 vertices...
[18:06:11.906][INFO] Post-processing: Computing smoothing weights...
[18:06:11.945][INFO] Post-processing: Smoothing mesh...
[18:06:11.976][INFO] Post-processing: Computing surface normals...
[18:06:11.976][INFO] Using area weighted triangle normals for surface normals
[18:06:11.985][INFO] Post-processing: Smoothing normals...
[18:06:12.024][INFO] Writing mesh with 1913502 vertices and 3821924 cells to "out/canyon_13353401_particles_surface.vtk"...
[18:06:12.058][INFO] Successfully wrote mesh to file.
[18:06:12.058][INFO] Successfully finished processing all inputs.
[18:06:12.058][INFO] Timings:
[18:06:12.058][INFO] reconstruct subcommand: 100.00%, 987.88ms avg, 1 call (total: 0.988s)
[18:06:12.058][INFO]   surface reconstruction: 99.98%, 987.73ms avg, 1 call (total: 0.988s)
[18:06:12.058][INFO]     loading particle positions: 3.80%, 37.54ms avg, 1 call (total: 0.038s)
[18:06:12.058][INFO]     compute minimum enclosing aabb: 0.14%, 1.39ms avg, 1 call (total: 0.001s)
[18:06:12.058][INFO]     surface reconstruction subdomain-grid: 50.20%, 495.81ms avg, 1 call (total: 0.496s)
[18:06:12.058][INFO]       decomposition: 12.25%, 60.74ms avg, 1 call (total: 0.061s)
[18:06:12.058][INFO]         classifying particles: 26.43%, 16.05ms avg, 1 call (total: 0.016s)
[18:06:12.058][INFO]         merging TL per cell particle counters: 0.38%, 0.23ms avg, 1 call (total: 0.000s)
[18:06:12.058][INFO]         initializing flat subdomain data and index mapping: 0.09%, 0.06ms avg, 1 call (total: 0.000s)
[18:06:12.058][INFO]         copying particles to subdomains: 61.48%, 37.35ms avg, 1 call (total: 0.037s)
[18:06:12.058][INFO]         sort subdomain particles: 11.49%, 6.98ms avg, 1 call (total: 0.007s)
[18:06:12.058][INFO]       compute_global_density_vector: 38.45%, 190.66ms avg, 1 call (total: 0.191s)
[18:06:12.058][INFO]         subdomain density computation: ≈100.00%, 2.22ms avg, 1275 calls (total: 2.833s)
[18:06:12.058][INFO]           collect subdomain data: 0.86%, 0.02ms avg, 1275 calls (total: 0.024s)
[18:06:12.058][INFO]           initialize particle filter: 0.57%, 0.01ms avg, 1275 calls (total: 0.016s)
[18:06:12.058][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 78.82%, 1.75ms avg, 1275 calls (total: 2.233s)
[18:06:12.058][INFO]             sort particles into dense cell grid: 5.25%, 0.09ms avg, 1275 calls (total: 0.117s)
[18:06:12.058][INFO]             collect particle neighbors: 94.52%, 1.66ms avg, 1275 calls (total: 2.111s)
[18:06:12.058][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 17.39%, 0.39ms avg, 1275 calls (total: 0.493s)
[18:06:12.058][INFO]           update global density values: 2.29%, 0.05ms avg, 1275 calls (total: 0.065s)
[18:06:12.058][INFO]       reconstruction: 45.37%, 224.93ms avg, 1 call (total: 0.225s)
[18:06:12.058][INFO]         subdomain reconstruction (sparse): ≈18.30%, 0.74ms avg, 962 calls (total: 0.709s)
[18:06:12.058][INFO]           density grid loop (sparse): 52.03%, 0.38ms avg, 962 calls (total: 0.369s)
[18:06:12.058][INFO]           mc triangulation loop: 46.18%, 0.34ms avg, 962 calls (total: 0.327s)
[18:06:12.058][INFO]         subdomain reconstruction (dense): ≈81.70%, 10.11ms avg, 313 calls (total: 3.166s)
[18:06:12.058][INFO]           density grid loop (neon): 90.18%, 9.12ms avg, 313 calls (total: 2.855s)
[18:06:12.058][INFO]           mc triangulation loop: 8.99%, 0.91ms avg, 313 calls (total: 0.285s)
[18:06:12.058][INFO]       stitching: 2.92%, 14.49ms avg, 1 call (total: 0.014s)
[18:06:12.058][INFO]         surface patch offset scan: 0.13%, 0.02ms avg, 1 call (total: 0.000s)
[18:06:12.058][INFO]         copy interior verts/tris: 59.22%, 8.58ms avg, 1 call (total: 0.009s)
[18:06:12.058][INFO]         deduplicate exterior verts: 28.04%, 4.06ms avg, 1 call (total: 0.004s)
[18:06:12.058][INFO]         copy exterior tris: 11.79%, 1.71ms avg, 1 call (total: 0.002s)
[18:06:12.058][INFO]     postprocessing: 42.49%, 419.68ms avg, 1 call (total: 0.420s)
[18:06:12.058][INFO]       copy mesh for cleanup: 2.19%, 9.18ms avg, 1 call (total: 0.009s)
[18:06:12.058][INFO]       marching_cubes_cleanup: 57.92%, 243.08ms avg, 1 call (total: 0.243s)
[18:06:12.058][INFO]         determine nearest grid points: 0.74%, 1.80ms avg, 1 call (total: 0.002s)
[18:06:12.058][INFO]         mesh displacement: 99.11%, 240.92ms avg, 1 call (total: 0.241s)
[18:06:12.058][INFO]           construct_half_edge_mesh: 24.35%, 58.67ms avg, 1 call (total: 0.059s)
[18:06:12.058][INFO]             sort edges by vertex: 31.76%, 18.64ms avg, 1 call (total: 0.019s)
[18:06:12.058][INFO]             find opposite edges: 20.86%, 12.24ms avg, 1 call (total: 0.012s)
[18:06:12.058][INFO]             number half-edges: 27.48%, 16.12ms avg, 1 call (total: 0.016s)
[18:06:12.058][INFO]             create half-edges: 7.09%, 4.16ms avg, 1 call (total: 0.004s)
[18:06:12.058][INFO]             collect vertex connectivity: 12.71%, 7.46ms avg, 1 call (total: 0.007s)
[18:06:12.058][INFO]           mesh displacement iteration: 68.03%, 54.63ms avg, 3 calls (total: 0.164s)
[18:06:12.058][INFO]             find collapse candidates: 7.45%, 4.07ms avg, 3 calls (total: 0.012s)
[18:06:12.058][INFO]           into_parts: 7.38%, 17.77ms avg, 1 call (total: 0.018s)
[18:06:12.058][INFO]       initialize interpolator: 11.72%, 49.17ms avg, 1 call (total: 0.049s)
[18:06:12.058][INFO]         build sorted cell grid: 99.97%, 49.15ms avg, 1 call (total: 0.049s)
[18:06:12.058][INFO]       compute smoothing weights: 9.31%, 39.08ms avg, 1 call (total: 0.039s)
[18:06:12.058][INFO]         interpolate weighted neighbor counts: 99.03%, 38.70ms avg, 1 call (total: 0.039s)
[18:06:12.058][INFO]           interpolate_quantity_inplace: 99.99%, 38.70ms avg, 1 call (total: 0.039s)
[18:06:12.058][INFO]       mesh smoothing: 7.26%, 30.48ms avg, 1 call (total: 0.030s)
[18:06:12.058][INFO]         laplacian_smoothing: 99.82%, 30.42ms avg, 1 call (total: 0.030s)
[18:06:12.058][INFO]           laplacian_smoothing iter: 97.66%, 1.98ms avg, 15 calls (total: 0.030s)
[18:06:12.058][INFO]       compute normals: 7.10%, 29.79ms avg, 1 call (total: 0.030s)
[18:06:12.058][INFO]         mesh.par_vertex_normals: 30.54%, 9.10ms avg, 1 call (total: 0.009s)
[18:06:12.058][INFO]         par_laplacian_smoothing_normals_inplace: 65.53%, 19.52ms avg, 1 call (total: 0.020s)
[18:06:12.058][INFO]           smoothing iteration: 99.44%, 1.94ms avg, 10 calls (total: 0.019s)
[18:06:12.058][INFO]       free vertex connectivity: 4.48%, 18.80ms avg, 1 call (total: 0.019s)
[18:06:12.058][INFO]     write surface mesh to file: 3.36%, 33.18ms avg, 1 call (total: 0.033s)
[18:06:12.058][INFO]       write_vtk: 99.73%, 33.09ms avg, 1 call (total: 0.033s)
[18:06:12.058][INFO]         convert to vtk data set: 20.45%, 6.77ms avg, 1 call (total: 0.007s)
[18:06:12.058][INFO]         encode vtk file: 50.01%, 16.54ms avg, 1 call (total: 0.017s)
[18:06:12.058][INFO]         write file: 29.45%, 9.74ms avg, 1 call (total: 0.010s)
[18:06:12.058][INFO] Finished at 2026-12-02T18:06:12.058471+01:00.
```

</details>

## Unreleased (faster level-set evaluation and marching cubes)

Measured on 2026-12-01 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up level-set evaluation and marching cubes of dense subdomains" (the binary still reports version 0.14.2).
Total: **1.09 s** (median of 5 runs, range 1.08 s to 1.11 s).

Changes since the previous entry: masked vector update instead of a scalar remainder loop in the NEON level-set evaluation and skipping of cells without surface in the marching cubes triangulation of dense subdomains (see [CHANGELOG](CHANGELOG.md)).
The runs were interleaved with runs of the previous commit, which took 1.14 s (median) in the same session.

<details>
<summary>Full log</summary>

```
[23:01:48.982][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[23:01:48.982][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=1.5 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[23:01:48.982][INFO] Using single precision (f32) for surface reconstruction.
[23:01:48.982][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[23:01:49.005][INFO] Successfully read dataset with 13353401 particle positions.
[23:01:49.005][INFO] Vectorization enabled with support detected for NEON instructions.
[23:01:49.007][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[23:01:49.007][INFO] The ghost margin volume per subdomain is 42.38% of the subdomain volume
[23:01:49.007][INFO] The ghost margin per subdomain is 3.03 MC cells or 0.05 subdomains wide
[23:01:49.007][INFO] Number of subdomains: 82156 (47x23x76)
[23:01:49.007][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[23:01:49.007][INFO] Number of MC cells globally: 21536702464 (3008x1472x4864)
[23:01:49.007][INFO] Starting classification of particles into subdomains.
[23:01:49.064][INFO] Starting computation of global density vector.
[23:01:49.369][INFO] Largest subdomain has 167861 particles.
[23:01:49.369][INFO] Subdomains with 8393 or less particles will be considered sparse.
[23:01:49.369][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[23:01:49.599][INFO] Starting stitching of subdomain meshes to global mesh.
[23:01:49.613][INFO] Global mesh has 3037970 vertices and 6069264 triangles.
[23:01:49.618][INFO] Post-processing: Performing mesh cleanup
[23:01:49.867][INFO] Post-processing: Cleanup reduced number of vertices to 62.99% and number of triangles to 62.97% of original mesh.
[23:01:49.867][INFO] Post-processing: Initializing interpolator...
[23:01:49.867][INFO] Constructing global acceleration structure for SPH interpolation to 1913502 vertices...
[23:01:49.916][INFO] Post-processing: Computing smoothing weights...
[23:01:49.955][INFO] Post-processing: Smoothing mesh...
[23:01:49.987][INFO] Post-processing: Computing surface normals...
[23:01:49.987][INFO] Using area weighted triangle normals for surface normals
[23:01:50.000][INFO] Post-processing: Smoothing normals...
[23:01:50.041][INFO] Writing mesh with 1913502 vertices and 3821924 cells to "out/canyon_13353401_particles_surface.vtk"...
[23:01:50.073][INFO] Successfully wrote mesh to file.
[23:01:50.073][INFO] Successfully finished processing all inputs.
[23:01:50.073][INFO] Timings:
[23:01:50.073][INFO] reconstruct subcommand: 100.00%, 1090.73ms avg, 1 call (total: 1.091s)
[23:01:50.073][INFO]   surface reconstruction: 100.00%, 1090.69ms avg, 1 call (total: 1.091s)
[23:01:50.073][INFO]     loading particle positions: 2.08%, 22.71ms avg, 1 call (total: 0.023s)
[23:01:50.073][INFO]     compute minimum enclosing aabb: 0.12%, 1.32ms avg, 1 call (total: 0.001s)
[23:01:50.073][INFO]     surface reconstruction subdomain-grid: 56.04%, 611.18ms avg, 1 call (total: 0.611s)
[23:01:50.073][INFO]       decomposition: 9.32%, 56.98ms avg, 1 call (total: 0.057s)
[23:01:50.073][INFO]         classifying particles: 26.52%, 15.11ms avg, 1 call (total: 0.015s)
[23:01:50.073][INFO]         merging TL per cell particle counters: 0.39%, 0.22ms avg, 1 call (total: 0.000s)
[23:01:50.073][INFO]         initializing flat subdomain data and index mapping: 0.08%, 0.04ms avg, 1 call (total: 0.000s)
[23:01:50.073][INFO]         copying particles to subdomains: 60.89%, 34.70ms avg, 1 call (total: 0.035s)
[23:01:50.073][INFO]         sort subdomain particles: 12.05%, 6.87ms avg, 1 call (total: 0.007s)
[23:01:50.073][INFO]       compute_global_density_vector: 49.94%, 305.24ms avg, 1 call (total: 0.305s)
[23:01:50.073][INFO]         subdomain density computation: ≈100.00%, 3.72ms avg, 1275 calls (total: 4.747s)
[23:01:50.073][INFO]           collect subdomain data: 0.47%, 0.02ms avg, 1275 calls (total: 0.022s)
[23:01:50.073][INFO]           initialize particle filter: 0.33%, 0.01ms avg, 1275 calls (total: 0.016s)
[23:01:50.073][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 66.56%, 2.48ms avg, 1275 calls (total: 3.160s)
[23:01:50.073][INFO]             sort particles into dense cell grid: 3.34%, 0.08ms avg, 1275 calls (total: 0.106s)
[23:01:50.073][INFO]             collect particle neighbors: 96.51%, 2.39ms avg, 1275 calls (total: 3.050s)
[23:01:50.073][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 31.37%, 1.17ms avg, 1275 calls (total: 1.489s)
[23:01:50.073][INFO]           update global density values: 1.24%, 0.05ms avg, 1275 calls (total: 0.059s)
[23:01:50.073][INFO]       reconstruction: 37.63%, 229.99ms avg, 1 call (total: 0.230s)
[23:01:50.073][INFO]         subdomain reconstruction (dense): ≈80.72%, 10.04ms avg, 313 calls (total: 3.141s)
[23:01:50.073][INFO]           density grid loop (neon): 90.00%, 9.03ms avg, 313 calls (total: 2.827s)
[23:01:50.073][INFO]           mc triangulation loop: 9.17%, 0.92ms avg, 313 calls (total: 0.288s)
[23:01:50.073][INFO]         subdomain reconstruction (sparse): ≈19.28%, 0.78ms avg, 962 calls (total: 0.750s)
[23:01:50.073][INFO]           density grid loop (sparse): 53.58%, 0.42ms avg, 962 calls (total: 0.402s)
[23:01:50.073][INFO]           mc triangulation loop: 45.02%, 0.35ms avg, 962 calls (total: 0.338s)
[23:01:50.073][INFO]       stitching: 2.29%, 13.97ms avg, 1 call (total: 0.014s)
[23:01:50.073][INFO]         surface patch offset scan: 0.09%, 0.01ms avg, 1 call (total: 0.000s)
[23:01:50.073][INFO]         copy interior verts/tris: 59.74%, 8.35ms avg, 1 call (total: 0.008s)
[23:01:50.073][INFO]         deduplicate exterior verts: 27.07%, 3.78ms avg, 1 call (total: 0.004s)
[23:01:50.073][INFO]         copy exterior tris: 12.29%, 1.72ms avg, 1 call (total: 0.002s)
[23:01:50.073][INFO]     postprocessing: 38.76%, 422.76ms avg, 1 call (total: 0.423s)
[23:01:50.073][INFO]       copy mesh for cleanup: 2.11%, 8.91ms avg, 1 call (total: 0.009s)
[23:01:50.073][INFO]       marching_cubes_cleanup: 56.79%, 240.11ms avg, 1 call (total: 0.240s)
[23:01:50.073][INFO]         determine nearest grid points: 0.92%, 2.21ms avg, 1 call (total: 0.002s)
[23:01:50.074][INFO]         mesh displacement: 98.93%, 237.54ms avg, 1 call (total: 0.238s)
[23:01:50.074][INFO]           construct_half_edge_mesh: 23.91%, 56.80ms avg, 1 call (total: 0.057s)
[23:01:50.074][INFO]             sort edges by vertex: 33.06%, 18.78ms avg, 1 call (total: 0.019s)
[23:01:50.074][INFO]             find opposite edges: 21.70%, 12.32ms avg, 1 call (total: 0.012s)
[23:01:50.074][INFO]             number half-edges: 23.97%, 13.62ms avg, 1 call (total: 0.014s)
[23:01:50.074][INFO]             create half-edges: 7.24%, 4.11ms avg, 1 call (total: 0.004s)
[23:01:50.074][INFO]             collect vertex connectivity: 12.85%, 7.30ms avg, 1 call (total: 0.007s)
[23:01:50.074][INFO]           mesh displacement iteration: 66.76%, 52.86ms avg, 3 calls (total: 0.159s)
[23:01:50.074][INFO]             find collapse candidates: 7.16%, 3.78ms avg, 3 calls (total: 0.011s)
[23:01:50.074][INFO]           into_parts: 8.56%, 20.34ms avg, 1 call (total: 0.020s)
[23:01:50.074][INFO]       initialize interpolator: 11.58%, 48.96ms avg, 1 call (total: 0.049s)
[23:01:50.074][INFO]         build sorted cell grid: 99.97%, 48.94ms avg, 1 call (total: 0.049s)
[23:01:50.074][INFO]       compute smoothing weights: 9.39%, 39.68ms avg, 1 call (total: 0.040s)
[23:01:50.074][INFO]         interpolate weighted neighbor counts: 98.61%, 39.12ms avg, 1 call (total: 0.039s)
[23:01:50.074][INFO]           interpolate_quantity_inplace: 99.99%, 39.12ms avg, 1 call (total: 0.039s)
[23:01:50.074][INFO]       mesh smoothing: 7.43%, 31.39ms avg, 1 call (total: 0.031s)
[23:01:50.074][INFO]         laplacian_smoothing: 99.85%, 31.35ms avg, 1 call (total: 0.031s)
[23:01:50.074][INFO]           laplacian_smoothing iter: 96.93%, 2.03ms avg, 15 calls (total: 0.030s)
[23:01:50.074][INFO]       compute normals: 8.00%, 33.82ms avg, 1 call (total: 0.034s)
[23:01:50.074][INFO]         mesh.par_vertex_normals: 39.79%, 13.45ms avg, 1 call (total: 0.013s)
[23:01:50.074][INFO]         par_laplacian_smoothing_normals_inplace: 57.65%, 19.49ms avg, 1 call (total: 0.019s)
[23:01:50.074][INFO]           smoothing iteration: 99.47%, 1.94ms avg, 10 calls (total: 0.019s)
[23:01:50.074][INFO]       free vertex connectivity: 4.68%, 19.81ms avg, 1 call (total: 0.020s)
[23:01:50.074][INFO]     write surface mesh to file: 2.99%, 32.65ms avg, 1 call (total: 0.033s)
[23:01:50.074][INFO]       write_vtk: 99.78%, 32.58ms avg, 1 call (total: 0.033s)
[23:01:50.074][INFO]         convert to vtk data set: 20.87%, 6.80ms avg, 1 call (total: 0.007s)
[23:01:50.074][INFO]         encode vtk file: 49.56%, 16.15ms avg, 1 call (total: 0.016s)
[23:01:50.074][INFO]         write file: 29.49%, 9.61ms avg, 1 call (total: 0.010s)
[23:01:50.074][INFO] Finished at 2026-12-01T23:01:50.074077+01:00.
```

</details>

## Unreleased (faster SPH interpolation)

Measured on 2026-12-01 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up SPH interpolation and freeing of the vertex connectivity" (the binary still reports version 0.14.2).
Total: **1.21 s** (median of 5 runs, range 1.20 s to 1.24 s).

Changes since the previous entry: faster SPH interpolation (column index for the sorted cell grid, branch-free collection of neighbors, faster construction) and parallel freeing of the vertex connectivity after post-processing (see [CHANGELOG](CHANGELOG.md)).
The runs were interleaved with runs of the previous commit, which took 1.27 s (median) in the same session, i.e. the machine was about 4% slower than for the previous entry.

<details>
<summary>Full log</summary>

```
[21:46:53.751][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[21:46:53.751][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=1.5 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:46:53.751][INFO] Using single precision (f32) for surface reconstruction.
[21:46:53.751][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:46:53.776][INFO] Successfully read dataset with 13353401 particle positions.
[21:46:53.776][INFO] Vectorization enabled with support detected for NEON instructions.
[21:46:53.777][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:46:53.777][INFO] The ghost margin volume per subdomain is 42.38% of the subdomain volume
[21:46:53.777][INFO] The ghost margin per subdomain is 3.03 MC cells or 0.05 subdomains wide
[21:46:53.777][INFO] Number of subdomains: 82156 (47x23x76)
[21:46:53.777][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:46:53.777][INFO] Number of MC cells globally: 21536702464 (3008x1472x4864)
[21:46:53.777][INFO] Starting classification of particles into subdomains.
[21:46:53.839][INFO] Starting computation of global density vector.
[21:46:54.162][INFO] Largest subdomain has 167861 particles.
[21:46:54.162][INFO] Subdomains with 8393 or less particles will be considered sparse.
[21:46:54.162][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:46:54.457][INFO] Starting stitching of subdomain meshes to global mesh.
[21:46:54.474][INFO] Global mesh has 3037970 vertices and 6069264 triangles.
[21:46:54.484][INFO] Post-processing: Performing mesh cleanup
[21:46:54.748][INFO] Post-processing: Cleanup reduced number of vertices to 62.99% and number of triangles to 62.97% of original mesh.
[21:46:54.748][INFO] Post-processing: Initializing interpolator...
[21:46:54.748][INFO] Constructing global acceleration structure for SPH interpolation to 1913502 vertices...
[21:46:54.798][INFO] Post-processing: Computing smoothing weights...
[21:46:54.838][INFO] Post-processing: Smoothing mesh...
[21:46:54.870][INFO] Post-processing: Computing surface normals...
[21:46:54.870][INFO] Using area weighted triangle normals for surface normals
[21:46:54.883][INFO] Post-processing: Smoothing normals...
[21:46:54.927][INFO] Writing mesh with 1913502 vertices and 3821924 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:46:54.966][INFO] Successfully wrote mesh to file.
[21:46:54.966][INFO] Successfully finished processing all inputs.
[21:46:54.966][INFO] Timings:
[21:46:54.966][INFO] reconstruct subcommand: 100.00%, 1214.81ms avg, 1 call (total: 1.215s)
[21:46:54.966][INFO]   surface reconstruction: 100.00%, 1214.77ms avg, 1 call (total: 1.215s)
[21:46:54.966][INFO]     loading particle positions: 2.00%, 24.27ms avg, 1 call (total: 0.024s)
[21:46:54.966][INFO]     compute minimum enclosing aabb: 0.12%, 1.48ms avg, 1 call (total: 0.001s)
[21:46:54.966][INFO]     surface reconstruction subdomain-grid: 58.15%, 706.43ms avg, 1 call (total: 0.706s)
[21:46:54.966][INFO]       decomposition: 8.77%, 61.96ms avg, 1 call (total: 0.062s)
[21:46:54.966][INFO]         classifying particles: 24.07%, 14.91ms avg, 1 call (total: 0.015s)
[21:46:54.966][INFO]         merging TL per cell particle counters: 0.43%, 0.27ms avg, 1 call (total: 0.000s)
[21:46:54.966][INFO]         initializing flat subdomain data and index mapping: 0.07%, 0.04ms avg, 1 call (total: 0.000s)
[21:46:54.966][INFO]         copying particles to subdomains: 63.94%, 39.61ms avg, 1 call (total: 0.040s)
[21:46:54.966][INFO]         sort subdomain particles: 11.45%, 7.09ms avg, 1 call (total: 0.007s)
[21:46:54.966][INFO]       compute_global_density_vector: 45.64%, 322.39ms avg, 1 call (total: 0.322s)
[21:46:54.966][INFO]         subdomain density computation: ≈100.00%, 3.89ms avg, 1275 calls (total: 4.960s)
[21:46:54.966][INFO]           collect subdomain data: 0.51%, 0.02ms avg, 1275 calls (total: 0.025s)
[21:46:54.966][INFO]           initialize particle filter: 0.33%, 0.01ms avg, 1275 calls (total: 0.016s)
[21:46:54.966][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 66.40%, 2.58ms avg, 1275 calls (total: 3.293s)
[21:46:54.966][INFO]             sort particles into dense cell grid: 3.48%, 0.09ms avg, 1275 calls (total: 0.115s)
[21:46:54.966][INFO]             collect particle neighbors: 96.34%, 2.49ms avg, 1275 calls (total: 3.173s)
[21:46:54.966][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 31.15%, 1.21ms avg, 1275 calls (total: 1.545s)
[21:46:54.966][INFO]           update global density values: 1.56%, 0.06ms avg, 1275 calls (total: 0.077s)
[21:46:54.966][INFO]       reconstruction: 41.82%, 295.44ms avg, 1 call (total: 0.295s)
[21:46:54.966][INFO]         subdomain reconstruction (sparse): ≈15.52%, 0.80ms avg, 962 calls (total: 0.772s)
[21:46:54.966][INFO]           density grid loop (sparse): 53.25%, 0.43ms avg, 962 calls (total: 0.411s)
[21:46:54.966][INFO]           mc triangulation loop: 45.07%, 0.36ms avg, 962 calls (total: 0.348s)
[21:46:54.966][INFO]         subdomain reconstruction (dense): ≈84.48%, 13.43ms avg, 313 calls (total: 4.203s)
[21:46:54.966][INFO]           density grid loop (neon): 82.19%, 11.04ms avg, 313 calls (total: 3.455s)
[21:46:54.966][INFO]           mc triangulation loop: 17.10%, 2.30ms avg, 313 calls (total: 0.719s)
[21:46:54.966][INFO]       stitching: 2.33%, 16.45ms avg, 1 call (total: 0.016s)
[21:46:54.966][INFO]         surface patch offset scan: 0.11%, 0.02ms avg, 1 call (total: 0.000s)
[21:46:54.966][INFO]         copy interior verts/tris: 59.44%, 9.78ms avg, 1 call (total: 0.010s)
[21:46:54.966][INFO]         deduplicate exterior verts: 28.79%, 4.74ms avg, 1 call (total: 0.005s)
[21:46:54.966][INFO]         copy exterior tris: 10.86%, 1.79ms avg, 1 call (total: 0.002s)
[21:46:54.966][INFO]     postprocessing: 36.52%, 443.68ms avg, 1 call (total: 0.444s)
[21:46:54.966][INFO]       copy mesh for cleanup: 3.02%, 13.41ms avg, 1 call (total: 0.013s)
[21:46:54.966][INFO]       marching_cubes_cleanup: 56.51%, 250.71ms avg, 1 call (total: 0.251s)
[21:46:54.966][INFO]         determine nearest grid points: 0.87%, 2.18ms avg, 1 call (total: 0.002s)
[21:46:54.966][INFO]         mesh displacement: 98.76%, 247.59ms avg, 1 call (total: 0.248s)
[21:46:54.966][INFO]           construct_half_edge_mesh: 22.69%, 56.18ms avg, 1 call (total: 0.056s)
[21:46:54.967][INFO]             sort edges by vertex: 31.68%, 17.80ms avg, 1 call (total: 0.018s)
[21:46:54.967][INFO]             find opposite edges: 22.00%, 12.36ms avg, 1 call (total: 0.012s)
[21:46:54.967][INFO]             number half-edges: 24.08%, 13.53ms avg, 1 call (total: 0.014s)
[21:46:54.967][INFO]             create half-edges: 7.25%, 4.07ms avg, 1 call (total: 0.004s)
[21:46:54.967][INFO]             collect vertex connectivity: 12.85%, 7.22ms avg, 1 call (total: 0.007s)
[21:46:54.967][INFO]           mesh displacement iteration: 67.83%, 55.98ms avg, 3 calls (total: 0.168s)
[21:46:54.967][INFO]             find collapse candidates: 7.07%, 3.96ms avg, 3 calls (total: 0.012s)
[21:46:54.967][INFO]           into_parts: 8.61%, 21.31ms avg, 1 call (total: 0.021s)
[21:46:54.967][INFO]       initialize interpolator: 11.37%, 50.44ms avg, 1 call (total: 0.050s)
[21:46:54.967][INFO]         build sorted cell grid: 99.97%, 50.42ms avg, 1 call (total: 0.050s)
[21:46:54.967][INFO]       compute smoothing weights: 9.01%, 39.98ms avg, 1 call (total: 0.040s)
[21:46:54.967][INFO]         interpolate weighted neighbor counts: 99.04%, 39.60ms avg, 1 call (total: 0.040s)
[21:46:54.967][INFO]           interpolate_quantity_inplace: 99.99%, 39.60ms avg, 1 call (total: 0.040s)
[21:46:54.967][INFO]       mesh smoothing: 7.08%, 31.40ms avg, 1 call (total: 0.031s)
[21:46:54.967][INFO]         laplacian_smoothing: 99.82%, 31.34ms avg, 1 call (total: 0.031s)
[21:46:54.967][INFO]           laplacian_smoothing iter: 97.92%, 2.05ms avg, 15 calls (total: 0.031s)
[21:46:54.967][INFO]       compute normals: 8.12%, 36.04ms avg, 1 call (total: 0.036s)
[21:46:54.967][INFO]         mesh.par_vertex_normals: 37.23%, 13.42ms avg, 1 call (total: 0.013s)
[21:46:54.967][INFO]         par_laplacian_smoothing_normals_inplace: 58.47%, 21.08ms avg, 1 call (total: 0.021s)
[21:46:54.967][INFO]           smoothing iteration: 97.96%, 2.06ms avg, 10 calls (total: 0.021s)
[21:46:54.967][INFO]       free vertex connectivity: 4.87%, 21.60ms avg, 1 call (total: 0.022s)
[21:46:54.967][INFO]     write surface mesh to file: 3.20%, 38.83ms avg, 1 call (total: 0.039s)
[21:46:54.967][INFO]       write_vtk: 99.78%, 38.75ms avg, 1 call (total: 0.039s)
[21:46:54.967][INFO]         convert to vtk data set: 19.12%, 7.41ms avg, 1 call (total: 0.007s)
[21:46:54.967][INFO]         encode vtk file: 41.79%, 16.19ms avg, 1 call (total: 0.016s)
[21:46:54.967][INFO]         write file: 39.02%, 15.12ms avg, 1 call (total: 0.015s)
[21:46:54.967][INFO] Finished at 2026-12-01T21:46:54.967077+01:00.
```

</details>

## Unreleased (faster file input and output)

Measured on 2026-12-01 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up reading XYZ files and writing VTK files" (the binary still reports version 0.14.2).
Total: **1.22 s** (median of 5 runs, range 1.22 s to 1.24 s).

Changes since the previous entry: faster reading of the XYZ particle file and writing of the VTK mesh file (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[21:18:56.631][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[21:18:56.631][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=1.5 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[21:18:56.631][INFO] Using single precision (f32) for surface reconstruction.
[21:18:56.631][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[21:18:56.655][INFO] Successfully read dataset with 13353401 particle positions.
[21:18:56.655][INFO] Vectorization enabled with support detected for NEON instructions.
[21:18:56.657][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[21:18:56.657][INFO] The ghost margin volume per subdomain is 42.38% of the subdomain volume
[21:18:56.657][INFO] The ghost margin per subdomain is 3.03 MC cells or 0.05 subdomains wide
[21:18:56.657][INFO] Number of subdomains: 82156 (47x23x76)
[21:18:56.657][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[21:18:56.657][INFO] Number of MC cells globally: 21536702464 (3008x1472x4864)
[21:18:56.657][INFO] Starting classification of particles into subdomains.
[21:18:56.716][INFO] Starting computation of global density vector.
[21:18:57.018][INFO] Largest subdomain has 167861 particles.
[21:18:57.018][INFO] Subdomains with 8393 or less particles will be considered sparse.
[21:18:57.018][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[21:18:57.309][INFO] Starting stitching of subdomain meshes to global mesh.
[21:18:57.324][INFO] Global mesh has 3037970 vertices and 6069264 triangles.
[21:18:57.328][INFO] Post-processing: Performing mesh cleanup
[21:18:57.580][INFO] Post-processing: Cleanup reduced number of vertices to 62.99% and number of triangles to 62.97% of original mesh.
[21:18:57.580][INFO] Post-processing: Initializing interpolator...
[21:18:57.580][INFO] Constructing global acceleration structure for SPH interpolation to 1913502 vertices...
[21:18:57.638][INFO] Post-processing: Computing smoothing weights...
[21:18:57.707][INFO] Post-processing: Smoothing mesh...
[21:18:57.740][INFO] Post-processing: Computing surface normals...
[21:18:57.740][INFO] Using area weighted triangle normals for surface normals
[21:18:57.754][INFO] Post-processing: Smoothing normals...
[21:18:57.813][INFO] Writing mesh with 1913502 vertices and 3821924 cells to "out/canyon_13353401_particles_surface.vtk"...
[21:18:57.850][INFO] Successfully wrote mesh to file.
[21:18:57.850][INFO] Successfully finished processing all inputs.
[21:18:57.850][INFO] Timings:
[21:18:57.850][INFO] reconstruct subcommand: 100.00%, 1218.32ms avg, 1 call (total: 1.218s)
[21:18:57.850][INFO]   surface reconstruction: 100.00%, 1218.28ms avg, 1 call (total: 1.218s)
[21:18:57.850][INFO]     loading particle positions: 1.97%, 24.01ms avg, 1 call (total: 0.024s)
[21:18:57.850][INFO]     compute minimum enclosing aabb: 0.10%, 1.27ms avg, 1 call (total: 0.001s)
[21:18:57.850][INFO]     surface reconstruction subdomain-grid: 55.15%, 671.82ms avg, 1 call (total: 0.672s)
[21:18:57.850][INFO]       decomposition: 8.89%, 59.76ms avg, 1 call (total: 0.060s)
[21:18:57.850][INFO]         classifying particles: 25.33%, 15.13ms avg, 1 call (total: 0.015s)
[21:18:57.850][INFO]         merging TL per cell particle counters: 0.38%, 0.22ms avg, 1 call (total: 0.000s)
[21:18:57.850][INFO]         initializing flat subdomain data and index mapping: 0.08%, 0.05ms avg, 1 call (total: 0.000s)
[21:18:57.850][INFO]         copying particles to subdomains: 62.30%, 37.23ms avg, 1 call (total: 0.037s)
[21:18:57.850][INFO]         sort subdomain particles: 11.84%, 7.08ms avg, 1 call (total: 0.007s)
[21:18:57.850][INFO]       compute_global_density_vector: 44.94%, 301.94ms avg, 1 call (total: 0.302s)
[21:18:57.850][INFO]         subdomain density computation: ≈100.00%, 3.80ms avg, 1275 calls (total: 4.846s)
[21:18:57.850][INFO]           collect subdomain data: 0.47%, 0.02ms avg, 1275 calls (total: 0.023s)
[21:18:57.850][INFO]           initialize particle filter: 0.32%, 0.01ms avg, 1275 calls (total: 0.016s)
[21:18:57.850][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 66.48%, 2.53ms avg, 1275 calls (total: 3.222s)
[21:18:57.850][INFO]             sort particles into dense cell grid: 3.47%, 0.09ms avg, 1275 calls (total: 0.112s)
[21:18:57.850][INFO]             collect particle neighbors: 96.38%, 2.44ms avg, 1275 calls (total: 3.105s)
[21:18:57.850][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 31.16%, 1.18ms avg, 1275 calls (total: 1.510s)
[21:18:57.850][INFO]           update global density values: 1.53%, 0.06ms avg, 1275 calls (total: 0.074s)
[21:18:57.850][INFO]       reconstruction: 43.29%, 290.85ms avg, 1 call (total: 0.291s)
[21:18:57.850][INFO]         subdomain reconstruction (sparse): ≈15.59%, 0.79ms avg, 962 calls (total: 0.763s)
[21:18:57.850][INFO]           density grid loop (sparse): 53.00%, 0.42ms avg, 962 calls (total: 0.405s)
[21:18:57.850][INFO]           mc triangulation loop: 45.22%, 0.36ms avg, 962 calls (total: 0.345s)
[21:18:57.850][INFO]         subdomain reconstruction (dense): ≈84.41%, 13.20ms avg, 313 calls (total: 4.133s)
[21:18:57.850][INFO]           density grid loop (neon): 82.52%, 10.90ms avg, 313 calls (total: 3.410s)
[21:18:57.850][INFO]           mc triangulation loop: 16.83%, 2.22ms avg, 313 calls (total: 0.696s)
[21:18:57.850][INFO]       stitching: 2.12%, 14.22ms avg, 1 call (total: 0.014s)
[21:18:57.850][INFO]         surface patch offset scan: 0.11%, 0.02ms avg, 1 call (total: 0.000s)
[21:18:57.850][INFO]         copy interior verts/tris: 58.65%, 8.34ms avg, 1 call (total: 0.008s)
[21:18:57.850][INFO]         deduplicate exterior verts: 28.00%, 3.98ms avg, 1 call (total: 0.004s)
[21:18:57.850][INFO]         copy exterior tris: 12.41%, 1.77ms avg, 1 call (total: 0.002s)
[21:18:57.850][INFO]     postprocessing: 39.74%, 484.18ms avg, 1 call (total: 0.484s)
[21:18:57.850][INFO]       marching_cubes_cleanup: 49.92%, 241.68ms avg, 1 call (total: 0.242s)
[21:18:57.850][INFO]         determine nearest grid points: 0.91%, 2.20ms avg, 1 call (total: 0.002s)
[21:18:57.850][INFO]         mesh displacement: 98.88%, 238.97ms avg, 1 call (total: 0.239s)
[21:18:57.850][INFO]           construct_half_edge_mesh: 23.87%, 57.04ms avg, 1 call (total: 0.057s)
[21:18:57.850][INFO]             sort edges by vertex: 33.73%, 19.24ms avg, 1 call (total: 0.019s)
[21:18:57.850][INFO]             find opposite edges: 21.63%, 12.34ms avg, 1 call (total: 0.012s)
[21:18:57.850][INFO]             number half-edges: 23.42%, 13.36ms avg, 1 call (total: 0.013s)
[21:18:57.850][INFO]             create half-edges: 7.24%, 4.13ms avg, 1 call (total: 0.004s)
[21:18:57.850][INFO]             collect vertex connectivity: 12.99%, 7.41ms avg, 1 call (total: 0.007s)
[21:18:57.850][INFO]           mesh displacement iteration: 67.22%, 53.54ms avg, 3 calls (total: 0.161s)
[21:18:57.850][INFO]             find collapse candidates: 7.39%, 3.96ms avg, 3 calls (total: 0.012s)
[21:18:57.850][INFO]           into_parts: 8.35%, 19.96ms avg, 1 call (total: 0.020s)
[21:18:57.850][INFO]       initialize interpolator: 11.97%, 57.98ms avg, 1 call (total: 0.058s)
[21:18:57.850][INFO]         build sorted cell grid: 99.98%, 57.96ms avg, 1 call (total: 0.058s)
[21:18:57.850][INFO]       compute smoothing weights: 14.19%, 68.71ms avg, 1 call (total: 0.069s)
[21:18:57.850][INFO]         interpolate weighted neighbor counts: 99.29%, 68.22ms avg, 1 call (total: 0.068s)
[21:18:57.850][INFO]           interpolate_quantity_inplace: 99.99%, 68.21ms avg, 1 call (total: 0.068s)
[21:18:57.850][INFO]       mesh smoothing: 6.79%, 32.87ms avg, 1 call (total: 0.033s)
[21:18:57.850][INFO]         laplacian_smoothing: 99.86%, 32.83ms avg, 1 call (total: 0.033s)
[21:18:57.850][INFO]           laplacian_smoothing iter: 96.78%, 2.12ms avg, 15 calls (total: 0.032s)
[21:18:57.850][INFO]       compute normals: 7.28%, 35.25ms avg, 1 call (total: 0.035s)
[21:18:57.850][INFO]         mesh.par_vertex_normals: 40.20%, 14.17ms avg, 1 call (total: 0.014s)
[21:18:57.850][INFO]         par_laplacian_smoothing_normals_inplace: 57.49%, 20.27ms avg, 1 call (total: 0.020s)
[21:18:57.850][INFO]           smoothing iteration: 99.48%, 2.02ms avg, 10 calls (total: 0.020s)
[21:18:57.850][INFO]     write surface mesh to file: 3.03%, 36.92ms avg, 1 call (total: 0.037s)
[21:18:57.850][INFO]       write_vtk: 99.71%, 36.81ms avg, 1 call (total: 0.037s)
[21:18:57.850][INFO]         convert to vtk data set: 21.11%, 7.77ms avg, 1 call (total: 0.008s)
[21:18:57.850][INFO]         encode vtk file: 44.12%, 16.24ms avg, 1 call (total: 0.016s)
[21:18:57.850][INFO]         write file: 34.67%, 12.76ms avg, 1 call (total: 0.013s)
[21:18:57.850][INFO] Finished at 2026-12-01T21:18:57.850346+01:00.
```

</details>

## Unreleased (compact half-edges)

Measured on 2026-12-01 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Store half-edges compactly with 32-bit indices" (the binary still reports version 0.14.2).
Total: **1.28 s** (median of 5 runs, range 1.28 s to 1.33 s).

Changes since the previous entry: compact storage of the half-edges of `HalfEdgeTriMesh` with 32-bit indices, which speeds up the mesh cleanup (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[20:48:28.441][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[20:48:28.441][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=1.5 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[20:48:28.441][INFO] Using single precision (f32) for surface reconstruction.
[20:48:28.441][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[20:48:28.489][INFO] Successfully read dataset with 13353401 particle positions.
[20:48:28.489][INFO] Vectorization enabled with support detected for NEON instructions.
[20:48:28.491][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[20:48:28.491][INFO] The ghost margin volume per subdomain is 42.38% of the subdomain volume
[20:48:28.491][INFO] The ghost margin per subdomain is 3.03 MC cells or 0.05 subdomains wide
[20:48:28.491][INFO] Number of subdomains: 82156 (47x23x76)
[20:48:28.491][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[20:48:28.491][INFO] Number of MC cells globally: 21536702464 (3008x1472x4864)
[20:48:28.491][INFO] Starting classification of particles into subdomains.
[20:48:28.551][INFO] Starting computation of global density vector.
[20:48:28.862][INFO] Largest subdomain has 167861 particles.
[20:48:28.862][INFO] Subdomains with 8393 or less particles will be considered sparse.
[20:48:28.862][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[20:48:29.157][INFO] Starting stitching of subdomain meshes to global mesh.
[20:48:29.171][INFO] Global mesh has 3037970 vertices and 6069264 triangles.
[20:48:29.176][INFO] Post-processing: Performing mesh cleanup
[20:48:29.431][INFO] Post-processing: Cleanup reduced number of vertices to 62.99% and number of triangles to 62.97% of original mesh.
[20:48:29.431][INFO] Post-processing: Initializing interpolator...
[20:48:29.431][INFO] Constructing global acceleration structure for SPH interpolation to 1913502 vertices...
[20:48:29.488][INFO] Post-processing: Computing smoothing weights...
[20:48:29.557][INFO] Post-processing: Smoothing mesh...
[20:48:29.590][INFO] Post-processing: Computing surface normals...
[20:48:29.590][INFO] Using area weighted triangle normals for surface normals
[20:48:29.603][INFO] Post-processing: Smoothing normals...
[20:48:29.661][INFO] Writing mesh with 1913502 vertices and 3821924 cells to "out/canyon_13353401_particles_surface.vtk"...
[20:48:29.726][INFO] Successfully wrote mesh to file.
[20:48:29.726][INFO] Successfully finished processing all inputs.
[20:48:29.726][INFO] Timings:
[20:48:29.726][INFO] reconstruct subcommand: 100.00%, 1284.58ms avg, 1 call (total: 1.285s)
[20:48:29.726][INFO]   surface reconstruction: 100.00%, 1284.54ms avg, 1 call (total: 1.285s)
[20:48:29.726][INFO]     loading particle positions: 3.75%, 48.11ms avg, 1 call (total: 0.048s)
[20:48:29.726][INFO]     compute minimum enclosing aabb: 0.15%, 1.88ms avg, 1 call (total: 0.002s)
[20:48:29.726][INFO]     surface reconstruction subdomain-grid: 53.33%, 685.03ms avg, 1 call (total: 0.685s)
[20:48:29.726][INFO]       decomposition: 8.78%, 60.13ms avg, 1 call (total: 0.060s)
[20:48:29.726][INFO]         classifying particles: 24.89%, 14.97ms avg, 1 call (total: 0.015s)
[20:48:29.726][INFO]         merging TL per cell particle counters: 0.58%, 0.35ms avg, 1 call (total: 0.000s)
[20:48:29.726][INFO]         initializing flat subdomain data and index mapping: 0.07%, 0.04ms avg, 1 call (total: 0.000s)
[20:48:29.726][INFO]         copying particles to subdomains: 62.50%, 37.58ms avg, 1 call (total: 0.038s)
[20:48:29.726][INFO]         sort subdomain particles: 11.91%, 7.16ms avg, 1 call (total: 0.007s)
[20:48:29.726][INFO]       compute_global_density_vector: 45.41%, 311.06ms avg, 1 call (total: 0.311s)
[20:48:29.726][INFO]         subdomain density computation: ≈100.00%, 3.88ms avg, 1275 calls (total: 4.942s)
[20:48:29.726][INFO]           collect subdomain data: 0.48%, 0.02ms avg, 1275 calls (total: 0.024s)
[20:48:29.726][INFO]           initialize particle filter: 0.34%, 0.01ms avg, 1275 calls (total: 0.017s)
[20:48:29.726][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 65.80%, 2.55ms avg, 1275 calls (total: 3.252s)
[20:48:29.726][INFO]             sort particles into dense cell grid: 3.40%, 0.09ms avg, 1275 calls (total: 0.111s)
[20:48:29.726][INFO]             collect particle neighbors: 96.45%, 2.46ms avg, 1275 calls (total: 3.137s)
[20:48:29.726][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 31.07%, 1.20ms avg, 1275 calls (total: 1.536s)
[20:48:29.726][INFO]           update global density values: 2.28%, 0.09ms avg, 1275 calls (total: 0.113s)
[20:48:29.726][INFO]       reconstruction: 43.02%, 294.69ms avg, 1 call (total: 0.295s)
[20:48:29.726][INFO]         subdomain reconstruction (sparse): ≈15.31%, 0.78ms avg, 962 calls (total: 0.755s)
[20:48:29.726][INFO]           density grid loop (sparse): 53.25%, 0.42ms avg, 962 calls (total: 0.402s)
[20:48:29.726][INFO]           mc triangulation loop: 45.08%, 0.35ms avg, 962 calls (total: 0.340s)
[20:48:29.726][INFO]         subdomain reconstruction (dense): ≈84.69%, 13.34ms avg, 313 calls (total: 4.177s)
[20:48:29.726][INFO]           density grid loop (neon): 82.70%, 11.03ms avg, 313 calls (total: 3.454s)
[20:48:29.726][INFO]           mc triangulation loop: 16.64%, 2.22ms avg, 313 calls (total: 0.695s)
[20:48:29.726][INFO]       stitching: 2.08%, 14.24ms avg, 1 call (total: 0.014s)
[20:48:29.726][INFO]         surface patch offset scan: 0.11%, 0.02ms avg, 1 call (total: 0.000s)
[20:48:29.726][INFO]         copy interior verts/tris: 59.75%, 8.51ms avg, 1 call (total: 0.009s)
[20:48:29.726][INFO]         deduplicate exterior verts: 27.53%, 3.92ms avg, 1 call (total: 0.004s)
[20:48:29.726][INFO]         copy exterior tris: 11.76%, 1.68ms avg, 1 call (total: 0.002s)
[20:48:29.726][INFO]     postprocessing: 37.75%, 484.97ms avg, 1 call (total: 0.485s)
[20:48:29.726][INFO]       marching_cubes_cleanup: 50.75%, 246.10ms avg, 1 call (total: 0.246s)
[20:48:29.726][INFO]         determine nearest grid points: 0.97%, 2.38ms avg, 1 call (total: 0.002s)
[20:48:29.726][INFO]         mesh displacement: 98.87%, 243.33ms avg, 1 call (total: 0.243s)
[20:48:29.726][INFO]           construct_half_edge_mesh: 23.09%, 56.20ms avg, 1 call (total: 0.056s)
[20:48:29.726][INFO]             sort edges by vertex: 33.11%, 18.61ms avg, 1 call (total: 0.019s)
[20:48:29.726][INFO]             find opposite edges: 21.98%, 12.35ms avg, 1 call (total: 0.012s)
[20:48:29.726][INFO]             number half-edges: 22.88%, 12.86ms avg, 1 call (total: 0.013s)
[20:48:29.726][INFO]             create half-edges: 7.37%, 4.14ms avg, 1 call (total: 0.004s)
[20:48:29.726][INFO]             collect vertex connectivity: 13.40%, 7.53ms avg, 1 call (total: 0.008s)
[20:48:29.726][INFO]           mesh displacement iteration: 66.88%, 54.25ms avg, 3 calls (total: 0.163s)
[20:48:29.726][INFO]             find collapse candidates: 7.18%, 3.89ms avg, 3 calls (total: 0.012s)
[20:48:29.726][INFO]           into_parts: 9.35%, 22.76ms avg, 1 call (total: 0.023s)
[20:48:29.726][INFO]       initialize interpolator: 11.81%, 57.29ms avg, 1 call (total: 0.057s)
[20:48:29.726][INFO]         build sorted cell grid: 99.97%, 57.27ms avg, 1 call (total: 0.057s)
[20:48:29.726][INFO]       compute smoothing weights: 14.19%, 68.82ms avg, 1 call (total: 0.069s)
[20:48:29.726][INFO]         interpolate weighted neighbor counts: 99.08%, 68.19ms avg, 1 call (total: 0.068s)
[20:48:29.726][INFO]           interpolate_quantity_inplace: 99.99%, 68.18ms avg, 1 call (total: 0.068s)
[20:48:29.726][INFO]       mesh smoothing: 6.67%, 32.33ms avg, 1 call (total: 0.032s)
[20:48:29.726][INFO]         laplacian_smoothing: 99.85%, 32.28ms avg, 1 call (total: 0.032s)
[20:48:29.726][INFO]           laplacian_smoothing iter: 97.27%, 2.09ms avg, 15 calls (total: 0.031s)
[20:48:29.726][INFO]       compute normals: 7.08%, 34.36ms avg, 1 call (total: 0.034s)
[20:48:29.726][INFO]         mesh.par_vertex_normals: 39.28%, 13.49ms avg, 1 call (total: 0.013s)
[20:48:29.726][INFO]         par_laplacian_smoothing_normals_inplace: 58.36%, 20.05ms avg, 1 call (total: 0.020s)
[20:48:29.726][INFO]           smoothing iteration: 99.48%, 1.99ms avg, 10 calls (total: 0.020s)
[20:48:29.726][INFO]     write surface mesh to file: 5.02%, 64.48ms avg, 1 call (total: 0.064s)
[20:48:29.726][INFO]       write_vtk: 99.77%, 64.33ms avg, 1 call (total: 0.064s)
[20:48:29.726][INFO] Finished at 2026-12-01T20:48:29.726321+01:00.
```

</details>

## Unreleased (parallel half-edge mesh construction)

Measured on 2026-12-01 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up mesh cleanup by constructing the half-edge mesh in parallel" (the binary still reports version 0.14.2).
Total: **1.35 s** (median of 5 runs, range 1.33 s to 1.38 s).

Changes since the previous entry: parallel construction of the half-edge mesh and parallel garbage collection in the mesh cleanup (`marching_cubes_cleanup`), cheaper edge collapses (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[20:04:33.802][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[20:04:33.802][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=1.5 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[20:04:33.802][INFO] Using single precision (f32) for surface reconstruction.
[20:04:33.802][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[20:04:33.849][INFO] Successfully read dataset with 13353401 particle positions.
[20:04:33.849][INFO] Vectorization enabled with support detected for NEON instructions.
[20:04:33.851][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[20:04:33.851][INFO] The ghost margin volume per subdomain is 42.38% of the subdomain volume
[20:04:33.851][INFO] The ghost margin per subdomain is 3.03 MC cells or 0.05 subdomains wide
[20:04:33.851][INFO] Number of subdomains: 82156 (47x23x76)
[20:04:33.851][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[20:04:33.851][INFO] Number of MC cells globally: 21536702464 (3008x1472x4864)
[20:04:33.851][INFO] Starting classification of particles into subdomains.
[20:04:33.916][INFO] Starting computation of global density vector.
[20:04:34.229][INFO] Largest subdomain has 167861 particles.
[20:04:34.229][INFO] Subdomains with 8393 or less particles will be considered sparse.
[20:04:34.229][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[20:04:34.520][INFO] Starting stitching of subdomain meshes to global mesh.
[20:04:34.537][INFO] Global mesh has 3037970 vertices and 6069264 triangles.
[20:04:34.541][INFO] Post-processing: Performing mesh cleanup
[20:04:34.841][INFO] Post-processing: Cleanup reduced number of vertices to 62.99% and number of triangles to 62.97% of original mesh.
[20:04:34.841][INFO] Post-processing: Initializing interpolator...
[20:04:34.841][INFO] Constructing global acceleration structure for SPH interpolation to 1913502 vertices...
[20:04:34.900][INFO] Post-processing: Computing smoothing weights...
[20:04:34.969][INFO] Post-processing: Smoothing mesh...
[20:04:35.001][INFO] Post-processing: Computing surface normals...
[20:04:35.001][INFO] Using area weighted triangle normals for surface normals
[20:04:35.022][INFO] Post-processing: Smoothing normals...
[20:04:35.088][INFO] Writing mesh with 1913502 vertices and 3821924 cells to "out/canyon_13353401_particles_surface.vtk"...
[20:04:35.150][INFO] Successfully wrote mesh to file.
[20:04:35.150][INFO] Successfully finished processing all inputs.
[20:04:35.150][INFO] Timings:
[20:04:35.150][INFO] reconstruct subcommand: 100.00%, 1347.95ms avg, 1 call (total: 1.348s)
[20:04:35.150][INFO]   surface reconstruction: 100.00%, 1347.91ms avg, 1 call (total: 1.348s)
[20:04:35.151][INFO]     loading particle positions: 3.48%, 46.85ms avg, 1 call (total: 0.047s)
[20:04:35.151][INFO]     compute minimum enclosing aabb: 0.14%, 1.87ms avg, 1 call (total: 0.002s)
[20:04:35.151][INFO]     surface reconstruction subdomain-grid: 51.20%, 690.12ms avg, 1 call (total: 0.690s)
[20:04:35.151][INFO]       decomposition: 9.38%, 64.72ms avg, 1 call (total: 0.065s)
[20:04:35.151][INFO]         classifying particles: 23.45%, 15.18ms avg, 1 call (total: 0.015s)
[20:04:35.151][INFO]         merging TL per cell particle counters: 0.31%, 0.20ms avg, 1 call (total: 0.000s)
[20:04:35.151][INFO]         initializing flat subdomain data and index mapping: 0.06%, 0.04ms avg, 1 call (total: 0.000s)
[20:04:35.151][INFO]         copying particles to subdomains: 65.19%, 42.19ms avg, 1 call (total: 0.042s)
[20:04:35.151][INFO]         sort subdomain particles: 10.94%, 7.08ms avg, 1 call (total: 0.007s)
[20:04:35.151][INFO]       compute_global_density_vector: 45.29%, 312.57ms avg, 1 call (total: 0.313s)
[20:04:35.151][INFO]         subdomain density computation: ≈100.00%, 3.79ms avg, 1275 calls (total: 4.827s)
[20:04:35.151][INFO]           collect subdomain data: 0.49%, 0.02ms avg, 1275 calls (total: 0.024s)
[20:04:35.151][INFO]           initialize particle filter: 0.34%, 0.01ms avg, 1275 calls (total: 0.016s)
[20:04:35.151][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 67.48%, 2.55ms avg, 1275 calls (total: 3.257s)
[20:04:35.151][INFO]             sort particles into dense cell grid: 3.36%, 0.09ms avg, 1275 calls (total: 0.110s)
[20:04:35.151][INFO]             collect particle neighbors: 96.50%, 2.47ms avg, 1275 calls (total: 3.143s)
[20:04:35.151][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 30.36%, 1.15ms avg, 1275 calls (total: 1.466s)
[20:04:35.151][INFO]           update global density values: 1.30%, 0.05ms avg, 1275 calls (total: 0.063s)
[20:04:35.151][INFO]       reconstruction: 42.29%, 291.88ms avg, 1 call (total: 0.292s)
[20:04:35.151][INFO]         subdomain reconstruction (sparse): ≈15.14%, 0.78ms avg, 962 calls (total: 0.750s)
[20:04:35.151][INFO]           density grid loop (sparse): 53.52%, 0.42ms avg, 962 calls (total: 0.401s)
[20:04:35.151][INFO]           mc triangulation loop: 44.98%, 0.35ms avg, 962 calls (total: 0.337s)
[20:04:35.151][INFO]         subdomain reconstruction (dense): ≈84.86%, 13.44ms avg, 313 calls (total: 4.206s)
[20:04:35.151][INFO]           density grid loop (neon): 82.67%, 11.11ms avg, 313 calls (total: 3.477s)
[20:04:35.151][INFO]           mc triangulation loop: 16.72%, 2.25ms avg, 313 calls (total: 0.703s)
[20:04:35.151][INFO]       stitching: 2.31%, 15.94ms avg, 1 call (total: 0.016s)
[20:04:35.151][INFO]         surface patch offset scan: 0.11%, 0.02ms avg, 1 call (total: 0.000s)
[20:04:35.151][INFO]         copy interior verts/tris: 63.26%, 10.08ms avg, 1 call (total: 0.010s)
[20:04:35.151][INFO]         deduplicate exterior verts: 25.06%, 3.99ms avg, 1 call (total: 0.004s)
[20:04:35.151][INFO]         copy exterior tris: 10.87%, 1.73ms avg, 1 call (total: 0.002s)
[20:04:35.151][INFO]     postprocessing: 40.55%, 546.59ms avg, 1 call (total: 0.547s)
[20:04:35.151][INFO]       marching_cubes_cleanup: 53.09%, 290.16ms avg, 1 call (total: 0.290s)
[20:04:35.151][INFO]         determine nearest grid points: 0.79%, 2.30ms avg, 1 call (total: 0.002s)
[20:04:35.151][INFO]         mesh displacement: 99.20%, 287.83ms avg, 1 call (total: 0.288s)
[20:04:35.151][INFO]           construct_half_edge_mesh: 26.21%, 75.43ms avg, 1 call (total: 0.075s)
[20:04:35.151][INFO]             sort edges by vertex: 23.68%, 17.86ms avg, 1 call (total: 0.018s)
[20:04:35.151][INFO]             find opposite edges: 17.19%, 12.96ms avg, 1 call (total: 0.013s)
[20:04:35.151][INFO]             number half-edges: 18.31%, 13.81ms avg, 1 call (total: 0.014s)
[20:04:35.151][INFO]             create half-edges: 29.73%, 22.43ms avg, 1 call (total: 0.022s)
[20:04:35.151][INFO]             collect vertex connectivity: 9.57%, 7.22ms avg, 1 call (total: 0.007s)
[20:04:35.151][INFO]           mesh displacement iteration: 65.25%, 62.60ms avg, 3 calls (total: 0.188s)
[20:04:35.151][INFO]             find collapse candidates: 12.29%, 7.69ms avg, 3 calls (total: 0.023s)
[20:04:35.151][INFO]           into_parts: 8.17%, 23.53ms avg, 1 call (total: 0.024s)
[20:04:35.151][INFO]       initialize interpolator: 10.84%, 59.27ms avg, 1 call (total: 0.059s)
[20:04:35.151][INFO]         build sorted cell grid: 99.97%, 59.25ms avg, 1 call (total: 0.059s)
[20:04:35.151][INFO]       compute smoothing weights: 12.54%, 68.51ms avg, 1 call (total: 0.069s)
[20:04:35.151][INFO]         interpolate weighted neighbor counts: 98.99%, 67.82ms avg, 1 call (total: 0.068s)
[20:04:35.151][INFO]           interpolate_quantity_inplace: 99.99%, 67.82ms avg, 1 call (total: 0.068s)
[20:04:35.151][INFO]       mesh smoothing: 5.88%, 32.16ms avg, 1 call (total: 0.032s)
[20:04:35.151][INFO]         laplacian_smoothing: 99.83%, 32.10ms avg, 1 call (total: 0.032s)
[20:04:35.151][INFO]           laplacian_smoothing iter: 98.01%, 2.10ms avg, 15 calls (total: 0.031s)
[20:04:35.151][INFO]       compute normals: 7.84%, 42.83ms avg, 1 call (total: 0.043s)
[20:04:35.151][INFO]         mesh.par_vertex_normals: 49.19%, 21.07ms avg, 1 call (total: 0.021s)
[20:04:35.151][INFO]         par_laplacian_smoothing_normals_inplace: 47.97%, 20.55ms avg, 1 call (total: 0.021s)
[20:04:35.151][INFO]           smoothing iteration: 99.50%, 2.04ms avg, 10 calls (total: 0.020s)
[20:04:35.151][INFO]     write surface mesh to file: 4.63%, 62.41ms avg, 1 call (total: 0.062s)
[20:04:35.151][INFO]       write_vtk: 99.82%, 62.30ms avg, 1 call (total: 0.062s)
[20:04:35.151][INFO] Finished at 2026-12-01T20:04:35.151182+01:00.
```

</details>

## Unreleased (branch-free neighbor collection and kernel evaluation)

Measured on 2026-12-01 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up neighbor search and density computation by avoiding branches" (the binary still reports version 0.14.2).
Total: **1.50 s** (median of 5 runs, range 1.49 s to 1.53 s).

Changes since the previous entry: branch-free collection of the particle neighbors and branch-free evaluation of the cubic spline kernel in the density computation (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[18:35:12.683][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[18:35:12.683][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=1.5 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[18:35:12.683][INFO] Using single precision (f32) for surface reconstruction.
[18:35:12.683][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[18:35:12.732][INFO] Successfully read dataset with 13353401 particle positions.
[18:35:12.732][INFO] Vectorization enabled with support detected for NEON instructions.
[18:35:12.734][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[18:35:12.734][INFO] The ghost margin volume per subdomain is 42.38% of the subdomain volume
[18:35:12.734][INFO] The ghost margin per subdomain is 3.03 MC cells or 0.05 subdomains wide
[18:35:12.734][INFO] Number of subdomains: 82156 (47x23x76)
[18:35:12.734][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[18:35:12.734][INFO] Number of MC cells globally: 21536702464 (3008x1472x4864)
[18:35:12.734][INFO] Starting classification of particles into subdomains.
[18:35:12.799][INFO] Starting computation of global density vector.
[18:35:13.119][INFO] Largest subdomain has 167861 particles.
[18:35:13.120][INFO] Subdomains with 8393 or less particles will be considered sparse.
[18:35:13.120][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[18:35:13.414][INFO] Starting stitching of subdomain meshes to global mesh.
[18:35:13.430][INFO] Global mesh has 3037970 vertices and 6069264 triangles.
[18:35:13.434][INFO] Post-processing: Performing mesh cleanup
[18:35:13.884][INFO] Post-processing: Cleanup reduced number of vertices to 62.99% and number of triangles to 62.97% of original mesh.
[18:35:13.884][INFO] Post-processing: Initializing interpolator...
[18:35:13.884][INFO] Constructing global acceleration structure for SPH interpolation to 1913502 vertices...
[18:35:13.950][INFO] Post-processing: Computing smoothing weights...
[18:35:14.020][INFO] Post-processing: Smoothing mesh...
[18:35:14.053][INFO] Post-processing: Computing surface normals...
[18:35:14.053][INFO] Using area weighted triangle normals for surface normals
[18:35:14.062][INFO] Post-processing: Smoothing normals...
[18:35:14.119][INFO] Writing mesh with 1913502 vertices and 3821924 cells to "out/canyon_13353401_particles_surface.vtk"...
[18:35:14.187][INFO] Successfully wrote mesh to file.
[18:35:14.187][INFO] Successfully finished processing all inputs.
[18:35:14.187][INFO] Timings:
[18:35:14.187][INFO] reconstruct subcommand: 100.00%, 1504.41ms avg, 1 call (total: 1.504s)
[18:35:14.187][INFO]   surface reconstruction: 100.00%, 1504.38ms avg, 1 call (total: 1.504s)
[18:35:14.187][INFO]     loading particle positions: 3.24%, 48.75ms avg, 1 call (total: 0.049s)
[18:35:14.187][INFO]     compute minimum enclosing aabb: 0.13%, 1.91ms avg, 1 call (total: 0.002s)
[18:35:14.187][INFO]     surface reconstruction subdomain-grid: 46.56%, 700.37ms avg, 1 call (total: 0.700s)
[18:35:14.187][INFO]       decomposition: 9.33%, 65.33ms avg, 1 call (total: 0.065s)
[18:35:14.187][INFO]         classifying particles: 23.11%, 15.10ms avg, 1 call (total: 0.015s)
[18:35:14.187][INFO]         merging TL per cell particle counters: 0.31%, 0.20ms avg, 1 call (total: 0.000s)
[18:35:14.187][INFO]         initializing flat subdomain data and index mapping: 0.06%, 0.04ms avg, 1 call (total: 0.000s)
[18:35:14.187][INFO]         copying particles to subdomains: 66.07%, 43.16ms avg, 1 call (total: 0.043s)
[18:35:14.187][INFO]         sort subdomain particles: 10.41%, 6.80ms avg, 1 call (total: 0.007s)
[18:35:14.187][INFO]       compute_global_density_vector: 45.75%, 320.38ms avg, 1 call (total: 0.320s)
[18:35:14.187][INFO]         subdomain density computation: ≈100.00%, 3.92ms avg, 1275 calls (total: 4.992s)
[18:35:14.187][INFO]           collect subdomain data: 0.55%, 0.02ms avg, 1275 calls (total: 0.027s)
[18:35:14.187][INFO]           initialize particle filter: 0.37%, 0.01ms avg, 1275 calls (total: 0.018s)
[18:35:14.187][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 65.94%, 2.58ms avg, 1275 calls (total: 3.292s)
[18:35:14.188][INFO]             sort particles into dense cell grid: 3.66%, 0.09ms avg, 1275 calls (total: 0.120s)
[18:35:14.188][INFO]             collect particle neighbors: 96.21%, 2.48ms avg, 1275 calls (total: 3.167s)
[18:35:14.188][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 31.84%, 1.25ms avg, 1275 calls (total: 1.589s)
[18:35:14.188][INFO]           update global density values: 1.28%, 0.05ms avg, 1275 calls (total: 0.064s)
[18:35:14.188][INFO]       reconstruction: 42.11%, 294.93ms avg, 1 call (total: 0.295s)
[18:35:14.188][INFO]         subdomain reconstruction (dense): ≈84.56%, 13.43ms avg, 313 calls (total: 4.205s)
[18:35:14.188][INFO]           density grid loop (neon): 82.58%, 11.09ms avg, 313 calls (total: 3.472s)
[18:35:14.188][INFO]           mc triangulation loop: 16.75%, 2.25ms avg, 313 calls (total: 0.704s)
[18:35:14.188][INFO]         subdomain reconstruction (sparse): ≈15.44%, 0.80ms avg, 962 calls (total: 0.768s)
[18:35:14.188][INFO]           density grid loop (sparse): 53.32%, 0.43ms avg, 962 calls (total: 0.409s)
[18:35:14.188][INFO]           mc triangulation loop: 45.23%, 0.36ms avg, 962 calls (total: 0.347s)
[18:35:14.188][INFO]       stitching: 2.13%, 14.95ms avg, 1 call (total: 0.015s)
[18:35:14.188][INFO]         surface patch offset scan: 0.08%, 0.01ms avg, 1 call (total: 0.000s)
[18:35:14.188][INFO]         copy interior verts/tris: 60.67%, 9.07ms avg, 1 call (total: 0.009s)
[18:35:14.188][INFO]         deduplicate exterior verts: 27.12%, 4.05ms avg, 1 call (total: 0.004s)
[18:35:14.188][INFO]         copy exterior tris: 11.36%, 1.70ms avg, 1 call (total: 0.002s)
[18:35:14.188][INFO]     postprocessing: 45.56%, 685.36ms avg, 1 call (total: 0.685s)
[18:35:14.188][INFO]       marching_cubes_cleanup: 64.22%, 440.15ms avg, 1 call (total: 0.440s)
[18:35:14.188][INFO]         determine nearest grid points: 0.50%, 2.22ms avg, 1 call (total: 0.002s)
[18:35:14.188][INFO]         mesh displacement: 99.50%, 437.93ms avg, 1 call (total: 0.438s)
[18:35:14.188][INFO]           construct_half_edge_mesh: 35.64%, 156.06ms avg, 1 call (total: 0.156s)
[18:35:14.188][INFO]           mesh displacement iteration: 52.49%, 76.62ms avg, 3 calls (total: 0.230s)
[18:35:14.188][INFO]             find collapse candidates: 9.49%, 7.27ms avg, 3 calls (total: 0.022s)
[18:35:14.188][INFO]       initialize interpolator: 9.62%, 65.95ms avg, 1 call (total: 0.066s)
[18:35:14.188][INFO]         build sorted cell grid: 99.97%, 65.93ms avg, 1 call (total: 0.066s)
[18:35:14.188][INFO]       compute smoothing weights: 10.20%, 69.94ms avg, 1 call (total: 0.070s)
[18:35:14.188][INFO]         interpolate weighted neighbor counts: 98.45%, 68.85ms avg, 1 call (total: 0.069s)
[18:35:14.188][INFO]           interpolate_quantity_inplace: 99.97%, 68.83ms avg, 1 call (total: 0.069s)
[18:35:14.188][INFO]       mesh smoothing: 4.89%, 33.49ms avg, 1 call (total: 0.033s)
[18:35:14.188][INFO]         laplacian_smoothing: 99.84%, 33.44ms avg, 1 call (total: 0.033s)
[18:35:14.188][INFO]           laplacian_smoothing iter: 98.03%, 2.19ms avg, 15 calls (total: 0.033s)
[18:35:14.188][INFO]       compute normals: 4.32%, 29.63ms avg, 1 call (total: 0.030s)
[18:35:14.188][INFO]         mesh.par_vertex_normals: 31.07%, 9.21ms avg, 1 call (total: 0.009s)
[18:35:14.188][INFO]         par_laplacian_smoothing_normals_inplace: 64.99%, 19.26ms avg, 1 call (total: 0.019s)
[18:35:14.188][INFO]           smoothing iteration: 99.42%, 1.91ms avg, 10 calls (total: 0.019s)
[18:35:14.188][INFO]     write surface mesh to file: 4.51%, 67.92ms avg, 1 call (total: 0.068s)
[18:35:14.188][INFO]       write_vtk: 99.89%, 67.85ms avg, 1 call (total: 0.068s)
[18:35:14.188][INFO] Finished at 2026-12-01T18:35:14.188114+01:00.
```

</details>

## Unreleased (weighted neighbor counts during the density computation)

Measured on 2026-12-01 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Compute weighted neighbor counts during the density computation" (the binary still reports version 0.14.2).
Total: **1.77 s** (median of 5 runs, range 1.74 s to 1.78 s).

Changes since the previous entry: the weighted neighbor counts for the smoothing weights are computed from the per-subdomain neighborhood lists during the density computation instead of requiring global neighborhood lists, which also reduces the peak memory usage from about 8.0 GB to 3.5 GB (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[17:24:48.044][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[17:24:48.044][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=1.5 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[17:24:48.044][INFO] The output directory "out" of the output file "out/canyon_13353401_particles_surface.vtk" does not exist. Trying to create it now...
[17:24:48.044][INFO] Using single precision (f32) for surface reconstruction.
[17:24:48.044][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[17:24:48.096][INFO] Successfully read dataset with 13353401 particle positions.
[17:24:48.096][INFO] Vectorization enabled with support detected for NEON instructions.
[17:24:48.099][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[17:24:48.099][INFO] The ghost margin volume per subdomain is 42.38% of the subdomain volume
[17:24:48.099][INFO] The ghost margin per subdomain is 3.03 MC cells or 0.05 subdomains wide
[17:24:48.099][INFO] Number of subdomains: 82156 (47x23x76)
[17:24:48.099][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[17:24:48.099][INFO] Number of MC cells globally: 21536702464 (3008x1472x4864)
[17:24:48.099][INFO] Starting classification of particles into subdomains.
[17:24:48.154][INFO] Starting computation of global density vector.
[17:24:48.720][INFO] Largest subdomain has 167861 particles.
[17:24:48.720][INFO] Subdomains with 8393 or less particles will be considered sparse.
[17:24:48.720][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[17:24:49.012][INFO] Starting stitching of subdomain meshes to global mesh.
[17:24:49.026][INFO] Global mesh has 3037970 vertices and 6069264 triangles.
[17:24:49.031][INFO] Post-processing: Performing mesh cleanup
[17:24:49.484][INFO] Post-processing: Cleanup reduced number of vertices to 62.99% and number of triangles to 62.97% of original mesh.
[17:24:49.484][INFO] Post-processing: Initializing interpolator...
[17:24:49.484][INFO] Constructing global acceleration structure for SPH interpolation to 1913502 vertices...
[17:24:49.549][INFO] Post-processing: Computing smoothing weights...
[17:24:49.621][INFO] Post-processing: Smoothing mesh...
[17:24:49.653][INFO] Post-processing: Computing surface normals...
[17:24:49.653][INFO] Using area weighted triangle normals for surface normals
[17:24:49.661][INFO] Post-processing: Smoothing normals...
[17:24:49.721][INFO] Writing mesh with 1913502 vertices and 3821924 cells to "out/canyon_13353401_particles_surface.vtk"...
[17:24:49.816][INFO] Successfully wrote mesh to file.
[17:24:49.816][INFO] Successfully finished processing all inputs.
[17:24:49.816][INFO] Timings:
[17:24:49.816][INFO] reconstruct subcommand: 100.00%, 1771.69ms avg, 1 call (total: 1.772s)
[17:24:49.816][INFO]   surface reconstruction: 99.99%, 1771.55ms avg, 1 call (total: 1.772s)
[17:24:49.816][INFO]     loading particle positions: 2.92%, 51.74ms avg, 1 call (total: 0.052s)
[17:24:49.816][INFO]     compute minimum enclosing aabb: 0.19%, 3.30ms avg, 1 call (total: 0.003s)
[17:24:49.816][INFO]     surface reconstruction subdomain-grid: 52.62%, 932.23ms avg, 1 call (total: 0.932s)
[17:24:49.816][INFO]       decomposition: 5.83%, 54.37ms avg, 1 call (total: 0.054s)
[17:24:49.816][INFO]         classifying particles: 27.87%, 15.15ms avg, 1 call (total: 0.015s)
[17:24:49.816][INFO]         merging TL per cell particle counters: 0.54%, 0.29ms avg, 1 call (total: 0.000s)
[17:24:49.816][INFO]         initializing flat subdomain data and index mapping: 0.08%, 0.04ms avg, 1 call (total: 0.000s)
[17:24:49.816][INFO]         copying particles to subdomains: 58.78%, 31.96ms avg, 1 call (total: 0.032s)
[17:24:49.816][INFO]         sort subdomain particles: 12.67%, 6.89ms avg, 1 call (total: 0.007s)
[17:24:49.816][INFO]       compute_global_density_vector: 60.79%, 566.67ms avg, 1 call (total: 0.567s)
[17:24:49.816][INFO]         subdomain density computation: ≈100.00%, 7.18ms avg, 1275 calls (total: 9.150s)
[17:24:49.816][INFO]           collect subdomain data: 0.22%, 0.02ms avg, 1275 calls (total: 0.020s)
[17:24:49.816][INFO]           initialize particle filter: 0.17%, 0.01ms avg, 1275 calls (total: 0.016s)
[17:24:49.816][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 80.04%, 5.74ms avg, 1275 calls (total: 7.324s)
[17:24:49.816][INFO]             sort particles into dense cell grid: 1.50%, 0.09ms avg, 1275 calls (total: 0.110s)
[17:24:49.816][INFO]             collect particle neighbors: 98.43%, 5.65ms avg, 1275 calls (total: 7.209s)
[17:24:49.816][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 18.94%, 1.36ms avg, 1275 calls (total: 1.733s)
[17:24:49.816][INFO]           update global density values: 0.60%, 0.04ms avg, 1275 calls (total: 0.055s)
[17:24:49.816][INFO]       reconstruction: 31.24%, 291.26ms avg, 1 call (total: 0.291s)
[17:24:49.816][INFO]         subdomain reconstruction (dense): ≈84.38%, 13.30ms avg, 313 calls (total: 4.163s)
[17:24:49.816][INFO]           density grid loop (neon): 82.54%, 10.98ms avg, 313 calls (total: 3.436s)
[17:24:49.816][INFO]           mc triangulation loop: 16.80%, 2.23ms avg, 313 calls (total: 0.699s)
[17:24:49.816][INFO]         subdomain reconstruction (sparse): ≈15.62%, 0.80ms avg, 962 calls (total: 0.771s)
[17:24:49.816][INFO]           density grid loop (sparse): 53.87%, 0.43ms avg, 962 calls (total: 0.415s)
[17:24:49.816][INFO]           mc triangulation loop: 44.07%, 0.35ms avg, 962 calls (total: 0.340s)
[17:24:49.816][INFO]       stitching: 1.57%, 14.62ms avg, 1 call (total: 0.015s)
[17:24:49.816][INFO]         surface patch offset scan: 0.08%, 0.01ms avg, 1 call (total: 0.000s)
[17:24:49.816][INFO]         copy interior verts/tris: 60.99%, 8.92ms avg, 1 call (total: 0.009s)
[17:24:49.816][INFO]         deduplicate exterior verts: 25.58%, 3.74ms avg, 1 call (total: 0.004s)
[17:24:49.816][INFO]         copy exterior tris: 12.51%, 1.83ms avg, 1 call (total: 0.002s)
[17:24:49.816][INFO]     postprocessing: 38.93%, 689.71ms avg, 1 call (total: 0.690s)
[17:24:49.816][INFO]       marching_cubes_cleanup: 64.09%, 442.06ms avg, 1 call (total: 0.442s)
[17:24:49.816][INFO]         determine nearest grid points: 0.40%, 1.78ms avg, 1 call (total: 0.002s)
[17:24:49.816][INFO]         mesh displacement: 99.60%, 440.27ms avg, 1 call (total: 0.440s)
[17:24:49.816][INFO]           construct_half_edge_mesh: 35.44%, 156.04ms avg, 1 call (total: 0.156s)
[17:24:49.816][INFO]           mesh displacement iteration: 54.75%, 80.34ms avg, 3 calls (total: 0.241s)
[17:24:49.816][INFO]             find collapse candidates: 13.87%, 11.15ms avg, 3 calls (total: 0.033s)
[17:24:49.816][INFO]       initialize interpolator: 9.51%, 65.60ms avg, 1 call (total: 0.066s)
[17:24:49.816][INFO]         build sorted cell grid: 99.98%, 65.58ms avg, 1 call (total: 0.066s)
[17:24:49.816][INFO]       compute smoothing weights: 10.33%, 71.26ms avg, 1 call (total: 0.071s)
[17:24:49.816][INFO]         interpolate weighted neighbor counts: 98.57%, 70.24ms avg, 1 call (total: 0.070s)
[17:24:49.816][INFO]           interpolate_quantity_inplace: 100.00%, 70.24ms avg, 1 call (total: 0.070s)
[17:24:49.816][INFO]       mesh smoothing: 4.66%, 32.15ms avg, 1 call (total: 0.032s)
[17:24:49.816][INFO]         laplacian_smoothing: 99.83%, 32.10ms avg, 1 call (total: 0.032s)
[17:24:49.816][INFO]           laplacian_smoothing iter: 97.99%, 2.10ms avg, 15 calls (total: 0.031s)
[17:24:49.816][INFO]       compute normals: 4.21%, 29.06ms avg, 1 call (total: 0.029s)
[17:24:49.816][INFO]         mesh.par_vertex_normals: 29.35%, 8.53ms avg, 1 call (total: 0.009s)
[17:24:49.816][INFO]         par_laplacian_smoothing_normals_inplace: 66.45%, 19.31ms avg, 1 call (total: 0.019s)
[17:24:49.816][INFO]           smoothing iteration: 99.44%, 1.92ms avg, 10 calls (total: 0.019s)
[17:24:49.816][INFO]     write surface mesh to file: 5.33%, 94.46ms avg, 1 call (total: 0.094s)
[17:24:49.816][INFO]       write_vtk: 99.92%, 94.39ms avg, 1 call (total: 0.094s)
[17:24:49.816][INFO] Finished at 2026-12-01T17:24:49.816511+01:00.
```

</details>

## Unreleased (faster mesh cleanup)

Measured on 2026-11-30 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up marching cubes mesh cleanup" (the binary still reports version 0.14.2).
Total: **2.46 s** (median of 5 runs, range 2.42 s to 2.59 s).

Changes since the previous entry: faster mesh cleanup (`marching_cubes_cleanup`) by skipping vertices that cannot be collapsed and cheaper half-edge mesh operations (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[23:17:43.847][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[23:17:43.847][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=1.5 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[23:17:43.847][INFO] Using single precision (f32) for surface reconstruction.
[23:17:43.847][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[23:17:43.894][INFO] Successfully read dataset with 13353401 particle positions.
[23:17:43.894][INFO] Vectorization enabled with support detected for NEON instructions.
[23:17:43.896][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[23:17:43.896][INFO] The ghost margin volume per subdomain is 42.38% of the subdomain volume
[23:17:43.896][INFO] The ghost margin per subdomain is 3.03 MC cells or 0.05 subdomains wide
[23:17:43.896][INFO] Number of subdomains: 82156 (47x23x76)
[23:17:43.896][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[23:17:43.896][INFO] Number of MC cells globally: 21536702464 (3008x1472x4864)
[23:17:43.896][INFO] Starting classification of particles into subdomains.
[23:17:43.957][INFO] Starting computation of global density vector.
[23:17:44.803][INFO] Largest subdomain has 167861 particles.
[23:17:44.803][INFO] Subdomains with 8393 or less particles will be considered sparse.
[23:17:44.803][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[23:17:45.096][INFO] Starting stitching of subdomain meshes to global mesh.
[23:17:45.113][INFO] Global mesh has 3037970 vertices and 6069264 triangles.
[23:17:45.113][INFO] Post-processing: Performing mesh cleanup
[23:17:45.603][INFO] Post-processing: Cleanup reduced number of vertices to 62.99% and number of triangles to 62.97% of original mesh.
[23:17:45.603][INFO] Post-processing: Initializing interpolator...
[23:17:45.603][INFO] Constructing global acceleration structure for SPH interpolation to 1913502 vertices...
[23:17:45.674][INFO] Post-processing: Computing smoothing weights...
[23:17:45.788][INFO] Post-processing: Smoothing mesh...
[23:17:45.822][INFO] Post-processing: Computing surface normals...
[23:17:45.822][INFO] Using area weighted triangle normals for surface normals
[23:17:45.833][INFO] Post-processing: Smoothing normals...
[23:17:45.922][INFO] Writing mesh with 1913502 vertices and 3821924 cells to "out/canyon_13353401_particles_surface.vtk"...
[23:17:46.000][INFO] Successfully wrote mesh to file.
[23:17:46.309][INFO] Successfully finished processing all inputs.
[23:17:46.310][INFO] Timings:
[23:17:46.312][INFO] reconstruct subcommand: 100.00%, 2462.30ms avg, 1 call (total: 2.462s)
[23:17:46.312][INFO]   surface reconstruction: 100.00%, 2462.21ms avg, 1 call (total: 2.462s)
[23:17:46.312][INFO]     loading particle positions: 1.89%, 46.42ms avg, 1 call (total: 0.046s)
[23:17:46.312][INFO]     compute minimum enclosing aabb: 0.09%, 2.25ms avg, 1 call (total: 0.002s)
[23:17:46.312][INFO]     surface reconstruction subdomain-grid: 49.42%, 1216.71ms avg, 1 call (total: 1.217s)
[23:17:46.312][INFO]       decomposition: 5.04%, 61.32ms avg, 1 call (total: 0.061s)
[23:17:46.312][INFO]         classifying particles: 25.62%, 15.71ms avg, 1 call (total: 0.016s)
[23:17:46.312][INFO]         merging TL per cell particle counters: 0.31%, 0.19ms avg, 1 call (total: 0.000s)
[23:17:46.312][INFO]         initializing flat subdomain data and index mapping: 0.07%, 0.04ms avg, 1 call (total: 0.000s)
[23:17:46.312][INFO]         copying particles to subdomains: 62.57%, 38.37ms avg, 1 call (total: 0.038s)
[23:17:46.312][INFO]         sort subdomain particles: 11.37%, 6.98ms avg, 1 call (total: 0.007s)
[23:17:46.312][INFO]       compute_global_density_vector: 69.49%, 845.51ms avg, 1 call (total: 0.846s)
[23:17:46.312][INFO]         subdomain density computation: ≈100.00%, 10.96ms avg, 1275 calls (total: 13.972s)
[23:17:46.312][INFO]           collect subdomain data: 0.18%, 0.02ms avg, 1275 calls (total: 0.026s)
[23:17:46.312][INFO]           initialize particle filter: 0.12%, 0.01ms avg, 1275 calls (total: 0.016s)
[23:17:46.312][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 50.00%, 5.48ms avg, 1275 calls (total: 6.987s)
[23:17:46.312][INFO]             sort particles into dense cell grid: 1.74%, 0.10ms avg, 1275 calls (total: 0.121s)
[23:17:46.312][INFO]             collect particle neighbors: 98.20%, 5.38ms avg, 1275 calls (total: 6.861s)
[23:17:46.312][INFO]           sequential_compute_particle_densities_filtered: 10.71%, 1.17ms avg, 1275 calls (total: 1.497s)
[23:17:46.312][INFO]           update global density values: 0.17%, 0.02ms avg, 1275 calls (total: 0.024s)
[23:17:46.312][INFO]           update global neighbor list: 38.79%, 4.25ms avg, 1275 calls (total: 5.420s)
[23:17:46.312][INFO]       reconstruction: 24.09%, 293.09ms avg, 1 call (total: 0.293s)
[23:17:46.312][INFO]         subdomain reconstruction (dense): ≈84.11%, 13.14ms avg, 313 calls (total: 4.113s)
[23:17:46.312][INFO]           density grid loop (neon): 82.54%, 10.85ms avg, 313 calls (total: 3.395s)
[23:17:46.312][INFO]           mc triangulation loop: 16.81%, 2.21ms avg, 313 calls (total: 0.692s)
[23:17:46.312][INFO]         subdomain reconstruction (sparse): ≈15.89%, 0.81ms avg, 962 calls (total: 0.777s)
[23:17:46.312][INFO]           density grid loop (sparse): 53.92%, 0.44ms avg, 962 calls (total: 0.419s)
[23:17:46.312][INFO]           mc triangulation loop: 44.43%, 0.36ms avg, 962 calls (total: 0.345s)
[23:17:46.312][INFO]       stitching: 1.35%, 16.42ms avg, 1 call (total: 0.016s)
[23:17:46.312][INFO]         surface patch offset scan: 0.09%, 0.02ms avg, 1 call (total: 0.000s)
[23:17:46.312][INFO]         copy interior verts/tris: 60.15%, 9.87ms avg, 1 call (total: 0.010s)
[23:17:46.312][INFO]         deduplicate exterior verts: 26.78%, 4.40ms avg, 1 call (total: 0.004s)
[23:17:46.312][INFO]         copy exterior tris: 12.14%, 1.99ms avg, 1 call (total: 0.002s)
[23:17:46.312][INFO]     postprocessing: 32.85%, 808.89ms avg, 1 call (total: 0.809s)
[23:17:46.312][INFO]       marching_cubes_cleanup: 59.36%, 480.14ms avg, 1 call (total: 0.480s)
[23:17:46.312][INFO]         determine nearest grid points: 0.40%, 1.94ms avg, 1 call (total: 0.002s)
[23:17:46.312][INFO]         mesh displacement: 99.60%, 478.20ms avg, 1 call (total: 0.478s)
[23:17:46.312][INFO]           construct_half_edge_mesh: 34.53%, 165.12ms avg, 1 call (total: 0.165s)
[23:17:46.312][INFO]           mesh displacement iteration: 56.07%, 89.37ms avg, 3 calls (total: 0.268s)
[23:17:46.312][INFO]             find collapse candidates: 13.87%, 12.40ms avg, 3 calls (total: 0.037s)
[23:17:46.312][INFO]       initialize interpolator: 8.72%, 70.57ms avg, 1 call (total: 0.071s)
[23:17:46.312][INFO]         build sorted cell grid: 99.98%, 70.55ms avg, 1 call (total: 0.071s)
[23:17:46.312][INFO]       compute smoothing weights: 14.06%, 113.75ms avg, 1 call (total: 0.114s)
[23:17:46.312][INFO]         interpolate weighted neighbor counts: 62.71%, 71.33ms avg, 1 call (total: 0.071s)
[23:17:46.312][INFO]           interpolate_quantity_inplace: 99.99%, 71.32ms avg, 1 call (total: 0.071s)
[23:17:46.312][INFO]       mesh smoothing: 4.28%, 34.61ms avg, 1 call (total: 0.035s)
[23:17:46.312][INFO]         laplacian_smoothing: 99.90%, 34.58ms avg, 1 call (total: 0.035s)
[23:17:46.312][INFO]           laplacian_smoothing iter: 98.04%, 2.26ms avg, 15 calls (total: 0.034s)
[23:17:46.312][INFO]       compute normals: 4.02%, 32.52ms avg, 1 call (total: 0.033s)
[23:17:46.312][INFO]         mesh.par_vertex_normals: 32.17%, 10.46ms avg, 1 call (total: 0.010s)
[23:17:46.312][INFO]         par_laplacian_smoothing_normals_inplace: 64.26%, 20.90ms avg, 1 call (total: 0.021s)
[23:17:46.312][INFO]           smoothing iteration: 99.48%, 2.08ms avg, 10 calls (total: 0.021s)
[23:17:46.312][INFO]     write surface mesh to file: 3.18%, 78.29ms avg, 1 call (total: 0.078s)
[23:17:46.312][INFO]       write_vtk: 99.88%, 78.19ms avg, 1 call (total: 0.078s)
[23:17:46.312][INFO] Finished at 2026-11-30T23:17:46.312883+01:00.
```

</details>

## Unreleased (sorted cell grid for SPH interpolation)

Measured on 2026-11-30 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Replace R-tree in SphInterpolator by a sorted cell grid" (the binary still reports version 0.14.2).
Total: **2.95 s** (median of 5 runs, range 2.92 s to 2.97 s).

Changes since the previous entry: a sorted cell grid instead of an R-tree for the SPH interpolation (see [CHANGELOG](CHANGELOG.md)).

<details>
<summary>Full log</summary>

```
[22:39:08.809][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[22:39:08.809][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=1.5 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[22:39:08.809][INFO] Using single precision (f32) for surface reconstruction.
[22:39:08.809][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[22:39:08.856][INFO] Successfully read dataset with 13353401 particle positions.
[22:39:08.856][INFO] Vectorization enabled with support detected for NEON instructions.
[22:39:08.857][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[22:39:08.857][INFO] The ghost margin volume per subdomain is 42.38% of the subdomain volume
[22:39:08.857][INFO] The ghost margin per subdomain is 3.03 MC cells or 0.05 subdomains wide
[22:39:08.857][INFO] Number of subdomains: 82156 (47x23x76)
[22:39:08.857][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[22:39:08.857][INFO] Number of MC cells globally: 21536702464 (3008x1472x4864)
[22:39:08.857][INFO] Starting classification of particles into subdomains.
[22:39:08.916][INFO] Starting computation of global density vector.
[22:39:09.786][INFO] Largest subdomain has 167861 particles.
[22:39:09.786][INFO] Subdomains with 8393 or less particles will be considered sparse.
[22:39:09.786][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[22:39:10.077][INFO] Starting stitching of subdomain meshes to global mesh.
[22:39:10.093][INFO] Global mesh has 3037970 vertices and 6069264 triangles.
[22:39:10.093][INFO] Post-processing: Performing mesh cleanup
[22:39:11.065][INFO] Post-processing: Cleanup reduced number of vertices to 62.99% and number of triangles to 62.97% of original mesh.
[22:39:11.065][INFO] Post-processing: Initializing interpolator...
[22:39:11.065][INFO] Constructing global acceleration structure for SPH interpolation to 1913502 vertices...
[22:39:11.134][INFO] Post-processing: Computing smoothing weights...
[22:39:11.248][INFO] Post-processing: Smoothing mesh...
[22:39:11.277][INFO] Post-processing: Computing surface normals...
[22:39:11.277][INFO] Using area weighted triangle normals for surface normals
[22:39:11.289][INFO] Post-processing: Smoothing normals...
[22:39:11.380][INFO] Writing mesh with 1913502 vertices and 3821924 cells to "out/canyon_13353401_particles_surface.vtk"...
[22:39:11.452][INFO] Successfully wrote mesh to file.
[22:39:11.759][INFO] Successfully finished processing all inputs.
[22:39:11.759][INFO] Timings:
[22:39:11.761][INFO] reconstruct subcommand: 100.00%, 2949.66ms avg, 1 call (total: 2.950s)
[22:39:11.761][INFO]   surface reconstruction: 100.00%, 2949.58ms avg, 1 call (total: 2.950s)
[22:39:11.761][INFO]     loading particle positions: 1.57%, 46.42ms avg, 1 call (total: 0.046s)
[22:39:11.761][INFO]     compute minimum enclosing aabb: 0.06%, 1.64ms avg, 1 call (total: 0.002s)
[22:39:11.761][INFO]     surface reconstruction subdomain-grid: 41.89%, 1235.53ms avg, 1 call (total: 1.236s)
[22:39:11.761][INFO]       decomposition: 4.72%, 58.33ms avg, 1 call (total: 0.058s)
[22:39:11.761][INFO]         classifying particles: 26.19%, 15.28ms avg, 1 call (total: 0.015s)
[22:39:11.761][INFO]         merging TL per cell particle counters: 0.39%, 0.23ms avg, 1 call (total: 0.000s)
[22:39:11.761][INFO]         initializing flat subdomain data and index mapping: 0.06%, 0.04ms avg, 1 call (total: 0.000s)
[22:39:11.761][INFO]         copying particles to subdomains: 61.63%, 35.95ms avg, 1 call (total: 0.036s)
[22:39:11.761][INFO]         sort subdomain particles: 11.67%, 6.81ms avg, 1 call (total: 0.007s)
[22:39:11.761][INFO]       compute_global_density_vector: 70.41%, 869.96ms avg, 1 call (total: 0.870s)
[22:39:11.761][INFO]         subdomain density computation: ≈100.00%, 11.24ms avg, 1275 calls (total: 14.328s)
[22:39:11.762][INFO]           collect subdomain data: 0.18%, 0.02ms avg, 1275 calls (total: 0.025s)
[22:39:11.762][INFO]           initialize particle filter: 0.11%, 0.01ms avg, 1275 calls (total: 0.016s)
[22:39:11.762][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 48.99%, 5.51ms avg, 1275 calls (total: 7.020s)
[22:39:11.762][INFO]             sort particles into dense cell grid: 1.67%, 0.09ms avg, 1275 calls (total: 0.117s)
[22:39:11.762][INFO]             collect particle neighbors: 98.26%, 5.41ms avg, 1275 calls (total: 6.898s)
[22:39:11.762][INFO]           sequential_compute_particle_densities_filtered: 10.39%, 1.17ms avg, 1275 calls (total: 1.488s)
[22:39:11.762][INFO]           update global density values: 0.18%, 0.02ms avg, 1275 calls (total: 0.026s)
[22:39:11.762][INFO]           update global neighbor list: 40.13%, 4.51ms avg, 1275 calls (total: 5.750s)
[22:39:11.762][INFO]       reconstruction: 23.55%, 290.92ms avg, 1 call (total: 0.291s)
[22:39:11.762][INFO]         subdomain reconstruction (dense): ≈84.27%, 13.18ms avg, 313 calls (total: 4.126s)
[22:39:11.762][INFO]           density grid loop (neon): 82.56%, 10.88ms avg, 313 calls (total: 3.406s)
[22:39:11.762][INFO]           mc triangulation loop: 16.76%, 2.21ms avg, 313 calls (total: 0.692s)
[22:39:11.762][INFO]         subdomain reconstruction (sparse): ≈15.73%, 0.80ms avg, 962 calls (total: 0.770s)
[22:39:11.762][INFO]           density grid loop (sparse): 54.48%, 0.44ms avg, 962 calls (total: 0.419s)
[22:39:11.762][INFO]           mc triangulation loop: 43.92%, 0.35ms avg, 962 calls (total: 0.338s)
[22:39:11.762][INFO]       stitching: 1.29%, 15.96ms avg, 1 call (total: 0.016s)
[22:39:11.762][INFO]         surface patch offset scan: 0.10%, 0.02ms avg, 1 call (total: 0.000s)
[22:39:11.762][INFO]         copy interior verts/tris: 62.89%, 10.03ms avg, 1 call (total: 0.010s)
[22:39:11.762][INFO]         deduplicate exterior verts: 24.80%, 3.96ms avg, 1 call (total: 0.004s)
[22:39:11.762][INFO]         copy exterior tris: 11.35%, 1.81ms avg, 1 call (total: 0.002s)
[22:39:11.762][INFO]     postprocessing: 43.65%, 1287.41ms avg, 1 call (total: 1.287s)
[22:39:11.762][INFO]       marching_cubes_cleanup: 74.70%, 961.64ms avg, 1 call (total: 0.962s)
[22:39:11.762][INFO]         determine nearest grid points: 0.22%, 2.14ms avg, 1 call (total: 0.002s)
[22:39:11.762][INFO]         mesh displacement: 99.78%, 959.50ms avg, 1 call (total: 0.959s)
[22:39:11.762][INFO]           construct_half_edge_mesh: 27.72%, 265.96ms avg, 1 call (total: 0.266s)
[22:39:11.762][INFO]           mesh displacement iteration: 62.48%, 199.82ms avg, 3 calls (total: 0.599s)
[22:39:11.762][INFO]       initialize interpolator: 5.35%, 68.86ms avg, 1 call (total: 0.069s)
[22:39:11.762][INFO]         build sorted cell grid: 99.98%, 68.84ms avg, 1 call (total: 0.069s)
[22:39:11.762][INFO]       compute smoothing weights: 8.80%, 113.35ms avg, 1 call (total: 0.113s)
[22:39:11.762][INFO]         interpolate weighted neighbor counts: 62.26%, 70.57ms avg, 1 call (total: 0.071s)
[22:39:11.762][INFO]           interpolate_quantity_inplace: 99.95%, 70.53ms avg, 1 call (total: 0.071s)
[22:39:11.762][INFO]       mesh smoothing: 2.32%, 29.83ms avg, 1 call (total: 0.030s)
[22:39:11.762][INFO]         laplacian_smoothing: 99.85%, 29.78ms avg, 1 call (total: 0.030s)
[22:39:11.762][INFO]           laplacian_smoothing iter: 97.79%, 1.94ms avg, 15 calls (total: 0.029s)
[22:39:11.762][INFO]       compute normals: 2.49%, 32.04ms avg, 1 call (total: 0.032s)
[22:39:11.762][INFO]         mesh.par_vertex_normals: 34.83%, 11.16ms avg, 1 call (total: 0.011s)
[22:39:11.762][INFO]         par_laplacian_smoothing_normals_inplace: 61.35%, 19.66ms avg, 1 call (total: 0.020s)
[22:39:11.762][INFO]           smoothing iteration: 99.45%, 1.96ms avg, 10 calls (total: 0.020s)
[22:39:11.762][INFO]     write surface mesh to file: 2.43%, 71.80ms avg, 1 call (total: 0.072s)
[22:39:11.762][INFO]       write_vtk: 99.89%, 71.72ms avg, 1 call (total: 0.072s)
[22:39:11.762][INFO] Finished at 2026-11-30T22:39:11.762127+01:00.
```

</details>

## Unreleased (before the SphInterpolator change)

Measured on 2026-11-30 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Speed up stitching of subdomain meshes" (the binary still reports version 0.14.2).
Total: **5.50 s** (median of 5 runs, range 5.43 s to 5.56 s).

Changes since the previous entry: faster neighborhood search, NEON level-set evaluation and stitching in the subdomain-grid reconstruction (see [CHANGELOG](CHANGELOG.md)).
With these settings, the total time is dominated by the post-processing, in particular by building the R-tree for the SPH interpolation.

<details>
<summary>Full log</summary>

```
[22:39:20.390][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[22:39:20.390][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=1.5 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[22:39:20.390][INFO] Using single precision (f32) for surface reconstruction.
[22:39:20.390][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[22:39:20.438][INFO] Successfully read dataset with 13353401 particle positions.
[22:39:20.438][INFO] Vectorization enabled with support detected for NEON instructions.
[22:39:20.439][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[22:39:20.439][INFO] The ghost margin volume per subdomain is 42.38% of the subdomain volume
[22:39:20.440][INFO] The ghost margin per subdomain is 3.03 MC cells or 0.05 subdomains wide
[22:39:20.440][INFO] Number of subdomains: 82156 (47x23x76)
[22:39:20.440][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[22:39:20.440][INFO] Number of MC cells globally: 21536702464 (3008x1472x4864)
[22:39:20.440][INFO] Starting classification of particles into subdomains.
[22:39:20.493][INFO] Starting computation of global density vector.
[22:39:21.389][INFO] Largest subdomain has 167861 particles.
[22:39:21.389][INFO] Subdomains with 8393 or less particles will be considered sparse.
[22:39:21.389][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[22:39:21.679][INFO] Starting stitching of subdomain meshes to global mesh.
[22:39:21.695][INFO] Global mesh has 3037970 vertices and 6069264 triangles.
[22:39:21.695][INFO] Post-processing: Performing mesh cleanup
[22:39:22.679][INFO] Post-processing: Cleanup reduced number of vertices to 62.99% and number of triangles to 62.97% of original mesh.
[22:39:22.679][INFO] Post-processing: Initializing interpolator...
[22:39:22.679][INFO] Constructing global acceleration structure for SPH interpolation to 1913502 vertices...
[22:39:25.140][INFO] Post-processing: Computing smoothing weights...
[22:39:25.371][INFO] Post-processing: Smoothing mesh...
[22:39:25.402][INFO] Post-processing: Computing surface normals...
[22:39:25.402][INFO] Using area weighted triangle normals for surface normals
[22:39:25.416][INFO] Post-processing: Smoothing normals...
[22:39:25.582][INFO] Writing mesh with 1913502 vertices and 3821924 cells to "out/canyon_13353401_particles_surface.vtk"...
[22:39:25.652][INFO] Successfully wrote mesh to file.
[22:39:25.888][INFO] Successfully finished processing all inputs.
[22:39:25.888][INFO] Timings:
[22:39:25.891][INFO] reconstruct subcommand: 100.00%, 5497.21ms avg, 1 call (total: 5.497s)
[22:39:25.891][INFO]   surface reconstruction: 100.00%, 5497.13ms avg, 1 call (total: 5.497s)
[22:39:25.891][INFO]     loading particle positions: 0.86%, 47.22ms avg, 1 call (total: 0.047s)
[22:39:25.891][INFO]     compute minimum enclosing aabb: 0.03%, 1.81ms avg, 1 call (total: 0.002s)
[22:39:25.891][INFO]     surface reconstruction subdomain-grid: 22.84%, 1255.34ms avg, 1 call (total: 1.255s)
[22:39:25.891][INFO]       decomposition: 4.27%, 53.56ms avg, 1 call (total: 0.054s)
[22:39:25.891][INFO]         classifying particles: 27.89%, 14.94ms avg, 1 call (total: 0.015s)
[22:39:25.891][INFO]         merging TL per cell particle counters: 0.56%, 0.30ms avg, 1 call (total: 0.000s)
[22:39:25.891][INFO]         initializing flat subdomain data and index mapping: 0.07%, 0.04ms avg, 1 call (total: 0.000s)
[22:39:25.891][INFO]         copying particles to subdomains: 58.40%, 31.28ms avg, 1 call (total: 0.031s)
[22:39:25.891][INFO]         sort subdomain particles: 13.02%, 6.97ms avg, 1 call (total: 0.007s)
[22:39:25.891][INFO]       compute_global_density_vector: 71.34%, 895.50ms avg, 1 call (total: 0.895s)
[22:39:25.891][INFO]         subdomain density computation: ≈100.00%, 11.88ms avg, 1275 calls (total: 15.150s)
[22:39:25.891][INFO]           collect subdomain data: 0.16%, 0.02ms avg, 1275 calls (total: 0.024s)
[22:39:25.891][INFO]           initialize particle filter: 0.11%, 0.01ms avg, 1275 calls (total: 0.016s)
[22:39:25.891][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 46.88%, 5.57ms avg, 1275 calls (total: 7.102s)
[22:39:25.891][INFO]             sort particles into dense cell grid: 1.64%, 0.09ms avg, 1275 calls (total: 0.116s)
[22:39:25.891][INFO]             collect particle neighbors: 98.29%, 5.48ms avg, 1275 calls (total: 6.981s)
[22:39:25.891][INFO]           sequential_compute_particle_densities_filtered: 9.73%, 1.16ms avg, 1275 calls (total: 1.475s)
[22:39:25.891][INFO]           update global density values: 0.16%, 0.02ms avg, 1275 calls (total: 0.025s)
[22:39:25.891][INFO]           update global neighbor list: 42.94%, 5.10ms avg, 1275 calls (total: 6.506s)
[22:39:25.891][INFO]       reconstruction: 23.11%, 290.09ms avg, 1 call (total: 0.290s)
[22:39:25.891][INFO]         subdomain reconstruction (dense): ≈84.36%, 13.36ms avg, 313 calls (total: 4.182s)
[22:39:25.891][INFO]           density grid loop (neon): 82.55%, 11.03ms avg, 313 calls (total: 3.452s)
[22:39:25.891][INFO]           mc triangulation loop: 16.79%, 2.24ms avg, 313 calls (total: 0.702s)
[22:39:25.891][INFO]         subdomain reconstruction (sparse): ≈15.64%, 0.81ms avg, 962 calls (total: 0.775s)
[22:39:25.891][INFO]           density grid loop (sparse): 53.85%, 0.43ms avg, 962 calls (total: 0.417s)
[22:39:25.891][INFO]           mc triangulation loop: 44.51%, 0.36ms avg, 962 calls (total: 0.345s)
[22:39:25.891][INFO]       stitching: 1.26%, 15.80ms avg, 1 call (total: 0.016s)
[22:39:25.891][INFO]         surface patch offset scan: 0.09%, 0.01ms avg, 1 call (total: 0.000s)
[22:39:25.891][INFO]         copy interior verts/tris: 62.32%, 9.85ms avg, 1 call (total: 0.010s)
[22:39:25.891][INFO]         deduplicate exterior verts: 25.64%, 4.05ms avg, 1 call (total: 0.004s)
[22:39:25.891][INFO]         copy exterior tris: 11.04%, 1.75ms avg, 1 call (total: 0.002s)
[22:39:25.891][INFO]     postprocessing: 70.70%, 3886.73ms avg, 1 call (total: 3.887s)
[22:39:25.891][INFO]       marching_cubes_cleanup: 25.02%, 972.47ms avg, 1 call (total: 0.972s)
[22:39:25.891][INFO]         determine nearest grid points: 0.23%, 2.20ms avg, 1 call (total: 0.002s)
[22:39:25.891][INFO]         mesh displacement: 99.77%, 970.27ms avg, 1 call (total: 0.970s)
[22:39:25.891][INFO]           construct_half_edge_mesh: 27.78%, 269.53ms avg, 1 call (total: 0.270s)
[22:39:25.891][INFO]           mesh displacement iteration: 62.59%, 202.44ms avg, 3 calls (total: 0.607s)
[22:39:25.891][INFO]       initialize interpolator: 63.31%, 2460.82ms avg, 1 call (total: 2.461s)
[22:39:25.891][INFO]         build R-tree: 98.68%, 2428.45ms avg, 1 call (total: 2.428s)
[22:39:25.891][INFO]       compute smoothing weights: 5.94%, 230.86ms avg, 1 call (total: 0.231s)
[22:39:25.891][INFO]         interpolate weighted neighbor counts: 79.84%, 184.32ms avg, 1 call (total: 0.184s)
[22:39:25.891][INFO]           interpolate_quantity_inplace: 99.99%, 184.30ms avg, 1 call (total: 0.184s)
[22:39:25.891][INFO]       mesh smoothing: 0.80%, 31.03ms avg, 1 call (total: 0.031s)
[22:39:25.891][INFO]         laplacian_smoothing: 99.76%, 30.95ms avg, 1 call (total: 0.031s)
[22:39:25.891][INFO]           laplacian_smoothing iter: 93.98%, 1.94ms avg, 15 calls (total: 0.029s)
[22:39:25.891][INFO]       compute normals: 0.89%, 34.55ms avg, 1 call (total: 0.035s)
[22:39:25.891][INFO]         mesh.par_vertex_normals: 40.78%, 14.09ms avg, 1 call (total: 0.014s)
[22:39:25.891][INFO]         par_laplacian_smoothing_normals_inplace: 53.90%, 18.62ms avg, 1 call (total: 0.019s)
[22:39:25.891][INFO]           smoothing iteration: 99.45%, 1.85ms avg, 10 calls (total: 0.019s)
[22:39:25.891][INFO]     write surface mesh to file: 1.28%, 70.54ms avg, 1 call (total: 0.071s)
[22:39:25.891][INFO]       write_vtk: 99.90%, 70.47ms avg, 1 call (total: 0.070s)
[22:39:25.891][INFO] Finished at 2026-11-30T22:39:25.891497+01:00.
```

</details>

## v0.14.2

Measured on 2026-11-30 on an Apple M5 Pro (18 cores, macOS 27.2).
Total: **5.61 s** (median of 5 runs, range 5.59 s to 5.69 s).

<details>
<summary>Full log</summary>

```
[22:28:20.863][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[22:28:20.863][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=1.5 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[22:28:20.863][INFO] Using single precision (f32) for surface reconstruction.
[22:28:20.863][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[22:28:20.910][INFO] Successfully read dataset with 13353401 particle positions.
[22:28:20.910][INFO] Vectorization enabled with support detected for NEON instructions.
[22:28:20.912][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[22:28:20.912][INFO] The ghost margin volume per subdomain is 42.38% of the subdomain volume
[22:28:20.912][INFO] The ghost margin per subdomain is 3.03 MC cells or 0.05 subdomains wide
[22:28:20.912][INFO] Number of subdomains: 82156 (47x23x76)
[22:28:20.912][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[22:28:20.912][INFO] Number of MC cells globally: 21536702464 (3008x1472x4864)
[22:28:20.912][INFO] Starting classification of particles into subdomains.
[22:28:20.971][INFO] Starting computation of global density vector.
[22:28:22.002][INFO] Largest subdomain has 167861 particles.
[22:28:22.002][INFO] Subdomains with 8393 or less particles will be considered sparse.
[22:28:22.002][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[22:28:22.338][INFO] Starting stitching of subdomain meshes to global mesh.
[22:28:22.375][INFO] Global mesh has 3037970 vertices and 6069264 triangles.
[22:28:22.376][INFO] Post-processing: Performing mesh cleanup
[22:28:23.340][INFO] Post-processing: Cleanup reduced number of vertices to 62.99% and number of triangles to 62.97% of original mesh.
[22:28:23.340][INFO] Post-processing: Initializing interpolator...
[22:28:23.340][INFO] Constructing global acceleration structure for SPH interpolation to 1913502 vertices...
[22:28:25.742][INFO] Post-processing: Computing smoothing weights...
[22:28:25.967][INFO] Post-processing: Smoothing mesh...
[22:28:26.001][INFO] Post-processing: Computing surface normals...
[22:28:26.001][INFO] Using area weighted triangle normals for surface normals
[22:28:26.016][INFO] Post-processing: Smoothing normals...
[22:28:26.179][INFO] Writing mesh with 1913502 vertices and 3821924 cells to "out/canyon_13353401_particles_surface.vtk"...
[22:28:26.246][INFO] Successfully wrote mesh to file.
[22:28:26.475][INFO] Successfully finished processing all inputs.
[22:28:26.475][INFO] Timings:
[22:28:26.477][INFO] reconstruct subcommand: 100.00%, 5612.21ms avg, 1 call (total: 5.612s)
[22:28:26.477][INFO]   surface reconstruction: 100.00%, 5612.13ms avg, 1 call (total: 5.612s)
[22:28:26.477][INFO]     loading particle positions: 0.83%, 46.69ms avg, 1 call (total: 0.047s)
[22:28:26.477][INFO]     compute minimum enclosing aabb: 0.03%, 1.51ms avg, 1 call (total: 0.002s)
[22:28:26.477][INFO]     surface reconstruction subdomain-grid: 26.09%, 1464.00ms avg, 1 call (total: 1.464s)
[22:28:26.477][INFO]       decomposition: 4.08%, 59.77ms avg, 1 call (total: 0.060s)
[22:28:26.477][INFO]         classifying particles: 25.50%, 15.24ms avg, 1 call (total: 0.015s)
[22:28:26.477][INFO]         merging TL per cell particle counters: 0.40%, 0.24ms avg, 1 call (total: 0.000s)
[22:28:26.477][INFO]         initializing flat subdomain data and index mapping: 0.06%, 0.04ms avg, 1 call (total: 0.000s)
[22:28:26.477][INFO]         copying particles to subdomains: 61.86%, 36.98ms avg, 1 call (total: 0.037s)
[22:28:26.477][INFO]         sort subdomain particles: 12.12%, 7.25ms avg, 1 call (total: 0.007s)
[22:28:26.477][INFO]       compute_global_density_vector: 70.42%, 1030.95ms avg, 1 call (total: 1.031s)
[22:28:26.477][INFO]         subdomain density computation: ≈100.00%, 13.10ms avg, 1275 calls (total: 16.703s)
[22:28:26.477][INFO]           collect subdomain data: 0.14%, 0.02ms avg, 1275 calls (total: 0.023s)
[22:28:26.477][INFO]           initialize particle filter: 0.09%, 0.01ms avg, 1275 calls (total: 0.016s)
[22:28:26.477][INFO]           neighborhood_search_spatial_hashing_flat_filtered: 64.51%, 8.45ms avg, 1275 calls (total: 10.775s)
[22:28:26.477][INFO]             sequential_generate_cell_to_particle_map_with_positions: 5.56%, 0.47ms avg, 1275 calls (total: 0.599s)
[22:28:26.477][INFO]             collect particle neighbors: 93.38%, 7.89ms avg, 1275 calls (total: 10.062s)
[22:28:26.477][INFO]           sequential_compute_particle_densities_filtered: 8.96%, 1.17ms avg, 1275 calls (total: 1.497s)
[22:28:26.477][INFO]           update global density values: 0.17%, 0.02ms avg, 1275 calls (total: 0.029s)
[22:28:26.477][INFO]           update global neighbor list: 26.10%, 3.42ms avg, 1275 calls (total: 4.360s)
[22:28:26.477][INFO]       reconstruction: 22.92%, 335.59ms avg, 1 call (total: 0.336s)
[22:28:26.477][INFO]         subdomain reconstruction (sparse): ≈13.88%, 0.80ms avg, 962 calls (total: 0.771s)
[22:28:26.477][INFO]           density grid loop (sparse): 53.63%, 0.43ms avg, 962 calls (total: 0.413s)
[22:28:26.477][INFO]           mc triangulation loop: 44.18%, 0.35ms avg, 962 calls (total: 0.341s)
[22:28:26.477][INFO]         subdomain reconstruction (dense): ≈86.12%, 15.28ms avg, 313 calls (total: 4.783s)
[22:28:26.477][INFO]           density grid loop (neon): 84.75%, 12.95ms avg, 313 calls (total: 4.054s)
[22:28:26.477][INFO]           mc triangulation loop: 14.60%, 2.23ms avg, 313 calls (total: 0.698s)
[22:28:26.477][INFO]       stitching: 2.55%, 37.29ms avg, 1 call (total: 0.037s)
[22:28:26.477][INFO]         surface patch offset scan: 0.07%, 0.02ms avg, 1 call (total: 0.000s)
[22:28:26.477][INFO]         copy interior verts/tris and deduplicate exterior verts: 97.07%, 36.20ms avg, 1 call (total: 0.036s)
[22:28:26.477][INFO]     postprocessing: 67.78%, 3803.73ms avg, 1 call (total: 3.804s)
[22:28:26.477][INFO]       marching_cubes_cleanup: 25.04%, 952.52ms avg, 1 call (total: 0.953s)
[22:28:26.477][INFO]         determine nearest grid points: 0.20%, 1.87ms avg, 1 call (total: 0.002s)
[22:28:26.477][INFO]         mesh displacement: 99.65%, 949.23ms avg, 1 call (total: 0.949s)
[22:28:26.477][INFO]           construct_half_edge_mesh: 27.68%, 262.74ms avg, 1 call (total: 0.263s)
[22:28:26.477][INFO]           mesh displacement iteration: 64.94%, 205.48ms avg, 3 calls (total: 0.616s)
[22:28:26.477][INFO]       initialize interpolator: 63.15%, 2402.03ms avg, 1 call (total: 2.402s)
[22:28:26.477][INFO]         build R-tree: 98.66%, 2369.94ms avg, 1 call (total: 2.370s)
[22:28:26.477][INFO]       compute smoothing weights: 5.93%, 225.40ms avg, 1 call (total: 0.225s)
[22:28:26.477][INFO]         interpolate weighted neighbor counts: 79.66%, 179.55ms avg, 1 call (total: 0.180s)
[22:28:26.477][INFO]           interpolate_quantity_inplace: 99.99%, 179.53ms avg, 1 call (total: 0.180s)
[22:28:26.477][INFO]       mesh smoothing: 0.90%, 34.24ms avg, 1 call (total: 0.034s)
[22:28:26.477][INFO]         laplacian_smoothing: 99.82%, 34.18ms avg, 1 call (total: 0.034s)
[22:28:26.477][INFO]           laplacian_smoothing iter: 92.60%, 2.11ms avg, 15 calls (total: 0.032s)
[22:28:26.477][INFO]       compute normals: 0.90%, 34.34ms avg, 1 call (total: 0.034s)
[22:28:26.477][INFO]         mesh.par_vertex_normals: 42.33%, 14.54ms avg, 1 call (total: 0.015s)
[22:28:26.477][INFO]         par_laplacian_smoothing_normals_inplace: 55.29%, 18.99ms avg, 1 call (total: 0.019s)
[22:28:26.477][INFO]           smoothing iteration: 99.14%, 1.88ms avg, 10 calls (total: 0.019s)
[22:28:26.477][INFO]     write surface mesh to file: 1.18%, 66.33ms avg, 1 call (total: 0.066s)
[22:28:26.477][INFO]       write_vtk: 99.86%, 66.23ms avg, 1 call (total: 0.066s)
[22:28:26.477][INFO] Finished at 2026-11-30T22:28:26.477485+01:00.
```

</details>
