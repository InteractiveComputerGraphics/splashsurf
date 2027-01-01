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

## Unreleased (SIMD code based on `fearless_simd`)

Measured on 2027-01-01 on an Apple M5 Pro (18 cores, macOS 27.3.1, rustc 1.101.0) at commit "Merge pull request #248 from InteractiveComputerGraphics/blender-addon-update".
Total: **0.99 s** (median of 10 runs, range 0.97 s to 1.00 s).

Changes since the previous entry:
 - The SIMD code uses the crate `fearless_simd` instead of own vector types, and the lookup tables of the level-set evaluation share one allocation per subdomain.

The output is byte-identical to the previous entry and identical on both machines. The code changes have little effect on these timings: the binary of the previous entry took 1.00 s in the same session, instead of 1.07 s when it was measured for that entry (with an older macOS and compiler version), while v0.15.0 took 1.81 s in both sessions.

Comparison with v0.15.0 on both machines (2027-01-01, median of 10 runs, all binaries interleaved, Mac after 8 minutes of warm-up, rustc 1.100.1 on the 5950X). The plain runs use the same command without the post-processing options. The last scene consists of 200 thousand isolated particles, reconstructed with the options of the plain runs.

| Scene | Machine | v0.15.0 | Previous entry | This entry | Total change |
|---|---|---:|---:|---:|---:|
| Canyon, post | M5 Pro | 1.81 s | 1.00 s | 0.99 s | −45.3% |
| Canyon, plain | M5 Pro | 1.25 s | 0.62 s | 0.61 s | −51.6% |
| Isolated particles | M5 Pro | 1.34 s | 0.26 s | 0.25 s | −81.2% |
| Canyon, post | 5950X | 4.04 s | 1.96 s | 1.93 s | −52.2% |
| Canyon, plain | 5950X | 2.10 s | 0.95 s | 0.93 s | −55.6% |
| Isolated particles | 5950X | 11.11 s | 0.57 s | 0.56 s | −95.0% |

The peak memory on the M5 Pro is 2.8 GB instead of 6.4 GB with v0.15.0 (plain: 1.8 GB instead of 3.5 GB).

<details>
<summary>Full log</summary>

```
[19:01:14.547][INFO] target/release/splashsurf v0.15.0 (splashsurf)
[19:01:14.547][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -o out/canyon_13353401_particles_surface.vtk -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10
[19:01:14.547][INFO] Using single precision (f32) for surface reconstruction.
[19:01:14.547][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[19:01:14.557][INFO] Successfully read dataset with 13353401 particle positions.
[19:01:14.557][INFO] Vectorization enabled with support detected for NEON instructions.
[19:01:14.558][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[19:01:14.558][INFO] Using subdomain grid: max domain extent (9691) > cubes per subdomain + 20% (76).
[19:01:14.558][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[19:01:14.558][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[19:01:14.558][INFO] Number of subdomains: 642960 (94x45x152)
[19:01:14.558][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[19:01:14.558][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[19:01:14.558][INFO] Starting classification of particles into subdomains.
[19:01:14.595][INFO] Starting computation of global density vector.
[19:01:14.688][INFO] Largest subdomain has 29220 particles.
[19:01:14.688][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[19:01:15.059][INFO] Starting stitching of subdomain meshes to global mesh.
[19:01:15.097][INFO] Global mesh has 12281068 vertices and 24555340 triangles.
[19:01:15.097][INFO] Post-processing: Performing mesh cleanup
[19:01:15.326][INFO] Post-processing: Cleanup reduced number of vertices to 62.98% and number of triangles to 62.97% of original mesh.
[19:01:15.326][INFO] Post-processing: Initializing interpolator...
[19:01:15.326][INFO] Constructing global acceleration structure for SPH interpolation to 7734008 vertices...
[19:01:15.350][INFO] Post-processing: Computing smoothing weights...
[19:01:15.382][INFO] Post-processing: Smoothing mesh...
[19:01:15.430][INFO] Post-processing: Computing surface normals...
[19:01:15.430][INFO] Using area weighted triangle normals for surface normals
[19:01:15.462][INFO] Post-processing: Smoothing normals...
[19:01:15.492][INFO] Writing mesh with 7734008 vertices and 15462100 cells to "out/canyon_13353401_particles_surface.vtk"...
[19:01:15.536][INFO] Successfully wrote mesh to file.
[19:01:15.536][INFO] Successfully finished processing all inputs.
[19:01:15.536][INFO] Timings:
[19:01:15.536][INFO] reconstruct subcommand: 100.00%, 989.33ms avg, 1 call (total: 0.989s)
[19:01:15.536][INFO]   surface reconstruction: 100.00%, 989.31ms avg, 1 call (total: 0.989s)
[19:01:15.536][INFO]     loading particle positions: 1.01%, 10.00ms avg, 1 call (total: 0.010s)
[19:01:15.536][INFO]     compute minimum enclosing aabb: 0.14%, 1.41ms avg, 1 call (total: 0.001s)
[19:01:15.536][INFO]     surface reconstruction subdomain-grid: 54.41%, 538.28ms avg, 1 call (total: 0.538s)
[19:01:15.536][INFO]       decomposition: 6.75%, 36.35ms avg, 1 call (total: 0.036s)
[19:01:15.536][INFO]         classifying particles: 43.80%, 15.92ms avg, 1 call (total: 0.016s)
[19:01:15.536][INFO]         initializing flat subdomain data and index mapping: 0.79%, 0.29ms avg, 1 call (total: 0.000s)
[19:01:15.536][INFO]         copying particles to subdomains: 55.37%, 20.12ms avg, 1 call (total: 0.020s)
[19:01:15.536][INFO]       compute_global_density_vector: 17.41%, 93.70ms avg, 1 call (total: 0.094s)
[19:01:15.536][INFO]         subdomain density computation: ≈100.00%, 0.42ms avg, 3886 calls (total: 1.650s)
[19:01:15.536][INFO]           collect subdomain data: 1.76%, 0.01ms avg, 3886 calls (total: 0.029s)
[19:01:15.536][INFO]           initialize particle filter: 1.59%, 0.01ms avg, 3886 calls (total: 0.026s)
[19:01:15.536][INFO]           sort particles into dense cell grid: 8.37%, 0.04ms avg, 3168 calls (total: 0.138s)
[19:01:15.536][INFO]           compute_particle_densities_simd: 84.28%, 0.44ms avg, 3168 calls (total: 1.391s)
[19:01:15.536][INFO]           update global density values: 3.83%, 0.02ms avg, 3168 calls (total: 0.063s)
[19:01:15.536][INFO]       reconstruction: 68.79%, 370.27ms avg, 1 call (total: 0.370s)
[19:01:15.536][INFO]         subdomain reconstruction: ≈100.00%, 1.69ms avg, 3886 calls (total: 6.574s)
[19:01:15.536][INFO]           reset level-set grid: 0.50%, 0.01ms avg, 3886 calls (total: 0.033s)
[19:01:15.536][INFO]           density grid loop (simd): 86.88%, 1.47ms avg, 3886 calls (total: 5.712s)
[19:01:15.536][INFO]           find inside points: 0.95%, 0.02ms avg, 3886 calls (total: 0.063s)
[19:01:15.536][INFO]           mc triangulation loop: 9.77%, 0.17ms avg, 3886 calls (total: 0.642s)
[19:01:15.536][INFO]       stitching: 7.04%, 37.92ms avg, 1 call (total: 0.038s)
[19:01:15.536][INFO]         surface patch offset scan: 0.03%, 0.01ms avg, 1 call (total: 0.000s)
[19:01:15.536][INFO]         copy interior verts/tris: 61.72%, 23.40ms avg, 1 call (total: 0.023s)
[19:01:15.536][INFO]         deduplicate exterior verts: 28.06%, 10.64ms avg, 1 call (total: 0.011s)
[19:01:15.536][INFO]         copy exterior tris: 8.91%, 3.38ms avg, 1 call (total: 0.003s)
[19:01:15.536][INFO]         free surface patches: 1.07%, 0.40ms avg, 1 call (total: 0.000s)
[19:01:15.536][INFO]     postprocessing: 39.92%, 394.97ms avg, 1 call (total: 0.395s)
[19:01:15.536][INFO]       marching_cubes_cleanup: 57.99%, 229.03ms avg, 1 call (total: 0.229s)
[19:01:15.536][INFO]         determine nearest grid points: 1.01%, 2.32ms avg, 1 call (total: 0.002s)
[19:01:15.536][INFO]         determine blocks of vertices: 2.23%, 5.11ms avg, 1 call (total: 0.005s)
[19:01:15.536][INFO]         sort triangles into blocks: 6.93%, 15.88ms avg, 1 call (total: 0.016s)
[19:01:15.536][INFO]         process blocks: 56.47%, 129.32ms avg, 1 call (total: 0.129s)
[19:01:15.536][INFO]         process borders: 15.52%, 35.54ms avg, 1 call (total: 0.036s)
[19:01:15.536][INFO]         merge borders: 2.88%, 6.60ms avg, 1 call (total: 0.007s)
[19:01:15.536][INFO]         assemble mesh: 12.68%, 29.03ms avg, 1 call (total: 0.029s)
[19:01:15.536][INFO]         free memory: 0.37%, 0.84ms avg, 1 call (total: 0.001s)
[19:01:15.536][INFO]       initialize interpolator: 6.22%, 24.59ms avg, 1 call (total: 0.025s)
[19:01:15.536][INFO]         build sorted cell grid: 99.95%, 24.57ms avg, 1 call (total: 0.025s)
[19:01:15.536][INFO]           mark cells near interpolation points: 18.90%, 4.64ms avg, 1 call (total: 0.005s)
[19:01:15.536][INFO]       compute smoothing weights: 8.09%, 31.97ms avg, 1 call (total: 0.032s)
[19:01:15.536][INFO]         interpolate weighted neighbor counts: 97.57%, 31.19ms avg, 1 call (total: 0.031s)
[19:01:15.536][INFO]           interpolate_scalar_quantity_simd: 99.99%, 31.19ms avg, 1 call (total: 0.031s)
[19:01:15.536][INFO]       mesh smoothing: 12.23%, 48.32ms avg, 1 call (total: 0.048s)
[19:01:15.536][INFO]         smooth vertices: 99.97%, 48.30ms avg, 1 call (total: 0.048s)
[19:01:15.536][INFO]           smoothing iteration: 97.90%, 3.15ms avg, 15 calls (total: 0.047s)
[19:01:15.536][INFO]       compute normals: 15.45%, 61.03ms avg, 1 call (total: 0.061s)
[19:01:15.536][INFO]         mesh.par_vertex_normals: 51.12%, 31.20ms avg, 1 call (total: 0.031s)
[19:01:15.536][INFO]         smooth normals: 48.82%, 29.79ms avg, 1 call (total: 0.030s)
[19:01:15.536][INFO]           smoothing iteration: 96.54%, 2.88ms avg, 10 calls (total: 0.029s)
[19:01:15.536][INFO]     write surface mesh to file: 4.51%, 44.63ms avg, 1 call (total: 0.045s)
[19:01:15.536][INFO]       write_mesh_vtk: 99.93%, 44.59ms avg, 1 call (total: 0.045s)
[19:01:15.536][INFO]         encode and write file: 98.11%, 43.75ms avg, 1 call (total: 0.044s)
[19:01:15.536][INFO] Finished at 2027-01-01T19:01:15.536781+01:00.
```

</details>

## Unreleased (SIMD densities and interpolation, mesh cleanup in blocks)

Measured on 2026-12-22 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Only visit rows of the level-set grid that are reached by particles".
Total: **1.07 s** (median of 10 runs, range 1.07 s to 1.08 s).

Changes since the previous entry:
 - The particle densities and the smoothing weights are computed with SIMD over the common neighbor candidates of all particles or vertices in a cell of the background grid, without neighbor lists. For the smoothing weights, the interpolator skips particles that are not close to the mesh.
 - The mesh cleanup processes the mesh in spatial blocks that fit into the cache instead of building a half-edge mesh of the whole surface.
 - The Laplacian smoothing of large meshes performs several iterations at once on tiles that fit into the cache. This is only used with at least 6 threads and not on Apple Silicon, where the memory bandwidth is not the bottleneck.
 - NEON and AVX2 share a faster level-set loop that computes the coordinates of the grid points only once per subdomain, and only the rows of the level-set grid that are reached by particles are cleared and searched for the surface. There is no separate evaluation of sparse subdomains anymore.
 - The stitching merges the vertices on the boundaries between the subdomains in parallel.

The output differs slightly from the previous entry: the densities and smoothing weights change at the rounding level of `f32`, and the mesh cleanup performs the collapses in a different order (see [CHANGELOG](CHANGELOG.md)). The output is identical on both machines. Measured in the same session (10 interleaved runs each, after 8 minutes of warm-up): v0.15.0 took 1.81 s and the commit "Update deps" (the state of `main` before these changes, with the same reconstruction code as the previous entry except for 32-bit triangle indices within the subdomains) 1.46 s.

Effect of every commit on both machines (2026-12-22, median of 10 runs per commit and mode, all commits interleaved, Mac after 8 minutes of warm-up, plain and post-processed runs alternating). The plain runs use the same command without the post-processing options. Changes below about 2% are within the noise of code layout effects.

| Commit | M5 Pro plain | M5 Pro post | 5950X plain | 5950X post |
|---|---:|---:|---:|---:|
| v0.15.0 | 1.27 s | 1.81 s | 2.02 s | 3.95 s |
| Update deps (`main`) | 0.83 s (−34.6%) | 1.46 s (−18.9%) | 1.32 s (−34.3%) | 3.23 s (−18.1%) |
| Compute the particle densities with SIMD directly from the neighbor candidates | −10.7% | −5.6% | −11.9% | −5.3% |
| Interpolate scalar quantities with SIMD for all points of a cell at once | −0.5% | −6.5% | −0.6% | −3.7% |
| Sort particles into the dense cell grid without calling floor | +0.6% | −0.6% | −1.4% | −1.5% |
| Move the chunked storage of the subdomain reconstruction into its own module | −0.4% | +0.3% | +0.7% | +0.7% |
| Clean up large marching cubes meshes in independent spatial blocks | +2.4% | −5.9% | −0.7% | −20.9% |
| Smooth large meshes in cache-sized tiles with several iterations at once | −0.3% | −1.5% | −0.2% | −7.1% |
| Share a faster SIMD level-set loop between NEON and AVX2 | −6.2% | −4.5% | −8.5% | −4.7% |
| Only visit rows of the level-set grid that are reached by particles | −9.9% | −6.2% | −9.9% | −5.2% |
| Total since `main` | 0.64 s (−23.1%) | 1.07 s (−26.9%) | 0.94 s (−29.0%) | 1.94 s (−40.0%) |
| Total since v0.15.0 | 0.64 s (−49.8%) | 1.07 s (−40.8%) | 0.94 s (−53.4%) | 1.94 s (−50.8%) |

The mesh cleanup and the smoothing in tiles gain more on the Ryzen, where both steps were limited by the memory bandwidth. In exchange, the computation of the vertex normals after the cleanup takes 34 ms instead of 24 ms on the M5 Pro, because it can no longer reuse memory freed by the previous cleanup (included in the total times). The plain reconstruction does not use the code of the mesh cleanup commit, so its slowdown on the M5 Pro is most likely a code layout effect in the level-set loop, which is replaced two commits later.

<details>
<summary>Full log</summary>

```
[19:08:48.823][INFO] target/release/splashsurf v0.15.0 (splashsurf)
[19:08:48.823][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -o out/canyon_13353401_particles_surface.vtk -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10
[19:08:48.823][INFO] Using single precision (f32) for surface reconstruction.
[19:08:48.823][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[19:08:48.834][INFO] Successfully read dataset with 13353401 particle positions.
[19:08:48.834][INFO] Vectorization enabled with support detected for NEON instructions.
[19:08:48.836][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[19:08:48.836][INFO] Using subdomain grid: max domain extent (9691) > cubes per subdomain + 20% (76).
[19:08:48.836][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[19:08:48.836][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[19:08:48.836][INFO] Number of subdomains: 642960 (94x45x152)
[19:08:48.836][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[19:08:48.836][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[19:08:48.836][INFO] Starting classification of particles into subdomains.
[19:08:48.876][INFO] Starting computation of global density vector.
[19:08:48.974][INFO] Largest subdomain has 29220 particles.
[19:08:48.974][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[19:08:49.378][INFO] Starting stitching of subdomain meshes to global mesh.
[19:08:49.413][INFO] Global mesh has 12281068 vertices and 24555340 triangles.
[19:08:49.413][INFO] Post-processing: Performing mesh cleanup
[19:08:49.664][INFO] Post-processing: Cleanup reduced number of vertices to 62.98% and number of triangles to 62.97% of original mesh.
[19:08:49.664][INFO] Post-processing: Initializing interpolator...
[19:08:49.664][INFO] Constructing global acceleration structure for SPH interpolation to 7734008 vertices...
[19:08:49.692][INFO] Post-processing: Computing smoothing weights...
[19:08:49.728][INFO] Post-processing: Smoothing mesh...
[19:08:49.778][INFO] Post-processing: Computing surface normals...
[19:08:49.778][INFO] Using area weighted triangle normals for surface normals
[19:08:49.812][INFO] Post-processing: Smoothing normals...
[19:08:49.844][INFO] Writing mesh with 7734008 vertices and 15462100 cells to "out/canyon_13353401_particles_surface.vtk"...
[19:08:49.892][INFO] Successfully wrote mesh to file.
[19:08:49.892][INFO] Successfully finished processing all inputs.
[19:08:49.892][INFO] Timings:
[19:08:49.892][INFO] reconstruct subcommand: 100.00%, 1068.76ms avg, 1 call (total: 1.069s)
[19:08:49.892][INFO]   surface reconstruction: 100.00%, 1068.73ms avg, 1 call (total: 1.069s)
[19:08:49.892][INFO]     loading particle positions: 1.06%, 11.29ms avg, 1 call (total: 0.011s)
[19:08:49.892][INFO]     compute minimum enclosing aabb: 0.14%, 1.50ms avg, 1 call (total: 0.001s)
[19:08:49.892][INFO]     surface reconstruction subdomain-grid: 54.02%, 577.29ms avg, 1 call (total: 0.577s)
[19:08:49.892][INFO]       decomposition: 7.07%, 40.80ms avg, 1 call (total: 0.041s)
[19:08:49.892][INFO]         classifying particles: 43.95%, 17.93ms avg, 1 call (total: 0.018s)
[19:08:49.892][INFO]         initializing flat subdomain data and index mapping: 0.85%, 0.35ms avg, 1 call (total: 0.000s)
[19:08:49.892][INFO]         copying particles to subdomains: 55.16%, 22.50ms avg, 1 call (total: 0.023s)
[19:08:49.892][INFO]       compute_global_density_vector: 16.86%, 97.34ms avg, 1 call (total: 0.097s)
[19:08:49.892][INFO]         subdomain density computation: ≈100.00%, 0.44ms avg, 3886 calls (total: 1.720s)
[19:08:49.892][INFO]           collect subdomain data: 1.74%, 0.01ms avg, 3886 calls (total: 0.030s)
[19:08:49.892][INFO]           initialize particle filter: 1.63%, 0.01ms avg, 3886 calls (total: 0.028s)
[19:08:49.892][INFO]           sort particles into dense cell grid: 8.16%, 0.04ms avg, 3168 calls (total: 0.140s)
[19:08:49.892][INFO]           compute_particle_densities_simd: 84.48%, 0.46ms avg, 3168 calls (total: 1.453s)
[19:08:49.892][INFO]           update global density values: 3.81%, 0.02ms avg, 3168 calls (total: 0.066s)
[19:08:49.892][INFO]       reconstruction: 69.92%, 403.64ms avg, 1 call (total: 0.404s)
[19:08:49.892][INFO]         subdomain reconstruction: ≈100.00%, 1.85ms avg, 3886 calls (total: 7.190s)
[19:08:49.892][INFO]           reset level-set grid: 0.48%, 0.01ms avg, 3886 calls (total: 0.034s)
[19:08:49.892][INFO]           density grid loop (simd): 87.54%, 1.62ms avg, 3886 calls (total: 6.294s)
[19:08:49.892][INFO]           find inside points: 0.93%, 0.02ms avg, 3886 calls (total: 0.067s)
[19:08:49.892][INFO]           mc triangulation loop: 9.23%, 0.17ms avg, 3886 calls (total: 0.663s)
[19:08:49.892][INFO]       stitching: 6.15%, 35.47ms avg, 1 call (total: 0.035s)
[19:08:49.892][INFO]         surface patch offset scan: 0.04%, 0.01ms avg, 1 call (total: 0.000s)
[19:08:49.892][INFO]         copy interior verts/tris: 53.12%, 18.84ms avg, 1 call (total: 0.019s)
[19:08:49.892][INFO]         deduplicate exterior verts: 35.19%, 12.49ms avg, 1 call (total: 0.012s)
[19:08:49.892][INFO]         copy exterior tris: 10.43%, 3.70ms avg, 1 call (total: 0.004s)
[19:08:49.892][INFO]         free surface patches: 0.99%, 0.35ms avg, 1 call (total: 0.000s)
[19:08:49.892][INFO]     postprocessing: 40.33%, 431.02ms avg, 1 call (total: 0.431s)
[19:08:49.892][INFO]       marching_cubes_cleanup: 58.31%, 251.35ms avg, 1 call (total: 0.251s)
[19:08:49.892][INFO]         determine nearest grid points: 1.09%, 2.75ms avg, 1 call (total: 0.003s)
[19:08:49.892][INFO]         determine blocks of vertices: 2.21%, 5.55ms avg, 1 call (total: 0.006s)
[19:08:49.892][INFO]         sort triangles into blocks: 7.29%, 18.33ms avg, 1 call (total: 0.018s)
[19:08:49.892][INFO]         process blocks: 56.25%, 141.38ms avg, 1 call (total: 0.141s)
[19:08:49.892][INFO]         process borders: 15.63%, 39.29ms avg, 1 call (total: 0.039s)
[19:08:49.892][INFO]         merge borders: 2.89%, 7.25ms avg, 1 call (total: 0.007s)
[19:08:49.892][INFO]         assemble mesh: 12.33%, 30.99ms avg, 1 call (total: 0.031s)
[19:08:49.892][INFO]         free memory: 0.41%, 1.02ms avg, 1 call (total: 0.001s)
[19:08:49.892][INFO]       initialize interpolator: 6.49%, 27.98ms avg, 1 call (total: 0.028s)
[19:08:49.892][INFO]         build sorted cell grid: 99.96%, 27.97ms avg, 1 call (total: 0.028s)
[19:08:49.892][INFO]           mark cells near interpolation points: 19.19%, 5.37ms avg, 1 call (total: 0.005s)
[19:08:49.892][INFO]       compute smoothing weights: 8.28%, 35.68ms avg, 1 call (total: 0.036s)
[19:08:49.892][INFO]         interpolate weighted neighbor counts: 97.18%, 34.67ms avg, 1 call (total: 0.035s)
[19:08:49.892][INFO]           interpolate_scalar_quantity_simd: 99.98%, 34.67ms avg, 1 call (total: 0.035s)
[19:08:49.892][INFO]       mesh smoothing: 11.58%, 49.93ms avg, 1 call (total: 0.050s)
[19:08:49.892][INFO]         smooth vertices: 99.97%, 49.91ms avg, 1 call (total: 0.050s)
[19:08:49.892][INFO]           smoothing iteration: 97.49%, 3.24ms avg, 15 calls (total: 0.049s)
[19:08:49.892][INFO]       compute normals: 15.32%, 66.04ms avg, 1 call (total: 0.066s)
[19:08:49.892][INFO]         mesh.par_vertex_normals: 51.31%, 33.88ms avg, 1 call (total: 0.034s)
[19:08:49.892][INFO]         smooth normals: 48.63%, 32.12ms avg, 1 call (total: 0.032s)
[19:08:49.892][INFO]           smoothing iteration: 96.04%, 3.08ms avg, 10 calls (total: 0.031s)
[19:08:49.892][INFO]     write surface mesh to file: 4.45%, 47.58ms avg, 1 call (total: 0.048s)
[19:08:49.892][INFO]       write_mesh_vtk: 99.89%, 47.53ms avg, 1 call (total: 0.048s)
[19:08:49.892][INFO]         encode and write file: 97.66%, 46.42ms avg, 1 call (total: 0.046s)
[19:08:49.892][INFO] Finished at 2026-12-22T19:08:49.892259+01:00.
```

</details>

## Unreleased (streaming VTK writer, reuse of subdomain memory)

Measured on 2026-12-19 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Compute the triangle normals of vertex normals on the fly".
Total: **1.45 s** (median of 10 runs, range 1.43 s to 1.46 s).

Changes since the previous entry:
 - The VTK file is encoded in parallel blocks directly from the mesh, while the previous block is written.
 - The small lookup tables of the SIMD level-set loops are allocated in their own cache lines. As ordinary heap allocations they could share cache lines with data written by other threads (false sharing), which made the loop of all threads up to ~15% slower in some runs, depending on the heap layout.
 - The subdomains write their particle densities with relaxed atomic stores instead of behind a single mutex, which became contended once the neighborhood search got faster.
 - The subdomains reuse per-thread memory (triangulation storage, neighborhood search buffers), and the stitching writes its elements directly to their final positions.
 - The vertex normals no longer collect all triangle normals into a temporary vector.

The output is byte-identical to the previous entry. All entries of this branch were measured again in one session on 2026-12-19, together with v0.15.0 and the binary of the "v0.15.0 development (refinements of the level-set evaluation, cleanup and I/O)" entry (10 interleaved runs each, after 10 minutes of warm-up): the binary of the previous entry took 1.53 s and the commit "Stream legacy VTK files and encode meshes directly" 1.52 s.

Effect of every commit of the branch on both machines (2026-12-19, median of 10 runs per commit and mode, all commits interleaved in alternating order, Mac after 10 minutes of warm-up). The plain runs use the same command without the post-processing options; plain and post-processed runs alternated, which made the Mac slower than in the session above, so only the relative changes are comparable. Changes below about 2% are within the noise of code layout effects.

| Commit | M5 Pro plain | M5 Pro post | 5950X plain | 5950X post |
|---|---:|---:|---:|---:|
| v0.15.0 (`main`) | 1.28 s | 1.81 s | 2.02 s | 3.95 s |
| Evaluate the NEON level set with a branch-free fused kernel per plane | −18.2% | −12.8% | +0.2% | +0.5% |
| Find and triangulate the surface cells of dense subdomains with bit masks | −1.2% | −0.6% | −0.9% | −0.9% |
| Encode legacy VTK files in parallel | −7.4% | −1.1% | −7.7% | −3.5% |
| Port the fused per-plane level-set loop to AVX2 | +1.7% | +0.4% | −11.5% | −5.5% |
| Stream legacy VTK files and encode meshes directly | −7.8% | −1.3% | −6.3% | −3.1% |
| Keep the lookup tables of the SIMD level-set loops in their own cache lines | −4.7% | −3.4% | −2.0% | −0.7% |
| Write the global particle densities without a lock | −0.4% | +0.1% | −0.7% | −0.5% |
| Reuse the memory of subdomains and write stitched elements directly | −1.4% | −1.1% | −8.9% | −3.9% |
| Compute the triangle normals of vertex normals on the fly | −0.5% | −0.2% | −1.8% | −1.0% |
| Total | 0.84 s (−34.6%) | 1.47 s (−18.9%) | 1.34 s (−33.8%) | 3.27 s (−17.4%) |

The level-set loops only affect their own architecture (NEON on the Mac, AVX2 on the Ryzen). Of the other changes, the reuse of subdomain memory mostly benefits the Ryzen under Windows, where fresh allocations and freeing many medium-sized heap blocks are expensive, and the parallel VTK encoding gains more with post-processing there. The cache-padded tables gain more on the Mac, whose cache lines are 128 bytes wide. The lock-free density writes matter in combination with the memory reuse (the faster neighborhood search makes the lock contended), so their own step is small in this order.

<details>
<summary>Full log</summary>

```
[10:44:55.662][INFO] target/release/splashsurf v0.15.0 (splashsurf)
[10:44:55.662][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[10:44:55.663][INFO] Using single precision (f32) for surface reconstruction.
[10:44:55.663][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[10:44:55.674][INFO] Successfully read dataset with 13353401 particle positions.
[10:44:55.675][INFO] Vectorization enabled with support detected for NEON instructions.
[10:44:55.676][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[10:44:55.676][INFO] Using subdomain grid: max domain extent (9691) > cubes per subdomain + 20% (76).
[10:44:55.676][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[10:44:55.676][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[10:44:55.676][INFO] Number of subdomains: 642960 (94x45x152)
[10:44:55.676][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[10:44:55.676][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[10:44:55.676][INFO] Starting classification of particles into subdomains.
[10:44:55.712][INFO] Starting computation of global density vector.
[10:44:55.882][INFO] Largest subdomain has 29220 particles.
[10:44:55.882][INFO] Subdomains with 1461 or less particles will be considered sparse.
[10:44:55.882][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[10:44:56.395][INFO] Starting stitching of subdomain meshes to global mesh.
[10:44:56.439][INFO] Global mesh has 12281068 vertices and 24555340 triangles.
[10:44:56.439][INFO] Post-processing: Performing mesh cleanup
[10:44:56.790][INFO] Post-processing: Cleanup reduced number of vertices to 62.98% and number of triangles to 62.97% of original mesh.
[10:44:56.790][INFO] Post-processing: Initializing interpolator...
[10:44:56.790][INFO] Constructing global acceleration structure for SPH interpolation to 7734003 vertices...
[10:44:56.825][INFO] Post-processing: Computing smoothing weights...
[10:44:56.935][INFO] Post-processing: Smoothing mesh...
[10:44:56.994][INFO] Post-processing: Computing surface normals...
[10:44:56.994][INFO] Using area weighted triangle normals for surface normals
[10:44:57.017][INFO] Post-processing: Smoothing normals...
[10:44:57.053][INFO] Writing mesh with 7734003 vertices and 15462090 cells to "out/canyon_13353401_particles_surface.vtk"...
[10:44:57.108][INFO] Successfully wrote mesh to file.
[10:44:57.109][INFO] Successfully finished processing all inputs.
[10:44:57.109][INFO] Timings:
[10:44:57.109][INFO] reconstruct subcommand: 100.00%, 1446.31ms avg, 1 call (total: 1.446s)
[10:44:57.109][INFO]   surface reconstruction: 100.00%, 1446.25ms avg, 1 call (total: 1.446s)
[10:44:57.109][INFO]     loading particle positions: 0.83%, 11.96ms avg, 1 call (total: 0.012s)
[10:44:57.109][INFO]     compute minimum enclosing aabb: 0.10%, 1.43ms avg, 1 call (total: 0.001s)
[10:44:57.109][INFO]     surface reconstruction subdomain-grid: 52.74%, 762.78ms avg, 1 call (total: 0.763s)
[10:44:57.109][INFO]       decomposition: 4.77%, 36.40ms avg, 1 call (total: 0.036s)
[10:44:57.109][INFO]         classifying particles: 44.50%, 16.20ms avg, 1 call (total: 0.016s)
[10:44:57.109][INFO]         initializing flat subdomain data and index mapping: 0.94%, 0.34ms avg, 1 call (total: 0.000s)
[10:44:57.109][INFO]         copying particles to subdomains: 54.50%, 19.84ms avg, 1 call (total: 0.020s)
[10:44:57.109][INFO]       compute_global_density_vector: 22.28%, 169.97ms avg, 1 call (total: 0.170s)
[10:44:57.109][INFO]         subdomain density computation: ≈100.00%, 0.78ms avg, 3886 calls (total: 3.016s)
[10:44:57.109][INFO]           collect subdomain data: 1.14%, 0.01ms avg, 3886 calls (total: 0.035s)
[10:44:57.109][INFO]           initialize particle filter: 0.91%, 0.01ms avg, 3886 calls (total: 0.028s)
[10:44:57.109][INFO]           neighborhood_search_dense_grid_flat_filtered: 76.55%, 0.59ms avg, 3886 calls (total: 2.309s)
[10:44:57.109][INFO]             sort particles into dense cell grid: 6.48%, 0.04ms avg, 3886 calls (total: 0.150s)
[10:44:57.109][INFO]             collect particle neighbors: 93.35%, 0.55ms avg, 3886 calls (total: 2.155s)
[10:44:57.109][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 19.03%, 0.15ms avg, 3886 calls (total: 0.574s)
[10:44:57.109][INFO]           update global density values: 2.23%, 0.02ms avg, 3886 calls (total: 0.067s)
[10:44:57.109][INFO]       reconstruction: 67.22%, 512.76ms avg, 1 call (total: 0.513s)
[10:44:57.109][INFO]         subdomain reconstruction (sparse): ≈10.29%, 0.44ms avg, 2126 calls (total: 0.940s)
[10:44:57.109][INFO]           density grid loop (sparse): 74.76%, 0.33ms avg, 2126 calls (total: 0.703s)
[10:44:57.109][INFO]           mc triangulation loop: 21.81%, 0.10ms avg, 2126 calls (total: 0.205s)
[10:44:57.109][INFO]         subdomain reconstruction (dense): ≈89.71%, 4.66ms avg, 1760 calls (total: 8.195s)
[10:44:57.109][INFO]           density grid loop (neon): 85.77%, 3.99ms avg, 1760 calls (total: 7.029s)
[10:44:57.109][INFO]           mc triangulation loop: 12.51%, 0.58ms avg, 1760 calls (total: 1.025s)
[10:44:57.109][INFO]       stitching: 5.71%, 43.56ms avg, 1 call (total: 0.044s)
[10:44:57.109][INFO]         surface patch offset scan: 0.03%, 0.01ms avg, 1 call (total: 0.000s)
[10:44:57.109][INFO]         copy interior verts/tris: 47.44%, 20.67ms avg, 1 call (total: 0.021s)
[10:44:57.109][INFO]         deduplicate exterior verts: 42.59%, 18.55ms avg, 1 call (total: 0.019s)
[10:44:57.109][INFO]         copy exterior tris: 8.54%, 3.72ms avg, 1 call (total: 0.004s)
[10:44:57.109][INFO]         free surface patches: 1.14%, 0.50ms avg, 1 call (total: 0.000s)
[10:44:57.109][INFO]     postprocessing: 42.44%, 613.78ms avg, 1 call (total: 0.614s)
[10:44:57.109][INFO]       marching_cubes_cleanup: 57.26%, 351.45ms avg, 1 call (total: 0.351s)
[10:44:57.109][INFO]         determine nearest grid points: 2.04%, 7.18ms avg, 1 call (total: 0.007s)
[10:44:57.109][INFO]         mesh displacement: 97.95%, 344.26ms avg, 1 call (total: 0.344s)
[10:44:57.109][INFO]           construct_half_edge_mesh: 44.32%, 152.59ms avg, 1 call (total: 0.153s)
[10:44:57.109][INFO]             sort edges by vertex: 22.54%, 34.39ms avg, 1 call (total: 0.034s)
[10:44:57.109][INFO]             find opposite edges: 31.27%, 47.71ms avg, 1 call (total: 0.048s)
[10:44:57.109][INFO]             number half-edges: 9.96%, 15.20ms avg, 1 call (total: 0.015s)
[10:44:57.109][INFO]             create half-edges: 20.09%, 30.66ms avg, 1 call (total: 0.031s)
[10:44:57.109][INFO]             collect vertex connectivity: 16.11%, 24.59ms avg, 1 call (total: 0.025s)
[10:44:57.109][INFO]           mesh displacement iteration: 37.39%, 32.18ms avg, 4 calls (total: 0.129s)
[10:44:57.109][INFO]             find collapse candidates: 19.38%, 6.24ms avg, 4 calls (total: 0.025s)
[10:44:57.109][INFO]             grid point coordinates: 1.57%, 2.02ms avg, 1 call (total: 0.002s)
[10:44:57.109][INFO]             sort candidates into blocks: 6.28%, 8.08ms avg, 1 call (total: 0.008s)
[10:44:57.109][INFO]             parallel collapses: 71.66%, 92.23ms avg, 1 call (total: 0.092s)
[10:44:57.109][INFO]             sequential collapses: 1.10%, 0.35ms avg, 4 calls (total: 0.001s)
[10:44:57.109][INFO]           into_parts: 17.89%, 61.60ms avg, 1 call (total: 0.062s)
[10:44:57.109][INFO]       initialize interpolator: 5.69%, 34.92ms avg, 1 call (total: 0.035s)
[10:44:57.109][INFO]         build sorted cell grid: 99.95%, 34.91ms avg, 1 call (total: 0.035s)
[10:44:57.109][INFO]       compute smoothing weights: 17.96%, 110.22ms avg, 1 call (total: 0.110s)
[10:44:57.109][INFO]         interpolate weighted neighbor counts: 99.12%, 109.25ms avg, 1 call (total: 0.109s)
[10:44:57.109][INFO]           interpolate_quantity_inplace: 100.00%, 109.24ms avg, 1 call (total: 0.109s)
[10:44:57.109][INFO]       mesh smoothing: 9.50%, 58.32ms avg, 1 call (total: 0.058s)
[10:44:57.109][INFO]         laplacian_smoothing: 99.92%, 58.27ms avg, 1 call (total: 0.058s)
[10:44:57.109][INFO]           laplacian_smoothing iter: 90.88%, 3.53ms avg, 15 calls (total: 0.053s)
[10:44:57.109][INFO]       compute normals: 9.57%, 58.76ms avg, 1 call (total: 0.059s)
[10:44:57.109][INFO]         mesh.par_vertex_normals: 39.87%, 23.43ms avg, 1 call (total: 0.023s)
[10:44:57.109][INFO]         par_laplacian_smoothing_normals_inplace: 59.96%, 35.23ms avg, 1 call (total: 0.035s)
[10:44:57.109][INFO]           smoothing iteration: 98.41%, 3.47ms avg, 10 calls (total: 0.035s)
[10:44:57.109][INFO]     write surface mesh to file: 3.87%, 55.94ms avg, 1 call (total: 0.056s)
[10:44:57.109][INFO]       write_mesh_vtk: 99.90%, 55.88ms avg, 1 call (total: 0.056s)
[10:44:57.109][INFO]         encode and write file: 98.87%, 55.25ms avg, 1 call (total: 0.055s)
[10:44:57.109][INFO] Finished at 2026-12-19T10:44:57.109676+01:00.
```

</details>

## Unreleased (faster level-set evaluation, triangulation and VTK writing)

Measured on 2026-12-19 on an Apple M5 Pro (18 cores, macOS 27.2) at commit "Port the fused per-plane level-set loop to AVX2".
Total: **1.53 s** (median of 10 runs, range 1.51 s to 1.56 s).

Changes since v0.15.0: branch-free level-set evaluation of dense subdomains with fused multiply-adds (the values change at the rounding level of `f32`), triangulation of dense subdomains with bit masks of the cells that cross the surface, and parallel encoding of VTK files (see [CHANGELOG](CHANGELOG.md)). Measured in the same session as the entry above: v0.15.0 took 1.84 s and the binary of the "v0.15.0 development (refinements of the level-set evaluation, cleanup and I/O)" entry 1.83 s. The first measurement of this entry on 2026-12-17 gave 1.47 s (1.79 s for the binary of that development entry in the same session).

<details>
<summary>Full log</summary>

```
[10:44:52.493][INFO] target/release/splashsurf v0.15.0 (splashsurf)
[10:44:52.493][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[10:44:52.493][INFO] Using single precision (f32) for surface reconstruction.
[10:44:52.493][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[10:44:52.503][INFO] Successfully read dataset with 13353401 particle positions.
[10:44:52.504][INFO] Vectorization enabled with support detected for NEON instructions.
[10:44:52.505][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[10:44:52.505][INFO] Using subdomain grid: max domain extent (9691) > cubes per subdomain + 20% (76).
[10:44:52.505][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[10:44:52.505][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[10:44:52.505][INFO] Number of subdomains: 642960 (94x45x152)
[10:44:52.505][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[10:44:52.505][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[10:44:52.505][INFO] Starting classification of particles into subdomains.
[10:44:52.542][INFO] Starting computation of global density vector.
[10:44:52.711][INFO] Largest subdomain has 29220 particles.
[10:44:52.711][INFO] Subdomains with 1461 or less particles will be considered sparse.
[10:44:52.711][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[10:44:53.275][INFO] Starting stitching of subdomain meshes to global mesh.
[10:44:53.325][INFO] Global mesh has 12281068 vertices and 24555340 triangles.
[10:44:53.326][INFO] Post-processing: Performing mesh cleanup
[10:44:53.671][INFO] Post-processing: Cleanup reduced number of vertices to 62.98% and number of triangles to 62.97% of original mesh.
[10:44:53.671][INFO] Post-processing: Initializing interpolator...
[10:44:53.671][INFO] Constructing global acceleration structure for SPH interpolation to 7734003 vertices...
[10:44:53.705][INFO] Post-processing: Computing smoothing weights...
[10:44:53.815][INFO] Post-processing: Smoothing mesh...
[10:44:53.877][INFO] Post-processing: Computing surface normals...
[10:44:53.877][INFO] Using area weighted triangle normals for surface normals
[10:44:53.900][INFO] Post-processing: Smoothing normals...
[10:44:53.935][INFO] Writing mesh with 7734003 vertices and 15462090 cells to "out/canyon_13353401_particles_surface.vtk"...
[10:44:54.016][INFO] Successfully wrote mesh to file.
[10:44:54.016][INFO] Successfully finished processing all inputs.
[10:44:54.016][INFO] Timings:
[10:44:54.016][INFO] reconstruct subcommand: 100.00%, 1522.50ms avg, 1 call (total: 1.522s)
[10:44:54.016][INFO]   surface reconstruction: 100.00%, 1522.45ms avg, 1 call (total: 1.522s)
[10:44:54.016][INFO]     loading particle positions: 0.68%, 10.30ms avg, 1 call (total: 0.010s)
[10:44:54.016][INFO]     compute minimum enclosing aabb: 0.09%, 1.44ms avg, 1 call (total: 0.001s)
[10:44:54.016][INFO]     surface reconstruction subdomain-grid: 53.90%, 820.58ms avg, 1 call (total: 0.821s)
[10:44:54.016][INFO]       decomposition: 4.51%, 37.02ms avg, 1 call (total: 0.037s)
[10:44:54.016][INFO]         classifying particles: 41.71%, 15.44ms avg, 1 call (total: 0.015s)
[10:44:54.016][INFO]         initializing flat subdomain data and index mapping: 2.54%, 0.94ms avg, 1 call (total: 0.001s)
[10:44:54.016][INFO]         copying particles to subdomains: 55.69%, 20.62ms avg, 1 call (total: 0.021s)
[10:44:54.016][INFO]       compute_global_density_vector: 20.56%, 168.67ms avg, 1 call (total: 0.169s)
[10:44:54.016][INFO]         subdomain density computation: ≈100.00%, 0.77ms avg, 3886 calls (total: 2.989s)
[10:44:54.016][INFO]           collect subdomain data: 1.15%, 0.01ms avg, 3886 calls (total: 0.035s)
[10:44:54.016][INFO]           initialize particle filter: 0.89%, 0.01ms avg, 3886 calls (total: 0.027s)
[10:44:54.016][INFO]           neighborhood_search_dense_grid_flat_filtered: 74.87%, 0.58ms avg, 3886 calls (total: 2.238s)
[10:44:54.016][INFO]             sort particles into dense cell grid: 5.71%, 0.03ms avg, 3886 calls (total: 0.128s)
[10:44:54.016][INFO]             collect particle neighbors: 93.98%, 0.54ms avg, 3886 calls (total: 2.103s)
[10:44:54.016][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 18.75%, 0.14ms avg, 3886 calls (total: 0.560s)
[10:44:54.016][INFO]           update global density values: 4.19%, 0.03ms avg, 3886 calls (total: 0.125s)
[10:44:54.016][INFO]       reconstruction: 68.73%, 563.98ms avg, 1 call (total: 0.564s)
[10:44:54.016][INFO]         subdomain reconstruction (dense): ≈91.03%, 5.16ms avg, 1760 calls (total: 9.078s)
[10:44:54.016][INFO]           density grid loop (neon): 87.03%, 4.49ms avg, 1760 calls (total: 7.901s)
[10:44:54.016][INFO]           mc triangulation loop: 12.30%, 0.63ms avg, 1760 calls (total: 1.116s)
[10:44:54.016][INFO]         subdomain reconstruction (sparse): ≈8.97%, 0.42ms avg, 2126 calls (total: 0.894s)
[10:44:54.016][INFO]           density grid loop (sparse): 74.11%, 0.31ms avg, 2126 calls (total: 0.663s)
[10:44:54.016][INFO]           mc triangulation loop: 23.34%, 0.10ms avg, 2126 calls (total: 0.209s)
[10:44:54.016][INFO]       stitching: 6.06%, 49.73ms avg, 1 call (total: 0.050s)
[10:44:54.016][INFO]         surface patch offset scan: 0.05%, 0.03ms avg, 1 call (total: 0.000s)
[10:44:54.016][INFO]         copy interior verts/tris: 39.10%, 19.44ms avg, 1 call (total: 0.019s)
[10:44:54.016][INFO]         deduplicate exterior verts: 39.96%, 19.87ms avg, 1 call (total: 0.020s)
[10:44:54.016][INFO]         copy exterior tris: 13.91%, 6.91ms avg, 1 call (total: 0.007s)
[10:44:54.016][INFO]     postprocessing: 40.03%, 609.49ms avg, 1 call (total: 0.609s)
[10:44:54.016][INFO]       marching_cubes_cleanup: 56.60%, 344.97ms avg, 1 call (total: 0.345s)
[10:44:54.016][INFO]         determine nearest grid points: 2.49%, 8.58ms avg, 1 call (total: 0.009s)
[10:44:54.016][INFO]         mesh displacement: 97.51%, 336.38ms avg, 1 call (total: 0.336s)
[10:44:54.016][INFO]           construct_half_edge_mesh: 44.50%, 149.69ms avg, 1 call (total: 0.150s)
[10:44:54.016][INFO]             sort edges by vertex: 25.74%, 38.52ms avg, 1 call (total: 0.039s)
[10:44:54.016][INFO]             find opposite edges: 30.77%, 46.05ms avg, 1 call (total: 0.046s)
[10:44:54.016][INFO]             number half-edges: 9.90%, 14.81ms avg, 1 call (total: 0.015s)
[10:44:54.016][INFO]             create half-edges: 17.87%, 26.75ms avg, 1 call (total: 0.027s)
[10:44:54.016][INFO]             collect vertex connectivity: 15.67%, 23.46ms avg, 1 call (total: 0.023s)
[10:44:54.016][INFO]           mesh displacement iteration: 37.12%, 31.22ms avg, 4 calls (total: 0.125s)
[10:44:54.016][INFO]             find collapse candidates: 19.61%, 6.12ms avg, 4 calls (total: 0.024s)
[10:44:54.016][INFO]             grid point coordinates: 1.41%, 1.76ms avg, 1 call (total: 0.002s)
[10:44:54.016][INFO]             sort candidates into blocks: 7.45%, 9.31ms avg, 1 call (total: 0.009s)
[10:44:54.016][INFO]             parallel collapses: 70.32%, 87.82ms avg, 1 call (total: 0.088s)
[10:44:54.016][INFO]             sequential collapses: 1.19%, 0.37ms avg, 4 calls (total: 0.001s)
[10:44:54.016][INFO]           into_parts: 18.03%, 60.66ms avg, 1 call (total: 0.061s)
[10:44:54.016][INFO]       initialize interpolator: 5.72%, 34.86ms avg, 1 call (total: 0.035s)
[10:44:54.016][INFO]         build sorted cell grid: 99.95%, 34.84ms avg, 1 call (total: 0.035s)
[10:44:54.016][INFO]       compute smoothing weights: 18.02%, 109.81ms avg, 1 call (total: 0.110s)
[10:44:54.016][INFO]         interpolate weighted neighbor counts: 99.36%, 109.11ms avg, 1 call (total: 0.109s)
[10:44:54.016][INFO]           interpolate_quantity_inplace: 100.00%, 109.11ms avg, 1 call (total: 0.109s)
[10:44:54.016][INFO]       mesh smoothing: 10.16%, 61.94ms avg, 1 call (total: 0.062s)
[10:44:54.016][INFO]         laplacian_smoothing: 99.94%, 61.91ms avg, 1 call (total: 0.062s)
[10:44:54.016][INFO]           laplacian_smoothing iter: 93.17%, 3.85ms avg, 15 calls (total: 0.058s)
[10:44:54.016][INFO]       compute normals: 9.49%, 57.83ms avg, 1 call (total: 0.058s)
[10:44:54.016][INFO]         mesh.par_vertex_normals: 38.69%, 22.38ms avg, 1 call (total: 0.022s)
[10:44:54.016][INFO]         par_laplacian_smoothing_normals_inplace: 61.13%, 35.35ms avg, 1 call (total: 0.035s)
[10:44:54.016][INFO]           smoothing iteration: 98.41%, 3.48ms avg, 10 calls (total: 0.035s)
[10:44:54.016][INFO]     write surface mesh to file: 5.29%, 80.56ms avg, 1 call (total: 0.081s)
[10:44:54.016][INFO]       write_vtk: 99.92%, 80.49ms avg, 1 call (total: 0.080s)
[10:44:54.016][INFO]         convert to vtk data set: 11.29%, 9.09ms avg, 1 call (total: 0.009s)
[10:44:54.016][INFO]         encode vtk file: 25.30%, 20.37ms avg, 1 call (total: 0.020s)
[10:44:54.016][INFO]         write file: 63.36%, 51.00ms avg, 1 call (total: 0.051s)
[10:44:54.016][INFO] Finished at 2026-12-19T10:44:54.016584+01:00.
```

</details>

## v0.15.0

Measured on 2026-12-19 on an Apple M5 Pro (18 cores, macOS 27.2), in the same session as the entries above.
Total: **1.84 s** (median of 10 runs, range 1.81 s to 1.86 s).

Changes since the previous entry: fixes and cleanups before the release, among them the corrected weighted Laplacian smoothing and its new default weight normalization (see [CHANGELOG](CHANGELOG.md)). The 0.15.0 changelog quotes the 1.78 s of the previous entry, whose binary took 1.83 s in this session. The first measurement of this entry on 2026-12-17 gave 1.83 s.

<details>
<summary>Full log</summary>

```
[10:45:05.739][INFO] target/release/splashsurf v0.15.0 (splashsurf)
[10:45:05.739][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10 --output-dir=out
[10:45:05.739][INFO] Using single precision (f32) for surface reconstruction.
[10:45:05.739][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[10:45:05.750][INFO] Successfully read dataset with 13353401 particle positions.
[10:45:05.750][INFO] Vectorization enabled with support detected for NEON instructions.
[10:45:05.751][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[10:45:05.751][INFO] Using subdomain grid: max domain extent (9691) > cubes per subdomain + 20% (76).
[10:45:05.751][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[10:45:05.751][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[10:45:05.751][INFO] Number of subdomains: 642960 (94x45x152)
[10:45:05.751][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[10:45:05.751][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[10:45:05.751][INFO] Starting classification of particles into subdomains.
[10:45:05.785][INFO] Starting computation of global density vector.
[10:45:05.956][INFO] Largest subdomain has 29220 particles.
[10:45:05.957][INFO] Subdomains with 1461 or less particles will be considered sparse.
[10:45:05.957][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[10:45:06.777][INFO] Starting stitching of subdomain meshes to global mesh.
[10:45:06.830][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[10:45:06.830][INFO] Post-processing: Performing mesh cleanup
[10:45:07.185][INFO] Post-processing: Cleanup reduced number of vertices to 62.98% and number of triangles to 62.97% of original mesh.
[10:45:07.185][INFO] Post-processing: Initializing interpolator...
[10:45:07.185][INFO] Constructing global acceleration structure for SPH interpolation to 7734009 vertices...
[10:45:07.219][INFO] Post-processing: Computing smoothing weights...
[10:45:07.329][INFO] Post-processing: Smoothing mesh...
[10:45:07.387][INFO] Post-processing: Computing surface normals...
[10:45:07.387][INFO] Using area weighted triangle normals for surface normals
[10:45:07.410][INFO] Post-processing: Smoothing normals...
[10:45:07.445][INFO] Writing mesh with 7734009 vertices and 15462102 cells to "out/canyon_13353401_particles_surface.vtk"...
[10:45:07.575][INFO] Successfully wrote mesh to file.
[10:45:07.575][INFO] Successfully finished processing all inputs.
[10:45:07.575][INFO] Timings:
[10:45:07.575][INFO] reconstruct subcommand: 100.00%, 1835.75ms avg, 1 call (total: 1.836s)
[10:45:07.575][INFO]   surface reconstruction: 100.00%, 1835.71ms avg, 1 call (total: 1.836s)
[10:45:07.575][INFO]     loading particle positions: 0.57%, 10.45ms avg, 1 call (total: 0.010s)
[10:45:07.575][INFO]     compute minimum enclosing aabb: 0.07%, 1.31ms avg, 1 call (total: 0.001s)
[10:45:07.575][INFO]     surface reconstruction subdomain-grid: 58.79%, 1079.26ms avg, 1 call (total: 1.079s)
[10:45:07.575][INFO]       decomposition: 3.17%, 34.20ms avg, 1 call (total: 0.034s)
[10:45:07.575][INFO]         classifying particles: 45.42%, 15.53ms avg, 1 call (total: 0.016s)
[10:45:07.575][INFO]         initializing flat subdomain data and index mapping: 2.82%, 0.97ms avg, 1 call (total: 0.001s)
[10:45:07.575][INFO]         copying particles to subdomains: 51.70%, 17.68ms avg, 1 call (total: 0.018s)
[10:45:07.575][INFO]       compute_global_density_vector: 15.88%, 171.36ms avg, 1 call (total: 0.171s)
[10:45:07.575][INFO]         subdomain density computation: ≈100.00%, 0.78ms avg, 3886 calls (total: 3.039s)
[10:45:07.575][INFO]           collect subdomain data: 1.17%, 0.01ms avg, 3886 calls (total: 0.035s)
[10:45:07.575][INFO]           initialize particle filter: 0.88%, 0.01ms avg, 3886 calls (total: 0.027s)
[10:45:07.575][INFO]           neighborhood_search_dense_grid_flat_filtered: 75.31%, 0.59ms avg, 3886 calls (total: 2.289s)
[10:45:07.575][INFO]             sort particles into dense cell grid: 5.78%, 0.03ms avg, 3886 calls (total: 0.132s)
[10:45:07.575][INFO]             collect particle neighbors: 93.86%, 0.55ms avg, 3886 calls (total: 2.148s)
[10:45:07.575][INFO]           sequential_compute_particle_densities_and_weighted_neighbor_counts_filtered: 18.46%, 0.14ms avg, 3886 calls (total: 0.561s)
[10:45:07.575][INFO]           update global density values: 4.04%, 0.03ms avg, 3886 calls (total: 0.123s)
[10:45:07.575][INFO]       reconstruction: 76.00%, 820.29ms avg, 1 call (total: 0.820s)
[10:45:07.575][INFO]         subdomain reconstruction (sparse): ≈6.72%, 0.46ms avg, 2126 calls (total: 0.981s)
[10:45:07.575][INFO]           density grid loop (sparse): 75.51%, 0.35ms avg, 2126 calls (total: 0.741s)
[10:45:07.575][INFO]           mc triangulation loop: 22.08%, 0.10ms avg, 2126 calls (total: 0.217s)
[10:45:07.575][INFO]         subdomain reconstruction (dense): ≈93.28%, 7.73ms avg, 1760 calls (total: 13.613s)
[10:45:07.575][INFO]           density grid loop (neon): 87.11%, 6.74ms avg, 1760 calls (total: 11.858s)
[10:45:07.575][INFO]           mc triangulation loop: 12.44%, 0.96ms avg, 1760 calls (total: 1.693s)
[10:45:07.575][INFO]       stitching: 4.82%, 52.06ms avg, 1 call (total: 0.052s)
[10:45:07.575][INFO]         surface patch offset scan: 0.06%, 0.03ms avg, 1 call (total: 0.000s)
[10:45:07.575][INFO]         copy interior verts/tris: 37.68%, 19.61ms avg, 1 call (total: 0.020s)
[10:45:07.575][INFO]         deduplicate exterior verts: 41.43%, 21.57ms avg, 1 call (total: 0.022s)
[10:45:07.575][INFO]         copy exterior tris: 20.20%, 10.52ms avg, 1 call (total: 0.011s)
[10:45:07.575][INFO]     postprocessing: 33.52%, 615.31ms avg, 1 call (total: 0.615s)
[10:45:07.575][INFO]       marching_cubes_cleanup: 57.59%, 354.34ms avg, 1 call (total: 0.354s)
[10:45:07.575][INFO]         determine nearest grid points: 2.36%, 8.35ms avg, 1 call (total: 0.008s)
[10:45:07.575][INFO]         mesh displacement: 97.64%, 346.00ms avg, 1 call (total: 0.346s)
[10:45:07.575][INFO]           construct_half_edge_mesh: 44.79%, 154.97ms avg, 1 call (total: 0.155s)
[10:45:07.575][INFO]             sort edges by vertex: 24.85%, 38.51ms avg, 1 call (total: 0.039s)
[10:45:07.575][INFO]             find opposite edges: 30.84%, 47.80ms avg, 1 call (total: 0.048s)
[10:45:07.575][INFO]             number half-edges: 10.02%, 15.52ms avg, 1 call (total: 0.016s)
[10:45:07.575][INFO]             create half-edges: 18.78%, 29.11ms avg, 1 call (total: 0.029s)
[10:45:07.575][INFO]             collect vertex connectivity: 15.47%, 23.98ms avg, 1 call (total: 0.024s)
[10:45:07.575][INFO]           mesh displacement iteration: 37.27%, 32.24ms avg, 4 calls (total: 0.129s)
[10:45:07.575][INFO]             find collapse candidates: 19.63%, 6.33ms avg, 4 calls (total: 0.025s)
[10:45:07.575][INFO]             grid point coordinates: 1.76%, 2.27ms avg, 1 call (total: 0.002s)
[10:45:07.575][INFO]             sort candidates into blocks: 8.53%, 11.00ms avg, 1 call (total: 0.011s)
[10:45:07.575][INFO]             parallel collapses: 68.95%, 88.92ms avg, 1 call (total: 0.089s)
[10:45:07.575][INFO]             sequential collapses: 1.12%, 0.36ms avg, 4 calls (total: 0.001s)
[10:45:07.575][INFO]           into_parts: 17.61%, 60.92ms avg, 1 call (total: 0.061s)
[10:45:07.575][INFO]       initialize interpolator: 5.66%, 34.85ms avg, 1 call (total: 0.035s)
[10:45:07.575][INFO]         build sorted cell grid: 99.94%, 34.83ms avg, 1 call (total: 0.035s)
[10:45:07.575][INFO]       compute smoothing weights: 17.84%, 109.78ms avg, 1 call (total: 0.110s)
[10:45:07.575][INFO]         interpolate weighted neighbor counts: 99.31%, 109.02ms avg, 1 call (total: 0.109s)
[10:45:07.575][INFO]           interpolate_quantity_inplace: 100.00%, 109.02ms avg, 1 call (total: 0.109s)
[10:45:07.575][INFO]       mesh smoothing: 9.41%, 57.91ms avg, 1 call (total: 0.058s)
[10:45:07.575][INFO]         laplacian_smoothing: 99.93%, 57.87ms avg, 1 call (total: 0.058s)
[10:45:07.575][INFO]           laplacian_smoothing iter: 92.41%, 3.57ms avg, 15 calls (total: 0.053s)
[10:45:07.575][INFO]       compute normals: 9.48%, 58.35ms avg, 1 call (total: 0.058s)
[10:45:07.575][INFO]         mesh.par_vertex_normals: 38.97%, 22.74ms avg, 1 call (total: 0.023s)
[10:45:07.575][INFO]         par_laplacian_smoothing_normals_inplace: 60.84%, 35.50ms avg, 1 call (total: 0.035s)
[10:45:07.575][INFO]           smoothing iteration: 98.41%, 3.49ms avg, 10 calls (total: 0.035s)
[10:45:07.575][INFO]     write surface mesh to file: 7.04%, 129.28ms avg, 1 call (total: 0.129s)
[10:45:07.575][INFO]       write_vtk: 99.94%, 129.21ms avg, 1 call (total: 0.129s)
[10:45:07.575][INFO]         convert to vtk data set: 6.77%, 8.74ms avg, 1 call (total: 0.009s)
[10:45:07.575][INFO]         encode vtk file: 54.87%, 70.90ms avg, 1 call (total: 0.071s)
[10:45:07.575][INFO]         write file: 38.34%, 49.54ms avg, 1 call (total: 0.050s)
[10:45:07.575][INFO] Finished at 2026-12-19T10:45:07.575621+01:00.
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
