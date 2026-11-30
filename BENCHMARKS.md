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
