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
