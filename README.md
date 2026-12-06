# ![splashsurf logo](https://raw.githubusercontent.com/InteractiveComputerGraphics/splashsurf/main/logos/logo_small.svg "splashsurf")
[![On crates.io](https://img.shields.io/crates/v/splashsurf)](https://crates.io/crates/splashsurf)
[![On PyPI](https://img.shields.io/pypi/v/pysplashsurf)](https://pypi.org/project/pysplashsurf/)
[![Rust docs](https://img.shields.io/docsrs/splashsurf_lib?label=Rust%20docs&logo=rust)](https://docs.rs/splashsurf_lib)
[![Python docs](https://img.shields.io/readthedocs/pysplashsurf/stable?label=Python%20docs&logo=readthedocs&logoColor=white)](https://pysplashsurf.readthedocs.io/)
[![Commits since last release](https://img.shields.io/github/commits-since/InteractiveComputerGraphics/splashsurf/latest)](https://github.com/InteractiveComputerGraphics/splashsurf)
[![License: MIT](https://img.shields.io/crates/l/splashsurf)](https://github.com/InteractiveComputerGraphics/splashsurf/blob/main/LICENSE)
[![Dependency status](https://deps.rs/repo/github/InteractiveComputerGraphics/splashsurf/status.svg)](https://deps.rs/repo/github/InteractiveComputerGraphics/splashsurf)
[![Rust library & CLI](https://github.com/InteractiveComputerGraphics/splashsurf/actions/workflows/build.yml/badge.svg)](https://github.com/InteractiveComputerGraphics/splashsurf/actions/workflows/build.yml)
[![Python bindings](https://github.com/InteractiveComputerGraphics/splashsurf/actions/workflows/pysplashsurf_CI.yml/badge.svg)](https://github.com/InteractiveComputerGraphics/splashsurf/actions/workflows/pysplashsurf_CI.yml)

Surface reconstruction library and CLI for particle data from SPH simulations, written in Rust.

This repository contains of the following components:
 - 🛠️ `splashsurf`: Binary crate with a CLI (command line interface) to quickly run surface reconstructions of SPH particle data files from the terminal. Install with `cargo install splashsurf`.
 - 🧰 `splashsurf_lib`: Rust library that implements the reconstruction method used by the CLI. Allows integrating the reconstruction procedure directly into other Rust applications. Furthermore, it resembles a framework providing access to individual building blocks to create your own surface reconstruction pipeline.
 - 🐍 `pysplashsurf`: Bindings to the CLI and library for Python. Install with `pip install splashsurf` and see the [`README`](pysplashsurf/README.md) for more details.
 - 🎬 `splashsurf_studio`: Blender add-on built on top of the Python bindings for on-the-fly surface reconstruction. Available from the [official Blender extension repository](https://extensions.blender.org/add-ons/splashsurf-studio/).

This page provides an overview of the CLI's features and high-level notes on implementation of the reconstruction method.

<p align="center">
<img src="example_particles.png" alt="Image of the original particle data" width="32%"> <img src="example_coarse.png" alt="Image of a coarse reconstructed surface mesh" width="32%"> <img src="example_fine.png" alt="Image of a fine reconstructed surface mesh" width="32%">
</p>

`splashsurf` is a tool designed to reconstruct surface meshes from SPH particle data. 
The first image illustrates the visualization of a set of particles from an SPH fluid simulation made using [SPlisHSPlasH](https://github.com/InteractiveComputerGraphics/SPlisHSPlasH).
The particle radius is `0.025`.
To ensure that the rendering of a fluid does not resemble a ball pit, a surface mesh must be reconstructed from this particle data.
The second image displays a reconstructed surface mesh of the fluid produced by `splashsurf`, utilizing a "smoothing length" of `2.2` times the particle radius and a cell size of `1.1` times the particle radius.
The third image showcases a finer reconstruction with a cell size of `0.45` times the particle radius.
These surface meshes can then be imported into 3D rendering software such as [Blender](https://www.blender.org/) to create stunning water animations.
The result may resemble the following:

<p align="center">
<img src="https://raw.githubusercontent.com/w1th0utnam3/w1th0utnam3.github.io/master/splashsurf.gif" alt="Rendered water animation" width="96%">
</p>

---

**Contents**
- [The `splashsurf` CLI](#the-splashsurf-cli)
  - [Introduction](#introduction)
  - [Domain decomposition](#domain-decomposition)
    - [Subdomain grid-based decomposition](#subdomain-grid-based-decomposition)
  - [Notes](#notes)
  - [Installation](#installation)
  - [Usage](#usage)
    - [Recommended settings](#recommended-settings)
    - [Weighted surface smoothing](#weighted-surface-smoothing)
    - [Benchmark example](#benchmark-example)
    - [Sequences of files](#sequences-of-files)
  - [Input file formats](#input-file-formats)
    - [VTK](#vtk)
    - [VTU](#vtu)
    - [BGEO](#bgeo)
    - [PLY](#ply)
    - [XYZ](#xyz)
    - [JSON](#json)
  - [Output file formats](#output-file-formats)
  - [All command line options](#all-command-line-options)
    - [The `reconstruct` command](#the-reconstruct-command)
    - [The `convert` subcommand](#the-convert-subcommand)
  - [Citation](#citation)
  - [Acknowledgements](#acknowledgements)
- [License](#license)


# The `splashsurf` CLI

The following sections mainly focus on the CLI of `splashsurf`. For more information on the library, see the [corresponding readme](https://github.com/InteractiveComputerGraphics/splashsurf/blob/main/splashsurf_lib) in the `splashsurf_lib` subfolder or the [`splashsurf_lib` crate](https://crates.io/crates/splashsurf_lib) on crates.io.

## Introduction

The `splashsurf` CLI provides a "fast" marching cubes based surface reconstruction for particle data from SPH fluid simulations (e.g., performed with [SPlisHSPlasH](https://github.com/InteractiveComputerGraphics/SPlisHSPlasH)).
The output of this tool is a (closed) triangle mesh of the fluid's surface.
At the moment, it supports computing normals on the surface using SPH gradients and interpolating scalar and vector attributes defined on the particles to the surface.
To get rid of the typical bumps from SPH simulations, it supports a weighted Laplacian smoothing approach [detailed below](#weighted-surface-smoothing).
As input, it supports reading particle positions from `.vtk`/`.vtu`, `.bgeo`, `.ply`, `.json` and binary `.xyz` (i.e., files containing a binary dump of a particle position array) files.
Required parameters to perform a reconstruction are the kernel radius (its compact support) and particle radius (to compute the volume of particles) used for the original SPH simulation as well as the marching cubes resolution (a default iso-surface threshold is pre-configured).

## Domain decomposition

A naive dense marching cubes reconstruction allocating a full 3D array over the entire fluid domain quickly becomes infeasible for larger simulations.
Instead, one could use a global hashmap where only cubes that contain non-zero fluid density values are allocated.
This approach is used in `splashsurf` if domain decomposition is disabled completely.
However, a global hashmap does not lead to good cache locality and is not well suited for parallelization (even specialized parallel map implementations like [`dashmap`](https://github.com/xacrimon/dashmap) have their performance limitations).
To improve on this situation `splashsurf` utilizes a domain decomposition approach.

### Subdomain grid-based decomposition

Since version 0.10.0, `splashsurf` implements a domain decomposition approach called the "subdomain grid" approach, toggled with the `--subdomain-grid=on` flag (default since version 0.11.0).
Here, the goal is to divide the fluid domain into subdomains with a fixed number of marching cubes cells, by default `64x64x64` cubes.
For each subdomain, a dense 3D array is allocated for the marching cubes cells.
Of course, only subdomains that contain any fluid particles are actually allocated.
For subdomains that contain only a tiny number of fluid particles (less than 5% of the largest subdomain), a hashmap is used instead to not waste too much storage.
As most domains are dense, however, the marching cubes triangulation per subdomain is very fast as it can make full use of cache locality.
The triangulation per subdomain can be performed in parallel.
To stitch the resulting meshes together, we ensure that we perform floating point operations in the same order at the subdomain boundaries, thus guaranteeing identical values (this is possible without additional synchronization).
If the field values on the subdomain boundaries are identical from both sides, the marching cubes triangulations will be topologically compatible and can be merged in a post-processing step that can also run in parallel.
Overall, this approach should almost always be faster than the octree-based approach used before version 0.10.0.

## Notes

For small numbers of fluid particles (i.e., in the low thousands or less) the domain decomposition may have worse performance due to the task-based parallelism and the additional overhead of domain decomposition and stitching.
In this case, you can try to disable the domain decomposition. The reconstruction will then use a global approach parallelized using thread-local hashmaps.
For larger quantities of particles, the decomposition approach is always expected to be faster.

With the subdomain-grid approach (the default), the output including all post-processing is deterministic, i.e. it is identical for repeated runs and does not depend on the number of threads. Due to the use of hash maps and multi-threading (if enabled), the output of the global approach (`--subdomain-grid=off`) is not deterministic. Note that the global approach is also used automatically if the domain is not larger than about one subdomain (at most 20% larger than `--subdomain-cubes` along every axis). To always use the subdomain-grid approach, e.g. for deterministic output of small inputs, pass `--subdomain-grid-auto-disable=off`.

As shown below, the tool can handle the output of large simulations.
However, it was not tested with a wide range of parameters and may not be totally robust against corner-cases or extreme parameters.
If you experience problems, please report them together with your input data.

## Installation

The command-line tool can be built from this repository but is also available on crates.io.
If you have a [Rust toolchain installed](https://www.rust-lang.org/tools/install) you can install `splashsurf` with the command
```bash
cargo install splashsurf
```
Alternatively you can install the Python bindings using pip:
```
pip install pysplashsurf
```
Please see the [`README`](pysplashsurf/README.md) of the Python bindings for more details.

### Optimizing for your CPU

Binaries installed with `cargo install` or `pip` are built for a portable baseline of the target architecture.
The most performance critical parts of the reconstruction (SPH kernel and level-set evaluation) still use AVX2+FMA (x86-64) or NEON (aarch64) instructions if the CPU supports them, because the matching code path is selected at runtime.
If you want the compiler to optimize the remaining code for the CPU of your machine as well, you can opt in with `target-cpu=native`, e.g.:
```bash
RUSTFLAGS="-C target-cpu=native" cargo install splashsurf
```
or, for the Python bindings, by building from source:
```bash
RUSTFLAGS="-C target-cpu=native" pip install --no-binary pysplashsurf pysplashsurf
```
The same works when building from a clone of this repository, e.g. `RUSTFLAGS="-C target-cpu=native" cargo build --release`.
The gains are typically small (a few percent at most).
Note that binaries built this way may crash with an "Illegal instruction" error on CPUs other than the one used for the build, so they should not be distributed.

## Usage

### Recommended settings
"Good" settings for the surface reconstruction depend on the original simulation and can be influenced by different conventions of different simulators.
The following parameters appear to work well with simulations performed with [SPlisHSPlasH](https://github.com/InteractiveComputerGraphics/SPlisHSPlasH).
A typical set of parameters for the reconstruction is:
 - `particle-radius`: the actual radius of the fluid particles in the simulation
 - `smoothing-length`: the smoothing length used for the SPH kernel, usually set to `2.0` times the particle radius (this will use a cubic kernel with a compact support radius of `4.0` times the particle radius)
 - `surface-threshold`: typically a value between `0.6` and `0.7` works well
 - `cube-size`: usually should not be chosen larger than `1.0` to avoid artifacts (e.g., single particles reconstructed a rhomboids), start with a value in the range of `0.75` to `0.5` and decrease/increase it if the result is too coarse or the reconstruction takes too long.

Without further post-processing, these parameters usually lead to quite "bumpy" surfaces.
To obtain smoother surfaces, the parameters can be adjusted as follows:
 - `particle-radius`: can be chosen a bit larger than the particle radius of the actual simulation. A radius around 1.4 to 1.6 times larger than the original SPH particle radius seems appropriate.
 - `smoothing-length`: can be set around `1.2`. Larger values smooth out the surface more but also artificially increase the fluid volume.
 - `surface-threshold`: a good value depends on the selected `particle-radius` and `smoothing-length` and can be used to counteract a fluid volume increase e.g., due to a larger particle radius. In combination with the other recommended values a threshold of `0.6` seemed to work well.

However, a much more effective way is to perform surface smoothing as described below.

### Weighted surface smoothing
The CLI implements the paper ["Weighted Laplacian Smoothing for Surface Reconstruction of Particle-based Fluids" (Löschner, Böttcher, Jeske, Bender; 2023)](https://animation.rwth-aachen.de/publication/0583/) which proposes a fast smoothing approach to avoid typical bumpy surfaces while preventing loss of volume that typically occurs with simple smoothing methods.
The following images show a rendering of a typical surface reconstruction (on the right) with visible bumps due to the particles compared to the same surface reconstruction with weighted smoothing applied (on the left):

<p align="center">
<img src="example_unsmoothed.jpg" alt="Image of the original surface reconstruction without smoothing (bumpy & rough)" width="48%"> <img src="example_smoothed.jpg" alt="Image of the surface reconstruction with weighted smoothing applied (nice & smooth)" width="48%">
</p>

You can see this rendering in motion in [this video](https://youtu.be/2bYvaUXlBQs).
To apply this smoothing, we recommend the following settings:
 - `--mesh-smoothing-weights=on`: This enables the use of special weights during the smoothing process which preserve fluid details. For more information, we refer to the [paper](https://animation.rwth-aachen.de/publication/0583/).
 - `--mesh-smoothing-iters=25`: This enables smoothing of the output mesh. The individual iterations are relatively fast, and 25 iterations appeared to strike a good balance between an initially bumpy surface and potential over-smoothing.
 - `--mesh-cleanup=on`/`--decimate-barnacles=on`: One of the options should be used when applying smoothing, otherwise artifacts can appear on the surface (for more details see the paper). The `mesh-cleanup` flag enables a general purpose marching cubes mesh cleanup procedure that removes small sliver triangles everywhere on the mesh. The `decimate-barnacles` enables a more targeted decimation that only removes specific triangle configurations that are problematic for the smoothing. The former approach results in a "nicer" mesh overall but can be slower than the latter.
 - `--normals-smoothing-iters=10`: If normals are being exported (with `--normals=on`), this results in an even smoother appearance during rendering.

For the reconstruction parameters in conjunction with the weighted smoothing, we recommend parameters close to the simulation parameters.
That means selecting the same particle radius as in the simulation, a corresponding smoothing length (e.g., for SPlisHSPlasH a value of `2.0`), a surface-threshold between `0.6` and `0.7` and a cube size usually between `0.5` and `1.0`.

A full invocation of the tool might look like this:
```
splashsurf reconstruct particles.vtk -r=0.025 -l=2.0 -c=0.5 -t=0.6 --mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10
```

### Benchmark example
For example:
```
splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6
```
With these parameters, a scene with 13353401 particles is reconstructed in less than 1.3 seconds on an Apple M5 Pro (18 cores). The output is a mesh with 24555344 triangles.
```
[13:32:14.809][INFO] target/release/splashsurf v0.14.2 (splashsurf)
[13:32:14.809][INFO] Called with command line: target/release/splashsurf reconstruct canyon_13353401_particles.xyz -r=0.011 -c=0.75 -l=2.0 -t=0.6 --output-dir=out
[13:32:14.809][INFO] Using single precision (f32) for surface reconstruction.
[13:32:14.809][INFO] Reading particle dataset from "canyon_13353401_particles.xyz"...
[13:32:14.819][INFO] Successfully read dataset with 13353401 particle positions.
[13:32:14.819][INFO] Vectorization enabled with support detected for NEON instructions.
[13:32:14.820][INFO] Bounding box of particles with margin for levelset evaluation: [-25.006098, -5.014629, -40.06346] to [24.499493, 18.30621, 39.775795]
[13:32:14.820][INFO] Using subdomain grid: max domain extent (9691) > cubes per subdomain + 20% (76).
[13:32:14.820][INFO] The ghost margin volume per subdomain is 81.03% of the subdomain volume
[13:32:14.820][INFO] The ghost margin per subdomain is 6.06 MC cells or 0.09 subdomains wide
[13:32:14.820][INFO] Number of subdomains: 642960 (94x45x152)
[13:32:14.820][INFO] Number of MC cells per subdomain: 262144 (64x64x64)
[13:32:14.820][INFO] Number of MC cells globally: 168548106240 (6016x2880x9728)
[13:32:14.820][INFO] Starting classification of particles into subdomains.
[13:32:14.856][INFO] Starting computation of global density vector.
[13:32:15.013][INFO] Largest subdomain has 29220 particles.
[13:32:15.013][INFO] Subdomains with 1461 or less particles will be considered sparse.
[13:32:15.013][INFO] Starting reconstruction (level-set evaluation and local triangulation).
[13:32:15.808][INFO] Starting stitching of subdomain meshes to global mesh.
[13:32:15.872][INFO] Global mesh has 12281070 vertices and 24555344 triangles.
[13:32:15.872][INFO] Writing mesh with 12281070 vertices and 24555344 cells to "out/canyon_13353401_particles_surface.vtk"...
[13:32:16.073][INFO] Successfully wrote mesh to file.
[13:32:16.073][INFO] Successfully finished processing all inputs.
[13:32:16.073][INFO] Timings:
[13:32:16.073][INFO] reconstruct subcommand: 100.00%, 1264.33ms avg, 1 call (total: 1.264s)
[13:32:16.073][INFO]   surface reconstruction: 100.00%, 1264.30ms avg, 1 call (total: 1.264s)
[13:32:16.073][INFO]     loading particle positions: 0.80%, 10.16ms avg, 1 call (total: 0.010s)
[13:32:16.073][INFO]     compute minimum enclosing aabb: 0.10%, 1.26ms avg, 1 call (total: 0.001s)
[13:32:16.073][INFO]     surface reconstruction subdomain-grid: 83.19%, 1051.78ms avg, 1 call (total: 1.052s)
[13:32:16.073][INFO]       decomposition: 3.39%, 35.70ms avg, 1 call (total: 0.036s)
[13:32:16.073][INFO]         classifying particles: 46.18%, 16.49ms avg, 1 call (total: 0.016s)
[13:32:16.073][INFO]         initializing flat subdomain data and index mapping: 2.40%, 0.86ms avg, 1 call (total: 0.001s)
[13:32:16.073][INFO]         copying particles to subdomains: 51.36%, 18.33ms avg, 1 call (total: 0.018s)
[13:32:16.073][INFO]       compute_global_density_vector: 14.93%, 157.00ms avg, 1 call (total: 0.157s)
[13:32:16.073][INFO]         subdomain density computation: ≈100.00%, 0.72ms avg, 3886 calls (total: 2.800s)
[13:32:16.073][INFO]           collect subdomain data: 1.41%, 0.01ms avg, 3886 calls (total: 0.039s)
[13:32:16.073][INFO]           initialize particle filter: 0.94%, 0.01ms avg, 3886 calls (total: 0.026s)
[13:32:16.073][INFO]           neighborhood_search_dense_grid_flat_filtered: 79.79%, 0.57ms avg, 3886 calls (total: 2.234s)
[13:32:16.073][INFO]             sort particles into dense cell grid: 5.96%, 0.03ms avg, 3886 calls (total: 0.133s)
[13:32:16.073][INFO]             collect particle neighbors: 93.71%, 0.54ms avg, 3886 calls (total: 2.093s)
[13:32:16.073][INFO]           sequential_compute_particle_densities_filtered: 14.59%, 0.11ms avg, 3886 calls (total: 0.408s)
[13:32:16.073][INFO]           update global density values: 3.12%, 0.02ms avg, 3886 calls (total: 0.087s)
[13:32:16.073][INFO]       reconstruction: 75.53%, 794.45ms avg, 1 call (total: 0.794s)
[13:32:16.073][INFO]         subdomain reconstruction (sparse): ≈6.61%, 0.44ms avg, 2126 calls (total: 0.936s)
[13:32:16.073][INFO]           density grid loop (sparse): 75.44%, 0.33ms avg, 2126 calls (total: 0.706s)
[13:32:16.073][INFO]           mc triangulation loop: 21.96%, 0.10ms avg, 2126 calls (total: 0.205s)
[13:32:16.073][INFO]         subdomain reconstruction (dense): ≈93.39%, 7.51ms avg, 1760 calls (total: 13.220s)
[13:32:16.073][INFO]           density grid loop (neon): 87.15%, 6.55ms avg, 1760 calls (total: 11.521s)
[13:32:16.073][INFO]           mc triangulation loop: 12.37%, 0.93ms avg, 1760 calls (total: 1.635s)
[13:32:16.073][INFO]       stitching: 6.02%, 63.29ms avg, 1 call (total: 0.063s)
[13:32:16.073][INFO]         surface patch offset scan: 0.04%, 0.03ms avg, 1 call (total: 0.000s)
[13:32:16.073][INFO]         copy interior verts/tris: 45.54%, 28.83ms avg, 1 call (total: 0.029s)
[13:32:16.073][INFO]         deduplicate exterior verts: 42.60%, 26.96ms avg, 1 call (total: 0.027s)
[13:32:16.073][INFO]         copy exterior tris: 11.36%, 7.19ms avg, 1 call (total: 0.007s)
[13:32:16.073][INFO]     postprocessing: 0.00%, 0.00ms avg, 1 call (total: 0.000s)
[13:32:16.073][INFO]     write surface mesh to file: 15.90%, 201.02ms avg, 1 call (total: 0.201s)
[13:32:16.073][INFO]       write_vtk: 99.98%, 200.98ms avg, 1 call (total: 0.201s)
[13:32:16.073][INFO]         convert to vtk data set: 15.13%, 30.41ms avg, 1 call (total: 0.030s)
[13:32:16.073][INFO]         encode vtk file: 57.37%, 115.30ms avg, 1 call (total: 0.115s)
[13:32:16.073][INFO]         write file: 27.49%, 55.25ms avg, 1 call (total: 0.055s)
[13:32:16.073][INFO] Finished at 2026-12-06T13:32:16.073920+01:00.
```
With the recommended post-processing settings from the [weighted surface smoothing](#weighted-surface-smoothing) section (`--mesh-smoothing-weights=on --mesh-smoothing-iters=15 --normals=on --normals-smoothing-iters=10`), the full pipeline for this scene takes about 1.8 seconds on the same machine (see [BENCHMARKS.md](BENCHMARKS.md) for the full timing log and its history over different versions).

### Sequences of files

You can either process a single file or let the tool automatically process a sequence of files.
A sequence of files is indicated by specifying a filename with a `{}` placeholder pattern in the name.
The tool will treat the placeholder as a `(\d+)` regex, i.e., a group matching to at least one digit.
This allows for any zero padding as well as non-zero padded incrementing indices.
All files in the input path matching this pattern will then be processed in natural sort order (i.e., silently skipping missing files in the sequence).
Note that the tool collects all existing filenames as soon as the command is invoked and does not update the list while running.
The first and last file of a sequences that should be processed can be specified with the `-s`/`--start-index` and/or `-e`/`--end-index` arguments.

By specifying the flag `--mt-files=on`, several files can be processed in parallel.
If this is enabled, you should also set `--mt-particles=off` as enabling both will probably degrade performance.
The combination of `--mt-files=on` and `--mt-particles=off` can be faster if many files with only few particles have to be processed.

The number of threads can be influenced using the `--num-threads`/`-n` argument or the `RAYON_NUM_THREADS` environment variable

**NOTE:** Currently, some functions do not have a sequential implementation and always parallelize over the particles or the mesh/domain.
This includes:
 - the new "subdomain-grid" domain decomposition approach, as an alternative to the previous octree-based approach
 - some post-processing functionality (interpolation of smoothing weights, interpolation of normals and other fluid attributes)

Using the `--mt-particles=off` argument does not affect these parts of the surface reconstruction.
For now, it is therefore recommended to not parallelize over multiple files if this functionality is used.

## Input file formats

### VTK

Legacy VTK files with the "`.vtk`" extension are loaded using [`vtkio`](https://crates.io/crates/vtkio). 
The VTK file is loaded as a big endian binary file and has to contain an "Unstructured Grid" with either `f32` or `f64` vertex coordinates. 
Any other data or attributes are ignored except for those attributes that were specified with the ` --interpolate-attributes` command line argument. 
Currently supported attribute data types are scalar integers, floats, and three-component float vectors.
Only the first "Unstructured Grid" is loaded, other entities are ignored.

Not that currently only the "pure" v4.2 legacy format is supported as documented on [here](https://kitware.github.io/vtk-examples/site/VTKFileFormats/#simple-legacy-formats).
This corresponds to the `--output-format vtk42` flag of the [`meshio convert`](https://github.com/nschloe/meshio) tool.

### VTU

VTK XML files with the "`.vtu`" extension are loaded using [`vtkio`](https://crates.io/crates/vtkio).
Currently only VTU files using ASCII or encoded binary are supported.
Files using "raw" binary sections (i.e., a `<AppendedData encoding="raw">...</AppendedData>` block) are not supported by `vtkio` at the moment.

### BGEO

Files with the "`.bgeo`" extension are loaded using a custom parser. 
Note, that only the "old" `BGEOV` format is supported (which is the format supported by "Partio"). 
Both uncompressed and (gzip) compressed files are supported. 
Only points and their implicit position vector attributes are loaded from the file. 
All other entities (e.g., vertices) and other attributes are ignored/discarded. 
Notably, the parser supports BGEO files written by [SPlisHSPlasH](https://github.com/InteractiveComputerGraphics/SPlisHSPlasH) ("Partio export"). 

### PLY

Files with the "`.ply`" extension are loaded using [`ply-rs`](https://crates.io/crates/ply-rs). 
The PLY file has to contain an element called "`vertex`" with the properties `x`, `y` and `z` of type `f32`/["`Property::Float`"](https://docs.rs/ply-rs/0.1.3/ply_rs/ply/enum.Property.html#variant.Float). 
Any other properties or elements are ignored.

### XYZ

Files with the "`.xyz`" extension are interpreted as raw bytes of `f32` values in native endianness of the system. 
Three consecutive `f32`s represent a (x,y,z) coordinate triplet of a fluid particle.

### JSON

Files with the "`.json`" extension are interpreted as serializations of a `Vec<[f32; 3]>` where each three component array represents a particle position. 
This corresponds to a JSON file with a structure like this, for example:
```json
[
    [1.0, 2.0, 3.0],
    [1.0, 2.0, 3.0]
]
```

## Output file formats

Currently, only VTK and OBJ formats are supported to store the reconstructed surface meshes. 
Both formats support output of normals, but only VTK supports additional fields such as interpolated scalar or vector fields. 
The file format is inferred from the extension of output filename.

## All command line options

### The `reconstruct` command
```
splashsurf-reconstruct (v0.14.0) - Reconstruct a surface from particle data

Usage: splashsurf reconstruct [OPTIONS] --particle-radius <PARTICLE_RADIUS> --smoothing-length <SMOOTHING_LENGTH> --cube-size <CUBE_SIZE> <INPUT_FILE_OR_SEQUENCE>

Options:
  -q, --quiet    Enable quiet mode (no output except for severe panic messages), overrides verbosity level
  -v...          Print more verbose output, use multiple "v"s for even more verbose output (-v, -vv)
  -h, --help     Print help
  -V, --version  Print version

Input/output:
  -o, --output-file <OUTPUT_FILE>  Filename for writing the reconstructed surface to disk (supported formats: VTK, PLY, OBJ, default: "{original_filename}_surface.vtk")
      --output-dir <OUTPUT_DIR>    Optional base directory for all output files (default: current working directory)
  -s, --start-index <START_INDEX>  Index of the first input file to process when processing a sequence of files (default: lowest index of the sequence)
  -e, --end-index <END_INDEX>      Index of the last input file to process when processing a sequence of files (default: highest index of the sequence)
  <INPUT_FILE_OR_SEQUENCE>         Path to the input file where the particle positions are stored (supported formats: VTK 4.2, VTU, binary f32 XYZ, PLY, BGEO), use "{}" in the filename to indicate a placeholder for a sequence

Numerical reconstruction parameters:
  -r, --particle-radius <PARTICLE_RADIUS>
          The particle radius of the input data
      --rest-density <REST_DENSITY>
          The rest density of the fluid [default: 1000.0]
  -l, --smoothing-length <SMOOTHING_LENGTH>
          The smoothing length radius used for the SPH kernel, the kernel compact support radius will be twice the smoothing length (in multiples of the particle radius)
  -c, --cube-size <CUBE_SIZE>
          The cube edge length used for marching cubes in multiples of the particle radius, corresponds to the cell size of the implicit background grid
  -t, --surface-threshold <SURFACE_THRESHOLD>
          The iso-surface threshold used for the marching cubes algorithm, this is the value of the implicit surface function (here the color field) at which the surface is reconstructed [default: 0.6]
      --particle-aabb-min <X_MIN> <Y_MIN> <Z_MIN>
          Lower corner of the domain where surface reconstruction should be performed (requires domain-max to be specified)
      --particle-aabb-max <X_MIN> <Y_MIN> <Z_MIN>
          Upper corner of the domain where surface reconstruction should be performed (requires domain-min to be specified)

Advanced parameters:
  -d, --double-precision=<off|on>  Enable the use of double precision for all computations [default: off] [possible values: off, on]
      --mt-files=<off|on>          Enable multithreading to process multiple input files in parallel (NOTE: Currently, the subdomain-grid domain decomposition approach and some post-processing functions including interpolation do not have sequential versions and therefore do not work well with this option enabled) [default: off] [possible values: off, on]
      --mt-particles=<off|on>      Enable multithreading for a single input file by processing chunks of particles in parallel [default: on] [possible values: off, on]
  -n, --num-threads <NUM_THREADS>  Set the number of threads for the worker thread pool
      --simd=<off|on>              Enable vectorization of some computations using SIMD instructions (requires CPU with AVX2 or NEON support). Note that vectorization is currently only available in single precision (f32) mode [default: on] [possible values: off, on]

Domain decomposition parameters:
      --subdomain-grid=<off|on>
          Enable automatic spatial decomposition using a regular grid-based approach (for efficient multithreading) if the domain is large enough. The output of this approach (including all post-processing) is deterministic, i.e. identical for repeated runs and any number of threads, while the output of the global approach used otherwise can vary between runs with multiple threads [default: on] [possible values: off, on]
      --subdomain-grid-auto-disable=<off|on>
          Whether to automatically disable the spatial decomposition if the domain is too small (at most 20% larger than the subdomain size along every axis). The global approach used in this case can be faster for small domains, but its output can vary between runs with multiple threads [default: on] [possible values: off, on]
      --subdomain-cubes <SUBDOMAIN_CUBES>
          Each subdomain will be a cube consisting of this number of MC grid cells along each coordinate axis [default: 64]

Interpolation & normals:
      --normals=<off|on>
          Enable computing surface normals at the mesh vertices and write them to the output file [default: off] [possible values: off, on]
      --sph-normals=<off|on>
          Enable computing the normals using SPH interpolation instead of using the area weighted triangle normals [default: off] [possible values: off, on]
      --normals-smoothing-iters <NORMALS_SMOOTHING_ITERS>
          Number of smoothing iterations to apply to normals if normal interpolation is enabled (disabled by default)
      --output-raw-normals=<off|on>
          Enable writing raw normals without smoothing to the output mesh if normal smoothing is enabled [default: off] [possible values: off, on]
  -a, --interpolate_attribute <ATTRIBUTE_NAME>
          Interpolate a point attribute field with the given name from the input file to the reconstructed surface. Currently, this is only supported for BGEO, VTK and VTU input files. Specify the argument multiple times for each attribute that should be interpolated

Mesh decimation and cleanup:
      --mesh-cleanup=<off|on>
          Enable MC specific mesh decimation/simplification which removes bad quality triangles typically generated by MC by snapping (enabled by default if smoothing is enabled) [default: off] [possible values: off, on]
      --mesh-cleanup-snap-dist <MESH_CLEANUP_SNAP_DIST>
          If MC mesh cleanup is enabled, vertex snapping can be limited to this distance relative to the MC edge length (should be in range of [0.0,0.5])
      --decimate-barnacles=<off|on>
          Enable decimation of some typical bad marching cubes triangle configurations (resulting in "barnacles" after Laplacian smoothing) [default: off] [possible values: off, on]
      --keep-verts=<off|on>
          Enable preserving vertices without connectivity during decimation instead of filtering them out (faster and helps with debugging) [default: off] [possible values: off, on]

Mesh smoothing:
      --mesh-smoothing-iters <MESH_SMOOTHING_ITERS>
          Number of smoothing iterations to run on the reconstructed mesh
      --mesh-smoothing-weights=<off|on>
          Enable feature weights for mesh smoothing if mesh smoothing enabled. Preserves isolated particles even under strong smoothing [default: off] [possible values: off, on]
      --mesh-smoothing-weights-normalization <MESH_SMOOTHING_WEIGHTS_NORMALIZATION>
          Override a manual normalization value from weighted number of neighbors to mesh smoothing weights [default: 15.0]
      --output-smoothing-weights=<off|on>
          Enable writing the smoothing weights as a vertex attribute to the output mesh file [default: off] [possible values: off, on]

General postprocessing:
      --generate-quads=<off|on>
          Enable conversion of triangles to quads if they meet quality criteria [default: off] [possible values: off, on]
      --quad-max-edge-diag-ratio <QUAD_MAX_EDGE_DIAG_RATIO>
          Maximum allowed ratio of quad edge lengths to its diagonals to merge two triangles to a quad (inverse is used for minimum) [default: 1.75]
      --quad-max-normal-angle <QUAD_MAX_NORMAL_ANGLE>
          Maximum allowed angle (in degrees) between triangle normals to merge them to a quad [default: 10]
      --quad-max-interior-angle <QUAD_MAX_INTERIOR_ANGLE>
          Maximum allowed vertex interior angle (in degrees) inside a quad to merge two triangles to a quad [default: 135]
      --mesh-aabb-min <X_MIN> <Y_MIN> <Z_MIN>
          Lower corner of the bounding-box for the surface mesh, triangles completely outside are removed (requires mesh-aabb-max to be specified)
      --mesh-aabb-max <X_MIN> <Y_MIN> <Z_MIN>
          Upper corner of the bounding-box for the surface mesh, triangles completely outside are removed (requires mesh-aabb-min to be specified)
      --mesh-aabb-clamp-verts=<off|on>
          Enable clamping of vertices outside the specified mesh AABB to the AABB (only has an effect if mesh-aabb-min/max are specified) [default: off] [possible values: off, on]
      --output-raw-mesh=<off|on>
          Enable writing the raw reconstructed mesh before applying any post-processing steps (like smoothing or decimation) [default: off] [possible values: off, on]

Debug options:
      --check-mesh=<off|on>
          Enable checking the final mesh for holes and non-manifold edges and vertices [default: off] [possible values: off, on]
      --check-mesh-closed=<off|on>
          Enable checking the final mesh for holes [default: off] [possible values: off, on]
      --check-mesh-manifold=<off|on>
          Enable checking the final mesh for non-manifold edges and vertices [default: off] [possible values: off, on]
      --check-mesh-orientation=<off|on>
          Enable checking the final mesh for inverted triangles (compares angle between vertex normals and adjacent face normals) [default: off] [possible values: off, on]
      --check-mesh-debug=<off|on>
          Enable additional debug output for the check-mesh operations (has no effect if no other check-mesh option is enabled) [default: off] [possible values: off, on]
```

### The `convert` subcommand

Allows conversion between particle file formats and between mesh file formats. For particles `VTK, BGEO, PLY, XYZ, JSON -> VTK` 
is supported. For meshes only `VTK, PLY -> VTK, OBJ` is supported.

```
splashsurf-convert (v0.13.0) - Convert particle or mesh files between different file formats

Usage: splashsurf convert [OPTIONS] -o <OUTPUT_FILE>

Options:
      --particles <INPUT_PARTICLES>
          Path to the input file with particles to read (supported formats: .vtk, .vtu, .bgeo, .ply, .xyz, .json)
  -q, --quiet
          Enable quiet mode (no output except for severe panic messages), overrides verbosity level
      --mesh <INPUT_MESH>
          Path to the input file with a surface to read (supported formats: .vtk, .ply)
  -v...
          Print more verbose output, use multiple "v"s for even more verbose output (-v, -vv)
  -o <OUTPUT_FILE>
          Path to the output file (supported formats for particles: .vtk, .bgeo, .json, for meshes: .obj, .vtk)
      --overwrite
          Whether to overwrite existing files without asking
      --domain-min <X_MIN> <Y_MIN> <Z_MIN>
          Lower corner of the domain of particles to keep (requires domain-max to be specified)
      --domain-max <X_MIN> <Y_MIN> <Z_MIN>
          Lower corner of the domain of particles to keep (requires domain-min to be specified)
  -h, --help
          Print help
  -V, --version
          Print version
```

## Citation 

To cite `splashsurf` you can use this BibTeX entry:

```bibtex
@inproceedings {LBJB23,
  booktitle = {Vision, Modeling, and Visualization},
  title = {{Weighted Laplacian Smoothing for Surface Reconstruction of Particle-based Fluids}},
  author = {Löschner, Fabian and Böttcher, Timna and Rhys Jeske, Stefan and Bender, Jan},
  year = {2023},
  publisher = {The Eurographics Association},
  DOI = {10.2312/vmv.20231245}
}
```

## Acknowledgements

This project contains notable contributions from the following people:
 - [Timna Böttcher](https://animation.rwth-aachen.de/person/80/) ([@timnaboettcher](https://github.com/timnaboettcher)): co-developed the [weighted smoothing approach](https://diglib.eg.org/handle/10.2312/vmv20231245)
 - [Felix Kern](https://github.com/Fek04) ([@Fek04](https://github.com/Fek04)): implemented the Python bindings for `splashsurf`
 - [Fabian Löschner](https://www.floeschner.de/) ([@w1th0utnam3](https://github.com/w1th0utnam3)): implemented most of the surface reconstruction library and CLI with the domain decomposition

# License

For license information of this project, see the [LICENSE](LICENSE) file.
The splashsurf logo is based on two graphics ([1](https://www.svgrepo.com/svg/295647/wave), [2](https://www.svgrepo.com/svg/295652/surfboard-surfboard)) published on SVG Repo under a CC0 ("No Rights Reserved") license. 
The dragon model shown in the images on this page is part of the ["Stanford 3D Scanning Repository"](https://graphics.stanford.edu/data/3Dscanrep/).
