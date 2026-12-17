[![On crates.io](https://img.shields.io/crates/v/splashsurf)](https://crates.io/crates/splashsurf)
[![On PyPI](https://img.shields.io/pypi/v/pysplashsurf)](https://pypi.org/project/pysplashsurf/)
[![Rust docs](https://img.shields.io/docsrs/splashsurf_lib?label=Rust%20docs&logo=rust)](https://docs.rs/splashsurf_lib)
[![Python docs](https://img.shields.io/readthedocs/pysplashsurf/stable?label=Python%20docs&logo=readthedocs&logoColor=white)](https://pysplashsurf.readthedocs.io/)
[![Commits since last release](https://img.shields.io/github/commits-since/InteractiveComputerGraphics/splashsurf/latest)](https://github.com/InteractiveComputerGraphics/splashsurf)
[![License: MIT](https://img.shields.io/crates/l/splashsurf)](https://github.com/InteractiveComputerGraphics/splashsurf/blob/main/LICENSE)
[![Dependency status](https://deps.rs/repo/github/InteractiveComputerGraphics/splashsurf/status.svg)](https://deps.rs/repo/github/InteractiveComputerGraphics/splashsurf)
[![Rust library & CLI](https://github.com/InteractiveComputerGraphics/splashsurf/actions/workflows/build.yml/badge.svg)](https://github.com/InteractiveComputerGraphics/splashsurf/actions/workflows/build.yml)
[![Python bindings](https://github.com/InteractiveComputerGraphics/splashsurf/actions/workflows/pysplashsurf_CI.yml/badge.svg)](https://github.com/InteractiveComputerGraphics/splashsurf/actions/workflows/pysplashsurf_CI.yml)

## News

**2026-12-06**: We released [splashsurf 0.15.0](https://github.com/InteractiveComputerGraphics/splashsurf/releases/tag/v0.15.0) 🚀 with major performance improvements: surface reconstruction with the recommended post-processing is now up to 7x faster and the plain reconstruction is 2–2.5x faster, while using less memory.
In addition, the reconstruction now gives deterministic results for repeated runs and any number of threads.
See the [changelog](https://github.com/InteractiveComputerGraphics/splashsurf/blob/main/CHANGELOG.md) for all details.

**2025-12-17**: We published a Blender add-on ["Splashsurf Studio"](https://extensions.blender.org/add-ons/splashsurf-studio/) for on-the-fly surface reconstruction during rendering using splashsurf in Blender. 
You can find it on the [official extension repository](https://extensions.blender.org/add-ons/splashsurf-studio/).

**2025-06-25**: We published Python bindings for the CLI of splashsurf and most library features 🐍! Pre-built wheels can be installed using PIP: `pip install pysplashsurf`. See the [PyPI entry of pySplashsurf](https://pypi.org/project/pysplashsurf) for more information.

**2023-09-25**: The project now implements the paper ["Weighted Laplacian Smoothing for Surface Reconstruction of Particle-based Fluids" (Löschner, Böttcher, Jeske, Bender; 2023)](https://animation.rwth-aachen.de/publication/0583/). 
It proposes a fast smoothing approach to avoid the typical bumpiness of the surfaces reconstructed from SPH simulations while preventing loss of volume for splashes and droplets that occurs with simple, non-specialized smoothing methods.
The images below show a rendering of a typical surface reconstruction (on the left) with visible bumps due to the SPH particles compared to the same surface reconstruction with weighted smoothing applied (on the right):

<p align="center">
<img src="assets/example_unsmoothed.jpg" alt="Image of the original surface reconstruction without smoothing (bumpy & rough)" width="48%"> <img src="assets/example_smoothed.jpg" alt="Image of the surface reconstruction with weighted smoothing applied (nice & smooth)" width="48%">
</p>

You can see this rendering in motion in [this video](https://youtu.be/2bYvaUXlBQs). For more details see the [paper](https://animation.rwth-aachen.de/publication/0583/) and the [readme](https://github.com/InteractiveComputerGraphics/splashsurf) in the repository.

## About

This project consists of the following components:
 - 🛠️ `splashsurf`: Binary crate with a CLI (command line interface) to quickly run surface reconstructions of SPH particle data files from the terminal. Install with `cargo install splashsurf`.
 - 🧰 `splashsurf_lib`: Rust library that implements the reconstruction method used by the CLI. Allows integrating the reconstruction procedure directly into other Rust applications. Furthermore, it resembles a framework providing access to individual building blocks to create your own surface reconstruction pipeline.
 - 🐍 `pysplashsurf`: Bindings to the CLI and library for Python. Install with `pip install pysplashsurf` and see the [`README`](https://github.com/InteractiveComputerGraphics/splashsurf/blob/main/pysplashsurf/README.md) for more details.
 - 🎬 `splashsurf_studio`: Blender add-on built on top of the Python bindings for on-the-fly surface reconstruction. Available from the [official Blender extension repository](https://extensions.blender.org/add-ons/splashsurf-studio/).

<p align="center">
<img src="assets/example_particles.png" alt="Image of the original particle data" width="32%"> <img src="assets/example_coarse.png" alt="Image of a coarse reconstructed surface mesh" width="32%"> <img src="assets/example_fine.png" alt="Image of a fine reconstructed surface mesh" width="32%">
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
<img src="assets/splashsurf.gif" alt="Rendered water animation" width="96%">
</p>

For more information please refer to the [GitHub repository of splashsurf](https://github.com/InteractiveComputerGraphics/splashsurf).

## Acknowledgements

This project contains notable contributions from the following people:
 - [Timna Böttcher](https://animation.rwth-aachen.de/person/80/) ([@timnaboettcher](https://github.com/timnaboettcher)): co-developed the [weighted smoothing approach](https://diglib.eg.org/handle/10.2312/vmv20231245)
 - [Felix Kern](https://github.com/Fek04) ([@Fek04](https://github.com/Fek04)): implemented the Python bindings for `splashsurf`
 - [Fabian Löschner](https://www.floeschner.de/) ([@w1th0utnam3](https://github.com/w1th0utnam3)): implemented most of the surface reconstruction library and CLI with the domain decomposition
