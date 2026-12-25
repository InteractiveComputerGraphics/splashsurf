# Test scenes of the add-on

Blender scenes that exercise the input/output paths of the add-on (transforms, modifiers, materials, attributes, normals, the Sequence Loader, caching, viewport vs. render settings, saving and reopening). Every scene is rendered headless and the state of all surfaces is recorded and checked.

```bash
pytest                       # build the scenes, run them, compare with the references
pytest --update-references   # store the current results (statistics and renders) as the references
pytest -k sequence           # only one scene
pytest --wheel=PATH          # run the scenes with this wheel of pySplashsurf (e.g. a local build)
pytest test_packages.py      # only check the packages for the extension page
```

Run pytest from this folder (or pass the folder) with a Python (3.11 or newer) that has pytest 9+, numpy and pillow, e.g. the conda environment of `pysplashsurf`. Blender itself runs as a subprocess, nothing has to be installed into it.

Requirements: Blender (tested with 5.3 and 4.5 LTS; `--blender=PATH` or `BLENDER`, default: the standard install location) and the [Sequence Loader](https://extensions.blender.org/add-ons/sequence-loader/) extension 0.5.0 or newer installed in your Blender (or its folder in `SEQUENCE_LOADER_DIR`). With older versions `test_no_handler_errors` fails for `sequence`, as they raise an exception on every frame change of an object with keyframes in Blender 5.

Blender runs with an isolated user directory (`out/blender_user`, via `BLENDER_USER_RESOURCES`): the add-on is packaged from `../src` and installed there together with a package of your installed Sequence Loader. Missing wheels of `pySplashsurf` are downloaded from PyPI first (with [download_wheels.py](../download_wheels.py), requires Python 3.11+); to test a local build use `--wheel=PATH`, also if its version differs from the manifest. The extensions are installed again if the add-on, the wheels, the Sequence Loader or the version of Blender changed. Your own Blender preferences and extensions are not touched. Everything generated goes to `out/` (ignored by git): the scenes (`out/scenes`), the synthetic particle sequence (`out/data`), the results with the renders (`out/results/<scene>`) and the references (`out/references/<scene>`). A full run takes about 10 s on an M5 Pro (plus about 15 s for installing the extensions on the first run).

## Scenes

The scenes are created by [blender/build_scenes.py](blender/build_scenes.py), the checks are in [blender/run_scene.py](blender/run_scene.py) and [blender/scenario_updates.py](blender/scenario_updates.py).

### `single_object`

Bunny particles with rotation, non-uniform scale, a Twist modifier, keyframes and an animated parent, colored by an interpolated attribute. Does not use the Sequence Loader. Checks:

- the surface follows the evaluated particles and the (independently computed) transform of the input, in any order of frames and in renders
- interpolated point attributes, and the material is kept
- viewport settings in the viewport and render settings (finer cube size, custom normals, mesh cleanup) in still and animation renders
- "Match Transforms" off and on again, and an own offset of the surface

### `sequence`

8-frame VTK sequence with a pool, a falling drop and a growing jet, loaded with the Sequence Loader; the number of particles changes every frame. The input and its surface have keyframes, frames 3 and 6 are cached with the render settings. Checks:

- the right file for every frame, in order and out of order, with the right transform, material and attributes
- cached frames show the cached mesh, also in renders (or not, with "Use Cache During Render" off), and a frame whose reconstruction fails is not cached
- "Match Transforms" off: the surface only has its own keyframes
- renders with motion blur show the surface of the frame, which is not rebuilt at subframes
- motion blur of the fluid in Cycles: the measured streak of the drop matches its motion for cached and uncached frames, with the frame rate of the scene and of the simulation

### `multi_object`

Several objects with different settings: a knot (mesh AABB with clamping), a Hilbert curve (global approach, SPH normals, smoothing weights output, an INT attribute), a bunny with an Array modifier, a cube with "Generate" off and a cube with an empty particle AABB. More inputs are added by the scenario. Checks:

- every object is updated, also if the update of another one raises an exception
- Copy to Render and the CLI string keep all properties
- "Match Transforms" per object, also with a constraint of an older version
- the list of objects follows the active object, and the panel explains why an object cannot be added
- points as input (from Geometry Nodes and as a point cloud object), and the attribute list follows the input
- color attributes, also in a render with a "Color Attribute" node
- renders of an input that is moved by Geometry Nodes show the surface of the rendered frame, also if the input is hidden; inputs that are disabled in viewports give a clear error
- saving and reopening the file, and a deleted surface object is created again

### `updates`

Two small animated boxes of particles. Checks when and how often surfaces are updated:

- every setting updates the surface of its object if it is used for the current frame
- one reconstruction per frame in renders with motion blur, and one for operators that change many settings
- no additional meshes when changing between cached and uncached frames or regenerating the cache
- right surfaces after undo and after opening a file that was saved on a cached frame
- rendering a scene that is not the one in the window
- the entry of a deleted input can be removed
- the list of frames to add to the cache, the attributes of CLI strings, and "Match Transforms" of files from version 1.1.0

## Tests

Each scene runs once in Blender, which records the statistics of all surfaces after every step and checks the expected behavior. The tests fail if Blender crashes or takes longer than 10 minutes. The tests in [test_scenes.py](test_scenes.py) evaluate these results, per scene:

- `test_checks`: the checks recorded in the scenario, one subtest per check (failed checks show up as `SUBFAILED[<check>]`).
- `test_no_handler_errors`: no exception in a Blender handler (Blender only prints those), of the add-on or of the Sequence Loader. The Blender output of each scene is in `out/results/<scene>/blender.log`.
- `test_matches_reference`: the surface statistics and the outcome of every check are the same as in the references. The comparison ignores the order of vertices and faces (the reconstruction is not bit-deterministic) and uses the vertex/face/edge counts, bounding boxes, centroid, area, volume, normal statistics, attribute ranges and materials.
- `test_images`: every render looks like the reference render, one subtest per image. On failure a `<image>_diff.png` with the changed regions in red is written next to the render.

`out/results/<scene>/results.json` contains everything recorded per step.

[test_packages.py](test_packages.py) builds the packages for the extension page (`out/release_packages`) and checks that there is one per platform, which contains only the scripts, the manifest and the matching wheel.

Without Blender at the default location all tests are skipped, but they fail if Blender is not found at the path in `--blender` or `BLENDER`.

### Image comparison

The renders use hard shadows, so Eevee produces no visible sampling noise, and repeated runs on the same machine give identical images. Both images are averaged over blocks of 4×4 pixels and an image fails if more than 0.2% of the blocks change by more than 0.03 in a color channel (constants in [harness.py](harness.py)). Measured on the bunny render (render settings) with deliberate changes, as the fraction of changed blocks:

| Change | Changed blocks | Result |
|---|---|---|
| repeated run, 32 instead of 16 samples, normals with noise of 1e-3 or 1e-2, shifted by 1 mm, one smoothing iteration (mesh or normals) less | 0% | pass |
| normals with noise of 0.05 | 0.14% | pass |
| cube size 0.8 instead of 0.75 | 0.63% | fail |
| shifted by 5 mm | 0.77% | fail |
| flat shading (custom normals missing) | 1.9% | fail |
| interpolated attribute scaled by 0.9 | 2.7% | fail |
| material or interpolated attribute missing | 9% | fail |

The references are only comparable for the same Blender version, and possibly only on the same GPU (the renders of an M5 Pro and of the software renderer on Linux have no changed blocks, other GPUs were not tested). Use separate references for another Blender version (`--references=DIR`).

## CI

- The workflow [Blender add-on](../../.github/workflows/blender_addon.yml) runs all tests on Linux with the oldest supported and the latest version of Blender if the add-on or the data changed. It provides the renders and logs and the packages for the extension page as artifacts.
- The job "Test scenes of the Blender add-on" of the workflow [Python bindings](../../.github/workflows/pysplashsurf_CI.yml) runs the scenes with the wheel of the current commit instead of the released one, to find changes of the bindings that break the add-on. It is not required, as the add-on cannot always support both after a breaking change.

The runners have no GPU, so Eevee uses a software renderer. The references are not part of the repository, so `test_matches_reference` and `test_images` are skipped. The versions of Blender and of the Sequence Loader are set with their checksums in the workflows and in the [setup action](../../.github/actions/setup-blender-tests/action.yml).
