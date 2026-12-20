# Test scenes of the add-on

Three Blender scenes that exercise the input/output paths of the add-on (transforms, modifiers, materials, attributes, normals, the Sequence Loader, caching, viewport vs. render settings, saving and reopening). Every scene is rendered headless and the state of all surfaces is recorded and checked.

```bash
pytest                       # build the scenes, run them, compare with the references
pytest --reinstall           # after changing the add-on: rebuild and reinstall the extensions first
pytest --update-references   # store the current results (statistics and renders) as the references
pytest -k sequence           # only one scene
```

Run pytest from this folder (or pass the folder) with a Python that has pytest 9+ and numpy, e.g. the conda environment of `pysplashsurf`. Blender itself runs as a subprocess, nothing has to be installed into it.

Requirements: Blender (tested with 5.3 and 4.5 LTS; `--blender=PATH` or `BLENDER`, default: the standard install location) and the [Sequence Loader](https://extensions.blender.org/add-ons/sequence-loader/) extension installed in your Blender (or its folder in `SEQUENCE_LOADER_DIR`).

Blender runs with an isolated user directory (`out/blender_user`, via `BLENDER_USER_RESOURCES`): the add-on is packaged from `../src` and installed there together with a package of your installed Sequence Loader. Your own Blender preferences and extensions are not touched. Everything generated goes to `out/` (ignored by git): the scenes (`out/scenes`), the synthetic particle sequence (`out/data`), the results with the renders (`out/results/<scene>`) and the references (`out/references/<scene>`). A full run takes about 10 s on an M5 Pro (plus about 15 s for installing the extensions on the first run).

## Scenes

| Scene | Content | Tests |
|---|---|---|
| `single_object` | Bunny particles with rotation, non-uniform scale and a Twist modifier, keyframed location and rotation (frames 1–5) and an animated empty as parent; a material that colors the surface by the interpolated `height` attribute | surface follows the transform (Copy Transforms) and the evaluated particle positions, interpolated point attributes, material kept; viewport settings in the viewport, render settings (finer cube size, smooth custom normals, mesh cleanup with a snapping limit) in still and animation renders, viewport settings again after rendering; without the Sequence Loader: on frames 3, 5, 2 and in a render of frame 5 the input has the expected world matrix (parent × keyframes, computed independently) and the surface has it too, with the same local geometry; "Match Transforms" off and on again |
| `sequence` | 8-frame VTK sequence (pool, falling drop, growing jet; the particle count changes every frame) loaded with the Sequence Loader; keyframed location and rotation of the sequence object, keyframed location of its surface; material colored by the interpolated `bseq_speed`; frames 3 and 6 cached with the render settings | the right file and particle count per frame, frames in order and out of order (5, 2, 7, 3, 6, 3), cached frames reuse the cached mesh, animation render with and without "use cache during render", material and attributes on every frame; on every frame the surface has the input's (keyframed) transform and covers the particles in world space; with "Match Transforms" off the surface keeps its own keyframes, switching it on again restores the constraint; a motion blur render (subframes, a cached frame after an uncached one) |
| `multi_object` | Knot (mesh AABB with clamping), Hilbert curve (global approach, SPH normals, smoothing weights output, an INT attribute selected for interpolation), bunny with an Array modifier and an interpolated attribute, a cube with "Generate" off, a cube with an empty particle AABB | every surface is updated in the frame change (also after a failing object), mesh AABB, unsupported attribute types skipped, Copy to Render and CLI string round trips of all reconstruction properties, save and reopen, regeneration of a deleted surface object |

## Tests

Each scene runs once in Blender ([blender/run_scene.py](blender/run_scene.py)), which records the statistics of all surfaces after every step and checks the expected behavior. The tests in [test_scenes.py](test_scenes.py) evaluate these results, per scene:

- `test_checks`: the checks recorded in the scenario, one subtest per check (failed checks show up as `SUBFAILED[<check>]`).
- `test_no_handler_errors`: no exception in a Blender handler (Blender only prints those), of the add-on or of the Sequence Loader. The Blender output of each scene is in `out/results/<scene>/blender.log`.
- `test_matches_reference`: the surface statistics and the outcome of every check are the same as in the references. The comparison ignores the order of vertices and faces (the reconstruction is not bit-deterministic) and uses the vertex/face/edge counts, bounding boxes, centroid, area, volume, normal statistics, attribute ranges and materials.
- `test_images`: every render looks like the reference render, one subtest per image. On failure a `<image>_diff.png` with the changed regions in red is written next to the render.

`out/results/<scene>/results.json` contains everything recorded per step.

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

The references are only comparable on the machine (GPU, Blender version) where they were rendered. After switching to another Blender version, use `--reinstall` and separate references (`--references=DIR`).

Known failures with the add-on version 1.1.0 and Sequence Loader 0.4.0 in Blender 5.3 (the checks are written for the expected behavior):

- `multi_object`: interpolating an attribute of an object with a modifier that changes the number of particles (Array) raises an exception in the frame change handler (the attribute is read from the original mesh, the positions from the evaluated one). The exception also stops the update of all objects registered after it.
- `multi_object`: Copy to Render/Viewport does not copy "Clamp Vertices" of the mesh AABB.
- `sequence`: with motion blur, Blender evaluates subframes (e.g. 3.75, 4.0, 4.25 for frame 4) and the add-on reconstructs the surface at each of them: three to four reconstructions per rendered frame, and the topology changes within the shutter time because a subframe before the frame shows the particles of the previous file.
- `sequence`: the Sequence Loader raises `'Action' object has no attribute 'fcurves'` on every frame change of an object with keyframes (`Action.fcurves` was removed in Blender 5.0). The particles are still loaded, and Blender's animation places the object, so only `test_no_handler_errors` fails.
