# Splashsurf Studio
Splashsurf Studio is a Blender add-on for on-the-fly surface reconstruction of fluid simulation data. It leverages the `pySplashsurf` Python library, which is based on the [`splashsurf`](https://splashsurf.physics-simulation.org/) tool and library.

The add-on interface can be found in the sidebar of the 3D Viewport (accessible via the `N` key) while in Object Mode.

Splashsurf Studio interprets the vertices of a mesh object (or the points of a point cloud) as particles and reconstructs a surface from them using `pySplashsurf`.
A common workflow involves loading particle data from SPH (Smoothed Particle Hydrodynamics) simulations using the [Sequence Loader add-on](https://extensions.blender.org/add-ons/sequence-loader/).
As the Sequence Loader updates the input file on each frame change, Splashsurf Studio automatically refreshes the surface reconstruction to reflect the new data.

## Input

- **Mesh and point cloud objects:** every vertex of the mesh and every point is one particle; edges and faces are ignored. The number of particles of the selected object is shown below the list in the "Select Input" panel. If the object has both mesh vertices and points (e.g. from Geometry Nodes), "From" selects whether both, only the mesh vertices or only the points are used.
- **After modifiers:** the particles are read from the evaluated geometry, i.e. after all modifiers of the object (e.g. an Array modifier or Geometry Nodes).
- **Local coordinates:** the positions are used in the local coordinates of the object, so the particle radius and the bounding boxes are in the units of the object (not scaled by the object's transform). Set the "Particle Radius" to the radius that was used in the simulation; the smoothing length and the cube size are multiples of it. With "Match Transforms" (default) the surface gets the transform of the input object, see [Notes](#notes).
- **Attributes:** point attributes of type float, vector or color can be interpolated onto the surface ("Attributes to Interpolate" in the viewport and render settings), e.g. velocities loaded by the Sequence Loader (which prefixes them with `bseq_`). With both mesh vertices and points, an attribute has to exist on both. The list follows the input: it is updated on frame changes while the reconstruction is active (or with "Refresh Attributes"). A selected attribute stays in the list while it is missing, e.g. in some frames of a sequence. Colors (also byte colors) are interpolated in linear color space and written as float colors with the same name, which materials can read with a "Color Attribute" node.

### Note on Geometry Nodes and particle systems

Geometry Nodes on the input object are evaluated like other modifiers: their mesh vertices and points (e.g. from "Distribute Points on Faces" or "Mesh to Points") are used as particles.
Instances are not used: convert them with "Instances to Points" (or "Realize Instances" for instanced meshes).
Particle systems are not used either: the vertices of the emitter mesh are the particles, not the particles of the system.
The reconstructed surface itself can be used as an input for Geometry Nodes.

If you want to render the particles and the surface in the same scene, use a separate object for the particle rendering (e.g. with a placeholder mesh and Geometry Nodes that refer to the input object with an "Object Info" node), so that the Geometry Nodes for rendering do not change the input of the reconstruction.

## Basic Workflow
Assuming you have already imported your particle data (e.g., using the [Sequence Loader add-on](https://extensions.blender.org/add-ons/sequence-loader/)), you can set up the surface reconstruction as follows:

1. Select your particle data in the Outliner.  
   ![](img/select_input.jpg)
1. Click the "+" button in the "Select Input" panel to use the vertices or points of the active object for the reconstruction (the panel shows which object would be added, or why it cannot be added).  
   ![](img/register_input.jpg)
2. Edit the reconstruction parameters in the "Viewport Settings" and "Render Settings" panels. 
   Viewport settings are used when reconstructions are updated in the 3D Viewport, while render settings are applied to update reconstructions during rendering.
   Typically, you would use a low-resolution reconstruction in the viewport for better performance and high-resolution settings for renders.
1. Click "Activate Reconstruction" in the 'Select Input' panel to start the process ("Deactivate" stops it again).  
   ![](img/addon_activate.jpg)

The add-on will now reconstruct a surface from the input vertices and automatically update it on frame changes (e.g., when the input data changes via the [Sequence Loader add-on](https://extensions.blender.org/add-ons/sequence-loader/)).

## Caching
You can cache reconstructions for specific frames using the 'Cached Frames' panel.
For frames added to the cache list, the surface reconstruction is performed once and then loaded from the cache when you switch to that frame.
This allows you to quickly switch between specific frames to check camera and light settings, for example, without waiting for a new reconstruction.
Changing the settings of an object only updates the current frame (if "Update Mesh on Change" is on), the other cached frames keep their surfaces until you regenerate them.

![Cached Frames Panel](img/cached_frames.png)

The "Cache Settings" property determines whether the viewport or render settings are used for the cache.

Add frames to the cache by clicking the "+" button.
This opens a window where you can input a string of frames to be cached: 

![Add Frames Window](img/add_frames.png)

This string adds frames 4, 10, 11, 12, 13, 14, 15, and 23 to the cache list.
To remove frames, select them and click the "-" button, or use the "Clear Cache" operator to remove all frames.

A newly added frame is reconstructed the next time it is shown. The cache is not saved with the file.
All cached reconstructions can be updated manually using the "Regenerate Cache" button.

## Motion Blur

The motion of the surface object (e.g. keyframes of the input) is blurred like for every other object. To also blur the motion of the fluid itself, select the attribute with the particle velocities (e.g. `bseq_velocity` for the Sequence Loader) as "Velocity" in the "Motion Blur" panel and enable "Motion Blur" in Blender's render settings. The velocities are interpolated onto the surface and stored in its `velocity` attribute, which Cycles uses for the blur.

- **Cycles only:** EEVEE ignores the attribute.
- **Units:** the velocities have to be in units (of the input object) per second. Cycles converts them with the frame rate of the scene. If the simulation was exported with a different frame rate and is played back with one simulation frame per frame of the scene, enable "Simulation Frame Rate" and set the number of simulation frames per second, so that the length of the blur matches the visible motion.
- **Attribute name:** the `velocity` attribute of the surface contains the scaled velocities, also if the selected attribute has the same name. An attribute called `velocity` that is selected in "Attributes to Interpolate" is used by Cycles as well, even without this setting (and without scaling).
- **Cached frames:** use "Regenerate Cache" after changing these settings.
- **Shutter position:** the blur of the fluid is always centered on the frame, also with "Start on Frame" or "End on Frame".

## Other Operators
- **Parse CLI String**: Extracts parameters from a `splashsurf` CLI command (e.g., `splashsurf reconstruct input_{}.vtk -r=0.025 ...`).
- **Get CLI String**: Performs the reverse operation, creating a CLI option string from the selected parameters and showing it in the status bar and the Info editor.
- **Test Render Params**: Runs the surface reconstruction using the render settings without modifying the mesh. It outputs the reconstruction time, vertex and triangle counts, and approximate memory usage.

## Notes
 - Hiding the particle data object (with the icons in the Outliner):
    - Eye icon ("Hide in Viewport"): works for all inputs.
    - Camera icon ("Disable in Renders"): use it for inputs with points (point clouds or Geometry Nodes), as Blender would render them as small spheres. Do not use it for objects of the [Sequence Loader add-on](https://extensions.blender.org/add-ons/sequence-loader/): it does not load the right files for them while rendering. It is also not necessary, because Blender does not render vertices without faces.
    - Monitor icon ("Disable in Viewports"): has to stay enabled for all inputs, otherwise the surface is not updated and an error is shown.
 - By default, a `COPY_TRANSFORMS` constraint is added to the surface reconstruction, matching its transform to the particle data ("Match Transforms", the link icon next to each object in the list, or "Match Transforms of All" below the list). The surface's own transform is applied on top, relative to the particle data like for a child object, so the surface can still be offset or animated separately. Switch "Match Transforms" off for an object (or remove the constraint) to give its surface only its own transform.
 - If an error occurs during surface reconstruction, it will be displayed in a dedicated error panel:  
    ![Error log panel](img/error_log.png)
 - The add-on automatically enables `Render > Lock Interface` to prevent crashes during rendering.

## Version History

 - **Version 1.2.0**:
   - Update to `pySplashsurf 0.16.0.0`: about twice as fast reconstruction and post-processing with about half the peak memory for large scenes, much faster for spray with many isolated particles. The surfaces differ slightly from the previous version
   - New: point clouds and points from Geometry Nodes as input, with a choice between mesh vertices and points
   - New: motion blur of the fluid in Cycles from the particle velocities ("Motion Blur" panel)
   - New: interpolation of color attributes
   - New: the list of attributes to interpolate follows the evaluated input (including attributes created by Geometry Nodes or added later in a sequence) and only offers attributes that can be interpolated
   - New: "Match Transforms" can be switched per object, and the surface's own transform is applied on top of the transform of the particle data (like for a child object) instead of being ignored. Constraints of existing files keep their previous behavior
   - New: clearer "Select Input" panel with first steps, the number of particles and the reason why an object cannot be added. The list follows the active object
   - Faster transfer of the surface into Blender (up to about 19x for large meshes with "Set Split Normals", e.g. 10.9 s → 0.6 s for 7.7M vertices)
   - Faster rendering with motion blur: every frame is reconstructed only once
   - "Copy to Render/Viewport" and "Parse CLI String" update the surface once instead of for every changed setting
   - "Use Render Settings for Viewport" updates all objects instead of only the selected one, and the settings of an object always update this object
   - Add frames to the cache: negative frames, no duplicates and a message for invalid input
   - Fixed: attribute interpolation for objects with modifiers that change the number of points (e.g. Array)
   - Fixed: an error during the update of one object stopped the update of the other objects (it is now shown in the error panel)
   - Fixed: the first frame of a render showed the surface of the previously shown frame for inputs that are animated by modifiers (e.g. Geometry Nodes)
   - Fixed: errors after undo or after opening a file that was saved on a cached frame
   - Fixed: frames whose reconstruction failed were cached with the surface of another frame
   - Fixed: unused meshes accumulated when switching between cached and uncached frames
   - Fixed: "Copy to Render/Viewport" did not copy "Clamp Mesh Vertices"
   - Fixed: "Parse CLI String" selected attributes whose name is a part of the given name, and ignored `--interpolate_attribute=NAME`
   - Fixed: a clear error for inputs that are disabled in viewports
 - **Version 1.1.0**: Update to `pySplashsurf 0.15.0.0` (much faster reconstruction, fixed weighted Laplacian smoothing, default smoothing weights normalization changed from 13 to 15), drop macOS on Intel (no `pySplashsurf` wheels anymore), macOS on Apple silicon requires macOS 15 or newer
 - **Version 1.0.1**: Split extension into packages per platform, remove image files from package
 - **Version 1.0.0**: Initial submission, based on `pySplashsurf 0.14.0.0`

## Preparing extension release
The `pySplashsurf` wheels that are bundled with the add-on are not part of this repository.
Download the wheels listed in `src/blender_manifest.toml` from PyPI (requires Python 3.11 or newer):
```
python download_wheels.py
```
To package the extension for the Blender extension repository use the `blender --command extension build` command.
Use the `--split-platforms` flag to reduce size for individual platforms.
On MacOS the full command to run in this folder is:
```
/Applications/Blender.app/Contents/MacOS/Blender --command extension build --source-dir src --split-platforms
```
The description on the extension page is maintained in [EXTENSION_DESCRIPTION.md](EXTENSION_DESCRIPTION.md). All steps of a release are listed in the [release checklist](../RELEASE_CHECKLIST.md).

## Acknowledgements

This add-on contains notable contributions from the following people:
 - [Felix Kern](https://github.com/Fek04) ([@Fek04](https://github.com/Fek04)) contributed the initial implementation of the Blender add-on and the `pySplashsurf` bindings
 - [Fabian Löschner](https://www.floeschner.de/) ([@w1th0utnam3](https://github.com/w1th0utnam3)) is the main author of `splashsurf` itself and current maintainer of the extension and Python bindings

