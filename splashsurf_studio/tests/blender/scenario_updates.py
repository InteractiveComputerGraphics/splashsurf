"""Scenario of the "updates" scene: when surfaces are updated, and what happens to their meshes

Regression checks for deleted inputs, inputs in another scene, undo, reopened files, the meshes of cached frames and
the number of reconstructions. The scene contains two small boxes of particles ("A" and "B") that are active.
"""

import os
from contextlib import contextmanager

import bpy
import common

OBJECTS = ("A", "B")


def entry(name):
    return common.entry_for(bpy.data.objects[name])


def surface_vertices(name):
    return len(entry(name).surface_pointer.data.vertices)


def unused_meshes():
    return [m.name for m in bpy.data.meshes if m.users == 0 and not m.cached]


def set_cached_frames(frames):
    props = bpy.context.scene.splashsurf_studio
    props.cached_frames.clear()
    for frame in frames:
        props.cached_frames.add().frame = frame


@contextmanager
def count_reconstructions(only_rendering=False):
    """Yields a list to which the name of the input is appended for every reconstruction"""
    utils, updater = common.addon_module("utils"), common.addon_module("updater")
    original = utils.get_reconstructed_mesh_from_props
    calls = []

    def counted(scene, data_obj, props):
        if scene.splashsurf_studio.rendering or not only_rendering:
            calls.append(data_obj.name)
        return original(scene, data_obj, props)

    updater.get_reconstructed_mesh_from_props = counted
    try:
        yield calls
    finally:
        updater.get_reconstructed_mesh_from_props = original


def run(rec, render):
    check_motion_blur_reconstructions(rec, render)
    check_bulk_changes(rec)
    check_cached_meshes(rec)
    check_undo(rec)
    check_other_scene(rec)
    check_reopened_on_cached_frame(rec)
    check_deleted_input(rec)


def check_motion_blur_reconstructions(rec, render):
    """The render engines evaluate the frame again after the subframes of the motion blur"""
    scene = bpy.context.scene
    for engine in (scene.render.engine, "CYCLES"):
        scene.render.engine = engine
        scene.render.use_motion_blur = True
        first_event = len(rec.events)
        # (After the render, the surfaces are updated for the viewport again)
        with count_reconstructions(only_rendering=True) as calls:
            render(f"motion_blur_{engine.split('_')[0].lower()}", [2])
        scene.render.use_motion_blur = False
        frames = [(e["frame"], e["subframe"]) for e in rec.events[first_event:] if e["event"] == "frame_change_post" and e["rendering"]]
        rec.check(f"motion blur ({engine}): subframes evaluated", any(subframe != 0.0 for _, subframe in frames), frames)
        rec.check(f"motion blur ({engine}): one reconstruction per object", sorted(calls) == list(OBJECTS), (calls, frames))


def check_bulk_changes(rec):
    """Operators that change many settings update the surface once"""
    scene = bpy.context.scene
    props = scene.splashsurf_studio
    obj = bpy.data.objects["A"]
    bpy.context.view_layer.objects.active = obj
    scene.frame_set(1)
    coarse = surface_vertices("A")
    props.update_on_change = True
    with count_reconstructions() as calls:
        bpy.ops.splashsurf_studio.copy_to_viewport()
    rec.check("Copy to Viewport: one reconstruction", calls == ["A"], calls)
    rec.check("Copy to Viewport: surface with the render settings", surface_vertices("A") > 1.5 * coarse, (surface_vertices("A"), coarse))
    with count_reconstructions() as calls:
        bpy.ops.splashsurf_studio.parse_cli_string(cli_string="-r 0.025 -c 1.5 -l 2.0 -t 0.6 --mesh-smoothing-iters=10")
    rec.check("Parse CLI String: one reconstruction", calls == ["A"], calls)
    rec.check("Parse CLI String: surface with the parsed settings", surface_vertices("A") == coarse, (surface_vertices("A"), coarse))
    props.update_on_change = False


def check_cached_meshes(rec):
    """Changing between cached and uncached frames keeps one mesh per object and per cached frame"""
    scene = bpy.context.scene
    set_cached_frames([3])
    counts = []
    for _ in range(3):
        scene.frame_set(3)
        scene.frame_set(4)
        counts.append(len(bpy.data.meshes))
    rec.check("cached frames: no additional meshes for every change", len(set(counts)) == 1 and not unused_meshes(), (counts, unused_meshes()))

    scene.frame_set(3)
    counts = []
    for _ in range(3):
        bpy.ops.splashsurf_studio.regenerate_cache()
        counts.append(len(bpy.data.meshes))
    rec.check("Regenerate Cache: no additional meshes", len(set(counts)) == 1 and not unused_meshes(), (counts, unused_meshes()))
    rec.check("Regenerate Cache: frame cached again", all(entry(name).surface_pointer.data.cached for name in OBJECTS))

    bpy.ops.splashsurf_studio.clear_cache()
    scene.frame_set(4)
    rec.check("Clear Cache: no cached meshes left", not any(m.cached for m in bpy.data.meshes) and not unused_meshes(), unused_meshes())


def check_undo(rec):
    """Undo replaces all data blocks and restores their content"""
    scene = bpy.context.scene
    obj = bpy.data.objects["A"]
    # The height of the surface depends on the frame, so that a wrong mesh is recognized
    height = {}
    for frame in (5, 6, 7):
        scene.frame_set(frame)
        height[frame] = common.surface_stats(entry("A").surface_pointer)["bbox"][1][2]
    rec.check("undo: surfaces of the frames differ", len(set(height.values())) == 3, height)

    set_cached_frames([6])
    scene.frame_set(5)
    bpy.ops.ed.undo_push(message="Before frame 6 is cached")
    scene.frame_set(6)
    scene.frame_set(7)
    obj.location.x += 1.0
    bpy.ops.ed.undo_push(message="After frame 6 was cached")
    obj.location.x += 1.0
    bpy.ops.ed.undo_push(message="Last step")
    for steps, label in ((1, "with the cached frame"), (1, "to before the frame was cached")):
        for _ in range(steps):
            bpy.ops.ed.undo()
        scene = bpy.context.scene
        scene.splashsurf_studio.errors.clear()
        shown = {}
        for frame in (6, 5, 6, 7):
            scene.frame_set(frame)
            shown[frame] = common.surface_stats(entry("A").surface_pointer)["bbox"][1][2]
        errors = [e.error for e in scene.splashsurf_studio.errors]
        rec.check(f"undo {label}: no errors", errors == [], errors)
        rec.check(f"undo {label}: right surface in every frame", shown == height, (shown, height))
    bpy.ops.splashsurf_studio.clear_cache()


def check_other_scene(rec):
    """Rendering a scene that is not the one in the window"""
    window_scene = bpy.context.scene
    # Both scenes use the same animated mesh, so they have to start at the same frame
    window_scene.frame_set(1)
    window_scene.splashsurf_studio.active = False
    other = bpy.data.scenes.new("Other")
    other.render.engine = window_scene.render.engine
    other.render.resolution_x = other.render.resolution_y = 32
    other.render.filepath = os.path.join(rec.out_dir, "other_scene", "")
    other.frame_start, other.frame_end, other.frame_step = 1, 8, 7
    other.camera = window_scene.camera
    other.collection.objects.link(other.camera)
    obj = bpy.data.objects["A"].copy()
    obj.name = "OtherInput"
    other.collection.objects.link(obj)

    bpy.context.window.scene = other
    common.register_object(obj, viewport=common.CUBE_SETTINGS, render=common.CUBE_SETTINGS)
    other.splashsurf_studio.active = True
    bpy.context.window.scene = window_scene
    heights = []

    def store_height(scene, *_):
        bbox = common.surface_stats(scene.splashsurf_studio.data_objs[0].surface_pointer)["bbox"]
        heights.append(bbox[1][2] if bbox else None)

    bpy.app.handlers.render_post.append(store_height)
    bpy.ops.render.render(scene="Other", animation=True)
    bpy.app.handlers.render_post.remove(store_height)
    errors = [e.error for e in other.splashsurf_studio.errors]
    rec.check("other scene: surfaces rendered", len(heights) == 2 and None not in heights and errors == [], (heights, errors))
    # The particles grow from 0.35 to 0.525 between the first and the last frame
    rec.check("other scene: surface of the rendered frame", heights[-1] - heights[0] > 0.1, heights)
    bpy.data.scenes.remove(other)
    window_scene.splashsurf_studio.active = True


def check_reopened_on_cached_frame(rec):
    """The cached meshes of the previous session are not used after a file is opened"""
    scene = bpy.context.scene
    set_cached_frames([3])
    scene.frame_set(4)
    vertices = surface_vertices("A")
    scene.frame_set(3)
    path = os.path.join(os.path.dirname(bpy.data.filepath), "updates_saved.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
    bpy.ops.wm.open_mainfile(filepath=path)
    scene = bpy.context.scene
    rec.check("reopened on a cached frame: no cached meshes", not any(m.cached for m in bpy.data.meshes))
    scene.frame_set(4)
    scene.frame_set(3)
    rec.check("reopened on a cached frame: cached again", entry("A").surface_pointer.data.cached)
    bpy.ops.splashsurf_studio.regenerate_cache()
    scene.frame_set(4)
    errors = [e.error for e in scene.splashsurf_studio.errors]
    rec.check("reopened on a cached frame: surfaces updated without errors", errors == [] and surface_vertices("A") == vertices, errors)
    bpy.ops.splashsurf_studio.clear_cache()


def check_deleted_input(rec):
    """The entry of a deleted input can be selected and removed, and the other objects are still updated"""
    scene = bpy.context.scene
    props = scene.splashsurf_studio
    bpy.ops.object.select_all(action="DESELECT")
    for obj in (bpy.data.objects["A"], entry("A").surface_pointer):
        obj.select_set(True)
    bpy.ops.object.delete()
    with count_reconstructions() as calls:
        scene.frame_set(2)
    errors = [e.error for e in props.errors]
    rec.check("deleted input: skipped without errors", calls == ["B"] and errors == [], (calls, errors))

    bpy.context.view_layer.objects.active = bpy.data.objects["B"]
    names = [e.data_pointer.name if e.data_pointer else None for e in props.data_objs]
    props.selected_data_obj_index = names.index("A")
    rec.check("deleted input: can be selected in the list", props.selected_data_obj_index == names.index("A"), props.selected_data_obj_index)
    if rec.check("deleted input: can be removed", bpy.ops.splashsurf_studio.unregister.poll()):
        bpy.ops.splashsurf_studio.unregister()
    names = [e.data_pointer.name if e.data_pointer else None for e in props.data_objs]
    rec.check("deleted input: only its entry is removed", names == ["B"], names)
    rec.check("deleted input: nothing selected afterwards", props.selected_data_obj_index == -1, props.selected_data_obj_index)
