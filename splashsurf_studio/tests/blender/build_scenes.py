"""Builds the test scenes of the add-on (run inside Blender with the add-ons installed, see ../harness.py)

Usage: blender -b --python build_scenes.py -- <output dir>
"""

import math
import os
import sys

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

SPACING = 2 * common.PARTICLE_RADIUS
BASE = common.BASE_SETTINGS


def activate(scene):
    scene.splashsurf_studio.match_all_transforms = True
    scene.splashsurf_studio.use_render_for_viewport = False
    scene.splashsurf_studio.update_on_change = False
    result = bpy.ops.splashsurf_studio.activate()
    assert result == {"FINISHED"}, result


def place(obj, x, y):
    """Moves the object such that its evaluated bounding box is centered at (x, y) and starts at z = 0"""
    bpy.context.view_layer.update()
    lo, hi = common.world_bbox([obj])
    obj.location.x += x - (lo[0] + hi[0]) / 2
    obj.location.y += y - (lo[1] + hi[1]) / 2
    obj.location.z += -lo[2]
    bpy.context.view_layer.update()


def save(path):
    bpy.ops.wm.save_as_mainfile(filepath=path)
    print(f"Saved {path}")


# ---------------------------------------------------------------------------------------------------------------------
# Scene 1: one object with transform, modifier, materials and non-default post-processing


def build_single_object(out_dir):
    scene = common.new_empty_scene()
    points, data = common.read_particles("bunny_frame_14_7705_particles.vtk")
    height = (points[:, 1] - points[:, 1].min()) / np.ptp(points[:, 1])
    obj = common.particle_object(
        scene,
        "Bunny",
        points,
        {"velocity": data["velocity"].astype(np.float32), "height": height, "id": data["id"].astype(np.int64)},
    )
    # The data is y-up: rotate it, and scale it non-uniformly to check that the surface follows the transform
    obj.rotation_euler = (math.radians(90), 0, math.radians(20))
    obj.scale = (1.15, 1.0, 0.9)
    # A modifier that moves the particles (but keeps their number): the surface has to follow the evaluated positions
    twist = obj.modifiers.new("Twist", "SIMPLE_DEFORM")
    twist.deform_method = "TWIST"
    twist.deform_axis = "Y"
    twist.angle = math.radians(35)
    place(obj, 0, 0)

    # Animated transform (frames 1 to 5) of the bunny and of an empty as its parent; frame 1 keeps the transform above
    scene.frame_end = 5
    parent = bpy.data.objects.new("BunnyParent", None)
    scene.collection.objects.link(parent)
    obj.parent = parent
    base = tuple(obj.location)
    obj["test_base_location"] = base
    insert_keyframes(parent, BUNNY_PARENT_KEYS)
    insert_keyframes(obj, {frame: (tuple(np.add(base, offset)), angle) for frame, (offset, angle) in BUNNY_KEYS.items()})
    scene.frame_set(1)

    common.register_object(
        obj,
        viewport=dict(BASE, cube_size=1.5, mesh_smoothing_iters=10),
        render=dict(
            BASE,
            cube_size=0.75,
            mesh_smoothing_iters=25,
            compute_normals=True,
            set_split_normals=True,
            normals_smoothing_iters=10,
            mesh_cleanup=True,
            mesh_cleanup_limit_snapping_distance=True,
            mesh_cleanup_snapping_distance=0.3,
        ),
        interpolate=("velocity", "height"),
    )
    activate(scene)
    common.entry_for(obj).surface_pointer.data.materials.append(common.attribute_material("BunnyHeight", "height", (0.0, 1.0)))

    lo, hi = common.world_bbox([obj])
    common.add_light_and_camera(scene, lo, hi)
    save(os.path.join(out_dir, "single_object.blend"))


# ---------------------------------------------------------------------------------------------------------------------
# Scene 2: particle sequence loaded with the Sequence Loader


def lattice_box(lo, hi):
    axes = [np.arange(lo[i] + SPACING / 2, hi[i] - 1e-6, SPACING) for i in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)


def lattice_sphere(center, radius):
    center = np.asarray(center)
    box = lattice_box(center - radius, center + radius)
    return box[np.linalg.norm(box - center, axis=1) <= radius]


# Keyframes {frame: (location, rotation around z in degrees)} of the bunny's parent and of the bunny (location
# relative to its placement)
BUNNY_PARENT_KEYS = {1: ((0.0, 0.0, 0.0), 0.0), 5: ((0.35, 0.2, 0.0), 30.0)}
BUNNY_KEYS = {1: ((0.0, 0.0, 0.0), 20.0), 5: ((0.0, 0.0, 0.15), 50.0)}

SEQUENCE_FRAMES = range(1, 9)
# Keyframes (linear) of the sequence object and of its surface (applied on top of the transform of the input with "Match Transforms", like for a child)
SEQUENCE_INPUT_KEYS = {1: ((0.0, 0.0, 0.0), 0.0), 8: ((0.35, 0.1, 0.0), 25.0)}
SEQUENCE_SURFACE_KEYS = {1: ((0.0, 0.0, 0.3), 0.0), 8: ((0.0, 0.0, 0.65), 0.0)}


def insert_keyframes(obj, keys):
    """Linear keyframes of the location and the rotation around z (degrees; the rotation around x and y is kept)"""
    from bpy_extras.anim_utils import action_get_channelbag_for_slot

    for frame, (location, angle) in keys.items():
        obj.location = location
        obj.rotation_euler.z = math.radians(angle)
        obj.keyframe_insert("location", frame=frame)
        obj.keyframe_insert("rotation_euler", frame=frame)
    animation = obj.animation_data
    for fcurve in action_get_channelbag_for_slot(animation.action, animation.action_slot).fcurves:
        for point in fcurve.keyframe_points:
            point.interpolation = "LINEAR"


def sequence_frame(frame):
    """A pool, a falling drop that merges with the pool and a growing jet (the particle count changes every frame)"""
    pool = lattice_box((-0.6, -0.4, 0.0), (0.6, 0.4, 0.2))
    drop = lattice_sphere((0.15, 0.0, 0.95 - 0.1 * (frame - 1)), 0.16)
    jet = lattice_box((-0.45, -0.05, 0.2), (-0.35, 0.05, 0.2 + SPACING * frame))
    points = np.concatenate([pool, drop, jet]).astype(np.float32)
    velocity = np.concatenate(
        [np.zeros_like(pool), np.tile([0.0, 0.0, -1.0], (len(drop), 1)), np.tile([0.0, 0.0, 0.5], (len(jet), 1))]
    ).astype(np.float32)
    return points, velocity


def write_sequence(data_dir):
    import meshio

    os.makedirs(data_dir, exist_ok=True)
    counts = {}
    for frame in SEQUENCE_FRAMES:
        points, velocity = sequence_frame(frame)
        speed = np.linalg.norm(velocity, axis=1).astype(np.float32)
        mesh = meshio.Mesh(
            points, [("vertex", np.arange(len(points)).reshape(-1, 1))], point_data={"velocity": velocity, "speed": speed}
        )
        meshio.write(os.path.join(data_dir, f"drop_{frame:04d}.vtk"), mesh, binary=True)
        counts[frame] = len(points)
    print("Sequence particle counts:", counts)


def build_sequence(out_dir, data_dir):
    import fileseq

    write_sequence(data_dir)
    scene = common.new_empty_scene()
    scene.frame_start, scene.frame_end = 1, 8
    scene.frame_set(1)

    importer = __import__(f"{common.SEQUENCE_LOADER}.bseq.importer", fromlist=["create_obj"])
    sequence = fileseq.findSequenceOnDisk(os.path.join(data_dir, "drop_@@@@.vtk"))
    importer.create_obj(sequence, False, "")
    obj = bpy.context.view_layer.objects.active
    obj.name = "DropSequence"
    obj.BSEQ.match_frames = True
    insert_keyframes(obj, SEQUENCE_INPUT_KEYS)
    scene.frame_set(1)

    common.register_object(
        obj,
        viewport=dict(BASE, cube_size=1.5, mesh_smoothing_iters=10),
        render=dict(BASE, cube_size=0.75, mesh_smoothing_iters=25, compute_normals=True, set_split_normals=True, normals_smoothing_iters=10),
        interpolate=("bseq_velocity", "bseq_speed"),
    )
    # Frames 3 and 6 are cached with the render settings
    assert bpy.ops.splashsurf_studio.add_frames(frame_string="3,6") == {"FINISHED"}
    scene.splashsurf_studio.cache_settings = "RENDER"
    scene.splashsurf_studio.use_cache_during_render = True
    activate(scene)
    surface = common.entry_for(obj).surface_pointer
    surface.data.materials.append(common.attribute_material("DropSpeed", "bseq_speed", (0.0, 1.0)))
    insert_keyframes(surface, SEQUENCE_SURFACE_KEYS)
    scene.frame_set(1)

    # The camera frames the particles of all frames, including the motion of the object and the raised surface
    all_points = np.concatenate([sequence_frame(f)[0] for f in SEQUENCE_FRAMES])
    lo, hi = all_points.min(0), all_points.max(0)
    hi = hi + np.array([0.45, 0.25, 0.35])
    lo = lo - np.array([0.0, 0.25, 0.0])
    common.add_light_and_camera(scene, lo, hi)
    save(os.path.join(out_dir, "sequence.blend"))


# ---------------------------------------------------------------------------------------------------------------------
# Scene 3: several objects with different settings and failure cases


def build_multi_object(out_dir):
    scene = common.new_empty_scene()
    y_up = (math.radians(90), 0, 0)

    # Subdomain grid, mesh AABB that cuts the knot and clamps the vertices to the box
    points, _ = common.read_particles("sailors_knot_19539_particles.vtk")
    knot = common.particle_object(scene, "Knot", points)
    knot.rotation_euler = y_up
    place(knot, -2.6, 0)
    knot_settings = dict(
        BASE, cube_size=0.75, mesh_aabb=True, mesh_aabb_min=(-2.0, -2.0, -2.0), mesh_aabb_max=(0.4, 2.0, 2.0), mesh_aabb_clamp_vertices=True
    )
    common.register_object(knot, viewport=knot_settings, render=knot_settings)

    # Global approach (no subdomain grid), SPH normals, smoothing weights as output attribute, an INT attribute (cannot
    # be interpolated: the add-on must not offer it)
    points, data = common.read_particles("hilbert2_7954_particles.vtk")
    hilbert = common.particle_object(scene, "Hilbert", points, {"id": data["id"].astype(np.int64)})
    hilbert.rotation_euler = y_up
    place(hilbert, 0, 0)
    hilbert_settings = dict(
        BASE,
        cube_size=0.75,
        subdomain_grid=False,
        mesh_cleanup=False,
        mesh_smoothing_iters=10,
        output_smoothing_weights=True,
        compute_normals=True,
        sph_normals=True,
        set_split_normals=True,
    )
    common.register_object(hilbert, viewport=hilbert_settings, render=hilbert_settings)

    # Array modifier that doubles the particles, with an attribute to interpolate: the positions and the attribute both
    # have to be read from the evaluated geometry
    points, data = common.read_particles("bunny_frame_14_7705_particles.vtk")
    bunny = common.particle_object(scene, "BunnyArray", points, {"velocity": data["velocity"].astype(np.float32)})
    bunny.rotation_euler = y_up
    array = bunny.modifiers.new("Array", "ARRAY")
    array.count = 2
    array.relative_offset_displace = (1.1, 0, 0)
    place(bunny, 2.9, 0)
    bunny_settings = dict(BASE, cube_size=0.75)
    common.register_object(bunny, viewport=bunny_settings, render=bunny_settings, interpolate=("velocity",))

    # Registered but "Generate Surface" disabled
    points, _ = common.read_particles("cube_2366_particles.vtk")
    cube_off = common.particle_object(scene, "CubeGenerateOff", points)
    place(cube_off, -1.0, 2.5)
    common.register_object(cube_off, viewport=common.CUBE_SETTINGS, render=common.CUBE_SETTINGS).generate = False

    # Particle AABB that contains no particles
    cube_empty = common.particle_object(scene, "CubeEmptyAabb", points)
    place(cube_empty, 1.0, 2.5)
    empty_settings = dict(BASE, cube_size=0.75, particle_aabb=True, particle_aabb_min=(10.0, 10.0, 10.0), particle_aabb_max=(11.0, 11.0, 11.0))
    common.register_object(cube_empty, viewport=empty_settings, render=empty_settings)

    activate(scene)
    for obj, color in ((knot, (0.8, 0.15, 0.1)), (hilbert, (0.15, 0.6, 0.2)), (bunny, (0.5, 0.25, 0.8))):
        surface = common.entry_for(obj).surface_pointer
        if surface is not None:
            surface.data.materials.append(common.solid_material(f"{obj.name}Color", color))

    # The cubes are left out: they have no visible surface
    lo, hi = common.world_bbox([knot, hilbert, bunny])
    common.add_light_and_camera(scene, lo, hi, direction=(0.3, -1.6, 1.0), fit=0.62)
    save(os.path.join(out_dir, "multi_object.blend"))


# ---------------------------------------------------------------------------------------------------------------------
# Scene 4: two small boxes of particles that grow with the frame, for the checks of scenario_updates.py


def build_updates(out_dir):
    scene = common.new_empty_scene()
    scene.frame_end = 8
    scene.render.resolution_x = scene.render.resolution_y = 64
    scene.eevee.taa_render_samples = 1
    scene.cycles.device, scene.cycles.samples = "CPU", 1
    points = lattice_box((0.0, 0.0, 0.0), (0.4, 0.4, 0.4))
    objects = [common.particle_object(scene, name, points) for name in ("A", "B")]
    for i, obj in enumerate(objects):
        obj.location.x = i
        obj.shape_key_add(name="Basis")
        stretched = obj.shape_key_add(name="Stretched")
        stretched.data.foreach_set("co", (points * (1.0, 1.0, 1.5)).astype(np.float32).ravel())
        for frame, value in ((1, 0.0), (8, 1.0)):
            stretched.value = value
            stretched.keyframe_insert("value", frame=frame)
        common.register_object(obj, viewport=dict(BASE, cube_size=1.5, mesh_smoothing_iters=10), render=common.CUBE_SETTINGS)
    scene.frame_set(1)
    activate(scene)
    common.add_light_and_camera(scene, *common.world_bbox(objects))
    save(os.path.join(out_dir, "updates.blend"))


if __name__ == "__main__":
    out_dir = common.args_after_dashes()[0]
    scenes_dir = os.path.join(out_dir, "scenes")
    os.makedirs(scenes_dir, exist_ok=True)
    build_single_object(scenes_dir)
    build_sequence(scenes_dir, os.path.join(out_dir, "data", "drop"))
    build_multi_object(scenes_dir)
    build_updates(scenes_dir)
