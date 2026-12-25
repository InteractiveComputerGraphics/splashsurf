"""Runs the scenario of one test scene: renders it, records statistics of the surfaces and checks the expected behavior

Usage: blender -b <scene>.blend --python run_scene.py -- <result dir>

Writes <result dir>/<scene>/results.json and the rendered images. Every step stores the statistics of all registered
objects ("stats"), and the checks of the expected behavior are listed in "checks".
"""

import json
import os
import sys
import traceback

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
import scenario_updates  # noqa: E402

PROPERTY_SKIP = {"rna_type", "name", "type", "attributes", "selected_attribute_num"}
MARKER = "test_marker"


class Recorder:
    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.steps = []
        self.checks = []
        self.notes = []
        self.events = []
        self.render_stats = {}
        os.makedirs(out_dir, exist_ok=True)

    def step(self, name, stats=None, **extra):
        stats = stats if stats is not None else common.scene_stats(bpy.context.scene)
        self.steps.append({"name": name, "stats": stats, **extra})
        return stats

    def check(self, name, passed, detail=""):
        passed = bool(passed)
        self.checks.append({"name": name, "passed": passed, "detail": str(detail)})
        print(f"[{'PASS' if passed else 'FAIL'}] {name}" + (f" ({detail})" if detail and not passed else ""), flush=True)
        return passed

    def note(self, text):
        """An observation that is not a pass/fail criterion"""
        self.notes.append(text)
        print(f"[NOTE] {text}", flush=True)

    def write(self, extra=None):
        path = os.path.join(self.out_dir, "results.json")
        # The file only exists if it is complete
        with open(path + ".tmp", "w") as f:
            json.dump({"steps": self.steps, "checks": self.checks, "notes": self.notes, "events": self.events, **(extra or {})}, f, indent=1)
        os.replace(path + ".tmp", path)
        print(f"Wrote {path}")


REC = None


# ---------------------------------------------------------------------------------------------------------------------
# Probes and helpers


def probe_frame_change(scene, *_):
    """Appended after the add-on's handler: records the settings and the surfaces after each frame change"""
    surfaces = {}
    for entry in scene.splashsurf_studio.data_objs:
        if entry.data_pointer is not None:
            surface = entry.surface_pointer
            surfaces[entry.data_pointer.name] = len(surface.data.vertices) if surface is not None else None
    REC.events.append(
        {
            "event": "frame_change_post",
            "frame": scene.frame_current,
            "subframe": round(scene.frame_subframe, 4),
            "rendering": scene.splashsurf_studio.rendering,
            "surface_vertices": surfaces,
        }
    )


def probe_render_post(scene, *_):
    """Records the state of the surfaces that were just rendered"""
    REC.events.append({"event": "render_post", "frame": scene.frame_current, "rendering": scene.splashsurf_studio.rendering})
    try:
        REC.render_stats[scene.frame_current] = common.scene_stats(scene)
    except Exception:
        REC.render_stats[scene.frame_current] = {"exception": traceback.format_exc()}


def install_probes():
    bpy.app.handlers.frame_change_post.append(probe_frame_change)
    bpy.app.handlers.render_post.append(probe_render_post)


def render(name, frames=None):
    """Renders the frames as an animation (or a still of the current frame if frames is None)"""
    scene = bpy.context.scene
    REC.render_stats = {}
    REC.events.append({"event": "render", "name": name})
    if frames is None:
        scene.render.filepath = os.path.join(REC.out_dir, f"{name}.png")
        bpy.ops.render.render(write_still=True)
        images = [os.path.basename(scene.render.filepath)]
    else:
        old = scene.frame_start, scene.frame_end
        images = []
        # Each frame is rendered as an animation of one frame to allow an arbitrary order
        for frame in frames:
            scene.frame_start = scene.frame_end = frame
            scene.render.filepath = os.path.join(REC.out_dir, f"{name}_####")
            bpy.ops.render.render(animation=True)
            images.append(f"{name}_{frame:04d}.png")
        scene.frame_start, scene.frame_end = old
    stats = dict(REC.render_stats)
    REC.steps.append({"name": name, "render": True, "images": images, "stats_per_frame": {str(k): v for k, v in stats.items()}})
    return stats


def entries_by_name(stats):
    return {e["input"]["object"]: e for e in stats["entries"]}


def surface(stats, name):
    return entries_by_name(stats)[name]["surface"]


def props_dict(props):
    result = {}
    for prop in props.bl_rna.properties:
        if prop.identifier in PROPERTY_SKIP:
            continue
        value = getattr(props, prop.identifier)
        if hasattr(value, "__len__") and not isinstance(value, str):
            value = [round(v, 5) for v in value]
        elif isinstance(value, float):
            value = round(value, 5)
        result[prop.identifier] = value
    result["interpolate"] = sorted(a.name for a in props.attributes if a.interpolate)
    return result


def differing(a, b):
    return {k: (a.get(k), b.get(k)) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


def mark_surfaces():
    """Adds a marker attribute to all surfaces: an update of a surface replaces its geometry and removes the marker"""
    for entry in bpy.context.scene.splashsurf_studio.data_objs:
        surface = entry.surface_pointer
        if surface is not None and surface.type == "MESH" and MARKER not in surface.data.attributes:
            surface.data.attributes.new(MARKER, "FLOAT", "POINT")


def check_updated(label, stats, names):
    for name in names:
        s = entries_by_name(stats)[name]["surface"]
        REC.check(f"{label}: {name} surface updated", s is not None and MARKER not in s["attributes"], s and list(s["attributes"]))


def check_surface_basics(name, s, materials, target=None):
    target = target or name
    ok = REC.check(f"{name}: surface exists", s is not None and s["vertices"] > 0, s and s["vertices"])
    if not ok:
        return False
    REC.check(f"{name}: only triangles", s["non_triangles"] == 0, s["non_triangles"])
    REC.check(f"{name}: no degenerate faces", s.get("degenerate_faces", 1) == 0, s.get("degenerate_faces"))
    REC.check(f"{name}: positive volume (outward normals)", s.get("volume", 0) > 0, s.get("volume"))
    REC.check(f"{name}: materials {materials}", s["materials"] == materials, s["materials"])
    REC.check(f"{name}: Copy Transforms constraint", s["constraints"] == match_constraint(target), s["constraints"])
    return True


def check_normals(name, s, custom):
    if s is None:
        return
    if custom:
        REC.check(f"{name}: custom normals set", s["has_custom_normals"], s["has_custom_normals"])
        dot = s["corner_normal_face_dot"]
        REC.check(f"{name}: smooth custom normals (not faceted)", dot["mean"] < 0.9999, dot)
        REC.check(f"{name}: custom normals face outwards", dot["below_0"] < 0.001 * s["corners"], dot)
    else:
        REC.check(f"{name}: no custom normals", not s["has_custom_normals"], s["has_custom_normals"])


def check_interpolated(name, s, attributes):
    for attr, (lo, hi) in attributes.items():
        stats = s["attributes"].get(attr) if s else None
        if REC.check(f"{name}: attribute '{attr}' on points", stats is not None and stats["domain"] == "POINT", stats):
            REC.check(f"{name}: attribute '{attr}' finite", stats["non_finite"] == 0, stats["non_finite"])
            REC.check(
                f"{name}: attribute '{attr}' range within [{lo}, {hi}]",
                stats["min"] >= lo - 1e-3 and stats["max"] <= hi + 1e-3,
                (stats["min"], stats["max"]),
            )


def check_surface_follows_input(name, entry, tolerance):
    """The surface (in the local coordinates of the input) has to enclose the evaluated particles"""
    s, inp = entry["surface"], entry["input"]
    if s is None or inp["evaluated_bbox"] is None:
        return
    lo, hi = np.array(s["bbox"]), np.array(inp["evaluated_bbox"])
    error = max(np.abs(lo[0] - hi[0]).max(), np.abs(lo[1] - hi[1]).max())
    REC.check(f"{name}: surface bounding box matches evaluated particles", error < tolerance, f"max deviation {error:.4f}")


def match_constraint(target):
    """Constraints of a surface with "Match Transforms": a Copy Transforms constraint that composes like a parent"""
    return [["COPY_TRANSFORMS", target, "BEFORE_FULL"]]


def translation(x, y, z):
    matrix = np.eye(4)
    matrix[:3, 3] = (x, y, z)
    return matrix


def check_world(label, entry, expected=None, offset=None):
    """With "Match Transforms" the surface has the transform of the input (composed with its own transform `offset`,
    a translation, like for a child of the input) and covers the particles in world space"""
    s, inp = entry["surface"], entry["input"]
    if s is None:
        return
    offset = np.eye(4) if offset is None else np.asarray(offset)
    assert np.allclose(offset[:3, :3], np.eye(3)), "only translations are supported as offset"
    input_matrix = np.array(inp["matrix_world"])
    what = "the transform of the input" if np.allclose(offset, np.eye(4)) else "the transform of the input and its own offset"
    REC.check(f"{label}: surface has {what}", np.allclose(s["matrix_world"], input_matrix @ offset, atol=1e-4), (s["matrix_world"], (input_matrix @ offset).tolist()))
    # The offset (in the coordinates of the input) moves the surface by the transformed translation in world space
    shift = input_matrix[:3, :3] @ offset[:3, 3]
    lo, hi = np.array(s["world_bbox"]) - shift, np.array(inp["evaluated_world_bbox"])
    error = max(np.abs(lo[0] - hi[0]).max(), np.abs(lo[1] - hi[1]).max())
    REC.check(f"{label}: surface covers the particles in world space", error < 0.1, f"max deviation {error:.4f}")
    if expected is not None:
        REC.check(f"{label}: input at its keyframed transform", np.allclose(inp["matrix_world"], expected, atol=1e-4), (inp["matrix_world"], np.round(expected, 4).tolist()))


def keyframed_matrix(keys, frame, rotation_x=0.0, scale=(1.0, 1.0, 1.0), base=(0.0, 0.0, 0.0)):
    """Matrix of linear keyframes {frame: (location, rotation around z in degrees)} at a frame (Euler XYZ)"""
    (f0, (l0, a0)), (f1, (l1, a1)) = sorted(keys.items())
    t = min(max((frame - f0) / (f1 - f0), 0.0), 1.0)
    location = np.array(base) + (1 - t) * np.array(l0) + t * np.array(l1)
    az, ax = np.radians((1 - t) * a0 + t * a1), np.radians(rotation_x)
    rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    matrix = np.eye(4)
    matrix[:3, :3] = rz @ rx @ np.diag(scale)
    matrix[:3, 3] = location
    return matrix


# ---------------------------------------------------------------------------------------------------------------------
# Scenarios


def run_single_object():
    scene = bpy.context.scene
    name = "Bunny"
    scene.frame_set(1)
    viewport = REC.step("viewport")
    s = surface(viewport, name)
    if check_surface_basics(name, s, ["BunnyHeight"]):
        check_normals(name, s, custom=False)
        check_interpolated(name, s, {"velocity": (-10, 10), "height": (0, 1)})
        check_surface_follows_input(name, entries_by_name(viewport)[name], 0.1)
        REC.check(f"{name}: twist modifier evaluated", entries_by_name(viewport)[name]["input"]["evaluated_particles"] == 7706)
        REC.check(f"{name}: no errors", viewport["errors"] == [], viewport["errors"])

    still = render("still")
    rs = surface(still[1], name) if 1 in still else None
    REC.check("still render: surface rendered", rs is not None)
    if rs is not None:
        REC.check(
            "still render: uses the render settings (finer cube size)",
            rs["vertices"] > 1.5 * s["vertices"],
            f"{rs['vertices']} render vs {s['vertices']} viewport vertices",
        )

    anim = render("animation", [1])
    rs = surface(anim[1], name) if 1 in anim else None
    if REC.check("animation render: surface rendered", rs is not None):
        REC.check("animation render: uses the render settings (finer cube size)", rs["vertices"] > 1.5 * s["vertices"], f"{rs['vertices']} vs {s['vertices']}")
        REC.check("animation render: materials kept", rs["materials"] == ["BunnyHeight"], rs["materials"])
        check_normals(name + " (render)", rs, custom=True)
        check_interpolated(name + " (render)", rs, {"velocity": (-10, 10), "height": (0, 1)})
        REC.check("animation render: mesh cleanup (no degenerate faces)", rs.get("degenerate_faces") == 0, rs.get("degenerate_faces"))

    REC.step("after_render")
    scene.frame_set(1)
    again = REC.step("viewport_again")
    s2 = surface(again, name)
    REC.check("viewport after render: back to viewport settings", s2 and s2["vertices"] == s["vertices"], s2 and s2["vertices"])
    REC.check("viewport after render: materials kept", s2 and s2["materials"] == ["BunnyHeight"], s2 and s2["materials"])

    # Keyframed transform of the bunny and of its parent (no Sequence Loader involved)
    base = tuple(bpy.data.objects[name]["test_base_location"])

    def expected_matrix(frame):
        parent = keyframed_matrix(BUNNY_PARENT_KEYS, frame)
        return parent @ keyframed_matrix(BUNNY_KEYS, frame, rotation_x=90.0, scale=(1.15, 1.0, 0.9), base=base)

    for frame in (3, 5, 2):
        scene.frame_set(frame)
        entry = entries_by_name(REC.step(f"transform_{frame}"))[name]
        st = entry["surface"]
        if not REC.check(f"transform frame {frame}: surface exists", st is not None):
            continue
        check_world(f"transform frame {frame}", entry, expected_matrix(frame))
        # The particles do not change, so the surface in local coordinates does not depend on the transform
        REC.check(f"transform frame {frame}: same local surface as frame 1", st["vertices"] == s["vertices"] and np.allclose(st["bbox"], s["bbox"], atol=1e-4), f"{st['vertices']} vs {s['vertices']}")
        REC.check(f"transform frame {frame}: materials kept", st["materials"] == ["BunnyHeight"], st["materials"])

    moved = render("animation_transformed", [5])
    rs5 = surface(moved[5], name) if 5 in moved else None
    if REC.check("transformed render: surface rendered", rs5 is not None):
        check_world("transformed render", entries_by_name(moved[5])[name], expected_matrix(5))
        REC.check("transformed render: same local surface as the render of frame 1", rs is not None and rs5["vertices"] == rs["vertices"], f"{rs5['vertices']} vs {rs and rs['vertices']}")

    # "Match Transforms" off: the surface has no keyframes of its own and stays at the origin
    scene.splashsurf_studio.match_all_transforms = False
    scene.frame_set(3)
    st = surface(REC.step("transform_match_off"), name)
    if REC.check("Match Transforms off: surface exists", st is not None):
        REC.check("Match Transforms off: no constraint", st["constraints"] == [], st["constraints"])
        REC.check("Match Transforms off: surface keeps its own (identity) transform", np.allclose(st["matrix_world"], np.eye(4), atol=1e-4), st["matrix_world"])
    scene.splashsurf_studio.match_all_transforms = True
    scene.frame_set(3)
    entry = entries_by_name(REC.step("transform_match_on_again"))[name]
    if REC.check("Match Transforms on again: surface exists", entry["surface"] is not None):
        REC.check("Match Transforms on again: one constraint", entry["surface"]["constraints"] == match_constraint(name), entry["surface"]["constraints"])
        check_world("Match Transforms on again", entry, expected_matrix(3))

    # The surface's own transform is applied on top of the input's, relative to the input (like for a child)
    surface_object = common.entry_for(bpy.data.objects[name]).surface_pointer
    surface_object.location = (0.0, 0.0, 0.2)
    scene.frame_set(3)
    entry = entries_by_name(REC.step("transform_own_offset"))[name]
    if REC.check("own offset: surface exists", entry["surface"] is not None):
        check_world("own offset", entry, expected_matrix(3), offset=translation(0.0, 0.0, 0.2))
    surface_object.location = (0.0, 0.0, 0.0)


# Keyframes of the bunny scene (see build_scenes.py)
BUNNY_PARENT_KEYS = {1: ((0.0, 0.0, 0.0), 0.0), 5: ((0.35, 0.2, 0.0), 30.0)}
BUNNY_KEYS = {1: ((0.0, 0.0, 0.0), 20.0), 5: ((0.0, 0.0, 0.15), 50.0)}

SEQUENCE_COUNTS = {f: 1673 + 4 * (f - 1) for f in range(1, 9)}
SEQUENCE_ATTRIBUTES = {"bseq_speed": (0.0, 1.0), "bseq_velocity": (-1.0, 0.5)}
# Keyframes of the scene (see build_scenes.py)
SEQUENCE_INPUT_KEYS = {1: ((0.0, 0.0, 0.0), 0.0), 8: ((0.35, 0.1, 0.0), 25.0)}
SEQUENCE_SURFACE_KEYS = {1: ((0.0, 0.0, 0.3), 0.0), 8: ((0.0, 0.0, 0.65), 0.0)}


def check_failed_reconstruction_is_not_cached(scene, name, expected_vertices):
    """A frame is only cached if its reconstruction succeeded, on a frame change and when a setting is changed"""
    props = scene.splashsurf_studio
    cache = common.addon_module("cache")
    data_obj = bpy.data.objects[name]
    settings = data_obj.render_reconstruction_properties  # used for the cache
    cube_size = settings.cube_size

    def is_cached():
        return cache.find(5, data_obj) is not None

    def check_cached(label):
        mesh = common.entry_for(data_obj).surface_pointer.data
        REC.check(f"failed cached frame: {label}", is_cached() and mesh.cached and len(mesh.vertices) == expected_vertices, f"{len(mesh.vertices)} vs {expected_vertices}")

    bpy.context.view_layer.objects.active = data_obj
    scene.frame_set(4)
    settings.cube_size = 0.0
    props.cached_frames.add().frame = 5
    scene.frame_set(5)
    REC.check("failed cached frame: error logged", [e.obj for e in props.errors] == [name], [e.error for e in props.errors])
    REC.check("failed cached frame: surface of the previous frame not cached", not is_cached())
    settings.cube_size = cube_size
    scene.frame_set(4)
    scene.frame_set(5)
    check_cached("reconstructed and cached after fixing the settings")

    # The same if the settings are changed while the cached frame is shown (switched off in the scene)
    props.update_on_change = True
    settings.cube_size = 0.0
    REC.check("failed cached frame: removed from the cache by a change that fails", not is_cached())
    settings.cube_size = cube_size
    check_cached("cached again after changing the settings back")
    props.update_on_change = False

    props.selected_cached_frame_index = len(props.cached_frames) - 1
    bpy.ops.splashsurf_studio.remove_frame()
    bpy.ops.splashsurf_studio.clear_errors()


def run_sequence():
    scene = bpy.context.scene
    name = "DropSequence"
    props = scene.splashsurf_studio
    REC.check("Sequence Loader handler runs before the add-on", bpy.app.handlers.frame_change_post[0].__name__ == "update_obj", [h.__name__ for h in bpy.app.handlers.frame_change_post])

    in_order = {}
    for frame in range(1, 9):
        scene.frame_set(frame)
        stats = REC.step(f"viewport_{frame}")
        entry = entries_by_name(stats)[name]
        s = entry["surface"]
        in_order[frame] = s
        REC.check(f"frame {frame}: sequence file loaded", entry["input"].get("sequence_file") == f"drop_{frame:04d}.vtk", entry["input"].get("sequence_file"))
        REC.check(f"frame {frame}: particle count", entry["input"]["particles"] == SEQUENCE_COUNTS[frame], entry["input"]["particles"])
        if check_surface_basics(f"{name} frame {frame}", s, ["DropSpeed"], target=name):
            cached = frame in (3, 6)
            REC.check(f"frame {frame}: cached frame uses cache", s["mesh_cached"] == cached, s["mesh_cached"])
            # Cached frames are generated with the render settings
            check_normals(f"{name} frame {frame}", s, custom=cached)
            check_interpolated(f"{name} frame {frame}", s, SEQUENCE_ATTRIBUTES)
            REC.check(f"frame {frame}: speed attribute reaches 1 (falling drop)", s["attributes"]["bseq_speed"]["max"] > 0.9, s["attributes"]["bseq_speed"]["max"])
            check_surface_follows_input(f"{name} frame {frame}", entry, 0.1)
            check_world(f"{name} frame {frame}", entry, keyframed_matrix(SEQUENCE_INPUT_KEYS, frame), offset=keyframed_matrix(SEQUENCE_SURFACE_KEYS, frame))
        REC.check(f"frame {frame}: no errors", stats["errors"] == [], stats["errors"])
    hashes = [in_order[f]["positions_hash"] for f in range(1, 9) if in_order[f]]
    REC.check("surface changes every frame", len(set(hashes)) == 8, hashes)
    cached_frames = sorted(int(k) for k in common.scene_stats(scene)["cached_meshes"])
    REC.check("frames 3 and 6 cached", cached_frames == [3, 6], cached_frames)

    for frame in (5, 2, 7, 3, 6, 3):
        scene.frame_set(frame)
        stats = REC.step(f"out_of_order_{frame}")
        s = surface(stats, name)
        check_world(f"out of order frame {frame}", entries_by_name(stats)[name], keyframed_matrix(SEQUENCE_INPUT_KEYS, frame), offset=keyframed_matrix(SEQUENCE_SURFACE_KEYS, frame))
        ref = in_order[frame]
        if s is None or ref is None:
            REC.check(f"out of order frame {frame}: surface exists", False)
            continue
        same_size = s["vertices"] == ref["vertices"] and s["faces"] == ref["faces"]
        REC.check(f"out of order frame {frame}: same surface as in order", same_size and np.allclose(s["bbox"], ref["bbox"], atol=1e-4), f"{s['vertices']} vs {ref['vertices']}")
        if frame in (3, 6):
            REC.check(f"out of order frame {frame}: same cached mesh", s["mesh"] == ref["mesh"] and s["positions_hash"] == ref["positions_hash"], (s["mesh"], ref["mesh"]))
        REC.check(f"out of order frame {frame}: materials kept", s["materials"] == ["DropSpeed"], s["materials"])

    props.use_cache_during_render = True
    rendered = render("render_cached", list(range(1, 9)))
    for frame in range(1, 9):
        rs = surface(rendered[frame], name) if frame in rendered else None
        if not REC.check(f"render frame {frame}: surface rendered", rs is not None):
            continue
        REC.check(f"render frame {frame}: materials kept", rs["materials"] == ["DropSpeed"], rs["materials"])
        check_world(f"render frame {frame}", entries_by_name(rendered[frame])[name], keyframed_matrix(SEQUENCE_INPUT_KEYS, frame), offset=keyframed_matrix(SEQUENCE_SURFACE_KEYS, frame))
        check_normals(f"{name} render frame {frame}", rs, custom=True)
        check_interpolated(f"{name} render frame {frame}", rs, SEQUENCE_ATTRIBUTES)
        if frame in (3, 6):
            REC.check(f"render frame {frame}: cached mesh used", rs["mesh"] == in_order[frame]["mesh"] and rs["positions_hash"] == in_order[frame]["positions_hash"], rs["mesh"])
        else:
            REC.check(f"render frame {frame}: render settings (finer than viewport)", rs["vertices"] > 1.5 * in_order[frame]["vertices"], f"{rs['vertices']} vs {in_order[frame]['vertices']}")

    render_vertices = {f: surface(rendered[f], name)["vertices"] for f in rendered if surface(rendered[f], name)}

    props.use_cache_during_render = False
    rendered = render("render_uncached", [3])
    rs = surface(rendered[3], name) if 3 in rendered else None
    if REC.check("render without cache: surface rendered", rs is not None):
        REC.check("render without cache: not the cached mesh", not rs["mesh_cached"], rs["mesh"])
        cached = in_order[3]
        REC.check("render without cache: same result as the cached render settings", rs["vertices"] == cached["vertices"] and np.allclose(rs["bbox"], cached["bbox"], atol=1e-4), f"{rs['vertices']} vs {cached['vertices']}")
        REC.check("render without cache: materials kept", rs["materials"] == ["DropSpeed"], rs["materials"])

    scene.frame_set(3)
    s = surface(REC.step("viewport_3_after_render"), name)
    REC.check("viewport after render: cached frame still cached", s and s["mesh"] == in_order[3]["mesh"], s and s["mesh"])
    scene.frame_set(4)
    s = surface(REC.step("viewport_4_after_render"), name)
    REC.check("viewport after render: viewport settings again", s and s["vertices"] == in_order[4]["vertices"] and not s["has_custom_normals"], s and s["vertices"])
    REC.check("viewport after render: materials kept", s and s["materials"] == ["DropSpeed"], s and s["materials"])

    # "Match Transforms" off: the surface only has its own (keyframed) transform
    props.match_all_transforms = False
    for frame in (2, 7):
        scene.frame_set(frame)
        entry = entries_by_name(REC.step(f"match_transforms_off_{frame}"))[name]
        s = entry["surface"]
        if not REC.check(f"Match Transforms off, frame {frame}: surface exists", s is not None):
            continue
        REC.check(f"Match Transforms off, frame {frame}: no constraint", s["constraints"] == [], s["constraints"])
        location, expected = np.array(s["matrix_world"])[:3, 3], keyframed_matrix(SEQUENCE_SURFACE_KEYS, frame)[:3, 3]
        REC.check(f"Match Transforms off, frame {frame}: surface at its own keyframed location", np.allclose(location, expected, atol=1e-4), (location.tolist(), expected.tolist()))
        check_surface_follows_input(f"Match Transforms off, frame {frame}", entry, 0.1)
        REC.check(f"Match Transforms off, frame {frame}: materials kept", s["materials"] == ["DropSpeed"], s["materials"])
    props.match_all_transforms = True
    scene.frame_set(5)
    entry = entries_by_name(REC.step("match_transforms_on_again"))[name]
    if REC.check("Match Transforms on again: surface exists", entry["surface"] is not None):
        REC.check("Match Transforms on again: one constraint", entry["surface"]["constraints"] == match_constraint(name), entry["surface"]["constraints"])
        check_world("Match Transforms on again", entry, keyframed_matrix(SEQUENCE_INPUT_KEYS, 5), offset=keyframed_matrix(SEQUENCE_SURFACE_KEYS, 5))

    check_failed_reconstruction_is_not_cached(scene, name, render_vertices[5])

    # Motion blur: Blender evaluates subframes around each rendered frame (frame 6 is cached, frame 5 before it is not)
    scene.render.use_motion_blur = True
    first_event = len(REC.events)
    rendered = render("motion_blur", [4, 6])
    scene.render.use_motion_blur = False
    events = [e for e in REC.events[first_event:] if e["event"] == "frame_change_post" and e["rendering"]]
    subframes = sorted({(e["frame"], e["subframe"]) for e in events})
    REC.note(f"motion blur render of frames 4 and 6 evaluated the (frame, subframe) pairs {subframes}")
    for frame in (4, 6):
        rs = surface(rendered[frame], name) if frame in rendered else None
        if not REC.check(f"motion blur frame {frame}: surface rendered", rs is not None):
            continue
        REC.check(f"motion blur frame {frame}: surface of the frame (render settings)", rs["vertices"] == render_vertices.get(frame), f"{rs['vertices']} vs {render_vertices.get(frame)}")
        check_world(f"motion blur frame {frame}", entries_by_name(rendered[frame])[name], keyframed_matrix(SEQUENCE_INPUT_KEYS, frame), offset=keyframed_matrix(SEQUENCE_SURFACE_KEYS, frame))
        REC.check(f"motion blur frame {frame}: materials kept", rs["materials"] == ["DropSpeed"], rs["materials"])
        # Rebuilding the surface at subframes multiplies the reconstruction time and changes the topology within the
        # shutter time (the particles of a subframe before the frame belong to the previous file of the sequence)
        counts = sorted({e["surface_vertices"][name] for e in events if frame - 1 < e["frame"] + e["subframe"] < frame + 1})
        REC.check(f"motion blur frame {frame}: surface not rebuilt at subframes", len(counts) == 1, f"vertex counts within the shutter: {counts}")

    run_motion_blur_velocity(scene, name)


def run_motion_blur_velocity(scene, name):
    """Motion blur of the fluid in Cycles: the streak of the falling drop has to match its motion between frames

    The drop moves by 0.1 per frame but has a velocity of 1 per second, i.e. the simulation has 10 frames per second.
    Changes the scene (render engine, camera, keyframes), so this has to be the last part of the scenario.
    """
    from mathutils import Matrix
    entry = common.entry_for(bpy.data.objects[name])
    obj, surf = entry.data_pointer, entry.surface_pointer
    # Only the motion of the fluid: no transforms, only the surface is rendered
    surf.animation_data_clear()
    surf.matrix_basis = Matrix()
    obj.animation_data.action = None
    obj.matrix_basis = Matrix()
    for other in scene.objects:
        if other.type == "MESH" and other != surf:
            other.hide_render = True
    r = scene.render
    r.engine, r.film_transparent, r.motion_blur_shutter = "CYCLES", True, 1.0
    r.resolution_x, r.resolution_y, r.resolution_percentage = 200, 200, 100
    scene.cycles.device, scene.cycles.samples, scene.cycles.use_denoising = "CPU", 128, False
    scene.cycles.pixel_filter_type = "BOX"
    scene.camera.animation_data_clear()
    scene.camera.constraints.clear()
    scene.camera.parent = None
    scene.camera.data.type, scene.camera.data.ortho_scale = "ORTHO", 0.5
    scene.splashsurf_studio.use_cache_during_render = True

    def drop_height(label, frame, blur=True):
        """Height of the drop in the render and the attributes of the rendered surface"""
        z = 0.95 - 0.1 * (frame - 1)
        scene.camera.matrix_world = Matrix.Translation((0.15, -4.0, z)) @ Matrix.Rotation(np.pi / 2, 4, "X")
        r.use_motion_blur = blur
        scene.frame_set(frame)
        r.filepath = os.path.join(REC.out_dir, "streak", f"{label}_{frame}.png")
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(r.filepath, check_existing=False)
        alpha = np.array(image.pixels[:]).reshape(200, 200, 4)[:, :, 3]
        bpy.data.images.remove(image)
        rows = np.nonzero(alpha[:, 98:102].max(axis=1) > 0.004)[0]
        return (rows.max() + 1 - rows.min()) * 0.5 / 200 if len(rows) else 0.0

    def vectors(attr):
        data = np.empty(3 * len(surf.data.vertices), np.float32)
        surf.data.attributes[attr].data.foreach_get("vector", data)
        return data

    frames = {2: "uncached", 3: "cached"}
    sharp = {frame: drop_height("off", frame, blur=False) for frame in frames}
    for frame, kind in frames.items():
        streak = drop_height("no_velocity", frame) - sharp[frame]
        REC.check(f"motion blur of the fluid ({kind}): none without a velocity attribute", abs(streak) < 0.005, f"{streak:.4f}")

    obj.splashsurf_velocity_attribute = "bseq_velocity"
    for label, use_fps, expected in (("scene_fps", False, 1.0 / 24.0), ("simulation_fps", True, 0.1)):
        obj.splashsurf_use_simulation_fps = use_fps
        obj.splashsurf_simulation_fps = 10.0
        assert bpy.ops.splashsurf_studio.regenerate_cache() == {"FINISHED"}
        for frame, kind in frames.items():
            streak = drop_height(label, frame) - sharp[frame]
            REC.check(f"motion blur of the fluid ({kind}, {label}): streak matches the motion", abs(streak - expected) < 0.15 * expected + 0.0025, f"{streak:.4f} vs {expected:.4f}")
            REC.check(f"motion blur of the fluid ({kind}, {label}): cached mesh", surf.data.cached == (kind == "cached"), surf.data.cached)
            ok = np.allclose(vectors("velocity"), vectors("bseq_velocity") * expected * 24.0, atol=1e-5)
            REC.check(f"motion blur of the fluid ({kind}, {label}): scaled velocity next to the original attribute", ok)

    # The source does not have to be selected for interpolation
    for attr in obj.viewport_reconstruction_properties.attributes:
        attr.interpolate = False
    scene.frame_set(4)
    names = set(surf.data.attributes.keys())
    REC.check("motion blur of the fluid: source not kept on the surface if not selected", "velocity" in names and "bseq_velocity" not in names, sorted(names))
    for source in ("bseq_speed", "missing"):
        obj.splashsurf_velocity_attribute = source
        scene.frame_set(5)
        names = set(surf.data.attributes.keys())
        REC.check(f"motion blur of the fluid: unusable attribute '{source}' skipped", len(surf.data.vertices) > 0 and "velocity" not in names, sorted(names))
        problem = common.addon_module("utils").velocity_attribute_problem(bpy.context, obj)
        REC.check(f"motion blur of the fluid: unusable attribute '{source}' reported in the panel", problem is not None, problem)


def run_multi_object():
    scene = bpy.context.scene
    mark_surfaces()
    scene.frame_set(1)
    stats = REC.step("viewport")
    entries = entries_by_name(stats)
    check_updated("viewport", stats, ["Knot", "Hilbert", "BunnyArray", "CubeEmptyAabb"])
    knot, hilbert, bunny = entries["Knot"]["surface"], entries["Hilbert"]["surface"], entries["BunnyArray"]["surface"]

    if check_surface_basics("Knot", knot, ["KnotColor"]):
        REC.check("Knot: mesh AABB clamps the surface (x <= 0.4)", knot["bbox"][1][0] <= 0.4 + 1e-4, knot["bbox"])
        REC.check("Knot: mesh AABB cuts the surface (x reaches 0.4)", knot["bbox"][1][0] >= 0.4 - 1e-3, knot["bbox"])
    if check_surface_basics("Hilbert", hilbert, ["HilbertColor"]):
        check_normals("Hilbert", hilbert, custom=True)
        REC.check("Hilbert: INT attribute not interpolated", "id" not in hilbert["attributes"], list(hilbert["attributes"]))
        REC.check("Hilbert: smoothing weights in the output", any("weight" in a.lower() or a == "sw" for a in hilbert["attributes"]), list(hilbert["attributes"]))
        check_surface_follows_input("Hilbert", entries["Hilbert"], 0.1)
    REC.check("BunnyArray: array modifier doubles the particles", entries["BunnyArray"]["input"]["evaluated_particles"] == 2 * 7706, entries["BunnyArray"]["input"]["evaluated_particles"])
    if REC.check("BunnyArray: surface with interpolated attribute despite the modifier", bunny is not None and bunny["vertices"] > 0 and MARKER not in bunny["attributes"], stats["errors"]):
        check_interpolated("BunnyArray", bunny, {"velocity": (-10, 10)})
        check_surface_follows_input("BunnyArray", entries["BunnyArray"], 0.1)
    REC.check("CubeGenerateOff: no surface", entries["CubeGenerateOff"]["surface"] is None, entries["CubeGenerateOff"]["surface"])
    empty = entries["CubeEmptyAabb"]["surface"]
    REC.check("CubeEmptyAabb: empty surface", empty is not None and empty["vertices"] == 0, empty and empty["vertices"])
    error_objects = [e[0] for e in stats["errors"]]
    REC.check("errors: only expected objects", set(error_objects) <= {"CubeEmptyAabb"}, stats["errors"])

    # An exception for one object (injected for the first registered object) is logged and the others are updated
    updater = common.addon_module("updater")
    original = updater.update_reconstruction

    def failing_update(scene, entry, use_render_props):
        if entry.data_pointer.name == "Knot":
            raise RuntimeError("injected test failure")
        return original(scene, entry, use_render_props)

    updater.update_reconstruction = failing_update
    try:
        mark_surfaces()
        scene.frame_set(1)
        injected = REC.step("injected_failure")
    finally:
        updater.update_reconstruction = original
    REC.check("injected failure: error logged for the object", ["Knot", "RuntimeError: injected test failure"] in [list(e) for e in injected["errors"]], injected["errors"])
    check_updated("injected failure", injected, ["Hilbert", "BunnyArray", "CubeEmptyAabb"])

    still = render("still")
    rs = still.get(1)
    REC.check("still render: all surfaces rendered", rs is not None and all(surface(rs, n) is not None for n in ("Knot", "Hilbert")))

    # Property round trips: Copy to Render and the CLI string
    utils = common.addon_module("utils")
    knot_obj, cube_obj = bpy.data.objects["Knot"], bpy.data.objects["CubeGenerateOff"]
    source = knot_obj.viewport_reconstruction_properties
    nondefault = {
        "particle_radius": 0.03,
        "rest_density": 997.0,
        "cube_size": 0.8,
        "smoothing_length": 2.5,
        "iso_surface_threshold": 0.55,
        "output_smoothing_weights": True,
        "mesh_smoothing_weights_normalization": 13.0,
        "mesh_smoothing_iters": 7,
        "normals_smoothing_iters": 3,
        "compute_normals": True,
        "sph_normals": True,
        "set_split_normals": True,
        "mesh_cleanup": False,
        "mesh_cleanup_limit_snapping_distance": True,
        "mesh_cleanup_snapping_distance": 0.4,
        "subdomain_grid": False,
        "subdomain_grid_auto_disable": False,
        "subdomain_num_cubes_per_dim": 32,
        "particle_aabb": True,
        "particle_aabb_min": (-3.0, -2.0, -1.0),
        "particle_aabb_max": (1.0, 2.0, 3.0),
        "mesh_aabb": True,
        "mesh_aabb_min": (-1.5, -1.5, -1.5),
        "mesh_aabb_max": (0.4, 2.0, 2.0),
        "mesh_aabb_clamp_vertices": True,
    }
    saved = props_dict(source)
    missing = set(props_dict(source)) - set(nondefault) - {"interpolate"}
    REC.check("property test covers all reconstruction properties", not missing, sorted(missing))
    for key, value in nondefault.items():
        setattr(source, key, value)
    expected = props_dict(source)

    bpy.context.view_layer.objects.active = knot_obj
    render_before = props_dict(knot_obj.render_reconstruction_properties)
    # Different values in the target, such that every property that is not copied shows up
    for key, value in nondefault.items():
        if isinstance(value, bool):
            other = not value
        elif isinstance(value, tuple):
            other = tuple(v + 0.25 for v in value)
        else:
            other = value + 1
        setattr(knot_obj.render_reconstruction_properties, key, other)
    bpy.ops.splashsurf_studio.copy_to_render()
    REC.check("Copy to Render copies all properties", not differing(expected, props_dict(knot_obj.render_reconstruction_properties)), differing(expected, props_dict(knot_obj.render_reconstruction_properties)))
    REC.check("Copy to Render keeps the type", knot_obj.render_reconstruction_properties.type == "RENDER", knot_obj.render_reconstruction_properties.type)

    cli = utils.props_to_cli_string(source)
    REC.events.append({"event": "cli_string", "value": cli})
    target = cube_obj.viewport_reconstruction_properties
    utils.args_to_props(utils.get_args_from_cli_string(cli), target)
    REC.check("CLI string round trip keeps all properties", not differing(expected, props_dict(target)), differing(expected, props_dict(target)))

    # Restore the original properties to not affect the reloaded scene
    for key in nondefault:
        setattr(source, key, saved[key])
    for key, value in render_before.items():
        if key != "interpolate":
            setattr(knot_obj.render_reconstruction_properties, key, value)

    # "Match Transforms" per object: switching it off for one object keeps the constraints of the others
    props = scene.splashsurf_studio
    knot_entry = common.entry_for(bpy.data.objects["Knot"])
    knot_entry.match_transforms = False
    scene.frame_set(1)
    entries = entries_by_name(REC.step("match_transforms_knot_off"))
    REC.check("Knot Match Transforms off: no constraint", entries["Knot"]["surface"]["constraints"] == [], entries["Knot"]["surface"]["constraints"])
    REC.check("Knot Match Transforms off: Hilbert keeps its constraint", entries["Hilbert"]["surface"]["constraints"] == match_constraint("Hilbert"), entries["Hilbert"]["surface"]["constraints"])
    REC.check("Knot Match Transforms off: setting of all objects is off", not props.match_all_transforms)
    knot_entry.match_transforms = True
    REC.check("Knot Match Transforms on again: constraint", common.entry_for(bpy.data.objects["Knot"]).surface_pointer.constraints[0].mix_mode == "BEFORE_FULL")
    REC.check("Knot Match Transforms on again: setting of all objects is on", props.match_all_transforms)
    # A constraint of an older version (mix mode "Replace") counts as matching and is kept
    hilbert_entry = common.entry_for(bpy.data.objects["Hilbert"])
    hilbert_entry.surface_pointer.constraints[0].mix_mode = "REPLACE"
    REC.check("old constraint: Hilbert matches transforms", hilbert_entry.match_transforms)
    props.match_all_transforms = True
    REC.check("old constraint: kept by the setting of all objects", [c.mix_mode for c in hilbert_entry.surface_pointer.constraints] == ["REPLACE"], [c.mix_mode for c in hilbert_entry.surface_pointer.constraints])
    hilbert_entry.surface_pointer.constraints[0].mix_mode = "BEFORE_FULL"
    # The setting of an object without a surface is kept for when the surface is created
    cube_entry = common.entry_for(bpy.data.objects["CubeGenerateOff"])
    cube_entry.match_transforms = False
    REC.check("no surface: setting stored", not cube_entry.match_transforms and not props.match_all_transforms)
    cube_entry.match_transforms = True
    # Switched off for the Knot again, to check that it is kept in the saved file
    knot_entry.match_transforms = False

    # The list selection follows the active object (input or surface), selecting an entry activates its input
    names = [e.data_pointer.name for e in props.data_objs]
    bpy.context.view_layer.objects.active = common.entry_for(bpy.data.objects["Hilbert"]).surface_pointer
    REC.check("list follows the active surface", props.selected_data_obj_index == names.index("Hilbert"), props.selected_data_obj_index)
    bpy.context.view_layer.objects.active = bpy.data.objects["BunnyArray"]
    REC.check("list follows the active input", props.selected_data_obj_index == names.index("BunnyArray"), props.selected_data_obj_index)
    props.selected_data_obj_index = names.index("Knot")
    selected = sorted(o.name for o in bpy.context.view_layer.objects.selected)
    REC.check("selecting an entry activates its input", bpy.context.view_layer.objects.active.name == "Knot" and selected == ["Knot"], (bpy.context.view_layer.objects.active.name, selected))
    bpy.context.view_layer.objects.active = bpy.data.objects["Camera"]
    REC.check("no entry for an unregistered active object", props.selected_data_obj_index == -1, props.selected_data_obj_index)
    REC.check("unregister not possible without a selected entry", not bpy.ops.splashsurf_studio.unregister.poll())

    # Panel helpers: the particle count of an input (after modifiers) and why the active object cannot be added
    utils = common.addon_module("utils")
    depsgraph = bpy.context.evaluated_depsgraph_get()
    count = utils.evaluated_particle_count(bpy.context, bpy.data.objects["BunnyArray"])
    REC.check("particle count of the input after modifiers", count == (2 * 7706, 0), count)
    problem = utils.registration_problem(bpy.context)
    REC.check("camera cannot be added: not a mesh", problem is not None and "not a mesh" in problem and not bpy.ops.splashsurf_studio.register.poll(), problem)
    bpy.context.view_layer.objects.active = common.entry_for(bpy.data.objects["Knot"]).surface_pointer
    problem = utils.registration_problem(bpy.context)
    REC.check("surface cannot be added", problem == f"'{bpy.context.view_layer.objects.active.name}' is the surface of 'Knot'", problem)
    bpy.context.view_layer.objects.active = bpy.data.objects["Knot"]
    REC.check("input cannot be added twice", utils.registration_problem(bpy.context) == "'Knot' is already added", utils.registration_problem(bpy.context))
    plain = bpy.data.objects.new("Unregistered", bpy.data.meshes.new("Unregistered"))
    scene.collection.objects.link(plain)
    bpy.context.view_layer.objects.active = plain
    REC.check("an unregistered mesh can be added", utils.registration_problem(bpy.context) is None and bpy.ops.splashsurf_studio.register.poll(), utils.registration_problem(bpy.context))
    bpy.data.objects.remove(plain)

    run_point_inputs(scene, utils)
    run_colors(scene)
    run_moving_input(scene, utils)

    # Saving and reopening the file keeps the setup working
    # Next to the scene (not in the results, which become the references)
    path = os.path.join(os.path.dirname(bpy.data.filepath), "multi_object_saved.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
    bpy.ops.wm.open_mainfile(filepath=path)
    scene = bpy.context.scene
    REC.check("reopened file: frame change handler registered", "generate_mesh" in [h.__name__ for h in bpy.app.handlers.frame_change_post])
    install_probes()
    mark_surfaces()
    scene.frame_set(1)
    reopened_stats = REC.step("reopened")
    check_updated("reopened file", reopened_stats, ["Knot", "Hilbert"])
    reopened = entries_by_name(reopened_stats)
    REC.check("reopened file: Knot without constraint", reopened["Knot"]["surface"]["constraints"] == [], reopened["Knot"]["surface"]["constraints"])
    REC.check("reopened file: Hilbert with constraint", reopened["Hilbert"]["surface"]["constraints"] == match_constraint("Hilbert"), reopened["Hilbert"]["surface"]["constraints"])
    for name, before in (("Knot", knot), ("Hilbert", hilbert)):
        s = reopened[name]["surface"]
        REC.check(f"reopened file: {name} surface unchanged", s is not None and before is not None and s["vertices"] == before["vertices"], s and s["vertices"])
        REC.check(f"reopened file: {name} materials kept", s is not None and s["materials"] == [f"{name}Color"], s and s["materials"])

    # Deleting a surface object (like the user would) regenerates it on the next frame change
    hilbert_surface = common.entry_for(bpy.data.objects["Hilbert"]).surface_pointer
    bpy.ops.object.select_all(action="DESELECT")
    hilbert_surface.select_set(True)
    bpy.context.view_layer.objects.active = hilbert_surface
    bpy.ops.object.delete()
    scene.frame_set(1)
    s = surface(REC.step("after_delete"), "Hilbert")
    if REC.check("deleted surface object regenerated", s is not None and s["vertices"] == reopened['Hilbert']['surface']['vertices'], s and s["vertices"]):
        REC.check("regenerated surface: Copy Transforms constraint", s["constraints"] == match_constraint("Hilbert"), s["constraints"])
        REC.note(f"regenerated surface after deleting the surface object has the materials {s['materials']} (before: ['HilbertColor'])")
        REC.check("regenerated surface: in the scene", s["object"] in scene.objects, s["object"])


def points_and_grid_tree(name):
    """Geometry Nodes: the input vertices as points (with their attributes) and a separate 3 x 3 grid mesh at z = 5"""
    tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
    tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, links = tree.nodes, tree.links
    group_in, group_out = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")
    to_points = nodes.new("GeometryNodeMeshToPoints")
    links.new(group_in.outputs[0], to_points.inputs["Mesh"])
    grid = nodes.new("GeometryNodeMeshGrid")
    grid.inputs["Vertices X"].default_value = 3
    grid.inputs["Vertices Y"].default_value = 3
    move = nodes.new("GeometryNodeTransform")
    move.inputs["Translation"].default_value = (0.0, 0.0, 5.0)
    links.new(grid.outputs[0], move.inputs["Geometry"])
    join = nodes.new("GeometryNodeJoinGeometry")
    links.new(move.outputs[0], join.inputs[0])
    links.new(to_points.outputs[0], join.inputs[0])
    links.new(join.outputs[0], group_out.inputs[0])
    return tree


def hide_other_objects(scene, visible):
    """Hides all other objects in renders (e.g. the ground, as its shadows vary between runs), returns them"""
    hidden = [o for o in scene.objects if o not in visible and o.type not in ("CAMERA", "LIGHT") and not o.hide_render]
    for o in hidden:
        o.hide_render = True
    return hidden


def run_moving_input(scene, utils):
    """Renders of an input that is moved by Geometry Nodes, visible and hidden: the surface has to be the one of the frame

    The particles are at x = frame. The position is measured in the renders, because the surface can be right after a
    render although the rendered one was not. Every frame is rendered separately, i.e. it is the first one of a render.
    """
    points, _ = common.read_particles("cube_2366_particles.vtk")
    points = np.asarray(points, dtype=np.float32)
    points -= (points.min(axis=0) + points.max(axis=0)) / 2
    obj = common.particle_object(scene, "MovingPoints", points)
    obj.location = (0.0, -20.0, 0.0)  # away from the other objects

    tree = bpy.data.node_groups.new("MoveWithFrame", "GeometryNodeTree")
    tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, links = tree.nodes, tree.links
    group_in, group_out = nodes.new("NodeGroupInput"), nodes.new("NodeGroupOutput")
    to_points, move = nodes.new("GeometryNodeMeshToPoints"), nodes.new("GeometryNodeSetPosition")
    time, offset = nodes.new("GeometryNodeInputSceneTime"), nodes.new("ShaderNodeCombineXYZ")
    links.new(time.outputs["Frame"], offset.inputs["X"])
    links.new(group_in.outputs[0], to_points.inputs["Mesh"])
    # Blender renders the points as spheres, which must not cover the surface
    to_points.inputs["Radius"].default_value = 0.001
    links.new(to_points.outputs[0], move.inputs["Geometry"])
    links.new(offset.outputs[0], move.inputs["Offset"])
    links.new(move.outputs[0], group_out.inputs[0])
    obj.modifiers.new("MoveWithFrame", "NODES").node_group = tree
    bpy.context.view_layer.update()
    common.register_object(obj, viewport=common.CUBE_SETTINGS, render=common.CUBE_SETTINGS)
    scene.frame_set(1)
    surf = common.entry_for(obj).surface_pointer
    if not REC.check("moving input: surface exists", surf is not None):
        return
    # A color that no other object has
    material = common.color_attribute_material("Magenta", "")
    emission = next(n for n in material.node_tree.nodes if n.type == "EMISSION")
    material.node_tree.links.remove(emission.inputs["Color"].links[0])
    emission.inputs["Color"].default_value = (1.0, 0.0, 1.0, 1.0)
    surf.data.materials.append(material)

    width = 12.0
    camera_data = bpy.data.cameras.new("MovingCamera")
    camera_data.type, camera_data.ortho_scale = "ORTHO", width
    camera = bpy.data.objects.new("MovingCamera", camera_data)
    camera.location = (5.0, -20.0, 10.0)
    scene.collection.objects.link(camera)
    old_camera, old_transform = scene.camera, scene.view_settings.view_transform
    scene.camera, scene.view_settings.view_transform = camera, "Standard"
    # Only this input: the update of a surface makes Blender evaluate the inputs of the following objects again
    others = [e for e in scene.splashsurf_studio.data_objs if e.data_pointer != obj and e.generate]
    for e in others:
        e.generate = False
    hidden = hide_other_objects(scene, (obj, surf))
    for label, frame, hide_render, hide_eye in (("visible", 3, False, False), ("camera_icon", 5, True, False), ("eye_icon", 7, False, True), ("both_icons", 9, True, True)):
        obj.hide_render = hide_render
        obj.hide_set(hide_eye)
        scene.frame_set(1)
        render(f"moving_{label}", [frame])
        image = bpy.data.images.load(os.path.join(REC.out_dir, f"moving_{label}_{frame:04d}.png"), check_existing=False)
        w, h = image.size
        pixels = np.array(image.pixels[:]).reshape(h, w, 4)
        bpy.data.images.remove(image)
        columns = np.nonzero((pixels[:, :, 0] > 0.9) & (pixels[:, :, 1] < 0.1) & (pixels[:, :, 2] > 0.9))[1]
        if REC.check(f"moving input ({label}): surface visible", len(columns) > 500, f"{len(columns)} pixels"):
            x = (columns.mean() + 0.5 - w / 2) * width / w + 5.0
            REC.check(f"moving input ({label}): surface of the rendered frame", abs(x - frame) < 0.1, f"x = {x} in frame {frame}")
    for e in others:
        e.generate = True
    for o in hidden:
        o.hide_render = False
    scene.camera, scene.view_settings.view_transform = old_camera, old_transform
    bpy.data.objects.remove(camera)
    obj.hide_render = False
    obj.hide_set(False)

    # Blender does not evaluate objects that are disabled in viewports: a clear error instead of an exception
    errors = scene.splashsurf_studio.errors
    before = len(errors)
    obj.hide_viewport = True
    scene.frame_set(2)
    new = [(e.obj, e.error) for e in list(errors)[before:]]
    REC.check("input disabled in viewports: clear error", len(new) == 1 and new[0][0] == obj.name and "disabled in viewports" in new[0][1], new)
    obj.hide_viewport = False
    bpy.ops.splashsurf_studio.clear_errors()
    scene.frame_set(1)
    REC.check("input enabled in viewports again: no error", len(errors) == 0, [e.error for e in errors])


def run_colors(scene):
    """Interpolation of color attributes on the vertices of a mesh and on the points of a point cloud object"""
    points, _ = common.read_particles("cube_2366_particles.vtk")
    points = np.asarray(points, dtype=np.float32)
    n = len(points)
    lo, size = points[:, 0].min(), np.ptp(points[:, 0])
    # A gradient along x with constant alpha, a gradient with varying alpha and a constant sRGB byte color
    x = (points[:, 0] - lo) / size
    gradient = np.stack([x, 1.0 - x, np.full(n, 0.25), np.full(n, 0.5)], axis=1).astype(np.float32)
    fading = np.stack([x, np.zeros(n), np.ones(n), x], axis=1).astype(np.float32)
    srgb = np.tile(np.float32([0.5, 1.0, 0.0, 1.0]), (n, 1))
    names = ("gradient", "fading", "byte")

    mesh_object = common.particle_object(scene, "ColorMesh", points, {"height": x})
    cloud_object = bpy.data.objects.new("ColorPoints", common.new_point_cloud("ColorPoints", points))
    scene.collection.objects.link(cloud_object)

    for i, obj in enumerate((mesh_object, cloud_object)):
        obj.location = (5.0, 2.0 * i, 0.0)
        for name, values in (("gradient", gradient), ("fading", fading)):
            obj.data.attributes.new(name, "FLOAT_COLOR", "POINT").data.foreach_set("color", values.ravel())
        obj.data.attributes.new("byte", "BYTE_COLOR", "POINT").data.foreach_set("color_srgb", srgb.ravel())
        bpy.context.view_layer.update()
        common.register_object(obj, viewport=common.CUBE_SETTINGS, render=common.CUBE_SETTINGS, interpolate=names)
        offered = attribute_names(obj)
        REC.check(f"colors ({obj.name}): offered for interpolation", set(names) <= set(offered), offered)
        scene.frame_set(2)
        scene.frame_set(1)
        surf = common.entry_for(obj).surface_pointer
        if not REC.check(f"colors ({obj.name}): surface exists", surf is not None and len(surf.data.vertices) > 0):
            continue
        attributes = surf.data.attributes
        types = {name: (attributes[name].data_type, attributes[name].domain) if name in attributes else None for name in names}
        if not REC.check(f"colors ({obj.name}): float colors on the points of the surface", all(t == ("FLOAT_COLOR", "POINT") for t in types.values()), types):
            continue
        REC.check(f"colors ({obj.name}): no separate alpha attribute left", not any("alpha" in name for name in attributes.keys()), attributes.keys())
        REC.check(f"colors ({obj.name}): active color set", attributes.active_color_name in names, attributes.active_color_name)

        count = len(surf.data.vertices)
        colors = {name: np.empty(4 * count, np.float32) for name in names}
        for name in names:
            attributes[name].data.foreach_get("color", colors[name])
            colors[name] = colors[name].reshape(-1, 4)
        position = np.empty(3 * count, np.float32)
        attributes["position"].data.foreach_get("vector", position)
        vertex_x = np.clip((position.reshape(-1, 3)[:, 0] - lo) / size, 0.0, 1.0)

        g, f, b = colors["gradient"], colors["fading"], colors["byte"]
        error = float(np.abs(g[:, 0] - vertex_x).max())
        # The kernel averages over its support (0.1), so the values deviate at the ends of the gradient
        REC.check(f"colors ({obj.name}): red follows the gradient along x", error < 0.1, f"max deviation {error:.4f}")
        REC.check(f"colors ({obj.name}): components not mixed up", np.allclose(g[:, 0] + g[:, 1], 1.0, atol=1e-4) and np.allclose(g[:, 2], 0.25, atol=1e-4))
        REC.check(f"colors ({obj.name}): constant alpha kept", bool(np.all(g[:, 3] == 0.5)), (float(g[:, 3].min()), float(g[:, 3].max())))
        REC.check(f"colors ({obj.name}): varying alpha interpolated like the other components", np.allclose(f[:, 3], f[:, 0], atol=1e-5) and np.ptp(f[:, 3]) > 0.8, float(np.abs(f[:, 3] - f[:, 0]).max()))
        linear = ((127.5 + 0.5) / 255 + 0.055) / 1.055
        REC.check(f"colors ({obj.name}): byte color converted to linear", np.allclose(b, [linear**2.4, 1.0, 0.0, 1.0], atol=2e-3), b[0].tolist())

    render_colors(scene, mesh_object, cloud_object, points)


def render_colors(scene, gradient_object, byte_object, points):
    """Renders the "gradient" color of one surface and the "byte" color of the other one from above"""
    surfaces = [common.entry_for(obj).surface_pointer for obj in (gradient_object, byte_object)]
    if not REC.check("colors rendered: surfaces exist", all(s is not None for s in surfaces)):
        return
    for surf, attribute in zip(surfaces, ("gradient", "byte")):
        surf.data.materials.clear()
        surf.data.materials.append(common.color_attribute_material(f"Color_{attribute}", attribute))

    # Camera above the two objects: 4 units wide, x to the right and y up; without tone mapping the pixels are the
    # sRGB values of the emitted color
    lo, hi = points.min(axis=0), points.max(axis=0)
    centers = [(lo + hi) / 2 + np.array(obj.location) for obj in (gradient_object, byte_object)]
    middle, width = (centers[0] + centers[1]) / 2, 4.0
    camera_data = bpy.data.cameras.new("ColorCamera")
    camera_data.type, camera_data.ortho_scale = "ORTHO", width
    camera = bpy.data.objects.new("ColorCamera", camera_data)
    camera.location = (middle[0], middle[1], hi[2] + 5.0)
    scene.collection.objects.link(camera)
    old_camera, old_transform = scene.camera, scene.view_settings.view_transform
    scene.camera, scene.view_settings.view_transform = camera, "Standard"
    hidden = hide_other_objects(scene, surfaces)
    render("colors")
    for o in hidden:
        o.hide_render = False
    scene.camera, scene.view_settings.view_transform = old_camera, old_transform
    bpy.data.objects.remove(camera)

    image = bpy.data.images.load(os.path.join(REC.out_dir, "colors.png"), check_existing=False)
    w, h = image.size
    pixels = np.array(image.pixels[:]).reshape(h, w, 4)[:, :, :3]
    bpy.data.images.remove(image)

    def pixel(x, y):
        """Color at a world position, the mean of 3 x 3 pixels"""
        column = int(round((x - middle[0]) * w / width + w / 2))
        row = int(round((y - middle[1]) * w / width + h / 2))
        return pixels[row - 1 : row + 2, column - 1 : column + 2].mean(axis=(0, 1))

    size = hi[0] - lo[0]
    fractions = np.array([0.2, 0.35, 0.5, 0.65, 0.8])
    srgb = np.array([pixel(centers[0][0] + (t - 0.5) * size, centers[0][1]) for t in fractions])
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    expected = np.stack([fractions, 1.0 - fractions, np.full(5, 0.25)], axis=1)
    error = float(np.abs(linear - expected).max())
    REC.check("colors rendered: gradient along x", error < 0.03, f"max deviation {error:.4f}")
    srgb = pixel(centers[1][0], centers[1][1])
    REC.check("colors rendered: byte color has its original sRGB value", np.allclose(srgb, [0.5, 1.0, 0.0], atol=0.01), srgb.tolist())


def attribute_names(obj):
    return [a.name for a in obj.viewport_reconstruction_properties.attributes]


def run_point_inputs(scene, utils):
    """Points as input: Geometry Nodes points (with a mesh next to them) and a point cloud object"""
    points, _ = common.read_particles("cube_2366_particles.vtk")
    points = np.asarray(points, dtype=np.float32)
    temperature = points[:, 0] - points[:, 0].min()
    lo, hi = points.min(0), points.max(0)

    def surface_covers_points(label, s):
        if not REC.check(f"{label}: surface exists", s is not None and s["vertices"] > 0, s and s["vertices"]):
            return
        bbox = np.array(s["bbox"])
        error = max(np.abs(bbox[0] - lo).max(), np.abs(bbox[1] - hi).max())
        REC.check(f"{label}: surface covers the points (and nothing else)", error < 0.1, f"max deviation {error:.4f}")

    # Geometry Nodes that output the particles as points plus a separate mesh
    obj = common.particle_object(scene, "PointsGN", points, {"temperature": temperature})
    obj.location = (3.0, 0.0, 0.0)
    obj.modifiers.new("PointsAndGrid", "NODES").node_group = points_and_grid_tree("PointsAndGrid")
    bpy.context.view_layer.update()
    common.register_object(obj, viewport=common.CUBE_SETTINGS, render=common.CUBE_SETTINGS)
    bpy.context.view_layer.update()
    counts = utils.evaluated_particle_count(bpy.context, obj)
    REC.check("Geometry Nodes points: counted next to the mesh vertices", counts == (9, len(points)), counts)
    REC.check("Geometry Nodes points: attribute missing on the mesh not offered with mesh and points", "temperature" not in attribute_names(obj), attribute_names(obj))

    obj.splashsurf_particle_source = "MESH"
    bpy.context.view_layer.update()
    counts = utils.evaluated_particle_count(bpy.context, obj)
    REC.check("particles from the mesh vertices only", counts == (9, 0), counts)

    obj.splashsurf_particle_source = "POINTS"
    bpy.context.view_layer.update()
    counts = utils.evaluated_particle_count(bpy.context, obj)
    REC.check("particles from the points only", counts == (0, len(points)), counts)
    REC.check("points only: attribute of the points offered", "temperature" in attribute_names(obj), attribute_names(obj))
    for attr in obj.viewport_reconstruction_properties.attributes:
        attr.interpolate = attr.name == "temperature"
    scene.frame_set(2)
    scene.frame_set(1)
    s = surface(REC.step("points_gn"), "PointsGN")
    surface_covers_points("Geometry Nodes points", s)
    if s is not None:
        check_interpolated("Geometry Nodes points", s, {"temperature": (0.0, float(temperature.max()))})

    # The attribute lists follow the input: new attributes appear, selected ones are kept while they are missing
    pressure = obj.data.attributes.new("pressure", "FLOAT", "POINT")
    pressure.data.foreach_set("value", np.ones(len(points), np.float32))
    obj.data.attributes.remove(obj.data.attributes["temperature"])
    obj.data.update()
    scene.frame_set(2)
    names = attribute_names(obj)
    REC.check("attribute list: new attribute added on frame change", "pressure" in names, names)
    selected = [a.name for a in obj.viewport_reconstruction_properties.attributes if a.interpolate]
    REC.check("attribute list: missing selected attribute kept", selected == ["temperature"], selected)
    s = surface(REC.step("points_gn_attribute_missing"), "PointsGN")
    REC.check("missing attribute skipped, surface still reconstructed", s is not None and s["vertices"] > 0 and "temperature" not in s["attributes"], s and list(s["attributes"]))
    unselected = obj.render_reconstruction_properties.attributes
    # (Mesh to Points also gives the points a radius attribute)
    REC.check("attribute list: unselected missing attribute removed (render list)", sorted(a.name for a in unselected) == ["pressure", "radius"], [a.name for a in unselected])

    # A point cloud object
    cloud = bpy.data.objects.new("PointCloudInput", common.new_point_cloud("PointCloudInput", points))
    scene.collection.objects.link(cloud)
    cloud.location = (3.0, 2.0, 0.0)
    bpy.context.view_layer.objects.active = cloud
    REC.check("point cloud object can be added", utils.registration_problem(bpy.context) is None, utils.registration_problem(bpy.context))
    common.register_object(cloud, viewport=common.CUBE_SETTINGS, render=common.CUBE_SETTINGS)
    bpy.context.view_layer.update()
    counts = utils.evaluated_particle_count(bpy.context, cloud)
    REC.check("point cloud object: particle count", counts == (0, len(points)), counts)
    scene.frame_set(1)
    entry = entries_by_name(REC.step("point_cloud_object"))["PointCloudInput"]
    surface_covers_points("point cloud object", entry["surface"])
    if entry["surface"] is not None:
        REC.check("point cloud object: Copy Transforms constraint", entry["surface"]["constraints"] == match_constraint("PointCloudInput"), entry["surface"]["constraints"])


# ---------------------------------------------------------------------------------------------------------------------


def main():
    global REC
    result_dir = common.args_after_dashes()[0]
    scene_name = os.path.splitext(os.path.basename(bpy.data.filepath))[0]
    REC = Recorder(os.path.join(result_dir, scene_name))
    install_probes()
    import pysplashsurf

    info = {"scene": scene_name, "blender": bpy.app.version_string, "pysplashsurf": getattr(pysplashsurf, "__version__", "?")}
    try:
        {
            "single_object": run_single_object,
            "sequence": run_sequence,
            "multi_object": run_multi_object,
            "updates": lambda: scenario_updates.run(REC, render),
        }[scene_name]()
    except Exception:
        REC.check("scenario finished without exception", False, traceback.format_exc())
        traceback.print_exc()
    REC.write(info)
    failed = [c for c in REC.checks if not c["passed"]]
    print(f"{scene_name}: {len(REC.checks) - len(failed)}/{len(REC.checks)} checks passed", flush=True)


main()
