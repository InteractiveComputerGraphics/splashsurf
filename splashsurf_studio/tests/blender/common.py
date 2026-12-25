"""Helpers shared by the scene builder and the scene runner (run inside Blender)"""

import hashlib
import math
import os

import bpy
import numpy as np
from mathutils import Matrix, Vector

TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = os.path.dirname(os.path.dirname(TESTS_DIR))
DATA_DIR = os.path.join(REPO_DIR, "data")
ADDON = "bl_ext.user_default.splashsurf_studio"
SEQUENCE_LOADER = "bl_ext.user_default.sequence_loader"


PARTICLE_RADIUS = 0.025
# Reconstruction settings of all scenes, and the settings for objects without special requirements
BASE_SETTINGS = dict(particle_radius=PARTICLE_RADIUS, smoothing_length=2.0, iso_surface_threshold=0.6, rest_density=1000.0)
CUBE_SETTINGS = dict(BASE_SETTINGS, cube_size=0.75)


def args_after_dashes():
    import sys

    return sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []


def addon_module(name):
    import importlib

    return importlib.import_module(f"{ADDON}.{name}")


# ---------------------------------------------------------------------------------------------------------------------
# Scene setup


def new_empty_scene():
    bpy.ops.wm.read_homefile(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE" if bpy.app.version >= (5, 0, 0) else "BLENDER_EEVEE_NEXT"
    scene.eevee.taa_render_samples = 16
    scene.render.resolution_x = 640
    scene.render.resolution_y = 480
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.use_motion_blur = False
    world = bpy.data.worlds.new("World")
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.05, 0.05, 0.06, 1.0)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    scene.world = world
    scene.frame_start = 1
    scene.frame_end = 1
    return scene


def add_light_and_camera(scene, bbox_min, bbox_max, direction=(1.0, -1.4, 0.9), fit=1.0):
    """Adds a sun, a ground plane below the bounding box and a camera that frames the bounding box"""
    bbox_min, bbox_max = Vector(bbox_min), Vector(bbox_max)
    center = (bbox_min + bbox_max) / 2
    radius = (bbox_max - bbox_min).length / 2

    sun_data = bpy.data.lights.new("Sun", type="SUN")
    sun_data.energy = 3.0
    sun_data.angle = 0.0  # hard shadows: no sampling noise in the renders
    sun = bpy.data.objects.new("Sun", sun_data)
    sun.rotation_euler = (math.radians(40), math.radians(10), math.radians(30))
    scene.collection.objects.link(sun)

    bpy.ops.mesh.primitive_plane_add(size=1.0)
    ground = bpy.context.active_object
    ground.name = "Ground"
    ground.scale = (radius * 8, radius * 8, 1)
    ground.location = (center.x, center.y, bbox_min.z - 0.02)
    ground_mat = bpy.data.materials.new("Ground")
    ground_mat.use_nodes = True
    ground_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.35, 0.35, 0.35, 1)
    ground.data.materials.append(ground_mat)

    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 35
    cam = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam)
    direction = Vector(direction).normalized()
    fov = 2 * math.atan(cam_data.sensor_width / (2 * cam_data.lens))
    distance = fit * 1.15 * radius / math.sin(fov / 2 * 0.75)
    cam.location = center + direction * distance
    cam.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
    cam_data.clip_end = distance * 10
    scene.camera = cam


def attribute_material(name, attribute, value_range, colors=((0.05, 0.2, 0.8), (0.95, 0.45, 0.1))):
    """Material that colors the surface by a scalar attribute (verifies that interpolated attributes reach the shader)"""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.35
    attr = nt.nodes.new("ShaderNodeAttribute")
    attr.attribute_type = "GEOMETRY"
    attr.attribute_name = attribute
    map_range = nt.nodes.new("ShaderNodeMapRange")
    map_range.inputs["From Min"].default_value = value_range[0]
    map_range.inputs["From Max"].default_value = value_range[1]
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*colors[0], 1)
    ramp.color_ramp.elements[1].color = (*colors[1], 1)
    nt.links.new(attr.outputs["Fac"], map_range.inputs["Value"])
    nt.links.new(map_range.outputs["Result"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


def color_attribute_material(name, attribute):
    """Material that emits the color of a "Color Attribute" node, i.e. the render shows the attribute without shading"""
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    color = nt.nodes.new("ShaderNodeVertexColor")
    color.layer_name = attribute
    emission = nt.nodes.new("ShaderNodeEmission")
    output = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(color.outputs["Color"], emission.inputs["Color"])
    nt.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return mat


def solid_material(name, color):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1)
    bsdf.inputs["Roughness"].default_value = 0.35
    return mat


def new_point_cloud(name, points):
    """Point cloud data with the given positions"""
    if "resize" in bpy.types.PointCloud.bl_rna.functions:
        data = bpy.data.pointclouds.new(name)
        data.resize(len(points))
    else:
        # Blender 4.5 cannot add points from Python: convert a mesh
        mesh = bpy.data.meshes.new(name)
        mesh.vertices.add(len(points))
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        with bpy.context.temp_override(active_object=obj, object=obj, selected_objects=[obj], selected_editable_objects=[obj]):
            bpy.ops.object.convert(target="POINTCLOUD")
        data = obj.data
        bpy.data.objects.remove(obj)
    data.attributes["position"].data.foreach_set("vector", np.asarray(points, dtype=np.float32).ravel())
    return data


def particle_object(scene, name, points, attributes=None):
    """Creates a vertex-only mesh object with the given points and point attributes"""
    mesh = bpy.data.meshes.new(name)
    mesh.vertices.add(len(points))
    mesh.attributes["position"].data.foreach_set("vector", np.ascontiguousarray(points, dtype=np.float32).ravel())
    for attr_name, values in (attributes or {}).items():
        values = np.asarray(values)
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        if values.ndim == 2:
            attr = mesh.attributes.new(attr_name, "FLOAT_VECTOR", "POINT")
            attr.data.foreach_set("vector", values.astype(np.float32).ravel())
        elif np.issubdtype(values.dtype, np.integer):
            attr = mesh.attributes.new(attr_name, "INT", "POINT")
            attr.data.foreach_set("value", values.astype(np.int32))
        else:
            attr = mesh.attributes.new(attr_name, "FLOAT", "POINT")
            attr.data.foreach_set("value", values.astype(np.float32))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


def read_particles(filename):
    import meshio

    m = meshio.read(os.path.join(DATA_DIR, filename))
    return m.points.astype(np.float32), dict(m.point_data)


def register_object(obj, viewport=None, render=None, interpolate=()):
    """Registers the object with the add-on and sets its reconstruction properties"""
    bpy.context.view_layer.objects.active = obj
    result = bpy.ops.splashsurf_studio.register()
    assert result == {"FINISHED"}, f"registering {obj.name} failed: {result}"
    for props, values in ((obj.viewport_reconstruction_properties, viewport), (obj.render_reconstruction_properties, render)):
        for key, value in (values or {}).items():
            setattr(props, key, value)
        for attr in props.attributes:
            attr.interpolate = attr.name in interpolate
    return entry_for(obj)


def entry_for(obj):
    """The add-on's entry of a registered object (look it up again after other objects were registered: references to
    collection items become invalid when the collection grows)"""
    return next(e for e in bpy.context.scene.splashsurf_studio.data_objs if e.data_pointer == obj)


def world_bbox(objects, depsgraph=None):
    depsgraph = depsgraph or bpy.context.evaluated_depsgraph_get()
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for obj in objects:
        ev = obj.evaluated_get(depsgraph)
        n = len(ev.data.vertices)
        if n == 0:
            continue
        p = np.empty(3 * n, np.float32)
        ev.data.attributes["position"].data.foreach_get("vector", p)
        p = p.reshape(-1, 3) @ np.array(ev.matrix_world.to_3x3()).T + np.array(ev.matrix_world.translation)
        lo = np.minimum(lo, p.min(0))
        hi = np.maximum(hi, p.max(0))
    return lo, hi


# ---------------------------------------------------------------------------------------------------------------------
# Statistics of the reconstructed surfaces


def _hash(array):
    return hashlib.sha1(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


def _round(values, digits=5):
    return np.round(np.asarray(values, dtype=np.float64), digits).tolist()


def _world_bbox(pos, matrix):
    m = np.array(matrix, dtype=np.float64)
    world = pos.astype(np.float64) @ m[:3, :3].T + m[:3, 3]
    return [_round(world.min(0)), _round(world.max(0))]


def _attribute_stats(mesh):
    result = {}
    for attr in mesh.attributes:
        if attr.name.startswith("."):
            continue
        n = len(attr.data)
        if attr.data_type in ("FLOAT_VECTOR",):
            values = np.empty(3 * n, np.float32)
            attr.data.foreach_get("vector", values)
        elif attr.data_type == "FLOAT_COLOR":
            values = np.empty(4 * n, np.float32)
            attr.data.foreach_get("color", values)
        elif attr.data_type in ("FLOAT", "INT", "BOOLEAN"):
            values = np.empty(n, {"FLOAT": np.float32, "INT": np.int32, "BOOLEAN": bool}[attr.data_type])
            attr.data.foreach_get("value", values)
        else:
            result[attr.name] = {"domain": attr.domain, "type": attr.data_type, "len": n}
            continue
        values = values.astype(np.float64)
        finite = np.isfinite(values)
        result[attr.name] = {
            "domain": attr.domain,
            "type": attr.data_type,
            "len": n,
            "min": float(values[finite].min()) if finite.any() else None,
            "max": float(values[finite].max()) if finite.any() else None,
            "mean": float(values[finite].mean()) if finite.any() else None,
            "non_finite": int((~finite).sum()),
        }
    return result


def surface_stats(obj):
    """Geometry, normals, attributes and materials of a reconstructed surface object

    The output of the reconstruction is not bit-deterministic (vertex order), so the values that are compared between
    runs do not depend on the order of the vertices and faces. The hashes are only meant for comparisons within a run.
    """
    if obj is None:
        return None
    mesh = obj.data
    n, m, c = len(mesh.vertices), len(mesh.polygons), len(mesh.loops)
    pos = np.empty(3 * n, np.float32)
    mesh.attributes["position"].data.foreach_get("vector", pos)
    pos = pos.reshape(-1, 3)
    corner_verts = np.empty(c, np.int32)
    if c > 0:
        mesh.attributes[".corner_vert"].data.foreach_get("value", corner_verts)
    loop_totals = np.empty(m, np.int32)
    mesh.polygons.foreach_get("loop_total", loop_totals)
    smooth = np.empty(m, bool)
    mesh.polygons.foreach_get("use_smooth", smooth)
    material_indices = np.empty(m, np.int32)
    mesh.polygons.foreach_get("material_index", material_indices)
    corner_normals = np.empty(3 * c, np.float32)
    if c > 0:
        mesh.corner_normals.foreach_get("vector", corner_normals)
    corner_normals = corner_normals.reshape(-1, 3)

    result = {
        "object": obj.name,
        "mesh": mesh.name,
        "mesh_cached": bool(getattr(mesh, "cached", False)),
        "vertices": n,
        "faces": m,
        "corners": c,
        "edges": len(mesh.edges),
        "non_triangles": int((loop_totals != 3).sum()),
        "smooth_faces": int(smooth.sum()),
        "material_indices": sorted(set(material_indices.tolist())),
        "normals_domain": mesh.normals_domain,
        "has_custom_normals": bool(mesh.has_custom_normals),
        "positions_hash": _hash(pos),
        "topology_hash": _hash(corner_verts),
        "bbox": [_round(pos.min(0)), _round(pos.max(0))] if n else None,
        "world_bbox": _world_bbox(pos, obj.matrix_world) if n else None,
        "centroid": _round(pos.mean(0)) if n else None,
        "attributes": _attribute_stats(mesh),
        "materials": [mat.name if mat else None for mat in mesh.materials],
        "material_slots": [[s.link, s.material.name if s.material else None] for s in obj.material_slots],
        "matrix_world": _round(np.array(obj.matrix_world), 4),
        "constraints": [[con.type, con.target.name if getattr(con, "target", None) else None, getattr(con, "mix_mode", None)] for con in obj.constraints],
    }
    if n and m and (loop_totals == 3).all():
        tris = pos[corner_verts.reshape(-1, 3)].astype(np.float64)
        cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        area2 = np.linalg.norm(cross, axis=1)
        face_normals = cross / np.maximum(area2, 1e-30)[:, None]
        # Dot product between the normal of each corner and the geometric normal of its face: 1 everywhere means flat
        # shading, smaller values mean smooth (interpolated or custom) normals
        dots = np.einsum("ij,ij->i", np.repeat(face_normals, 3, axis=0), corner_normals.astype(np.float64))
        # Volume from the divergence theorem (positive for outward facing triangles of a closed surface)
        volume = np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6
        result.update(
            {
                "area": round(float(area2.sum() / 2), 5),
                "volume": round(float(volume), 5),
                "degenerate_faces": int((area2 < 1e-12).sum()),
                "corner_normal_face_dot": {
                    "min": round(float(dots.min()), 4),
                    "mean": round(float(dots.mean()), 4),
                    "below_0": int((dots < 0).sum()),
                },
                "corner_normals_mean": _round(corner_normals.mean(0), 4),
            }
        )
    return result


def input_stats(obj, depsgraph=None):
    depsgraph = depsgraph or bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(depsgraph)
    # The particles: mesh vertices and/or points of the evaluated geometry, as selected for the object
    geometry = ev.evaluated_geometry()
    source = getattr(obj, "splashsurf_particle_source", "ALL")
    parts = []
    if source in ("ALL", "MESH") and geometry.mesh is not None and len(geometry.mesh.vertices):
        parts.append((geometry.mesh, len(geometry.mesh.vertices)))
    if source in ("ALL", "POINTS") and geometry.pointcloud is not None and len(geometry.pointcloud.points):
        parts.append((geometry.pointcloud, len(geometry.pointcloud.points)))
    arrays = []
    for component, count in parts:
        data = np.empty(3 * count, np.float32)
        component.attributes["position"].data.foreach_get("vector", data)
        arrays.append(data.reshape(-1, 3))
    pos = np.concatenate(arrays) if arrays else np.empty((0, 3), np.float32)
    n = len(pos)
    result = {
        "object": obj.name,
        "particles": len(obj.data.vertices) if obj.type == "MESH" else len(obj.data.points),
        "evaluated_particles": n,
        "evaluated_bbox": [_round(pos.min(0)), _round(pos.max(0))] if n else None,
        "evaluated_world_bbox": _world_bbox(pos, ev.matrix_world) if n else None,
        "matrix_world": np.round(np.array(obj.matrix_world), 5).tolist(),
    }
    bseq = getattr(obj, "BSEQ", None)
    if bseq is not None and bseq.init:
        result["sequence_file"] = os.path.basename(bseq.current_file)
    return result


def scene_stats(scene):
    """Statistics of all registered objects and the state of the add-on"""
    props = scene.splashsurf_studio
    depsgraph = bpy.context.evaluated_depsgraph_get()
    entries = []
    cached_meshes = {}
    for mesh in bpy.data.meshes:
        if mesh.cached:
            names = [e.data_pointer.name for e in props.data_objs if e.data_pointer and e.data_pointer.session_uid == mesh.cached_input]
            cached_meshes.setdefault(str(mesh.cached_frame), []).extend(names)
    for entry in props.data_objs:
        obj = entry.data_pointer
        surface = entry.surface_pointer
        entries.append(
            {
                "input": input_stats(obj, depsgraph) if obj else None,
                "generate": entry.generate,
                "surface": surface_stats(surface) if surface and surface.name in scene.objects else None,
            }
        )
    return {
        "frame": scene.frame_current,
        "rendering_flag": props.rendering,
        "errors": [(e.obj, e.error) for e in props.errors],
        "cached_frames": [f.frame for f in props.cached_frames],
        "cached_meshes": {frame: sorted(names) for frame, names in sorted(cached_meshes.items())},
        "handlers": {
            "frame_change_post": [h.__name__ for h in bpy.app.handlers.frame_change_post],
            "render_init": [h.__name__ for h in bpy.app.handlers.render_init],
        },
        "entries": entries,
    }
