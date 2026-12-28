import re
from contextlib import contextmanager

import pysplashsurf
import numpy as np
import bpy

updates_suspended = False

@contextmanager
def suspend_updates():
    """Changing properties in this block does not update the surfaces"""
    global updates_suspended
    previous = updates_suspended
    updates_suspended = True
    try:
        yield
    finally:
        updates_suspended = previous

def are_updates_suspended():
    return updates_suspended

def get_selected_entry(context):
    """Get the entry of the registered object of the active object (the input or its surface)."""
    obj = context.active_object
    if not obj:
        return None
    
    for entry in context.scene.splashsurf_studio.data_objs:
        if entry.data_pointer is not None and (entry.data_pointer == obj or entry.surface_pointer == obj):
            return entry
    return None

def registration_problem(context):
    """Why the active object cannot be registered (None if it can)"""
    obj = context.active_object
    if obj is None:
        return "Select a mesh or point cloud object"
    for entry in context.scene.splashsurf_studio.data_objs:
        if entry.data_pointer == obj:
            return f"'{obj.name}' is already added"
        if entry.surface_pointer == obj and entry.data_pointer is not None:
            return f"'{obj.name}' is the surface of '{entry.data_pointer.name}'"
    if obj.type not in INPUT_OBJECT_TYPES:
        return f"'{obj.name}' is not a mesh or point cloud"
    return None

def evaluated_particle_count(context, obj):
    """Number of particles of an input object as (mesh vertices, points) of its evaluated geometry

    Uses the last evaluation of the view layer (it does not trigger one, so it can be called while drawing).
    """
    if obj is None or obj.type not in INPUT_OBJECT_TYPES:
        return None
    try:
        geometry = obj.evaluated_get(context.view_layer.depsgraph).evaluated_geometry()
        mesh = len(geometry.mesh.vertices) if geometry.mesh is not None else 0
        points = len(geometry.pointcloud.points) if geometry.pointcloud is not None else 0
        source = obj.splashsurf_particle_source
        return (mesh if source != 'POINTS' else 0, points if source != 'MESH' else 0)
    except (ReferenceError, RuntimeError, AttributeError, TypeError):
        # TypeError: the geometry is not evaluated yet
        return None

def get_selected_data_object(context):
    """Get the currently selected object in the scene that is registered with splashsurf_studio."""
    obj = context.active_object
    if not obj:
        return None
    
    for entry in context.scene.splashsurf_studio.data_objs:
        if entry.data_pointer == obj or entry.surface_pointer == obj:
            return entry.data_pointer
        
    return None

def copy_reconstruction_props(source_props, target_props):
    target_props.attributes.clear()
    for attr in source_props.attributes:
        new_attr = target_props.attributes.add()
        new_attr.name = attr.name
        new_attr.interpolate = attr.interpolate
    
    target_props.particle_radius = source_props.particle_radius
    target_props.rest_density = source_props.rest_density
    target_props.cube_size = source_props.cube_size
    target_props.smoothing_length = source_props.smoothing_length
    target_props.iso_surface_threshold = source_props.iso_surface_threshold
    target_props.output_smoothing_weights = source_props.output_smoothing_weights
    target_props.mesh_smoothing_weights_normalization = source_props.mesh_smoothing_weights_normalization
    target_props.mesh_smoothing_iters = source_props.mesh_smoothing_iters
    target_props.normals_smoothing_iters = source_props.normals_smoothing_iters
    target_props.compute_normals = source_props.compute_normals
    target_props.sph_normals = source_props.sph_normals
    target_props.set_split_normals = source_props.set_split_normals
    target_props.mesh_cleanup = source_props.mesh_cleanup
    target_props.mesh_cleanup_limit_snapping_distance = source_props.mesh_cleanup_limit_snapping_distance
    target_props.mesh_cleanup_snapping_distance = source_props.mesh_cleanup_snapping_distance
    target_props.subdomain_grid = source_props.subdomain_grid
    target_props.subdomain_grid_auto_disable = source_props.subdomain_grid_auto_disable
    target_props.subdomain_num_cubes_per_dim = source_props.subdomain_num_cubes_per_dim
    target_props.particle_aabb = source_props.particle_aabb
    target_props.particle_aabb_min = source_props.particle_aabb_min
    target_props.particle_aabb_max = source_props.particle_aabb_max
    target_props.mesh_aabb = source_props.mesh_aabb
    target_props.mesh_aabb_min = source_props.mesh_aabb_min
    target_props.mesh_aabb_max = source_props.mesh_aabb_max
    target_props.mesh_aabb_clamp_vertices = source_props.mesh_aabb_clamp_vertices

# Object types whose evaluated geometry provides particles (mesh vertices and/or points)
INPUT_OBJECT_TYPES = {'MESH', 'POINTCLOUD'}
# Attribute types that can be interpolated onto the surface
SUPPORTED_ATTRIBUTE_TYPES = {'FLOAT': 1, 'FLOAT_VECTOR': 3, 'FLOAT_COLOR': 4, 'BYTE_COLOR': 4}
# Name of the value of an attribute element for each number of components ("color" is linear also for byte colors)
ATTRIBUTE_VALUE_NAMES = {1: "value", 3: "vector", 4: "color"}

def component_size(component):
    return len(component.vertices) if isinstance(component, bpy.types.Mesh) else len(component.points)

def particle_components(geometry, source, keep_empty=False):
    """The mesh and/or point cloud of an evaluated geometry set whose points are the particles

    source: 'ALL' (mesh vertices and points), 'MESH' or 'POINTS'. Instances, curves etc. are not used.
    """
    components = []
    if source in ('ALL', 'MESH') and geometry.mesh is not None:
        components.append(geometry.mesh)
    if source in ('ALL', 'POINTS') and geometry.pointcloud is not None:
        components.append(geometry.pointcloud)
    return [c for c in components if keep_empty or component_size(c) > 0]

class InputNotAvailable(Exception):
    """The particles of an input object cannot be read, the message is shown to the user"""

def evaluated_depsgraph(scene, data_obj):
    """The evaluated dependency graph of the scene, which is not always the scene in the window (e.g. while rendering)"""
    if scene == bpy.context.scene:
        return bpy.context.evaluated_depsgraph_get()
    view_layer = next((layer for layer in scene.view_layers if data_obj.name in layer.objects), scene.view_layers[0])
    with bpy.context.temp_override(scene=scene, view_layer=view_layer):
        return bpy.context.evaluated_depsgraph_get()

def evaluated_input_geometry(scene, data_obj):
    """The evaluated geometry set of an input object (keep it referenced while reading its components)"""
    # Rendering uses its own dependency graph and does not tag the one of the view layer for the new frame. Without the
    # tag, the first rendered frame would get the geometry of the frame that was shown before (e.g. for Geometry Nodes).
    # The graph of the view layer is used because objects that are hidden in renders are missing in the other one.
    if scene.splashsurf_studio.rendering:
        data_obj.update_tag()
    depsgraph = evaluated_depsgraph(scene, data_obj)
    try:
        return data_obj.evaluated_get(depsgraph).evaluated_geometry()
    except TypeError as e:
        # Blender does not evaluate objects that are disabled in viewports
        raise InputNotAvailable(f"'{data_obj.name}' is disabled in viewports (monitor icon) or excluded from the view layer: its particles cannot be read. Hide it with the eye icon instead") from e

def available_attributes(components):
    """Names of the point attributes that can be interpolated: supported type and present on all components"""
    names = None
    for component in components:
        found = [a.name for a in component.attributes
                 if a.domain == 'POINT' and a.data_type in SUPPORTED_ATTRIBUTE_TYPES
                 and a.name != 'position' and not a.name.startswith('.')]
        names = found if names is None else [n for n in names if n in found]
    return names or []

def refresh_attribute_lists(scene, data_obj):
    """Updates the lists of attributes to interpolate to the attributes of the evaluated input

    Selections are kept by name, also for attributes that are currently missing (e.g. in some frames of a sequence).
    """
    geometry = evaluated_input_geometry(scene, data_obj)
    names = available_attributes(particle_components(geometry, data_obj.splashsurf_particle_source))
    for props in (data_obj.viewport_reconstruction_properties, data_obj.render_reconstruction_properties):
        selected = [a.name for a in props.attributes if a.interpolate]
        new_names = list(names) + [n for n in selected if n not in names]
        if new_names == [a.name for a in props.attributes]:
            continue
        with suspend_updates():
            props.attributes.clear()
            for name in new_names:
                attr = props.attributes.add()
                attr.name = name
                attr.interpolate = name in selected
        props.selected_attribute_num = min(props.selected_attribute_num, max(len(new_names) - 1, 0))

def read_point_attribute(attribute, n):
    width = SUPPORTED_ATTRIBUTE_TYPES[attribute.data_type]
    data = np.empty(n * width, dtype=np.float32)
    attribute.data.foreach_get(ATTRIBUTE_VALUE_NAMES[width], data)
    return data.reshape(n, width) if width > 1 else data

def read_input(scene, data_obj, props):
    """Particle positions and the selected attributes of the evaluated input (mesh vertices and/or points)"""
    geometry = evaluated_input_geometry(scene, data_obj)
    components = particle_components(geometry, data_obj.splashsurf_particle_source)
    
    sizes = [component_size(c) for c in components]
    if not components:
        return np.empty((0, 3), dtype=np.float32), {}
    particles = np.concatenate([read_point_attribute(c.attributes["position"], n) for c, n in zip(components, sizes)])
    
    # Attributes are read from the evaluated geometry like the positions, so that they match the particles also if
    # a modifier changes their number (e.g. an Array modifier)
    attributes = {}
    names = [a.name for a in props.attributes if a.interpolate]
    velocity_name = data_obj.splashsurf_velocity_attribute
    if velocity_name and velocity_name not in names:
        names.append(velocity_name)
    for name in names:
        found = [c.attributes.get(name) for c in components]
        if any(a is None or a.domain != 'POINT' for a in found):
            print(f"Attribute '{name}' is not found on the points of all particle sources and is skipped.")
        elif any(a.data_type not in SUPPORTED_ATTRIBUTE_TYPES for a in found) or len({SUPPORTED_ATTRIBUTE_TYPES[a.data_type] for a in found}) > 1:
            print(f"Attribute '{name}' has an unsupported or mixed data type ({', '.join(a.data_type for a in found)}); only {', '.join(SUPPORTED_ATTRIBUTE_TYPES)} are supported.")
        else:
            attributes[name] = np.concatenate([read_point_attribute(a, n) for a, n in zip(found, sizes)])
    return particles, attributes

# Cycles uses a vector attribute with this name for the motion blur of meshes (EEVEE ignores it)
MOTION_BLUR_ATTRIBUTE = "velocity"

def motion_blur_velocity_scale(scene, data_obj):
    """Factor from the velocities of the simulation to the velocities of the played back animation

    Cycles moves the vertices by velocity / (scene fps) per frame. If every frame shows the next simulation frame, the
    fluid moves by velocity / (simulation fps) instead.
    """
    if not data_obj.splashsurf_use_simulation_fps:
        return 1.0
    return scene.render.fps / scene.render.fps_base / data_obj.splashsurf_simulation_fps

def add_motion_blur_velocity(scene, data_obj, props, point_attributes):
    """Point attributes of the surface including the velocity for motion blur, if it is enabled for the input"""
    name = data_obj.splashsurf_velocity_attribute
    if not name:
        return point_attributes
    
    point_attributes = dict(point_attributes)
    velocity = point_attributes.get(name)
    # The source is only kept on the surface if it is also selected for interpolation
    if not any(a.interpolate and a.name == name for a in props.attributes):
        point_attributes.pop(name, None)
    if velocity is None:
        return point_attributes
    if velocity.ndim != 2 or velocity.shape[1] != 3:
        print(f"Attribute '{name}' is not a vector attribute and is not used for motion blur.")
        return point_attributes
    
    point_attributes[MOTION_BLUR_ATTRIBUTE] = velocity * np.float32(motion_blur_velocity_scale(scene, data_obj))
    return point_attributes

def vector_attributes(components):
    """Names of the vector attributes that are available on the points of all components"""
    return [name for name in available_attributes(components)
            if all(c.attributes[name].data_type == 'FLOAT_VECTOR' for c in components)]

def velocity_attribute_problem(context, obj):
    """Why the selected velocity attribute cannot be used for motion blur, or None (can be called while drawing)"""
    name = obj.splashsurf_velocity_attribute
    if not name:
        return None
    try:
        geometry = obj.evaluated_get(context.view_layer.depsgraph).evaluated_geometry()
        components = particle_components(geometry, obj.splashsurf_particle_source)
        if components and name not in vector_attributes(components):
            return f"No vector attribute '{name}'"
    except (ReferenceError, RuntimeError, AttributeError, TypeError):
        pass
    return None

def split_colors(attributes):
    """Splits colors (N x 4) into a vector (RGB) and a scalar (alpha), as pysplashsurf only interpolates those

    Every component is interpolated separately, so the result is the same as for vectors with 4 components. A constant
    alpha is not interpolated. Returns the attributes for pysplashsurf and, for every color, either the name of the
    attribute with its alpha or the constant alpha.
    """
    split, alphas = {}, {}
    for name, data in attributes.items():
        if data.ndim != 2 or data.shape[1] != 4:
            split[name] = data
            continue
        split[name] = np.ascontiguousarray(data[:, :3])
        alpha = np.ascontiguousarray(data[:, 3])
        if len(alpha) == 0 or np.all(alpha == alpha[0]):
            alphas[name] = float(alpha[0]) if len(alpha) > 0 else 1.0
        else:
            alpha_name = f"{name}.alpha"
            while alpha_name in attributes or alpha_name in split:
                alpha_name += "_"
            split[alpha_name] = alpha
            alphas[name] = alpha_name
    return split, alphas

def join_colors(point_attributes, alphas):
    """Joins the interpolated parts of colors again, see split_colors"""
    point_attributes = dict(point_attributes)
    for name, alpha in alphas.items():
        rgb = point_attributes[name]
        color = np.empty((len(rgb), 4), dtype=np.float32)
        color[:, :3] = rgb
        color[:, 3] = point_attributes.pop(alpha) if isinstance(alpha, str) else alpha
        point_attributes[name] = color
    return point_attributes

def get_reconstructed_mesh_from_props(scene, data_obj, props):
    """Returns the reconstructed mesh, its point attributes (with joined colors) and an error message or None"""
    try:
        particles, attributes = read_input(scene, data_obj, props)
    except InputNotAvailable as e:
        print(f"Error during reconstruction: {e}")
        return None, None, str(e)
    attributes, alphas = split_colors(attributes)
    
    try:
        # Pysplashsurf reconstruction
        mesh_with_data, _ = pysplashsurf.reconstruction_pipeline(
            particles,
            attributes_to_interpolate=attributes,
            particle_radius=props.particle_radius,
            rest_density=props.rest_density,
            smoothing_length=props.smoothing_length,
            cube_size=props.cube_size,
            iso_surface_threshold=props.iso_surface_threshold,
            output_mesh_smoothing_weights=props.output_smoothing_weights,
            mesh_smoothing_weights=True if props.mesh_smoothing_iters > 0 else False,
            mesh_smoothing_weights_normalization=props.mesh_smoothing_weights_normalization,
            mesh_smoothing_iters=props.mesh_smoothing_iters,
            normals_smoothing_iters=props.normals_smoothing_iters,
            mesh_cleanup=props.mesh_cleanup,
            mesh_cleanup_snap_dist=props.mesh_cleanup_snapping_distance if props.mesh_cleanup_limit_snapping_distance else None,
            compute_normals=props.compute_normals,
            sph_normals=props.sph_normals,
            subdomain_grid=props.subdomain_grid,
            subdomain_grid_auto_disable=props.subdomain_grid_auto_disable,
            subdomain_num_cubes_per_dim=props.subdomain_num_cubes_per_dim,
            aabb_min= props.particle_aabb_min if props.particle_aabb else None,
            aabb_max= props.particle_aabb_max if props.particle_aabb else None,
            mesh_aabb_min= props.mesh_aabb_min if props.mesh_aabb else None,
            mesh_aabb_max= props.mesh_aabb_max if props.mesh_aabb else None,
            mesh_aabb_clamp_vertices=props.mesh_aabb_clamp_vertices
        )
        
        return mesh_with_data, join_colors(mesh_with_data.point_attributes, alphas), None
    
    except BaseException as e:
        print(f"Error during reconstruction: {e}")
        return None, None, str(e)

def build_mesh_from_verts_tris(mesh, verts, tris):
    """Replaces the geometry of the mesh by flat shaded triangles

    Positions and corner vertices are written as attributes, which is much faster than the MeshVertex/MeshLoop API
    for large meshes, and the edges are computed by Blender.
    """
    verts = np.ascontiguousarray(verts, dtype=np.float32).reshape(-1)
    corner_verts = np.ascontiguousarray(tris).astype(np.int32, copy=False).reshape(-1)
    n_verts, n_tris = len(verts) // 3, len(corner_verts) // 3

    mesh.clear_geometry()
    mesh.vertices.add(n_verts)
    mesh.loops.add(3 * n_tris)
    mesh.polygons.add(n_tris)
    mesh.attributes["position"].data.foreach_set("vector", verts)
    if ".corner_vert" in mesh.attributes:
        mesh.attributes[".corner_vert"].data.foreach_set("value", corner_verts)
    else:
        mesh.loops.foreach_set("vertex_index", corner_verts)
    mesh.polygons.foreach_set("loop_start", np.arange(0, 3 * n_tris, 3, dtype=np.int32))
    mesh.update(calc_edges=True)

    # Flat shading (like use_smooth = False on all faces)
    sharp_face = mesh.attributes.new("sharp_face", 'BOOLEAN', 'FACE')
    sharp_face.data.foreach_set("value", np.ones(n_tris, dtype=bool))

def set_custom_normals(mesh, normals):
    """Sets custom normals per vertex

    Blender versions with float custom normals use a 'custom_normal' attribute on the points, which is much faster
    than normals_split_custom_set_from_vertices (which converts the normals to an encoding per corner).
    """
    normals = np.ascontiguousarray(normals, dtype=np.float32)
    attribute = mesh.attributes.new(name="custom_normal", type='FLOAT_VECTOR', domain='POINT')
    attribute.data.foreach_set("vector", normals.reshape(-1))
    if not mesh.has_custom_normals:
        # Blender does not treat the attribute as custom normals (versions without float custom normals)
        mesh.attributes.remove(mesh.attributes["custom_normal"])
        mesh.normals_split_custom_set_from_vertices(normals)

def find_copy_transforms_constraint(entry):
    """The Copy Transforms constraint of the surface of a registered object that targets its input (or None)"""
    surface = entry.surface_pointer
    if surface is None:
        return None
    for constraint in surface.constraints:
        if constraint.type == 'COPY_TRANSFORMS' and constraint.target == entry.data_pointer:
            return constraint
    return None

def add_copy_transforms_constraint(entry):
    """Constrains the surface to the transform of the input

    The surface's own transform is applied on top, in the local coordinates of the input (like for a child of the
    input). The surfaces created by the add-on have the identity transform, so by default they get exactly the
    transform of the input.
    """
    constraint = entry.surface_pointer.constraints.new(type='COPY_TRANSFORMS')
    constraint.target = entry.data_pointer
    constraint.mix_mode = 'BEFORE_FULL'
    return constraint

def set_match_transforms(entry, value):
    """Adds or removes the Copy Transforms constraint of the surface of a registered object"""
    entry.match_transforms_value = value
    constraint = find_copy_transforms_constraint(entry)
    if value and constraint is None and entry.surface_pointer is not None:
        add_copy_transforms_constraint(entry)
    elif not value and constraint is not None:
        entry.surface_pointer.constraints.remove(constraint)

def create_empty_surface_object(cloud, entry):
    collection = cloud.users_collection[0]
    
    placeholder_mesh = bpy.data.meshes.new("Mesh")
    surface = bpy.data.objects.new(cloud.name + "_surface", placeholder_mesh)
    collection.objects.link(surface)
    
    entry.surface_pointer = surface

    if entry.match_transforms_value:
        add_copy_transforms_constraint(entry)
    
    return surface

def get_valid_surface_object(cloud, entry):
    # Try to get old surface object
    surface = entry.surface_pointer
    
    if surface is None:
        surface = create_empty_surface_object(cloud, entry)
    
    # Only user is this entry, meaning it was deleted and we need to clean up
    if surface.users == 1:
        mesh = surface.data
        bpy.data.objects.remove(surface)
        if mesh is not None and mesh.users == 0 and not mesh.cached:
            bpy.data.meshes.remove(mesh)
            
        surface = create_empty_surface_object(cloud, entry)
        
    return surface

def copy_materials(source_obj, target_obj):
    materials = source_obj.materials.values()
    target_obj.materials.clear()
    for mat in materials:
        target_obj.materials.append(mat)

def get_args_from_cli_string(cli_string):
    i = 0
    split_args = cli_string.split()
    args = {}
    while i < len(split_args):
        key = split_args[i]
        if key.startswith("--"):
            key = key[2:]
        elif key.startswith("-"):
            key = key[1:]
        else:
            i += 1
            continue
        
        key, has_value, value = key.partition("=")
        if key in ["a", "interpolate_attribute"]:
            if not has_value:
                i += 1
                value = split_args[i] if i < len(split_args) else ""
            args.setdefault("a", []).append(value)
        elif has_value:
            args[key] = value
        else:
            if key in ["particle-aabb-min", "particle-aabb-max", "mesh-aabb-min", "mesh-aabb-max"]:
                args[key] = [float(x) for x in split_args[i + 1:i + 4]] if i + 3 < len(split_args) else []
                i += 2
            else:
                args[key] = split_args[i + 1] if i + 1 < len(split_args) else None
            i += 1
        
        i += 1
    
    return args

def args_to_props(args: dict, props):
    
    attributes_to_interpolate = args.get("a", [])
    for attr in props.attributes:
        if attr.name in attributes_to_interpolate:
            attr.interpolate = True
        else:
            attr.interpolate = False
    
    props.particle_radius = float(args.get("r", 0.025))
    props.rest_density = float(args.get("rest-density", 1000.0))
    props.cube_size = float(args.get("c", 0.5))
    props.smoothing_length = float(args.get("l", 2.0))
    props.iso_surface_threshold = float(args.get("t", 0.6))
    props.output_smoothing_weights = args.get("output-smoothing-weights", "off").lower() == "on"
    props.mesh_smoothing_weights_normalization = float(args.get("mesh-smoothing-weights-normalization", 15.0))
    props.mesh_smoothing_iters = int(args.get("mesh-smoothing-iters", 25))
    props.normals_smoothing_iters = int(args.get("normals-smoothing-iters", 10))
    props.sph_normals = args.get("sph-normals", "off").lower() == "on"
    props.compute_normals = args.get("normals", "off").lower() == "on"
    props.set_split_normals = args.get("normals", "off").lower() == "on"
    props.mesh_cleanup = args.get("mesh-cleanup", "on").lower() == "on"
    props.mesh_cleanup_limit_snapping_distance = True if "mesh-cleanup-snap-dist" in args else False
    props.mesh_cleanup_snapping_distance = float(args.get("mesh-cleanup-snap-dist", 0.5))
    props.subdomain_grid = args.get("subdomain-grid", "on").lower() == "on"
    props.subdomain_grid_auto_disable = args.get("subdomain-grid-auto-disable", "on").lower() == "on"
    props.subdomain_num_cubes_per_dim = int(args.get("subdomain-cubes", 64))
    
    props.particle_aabb = True if "particle-aabb-min" in args else False
    props.particle_aabb_min = args.get("particle-aabb-min", [-1.0, -1.0, -1.0])
    props.particle_aabb_max = args.get("particle-aabb-max", [1.0, 1.0, 1.0])
    
    props.mesh_aabb = True if "mesh-aabb-min" in args else False
    props.mesh_aabb_min = args.get("mesh-aabb-min", [-1.0, -1.0, -1.0])
    props.mesh_aabb_max = args.get("mesh-aabb-max", [1.0, 1.0, 1.0])
    props.mesh_aabb_clamp_vertices = args.get("mesh-aabb-clamp-vertices", "off").lower() == "on"

def props_to_cli_string(props):
    cli_string = ""
    
    cli_string += f" -r {props.particle_radius}"
    cli_string += f" --rest-density {props.rest_density}"
    cli_string += f" -c {props.cube_size}"
    cli_string += f" -l {props.smoothing_length}"
    cli_string += f" -t {props.iso_surface_threshold}"
    
    for attr in props.attributes:
        if attr.interpolate:
            cli_string += f" -a {attr.name}"
    
    cli_string += " --output-smoothing-weights=on" if props.output_smoothing_weights else " --output-smoothing-weights=off"
    cli_string += f" --mesh-smoothing-weights-normalization={props.mesh_smoothing_weights_normalization}"
    cli_string += f" --mesh-smoothing-iters={props.mesh_smoothing_iters}"
    cli_string += f" --normals-smoothing-iters={props.normals_smoothing_iters}"
    cli_string += " --sph-normals=on" if props.sph_normals else " --sph-normals=off"
    cli_string += " --normals=on" if props.compute_normals else " --normals=off"
    cli_string += " --mesh-cleanup=on" if props.mesh_cleanup else " --mesh-cleanup=off"
    cli_string += f" --mesh-cleanup-snap-dist={props.mesh_cleanup_snapping_distance}" if props.mesh_cleanup_limit_snapping_distance else ""
    
    cli_string += " --subdomain-grid=on" if props.subdomain_grid else " --subdomain-grid=off"
    cli_string += " --subdomain-grid-auto-disable=on" if props.subdomain_grid_auto_disable else " --subdomain-grid-auto-disable=off"
    cli_string += f" --subdomain-cubes={props.subdomain_num_cubes_per_dim}"
    
    if props.particle_aabb:
        cli_string += f" --particle-aabb-min {' '.join(map(str, props.particle_aabb_min))}"
        cli_string += f" --particle-aabb-max {' '.join(map(str, props.particle_aabb_max))}"
    
    if props.mesh_aabb:
        cli_string += f" --mesh-aabb-min {' '.join(map(str, props.mesh_aabb_min))}"
        cli_string += f" --mesh-aabb-max {' '.join(map(str, props.mesh_aabb_max))}"
        cli_string += " --mesh-aabb-clamp-vertices=on" if props.mesh_aabb_clamp_vertices else " --mesh-aabb-clamp-vertices=off"
    
    return cli_string

def parse_frame_string(frame_string):
    """The frames of a list like "4, 10-15, 23" in ascending order, raises a ValueError for invalid parts"""
    frames = set()
    for part in filter(None, map(str.strip, frame_string.split(','))):
        match = re.fullmatch(r"(-?\d+)(?:\s*-\s*(-?\d+))?", part)
        if match is None:
            raise ValueError(f"'{part}' is not a frame or a range like 10-15")
        start, end = int(match[1]), int(match[2] or match[1])
        if end < start:
            raise ValueError(f"'{part}' ends before it starts")
        frames.update(range(start, end + 1))
    return sorted(frames)

def draw_attribute_list(layout, props):
    layout.template_list("SPSF_UL_Attribute_List", "", props, "attributes", props, "selected_attribute_num", rows=4)
    if len(props.attributes) == 0:
        layout.label(text="No float, vector or color attributes", icon='INFO')
    layout.operator("splashsurf_studio.refresh_attributes", icon='FILE_REFRESH')

def reconstruction_properties_panel(layout, props):
    layout.prop(props, "particle_radius")
    layout.prop(props, "rest_density")
    layout.prop(props, "cube_size")
    layout.prop(props, "smoothing_length")
    layout.prop(props, "iso_surface_threshold")
    
    layout.prop(props, "output_smoothing_weights")
    layout.prop(props, "mesh_smoothing_weights_normalization")
    layout.prop(props, "mesh_smoothing_iters")
    
    box = layout.box()
    box.prop(props, "compute_normals")
    if props.compute_normals:
        box.prop(props, "sph_normals")
        box.prop(props, "normals_smoothing_iters")
        box.prop(props, "set_split_normals")
    
    # Mesh cleanup
    box = layout.box()
    box.prop(props, "mesh_cleanup")
    if props.mesh_cleanup:
        box.prop(props, "mesh_cleanup_limit_snapping_distance")
        if props.mesh_cleanup_limit_snapping_distance:
            box.prop(props, "mesh_cleanup_snapping_distance")
    
    # Subdomain grid
    box = layout.box()
    box.prop(props, "subdomain_grid")
    if props.subdomain_grid:
        box.prop(props, "subdomain_grid_auto_disable")
        box.prop(props, "subdomain_num_cubes_per_dim")
    
    # Particle AABB
    box = layout.box()
    box.prop(props, "particle_aabb")
    if props.particle_aabb:
        box.prop(props, "particle_aabb_min")
        box.prop(props, "particle_aabb_max")
        
    # Mesh AABB
    box = layout.box()
    box.prop(props, "mesh_aabb")
    if props.mesh_aabb:
        box.prop(props, "mesh_aabb_min")
        box.prop(props, "mesh_aabb_max")
        box.prop(props, "mesh_aabb_clamp_vertices")
