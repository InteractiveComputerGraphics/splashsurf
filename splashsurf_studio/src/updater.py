import traceback

import bpy
import numpy as np

from . import cache
from .utils import get_reconstructed_mesh_from_props, add_motion_blur_velocity, build_mesh_from_verts_tris, set_custom_normals, copy_materials, get_valid_surface_object, refresh_attribute_lists, InputNotAvailable

def update_reconstruction(scene, entry):
    """Updates the surface of a registered object, returns False if this failed and the surface was not changed"""
    cloud = entry.data_pointer
    surface = get_valid_surface_object(cloud, entry)
    props = cloud.render_reconstruction_properties if used_settings(scene) == 'RENDER' else cloud.viewport_reconstruction_properties
    
    mesh_with_data, point_attributes, error = get_reconstructed_mesh_from_props(scene, cloud, props)
    
    if error:
        new_error = scene.splashsurf_studio.errors.add()
        new_error.error = error
        new_error.obj = cloud.name
        return False
    
    mesh = mesh_with_data.mesh
    verts = mesh.vertices
    tris = mesh.triangles
    point_attributes = add_motion_blur_velocity(scene, cloud, props, point_attributes)
    
    # A cached mesh must not be overwritten: use the mesh that was shown before it again
    if surface.data.cached:
        old_mesh = surface.data
        surface.data = entry.uncached_mesh or bpy.data.meshes.new(name=f"{cloud.name}_Mesh")
        entry.uncached_mesh = None
        copy_materials(old_mesh, surface.data)
    
    # Update mesh
    mesh = surface.data
    build_mesh_from_verts_tris(mesh, verts, tris)
    
    # Set normals
    if props.compute_normals and props.set_split_normals:
        set_custom_normals(mesh, point_attributes["normals"])
    
    # Add all attributes to mesh
    for attr_name, data in point_attributes.items():
        if len(data.shape) > 1 and data.shape[1] == 3:
            attribute = mesh.attributes.new(name=attr_name, type='FLOAT_VECTOR', domain='POINT')
            attribute.data.foreach_set("vector", np.ascontiguousarray(data, dtype=np.float32).ravel())
        elif len(data.shape) > 1 and data.shape[1] == 4:
            attribute = mesh.attributes.new(name=attr_name, type='FLOAT_COLOR', domain='POINT')
            attribute.data.foreach_set("color", np.ascontiguousarray(data, dtype=np.float32).ravel())
        elif len(data.shape) == 1 or data.shape[1] == 1:
            if data.dtype == np.float32:
                attribute = mesh.attributes.new(name=attr_name, type='FLOAT', domain='POINT')
                attribute.data.foreach_set("value", data.ravel())
            elif data.dtype == np.uint64:
                # INT attributes are 32 bit: converting in numpy is much faster than letting Blender convert
                attribute = mesh.attributes.new(name=attr_name, type='INT', domain='POINT')
                attribute.data.foreach_set("value", data.ravel().astype(np.int32))
        else:
            print(f"Unsupported attribute shape {data.shape} or dtype {data.dtype} for attribute '{attr_name}'")
    
    mesh.update()
    return True

def is_cached_frame(scene):
    return any(part.frame == scene.frame_current for part in scene.splashsurf_studio.cached_frames)

def used_settings(scene):
    """The type of the reconstruction settings that are used for the current frame ('VIEWPORT' or 'RENDER')"""
    props = scene.splashsurf_studio
    if is_cached_frame(scene):
        return props.cache_settings
    return 'RENDER' if props.use_render_for_viewport or props.rendering else 'VIEWPORT'

def has_surface(entry):
    """Whether the surface of a registered object is updated (deleted inputs stay in the list until they are removed)"""
    return entry.generate and entry.data_pointer is not None and len(entry.data_pointer.users_collection) > 0

def update_entries(scene):
    """Shows the surfaces of the current frame, from the cache if possible"""
    for entry in scene.splashsurf_studio.data_objs:
        # An exception for one object must not stop the update of the other objects: it is logged like the errors
        # of the reconstruction
        try:
            if has_surface(entry):
                update_entry(scene, entry)
        except Exception as e:
            traceback.print_exc()
            new_error = scene.splashsurf_studio.errors.add()
            new_error.error = f"{type(e).__name__}: {e}"
            new_error.obj = entry.data_pointer.name if entry.data_pointer is not None else ""


def update_entry(scene, entry):
    cloud = entry.data_pointer
    surface = get_valid_surface_object(cloud, entry)
    
    use_cache = scene.splashsurf_studio.use_cache_during_render or not scene.splashsurf_studio.rendering
    cached_mesh = cache.find(scene.frame_current, cloud) if use_cache else None
    
    if cached_mesh is not None:
        old_mesh = surface.data
        surface.data = cached_mesh
        # Blender (5.3) can render a cached mesh with garbled normals if its 'custom_normal' attribute was accessed
        # through Python while it was shown before (e.g. by a script); tagging the mesh for an update avoids that
        cached_mesh.update()
        copy_materials(old_mesh, cached_mesh)
        
        # The mesh of the uncached frames is used again for the next one, its geometry is not needed until then
        if not old_mesh.cached:
            if old_mesh.users == 0:
                old_mesh.clear_geometry()
            unused_mesh = entry.uncached_mesh
            entry.uncached_mesh = old_mesh
            if unused_mesh is not None and unused_mesh.users == 0:
                bpy.data.meshes.remove(unused_mesh)
    
    else:
        # The lists of attributes follow the input (not during rendering, where the UI data is not changed)
        if not scene.splashsurf_studio.rendering:
            try:
                refresh_attribute_lists(scene, cloud)
            except InputNotAvailable:
                pass # Reported by the reconstruction
        
        # After an error the surface still shows another frame, which must not be cached for this one
        if update_reconstruction(scene, entry) and use_cache and is_cached_frame(scene):
            cache.store(scene.frame_current, cloud, entry.surface_pointer.data)

def update_shown_surface(scene, entry):
    """Updates the surface of the current frame after a setting was changed, also if the frame is cached"""
    if not has_surface(entry):
        return
    
    # The shown mesh is not cached anymore, so it is updated in place. If the reconstruction fails, the frame is
    # reconstructed on the next visit
    cached_mesh = cache.find(scene.frame_current, entry.data_pointer)
    if cached_mesh is not None:
        cache.release(cached_mesh)
    
    if update_reconstruction(scene, entry) and is_cached_frame(scene):
        cache.store(scene.frame_current, entry.data_pointer, entry.surface_pointer.data)
