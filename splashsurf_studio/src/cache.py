"""The reconstructed surfaces of the "Cached Frames"

The state is stored in properties of the meshes instead of in Python: references to meshes become invalid on undo and
when a file is loaded, and undo also restores the previous content of a mesh together with these properties.
"""

import bpy

def find(frame, data_obj):
    """The cached surface mesh of an input object for a frame (or None)"""
    for mesh in bpy.data.meshes:
        if mesh.cached and mesh.cached_frame == frame and mesh.cached_input == data_obj.session_uid:
            return mesh
    return None

def store(frame, data_obj, mesh):
    mesh.cached = True
    mesh.cached_frame = frame
    mesh.cached_input = data_obj.session_uid

def release(mesh):
    """Removes a mesh from the cache; it is only deleted if it is not the mesh that is currently shown"""
    mesh.cached = False
    if mesh.users == 0:
        bpy.data.meshes.remove(mesh)

def remove_frame(frame):
    for mesh in [m for m in bpy.data.meshes if m.cached and m.cached_frame == frame]:
        release(mesh)

def clear():
    for mesh in [m for m in bpy.data.meshes if m.cached]:
        release(mesh)
