from contextlib import contextmanager

import bpy
from bpy.app.handlers import persistent

from . import cache
from .utils import get_selected_data_object, find_copy_transforms_constraint, set_match_transforms, refresh_attribute_lists, evaluated_input_geometry, particle_components, vector_attributes, InputNotAvailable
from .updater import update_entries, update_reconstruction

# Scene and frame of the last reconstruction of the current render
last_rendered = None

# Set while several properties are changed at once, see `single_update`
updates_suspended = False

def generate_mesh(scene):
    if not scene.splashsurf_studio.active:
        return
    
    # Motion blur evaluates subframes around the rendered frame. The surface of the frame is kept for them: rebuilding
    # it would multiply the reconstruction time and change its topology within the shutter time (a subframe before the
    # frame has the particles of the previous frame of a sequence). The motion of the object is still blurred.
    if scene.frame_subframe != 0.0:
        return
    
    # With motion blur, the render engines return to the frame after its subframes: the surface is still up to date
    if scene.splashsurf_studio.rendering:
        global last_rendered
        if last_rendered == (scene.session_uid, scene.frame_current):
            return
        last_rendered = (scene.session_uid, scene.frame_current)
    
    update_entries(scene)

def toggle_rendering_on(scene):
    global last_rendered
    last_rendered = None
    scene.splashsurf_studio.rendering = True

def toggle_rendering_off(scene):
    scene.splashsurf_studio.rendering = False

@persistent
def ensure_frame_change_handlers(_):
    if generate_mesh not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(generate_mesh)
    if toggle_rendering_on not in bpy.app.handlers.render_init:
        bpy.app.handlers.render_init.append(toggle_rendering_on)
    if toggle_rendering_off not in bpy.app.handlers.render_complete:
        bpy.app.handlers.render_complete.append(toggle_rendering_off)
    if toggle_rendering_off not in bpy.app.handlers.render_cancel:
        bpy.app.handlers.render_cancel.append(toggle_rendering_off)

@persistent
def release_cached_meshes(_):
    # Only the shown mesh is part of a saved file, and the identifiers of the inputs are only valid within a session
    cache.clear()

@contextmanager
def single_update(props, context):
    """Updates the surface only once after several reconstruction properties were changed, instead of for each of them"""
    global updates_suspended
    updates_suspended = True
    try:
        yield
    finally:
        updates_suspended = False
    property_callback(props, context)

def property_callback(self, context):
    if updates_suspended:
        return
    if context.scene.splashsurf_studio.update_on_change and context.scene.splashsurf_studio.active:
        obj = get_selected_data_object(context)
        scene = context.scene
        frame = scene.frame_current
        
        cache_frame = False
        for part in scene.splashsurf_studio.cached_frames:
            if frame == part.frame:
                cache_frame = True
                break
        
        # Only regenerate if edited property would get used for current reconstruction
        if cache_frame:
            if scene.splashsurf_studio.cache_settings != self.type:
                return
        elif (scene.splashsurf_studio.use_render_for_viewport and self.type == 'VIEWPORT') or (not scene.splashsurf_studio.use_render_for_viewport and self.type == 'RENDER'):
            return
        
        # Find the corresponding data object entry
        for entry in scene.splashsurf_studio.data_objs:
            if entry.data_pointer == obj:
                
                # Use correct reconstruction properties
                use_render_props = scene.splashsurf_studio.use_render_for_viewport or scene.splashsurf_studio.rendering
                if cache_frame:
                    match scene.splashsurf_studio.cache_settings:
                        case 'VIEWPORT':
                            use_render_props = False
                        case 'RENDER':
                            use_render_props = True
                    
                    # The shown mesh is not cached anymore, so it is updated in place. If the reconstruction fails, the
                    # frame is reconstructed on the next visit
                    cached_mesh = cache.find(frame, obj)
                    if cached_mesh is not None:
                        cache.release(cached_mesh)
                
                updated = update_reconstruction(scene, entry, use_render_props)
                
                if updated and cache_frame:
                    cache.store(frame, obj, entry.surface_pointer.data)
                
                break

# Callback to update the reconstruction once when the "Update on Change" property is turned on
def update_callback(_, context):
    # Call property callback for both reconstruction properties, property_callback will abort for the not used type
    property_callback(get_selected_data_object(context).viewport_reconstruction_properties, context)
    property_callback(get_selected_data_object(context).render_reconstruction_properties, context)
    
def get_entry_match_transforms(self):
    # The constraint of an existing surface is the actual state (it can also be added or removed by hand)
    if self.surface_pointer is not None:
        return find_copy_transforms_constraint(self) is not None
    return self.match_transforms_value

def set_entry_match_transforms(self, value):
    set_match_transforms(self, value)

@persistent
def migrate_match_transforms(_):
    """Moves the setting of files from version 1.1.0, which was the same for all objects, to the objects"""
    for scene in bpy.data.scenes:
        props = scene.splashsurf_studio
        if scene.library is None and not props.match_transforms:
            for entry in props.data_objs:
                entry.match_transforms_value = False
            props.match_transforms = True

def get_all_match_transforms(self):
    return all(entry.match_transforms for entry in self.data_objs)

def set_all_match_transforms(self, value):
    for entry in self.data_objs:
        set_match_transforms(entry, value)

def get_selected_data_obj_index(self):
    # The list follows the active object (the input or the surface of a registered object)
    active = bpy.context.view_layer.objects.active if bpy.context.view_layer else None
    if active is not None:
        for i, entry in enumerate(self.data_objs):
            if entry.data_pointer == active or entry.surface_pointer == active:
                return i
    elif 0 <= self.unavailable_data_obj_index < len(self.data_objs):
        return self.unavailable_data_obj_index
    return -1

def set_selected_data_obj_index(self, index):
    # Selecting an entry in the list makes its input the active (and only selected) object
    if not 0 <= index < len(self.data_objs):
        return
    obj = self.data_objs[index].data_pointer
    view_layer = bpy.context.view_layer
    if view_layer is None:
        return
    if obj is None or obj.name not in view_layer.objects:
        # E.g. a deleted input: it cannot be the active object, but has to be selected to remove it from the list
        view_layer.objects.active = None
        self.unavailable_data_obj_index = index
        return
    for selected in list(view_layer.objects.selected):
        selected.select_set(False)
    obj.select_set(True)
    view_layer.objects.active = obj

def search_velocity_attribute(self, context, edit_text):
    # Suggestions for the velocity attribute: the vector attributes of the particles
    try:
        geometry = evaluated_input_geometry(context.scene, self)
    except InputNotAvailable:
        return []
    return vector_attributes(particle_components(geometry, self.splashsurf_particle_source))

def update_particle_source(self, context):
    # The attributes that can be interpolated depend on the particle source
    if self.viewport_reconstruction_properties is not None:
        try:
            refresh_attribute_lists(context.scene, self)
        except InputNotAvailable:
            pass # The lists are updated when the input can be read again
