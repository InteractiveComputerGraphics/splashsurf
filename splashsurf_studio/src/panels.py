import bpy
import importlib

from .utils import get_selected_data_object, get_selected_entry, registration_problem, evaluated_particle_count, reconstruction_properties_panel, draw_attribute_list, velocity_attribute_problem, INPUT_OBJECT_TYPES

class SPSF_Panel:
    bl_space_type = 'VIEW_3D'
    bl_region_type = "UI"
    bl_category = "Splashsurf Studio"
    bl_context = "objectmode"

class SPSF_UL_Attribute_List(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname):
        layout.prop(item, "interpolate", text=item.name)
        
class SPSF_UL_Data_Object_List(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row()
        row.prop(item, "generate", text="")
        obj = item.data_pointer
        if obj is None or len(obj.users_collection) == 0:
            row.label(text=f"{obj.name if obj is not None else 'Input'} (deleted)", icon='ERROR')
            return
        row.label(text=obj.name)
        # Without emboss, a toggle looks the same on and off: the icon shows the state
        row.prop(item, "match_transforms", text="", icon='LINKED' if item.match_transforms else 'UNLINKED', emboss=False)

class SPSF_UL_Error_List(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        layout.label(text=f"'{item.obj}': {item.error}")

class SPSF_UL_Frame_List(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        layout.label(text=str(item.frame))
        
        op = layout.operator("splashsurf_studio.jump_to_frame", text="", icon='TRIA_RIGHT', emboss=False)
        op.frame = item.frame

class SPSF_Error_Log_Panel(SPSF_Panel, bpy.types.Panel):
    bl_label = "Error Log"
    bl_idname = "SPSF_PT_error_log"
    
    @classmethod
    def poll(cls, context):
        return len(context.scene.splashsurf_studio.errors) > 0
    
    def draw(self, context):
        layout = self.layout
        scene = context.scene
        
        layout.template_list("SPSF_UL_Error_List", "", scene.splashsurf_studio, "errors", scene.splashsurf_studio, "selected_error_index", rows=2)
        
        layout.operator("splashsurf_studio.show_error", icon='INFO', text="Expand Error")
        layout.operator("splashsurf_studio.clear_errors", icon='TRASH')

def draw_particle_count(layout, obj, counts):
    """Number of particles of an input object, split into mesh vertices and points if it has both"""
    if counts is None:
        return
    vertices, points = counts
    if vertices + points == 0:
        layout.label(text=f"'{obj.name}' has no particles", icon='ERROR')
        return
    layout.label(text=f"'{obj.name}': {vertices + points:,} particles", icon='POINTCLOUD_DATA')
    if vertices > 0 and points > 0:
        row = layout.row()
        row.enabled = False
        row.label(text=f"{vertices:,} vertices, {points:,} points", icon='BLANK1')

class SPSF_Selection_Panel(SPSF_Panel, bpy.types.Panel):
    bl_label = "Select Input"
    bl_idname = "SPSF_PT_select"
    
    def draw(self, context):
        layout = self.layout
        props = context.scene.splashsurf_studio
        
        if len(props.data_objs) == 0:
            # First steps, as long as nothing is registered
            col = layout.box().column(align=True)
            col.label(text="1. Select a mesh or point cloud object")
            col.label(text="2. Click + to add it")
            col.label(text="3. Click Activate Reconstruction")
        
        row = layout.row()
        row.template_list("SPSF_UL_Data_Object_List", "", props, "data_objs", props, "selected_data_obj_index", rows=2)
        col = row.column(align=True)
        col.operator("splashsurf_studio.register", text="", icon='ADD')
        col.operator("splashsurf_studio.unregister", text="", icon='REMOVE')
        
        # The registered object of the active object, or what + would do with the active object
        entry = get_selected_entry(context)
        if entry is not None:
            obj = entry.data_pointer
            draw_particle_count(layout, obj, evaluated_particle_count(context, obj))
            if obj.hide_viewport:
                layout.label(text="Disabled in viewports: not updated", icon='ERROR')
            layout.prop(obj, "splashsurf_particle_source", text="From")
            layout.prop(entry, "match_transforms", text=f"Match Transforms of '{obj.name}'")
        else:
            problem = registration_problem(context)
            if problem is not None:
                layout.label(text=problem, icon='INFO')
            else:
                obj = context.active_object
                draw_particle_count(layout, obj, evaluated_particle_count(context, obj))
                layout.label(text="Click + to add it", icon='INFO')
        
        if len(props.data_objs) > 1:
            layout.prop(props, "match_all_transforms")
        
        if props.active:
            layout.label(text="Active: updates on frame change", icon='CHECKMARK')
            layout.operator("splashsurf_studio.deactivate", icon='PAUSE')
        else:
            layout.operator("splashsurf_studio.activate", text="Activate Reconstruction", icon='PLAY')
        
        row = layout.row()
        row.enabled = False
        row.label(text=f"pySplashsurf v{importlib.metadata.version('pysplashsurf')}")
        
class SPSF_Viewport_Settings_Panel(SPSF_Panel, bpy.types.Panel):
    bl_label = "Viewport Settings"
    bl_idname = "SPSF_PT_viewport"
    bl_options = {'DEFAULT_CLOSED'}
    
    @classmethod
    def poll(cls, context):
        obj = get_selected_data_object(context)
        return obj is not None
    
    def draw(self, context):
        layout = self.layout
        
        layout.label(text=f"Editing: {get_selected_data_object(context).name}")
        
        layout.prop(context.scene.splashsurf_studio, "use_render_for_viewport")
        
        layout.operator("splashsurf_studio.copy_to_render")
        
        op = layout.operator("splashsurf_studio.parse_cli_string")
        op.is_render_props = False
        op = layout.operator("splashsurf_studio.get_cli_string")
        op.is_render_props = False
        
        layout.prop(context.scene.splashsurf_studio, "update_on_change")

class SPSF_Viewport_Attributes_Panel(SPSF_Panel, bpy.types.Panel):
    bl_label = "Attributes to Interpolate"
    bl_parent_id = "SPSF_PT_viewport"
    bl_idname = "SPSF_PT_viewport_attrs"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        obj = get_selected_data_object(context)
        
        draw_attribute_list(layout, obj.viewport_reconstruction_properties)

class SPSF_Viewport_Params_Panel(SPSF_Panel, bpy.types.Panel):
    bl_label = "Parameters"
    bl_parent_id = "SPSF_PT_viewport"
    bl_idname = "SPSF_PT_viewport_params"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        obj = get_selected_data_object(context)
        
        reconstruction_properties_panel(layout, obj.viewport_reconstruction_properties)

class SPSF_Render_Settings_Panel(SPSF_Panel, bpy.types.Panel):
    bl_label = "Render Settings"
    bl_idname = "SPSF_PT_render"
    bl_options = {'DEFAULT_CLOSED'}
    
    @classmethod
    def poll(cls, context):
        obj = get_selected_data_object(context)
        return obj is not None and obj.type in INPUT_OBJECT_TYPES
    
    def draw(self, context):
        layout = self.layout
        
        layout.label(text=f"Editing: {get_selected_data_object(context).name}")
        
        layout.operator("splashsurf_studio.copy_to_viewport")
        layout.operator("splashsurf_studio.test_render_params")
        
        op = layout.operator("splashsurf_studio.parse_cli_string")
        op.is_render_props = True
        op = layout.operator("splashsurf_studio.get_cli_string")
        op.is_render_props = True

class SPSF_Render_Attributes_Panel(SPSF_Panel, bpy.types.Panel):
    bl_label = "Attributes to Interpolate"
    bl_parent_id = "SPSF_PT_render"
    bl_idname = "SPSF_PT_render_attrs"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        obj = get_selected_data_object(context)
        
        draw_attribute_list(layout, obj.render_reconstruction_properties)
        
class SPSF_Render_Params_Panel(SPSF_Panel, bpy.types.Panel):
    bl_label = "Parameters"
    bl_parent_id = "SPSF_PT_render"
    bl_idname = "SPSF_PT_render_params"
    bl_options = {'DEFAULT_CLOSED'}

    def draw(self, context):
        layout = self.layout
        obj = get_selected_data_object(context)
        
        reconstruction_properties_panel(layout, obj.render_reconstruction_properties)

class SPSF_Motion_Blur_Panel(SPSF_Panel, bpy.types.Panel):
    bl_label = "Motion Blur"
    bl_idname = "SPSF_PT_motion_blur"
    bl_options = {'DEFAULT_CLOSED'}
    
    @classmethod
    def poll(cls, context):
        obj = get_selected_data_object(context)
        return obj is not None and obj.type in INPUT_OBJECT_TYPES
    
    def draw(self, context):
        layout = self.layout
        obj = get_selected_data_object(context)
        
        layout.label(text=f"Editing: {obj.name}")
        layout.prop(obj, "splashsurf_velocity_attribute", placeholder="Off")
        problem = velocity_attribute_problem(context, obj)
        if problem is not None:
            layout.label(text=problem, icon='ERROR')
        
        column = layout.column()
        column.active = obj.splashsurf_velocity_attribute != ""
        column.prop(obj, "splashsurf_use_simulation_fps")
        row = column.row()
        row.enabled = obj.splashsurf_use_simulation_fps
        row.prop(obj, "splashsurf_simulation_fps", text="Frames per Second")
        
        if obj.splashsurf_velocity_attribute != "":
            render = context.scene.render
            if render.engine != 'CYCLES':
                layout.label(text="Only supported by Cycles", icon='INFO')
            elif not render.use_motion_blur:
                layout.label(text="Off in the render settings", icon='INFO')

class SPSF_Caching_Panel(SPSF_Panel, bpy.types.Panel):
    bl_label = "Cached Frames"
    bl_idname = "SPSF_PT_caching"
    bl_options = {'DEFAULT_CLOSED'}
    
    @classmethod
    def poll(cls, context):
        return len(context.scene.splashsurf_studio.data_objs) > 0
    
    def draw(self, context):
        layout = self.layout
        scene = context.scene
        
        layout.prop(scene.splashsurf_studio, "cache_settings")
        
        row = layout.row()
        row.template_list("SPSF_UL_Frame_List", "", scene.splashsurf_studio, "cached_frames", scene.splashsurf_studio, "selected_cached_frame_index", rows=2)
        col = row.column(align=True)
        col.operator("splashsurf_studio.add_frames", text="", icon='ADD')
        col.operator("splashsurf_studio.remove_frame", text="", icon='REMOVE')
        
        layout.operator("splashsurf_studio.clear_cache", icon='TRASH')
        layout.operator("splashsurf_studio.regenerate_cache")
        
        layout.prop(scene.splashsurf_studio, "use_cache_during_render")