import bpy
from .handlers import generate_mesh, toggle_rendering_off, toggle_rendering_on, ensure_frame_change_handlers, migrate_match_transforms, release_cached_meshes, update_particle_source, search_velocity_attribute, velocity_callback, simulation_fps_callback
from .properties import *
from .operators import *
from .panels import *
from . import cache

classes = [
    SPSF_Frame_Properties,
    SPSF_Data_Obj_Properties,
    SPSF_Attribute_Properties,
    SPSF_Error_Message_Properties,
    SPSF_Reconstruction_Properties,
    SPSF_Scene_Properties,
    SPSF_OT_Activate,
    SPSF_OT_Deactivate,
    SPSF_OT_Copy_To_Render,
    SPSF_OT_Copy_To_Viewport,
    SPSF_OT_Get_CLI_String,
    SPSF_OT_Parse_CLI_Args,
    SPSF_OT_Register,
    SPSF_OT_Refresh_Attributes,
    SPSF_OT_Unregister,
    SPSF_OT_Test_Render_Params,
    SPSF_OT_Clear_Errors,
    SPSF_OT_Show_Error,
    SPSF_OT_Add_Frames,
    SPSF_OT_Remove_Frame,
    SPSF_OT_Clear_Cache,
    SPSF_OT_Regenerate_Cache,
    SPSF_OT_Jump_To_Frame,
    SPSF_UL_Attribute_List,
    SPSF_UL_Data_Object_List,
    SPSF_UL_Error_List,
    SPSF_Selection_Panel,
    SPSF_UL_Frame_List,
    SPSF_Caching_Panel,
    SPSF_Error_Log_Panel,
    SPSF_Viewport_Settings_Panel,
    SPSF_Viewport_Attributes_Panel,
    SPSF_Viewport_Params_Panel,
    SPSF_Render_Settings_Panel,
    SPSF_Render_Attributes_Panel,
    SPSF_Render_Params_Panel,
    SPSF_Motion_Blur_Panel
]

def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    
    bpy.types.Object.viewport_reconstruction_properties = bpy.props.PointerProperty(type=SPSF_Reconstruction_Properties)
    bpy.types.Object.render_reconstruction_properties = bpy.props.PointerProperty(type=SPSF_Reconstruction_Properties)
    bpy.types.Scene.splashsurf_studio = bpy.props.PointerProperty(type=SPSF_Scene_Properties)
    bpy.types.Object.splashsurf_particle_source = bpy.props.EnumProperty(
        name="Particles From",
        description="Which part of the evaluated geometry of the input object provides the particles",
        items=[
            ('ALL', "Mesh and Points", "The vertices of the mesh and the points (e.g. from Geometry Nodes or a point cloud object)"),
            ('MESH', "Mesh Vertices", "Only the vertices of the mesh"),
            ('POINTS', "Points", "Only the points (e.g. from Geometry Nodes or a point cloud object)"),
        ],
        default='ALL',
        update=update_particle_source,
    )
    bpy.types.Object.splashsurf_velocity_attribute = bpy.props.StringProperty(
        name="Velocity",
        description="Vector attribute with the particle velocities (in units per second) that is interpolated onto the surface for motion blur in Cycles. It is stored in the attribute 'velocity' of the surface. Leave empty to disable it",
        default="",
        search=search_velocity_attribute,
        update=velocity_callback,
    )
    bpy.types.Object.splashsurf_use_simulation_fps = bpy.props.BoolProperty(
        name="Simulation Frame Rate",
        description="Enable if the frame rate of the simulation output differs from the frame rate of the scene, so that the length of the blur matches the motion that is visible between frames",
        default=False,
        update=simulation_fps_callback,
    )
    bpy.types.Object.splashsurf_simulation_fps = bpy.props.FloatProperty(
        name="Simulation Frame Rate",
        description="Number of simulation frames per second of simulated time (the velocities are scaled by scene frame rate / simulation frame rate). Assumes that every frame of the scene shows the next simulation frame",
        default=24.0,
        min=0.001,
        soft_min=1.0,
        soft_max=1000.0,
        update=simulation_fps_callback,
    )
    # State of the cached frames, see cache.py
    bpy.types.Mesh.cached = bpy.props.BoolProperty(default=False)
    bpy.types.Mesh.cached_frame = bpy.props.IntProperty()
    bpy.types.Mesh.cached_input = bpy.props.IntProperty()
    
    bpy.app.handlers.load_post.append(ensure_frame_change_handlers)
    bpy.app.handlers.load_post.append(migrate_match_transforms)
    bpy.app.handlers.load_post.append(release_cached_meshes)

    # Run once to ensure handlers are added when script is reloaded
    ensure_frame_change_handlers(None)
    
def unregister():
    # Only relevant if the add-on is reloaded
    cache.clear()
    
    for cls in classes:
        bpy.utils.unregister_class(cls)
    
    bpy.app.handlers.load_post.remove(ensure_frame_change_handlers)
    bpy.app.handlers.load_post.remove(migrate_match_transforms)
    bpy.app.handlers.load_post.remove(release_cached_meshes)
    
    if generate_mesh in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.remove(generate_mesh)
    if toggle_rendering_on in bpy.app.handlers.render_init:
        bpy.app.handlers.render_init.remove(toggle_rendering_on)
    if toggle_rendering_off in bpy.app.handlers.render_complete:
        bpy.app.handlers.render_complete.remove(toggle_rendering_off)
    if toggle_rendering_off in bpy.app.handlers.render_cancel:
        bpy.app.handlers.render_cancel.remove(toggle_rendering_off)
    
    del bpy.types.Object.viewport_reconstruction_properties
    del bpy.types.Object.render_reconstruction_properties
    del bpy.types.Scene.splashsurf_studio
    del bpy.types.Object.splashsurf_particle_source
    del bpy.types.Object.splashsurf_velocity_attribute
    del bpy.types.Object.splashsurf_use_simulation_fps
    del bpy.types.Object.splashsurf_simulation_fps
    del bpy.types.Mesh.cached
    del bpy.types.Mesh.cached_frame
    del bpy.types.Mesh.cached_input
