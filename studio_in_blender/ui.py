"""Panels (Render and Material properties) and the operators."""
from __future__ import annotations

import bpy

from . import frame, props
from .engine import RobloxStudioEngine

ENGINE = RobloxStudioEngine.bl_idname
DISPLAY = {"view_transform": "Standard", "look": "None", "exposure": 0.0, "gamma": 1.0}


EEVEE_IDS = {"BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"}       # 4.2-4.4 call it EEVEE_NEXT, 5.x EEVEE again


def eevee_id() -> str:
    """The EEVEE engine id this Blender knows (the fallback engine when leaving the preview)."""
    return "BLENDER_EEVEE_NEXT" if (4, 2, 0) <= bpy.app.version < (5, 0, 0) else "BLENDER_EEVEE"


def display_ok(scene) -> bool:
    v = scene.view_settings
    return (v.view_transform == DISPLAY["view_transform"] and v.look == DISPLAY["look"]
            and abs(v.exposure) < 1e-6 and abs(v.gamma - 1.0) < 1e-6)


def _set_display(scene):
    v = scene.view_settings
    for k, val in DISPLAY.items():
        setattr(v, k, val)
    scene.render.dither_intensity = 0.0


class _EnginePanel:
    bl_space_type = "PROPERTIES"
    bl_region_type = "WINDOW"
    COMPAT_ENGINES = {ENGINE}

    @classmethod
    def poll(cls, context):
        return context.engine in cls.COMPAT_ENGINES


class ROBLOX_PT_lighting(_EnginePanel, bpy.types.Panel):
    bl_label = "Roblox Lighting"
    bl_context = "render"

    def draw(self, context):
        s = context.scene.roblox
        self.layout.operator("roblox.default_place", icon="LOOP_BACK")
        col = self.layout.column()
        col.use_property_split = True
        if not display_ok(context.scene):
            box = self.layout.box()
            box.label(text="Colour management is not Standard: colours will not match Studio", icon="ERROR")
            box.operator("roblox.fix_display")
        off = frame.disabled_labels()
        if off:
            self.layout.label(text="Turned off after an error: " + ", ".join(off) + " (details in the system console)", icon="ERROR")
        for p in ("clock_time", "geographic_latitude", "brightness", "ambient", "outdoor_ambient", "color_shift_top",
                  "color_shift_bottom", "environment_diffuse_scale", "environment_specular_scale",
                  "exposure_compensation", "global_shadows", "shadow_softness"):
            col.prop(s, p)


class ROBLOX_PT_atmosphere(_EnginePanel, bpy.types.Panel):
    bl_label = "Atmosphere and Sky"
    bl_context = "render"
    bl_parent_id = "ROBLOX_PT_lighting"

    def draw_header(self, context):
        self.layout.prop(context.scene.roblox, "atmosphere", text="")

    def draw(self, context):
        s = context.scene.roblox
        col = self.layout.column()
        col.use_property_split = True
        sub = col.column()
        sub.active = s.atmosphere
        for p in ("atmosphere_density", "atmosphere_offset", "atmosphere_color", "atmosphere_decay",
                  "atmosphere_glare", "atmosphere_haze"):
            sub.prop(s, p)
        col.separator()
        for p in ("celestial_bodies_shown", "sun_texture", "sun_angular_size", "moon_angular_size"):
            col.prop(s, p)


class ROBLOX_PT_effects(_EnginePanel, bpy.types.Panel):
    bl_label = "Post Effects"
    bl_context = "render"
    bl_parent_id = "ROBLOX_PT_lighting"

    def draw(self, context):
        s = context.scene.roblox
        col = self.layout.column()
        col.use_property_split = True
        col.prop(s, "tonemapper")
        col.prop(s, "bloom")
        sub = col.column(); sub.active = s.bloom
        for p in ("bloom_intensity", "bloom_size", "bloom_threshold"):
            sub.prop(s, p)
        col.prop(s, "sunrays")
        sub = col.column(); sub.active = s.sunrays
        for p in ("sunrays_intensity", "sunrays_spread"):
            sub.prop(s, p)


class ROBLOX_PT_scene(_EnginePanel, bpy.types.Panel):
    bl_label = "Scene and Quality"
    bl_context = "render"
    bl_parent_id = "ROBLOX_PT_lighting"

    def draw(self, context):
        s = context.scene.roblox
        col = self.layout.column()
        col.use_property_split = True
        col.prop(s, "baseplate")
        sub = col.column(); sub.active = s.baseplate
        sub.prop(s, "baseplate_color")
        col.prop(s, "hbao")
        col.prop(s, "ao_patterns")
        col.prop(s, "voxel_skylight")
        col.label(text="1 Blender unit = 1 stud; Blender front (-Y) = Studio front", icon="INFO")


def _alpha_wired(mat) -> bool:
    """The material's Alpha comes from its base colour texture."""
    try:
        from .surface import read_material
        return read_material(mat).alpha_from_base
    except Exception:                                    # noqa: BLE001 - a hint must never break the panel
        return False


class ROBLOX_PT_material(_EnginePanel, bpy.types.Panel):
    bl_label = "Roblox Surface"
    bl_context = "material"

    @classmethod
    def poll(cls, context):
        return super().poll(context) and context.material is not None

    def draw(self, context):
        r = context.material.roblox
        col = self.layout.column()
        col.use_property_split = True
        col.prop(r, "surface_mode")
        if r.surface_mode == "SURFACEAPPEARANCE":
            for p in ("alpha_mode", "surface_color", "part_color", "emissive_tint", "emissive_strength"):
                col.prop(r, p)
                if p == "alpha_mode" and r.alpha_mode == "OVERLAY" and _alpha_wired(context.material):
                    col.label(text="Overlay fills see-through areas with Part Color. Use Transparency to see through.",
                              icon="INFO")
        else:
            col.prop(r, "plastic_roughness")
        col.prop(r, "double_sided")
        col.label(text="Maps come from the Principled BSDF's image textures", icon="INFO")


# ---------------------------------------------------------------------------------------------
# Entering / leaving the preview
# ---------------------------------------------------------------------------------------------
_PREVIEW_AREAS: set = set()  # area pointers showing the preview (to notice a switch to another shading)


def _view3d_space(context):
    sp = context.space_data
    return sp if sp is not None and sp.type == "VIEW_3D" else None


def preview_active(context) -> bool:
    sp = _view3d_space(context)
    return context.scene.render.engine == ENGINE and (sp is None or sp.shading.type == "RENDERED")


def enter_preview(context):
    """Roblox Studio engine, Standard colour management, Rendered shading; the user's settings are saved."""
    scene, s, space = context.scene, context.scene.roblox, _view3d_space(context)
    if scene.render.engine != ENGINE:
        v = scene.view_settings
        s.saved_engine = scene.render.engine
        s.saved_view = repr({"view_transform": v.view_transform, "look": v.look, "exposure": v.exposure,
                             "gamma": v.gamma, "dither": scene.render.dither_intensity,
                             "shading": space.shading.type if space else ""})
        scene.render.engine = ENGINE
        _set_display(scene)
    if space:
        space.shading.type = "RENDERED"
    from . import scene as scene_mod
    scene_mod.grid_image(create=True)                 # the Baseplate's grid (cannot be made while drawing)
    _sync_views()


def exit_preview(context, shading: str = ""):
    """Restore the saved engine and colour management; `shading` (or the saved one) for the 3D View."""
    import ast
    scene, s, space = context.scene, context.scene.roblox, _view3d_space(context)
    saved = ast.literal_eval(s.saved_view) if s.saved_view else {}
    if scene.render.engine == ENGINE:
        scene.render.engine = s.saved_engine or eevee_id()
        v = scene.view_settings
        for k in ("view_transform", "look", "exposure", "gamma"):
            if k in saved:
                try:
                    setattr(v, k, saved[k])
                except TypeError:
                    pass
        if "dither" in saved:
            scene.render.dither_intensity = saved["dither"]
    s.saved_engine = ""
    s.saved_view = ""
    _PREVIEW_AREAS.clear()
    target = shading or saved.get("shading", "")
    if space and target:
        space.shading.type = target


def _sync_views():
    """Leave the preview when the user picks another shading from Blender's own header buttons (the
    viewport lens is never touched). Runs on a timer, twice a second; it only reads a few properties."""
    try:
        wm = bpy.context.window_manager
    except AttributeError:
        return 0.5
    for win in wm.windows:
        scene = win.scene
        previewing = scene.render.engine == ENGINE
        for area in win.screen.areas:
            if area.type != "VIEW_3D":
                continue
            sp, ptr = area.spaces.active, area.as_pointer()
            if previewing and sp.shading.type == "RENDERED":
                _PREVIEW_AREAS.add(ptr)
            elif previewing and ptr in _PREVIEW_AREAS and scene.roblox.saved_engine:
                # Wireframe / Solid / Material Preview picked from Blender's header: leave the preview
                with bpy.context.temp_override(window=win, area=area, scene=scene):
                    exit_preview(bpy.context, shading=sp.shading.type)
    return 0.5


class ROBLOX_OT_toggle_preview(bpy.types.Operator):
    """Switch the scene to the Roblox Studio preview (engine, Rendered shading, Standard colour) and back"""
    bl_idname = "roblox.toggle_preview"
    bl_label = "Roblox Studio Preview"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        if preview_active(context):
            exit_preview(context)
        else:
            enter_preview(context)
        return {"FINISHED"}


class ROBLOX_OT_shading(bpy.types.Operator):
    """Viewport shading, with Studio Preview as a fifth choice: picking any of the other four leaves the
    preview and restores your engine and colour settings"""
    bl_idname = "roblox.shading"
    bl_label = "Viewport Shading"
    bl_options = {"REGISTER", "UNDO"}

    type: bpy.props.EnumProperty(items=(
        ("WIREFRAME", "Wireframe", "", "SHADING_WIRE", 0),
        ("SOLID", "Solid", "", "SHADING_SOLID", 1),
        ("MATERIAL", "Material Preview", "", "SHADING_TEXTURE", 2),
        ("RENDERED", "Rendered", "", "SHADING_RENDERED", 3),
        ("STUDIO", "Studio Preview", "Roblox Studio's rendering of a default new place", "WORLD", 4)))

    @classmethod
    def poll(cls, context):
        return _view3d_space(context) is not None

    def execute(self, context):
        if self.type == "STUDIO":
            if not preview_active(context):
                enter_preview(context)
        elif context.scene.render.engine == ENGINE:
            exit_preview(context, shading=self.type)
        else:
            _view3d_space(context).shading.type = self.type
        return {"FINISHED"}


class ROBLOX_MT_shading_pie(bpy.types.Menu):
    """Blender's shading pie (Z) with Studio Preview added (top left, numpad 7)"""
    bl_idname = "ROBLOX_MT_shading_pie"
    bl_label = "Shading"

    def draw(self, context):
        pie = self.layout.menu_pie()
        studio = preview_active(context)
        current = "STUDIO" if studio else context.space_data.shading.type
        # same order as Blender's pie: left, right, bottom, top, then top-left
        for key, text, icon in (("WIREFRAME", "Wireframe", "SHADING_WIRE"), ("SOLID", "Solid", "SHADING_SOLID"),
                                ("MATERIAL", "Material Preview", "SHADING_TEXTURE"),
                                ("RENDERED", "Rendered", "SHADING_RENDERED"), ("STUDIO", "Studio Preview", "WORLD")):
            pie.operator(ROBLOX_OT_shading.bl_idname, text=text, icon=icon, depress=(current == key)).type = key


def header_button(self, context):
    """A fifth shading button beside Blender's four in the 3D Viewport header."""
    if context.space_data is None or context.space_data.type != "VIEW_3D":
        return
    row = self.layout.row(align=True)
    row.operator(ROBLOX_OT_toggle_preview.bl_idname, text="", icon="WORLD", depress=preview_active(context))


class ROBLOX_OT_default_place(bpy.types.Operator):
    """Reset Lighting, Atmosphere, Sky and post effects to Roblox Studio's default new place (the optional
    Baseplate goes back to off)"""
    bl_idname = "roblox.default_place"
    bl_label = "Reset to Default Place"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        props.reset_to_default_place(context.scene.roblox)
        return {"FINISHED"}


class ROBLOX_OT_fix_display(bpy.types.Operator):
    """Set the view transform to Standard (look None, exposure 0, gamma 1, no dither): the engine outputs
    final display colours"""
    bl_idname = "roblox.fix_display"
    bl_label = "Use Standard Colour Management"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        _set_display(context.scene)
        return {"FINISHED"}


def menu_func(self, context):
    self.layout.separator()
    self.layout.operator(ROBLOX_OT_toggle_preview.bl_idname, icon="SHADING_RENDERED")


CLASSES = (ROBLOX_PT_lighting, ROBLOX_PT_atmosphere, ROBLOX_PT_effects, ROBLOX_PT_scene, ROBLOX_PT_material,
           ROBLOX_OT_toggle_preview, ROBLOX_OT_shading, ROBLOX_MT_shading_pie, ROBLOX_OT_default_place,
           ROBLOX_OT_fix_display)
_ADDED: list = []
_KEYMAPS: list = []
# Blender panels to show with this engine too (materials, object data); render-setting panels stay hidden
_SHARED_CONTEXTS = {"material", "data", "object", "texture", "particle", "physics", "constraint", "modifier",
                    "bone", "bone_constraint", "view_layer"}


def _share_panel(ce) -> bool:
    """Show a Blender panel with this engine too: add it to the panel's COMPAT_ENGINES in place. A set or
    list (Blender's own panels use sets) is extended; a tuple or frozenset is left as its owner made it."""
    if isinstance(ce, set):
        ce.add(ENGINE)
        return True
    if isinstance(ce, list):
        ce.append(ENGINE)
        return True
    return False


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    for p in bpy.types.Panel.__subclasses__():
        try:                                              # another add-on's panel can never stop us loading
            ce = getattr(p, "COMPAT_ENGINES", None)
            if ce is None or ENGINE in ce or not any(e in ce for e in EEVEE_IDS):   # ce may be a set, list or tuple
                continue
            if getattr(p, "bl_context", "") in _SHARED_CONTEXTS and _share_panel(ce):
                _ADDED.append(p)
        except Exception:
            continue
    bpy.types.VIEW3D_MT_view.append(menu_func)
    bpy.types.VIEW3D_HT_header.append(header_button)
    kc = bpy.context.window_manager.keyconfigs.addon
    if kc:
        km = kc.keymaps.new(name="3D View", space_type="VIEW_3D")
        kmi = km.keymap_items.new(ROBLOX_OT_toggle_preview.bl_idname, "R", "PRESS", ctrl=True, alt=True)
        _KEYMAPS.append((km, kmi))
        kmi = km.keymap_items.new("wm.call_menu_pie", "Z", "PRESS")       # Blender's shading pie + Studio
        kmi.properties.name = ROBLOX_MT_shading_pie.bl_idname
        _KEYMAPS.append((km, kmi))
    if not bpy.app.timers.is_registered(_sync_views):
        bpy.app.timers.register(_sync_views, first_interval=0.5, persistent=True)


def unregister():
    for km, kmi in _KEYMAPS:
        km.keymap_items.remove(kmi)
    _KEYMAPS.clear()
    if bpy.app.timers.is_registered(_sync_views):
        bpy.app.timers.unregister(_sync_views)
    bpy.types.VIEW3D_HT_header.remove(header_button)
    bpy.types.VIEW3D_MT_view.remove(menu_func)
    for p in _ADDED:
        ce = getattr(p, "COMPAT_ENGINES", None)
        try:
            if isinstance(ce, set):
                ce.discard(ENGINE)
            elif isinstance(ce, list) and ENGINE in ce:
                ce.remove(ENGINE)
        except Exception:
            pass
    _ADDED.clear()
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)
