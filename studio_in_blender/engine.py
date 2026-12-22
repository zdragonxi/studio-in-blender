"""The "Roblox Studio" render engine: viewport only (Rendered shading). Final renders are not supported."""
from __future__ import annotations

import time

import bpy
import gpu
import numpy as np
from gpu_extras.presets import draw_texture_2d

from . import gpu_util as gu, props

GEOMETRY_TYPES = {"MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES"}
SKYLIGHT_SETTLE = 0.5        # seconds of unchanged geometry before the voxel skylight is re-baked
SLOW_EXTRACT = 0.04          # meshes whose re-extraction takes longer than this (s) are updated ...
EDIT_SETTLE = 0.25           # ... once their edits (Edit Mode, sculpting, modifiers) pause this long
_NO_TANGENTS: set = set()    # objects already reported as having no usable tangents (logged once)
_ENGINES: list = []          # weak references to live viewport engines (for the deferred-update timer)


def _tag_view3d_redraw():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()
    return None                                           # one-shot timer


def _flush_deferred():
    """Timer: once deferred mesh edits have paused for EDIT_SETTLE, ask their engines for a view_update."""
    again = None
    for ref in list(_ENGINES):
        eng = ref()
        if eng is None:
            _ENGINES.remove(ref)
            continue
        try:
            if eng.deferred:
                if time.monotonic() - max(eng.deferred.values()) >= EDIT_SETTLE:
                    eng.tag_update()
                    _tag_view3d_redraw()
                else:
                    again = 0.05
        except ReferenceError:                            # engine freed by Blender
            _ENGINES.remove(ref)
    return again


def _make_grid_image():
    from . import scene as scene_mod
    scene_mod.grid_image(create=True)
    _tag_view3d_redraw()
    return None


class RobloxStudioEngine(bpy.types.RenderEngine):
    bl_idname = "ROBLOX_STUDIO"
    bl_label = "Roblox Studio"
    bl_use_preview = False
    bl_use_eevee_viewport = True                          # Material Preview keeps working (EEVEE)

    def __init__(self, *args, **kwargs):
        # Blender 4.4+ constructs bpy subclasses with arguments that must reach bpy_struct; 4.3 passes none
        super().__init__(*args, **kwargs)
        self.renderer = None
        self.parts = {}                                   # object name -> [MeshPart]
        self.materials = {}                               # object name -> [MaterialInputs per slot]
        self.items = []
        self.light_key = None
        self.geometry_changed_at = 0.0
        self._sky_key, self._sky_changed = None, 0.0
        self.update_error = None
        self._reported = set()
        self.extract_s = {}                               # object name -> last extraction time (s)
        self.deferred = {}                                # object name -> time of its latest deferred edit
        self.error = None
        import weakref
        _ENGINES.append(weakref.ref(self))

    # ------------------------------------------------------------------------------------------
    def render(self, depsgraph):
        self.report({"ERROR"}, "Roblox Studio is a viewport engine: use Rendered shading in the 3D Viewport")

    def view_update(self, context, depsgraph):
        try:
            self._view_update(depsgraph)
            self.update_error = None
        except Exception as e:                            # shown in the viewport by view_draw
            self.update_error = self._failure(e)

    def _failure(self, e) -> str:
        """One console line + traceback per distinct failure; the message the viewport shows."""
        import traceback
        msg = f"Roblox Studio: {type(e).__name__}: {e}"
        if msg not in self._reported:
            self._reported.add(msg)
            print(msg, flush=True)
            print(traceback.format_exc(), flush=True)
        return msg

    @staticmethod
    def _draw_message(msg: str, w: int, h: int):
        """Draw a failure over the viewport (never a silent gray)."""
        import blf
        import textwrap
        gpu.state.blend_set("ALPHA")
        font = 0
        blf.size(font, 14)
        blf.color(font, 1.0, 0.85, 0.35, 1.0)
        lines = (["Roblox Studio preview could not draw this view:"] + textwrap.wrap(msg, 110)
                 + [gu.console_hint()])
        for i, line in enumerate(lines):
            blf.position(font, 70, h - 120 - 20 * i, 0)           # clear of the toolbar and view label
            blf.draw(font, line)
        gpu.state.blend_set("NONE")

    def _view_update(self, depsgraph):
        from . import surface
        first = not self.parts and not self.items
        dirty_geo, dirty_mesh, dirty_mat = set(), set(), False
        for u in depsgraph.updates:
            idb = u.id
            if isinstance(idb, bpy.types.Object) and u.is_updated_geometry:
                dirty_geo.add(idb.original.name)
            elif isinstance(idb, bpy.types.Mesh):
                dirty_mesh.add(idb.original.name)
            elif isinstance(idb, (bpy.types.Material, bpy.types.ShaderNodeTree, bpy.types.Image)):
                dirty_mat = True
            elif isinstance(idb, bpy.types.Object) and u.is_updated_shading:
                dirty_mat = True
        seen, items = set(), []
        for inst in depsgraph.object_instances:
            ob = inst.object
            if ob.type not in GEOMETRY_TYPES:
                continue
            name = ob.original.name
            data_name = ob.original.data.name if ob.original.data is not None else ""
            if name not in seen:
                seen.add(name)
                if first or name not in self.materials or dirty_mat or name in dirty_geo:
                    self.materials[name] = [surface.read_material(s.material) for s in ob.material_slots] or \
                        [surface.read_material(None)]
                need_tan = any(m.normal_image is not None for m in self.materials[name])   # MikkTSpace is costly
                have = self.parts.get(name)
                edited = name in dirty_geo or data_name in dirty_mesh
                now = time.monotonic()
                if edited and have is not None and self.extract_s.get(name, 0.0) > SLOW_EXTRACT:
                    # a heavy mesh being edited: keep showing the last extraction until the edits pause
                    self.deferred[name] = now
                    if not bpy.app.timers.is_registered(_flush_deferred):
                        bpy.app.timers.register(_flush_deferred, first_interval=EDIT_SETTLE)
                elif (first or have is None or edited
                        or (need_tan and have and not have[0].cache.get("tangents", True))
                        or (name in self.deferred and now - self.deferred[name] >= EDIT_SETTLE)):
                    t0 = time.perf_counter()
                    self.parts[name] = self._extract(ob, need_tan)
                    if any(p.cache.get("tangents_failed") for p in self.parts[name]) and name not in _NO_TANGENTS:
                        _NO_TANGENTS.add(name)
                        print(f"Roblox Studio: {name}: no tangents could be made (missing or degenerate UVs), "
                              "so its normal map is ignored", flush=True)
                    self.extract_s[name] = time.perf_counter() - t0
                    self.deferred.pop(name, None)
                    self.geometry_changed_at = now
            mats = self.materials[name]
            key = (name, tuple(inst.persistent_id) if inst.is_instance else ())
            mw = inst.matrix_world.copy()
            for part in self.parts[name]:
                mi = mats[min(part.material_index, len(mats) - 1)]
                items.append(surface.SceneItem(part, mw, mi, key=key))
        for name in list(self.parts):
            if name not in seen:
                del self.parts[name]
                self.materials.pop(name, None)
                self.extract_s.pop(name, None)
                self.deferred.pop(name, None)
                self.geometry_changed_at = time.monotonic()
        self.items = items

    @staticmethod
    def _extract(ob, tangents=True):
        from . import surface
        try:
            me = ob.to_mesh()
        except RuntimeError:
            return []
        try:
            return surface.extract_mesh(me, tangents) if me is not None else []
        finally:
            ob.to_mesh_clear()

    # ------------------------------------------------------------------------------------------
    def _skylight(self, s, items):
        """Voxel skylight without stalling the viewport: re-bake in a background thread once the voxelized
        geometry (meshes and transforms) has been still for SKYLIGHT_SETTLE seconds; until then the last
        bake is shown. The finished bake is identical to a blocking one."""
        from . import skylight
        grid = self.renderer.skylight
        grid.poll()
        if not s.voxel_skylight:
            return
        key = skylight.geometry_key(items)
        now = time.monotonic()
        if key != self._sky_key:
            self._sky_key, self._sky_changed = key, now
        if key in (grid.key, grid.failed_key):          # baked, or failed for this geometry (kept the last bake)
            return
        wait = SKYLIGHT_SETTLE - (now - self._sky_changed)
        if wait <= 0.0:
            grid.start(items, key)
        if not bpy.app.timers.is_registered(_tag_view3d_redraw):   # come back to start / collect the bake
            bpy.app.timers.register(_tag_view3d_redraw, first_interval=max(wait, 0.1))

    def view_draw(self, context, depsgraph):
        from . import frame, scene as scene_mod
        scene = depsgraph.scene
        s = scene.roblox
        region, rv3d = context.region, context.region_data
        w, h = region.width, region.height
        if w < 4 or h < 4:
            return
        try:
            if self.renderer is None:
                self.renderer = frame.Renderer()
            lighting, atmosphere, sky, effects = props.lighting_dicts(s)
            key = repr((lighting, atmosphere, sky))
            if key != self.light_key:
                self.renderer.set_lighting(lighting, atmosphere, sky)
                self.light_key = key
            items = list(self.items)
            if s.baseplate:
                if scene_mod.grid_image(create=False) is None:
                    if not bpy.app.timers.is_registered(_make_grid_image):
                        bpy.app.timers.register(_make_grid_image, first_interval=0.0)
                bkey = (tuple(s.baseplate_color), scene_mod.grid_image(create=False) is not None)
                if getattr(self, "_baseplate_key", None) != bkey:     # built once: keeps its GPU batches
                    self._baseplate = scene_mod.baseplate_items(bkey[0])
                    self._baseplate_key = bkey
                items += self._baseplate
            frame.optional_pass("skylight", lambda: self._skylight(s, items))   # background bake + upload
            disp, _, _ = self.renderer.render(
                items, np.array(rv3d.view_matrix), np.array(rv3d.window_matrix), (w, h), srgb_decode=True,
                sun_shadows=s.global_shadows, hbao=s.hbao, voxel_skylight=s.voxel_skylight, skylight_bake=False,
                ao_patterns=s.ao_patterns, effects=effects, tonemap=s.tonemapper)
            gpu.state.blend_set("NONE")
            draw_texture_2d(disp, (0, 0), w, h)
            self.error = None
        except Exception as e:                            # never leave the viewport gray without a reason
            self.error = self._failure(e)
            self.report({"ERROR"}, self.error)
            self._draw_message(self.error, w, h)
            return
        if self.update_error:
            self._draw_message(self.update_error, w, h)


def register():
    bpy.utils.register_class(RobloxStudioEngine)


def unregister():
    bpy.utils.unregister_class(RobloxStudioEngine)
