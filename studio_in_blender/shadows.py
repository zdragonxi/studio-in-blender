"""Sun shadows: exponential variance shadow maps (EVSM) in four camera-following cascades.

Cascade i covers view depths [n, f] = SPLITS[i..i+1] with a sphere of radius
  r = max(f k, sqrt((n k)^2 + (f - n)^2)),  k = hypot(tan(fovx / 2), tan(fovy / 2)),
centred at distance f along the view (the smallest sphere around that slice of the frustum), and a
square map of SIZES[i] texels (texel = 2 r / size, snapped to the texel grid so shadows stay put
while the camera moves). Depth spans 2 r + 64 studs. The moments are blurred with a separable
filter whose radius follows ShadowSoftness: blur radius fR = 1.71 * softness + 0.05 studs, row
N = clamp(round(size * fR / r), 1, 24) of the blur table (discrete horizontal taps, linear-filtered
vertical taps). Lookup: Chebyshev bound per warp with a variance floor (t * c * 0.0075)^2, light
bleeding removed by sat((p - 0.2) * 1.25), the smaller of the two; c = 5.54.
"""
from __future__ import annotations

import json
import math

import gpu
import numpy as np

from . import assets, gpu_util as gu, surface

SPLITS = (1e-5, 20.0, 45.0, 140.0, 600.0)
SIZES = (384, 768, 1024, 2048)
EXPONENT = 5.54
BIAS = 0.0075
CASTER_STRUCT = "struct CasterData { vec4 center; vec4 right; vec4 up; vec4 fwd; };\nstruct SurfaceObject { mat4 model; mat4 normalMatrix; };\n"
BLUR_STRUCT = "struct BlurData { vec4 region; vec4 params; vec4 w[3]; vec4 o[3]; };\n"
_SH: dict = {}
_ROWS: dict = {}


def blur_rows():
    if not _ROWS:
        for r in json.loads(assets.data("shadow_blur_tables.json").read_text())["rows"]:
            _ROWS[int(r["radius"])] = r
    return _ROWS


def _shaders():
    if not _SH:
        ci = gpu.types.GPUShaderCreateInfo()
        ci.vertex_in(0, "VEC3", "pos")
        iface = gpu.types.GPUStageInterfaceInfo("caster_iface"); iface.smooth("FLOAT", "depth01")
        ci.vertex_out(iface)
        ci.typedef_source(CASTER_STRUCT)
        ci.uniform_buf(0, "CasterData", "caster"); ci.uniform_buf(1, "SurfaceObject", "obj")
        ci.fragment_out(0, "VEC4", "out_color")
        ci.vertex_source(gu.glsl("evsm_caster_vert.glsl")); ci.fragment_source(gu.glsl("evsm_caster_frag.glsl"))
        _SH["caster"] = gu.compile_shader(ci, ("evsm_caster_vert.glsl", "evsm_caster_frag.glsl"))
        ci = gpu.types.GPUShaderCreateInfo()
        ci.vertex_in(0, "VEC3", "pos"); ci.vertex_in(1, "VEC2", "uv")
        iface = gpu.types.GPUStageInterfaceInfo("caster_cut_iface"); iface.smooth("FLOAT", "depth01"); iface.smooth("VEC2", "v_uv")
        ci.vertex_out(iface)
        ci.typedef_source(CASTER_STRUCT)
        ci.uniform_buf(0, "CasterData", "caster"); ci.uniform_buf(1, "SurfaceObject", "obj")
        ci.sampler(0, "FLOAT_2D", "baseTex")
        ci.fragment_out(0, "VEC4", "out_color")
        ci.vertex_source(gu.glsl("evsm_caster_cut_vert.glsl")); ci.fragment_source(gu.glsl("evsm_caster_cut_frag.glsl"))
        _SH["caster_cut"] = gu.compile_shader(ci, ("evsm_caster_cut_vert.glsl", "evsm_caster_cut_frag.glsl"))
        _SH["h"] = gu.make_shader("fullscreen_vert.glsl", "evsm_blur_h_frag.glsl", vertex_in=(("VEC2", "pos"),),
                                  varyings=(("VEC2", "ndc"),), samplers=(("FLOAT_2D", "depthMap"),),
                                  ubos=(("BlurData", "blur"),), typedef=BLUR_STRUCT, name="evsmh")
        _SH["v"] = gu.make_shader("fullscreen_vert.glsl", "evsm_blur_v_frag.glsl", vertex_in=(("VEC2", "pos"),),
                                  varyings=(("VEC2", "ndc"),), samplers=(("FLOAT_2D", "momentsMap"),),
                                  ubos=(("BlurData", "blur"),), typedef=BLUR_STRUCT, name="evsmv")
    return _SH


def light_axes(sun_dir):
    """(right, up, fwd) of the light; fwd is the direction the light travels (Roblox space)."""
    fwd = -np.asarray(sun_dir, float); fwd /= np.linalg.norm(fwd)
    up0 = np.array([0.0, 1.0, 0.0]) if abs(fwd[1]) < 0.99 else np.array([1.0, 0.0, 0.0])
    right = np.cross(fwd, up0); right /= np.linalg.norm(right)
    return right, np.cross(right, fwd), fwd


def cascades(cam_r, view_dir_r, proj, sun_dir, softness):
    """[(centre, radius, texel, size, blur row N)] for the four cascades."""
    proj = np.asarray(proj, float)
    k = math.hypot(1.0 / proj[0, 0], 1.0 / proj[1, 1])
    right, up, fwd = light_axes(sun_dir)
    fR = 1.71 * min(max(softness, 0.0), 1.0) + 0.05
    out = []
    for i, size in enumerate(SIZES):
        n, f = SPLITS[i], SPLITS[i + 1]
        r = max(f * k, math.sqrt((n * k) ** 2 + (f - n) ** 2))
        texel = 2.0 * r / size
        c = np.asarray(cam_r, float) + np.asarray(view_dir_r, float) * f
        cx, cy = round(c @ right / texel) * texel, round(c @ up / texel) * texel
        c = right * cx + up * cy + fwd * (c @ fwd)
        N = int(min(max(int(size * fR / r + 0.5), 1), 24))
        out.append((c, r, texel, size, N))
    return out


class ShadowMaps:
    def __init__(self):
        self.atlas = None
        self.depth = {}
        self.temp = {}
        self.key = None
        self.cas = None

    def _targets(self):
        if self.atlas is None:
            self.atlas = gpu.types.GPUTexture((sum(SIZES), max(SIZES)), format="RGBA16F")
            for s in SIZES:
                self.depth[s] = (gpu.types.GPUTexture((s, s), format="R32F"),
                                 gpu.types.GPUTexture((s, s), format="DEPTH_COMPONENT32F"))
                self.temp[s] = gpu.types.GPUTexture((s, s), format="RGBA32F")

    def render(self, items, cam_r, view_dir_r, proj, sun_dir, softness):
        """items: SceneItem list (part.attrs['pos'], matrix, caster batch cache)."""
        sh = _shaders()
        self._targets()
        self.cas = cascades(cam_r, view_dir_r, proj, sun_dir, softness)
        right, up, fwd = light_axes(sun_dir)
        rows = blur_rows()
        vp = gpu.state.viewport_get()
        ox = 0
        for i, (c, r, texel, size, N) in enumerate(self.cas):
            dtex, ztex = self.depth[size]
            fb = gpu.types.GPUFrameBuffer(depth_slot=ztex, color_slots=dtex)
            cdata = np.array([[*c, r], [*right, 0], [*up, 0], [*fwd, 0]], np.float32)
            with fb.bind():
                fb.clear(color=(1.0, 0.0, 0.0, 1.0), depth=1.0)
                gpu.state.viewport_set(0, 0, size, size)
                gpu.state.depth_test_set("LESS")
                gpu.state.depth_mask_set(True)
                gpu.state.face_culling_set("NONE")
                cs = sh["caster"]
                for it in items:
                    if not it.cast_shadow:
                        continue
                    cut = surface.shadow_cutoff(it.material)
                    if cut > 0.0:                         # alpha cut-out: as in Studio, see-through texels cast no shadow
                        cc = cdata.copy(); cc[3, 3] = cut
                        sh["caster_cut"].bind()
                        gu.Draw(sh["caster_cut"]).ubo("caster", cc).ubo("obj", it.object_ubo) \
                            .sampler("baseTex", surface.image_texture(it.material.base_image)) \
                            .run(gu.part_batch(it.part, ("pos", "uv")))
                        continue
                    if it.caster_batch is None:
                        it.caster_batch = gu.part_batch(it.part, ("pos",))
                    cs.bind()
                    gu.Draw(cs).ubo("caster", cdata).ubo("obj", it.object_ubo).run(it.caster_batch)
                gpu.state.depth_mask_set(False)
                gpu.state.depth_test_set("NONE")
            row = rows[N]
            wD = np.zeros(12, np.float32); wD[:9] = row["discreteWeights"][:9]
            wL = np.zeros(12, np.float32); wL[:9] = row["linearWeights"][:9]
            oL = np.zeros(12, np.float32); oL[1:9] = row["linearOffsets"][:8]
            bh = np.zeros((8, 4), np.float32)
            bh[0] = (0, 0, size, size); bh[1] = (EXPONENT, EXPONENT, 0, 0); bh[2:5] = wD.reshape(3, 4)
            gu.offscreen_draw((size, size), lambda bh=bh, dtex=dtex: (sh["h"].bind(), gu.Draw(sh["h"]).ubo("blur", bh)
                              .sampler("depthMap", dtex).run(gu.batch(sh["h"], {"pos": gu.FULLSCREEN}))),
                              target=self.temp[size], clear=None)
            bv = np.zeros((8, 4), np.float32)
            bv[0] = (ox, 0, size, size); bv[1] = (EXPONENT, EXPONENT, 0, 0)
            bv[2:5] = wL.reshape(3, 4); bv[5:8] = oL.reshape(3, 4)
            fba = gpu.types.GPUFrameBuffer(color_slots=self.atlas)
            with fba.bind():
                gpu.state.viewport_set(ox, 0, size, size)
                shv = sh["v"]; shv.bind()
                gu.Draw(shv).ubo("blur", bv).sampler("momentsMap", self.temp[size]).run(gu.batch(shv, {"pos": gu.FULLSCREEN}))
            ox += size
        gpu.state.viewport_set(*vp)

    def frame_extra(self, sun_dir) -> dict:
        right, up, fwd = light_axes(sun_dir)
        cas = np.zeros((4, 4), np.float32)
        mp = np.zeros((4, 4), np.float32)
        ox = 0
        for i, (c, r, texel, size, N) in enumerate(self.cas):
            cas[i] = (*c, r)
            mp[i] = (texel, size, ox, 0.0)
            ox += size
        return {"shadowParams": (1.0, EXPONENT, BIAS, 0.0), "cascade": cas,
                "cascadeAxes": np.array([[*right, sum(SIZES)], [*up, max(SIZES)], [*fwd, 0.0]], np.float32),
                "cascadeMap": mp}
