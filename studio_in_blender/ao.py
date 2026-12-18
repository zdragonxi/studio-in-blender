"""Ambient occlusion: pre-pass (position, normal, depth) -> half-resolution HBAO -> full-res composite."""
from __future__ import annotations

import gpu
import numpy as np

from . import gpu_util as gu, surface

AO_STRUCT = "struct AoData { vec4 cameraPos; vec4 params; };\n"
DEPTH_STRUCT = ("struct DepthPass { mat4 viewProj; vec4 params; };\n"
                "struct SurfaceObject { mat4 model; mat4 normalMatrix; };\n")
_SH: dict = {}


def _shaders():
    if "pre" not in _SH:
        ci = gpu.types.GPUShaderCreateInfo()
        ci.vertex_in(0, "VEC3", "pos"); ci.vertex_in(1, "VEC3", "nor")
        iface = gpu.types.GPUStageInterfaceInfo("pre_iface"); iface.smooth("VEC3", "v_nor"); iface.smooth("VEC3", "v_pos")
        ci.vertex_out(iface)
        ci.typedef_source(DEPTH_STRUCT)
        ci.uniform_buf(0, "DepthPass", "dpass"); ci.uniform_buf(1, "SurfaceObject", "obj")
        ci.fragment_out(0, "VEC4", "out_position"); ci.fragment_out(1, "VEC4", "out_normal")
        ci.vertex_source(gu.glsl("depth_vert.glsl")); ci.fragment_source(gu.glsl("depth_frag.glsl"))
        _SH["pre"] = gu.compile_shader(ci, ("depth_vert.glsl", "depth_frag.glsl"))
    return _SH


def _cut_shader():
    """The pre-pass for cut-out materials (kept apart so opaque geometry runs the unchanged shader)."""
    if "pre_cut" not in _SH:
        ci = gpu.types.GPUShaderCreateInfo()
        ci.vertex_in(0, "VEC3", "pos"); ci.vertex_in(1, "VEC3", "nor"); ci.vertex_in(2, "VEC2", "uv")
        iface = gpu.types.GPUStageInterfaceInfo("pre_cut_iface")
        iface.smooth("VEC3", "v_nor"); iface.smooth("VEC3", "v_pos"); iface.smooth("VEC2", "v_uv")
        ci.vertex_out(iface)
        ci.typedef_source(DEPTH_STRUCT)
        ci.uniform_buf(0, "DepthPass", "dpass"); ci.uniform_buf(1, "SurfaceObject", "obj")
        ci.sampler(0, "FLOAT_2D", "baseTex")
        ci.fragment_out(0, "VEC4", "out_position"); ci.fragment_out(1, "VEC4", "out_normal")
        ci.vertex_source(gu.glsl("depth_cut_vert.glsl")); ci.fragment_source(gu.glsl("depth_cut_frag.glsl"))
        _SH["pre_cut"] = gu.compile_shader(ci, ("depth_cut_vert.glsl", "depth_cut_frag.glsl"))
    return _SH["pre_cut"]


def _hbao_shaders():
    """Compiled apart from the pre-pass, so a GPU that can't run HBAO only loses the ambient occlusion."""
    if "hbao" not in _SH:
        _SH["hbao"] = gu.make_shader("fullscreen_vert.glsl", "hbao_frag.glsl", vertex_in=(("VEC2", "pos"),),
                                     varyings=(("VEC2", "ndc"),),
                                     samplers=(("FLOAT_2D", "positionMap"), ("FLOAT_2D", "normalMap")),
                                     ubos=(("AoData", "ao"),), typedef=AO_STRUCT, name="hbao")
        _SH["comp"] = gu.make_shader("fullscreen_vert.glsl", "hbao_composite_frag.glsl", vertex_in=(("VEC2", "pos"),),
                                     varyings=(("VEC2", "ndc"),), samplers=(("FLOAT_2D", "aoHalf"),), name="aocomp")
    return _SH


class AmbientOcclusion:
    def __init__(self):
        self.size = None
        self.position = self.normal = self.depth = self.half = self.full = None

    def _targets(self, w, h):
        if self.size != (w, h):
            self.size = (w, h)
            self.position = gpu.types.GPUTexture((w, h), format="RGBA32F")
            self.normal = gpu.types.GPUTexture((w, h), format="RGBA16F")
            self.depth = gpu.types.GPUTexture((w, h), format="DEPTH_COMPONENT32F")
            self.half = gpu.types.GPUTexture((max(w // 2, 1), max(h // 2, 1)), format="R16F")
            self.full = gpu.types.GPUTexture((w, h), format="R16F")

    def prepass(self, items, view_proj_b, size):
        """Fills position / normal / depth (the surface pass then reuses the depth)."""
        sh = _shaders()["pre"]
        w, h = size
        self._targets(w, h)
        dp = np.zeros((5, 4), np.float32)
        dp[0:4] = np.asarray(view_proj_b, np.float64).T
        fb = gpu.types.GPUFrameBuffer(depth_slot=self.depth, color_slots=(self.position, self.normal))
        vp = gpu.state.viewport_get()
        with fb.bind():
            fb.clear(color=(0.0, 0.0, 0.0, 0.0), depth=1.0)
            gpu.state.viewport_set(0, 0, w, h)
            gpu.state.depth_test_set("LESS_EQUAL")
            gpu.state.depth_mask_set(True)
            for it in items:
                if surface.blended(it.material):              # blended surfaces write no depth
                    continue
                gpu.state.face_culling_set("NONE" if it.material.double_sided else "BACK")
                cut = surface.depth_cutoff(it.material)
                if cut > 0.0:
                    sc = _cut_shader()
                    dc = dp.copy(); dc[4, 0] = cut
                    sc.bind()
                    gu.Draw(sc).ubo("dpass", dc).ubo("obj", it.object_ubo) \
                        .sampler("baseTex", surface.image_texture(it.material.base_image)) \
                        .run(gu.part_batch(it.part, ("pos", "nor", "uv")))
                    continue
                if it.pre_batch is None:
                    it.pre_batch = gu.part_batch(it.part, ("pos", "nor"))
                sh.bind()
                gu.Draw(sh).ubo("dpass", dp).ubo("obj", it.object_ubo).run(it.pre_batch)
            gpu.state.face_culling_set("NONE")
            gpu.state.depth_mask_set(False)
            gpu.state.depth_test_set("NONE")
        gpu.state.viewport_set(*vp)

    def compute(self, cam_r, patterns=6):
        sh = _hbao_shaders()
        w, h = self.size
        u = np.zeros((2, 4), np.float32)
        u[0, :3] = cam_r
        u[1, 0] = patterns
        gu.offscreen_draw((max(w // 2, 1), max(h // 2, 1)), lambda: (sh["hbao"].bind(), gu.Draw(sh["hbao"]).ubo("ao", u)
                          .sampler("positionMap", self.position).sampler("normalMap", self.normal)
                          .run(gu.batch(sh["hbao"], {"pos": gu.FULLSCREEN}))), target=self.half, clear=None)
        gu.offscreen_draw((w, h), lambda: (sh["comp"].bind(), gu.Draw(sh["comp"]).sampler("aoHalf", self.half)
                          .run(gu.batch(sh["comp"], {"pos": gu.FULLSCREEN}))), target=self.full, clear=None)
        return self.full
