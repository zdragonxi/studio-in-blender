"""Final pass: scene target (+ Bloom + SunRays) -> display (tonemapper + colour matrix)."""
from __future__ import annotations

import numpy as np

from . import gpu_util as gu

# ColorGradingEffect.TonemapperPreset: (a, b, c, d, scale) of T(x) = s x (a x + b) / (x (a x + c) + d)
TONEMAPPERS = {"Default": (0.30, 0.40, 0.38, 0.12, 1.0), "Retro": (0.88, 0.16, 1.34, 0.028, 2.18)}

POST_STRUCT = """
struct PostData {
  vec4 curve;
  vec4 curveScale;
  vec4 matrixR;
  vec4 matrixG;
  vec4 matrixB;
  vec4 mode;
};
"""
_SHADER = {}


def shader():
    if "post" not in _SHADER:
        _SHADER["post"] = gu.make_shader(
            "fullscreen_vert.glsl", "image_process_frag.glsl", vertex_in=(("VEC2", "pos"),),
            varyings=(("VEC2", "ndc"),),
            samplers=(("FLOAT_2D", "sceneColor"), ("FLOAT_2D", "bloomTex"), ("FLOAT_2D", "raysTex")),
            ubos=(("PostData", "post"),), typedef=POST_STRUCT, name="post")
    return _SHADER["post"]


def post_ubo(preset: str = "Default", matrix=None, srgb_decode: bool = True, bloom=False, rays=False,
             exposure_e=1.0) -> np.ndarray:
    """matrix: (3, 4) rows (r, g, b weights + offset); identity when None."""
    a, b, c, d, s = TONEMAPPERS[preset]
    m = np.asarray(matrix, np.float32) if matrix is not None else np.c_[np.eye(3), np.zeros(3)]
    u = np.zeros((6, 4), np.float32)
    u[0] = (a, b, c, d)
    u[1, 0] = s
    u[2:5] = m
    u[5] = (1.0 if srgb_decode else 0.0, float(bloom), float(rays), exposure_e)
    return u


def draw(scene_color, preset="Default", matrix=None, srgb_decode=True, bloom=None, rays=None, exposure_e=1.0):
    from . import surface
    sh = shader()
    sh.bind()
    u = post_ubo(preset, matrix, srgb_decode, bloom is not None, rays is not None, exposure_e)
    dr = gu.Draw(sh).ubo("post", u).sampler("sceneColor", scene_color)
    dr.sampler("bloomTex", bloom if bloom is not None else surface.dummy())
    dr.sampler("raysTex", rays if rays is not None else surface.dummy())
    dr.run(gu.batch(sh, {"pos": gu.FULLSCREEN}))
