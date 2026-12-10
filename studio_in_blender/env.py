"""Image-based lighting resources: the outdoor (sky) and indoor prefiltered cubes and the BRDF table.

Outdoor cube: the sky (linear, no sun / moon) rendered into a 128^2 cube, then a chained GGX
prefilter: mip k (k = 1..5) = specular_conv(mip k-1, roughness k/5). Shading samples it at
lod = 5 * roughness, blending the two nearest levels. Each level is its own cube texture (Python
GPU textures have a single mip level), stored as R11G11B10 float like the original.
Indoor cube: the static indoor environment, prefiltered the same way (shipped as data).
BRDF table: 256 x 256 RG, u = roughness, v = N.V.
"""
from __future__ import annotations

import json

import gpu
import numpy as np

from . import assets
from . import gpu_util as gu
from . import sky

CUBE_SIZE = 128
LEVELS = 6                     # lod 0..5
# How the R11G11B10 storage of the original is reproduced (computed in the shader, stored in
# RGBA16F, which holds those values exactly, so the result does not depend on the GPU):
#   "rtz"    round toward zero (default: closest to the Studio captures, see docs/how-it-works.md)
#   "rtne"   round to nearest even
#   "native" an R11F_G11F_B10F texture: whatever this GPU's conversion does
#   "none"   no quantization
QUANTIZE = "rtz"
FORMATS = {"rtz": "RGBA16F", "rtne": "RGBA16F", "native": "R11F_G11F_B10F", "none": "RGBA16F"}
QMODE = {"rtne": 1.0, "rtz": 2.0}
CUBE_FORMAT = FORMATS[QUANTIZE]

# Cube face f (+X, -X, +Y, -Y, +Z, -Z), standard cube-map addressing: the direction of the texel
# at (s, t) is a * A + b * B + C with a = 2 s - 1, b = 2 t - 1 (rows: A, B, C).
FACE_BASIS = np.array([
    [[0, 0, -1], [0, -1, 0], [1, 0, 0]],
    [[0, 0, 1], [0, -1, 0], [-1, 0, 0]],
    [[1, 0, 0], [0, 0, 1], [0, 1, 0]],
    [[1, 0, 0], [0, 0, -1], [0, -1, 0]],
    [[1, 0, 0], [0, -1, 0], [0, 0, 1]],
    [[-1, 0, 0], [0, -1, 0], [0, 0, -1]],
], np.float32)

CONV_STRUCT = "struct ConvData { vec4 face[3]; vec4 params; };\n"
_SH: dict = {}


def face_clip_to_world(f: int) -> np.ndarray:
    """Matrix taking (ndc.x, ndc.y, 1, 1) of face f to its world direction (for the sky pass)."""
    A, B, C = FACE_BASIS[f]
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2] = A, B, C
    return m


def _conv_shader():
    if "conv" not in _SH:
        _SH["conv"] = gu.make_shader("fullscreen_vert.glsl", "specular_conv_frag.glsl", vertex_in=(("VEC2", "pos"),),
                                     varyings=(("VEC2", "ndc"),), samplers=(("FLOAT_CUBE", "sourceCube"),),
                                     ubos=(("ConvData", "conv"),), typedef=CONV_STRUCT, name="conv")
    return _SH["conv"]


def _copy_shader():
    if "copy" not in _SH:
        _SH["copy"] = gu.make_shader("fullscreen_vert.glsl", "copy_frag.glsl", vertex_in=(("VEC2", "pos"),),
                                     varyings=(("VEC2", "ndc"),), samplers=(("FLOAT_2D", "sourceImage"),), name="copy")
    return _SH["copy"]


def _face_target(cube, f, size, fn):
    fb = gpu.types.GPUFrameBuffer(color_slots={"texture": cube, "layer": f})
    vp = gpu.state.viewport_get()
    with fb.bind():
        gpu.state.viewport_set(0, 0, size, size)
        gpu.state.blend_set("NONE")
        gpu.state.depth_test_set("NONE")
        fn()
    gpu.state.viewport_set(*vp)


def cube_from_faces(faces: np.ndarray, fmt=CUBE_FORMAT) -> gpu.types.GPUTexture:
    """(6, n, n, 3|4) float faces, row j = texel row t -> cube texture."""
    n = faces.shape[1]
    if faces.shape[-1] == 3:
        faces = np.concatenate([faces, np.ones(faces.shape[:-1] + (1,), faces.dtype)], -1)
    cube = gpu.types.GPUTexture(n, is_cubemap=True, format=fmt)
    sh = _copy_shader()
    for f in range(6):
        src = gu.texture_2d(faces[f])
        _face_target(cube, f, n, lambda: (sh.bind(), gu.Draw(sh).sampler("sourceImage", src)
                                          .run(gu.batch(sh, {"pos": gu.FULLSCREEN}))))
    return cube


def specular_chain(mip0: gpu.types.GPUTexture, size=CUBE_SIZE, levels=LEVELS, fmt=None, quantize=None) -> list:
    """[mip0, mip1, ...]: mip k = GGX(roughness k/5) of mip k-1, each its own cube texture."""
    quantize = quantize or QUANTIZE
    fmt = fmt or FORMATS[quantize]
    out = [mip0]
    sh = _conv_shader()
    for k in range(1, levels):
        n = max(size >> k, 1)
        cube = gpu.types.GPUTexture(n, is_cubemap=True, format=fmt)
        for f in range(6):
            u = np.zeros((4, 4), np.float32)
            u[0:3, :3] = FACE_BASIS[f]
            u[3, 0] = k / 5.0
            u[3, 1] = QMODE.get(quantize, 0.0)
            _face_target(cube, f, n, lambda u=u: (sh.bind(), gu.Draw(sh).ubo("conv", u).sampler("sourceCube", out[-1])
                                                  .run(gu.batch(sh, {"pos": gu.FULLSCREEN}))))
        out.append(cube)
    return out


def outdoor_cube(c: dict, faces: dict, size=CUBE_SIZE, fmt=None, quantize=None) -> gpu.types.GPUTexture:
    """Mip 0 of the outdoor cube: the linear sky (no sun or moon) in every face."""
    quantize = quantize or QUANTIZE
    cube = gpu.types.GPUTexture(size, is_cubemap=True, format=fmt or FORMATS[quantize])
    for f in range(6):
        _face_target(cube, f, size, lambda f=f: sky.draw_sky(c, faces, face_clip_to_world(f), 1.0, linear=True,
                                                             quantize_r11=QMODE.get(quantize, 0.0)))
    return cube


def indoor_faces() -> list:
    """[mip 0] of the static indoor cube; the other levels are prefiltered at run time."""
    z = np.load(assets.data("indoor_cube_mips.npz"))
    return [np.asarray(z["mip0"], np.float32)]


def indoor_irradiance() -> np.ndarray:
    """(6, 3) irradiance of the indoor environment per axis (+x, -x, +y, -y, +z, -z)."""
    return np.asarray(json.loads(assets.data("indoor_env.json").read_text())["indoor_irradiance_rgb"], np.float32)


def brdf_texture() -> gpu.types.GPUTexture:
    lut = np.load(assets.data("brdf_lut.npy")).astype(np.float32)          # (256, 256, 2): [N.V, roughness]
    rgba = np.concatenate([lut, np.zeros(lut.shape[:2] + (2,), np.float32)], -1)
    return gu.texture_2d(rgba, fmt="RGBA16F")


class Environment:
    """GPU image-based lighting resources; rebuild the outdoor chain when the sky changes."""

    def __init__(self, quantize=None):
        # the shipped indoor mip 0 is prefiltered here, in the same storage mode as the sky
        mip0 = indoor_faces()[0]
        self.indoor = specular_chain(cube_from_faces(mip0, fmt=FORMATS[quantize or QUANTIZE]), quantize=quantize)
        self.indoor_irr = indoor_irradiance()
        self.brdf = brdf_texture()
        self.outdoor = None
        self.key = None

    def update(self, c: dict, faces: dict, key, quantize=None) -> bool:
        if key == self.key and self.outdoor is not None:
            return False
        self.outdoor = specular_chain(outdoor_cube(c, faces, quantize=quantize), quantize=quantize)
        self.key = key
        return True
