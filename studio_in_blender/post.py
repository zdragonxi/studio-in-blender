"""Post effects of the default place: Bloom and SunRays (added before the tonemapper).

Bloom: level count L = clamp(log2(sqrt(W H / (1920 * 1080))) + max(log2(Size / 7), 0), -1, ..) + 3,
at most 5.999; n = floor(L) half, quarter, ... resolution levels. Level 0 is the thresholded
9-tap downsample of the decoded scene, each further level a 9-tap downsample of the previous one.
Going back up, each level adds a 3 x 3 tent of the next smaller one (the smallest with weight
frac(L)). Level 0 is added to the scene radiance.
SunRays: quarter-resolution sky mask from linear depth; N = 3, 6, 9 or 12 taps (the smallest
>= 12 * sqrt(W H / (1920 * 1080))); g = 0.99 - 0.39 * Spread; colour from the sun height;
intensity = Intensity * 0.05 * sat(view . sun) * sat(10 sun.y); then a radial blur.
"""
from __future__ import annotations

import math

import gpu
import numpy as np

from . import gpu_util as gu

REF_PIXELS = 1920 * 1080
BLOOM_STRUCT = "struct BloomData { vec4 size; vec4 params; };\n"
RAYS_STRUCT = ("struct RaysData { vec4 size; vec4 params; vec4 sun; vec4 sunView; vec4 tanHalf; vec4 color; "
               "vec4 cameraPos; vec4 viewDir; };\n")
_SH: dict = {}
_NOISE: dict = {}


def _shaders():
    if not _SH:
        mk = lambda frag, samplers, ubo, struct, name: gu.make_shader(  # noqa: E731
            "fullscreen_vert.glsl", frag, vertex_in=(("VEC2", "pos"),), varyings=(("VEC2", "ndc"),),
            samplers=samplers, ubos=((ubo[0], ubo[1]),), typedef=struct, name=name)
        _SH["down"] = mk("bloom_down_frag.glsl", (("FLOAT_2D", "source"),), ("BloomData", "bloom"), BLOOM_STRUCT, "bdown")
        _SH["up"] = mk("bloom_up_frag.glsl", (("FLOAT_2D", "source"),), ("BloomData", "bloom"), BLOOM_STRUCT, "bup")
        _SH["depth"] = mk("sunrays_depth_frag.glsl", (("FLOAT_2D", "positionMap"),), ("RaysData", "rays"), RAYS_STRUCT, "rdepth")
        _SH["mask"] = mk("sunrays_mask_frag.glsl", (("FLOAT_2D", "source"),), ("RaysData", "rays"), RAYS_STRUCT, "rmask")
        _SH["rays"] = mk("sunrays_frag.glsl", (("FLOAT_2D", "source"), ("FLOAT_2D", "noise")), ("RaysData", "rays"),
                         RAYS_STRUCT, "rays")
        _SH["blur"] = mk("radial_blur_frag.glsl", (("FLOAT_2D", "source"),), ("RaysData", "rays"), RAYS_STRUCT, "rblur")
    return _SH


def bloom_levels(size, w, h):
    lg = math.log2(size / 7.0) if size > 0 else -math.inf
    L = math.log2(math.sqrt(w * h / REF_PIXELS)) + max(lg, 0.0)
    L = min(max(L, -1.0) + 3.0, 5.999)
    return L, int(L)


def _run(sh, target, size, ubo_name, data, samplers):
    def fn():
        sh.bind()
        dr = gu.Draw(sh).ubo(ubo_name, data)
        for k, t in samplers.items():
            dr.sampler(k, t)
        dr.run(gu.batch(sh, {"pos": gu.FULLSCREEN}))
    return gu.offscreen_draw(size, fn, target=target, clear=None)


def bloom(scene, w, h, intensity=1.0, size=24.0, threshold=2.0):
    """-> half-resolution bloom texture (radiance, already x Intensity) or None."""
    intensity, threshold, size = max(0.0, intensity), min(4.0, max(0.0, threshold)), max(0.0, size)
    if not (intensity > 1e-4 or (intensity > 0.0 and threshold < 4.0)):
        return None
    sh = _shaders()
    L, n = bloom_levels(size, w, h)
    if n < 1:
        return None
    mips = []
    for i in range(n):
        wd, hd = max(w >> (i + 1), 1), max(h >> (i + 1), 1)
        t = gpu.types.GPUTexture((wd, hd), format="RGBA16F")
        u = np.array([[wd, hd, 0, 0], [threshold, intensity, 0.0, 1.0 if i == 0 else 0.0]], np.float32)
        _run(sh["down"], t, (wd, hd), "bloom", u, {"source": scene if i == 0 else mips[-1]})
        mips.append(t)
    frac = L - n
    for i in range(n - 2, -1, -1):
        wd, hd = mips[i].width, mips[i].height
        u = np.array([[wd, hd, 0, 0], [0, 0, frac if i == n - 2 else 1.0, 0]], np.float32)
        fb = gpu.types.GPUFrameBuffer(color_slots=mips[i])
        vp = gpu.state.viewport_get()
        with fb.bind():
            gpu.state.viewport_set(0, 0, wd, hd)
            gpu.state.blend_set("ADDITIVE")
            shu = sh["up"]; shu.bind()
            gu.Draw(shu).ubo("bloom", u).sampler("source", mips[i + 1]).run(gu.batch(shu, {"pos": gu.FULLSCREEN}))
            gpu.state.blend_set("NONE")
        gpu.state.viewport_set(*vp)
    return mips[0]


def _noise8():
    if "n" not in _NOISE:
        vals = np.array([int(i * 0.015625 * 255.0) for i in range(64)], np.float64) / 255.0
        rng = np.random.default_rng(0)
        for k in range(64):                          # a fixed shuffle of the 64 levels
            j = rng.integers(0, 64)
            vals[k], vals[j] = vals[j], vals[k]
        img = np.repeat(vals.reshape(8, 8, 1), 4, -1).astype(np.float32)
        _NOISE["n"] = gu.texture_2d(img)
    return _NOISE["n"]


def sunrays(position_tex, w, h, cam_r, view_dir_r, view_rot_r, proj, sun_dir, intensity=0.01, spread=0.1):
    """-> quarter-resolution sun-rays texture (radiance before exposure) or None.
    view_rot_r: 3x3 Roblox direction -> view (camera looks down -z)."""
    sun = np.asarray(sun_dir, float); sun /= np.linalg.norm(sun)
    sv = np.asarray(view_rot_r, float) @ sun
    look = min(1.0, max(0.0, -sv[2]))
    elev = min(1.0, max(0.0, 10.0 * sun[1]))
    inten = max(0.0, intensity) * 0.05
    if not (inten > 0 and look * elev > 0):
        return None
    clip = np.asarray(proj, float) @ np.r_[sv, 0.0]
    sx, sy = clip[0] / clip[3], clip[1] / clip[3]                 # sun on screen (NDC, may be outside)
    g = 0.99 - 0.39 * max(0.0, spread)
    t = min(1.0, max(0.0, (sun[1] - 0.25) * 6.6666665))
    col = np.array([1.0 - 0.25 * t, 0.61960787 + 0.18039216 * t, 0.0078431377 + 0.99215686 * t]) ** 2
    s = math.sqrt(w * h / REF_PIXELS)
    N = next((n for n in (3, 6, 9, 12) if n >= 12.0 * s), 12)
    proj = np.asarray(proj, float)
    tan = (1.0 / proj[0, 0], 1.0 / proj[1, 1])
    sh = _shaders()
    wq, hq = max(w >> 2, 1), max(h >> 2, 1)

    def u(wd, hd):
        d = np.zeros((8, 4), np.float32)
        d[0] = (wd, hd, 0, 0); d[1] = (N, g, look * elev * inten, 0)
        d[2] = (sx, sy, 0, 0); d[3, :3] = sv; d[4] = (*tan, 0, 0); d[5, :3] = col
        d[6, :3] = cam_r; d[7, :3] = view_dir_r
        return d
    lin = _run(sh["depth"], gpu.types.GPUTexture((w, h), format="R16F"), (w, h), "rays", u(w, h), {"positionMap": position_tex})
    mask = _run(sh["mask"], gpu.types.GPUTexture((wq, hq), format="R16F"), (wq, hq), "rays", u(wq, hq), {"source": lin})
    raw = _run(sh["rays"], gpu.types.GPUTexture((wq, hq), format="RGBA16F"), (wq, hq), "rays", u(wq, hq),
               {"source": mask, "noise": _noise8()})
    return _run(sh["blur"], gpu.types.GPUTexture((wq, hq), format="RGBA16F"), (wq, hq), "rays", u(wq, hq), {"source": raw})
