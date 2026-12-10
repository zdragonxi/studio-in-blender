"""Roblox sky: per-frame constants and the sky + sun/moon draws.

The constants come from `studio_atmosphere.advsky_constants(atmosphere, lighting, sky, faces)`,
which turns the Lighting / Atmosphere / Sky properties into what the sky draw needs:
  color0 / color1  top / bottom gradient of the sky box
  fogOffset        x = haze scale (exp2 argument), y = haze power
  glare            xyz = extinction exponents, w = glare amount
  irradiance       (6, 3) sky irradiance per axis (+x, -x, +y, -y, +z, -z)
  fogColor, lamp0Color, lamp0Dir (direction the sunlight travels)
  sun / moon       dir, half_size (studs at 2700), color (rgb + CelestialBodiesShown)
Coordinates are Roblox world space (Y up, studs).
"""
from __future__ import annotations

import math

import numpy as np

from . import gpu_util as gu

BOX_HALF = 1350.0        # sky box half-size (studs)
BODY_DISTANCE = 2700.0   # sun / moon billboard distance (studs)
SUN_MARGIN_DEG = 3.0     # the sun quad spans SunAngularSize + 3 degrees (measured at 11 and 21)
SUN_DRAWS = 2            # additive sun draws (measured; see draw_bodies)
FACES = ("lf", "rt", "up", "dn", "bk", "ft")   # +X, -X, +Y, -Y, +Z, -Z (Roblox Sky property names)
FACE_SAMPLERS = {f: "skybox" + f.capitalize() for f in FACES}

SKY_STRUCT = """
struct SkyData {
  mat4 clipToWorld;
  vec4 gradientTop;
  vec4 gradientBottom;
  vec4 haze;
  vec4 glare;
  vec4 irradiance[6];
  vec4 sunColor;
  vec4 lightDir;
  vec4 fogColor;
  vec4 mode;
};
"""
BODY_STRUCT = """
struct BodyData {
  mat4 viewProj;
  vec4 color;
  vec4 params;
};
"""
_SHADERS: dict = {}


def sky_shader():
    if "sky" not in _SHADERS:
        _SHADERS["sky"] = gu.make_shader(
            "fullscreen_vert.glsl", "sky_frag.glsl", vertex_in=(("VEC2", "pos"),), varyings=(("VEC2", "ndc"),),
            samplers=tuple(("FLOAT_2D", FACE_SAMPLERS[f]) for f in FACES), ubos=(("SkyData", "sky"),),
            typedef=SKY_STRUCT, name="sky")
    return _SHADERS["sky"]


def body_shader():
    if "body" not in _SHADERS:
        _SHADERS["body"] = gu.make_shader(
            "billboard_vert.glsl", "billboard_frag.glsl", vertex_in=(("VEC3", "pos"), ("VEC2", "texcoord")),
            varyings=(("VEC2", "uv"),), samplers=(("FLOAT_2D", "bodyImage"),), ubos=(("BodyData", "body"),),
            typedef=BODY_STRUCT, name="body")
    return _SHADERS["body"]


def sky_ubo(c: dict, clip_to_world: np.ndarray, exposure: float, linear: bool = False,
            quantize10: bool = False, quantize_r11: bool = False) -> np.ndarray:
    d = np.zeros((18, 4), np.float32)
    d[0:4] = np.asarray(clip_to_world, np.float64).T          # column-major mat4
    d[4], d[5] = c["color0"], c["color1"]
    d[6, :2] = c["fogOffset"][:2]
    d[7] = c["glare"]
    d[8:14, :3] = np.asarray(c["irradiance"])[:, :3]
    d[14, :3] = c["lamp0Color"]
    d[15, :3] = c["lamp0Dir"]
    d[16, :3] = c["fogColor"]
    d[17] = (exposure, 1.0 if linear else 0.0, 1.0 if quantize10 else 0.0, float(quantize_r11))
    return d


def body_quad(direction, half_size: float):
    """Camera-facing quad `BODY_DISTANCE` along `direction`: positions (6, 3), uv (6, 2).
    Image row 0 (v = 0) is the top of the quad; u runs right to left, as in Studio (the built-in sun
    image is off-centre by two texels, and Studio's disc sits on the mirrored side). The quad faces
    its direction, not the screen: near the frame edge that matches Studio's disc position to 0.2 px."""
    a = np.asarray(direction, np.float64)
    a = a / np.linalg.norm(a)
    up0 = np.array([0.0, 1.0, 0.0]) if abs(a[1]) < 0.99 else np.array([1.0, 0.0, 0.0])
    r = np.cross(a, up0); r /= np.linalg.norm(r)
    u = np.cross(r, a)
    corners = [(-1, -1), (1, -1), (1, 1), (-1, -1), (1, 1), (-1, 1)]
    pos = np.array([BODY_DISTANCE * a + half_size * (sx * r + sy * u) for sx, sy in corners], np.float32)
    uv = np.array([(0.5 - sx * 0.5, 0.5 - sy * 0.5) for sx, sy in corners], np.float32)
    return pos, uv


def body_ubo(view_proj: np.ndarray, color, brightness: float, exposure: float, quantize10=False) -> np.ndarray:
    d = np.zeros((6, 4), np.float32)
    d[0:4] = np.asarray(view_proj, np.float64).T
    d[4] = color
    d[5] = (exposure, brightness, 1.0 if quantize10 else 0.0, 0.0)
    return d


def place_sun_image(n: int = 256) -> np.ndarray:
    """The soft disc a new place's Sky shows: white, alpha = smoothstep(1.0, 0.3, r), r = 1 at the
    quad edge (fitted to Studio's rendered sun, mean error near the sun 1.4/255 at 21 degrees)."""
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(yy - (n - 1) * 0.5, xx - (n - 1) * 0.5) / (n * 0.5)
    t = np.clip((1.0 - r) / 0.7, 0.0, 1.0)
    a = t * t * (3.0 - 2.0 * t)
    return np.dstack([np.ones((n, n, 3)), a]).astype(np.float32)


def sun_half_size(half_size: float) -> float:
    """Quad half-size for a sun whose SunAngularSize gives `half_size` (2700 tan(size / 2))."""
    if half_size <= 0.0:
        return 0.0
    deg = 2.0 * math.degrees(math.atan(half_size / BODY_DISTANCE)) + SUN_MARGIN_DEG
    return BODY_DISTANCE * math.tan(math.radians(min(deg, 179.0)) * 0.5)


def bodies(c: dict, sun_draws: int = SUN_DRAWS):
    """(name, direction, half_size, colour, brightness, draws) for the sun and the moon."""
    out = []
    s, m = c["sun"], c["moon"]
    half = sun_half_size(s["half_size"])
    if np.any(np.asarray(s["color"][:3]) > 0) and half > 0.0:
        out.append(("sun", s["dir"], half, s["color"], float(np.exp2(c["fogOffset"][0])), sun_draws))
    out.append(("moon", m["dir"], m["half_size"], m["color"], 1.0, 1))
    return out


def draw_sky(c: dict, faces: dict, clip_to_world, exposure: float, linear=False, quantize10=False, quantize_r11=False):
    """Draw into the bound framebuffer. faces: name -> GPUTexture (gamma-encoded skybox images)."""
    sh = sky_shader()
    sh.bind()
    dr = gu.Draw(sh).ubo("sky", sky_ubo(c, clip_to_world, exposure, linear, quantize10, quantize_r11))
    for f in FACES:
        dr.sampler(FACE_SAMPLERS[f], faces[f])
    dr.run(gu.batch(sh, {"pos": gu.FULLSCREEN}))


def draw_bodies(c: dict, images: dict, view_proj, exposure: float, sun_draws=SUN_DRAWS, blend="ADDITIVE",
                quantize10=False):
    """Sun and moon billboards over the sky, added to it (the target saturates at 1.0 encoded).
    view_proj: rotation-only camera (sky at infinity). images: "sun_PLACE", "sun_BUILTIN", "moon".
    Measured against Studio at SunAngularSize 11 and 21 with both sun images: two additive draws on
    a quad SUN_MARGIN_DEG wider than SunAngularSize fit both (mean error near the sun 1.0-1.4/255).
    Replacing instead of adding is clearly worse on every view that shows a billboard."""
    import gpu
    sh = body_shader()
    gpu.state.blend_set(blend)
    for name, direction, half, color, bright, draws in bodies(c, sun_draws):
        pos, uv = body_quad(direction, half)
        sh.bind()
        dr = gu.Draw(sh).ubo("body", body_ubo(view_proj, color, bright, exposure, quantize10))
        img = images[name] if name == "moon" else (images.get(f"sun_{c.get('sun_texture', 'PLACE')}")
                                                    or images.get("sun_PLACE") or images.get("sun"))
        dr.sampler("bodyImage", img)
        b = gu.batch(sh, {"pos": pos, "texcoord": uv})
        for _ in range(draws):
            dr.run(b)
    gpu.state.blend_set("NONE")
