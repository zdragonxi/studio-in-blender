#!/usr/bin/env python3
"""Roblox AdvSky (Atmosphere sky) per-frame constants, as Studio's renderer computes them.

    from .studio_atmosphere import advsky_constants
    c = advsky_constants(atmo, lighting)            # dicts as in calibration/presets/default_place.json

Colour inputs are 0..255 triples (as in the preset JSON); scalars are the Roblox property values.

Pipeline:
  Atmosphere properties         clamped fields + derived haze terms
  time of day                   sun/moon position, three time-of-day colour curves
  lighting update               fills the AdvSky sky properties
  lighting preset               Lamp0Color / Lamp0Dir / ambient (cb0)
  fog                           cb0 FogColor
  skybox irradiance             cb1 irradiance[6], from the skybox
  sky draw                      packs cb1 "Params" for AdvSkyVS/FS
There is also an old per-vertex CPU path (vertex TEXCOORD1); the 2022 and 2026 AdvSkyVS ignore
that attribute, so it does not reach the screen (kept here as advsky_vertex_cpu).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SKY_DIR = ROOT / "calibration" / "sky_6444884337"

LOG2E = 1.4426950216293335          # log2(e) as float32 (applied negated)


def _c255(c):
    return np.asarray(c, dtype=np.float64) / 255.0


# --------------------------------------------------------------------------------------------
# Atmosphere instance fields
# --------------------------------------------------------------------------------------------
def atmosphere_fields(atmo: dict, haze_was_edited: bool = False) -> dict:
    """Raw/derived Atmosphere members.  The haze terms haze_strength / haze_power are only written when Haze is
    set, and setting it returns early when the value does not change.  A freshly loaded Haze = 0
    therefore keeps the initial zeros; after an interactive edit back to 0 the field is 0.02."""
    haze = min(max(float(atmo.get("Haze", 0.0)), 0.0), 10.0)               # clamp 0..10
    if haze == 0.0 and not haze_was_edited:
        haze_strength, haze_power = 0.0, 0.0                                                 # initial values
    else:
        haze_power = haze * 0.5 + (0.6 if haze != 0.0 else 0.0)
        haze_strength = min(1.0, max(0.02, haze - 1.98))
    decay = _c255(atmo.get("Decay", (92, 60, 14)))
    om = 1.0 - decay
    ext = np.exp2(om * om + 4.0 * om) - 1.0                                   # extinction
    return {
        "Density": min(max(float(atmo.get("Density", 0.395)), 0.0), 1.0),   # clamped 0..1
        "Offset": min(max(float(atmo.get("Offset", 0.0)), 0.0), 1.0),
        "Glare": min(max(float(atmo.get("Glare", 0.0)), 0.0), 10.0),
        "Haze": haze,
        "Color": _c255(atmo.get("Color", (200, 170, 108))),
        "Decay": decay,
        "haze_strength": haze_strength, "haze_power": haze_power, "extinction": ext,
    }


# --------------------------------------------------------------------------------------------
# Time of day (seconds, envDiffuseScale)
# --------------------------------------------------------------------------------------------
# Sun-light colour keyframes: 10 times, 10 colours; entries 4 and 5 are white * 0.75.
_T_SUN = [0.0, 18000.0, 21600.0, 22050.0, 23400.0, 63000.0, 63900.0, 64800.0, 66600.0, 86400.0]
_C_SUN = [(0.2, 0.2, 0.2), (0.1, 0.1, 0.1), (0.0, 0.0, 0.0), (0.6, 0.6, 0.0), (0.75, 0.75, 0.75),
          (0.75, 0.75, 0.75), (0.1, 0.1, 0.075), (0.1, 0.05, 0.05), (0.1, 0.1, 0.1), (0.2, 0.2, 0.2)]
# Sky-top curve ("SkyGradientTop", cb1 color0)
_T_TOP = [0.0, 14400.0, 18000.0, 19800.0, 21600.0, 23400.0, 63000.0, 64800.0, 66000.0, 86400.0]
# Sky-bottom curve ("SkyGradientBottom", cb1 color1)
_T_BOT = [0.0, 10800.0, 14400.0, 19800.0, 21600.0, 23400.0, 63000.0, 64800.0, 66000.0, 72000.0,
          75600.0, 86400.0]


def _curve_top(k):
    a5 = 0.2 * k
    a4 = a5 * 0.5
    return [(a5,) * 3, (a4,) * 3, (a4 + 0.07, a4 + 0.07, a4 + 0.1), (a4 + 0.2, a4 + 0.15, a4 + 0.01),
            (a4 + 0.2, a4 + 0.15, a4 + 0.01), (1.0, 1.0, 1.0), (1.0, 1.0, 1.0),
            (a4 + 0.4, a4 + 0.2, a4 + 0.05), (a4,) * 3, (a5,) * 3]


def _curve_bottom(k):
    a5 = 0.2 * k
    a4 = a5 * 0.5
    return [(a4,) * 3, (a5,) * 3, (0.21, 0.21, 0.28), (0.4, 0.3, 0.3), (0.3, 0.2, 0.3), (1.0, 1.0, 1.0),
            (1.0, 1.0, 1.0), (0.4, 0.3, 0.2), (0.3, 0.2, 0.3), (0.3, 0.2, 0.3), (a5,) * 3, (a4,) * 3]


def _interp(times, cols, s):
    """Keyframe lookup used for all three time-of-day curves: first i>=1 with
    T[i] > s, w = (T[i]-s)/(T[i]-T[i-1]), out = w*C[i-1] + (1-w)*C[i]; s >= T[-1] -> C[-1]."""
    if s < 0.0:
        return np.array(cols[0], float)
    for i in range(1, len(times)):
        if times[i] > s:
            w = (times[i] - s) / (times[i] - times[i - 1])
            return w * np.array(cols[i - 1], float) + (1.0 - w) * np.array(cols[i], float)
    return np.array(cols[-1], float)


def _rodrigues(axis, ang, v):
    axis = np.asarray(axis, float); v = np.asarray(v, float)
    return v * math.cos(ang) + np.cross(axis, v) * math.sin(ang) + axis * np.dot(axis, v) * (1 - math.cos(ang))


def lighting_parameters(clock_time: float, latitude: float, env_diffuse_scale: float) -> dict:
    """Studio's time-of-day lighting parameters.  seconds = ClockTime*3600 truncated to whole
    seconds, latitude in degrees."""
    k = min(max(env_diffuse_scale, 0.0), 1.0)                                # EnvironmentDiffuseScale, 0..1
    s = float(int(min(max(clock_time, 0.0), 24.0) * 3600.0)) % 86400.0
    theta = s * (2.0 * math.pi) / 86400.0
    day = s / 86400.0
    phi = math.cos((day - 182.6282) * math.pi / 182.6282) * -0.41015237421866746 \
        - math.radians(latitude)
    s0 = np.array([math.sin(theta), -math.cos(theta), 0.0])
    sun = _rodrigues([math.cos(theta), math.sin(theta), 0.0], phi, s0)       # axis-angle rotation
    t2 = theta + math.pi
    moon = _rodrigues([math.cos(t2), math.sin(t2), 0.0], phi,
                      [math.sin(t2), -math.cos(t2), 0.0])
    is_moon = not (sun[1] > -0.3)
    lamp = moon if is_moon else sun
    sun_col = _interp(_T_SUN, _C_SUN, s)
    sun_col = np.maximum(sun_col, 0.35 * k)
    return {
        "seconds": s, "sun": sun, "moon": moon, "lamp": lamp, "is_moon": is_moon,
        "sky_top": _interp(_T_TOP, _curve_top(k), s),
        "sun_color": sun_col,
        "sky_bottom": _interp(_T_BOT, _curve_bottom(k), s),
    }


def colour_shift(a, b, c, t):
    """ColorShift blend:
    L=|a|, dev=c-0.3333*(cx+cy+cz), P=a+dev*L, Q=b+(c*L-b)*|dev|, out=P+(Q-P)*t.
    t = EnvironmentDiffuseScale.  With ColorShift = black: out = (1-t)*a + t*b."""
    a = np.asarray(a, float); b = np.asarray(b, float); c = np.asarray(c, float)
    L = float(np.linalg.norm(a))
    dev = c - (c.sum() * 0.3333)
    P = a + dev * L
    Q = (c * L - b) * float(np.linalg.norm(dev)) + b
    return (Q - P) * t + P


def _brightness_scale(brightness: float, hdr: bool) -> float:
    """Brightness scale (LDR remap only when not rendering HDR)."""
    b = max(0.0, brightness)
    if hdr:
        return b
    b = min(5.0, b)
    if b >= 0.5:
        return 3.13527 - 2.57469 / (math.pow(b / 92.7492, 3.40025) + 1.0) ** 3365850.0
    return b * 1.44611


# --------------------------------------------------------------------------------------------
# Sky irradiance: cosine-weighted skybox irradiance / pi on the 6 axes
# --------------------------------------------------------------------------------------------
_FACE_DIR = {  # face-loop k -> texture (face order 3,0,1,4,2,5)
    "lf": lambda u, v: (np.ones_like(u), -v, u),        # +X
    "rt": lambda u, v: (-np.ones_like(u), -v, -u),      # -X
    "up": lambda u, v: (-v, np.ones_like(u), -u),       # +Y
    "dn": lambda u, v: (v, -np.ones_like(u), -u),       # -Y
    "bk": lambda u, v: (-u, -v, np.ones_like(u)),       # +Z
    "ft": lambda u, v: (u, -v, -np.ones_like(u)),       # -Z
}
AXES = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)


def load_default_faces(sky_dir: Path = DEFAULT_SKY_DIR) -> dict | None:
    from . import image_io
    if not (sky_dir / "side.png").is_file():
        return None
    img = {k: image_io.read(sky_dir / f"{k}.png", "RGBA").astype(np.float64) / 255.0
           for k in ("side", "up", "dn")}
    return {"lf": img["side"], "rt": img["side"], "ft": img["side"], "bk": img["side"],
            "up": img["up"], "dn": img["dn"]}


def sky_irradiance(faces: dict) -> np.ndarray:
    """faces: name -> (H, W, 3|4) sRGB floats 0..1.  Returns (6, 4): irradiance[+x,-x,+y,-y,+z,-z],
    rgb = (1/pi) sum c^2 max(0,n.N) dOmega, w = (1/pi) sum alpha max(0,n.N) dOmega (alpha not squared)."""
    out = np.zeros((6, 4))
    for name, img in faces.items():
        h, w = img.shape[:2]
        if img.shape[2] == 3:
            img = np.concatenate([img, np.ones((h, w, 1))], -1)
        u = (np.arange(w) + 0.5) / w * 2 - 1
        v = (np.arange(h) + 0.5) / h * 2 - 1
        uu, vv = np.meshgrid(u, v)                       # column -> u, row -> v
        d = np.stack(_FACE_DIR[name](uu, vv), -1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)

        def ae(x, y):
            return np.arctan2(x * y, np.sqrt(x * x + y * y + 1.0))
        du, dv = 1.0 / w, 1.0 / h                      # half texel in [-1,1]
        u0, u1, v0, v1 = uu - du, uu + du, vv - dv, vv + dv
        dom = ae(u0, v0) - ae(u0, v1) - ae(u1, v0) + ae(u1, v1)
        col = np.concatenate([img[..., :3] ** 2, img[..., 3:4]], -1) * dom[..., None]
        for k, N in enumerate(AXES):
            cs = np.maximum(d @ N, 0.0)
            out[k] += np.tensordot(cs, col, axes=([0, 1], [0, 1]))
    return out * 0.31830987334251404                     # 1/pi as float32


# --------------------------------------------------------------------------------------------
# Everything the sky draw sees
# --------------------------------------------------------------------------------------------
def advsky_constants(atmo: dict, lighting: dict, sky: dict | None = None, faces: dict | None = None,
                     hdr: bool = True, haze_was_edited: bool = False,
                     env_map_ready: bool = True) -> dict:
    sky = sky or {}
    A = atmosphere_fields(atmo, haze_was_edited)
    env_diffuse = min(max(float(lighting.get("EnvironmentDiffuseScale", 0.0)), 0.0), 1.0)
    lp = lighting_parameters(float(lighting.get("ClockTime", 14.0)),
                             float(lighting.get("GeographicLatitude", 41.733)), env_diffuse)
    brightness = float(lighting.get("Brightness", 1.0))
    cst2 = _c255(lighting.get("ColorShift_Top", (0, 0, 0))) ** 2
    csb2 = _c255(lighting.get("ColorShift_Bottom", (0, 0, 0))) ** 2
    amb2 = _c255(lighting.get("Ambient", (128, 128, 128))) ** 2
    oamb2 = _c255(lighting.get("OutdoorAmbient", (128, 128, 128))) ** 2

    # ---- cb0 (GlobalShaderData) -----------------------------------------------------------------
    bscale = _brightness_scale(brightness, hdr)
    sc2 = lp["sun_color"] ** 2
    lamp0_color = 0.9 * bscale * colour_shift(sc2, sc2, cst2, env_diffuse)
    lamp1_color = 0.36 * bscale * colour_shift(sc2, np.zeros(3), csb2, env_diffuse)
    lamp0_dir = -lp["lamp"] / np.linalg.norm(lp["lamp"])

    irr = None
    if faces is None:
        faces = load_default_faces()
    if faces is not None:
        irr = sky_irradiance(faces)
    irr_avg = irr.mean(axis=0) if irr is not None else None                             # mean of the 6 axes

    if env_map_ready:
        fog_color = A["Color"] ** 2
    else:
        base = irr_avg[:3] if irr_avg is not None else np.zeros(3)
        fog_color = base * A["Color"] ** 2 * 0.5 * (lp["sky_top"] ** 2 + lp["sky_bottom"] ** 2)

    # ---- AdvSky sky properties --------------------------------------------------------------------
    shown = 1.0 if sky.get("CelestialBodiesShown", True) else 0.0
    sun_size = float(sky.get("SunAngularSize", 21.0))
    moon_size = float(sky.get("MoonAngularSize", 11.0))
    if lp["sun"][1] > 0.0:
        sun_disk = 0.9 * brightness * colour_shift(lp["sun_color"], lp["sun_color"], cst2, env_diffuse)
    else:
        sun_disk = np.zeros(3)
    moon_disk = np.full(3, min(1.0, 1.0 - lp["sky_top"][1] + 0.1))

    fog_offset = np.array([-LOG2E * A["haze_strength"] + 0.0, A["haze_power"], 0.0, 0.0])
    glare = np.array([*A["extinction"], A["Glare"]])
    color0 = np.array([*lp["sky_top"], 1.0])
    color1 = np.array([*lp["sky_bottom"], 1.0])

    half = lambda deg: 2700.0 * math.tan(deg * 0.008726646259971648)                       # half angle in radians
    return {
        # cb1 Params of AdvSkyFS / AdvSkyVS
        "color0": color0, "color1": color1, "fogOffset": fog_offset, "glare": glare,
        "irradiance": None if irr is None else irr[:, :3], "irradiance_w": None if irr is None else irr[:, 3],
        # cb0 Globals read by AdvSkyFS
        "fogColor": fog_color,
        "lamp0Color": lamp0_color,
        "lamp0Dir": lamp0_dir,
        # other globals set by the same call (not read by AdvSkyFS)
        "lamp1Color": lamp1_color, "ambientColor": amb2, "skyAmbient": np.maximum(oamb2 - amb2, 0.0),
        "skyGradientTop": lp["sky_top"] ** 2, "skyGradientBottom": lp["sky_bottom"] ** 2,
        # sun / moon billboards (AdvSunVS/FS, cb1 color0 = color1)
        "sun": {"dir": lp["sun"], "pos": lp["sun"] * 2700.0, "half_size": half(sun_size),
                "color": np.array([*sun_disk, shown]), "draws": 3},
        "moon": {"dir": lp["moon"], "pos": lp["moon"] * 2700.0, "half_size": half(moon_size),
                 "color": np.array([*moon_disk, shown]), "draws": 1},
        "lighting_parameters": lp, "atmosphere_fields": A, "irradiance_avg": irr_avg,
    }


def advsky_pixel(c: dict, d, tex_rgba, world_y: float, exposure: float = 1.0, linear: bool = False):
    """AdvSkyFS / AdvSkyLinearFS for one view direction d and one skybox texel (sRGB 0..1)."""
    d = np.asarray(d, float); d = d / np.linalg.norm(d)
    fo, gl = c["fogOffset"], c["glare"]
    hz = 1.0 - 2.0 ** (fo[0] / (2.0 ** (math.log2(max(d[1], 1e-5)) * fo[1]) + 0.001))
    g = max(float(np.dot(d, -c["lamp0Dir"])) * 0.5 + 0.5, 1e-30)
    glare = np.clip(hz * g ** gl[:3], 0, 1) * gl[3] * c["lamp0Color"]
    T = min(1.0 - hz, 1.0)
    p, n = np.clip(d, 0, 1) ** 2, np.clip(-d, 0, 1) ** 2
    I = c["irradiance"] if c["irradiance"] is not None else np.zeros((6, 3))
    cube = p[0] * I[0] + n[0] * I[1] + p[1] * I[2] + n[1] * I[3] + p[2] * I[4] + n[2] * I[5]
    atm = cube * c["fogColor"] + glare
    t = min(max(world_y * 0.000588, 0.0), 1.0)                       # AdvSkyVS
    vcol = c["color1"] + t * (c["color0"] - c["color1"])
    tx = np.asarray(tex_rgba, float) * vcol
    rgb = atm + T * (tx[:3] ** 2 - atm)
    if linear:
        return rgb * tx[3]
    return np.sqrt(np.clip(rgb * exposure, 0, 1)) * tx[3]


def advsky_vertex_cpu(c: dict, d):
    """Old per-vertex CPU sky path (dead, kept for reference): note the haze exponent is
    (haze_power-0.6)^2 here but the raw haze_power on the GPU, and the irradiance cube is multiplied by the
    *unsquared* Atmosphere.Color."""
    A = c["atmosphere_fields"]
    d = np.asarray(d, float); d = d / np.linalg.norm(d)
    e = 0.0 if A["haze_power"] == 0.0 else (A["haze_power"] - 0.6) ** 2
    hz = 1.0 - 2.0 ** (-LOG2E * A["haze_strength"] / (min(max(d[1], 0.0), 1.0) ** e + 0.001))
    g = -float(np.dot(d, c["lamp0Dir"])) * 0.5 + 0.5
    glare = np.clip(g ** A["extinction"] * hz, 0, 1) * A["Glare"] * c["lamp0Color"]
    p, n = np.clip(d, 0, 1) ** 2, np.clip(-d, 0, 1) ** 2
    I = c["irradiance"]
    cube = p[0] * I[0] + n[0] * I[1] + p[1] * I[2] + n[1] * I[3] + p[2] * I[4] + n[2] * I[5]
    return cube * A["Color"] + glare, min(max(1.0 - hz, 0.0), 1.0)


if __name__ == "__main__":
    np.set_printoptions(precision=5, suppress=True)
    atmo = {"Density": 0.3, "Offset": 0.25, "Color": (199, 199, 199), "Decay": (106, 112, 125),
            "Glare": 0.0, "Haze": 0.0}
    lighting = {"ClockTime": 14.5, "GeographicLatitude": 0.0, "Brightness": 3.0,
                "Ambient": (70, 70, 70), "OutdoorAmbient": (70, 70, 70),
                "ColorShift_Top": (0, 0, 0), "ColorShift_Bottom": (0, 0, 0),
                "EnvironmentDiffuseScale": 1.0, "EnvironmentSpecularScale": 1.0}
    sky = {"SunAngularSize": 21.0, "MoonAngularSize": 11.0, "CelestialBodiesShown": True, "StarCount": 3000}
    c = advsky_constants(atmo, lighting, sky)
    lp = c["lighting_parameters"]
    print("Default new place, ClockTime 14.5, lat 0, Brightness 3, Atmosphere 0.3/0.25/199/(106,112,125)/0/0")
    print(f"  LightingParameters: sun={lp['sun']} moon={lp['moon']} lamp={'moon' if lp['is_moon'] else 'sun'}")
    print(f"    sky_top={lp['sky_top']} sun_color={lp['sun_color']} sky_bottom={lp['sky_bottom']}")
    print("  cb1 Params:")
    print(f"    color0     = {c['color0']}")
    print(f"    color1     = {c['color1']}")
    print(f"    fogOffset  = {c['fogOffset']}")
    print(f"    glare      = {c['glare']}")
    if c["irradiance"] is not None:
        for name, row, w in zip(("+x", "-x", "+y", "-y", "+z", "-z"), c["irradiance"], c["irradiance_w"]):
            print(f"    irradiance[{name}] = {row}  (w={w:.5f})")
    print("  cb0 Globals:")
    print(f"    FogColor   = {c['fogColor']}   (= Atmosphere.Color^2)")
    print(f"    Lamp0Color = {c['lamp0Color']}")
    print(f"    Lamp0Dir   = {c['lamp0Dir']}")
    print(f"    AmbientColor = {c['ambientColor']}  SkyAmbient = {c['skyAmbient']}  Lamp1Color = {c['lamp1Color']}")
    print(f"  sun  billboard: half={c['sun']['half_size']:.3f} studs at 2700, color={c['sun']['color']}")
    print(f"  moon billboard: half={c['moon']['half_size']:.3f} studs at 2700, color={c['moon']['color']}")
    T = 2.0 ** (c["fogOffset"][0] / (1.0 + 0.001))
    print(f"  => haze transmittance T = {T:.6f} everywhere: sky pixel = (skybox*color)^2, atmosphere term inert")
