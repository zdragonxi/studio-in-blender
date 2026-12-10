"""Roblox Lighting properties -> the per-frame values every pass reads (Roblox space, Y up).

Measured against Studio captures:
  sun direction  (cos l cos p, sin l cos p, sin p), l = (ClockTime - 6) * 15 deg, p = latitude - 23.5 deg;
                 at night the moon (-x, -y, z) lights the scene
  Lamp0          0.5 * Brightness * (sunTable(t) / 0.75)^2, shaped by ColorShift_Top
  ambient        Ambient^2 + (max(Ambient, OutdoorAmbient)^2 - Ambient^2) * skylight
  ambient cube   EnvironmentDiffuseScale * sky irradiance (SH9, tinted by time of day) per axis,
                 split into an indoor part and the outdoor excess that scales with skylight
  exposure       2^ExposureCompensation * 0.25 into the scene target (radiance clips at 4)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import assets

DEFAULT_PLACE = {
    "ClockTime": 14.5, "GeographicLatitude": 0.0, "Brightness": 3.0, "Ambient": (70, 70, 70),
    "OutdoorAmbient": (70, 70, 70), "ColorShift_Top": (0, 0, 0), "ColorShift_Bottom": (0, 0, 0),
    "EnvironmentDiffuseScale": 1.0, "EnvironmentSpecularScale": 1.0, "ExposureCompensation": 0.0,
    "ShadowSoftness": 0.2,
}
DEFAULT_ATMOSPHERE = {"Density": 0.3, "Offset": 0.25, "Color": (199, 199, 199), "Decay": (106, 112, 125),
                      "Glare": 0.0, "Haze": 0.0}
# A new place's Sky object: 11-degree sun with a soft white disc image. Without a Sky object Studio
# draws its built-in sun image at 21 degrees (SunTexture "BUILTIN").
DEFAULT_SKY = {"CelestialBodiesShown": True, "SunAngularSize": 11.0, "MoonAngularSize": 11.0, "SunTexture": "PLACE"}

# Studio's sun colour over the day (gamma values; seconds since midnight)
_SUN_T = (0.0, 18000.0, 21600.0, 22050.0, 23400.0, 63000.0, 63900.0, 64800.0, 66600.0, 86400.0)
_SUN_C = ((0.2,) * 3, (0.1,) * 3, (0.0,) * 3, (0.6, 0.6, 0.0), (0.75,) * 3, (0.75,) * 3, (0.1, 0.1, 0.075),
          (0.1, 0.05, 0.05), (0.1,) * 3, (0.2,) * 3)


def _table(sec, ts, cs):
    cs = np.asarray(cs, float)
    for i in range(len(ts) - 1):
        if sec <= ts[i + 1]:
            t = min(max((sec - ts[i]) / (ts[i + 1] - ts[i]), 0.0), 1.0)
            return cs[i] * (1 - t) + cs[i + 1] * t
    return cs[-1]


def c255(c) -> np.ndarray:
    return np.clip(np.asarray(c, float) / 255.0, 0.0, 1.0)


def sun_direction(clock: float, latitude: float) -> np.ndarray:
    lam = math.radians((clock % 24.0 - 6.0) * 15.0)
    phi = math.radians(latitude - 23.5)
    return np.array([math.cos(lam) * math.cos(phi), math.sin(lam) * math.cos(phi), math.sin(phi)])


@dataclass
class Frame:
    """Everything the surface / sky passes read for one lighting state."""
    sun_dir: np.ndarray                 # towards the light (sun by day, moon by night)
    lamp0: np.ndarray                   # light colour
    lamp1: np.ndarray                   # back light (zero under the measured settings)
    ambient: np.ndarray                 # Ambient^2
    outdoor_ambient: np.ndarray         # max(Ambient, OutdoorAmbient)^2 - Ambient^2  (x skylight)
    cube: np.ndarray                    # (12, 3): outdoor excess 0..5, indoor 6..11 (+x -x +y -y +z -z)
    grad_top: np.ndarray                # sky gradient (squared) applied to sky reflections
    grad_bottom: np.ndarray
    env_specular: float
    env_diffuse: float
    exposure: float                     # scene target scale
    shadow_softness: float
    fog: tuple = (0.0, 0.0, 0.0, 0.0)          # visibility exp2(z d + x) - w; y = minimum fog lod / 5
    fog_enabled: bool = False
    sky: dict = field(default_factory=dict)   # sky pass constants (studio_atmosphere.advsky_constants)
    key: tuple = ()                     # changes whenever the environment cube must be rebuilt
    sun_body: np.ndarray = None         # the sun itself (below the horizon at night): SunRays follow it


_CUBE_CACHE: dict = {}


def _sky_cube(clock: float) -> np.ndarray:
    """SH9 sky irradiance per axis for this time of day (cached: it only depends on the tint)."""
    sc = assets.mod("sky_cube")
    sec = (clock % 24.0) * 3600.0
    key = tuple(np.round(np.r_[sc.table(sec, sc.TOP_T, sc.TOP_C), sc.table(sec, sc.BOT_T, sc.BOT_C)], 5))
    if key not in _CUBE_CACHE:
        d = sc.sky_cube(clock, n=100000)
        _CUBE_CACHE[key] = np.array([d[k] for k in ("uSkyCubePX", "uSkyCubeNX", "uSkyCubePY", "uSkyCubeNY",
                                                    "uSkyCubePZ", "uSkyCubeNZ")])
    return _CUBE_CACHE[key]


_SKY_FACES: dict = {}


def default_sky_irradiance(sa, faces):
    """The default sky's irradiance. It only depends on the sky images, so the release build stores it
    (sky/irradiance.npy, the same numbers); computing it here took most of the first frame (~0.9 s)."""
    try:
        return np.load(assets.data("sky/irradiance.npy"))
    except FileNotFoundError:
        return sa.sky_irradiance(faces)


def _sky_constants(atmosphere, L, sky):
    """studio_atmosphere.advsky_constants with the default sky's faces and their irradiance
    computed once (they do not change with the lighting)."""
    sa = assets.mod("studio_atmosphere")
    if "faces" not in _SKY_FACES:
        _SKY_FACES["faces"] = sa.load_default_faces()
        _SKY_FACES["irr"] = default_sky_irradiance(sa, _SKY_FACES["faces"])
    orig = sa.sky_irradiance
    sa.sky_irradiance = lambda faces: _SKY_FACES["irr"] if faces is _SKY_FACES["faces"] else orig(faces)
    try:
        return sa.advsky_constants(atmosphere, L, sky, faces=_SKY_FACES["faces"])
    finally:
        sa.sky_irradiance = orig


def frame(lighting: dict, atmosphere: dict | None = None, sky: dict | None = None,
          indoor_irradiance: np.ndarray | None = None) -> Frame:
    L = dict(DEFAULT_PLACE, **(lighting or {}))
    atmosphere = dict(DEFAULT_ATMOSPHERE, **(atmosphere or {}))
    sky = dict(DEFAULT_SKY, **(sky or {}))
    clock, lat = float(L["ClockTime"]), float(L["GeographicLatitude"])
    sec = (clock % 24.0) * 3600.0
    sun = sun_direction(clock, lat)
    light = sun if sun[1] > 0.0 else np.array([-sun[0], -sun[1], sun[2]])

    tbl = _table(sec, _SUN_T, _SUN_C) / 0.75
    lamp0 = 0.5 * float(L["Brightness"]) * tbl * tbl
    cst = c255(L["ColorShift_Top"]) ** 2
    s = float(np.linalg.norm(cst - cst.mean()))
    lamp0 = lamp0 * ((1.0 - s) + math.sqrt(3.0) * s * cst)

    a, o = c255(L["Ambient"]), c255(L["OutdoorAmbient"])
    ambient = a * a
    outdoor = np.maximum(ambient, o * o) - ambient

    eds = min(max(float(L["EnvironmentDiffuseScale"]), 0.0), 1.0)
    ess = min(max(float(L["EnvironmentSpecularScale"]), 0.0), 1.0)
    indoor = np.zeros((6, 3)) if indoor_irradiance is None else np.asarray(indoor_irradiance, float)
    sky_irr = _sky_cube(clock)
    cube = np.zeros((12, 3))
    cube[0:6] = eds * (sky_irr - indoor)
    cube[6:12] = eds * indoor

    c = dict(_sky_constants(atmosphere, L, sky))
    c["sun_texture"] = str(sky.get("SunTexture", "PLACE"))
    lp = c["lighting_parameters"]
    exposure = 2.0 ** float(L["ExposureCompensation"]) * 0.25
    has_atmo = atmosphere.get("Enabled", True)
    dens = min(max(float(atmosphere["Density"]), 0.0), 1.0)
    fog = (0.0, min(max(float(atmosphere["Offset"]), 0.0), 1.0), -0.14427 * dens ** 4, 0.0)
    key = (round(clock, 4), round(lat, 4), round(eds, 4), tuple(np.round(c["fogColor"], 5)),
           tuple(np.round(c["fogOffset"], 5)), tuple(np.round(c["glare"], 5)))
    return Frame(sun_dir=light, lamp0=lamp0, lamp1=np.zeros(3), ambient=ambient, outdoor_ambient=outdoor,
                 cube=cube, grad_top=np.asarray(lp["sky_top"]) ** 2, grad_bottom=np.asarray(lp["sky_bottom"]) ** 2,
                 env_specular=ess, env_diffuse=eds, exposure=exposure,
                 shadow_softness=float(L["ShadowSoftness"]), fog=fog, fog_enabled=bool(has_atmo), sky=c, key=key,
                 sun_body=sun)
