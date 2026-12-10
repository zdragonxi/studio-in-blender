"""Where the add-on finds its data files and the shared numpy modules.

Released add-on: the files sit inside the package with the same relative paths as in the
development workspace (calibration/..., rendering-audit/...), and the numpy modules in studio_math/.
Development checkout: falls back to the workspace two folders up.
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parent
MATH = PKG / "studio_math"
_WORKSPACE = PKG.parent.parent                      # development only

DATA = {
    "sky/side.png": "calibration/sky_6444884337/side.png",
    "sky/up.png": "calibration/sky_6444884337/up.png",
    "sky/dn.png": "calibration/sky_6444884337/dn.png",
    "sky/sun.jpg": "calibration/studio_sky/sun.jpg",
    "sky/moon.jpg": "calibration/studio_sky/moon.jpg",
    "brdf_lut.npy": "calibration/brdfLUT_rg16f.npy",
    "indoor_cube_mips.npz": "calibration/indoor_env/indoor_cube_mips.npz",
    "indoor_env.json": "calibration/indoor_env/indoor_env.json",
    "shadow_blur_tables.json": "rendering-audit/shadow-blur-tables.json",
    "presets/default_place.json": "calibration/presets/default_place.json",
    "sky/irradiance.npy": "calibration/sky_6444884337/irradiance.npy",   # written by the release build
}
MATH_MODULES = ("studio_atmosphere", "studio_env", "sky_cube", "image_io", "studio_voxelizer", "skylight_model")


def data(name: str) -> Path:
    rel = DATA.get(name, name)
    for base in (PKG, _WORKSPACE):
        p = base / rel
        if p.exists():
            return p
    raise FileNotFoundError(f"studio_in_blender: missing data file {rel}")


def math_modules() -> None:
    """Development only: make the workspace's numpy modules importable by name."""
    if not MATH.is_dir():
        d = str(_WORKSPACE / "tools")
        if d not in sys.path:
            sys.path.insert(0, d)


def mod(name: str):
    """A shared numpy module (studio_atmosphere, sky_cube, ...)."""
    if MATH.is_dir():
        return importlib.import_module(f"{__package__}.studio_math.{name}")
    math_modules()
    return importlib.import_module(name)
