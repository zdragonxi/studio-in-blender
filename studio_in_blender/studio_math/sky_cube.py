#!/usr/bin/env python3
"""Studio ambient-cube sky faces computed once on the CPU (instead of per-pixel SH9 sampling).

  python tools/sky_cube.py [clock]   -> prints the six shader parameters

E_sky(axis) = sum L(d) w(d.axis) / sum w, w(c) = 1/4 + c/2 + 5/16 (3c^2 - 1)/2 over the sphere
(SH9 irradiance, same kernel as the shader), with L = (sky texture * tint(dir.y))^2, tint from
Studio's IBL1 top/bottom tables (shader iblTop/iblBottom).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .studio_env import env_radiance  # noqa: E402

TOP_T = [0.0, 14400.0, 18000.0, 19800.0, 21600.0, 23400.0, 63000.0, 64800.0, 66000.0, 86400.0]
TOP_C = [(0.2,) * 3, (0.1,) * 3, (0.17, 0.17, 0.2), (0.3, 0.25, 0.11), (0.3, 0.25, 0.11), (1.0,) * 3, (1.0,) * 3,
         (0.5, 0.3, 0.15), (0.1,) * 3, (0.2,) * 3]
BOT_T = [0.0, 10800.0, 14400.0, 19800.0, 21600.0, 23400.0, 63000.0, 64800.0, 66000.0, 72000.0, 75600.0, 86400.0]
BOT_C = [(0.1,) * 3, (0.2,) * 3, (0.21, 0.21, 0.28), (0.4, 0.3, 0.3), (0.3, 0.2, 0.3), (1.0,) * 3, (1.0,) * 3,
         (0.4, 0.3, 0.2), (0.3, 0.2, 0.3), (0.3, 0.2, 0.3), (0.2,) * 3, (0.1,) * 3]
AXES = {"uSkyCubePX": (1, 0, 0), "uSkyCubeNX": (-1, 0, 0), "uSkyCubePY": (0, 1, 0),
        "uSkyCubeNY": (0, -1, 0), "uSkyCubePZ": (0, 0, 1), "uSkyCubeNZ": (0, 0, -1)}


def table(sec, ts, cs):
    cs = np.array(cs, float)
    for i in range(len(ts) - 1):
        if sec <= ts[i + 1]:
            t = np.clip((sec - ts[i]) / (ts[i + 1] - ts[i]), 0, 1)
            return cs[i] * (1 - t) + cs[i + 1] * t
    return cs[-1]


def sky_cube(clock: float, n: int = 200000) -> dict:
    sec = (clock % 24.0) * 3600.0
    top, bot = table(sec, TOP_T, TOP_C), table(sec, BOT_T, BOT_C)
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    ph = 2.39996323 * i
    d = np.stack([r * np.cos(ph), z, r * np.sin(ph)], -1)
    tint = bot + (top - bot) * np.clip(d[:, 1:2], 0, 1)
    L = env_radiance(d) * tint * tint
    out = {}
    for k, a in AXES.items():
        c = d @ np.array(a, float)
        w = 0.25 + 0.5 * c + 0.3125 * (1.5 * c * c - 0.5)
        out[k] = ((L * w[:, None]).sum(0) / w.sum()).round(6).tolist()
    return out


if __name__ == "__main__":
    print(json.dumps(sky_cube(float(sys.argv[1]) if len(sys.argv) > 1 else 14.5), indent=1))
