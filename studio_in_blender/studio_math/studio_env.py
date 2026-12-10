#!/usr/bin/env python3
"""Exact Roblox Studio sky environment + BRDF LUT helpers (measured from the live install).

* Sky faces: calibration/sky_<id>/{side,up,dn}.png pulled from Studio's local asset cache
  (identified by reproducing Studio's rendered sky to ~1.5/255). Radiance = texture^2
  (AdvSkyLinearEnvFS gamma-2 decode).
* brdfLUT: Studio's PlatformContent/pc/textures/brdfLUT.dds (RG16F, u = roughness, v = NdotV).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

from . import image_io

ROOT = Path(__file__).resolve().parent.parent
SKY_DIR = ROOT / "calibration" / "sky_6444884337"


@lru_cache(maxsize=None)
def faces():
    out = {}
    for k in ("side", "up", "dn"):
        a = image_io.read(SKY_DIR / f"{k}.png", "RGB").astype(np.float64) / 255.0
        out[k] = a * a
    return out


def _sample(img, u, v):
    h, w, _ = img.shape
    x = np.clip(u, 0, 1) * (w - 1)
    y = np.clip(v, 0, 1) * (h - 1)
    x0 = np.floor(x).astype(int); y0 = np.floor(y).astype(int)
    x1 = np.minimum(x0 + 1, w - 1); y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[..., None]; fy = (y - y0)[..., None]
    return (img[y0, x0] * (1 - fx) + img[y0, x1] * fx) * (1 - fy) + (img[y1, x0] * (1 - fx) + img[y1, x1] * fx) * fy


def env_radiance(d: np.ndarray) -> np.ndarray:
    """Linear sky radiance for unit directions d (..., 3), Roblox Y-up world."""
    f = faces()
    dx, dy, dz = d[..., 0], d[..., 1], d[..., 2]
    ax, ay, az = np.abs(dx), np.abs(dy), np.abs(dz)
    out = np.zeros(d.shape[:-1] + (3,))
    side = (ay < np.maximum(ax, az))
    m = np.maximum(ax, az)
    hor = np.where(ax >= az, np.where(dx > 0, dz, -dz), np.where(dz > 0, -dx, dx))
    u = 0.5 + 0.5 * hor / np.maximum(m, 1e-9)
    v = 0.5 - 0.5 * dy / np.maximum(m, 1e-9)
    out[side] = _sample(f["side"], u[side], v[side])
    up = (~side) & (dy > 0)
    out[up] = _sample(f["up"], (1 - dz[up] / ay[up]) * 0.5, (1 - dx[up] / ay[up]) * 0.5)
    dn = (~side) & (dy <= 0)
    out[dn] = _sample(f["dn"], (1 - dz[dn] / ay[dn]) * 0.5, (dx[dn] / ay[dn] + 1) * 0.5)
    return out


@lru_cache(maxsize=None)
def brdf_lut():
    return np.load(ROOT / "calibration" / "brdfLUT_rg16f.npy")


def brdf_ab(roughness, ndv):
    lut = brdf_lut()
    h, w, _ = lut.shape
    u = np.clip(np.asarray(roughness, float), 0, 1) * w - 0.5
    v = np.clip(np.asarray(ndv, float), 1e-4, 1) * h - 0.5
    x0 = np.clip(np.floor(u).astype(int), 0, w - 1); x1 = np.clip(x0 + 1, 0, w - 1)
    y0 = np.clip(np.floor(v).astype(int), 0, h - 1); y1 = np.clip(y0 + 1, 0, h - 1)
    fx = np.clip(u - np.floor(u), 0, 1)[..., None]; fy = np.clip(v - np.floor(v), 0, 1)[..., None]
    return (lut[y0, x0] * (1 - fx) + lut[y0, x1] * fx) * (1 - fy) + (lut[y1, x0] * (1 - fx) + lut[y1, x1] * fx) * fy


def env_fresnel(F0, roughness, ndv):
    ab = brdf_ab(roughness, ndv)
    a, b = ab[..., 0:1], ab[..., 1:2]
    return (np.asarray(F0) * a + b) / (a + b)


def _hammersley(n):
    i = np.arange(n)
    rad = np.array([int(bin(k)[2:].zfill(32)[::-1], 2) for k in i], dtype=np.float64) / 2.0**32
    return (i + 0.5) / n, rad


@lru_cache(maxsize=None)
def prefiltered_profile(roughness: float, n_y: int = 257, n_samples: int = 2048, n_az: int = 16):
    """GGX-prefiltered env (N=V=R) as a function of R.y, averaged over azimuth.

    Returns (ys, colors[n_y, 3]). Roughness 0 returns the raw azimuth-averaged radiance.
    """
    ys = np.linspace(-1, 1, n_y)
    out = np.zeros((n_y, 3))
    az = (np.arange(n_az) + 0.5) / n_az * 2 * np.pi
    if roughness <= 1e-4:
        for j, y in enumerate(ys):
            s = np.sqrt(max(0.0, 1 - y * y))
            d = np.stack([s * np.cos(az), np.full_like(az, y), s * np.sin(az)], -1)
            out[j] = env_radiance(d).mean(0)
        return ys, out
    a2 = roughness ** 4
    x1, x2 = _hammersley(n_samples)
    cos_t = np.sqrt((1 - x2) / (1 + (a2 - 1) * x2))
    sin_t = np.sqrt(1 - cos_t ** 2)
    phi = 2 * np.pi * x1
    Ht = np.stack([sin_t * np.cos(phi), sin_t * np.sin(phi), cos_t], -1)  # tangent space, z = R
    for j, y in enumerate(ys):
        acc = np.zeros(3); wsum = 0.0
        for a0 in az[:4]:
            s = np.sqrt(max(0.0, 1 - y * y))
            R = np.array([s * np.cos(a0), y, s * np.sin(a0)])
            up = np.array([0.0, 1.0, 0.0]) if abs(R[1]) < 0.999 else np.array([1.0, 0.0, 0.0])
            T = np.cross(up, R); T /= np.linalg.norm(T); B = np.cross(R, T)
            H = Ht[:, 0:1] * T + Ht[:, 1:2] * B + Ht[:, 2:3] * R
            L = 2 * (H @ R)[:, None] * H - R
            ndl = L @ R
            ok = ndl > 0
            acc += (env_radiance(L[ok]) * ndl[ok, None]).sum(0)
            wsum += ndl[ok].sum()
        out[j] = acc / wsum
    return ys, out


def prefiltered(R: np.ndarray, roughness: float) -> np.ndarray:
    """Roblox-style lookup: mip = roughness*5, mips prefiltered at roughness k/5 (k = 0..5)."""
    mip = roughness * 5.0
    k0 = int(np.floor(mip)); k1 = min(k0 + 1, 5); t = mip - k0
    ys, p0 = prefiltered_profile(round(k0 / 5.0, 4))
    _, p1 = prefiltered_profile(round(k1 / 5.0, 4))
    y = np.clip(R[..., 1], -1, 1)
    c0 = np.stack([np.interp(y, ys, p0[:, i]) for i in range(3)], -1)
    c1 = np.stack([np.interp(y, ys, p1[:, i]) for i in range(3)], -1)
    return c0 * (1 - t) + c1 * t


@lru_cache(maxsize=None)
def sky_sh9():
    """Order-2 SH projection of the sky radiance (for exact Lambert irradiance)."""
    n = 512
    th = (np.arange(n) + 0.5) / n * np.pi
    ph = (np.arange(2 * n) + 0.5) / (2 * n) * 2 * np.pi
    T, P = np.meshgrid(th, ph, indexing="ij")
    d = np.stack([np.sin(T) * np.cos(P), np.cos(T), np.sin(T) * np.sin(P)], -1)
    L = env_radiance(d)
    dw = (np.sin(T) * (np.pi / n) * (np.pi / n))[..., None]
    Y = sh9_basis(d)
    return np.einsum("ijk,ijc->kc", Y * dw, L)


def sh9_basis(d):
    x, y, z = d[..., 0], d[..., 1], d[..., 2]
    return np.stack([
        0.282095 * np.ones_like(x),
        0.488603 * y, 0.488603 * z, 0.488603 * x,
        1.092548 * x * y, 1.092548 * y * z, 0.315392 * (3 * z * z - 1),
        1.092548 * x * z, 0.546274 * (x * x - y * y)], -1)


def sky_irradiance(n):
    """Cosine-convolved sky irradiance / pi (i.e. what a white Lambert surface reflects)."""
    A = np.array([np.pi, 2 * np.pi / 3, 2 * np.pi / 3, 2 * np.pi / 3, np.pi / 4, np.pi / 4, np.pi / 4, np.pi / 4, np.pi / 4])
    return (sh9_basis(n) * A) @ sky_sh9() / np.pi
