#!/usr/bin/env python3
"""Roblox Studio voxel skylight, reimplemented.

Skylight propagation:
  * 4-stud voxels; chunks 32(x) x 16(y) x 32(z); processed top-down per y layer.
  * For every voxel, avg8 = rounded average (tree of pairwise rounded averages) of the 8 horizontal neighbours of
    the light value L in the layer above (the voxel's own column is not included).
  * skylight byte = 252 - ((255 - avg8)^4 >> 24)
  * L(this layer) = max(0, avg8 - max(occA * 180/256, occB, occC * 180/256))
Shader side (DefaultUnifiedSurfaceAppearanceVS and its light-grid constants):
  * sample position = P + 6 * N (studs), texel size 4 studs, texel centres at 4i+2 on all
    axes (no y shift: validated against a Studio Part-roof readback, MAE 0.0018 vs 0.012 with
    the -0.49 texel shift read from the VS); trilinear; value / 255.
Occupancy: tools/studio_voxelizer.py (Studio's voxelizer rules).
"""
from __future__ import annotations

import numpy as np

VOXEL = 4.0
OCC_DIAG = 180  # int(255 / sqrt(2))


def pavg(a, b):
    return (a.astype(np.int32) + b + 1) >> 1


def avg8(L):
    """L: (nz, nx) uint8 light of the layer above, edges padded with 255 (open sky)."""
    P = np.pad(L.astype(np.int32), 1, constant_values=255)
    c = lambda dz, dx: P[1 + dz:P.shape[0] - 1 + dz, 1 + dx:P.shape[1] - 1 + dx]
    e = pavg(pavg(c(1, 0), c(0, 1)), pavg(c(0, -1), c(-1, 0)))
    d = pavg(pavg(c(1, 1), c(1, -1)), pavg(c(-1, 1), c(-1, -1)))
    return pavg(e, d)


def propagate(occA, occB, occC):
    """occ*: (ny, nz, nx) uint8 occupancy, y index 0 = bottom. Returns skylight bytes (ny,nz,nx)."""
    ny, nz, nx = occB.shape
    sky = np.zeros((ny, nz, nx), np.uint8)
    L = np.full((nz, nx), 255, np.int32)
    for y in range(ny - 1, -1, -1):
        a = avg8(L)
        t = 255 - a
        sky[y] = 252 - ((t * t) * (t * t) >> 24)
        occ = np.maximum(np.maximum((occA[y].astype(np.int32) * OCC_DIAG) >> 8, occB[y]), (occC[y].astype(np.int32) * OCC_DIAG) >> 8)
        L = np.maximum(a - occ, 0)
    return sky


class SkylightGrid:
    def __init__(self, origin, sky):
        self.origin = np.asarray(origin, float)  # world position of voxel (0,0,0) min corner
        self.sky = sky.astype(np.float32) / 255.0  # (ny, nz, nx)

    def sample(self, p, n):
        q = (np.asarray(p, float) + 6.0 * np.asarray(n, float) - self.origin) / VOXEL
        fx = q[..., 0] - 0.5
        fz = q[..., 2] - 0.5
        fy = q[..., 1] - 0.5
        ny, nz, nx = self.sky.shape

        def at(iy, iz, ix):
            inside = (iy >= 0) & (iy < ny) & (iz >= 0) & (iz < nz) & (ix >= 0) & (ix < nx)
            v = self.sky[np.clip(iy, 0, ny - 1), np.clip(iz, 0, nz - 1), np.clip(ix, 0, nx - 1)]
            return np.where(inside, v, 252 / 255.0)

        x0, y0, z0 = np.floor(fx).astype(int), np.floor(fy).astype(int), np.floor(fz).astype(int)
        tx, ty, tz = fx - x0, fy - y0, fz - z0
        out = 0
        for dy in (0, 1):
            for dz in (0, 1):
                for dx in (0, 1):
                    w = (tx if dx else 1 - tx) * (ty if dy else 1 - ty) * (tz if dz else 1 - tz)
                    out = out + w * at(y0 + dy, z0 + dz, x0 + dx)
        return out


def voxelize(inside_fn, lo, hi, ss=8):
    """Fraction-of-volume occupancy (0..255) of each voxel in [lo, hi) (multiples of 4)."""
    lo = np.asarray(lo, float); hi = np.asarray(hi, float)
    n = ((hi - lo) / VOXEL).astype(int)
    s = (np.arange(ss) + 0.5) / ss * VOXEL
    occ = np.zeros((n[1], n[2], n[0]), np.float32)
    sy, sz, sx = np.meshgrid(s, s, s, indexing="ij")
    sub = np.stack([sx.ravel(), sy.ravel(), sz.ravel()], -1)  # (ss^3, 3)
    for iy in range(n[1]):
        cz, cx = np.meshgrid(np.arange(n[2]), np.arange(n[0]), indexing="ij")
        base = np.stack([lo[0] + cx * VOXEL, np.full_like(cx, lo[1] + iy * VOXEL, dtype=float), lo[2] + cz * VOXEL], -1)
        pts = base[:, :, None, :] + sub[None, None]
        occ[iy] = inside_fn(pts.reshape(-1, 3)).reshape(n[2], n[0], -1).mean(-1)
    return np.clip(np.round(occ * 255), 0, 255).astype(np.uint8)
