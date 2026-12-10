#!/usr/bin/env python3
"""Roblox Studio part voxelizer -> LightGrid occupancy channels A/B/C.

Re-implementation of Studio's part voxelizer:

  * 4-stud voxels, world aligned (voxel i covers [4i, 4i+4)); chunk origin = idx * (128, 64, 128).
  * Three uint8 channels per voxel, saturating-add accumulated over parts (min(255, sum)):
        A = occlusion of rays travelling along world X
        B = occlusion of rays travelling along world Y (vertical)
        C = occlusion of rays travelling along world Z
    The skylight update subtracts max(A*180>>8, B, C*180>>8).
  * per voxel value = trunc(coverage * (1 - clamp(Transparency, 0, 1)) * 255.5)
  * "big" parts (all Size components >= 4) write the same value (product of per-axis 1D overlaps)
    to A, B and C.  "small" parts (any component < 4) write direction-dependent values: for the
    ray along local axis i the occlusion is u_i * prod_{j!=i} c_j  (u_i = overlap normalised by the
    part's own extent along i), rotated to world axes by |R|.
  * meshes (MeshPart / Union with a TriangleMesh collision geometry) are voxelized as one soft,
    world-axis-aligned ellipsoidal blob per convex-decomposition hull AABB; same value in A/B/C.

Usage:
    from .studio_voxelizer import block, ball, cylinder, wedge, corner_wedge, special_mesh, meshpart, voxelize
    occA, occB, occC = voxelize([block(cf, size), ...], lo=(-64,-32,-64), hi=(64,64,64))
    sky = skylight_model.propagate(occA, occB, occC)
CFrames are 3x4 (rotation | translation) or 4x4 arrays, rotation row-major (columns = local axes).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

VOXEL = 4.0
CSG_FADE_RADIUS = 300.0          # Studio's CSGVoxelizerFadeRadius default
MESH_PER_EXTENTS_SCALE = False   # Studio's VoxelizerMeshPerExtentsScale default (off)
SMALL = 4.0                      # small-part path if any Size component < 4 studs


# ----------------------------------------------------------------------------- primitives
@dataclass
class Prim:
    kind: str                      # block | truss | ball | cylinder | wedge | cornerwedge | ellipsoid | cylinder_y | mesh | skip
    cframe: np.ndarray             # (3, 4)
    size: np.ndarray               # (3,) voxelizer bounds size (Size * SpecialMesh.Scale)
    transparency: float = 0.0
    cast_shadow: bool = True
    character: bool = False        # part of a Humanoid character -> skipped
    hulls: list = field(default_factory=list)   # mesh: [(center(3), size(3)), ...] decomposition AABBs
    geom_scale: np.ndarray = field(default_factory=lambda: np.ones(3))  # mesh geometry scale applied to the hull AABBs


def _cf(cf):
    cf = np.asarray(cf, float)
    if cf.shape == (4, 4):
        cf = cf[:3]
    if cf.shape == (3,):               # bare position
        cf = np.hstack([np.eye(3), cf[:, None]])
    assert cf.shape == (3, 4)
    return cf


def block(cf, size, transparency=0.0, **kw):
    return Prim("block", _cf(cf), np.asarray(size, float), transparency, **kw)


def truss(cf, size, transparency=0.0, **kw):
    return Prim("truss", _cf(cf), np.asarray(size, float), transparency, **kw)


def ball(cf, size, transparency=0.0, **kw):
    """Part.Shape = Ball (sphere distance function, radius = Size.X / 2)."""
    if np.isscalar(size):
        size = (size, size, size)
    return Prim("ball", _cf(cf), np.asarray(size, float), transparency, **kw)


def cylinder(cf, size, transparency=0.0, **kw):
    """Part.Shape = Cylinder (axis = local X)."""
    return Prim("cylinder", _cf(cf), np.asarray(size, float), transparency, **kw)


def wedge(cf, size, transparency=0.0, **kw):
    return Prim("wedge", _cf(cf), np.asarray(size, float), transparency, **kw)


def corner_wedge(cf, size, transparency=0.0, **kw):
    return Prim("cornerwedge", _cf(cf), np.asarray(size, float), transparency, **kw)


def special_mesh(cf, size, mesh_type, scale=(1, 1, 1), offset=(0, 0, 0), transparency=0.0, **kw):
    """Part with a SpecialMesh / BlockMesh / CylinderMesh child (voxelizer bounds:
    bounds size = Size * Scale, bounds position += R @ Offset)."""
    cf = _cf(cf).copy()
    cf[:, 3] = cf[:, 3] + cf[:, :3] @ np.asarray(offset, float)
    s = np.asarray(size, float) * np.asarray(scale, float)
    kind = {"head": "cylinder_y", "torso": "skip", "wedge": "wedge", "sphere": "ellipsoid",
            "cylinder": "cylinder", "filemesh": "skip", "brick": "block",
            "blockmesh": "block", "cylindermesh": "cylinder_y"}[mesh_type.lower()]
    # torso (its own distance function) is not re-implemented; FileMesh is skipped by Studio itself.
    return Prim(kind, cf, s, transparency, **kw)


def meshpart(cf, size, hulls=None, tris=None, decomposition="single", transparency=0.0, geom_scale=(1, 1, 1), **kw):
    """MeshPart / UnionOperation.

    hulls: list of (center, size) AABBs of the collision convex hulls in part-local studs.
    tris:  alternatively an (n,3,3) triangle array in mesh units; the mesh AABB is fitted to `size`
           and centred on the part (MeshPart convention) and hull AABBs are derived with
           `decomposition` = 'single' (one hull = mesh AABB, like CollisionFidelity=Hull) or
           'components' (one AABB per connected triangle component; a stand-in for Roblox's
           convex decomposition, which is not reproduced here).
    NB: CollisionFidelity=Box gives a non-TriangleMesh geometry and Studio does NOT voxelize it.
    """
    size = np.asarray(size, float)
    if hulls is None:
        tris = np.asarray(tris, float).reshape(-1, 3, 3)
        v = tris.reshape(-1, 3)
        bmin, bmax = v.min(0), v.max(0)
        ext = np.where(bmax - bmin > 1e-9, bmax - bmin, 1.0)
        tris = (tris - (bmin + bmax) / 2) / ext * size
        hulls = _hulls_from_tris(tris, decomposition)
    return Prim("mesh", _cf(cf), size, transparency, hulls=[(np.asarray(c, float), np.asarray(s, float)) for c, s in hulls],
                geom_scale=np.asarray(geom_scale, float), **kw)


def _hulls_from_tris(tris, mode):
    if mode == "single":
        v = tris.reshape(-1, 3)
        return [((v.min(0) + v.max(0)) / 2, v.max(0) - v.min(0))]
    if mode != "components":
        raise ValueError(mode)
    v = np.round(tris.reshape(-1, 3), 5)
    _, vid = np.unique(v, axis=0, return_inverse=True)
    vid = vid.reshape(-1, 3)
    parent = np.arange(vid.max() + 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for a, b, c in vid:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[find(rc)] = ra
    roots = np.array([find(t[0]) for t in vid])
    _, comp = np.unique(roots, return_inverse=True)
    k = int(comp.max()) + 1
    lo = np.full((k, 3), np.inf)
    hi = np.full((k, 3), -np.inf)
    np.minimum.at(lo, comp, tris.min(1))
    np.maximum.at(hi, comp, tris.max(1))
    return [((a + b) / 2, b - a) for a, b in zip(lo, hi)]


# ----------------------------------------------------------------------------- helpers
def _opacity255(t):
    return (1.0 - min(1.0, max(0.0, t))) * 255.5


def _centers(lo, n, i0, i1):
    """world voxel centres for global index ranges [i0, i1] (inclusive), arrays shaped (ny, nz, nx)."""
    ax = [lo[k] + VOXEL * (np.arange(i0[k], i1[k] + 1) + 0.5) for k in range(3)]
    Y, Z, X = np.meshgrid(ax[1], ax[2], ax[0], indexing="ij")
    return X, Y, Z


def _range(cmin, cmax, n, eps=0.0):
    i0 = np.floor(cmin / VOXEL).astype(int)
    i1 = np.floor(cmax / VOXEL - eps).astype(int)
    return np.maximum(i0, 0), np.minimum(i1, n - 1)


def _k1(R, s):
    """K1 offsets for the small-part normalised overlap."""
    A = np.abs(R)
    r = A.sum(1)                                     # world row sums of |R|
    if A[0, 0] > A[1, 0] and A[0, 0] > A[2, 0]:      # local x -> world x
        ra, rb = r[0], (r[1] if A[1, 1] > A[2, 1] else r[2])
    elif A[1, 0] > A[2, 0]:                          # local x -> world y
        ra, rb = r[1], (r[0] if A[0, 1] > A[2, 1] else r[2])
    else:                                            # local x -> world z
        ra, rb = r[2], (r[0] if A[0, 1] > A[1, 1] else r[1])
    # (sic) K1.z uses the row sum chosen for local y, as in Studio
    return np.array([0.5 * (1 - s[0]) * (ra - 1), 0.5 * (1 - s[1]) * (rb - 1), 0.5 * (1 - s[2]) * (rb - 1)])


def _directional(t, s, R, simd_bug=False):
    """small-part channel values from per-axis t (each (...)) and caps s.
    Returns (vA, vB, vC) coverage in 0..1 (before opacity)."""
    K1 = _k1(R, s)
    c = [np.clip(t[i], 0, s[i]) for i in range(3)]
    u = [np.clip((t[i] + K1[i]) / s[i], 0, 1) for i in range(3)]
    m = [u[0] * c[1] * c[2], c[0] * u[1] * c[2], c[0] * c[1] * u[2]]
    A = np.abs(R)
    v = [A[k, 0] * m[0] + A[k, 1] * m[1] + A[k, 2] * m[2] for k in range(3)]
    if simd_bug:            # Studio's SIMD small-part block fill: lane 0 stored to all three channels
        return v[0], v[0], v[0]
    return v[0], v[1], v[2]


def _local(X, Y, Z, cf):
    R, T = cf[:, :3], cf[:, 3]
    d = np.stack([X - T[0], Y - T[1], Z - T[2]], -1)
    p = d @ R                                        # = R^T d
    return p[..., 0], p[..., 1], p[..., 2]


# ----------------------------------------------------------------------------- fills
def _fill_block(acc, lo, n, pr, op, simd):
    R, T, size = pr.cframe[:, :3], pr.cframe[:, 3], pr.size
    small = bool(np.any(size < SMALL))
    d = np.abs(np.diag(R))
    axis_aligned = bool(np.all((d <= 1e-4) | (d >= 0.9999)))
    if axis_aligned:                                  # axis-aligned block fill
        W = np.abs(R) @ size
        Wc = np.maximum(W, 0.05 if small else 1.0)
        s = np.minimum(Wc / 4, 1.0)
        hs = Wc / 8 + 0.5
        upper = (T + W / 2) / VOXEL
        K = 1.0 / (s - np.maximum(0.0, upper - np.floor(upper - 0.01) - 1.0))
        i0, i1 = _range(T - W / 2 - lo, T + W / 2 - lo, n, 0.01)
        if np.any(i1 < i0):
            return
        X, Y, Z = _centers(lo, n, i0, i1)
        p = [(X - T[0]) / VOXEL, (Y - T[1]) / VOXEL, (Z - T[2]) / VOXEL]
        t = [np.maximum(hs[i] - np.abs(p[i]), 0) for i in range(3)]
        c = [np.minimum(s[i], t[i]) for i in range(3)]
        if small:
            u = [np.minimum(1.0, t[i] * K[i]) for i in range(3)]
            vals = (u[0] * c[1] * c[2], c[0] * u[1] * c[2], c[0] * c[1] * u[2])
        else:
            v = c[0] * c[1] * c[2]
            vals = (v, v, v)
    else:                                             # rotated block fill (scalar or SIMD)
        sc = np.maximum(size, 0.05 if small else 1.0)
        s = np.minimum(sc / 4, 1.0)
        hs = sc / 8 + 0.5
        e = np.abs(R) @ (size / 2)
        i0, i1 = _range(T - e - lo, T + e - lo, n)
        if np.any(i1 < i0):
            return
        X, Y, Z = _centers(lo, n, i0, i1)
        px, py, pz = _local(X, Y, Z, pr.cframe)
        t = [hs[0] - np.abs(px) / VOXEL, hs[1] - np.abs(py) / VOXEL, hs[2] - np.abs(pz) / VOXEL]
        if small:
            vals = _directional(t, s, R, simd_bug=simd)
        else:
            v = np.clip(t[0], 0, s[0]) * np.clip(t[1], 0, s[1]) * np.clip(t[2], 0, s[2])
            vals = (v, v, v)
    _add(acc, i0, i1, vals, op)


def _shape_distances(kind, px, py, pz, size):
    """per-axis signed distances (studs) used by the distance-function shape fills."""
    hx, hy, hz = size / 2
    if kind == "ball":
        dd = np.sqrt(px * px + py * py + pz * pz) - hx
        return dd, dd, dd
    if kind == "cylinder":          # axis X, radius = min(Y, Z)/2
        r = 0.5 * min(size[1], size[2])
        rad = np.sqrt(py * py + pz * pz) - r
        return np.abs(px) - hx, rad, rad
    if kind == "cylinder_y":        # Head / CylinderMesh: axis Y, radius = min(X, Z)/2
        r = 0.5 * min(size[0], size[2])
        rad = np.sqrt(px * px + pz * pz) - r
        return rad, np.abs(py) - hy, rad
    if kind == "ellipsoid":         # SpecialMesh Sphere
        k = np.sqrt(px * px / hx ** 2 + py * py / hy ** 2 + pz * pz / hz ** 2) - 1.0
        return k * hx, k * hy, k * hz
    if kind == "wedge":
        a = pz * (size[1] / size[2])                 # top of the slope at this z
        dy = np.where(-hy >= py, -hy - py, np.where(py >= a, py - a, -np.minimum(a - py, py + hy)))
        b = py * (size[2] / size[1])                 # slope z at this y
        dz = np.where(b >= pz, b - pz, np.where(pz >= hz, pz - hz, -np.minimum(hz - pz, pz - b)))
        return np.abs(px) - hx, dy, dz
    if kind == "cornerwedge":
        a = py * (size[0] / size[1])
        dx = np.where(a >= px, a - px, np.where(px >= hx, px - hx, -np.minimum(hx - px, px - a)))
        up = np.minimum(px * (size[1] / size[0]), -pz * (size[1] / size[2]))
        dy = np.where(-hy >= py, -hy - py, np.where(py >= up, py - up, -np.minimum(up - py, py + hy)))
        b = -py * (size[2] / size[1])
        dz = np.where(-hz >= pz, -hz - pz, np.where(pz >= b, pz - b, -np.minimum(b - pz, pz + hz)))
        return dx, dy, dz
    raise ValueError(kind)


def _fill_shape(acc, lo, n, pr, op):
    R, T, size = pr.cframe[:, :3], pr.cframe[:, 3], pr.size
    small = bool(np.any(size < SMALL))
    s = np.minimum(size / 4, 1.0)
    e = np.abs(R) @ (size / 2)
    i0, i1 = _range(T - e - lo, T + e - lo, n)
    if np.any(i1 < i0):
        return
    X, Y, Z = _centers(lo, n, i0, i1)
    px, py, pz = _local(X, Y, Z, pr.cframe)
    d = _shape_distances(pr.kind, px, py, pz, size)
    t = [0.5 - d[i] / VOXEL for i in range(3)]
    if small:
        vals = _directional(t, s, R)
    else:
        v = np.clip(t[0], 0, s[0]) * np.clip(t[1], 0, s[1]) * np.clip(t[2], 0, s[2])
        vals = (v, v, v)
    _add(acc, i0, i1, vals, op)


def _fast_sqrt(q):
    i = np.ascontiguousarray(q, np.float32).view(np.int32)
    i = ((i - np.int32(0x00800000)) >> 1) + np.int32(0x20000000)
    return i.view(np.float32).astype(np.float64)


def _fill_mesh(acc, lo, n, pr, op):
    """Mesh fill: one soft ellipsoidal blob per hull AABB."""
    R, T = pr.cframe[:, :3], pr.cframe[:, 3]
    gs = pr.geom_scale
    k = 1.3 if len(pr.hulls) > 1 else 1.0
    for hc, hsz in pr.hulls:
        C = T + gs * (R @ hc)                        # (sic) scale applied after rotation
        ls = gs * hsz * k
        h = 0.5 * (np.abs(R) @ ls)
        s = np.minimum(ls / 4, 1.0)
        smax = s.max()
        ref = np.linalg.norm(hsz) if MESH_PER_EXTENTS_SCALE else np.linalg.norm(pr.size)
        f = max(0.0, ref / CSG_FADE_RADIUS - 0.25)
        g = 1.0 + 1.7 * f * f
        inv = (g * g * 0.25) / np.maximum(h * h, 1e-30)
        i0, i1 = _range(C - h - lo, C + h - lo, n, 0.01)
        if np.any(i1 < i0):
            continue
        X, Y, Z = _centers(lo, n, i0, i1)
        q = inv[0] * (X - C[0]) ** 2 + inv[1] * (Y - C[1]) ** 2 + inv[2] * (Z - C[2]) ** 2
        v = np.clip(1.0 - _fast_sqrt(q), 0, smax) ** 3
        _add(acc, i0, i1, (v, v, v), op)


def _add(acc, i0, i1, vals, op):
    sl = (slice(i0[1], i1[1] + 1), slice(i0[2], i1[2] + 1), slice(i0[0], i1[0] + 1))
    for ch, v in zip(acc, vals):
        ch[sl] += np.trunc(np.asarray(v, np.float32) * np.float32(op)).astype(np.int32)


# ----------------------------------------------------------------------------- driver
def voxelize(prims, lo, hi, simd=True):
    """prims: iterable of Prim; lo/hi: world region in studs (multiples of 4).
    simd=True reproduces Studio's default (DebugVoxelizerDisableSIMD off), including the
    lane-0 bug of its SIMD fill for rotated small blocks.
    Returns occA, occB, occC uint8 (ny, nz, nx), y index 0 = bottom."""
    lo = np.asarray(lo, float); hi = np.asarray(hi, float)
    n = np.round((hi - lo) / VOXEL).astype(int)
    acc = [np.zeros((n[1], n[2], n[0]), np.int32) for _ in range(3)]
    for pr in prims:
        t = pr.transparency
        if not pr.cast_shadow or pr.character or t >= 1.0 or pr.kind == "skip":
            continue
        if pr.kind == "truss":
            t = t * 0.25 + 0.75
        op = _opacity255(t)
        if pr.kind in ("block", "truss"):
            _fill_block(acc, lo, n, pr, op, simd)
        elif pr.kind == "mesh":
            _fill_mesh(acc, lo, n, pr, op)
        else:
            _fill_shape(acc, lo, n, pr, op)
    return tuple(np.minimum(a, 255).astype(np.uint8) for a in acc)


# ----------------------------------------------------------------------------- self-test
def _report(name, occ, lo):
    A, B, C = occ
    idx = np.argwhere((A > 0) | (B > 0) | (C > 0))
    print(f"{name}: {len(idx)} voxels touched")
    seen = {}
    for iy, iz, ix in idx:
        key = (int(A[iy, iz, ix]), int(B[iy, iz, ix]), int(C[iy, iz, ix]))
        seen.setdefault(key, []).append((int(lo[0] + 4 * ix), int(lo[1] + 4 * iy), int(lo[2] + 4 * iz)))
    for key, cells in sorted(seen.items(), key=lambda kv: -len(kv[1])):
        ys = sorted({c[1] for c in cells})
        print(f"  A,B,C={key!s:16s} x{len(cells):4d}  voxel-min y in {ys}  e.g. min corner {cells[0]}")


if __name__ == "__main__":
    import os
    import sys
    lo, hi = (-64, -32, -64), (64, 64, 64)
    floor = block(np.hstack([np.eye(3), [[0], [-0.25], [0]]]), (40, 0.5, 40))
    sph = ball((0, 1.2, 0), 2.0)
    _report("floor 40x0.5x40 @ y[-0.5,0]", voxelize([floor], lo, hi), lo)
    _report("ball d=2 @ (0,1.2,0)", voxelize([sph], lo, hi), lo)
    occ = voxelize([floor, sph], lo, hi)
    _report("floor + ball", occ, lo)
    try:
        from . import skylight_model as sm
        sky = sm.propagate(*occ)
        g = sm.SkylightGrid(lo, sky)
        for p, nrm, lab in [((0, 0.2, 0), (0, -1, 0), "ball underside"), ((0, 2.2, 0), (0, 1, 0), "ball top"),
                            ((1, 1.2, 0), (1, 0, 0), "ball side"), ((10, 0, 10), (0, 1, 0), "floor top")]:
            print(f"  skylight {lab:15s} P={p} N={nrm}: {float(g.sample(np.array(p, float), np.array(nrm, float))):.3f}")
    except ImportError:
        pass
