"""Voxel skylight: how much open sky each point sees, on Studio's 4-stud world grid.

SurfaceAppearance objects (MeshParts) are voxelized the way Studio voxelizes MeshParts and the
light is propagated top-down (studio_voxelizer + skylight_model). Classic SpecialMesh accessories
are not voxelized, as in Studio. Shading samples the grid at P + 6 N (texel centres at 4 i + 2,
trilinear, clamped) and uses 1 outside it.
"""
from __future__ import annotations

import hashlib

import gpu
import numpy as np

from . import assets

from .surface import TO_RBX  # noqa: E402  (Blender -> Roblox axes)


def roblox_tris(item) -> np.ndarray:
    """(n, 3, 3) world triangles of a SceneItem in Roblox space."""
    M = np.array(item.matrix, np.float64)
    p = item.part.attrs["pos"].astype(np.float64)
    w = p @ M[:3, :3].T + M[:3, 3]
    return (w @ TO_RBX.T).reshape(-1, 3, 3)


def grid_region(tris, pad_xz=2, pad_top=3, pad_bottom=1):
    """World-aligned 4-stud grid around the triangles: 2 voxels of margin around, 3 of open sky above."""
    voxel = 4.0
    lo = tris.reshape(-1, 3).min(0); hi = tris.reshape(-1, 3).max(0)
    glo = np.floor(lo / voxel) * voxel - np.array([pad_xz, pad_bottom, pad_xz]) * voxel
    ghi = np.ceil(hi / voxel) * voxel + np.array([pad_xz, pad_top, pad_xz]) * voxel
    return glo, ghi


def tri_components(tv: np.ndarray) -> np.ndarray:
    """Connected components of triangles that share vertices: (n, 3) vertex labels -> (n,) component ids.
    Vectorised union-find (hook every edge to the smaller root, then pointer jumping)."""
    parent = np.arange(int(tv.max()) + 1)
    e0 = np.concatenate([tv[:, 0], tv[:, 1]])
    e1 = np.concatenate([tv[:, 1], tv[:, 2]])
    while True:
        pa, pb = parent[e0], parent[e1]
        m = pa != pb
        if not m.any():
            break
        lo, hi = np.minimum(pa[m], pb[m]), np.maximum(pa[m], pb[m])
        parent[hi] = lo                                   # any of the writes wins: every one points down
        while True:
            pp = parent[parent]
            if np.array_equal(pp, parent):
                break
            parent = pp
    return parent[tv[:, 0]]


def _vertex_labels(pos: np.ndarray) -> np.ndarray:
    """Per-corner labels that are equal for coincident corners (positions rounded to 1e-5)."""
    q = np.round(pos.astype(np.float64) * 1e5).astype(np.int64)
    h = q[:, 0] * np.int64(73856093) ^ q[:, 1] * np.int64(19349663) ^ q[:, 2] * np.int64(83492791)
    _, lab = np.unique(h, return_inverse=True)
    return lab.reshape(-1, 3)


class _Components:
    """Per object: triangle -> component, sorted once, so a bake only re-reduces the world boxes."""

    def __init__(self, local_pos: np.ndarray):
        comp = tri_components(_vertex_labels(local_pos))
        self.order = np.argsort(comp, kind="stable")
        sc = comp[self.order]
        self.starts = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])

    def boxes(self, tris: np.ndarray):
        t = tris[self.order]
        return np.minimum.reduceat(t.min(1), self.starts), np.maximum.reduceat(t.max(1), self.starts)


_COMPONENTS: dict = {}       # tuple of MeshPart uids of one object -> _Components (kept for current objects)


def snapshot(items) -> list:
    """What a bake needs, taken on the main thread: per object [(part uid, local pos, matrix)]."""
    objs = {}
    for it in items:
        if it.material.surface_mode != 0:                 # SpecialMesh / TextureId: not voxelized
            continue
        e = objs.setdefault(it.key or id(it), [])
        e.append((it.part.uid, it.part.attrs["pos"], np.array(it.matrix, np.float64)))
    return list(objs.values())


def bake(items_or_snapshot):
    """-> (sky (nz, ny, nx) float32 in 0..1, origin (3,), dims (nx, ny, nz)) or None without occluders.
    Same hulls as studio_voxelizer's 'components' decomposition of each object's world triangles."""
    snap = snapshot(items_or_snapshot) if items_or_snapshot and hasattr(items_or_snapshot[0], "part") \
        else (items_or_snapshot or [])
    if not snap:
        return None
    sv = assets.mod("studio_voxelizer")
    propagate = assets.mod("skylight_model").propagate
    world, keep = [], {}
    for parts in snap:
        key = tuple(pid for pid, _, _ in parts)
        ntri = sum(len(pos) for _, pos, _ in parts) // 3
        comp = _COMPONENTS.get(key)
        if comp is None or len(comp.order) != ntri:      # keys are session-unique part uids; size check as a guard
            comp = _Components(np.concatenate([pos for _, pos, _ in parts]))
        keep[key] = comp
        tris = []
        for _, pos, M in parts:
            w = pos.astype(np.float64) @ M[:3, :3].T + M[:3, 3]
            tris.append((w @ TO_RBX.T).reshape(-1, 3, 3))
        world.append((np.concatenate(tris), comp))
    _COMPONENTS.clear(); _COMPONENTS.update(keep)
    lo, hi = grid_region(np.concatenate([t for t, _ in world]))
    prims = []
    for t, comp in world:
        v = t.reshape(-1, 3)
        vmin, vmax = v.min(0), v.max(0)
        c, size = (vmin + vmax) / 2, np.maximum(vmax - vmin, 1e-3)
        ext = np.where(vmax - vmin > 1e-9, vmax - vmin, 1.0)
        scale = size / ext                                   # studio_voxelizer.meshpart's fit of the mesh box
        blo, bhi = comp.boxes(t)
        hulls = [(((a + b) / 2 - c) * scale, (b - a) * scale) for a, b in zip(blo, bhi)]
        prims.append(sv.meshpart(np.c_[np.eye(3), c], size, hulls=hulls))
    occA, occB, occC = sv.voxelize(prims, lo, hi)
    sky = np.clip(propagate(occA, occB, occC).astype(np.float32) / 252.0, 0.0, 1.0)   # (ny, nz, nx)
    ny, nz, nx = sky.shape
    return np.ascontiguousarray(sky.transpose(1, 0, 2)), lo, (nx, ny, nz)


def geometry_key(items) -> str:
    """Changes with any voxelized object's mesh (a re-extracted mesh is a new MeshPart) or transform."""
    h = hashlib.sha1()
    for it in items:
        if it.material.surface_mode == 0:
            h.update(np.asarray(it.matrix, np.float32).tobytes())
            h.update(str(it.key).encode())
            h.update(np.int64(it.part.uid).tobytes())
            h.update(np.float32(it.part.tris).tobytes())
    return h.hexdigest()


class SkylightGrid:
    def __init__(self):
        self.key = None
        self.texture = None
        self.origin = None
        self.dims = None
        self._thread = None
        self._result = None
        self._running_key = None
        self.failed_key = None                            # geometry whose bake failed: not retried until it changes
        self._reported = set()

    def _failed(self, key, e, tb=""):
        """A failed bake never breaks a frame: keep the last good grid, say so once, wait for new geometry."""
        self.failed_key = key
        msg = f"Roblox Studio: voxel skylight bake failed, keeping the last one: {type(e).__name__}: {e}"
        if msg not in self._reported:
            self._reported.add(msg)
            print(msg, flush=True)
            if tb:
                print(tb, flush=True)

    def _upload(self, key, res):
        self.key = key
        if res is None:
            self.texture = None
            return
        sky, lo, dims = res
        data = np.repeat(sky.reshape(-1, 1), 4, 1).astype(np.float32).ravel()
        self.texture = gpu.types.GPUTexture(dims, format="RGBA16F", data=gpu.types.Buffer("FLOAT", data.size, data))
        self.origin, self.dims = lo, dims

    def update(self, items, key=None) -> bool:
        """Bake now (blocking) if the geometry changed."""
        key = key or geometry_key(items)
        if key in (self.key, self.failed_key):
            return False
        try:
            res = bake(items)
        except Exception as e:                            # noqa: BLE001
            import traceback
            self._failed(key, e, traceback.format_exc())
            return False
        self._upload(key, res)
        self.failed_key = None
        return True

    # --- background baking for the viewport ---------------------------------------------------------
    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, items, key):
        """Bake in a background thread (numpy work; no bpy / gpu calls off the main thread)."""
        import threading
        if key in (self.key, self._running_key, self.failed_key) or self.busy:
            return
        snap = snapshot(items)
        self._running_key = key

        def run():
            try:
                self._result = (key, bake(snap))
            except Exception as e:                        # reported by poll() on the main thread
                import traceback
                self._result = (key, (e, traceback.format_exc()))
        self._thread = threading.Thread(target=run, name="studio_skylight_bake", daemon=True)
        self._thread.start()

    def poll(self) -> bool:
        """Main thread: upload a finished background bake. True if the texture changed."""
        if self._result is None or self.busy:
            return False
        key, res = self._result
        self._result, self._running_key, self._thread = None, None, None
        if isinstance(res, tuple) and len(res) == 2 and isinstance(res[0], Exception):
            self._failed(key, *res)
            return False
        self._upload(key, res)
        self.failed_key = None
        return True

    def frame_extra(self) -> dict:
        if self.texture is None:
            return {}
        return {"gridOrigin": (*self.origin, 1.0), "gridDims": (*self.dims, 0.0)}
