"""Scene gathering: evaluated Blender meshes -> SceneItems (cached per object), plus the optional
Baseplate of the default place (a 2048 x 16 x 2048 Plastic Part whose top is at height 0)."""
from __future__ import annotations

import numpy as np

from . import surface

BASEPLATE_SIZE = (2048.0, 16.0, 2048.0)            # studs (Roblox x, y, z)


def _srgb_to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


GRID_STUDS = 8.0          # the grid Texture tiles every 8 studs (StudsPerTileU / V)
GRID_TRANSPARENCY = 0.8   # Texture.Transparency; Color3 is black


def grid_pixels(n: int = 512) -> np.ndarray:
    """(n, n, 4) float RGBA of one 8 x 8-stud grid tile, drawn procedurally: white, alpha 1 on lines
    0.06 studs wide every stud and 0.18 studs wide every 4 studs, and inside the cells a two-tone
    checker of 4-stud blocks (alpha 0.576 / 0). Edges are box-filtered (4 x 4 samples per texel)."""
    k = 4
    t = (np.arange(n * k) + 0.5) / (n * k) * GRID_STUDS             # stud coordinate of each sample
    def line(x):                                                     # 1 on a grid line
        d1 = np.abs(x - np.round(x))                                 # distance to the nearest stud line
        d4 = np.abs(x - 4.0 * np.round(x / 4.0))                     # ... and to the nearest 4-stud line
        return (d1 < 0.03) | (d4 < 0.09)
    lx, ly = line(t)[None, :], line(t)[:, None]
    block = ((np.floor(t / 4.0)[None, :] + np.floor(t / 4.0)[:, None]) % 2 == 0)
    a = np.where(lx | ly, 1.0, np.where(block, 0.576, 0.0))
    a = a.reshape(n, k, n, k).mean(axis=(1, 3))
    return np.dstack([np.ones((n, n, 3)), a]).astype(np.float32)


GRID_IMAGE = "Roblox Baseplate Grid"


def grid_image(create: bool = True, name: str = GRID_IMAGE):
    """The grid tile as a Blender image (so it gets mipmaps and anisotropic filtering), alpha
    already multiplied by (1 - Transparency). create=False only looks it up: Blender forbids making
    data-blocks while drawing, so the engine asks for it from a timer instead."""
    import bpy
    img = bpy.data.images.get(name)
    if img is None and create:
        n = 512
        px = grid_pixels(n)
        px[..., 3] *= 1.0 - GRID_TRANSPARENCY
        img = bpy.data.images.new(name, n, n, alpha=True, float_buffer=False)
        img.pixels.foreach_set(px.ravel())
        img.alpha_mode = "STRAIGHT"
        img.use_fake_user = False
        img.pack()
    return img


def baseplate_items(color255=(91, 91, 91), grid: bool = True) -> list:
    """The Baseplate Part, plus (grid=True) its Texture: a black 8-stud grid at Transparency 0.8 on
    the top face, drawn as an alpha-blended decal over the same face."""
    items = [baseplate_item(color255)]
    img = grid_image(create=False) if grid else None
    if img is not None:
        sx, _, sz = BASEPLATE_SIZE
        hx, hy = sx / 2, sz / 2
        q = [(-hx, -hy, 0), (hx, -hy, 0), (hx, hy, 0), (-hx, hy, 0)]
        pos = np.array([q[i] for i in (0, 1, 2, 0, 2, 3)], np.float32)
        uv = np.stack([-pos[:, 0], pos[:, 1]], 1) / GRID_STUDS      # Roblox x, z in tiles
        nor = np.tile(np.array([0, 0, 1], np.float32), (6, 1))
        tan = np.tile(np.array([1, 0, 0, 1], np.float32), (6, 1))
        part = surface.MeshPart(0, {"pos": pos, "nor": nor, "tng": tan, "uv": uv.astype(np.float32)}, 2)
        mi = surface.MaterialInputs(base_image=img, alpha_from_base=True, alpha_mode=1, surface_mode=1,
                                    surface_color=(0.0, 0.0, 0.0), part_color=tuple(np.asarray(color255) / 255.0),
                                    plastic_roughness=0.6)
        items.append(surface.SceneItem(part, np.eye(4), mi, key=("baseplate_grid",), cast_shadow=False))
    return items


def baseplate_item(color255=(91, 91, 91)) -> surface.SceneItem:
    """The Baseplate Part alone (Blender space: top face at z = 0), without its grid Texture."""
    sx, sy, sz = BASEPLATE_SIZE
    hx, hy, hz = sx / 2, sz / 2, sy                 # Blender x, y (= -Roblox z), z (= Roblox y)
    faces = [((0, 0, 1), [(-hx, -hy, 0), (hx, -hy, 0), (hx, hy, 0), (-hx, hy, 0)]),
             ((0, 0, -1), [(-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz), (-hx, -hy, -hz)]),
             ((1, 0, 0), [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, 0), (hx, -hy, 0)]),
             ((-1, 0, 0), [(-hx, hy, -hz), (-hx, -hy, -hz), (-hx, -hy, 0), (-hx, hy, 0)]),
             ((0, 1, 0), [(hx, hy, -hz), (-hx, hy, -hz), (-hx, hy, 0), (hx, hy, 0)]),
             ((0, -1, 0), [(-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, 0), (-hx, -hy, 0)])]
    pos, nor = [], []
    for n, q in faces:
        for i in (0, 1, 2, 0, 2, 3):
            pos.append(q[i]); nor.append(n)
    pos = np.array(pos, np.float32); nor = np.array(nor, np.float32)
    tan = np.tile(np.array([1, 0, 0, 1], np.float32), (len(pos), 1))
    uv = np.zeros((len(pos), 2), np.float32)
    part = surface.MeshPart(0, {"pos": pos, "nor": nor, "tng": tan, "uv": uv}, len(pos) // 3)
    c = np.asarray(color255, float) / 255.0
    mi = surface.MaterialInputs(base_color=(*_srgb_to_linear(c), 1.0), surface_mode=1, part_color=tuple(c),
                                plastic_roughness=0.6)
    return surface.SceneItem(part, np.eye(4), mi, key=("baseplate", tuple(color255)))
