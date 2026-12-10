"""8-bit image read / PNG write for the bakes, without a hard Pillow dependency.

Backends, first that imports wins:
  * Pillow (development checkout, system Python)
  * Qt QImage (inside Substance 3D Painter, which ships PySide6)
  * OpenImageIO (inside Blender, which ships it)

read(path, "RGB" | "RGBA") returns a uint8 array (H, W, C) with row 0 at the top, like
numpy.asarray(PIL.Image.open(path).convert(mode)): greyscale and palette images are expanded,
"RGB" drops an alpha channel, "RGBA" adds an opaque one.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def _backend() -> str:
    for name in ("PIL", "PySide6.QtGui", "OpenImageIO"):
        try:
            __import__(name)
            return name
        except ImportError:
            continue
    raise ImportError("No image library: install Pillow, or run inside Substance 3D Painter (Qt) or Blender "
                      "(OpenImageIO).")


def read(path, mode: str = "RGB") -> np.ndarray:
    if mode not in ("RGB", "RGBA"):
        raise ValueError(mode)
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    b = _backend()
    if b == "PIL":
        from PIL import Image
        with Image.open(path) as im:
            return np.array(im.convert(mode), np.uint8)
    if b == "PySide6.QtGui":
        from PySide6.QtGui import QImage
        im = QImage(str(path))
        if im.isNull():
            raise OSError(f"Qt could not read {path}")
        fmt, c = (QImage.Format.Format_RGB888, 3) if mode == "RGB" else (QImage.Format.Format_RGBA8888, 4)
        im = im.convertToFormat(fmt)
        w, h, stride = im.width(), im.height(), im.bytesPerLine()
        buf = np.frombuffer(im.constBits(), np.uint8, count=stride * h)
        return buf.reshape(h, stride)[:, :w * c].reshape(h, w, c).copy()
    import OpenImageIO as oiio
    inp = oiio.ImageInput.open(str(path))
    if inp is None:
        raise OSError(f"OpenImageIO could not read {path}: {oiio.geterror()}")
    try:
        px = np.asarray(inp.read_image(0, 0, 0, inp.spec().nchannels, "uint8"), np.uint8)
    finally:
        inp.close()
    if px.ndim == 2:
        px = px[:, :, None]
    if px.shape[2] in (1, 2):              # grey (+ alpha)
        rgb = np.repeat(px[:, :, :1], 3, axis=2)
        a = px[:, :, 1:2] if px.shape[2] == 2 else None
    else:
        rgb, a = px[:, :, :3], (px[:, :, 3:4] if px.shape[2] > 3 else None)
    if mode == "RGB":
        return np.ascontiguousarray(rgb)
    if a is None:
        a = np.full(rgb.shape[:2] + (1,), 255, np.uint8)
    return np.ascontiguousarray(np.concatenate([rgb, a], axis=2))


def write_png(path, rgb: np.ndarray) -> None:
    """Writes a uint8 (H, W, 3) array as an 8-bit RGB PNG."""
    rgb = np.ascontiguousarray(rgb, np.uint8)
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected (H, W, 3) uint8, got {rgb.shape}")
    h, w = rgb.shape[:2]
    b = _backend()
    if b == "PIL":
        from PIL import Image
        Image.fromarray(rgb, "RGB").save(path)
        return
    if b == "PySide6.QtGui":
        from PySide6.QtGui import QImage
        data = rgb.tobytes()
        if not QImage(data, w, h, w * 3, QImage.Format.Format_RGB888).save(str(path), "PNG"):
            raise OSError(f"Qt could not write {path}")
        return
    import OpenImageIO as oiio
    out = oiio.ImageOutput.create(str(path))
    if out is None or not out.open(str(path), oiio.ImageSpec(w, h, 3, "uint8")):
        raise OSError(f"OpenImageIO could not write {path}: {oiio.geterror()}")
    try:
        out.write_image(rgb)
    finally:
        out.close()
