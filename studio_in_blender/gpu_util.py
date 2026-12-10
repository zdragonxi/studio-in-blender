"""GPU helpers shared by the passes (Blender 4.3 `gpu` module)."""
from __future__ import annotations

import os
import re
import sys
import tempfile
from pathlib import Path

import gpu
import numpy as np

SHADER_DIR = Path(__file__).resolve().parent / "shaders"
_LIB = "common_lib.glsl"


def glsl(name: str) -> str:
    return (SHADER_DIR / name).read_text(encoding="utf-8")


def console_hint() -> str:
    """Where this platform shows Blender's console output."""
    if sys.platform == "win32":
        return "Details are in the system console (Window > Toggle System Console)."
    if sys.platform == "darwin":
        return "For details, start Blender from Terminal: /Applications/Blender.app/Contents/MacOS/Blender"
    return "For details, start Blender from a terminal."


class ShaderCompileError(RuntimeError):
    pass


def _flush_c_stdio():
    try:
        import ctypes
        if sys.platform == "win32":
            ctypes.CDLL("ucrtbase").fflush(None)
        else:
            ctypes.CDLL(None).fflush(None)
    except Exception:                                    # noqa: BLE001 - best effort only
        pass


def _compile_log(ci) -> str:
    """Blender prints a shader's compile log from C, not to Python. Compile the failing shader once more
    with the process's stdout / stderr pointed at a temporary file and read the log back. Best effort:
    returns "" if the platform keeps the output elsewhere."""
    try:
        sys.stdout.flush(); sys.stderr.flush(); _flush_c_stdio()
        with tempfile.TemporaryFile() as tmp:
            saved = os.dup(1), os.dup(2)
            try:
                os.dup2(tmp.fileno(), 1); os.dup2(tmp.fileno(), 2)
                try:
                    gpu.shader.create_from_info(ci)
                except Exception:                        # noqa: BLE001 - the failure is the point
                    pass
                _flush_c_stdio()
            finally:
                os.dup2(saved[0], 1); os.dup2(saved[1], 2)
                os.close(saved[0]); os.close(saved[1])
            tmp.seek(0)
            return tmp.read().decode("utf-8", "replace")
    except Exception:                                    # noqa: BLE001
        return ""


def compile_shader(ci, files) -> gpu.types.GPUShader:
    """create_from_info, but a failure names the shader files and, where it can be read, the first
    compiler error (Blender's own message only says "see console")."""
    try:
        return gpu.shader.create_from_info(ci)
    except Exception as e:
        log = _compile_log(ci)
        errors = [ln.strip(" |\t") for ln in log.splitlines() if re.search(r"\berror\s*:", ln, re.I)]
        if log:
            print(log, flush=True)
        msg = f"{' + '.join(files)} failed to compile ({gpu.platform.backend_type_get()})"
        if errors:
            msg += ": " + errors[0][-200:]
        raise ShaderCompileError(msg) from e


def uses_lib(src: str) -> bool:
    """Only shaders that call common_lib get it, so nothing in it can break the others."""
    if not _LIB_FUNCS:
        _LIB_FUNCS.extend(re.findall(r"^\w+\s+(\w+)\s*\(", glsl(_LIB), re.M))
    return any(re.search(rf"\b{f}\s*\(", src) for f in _LIB_FUNCS)


_LIB_FUNCS: list = []


def make_shader(vert: str, frag: str, *, vertex_in=(), varyings=(), push=(), samplers=(), ubos=(), typedef="",
                outputs=(("VEC4", "out_color"),), name="studio"):
    """vert/frag: file names in shaders/. ubos: (struct name, instance name). UBO instance names
    become macros in Blender's GLSL, so they must not be swizzle letters or other common words."""
    ci = gpu.types.GPUShaderCreateInfo()
    for i, (t, n) in enumerate(vertex_in):
        ci.vertex_in(i, t, n)
    if varyings:
        iface = gpu.types.GPUStageInterfaceInfo(f"{name}_iface")
        for t, n in varyings:
            iface.smooth(t, n)
        ci.vertex_out(iface)
    for pc in push:
        ci.push_constant(*pc)
    if typedef:
        ci.typedef_source(typedef)
    for slot, (struct, inst) in enumerate(ubos):
        ci.uniform_buf(slot, struct, inst)
    for slot, (t, n) in enumerate(samplers):
        ci.sampler(slot, t, n)
    for i, (t, n) in enumerate(outputs):
        ci.fragment_out(i, t, n)
    ci.vertex_source(glsl(vert))
    fs = glsl(frag)
    ci.fragment_source(glsl(_LIB) + "\n" + fs if uses_lib(fs) else fs)
    return compile_shader(ci, (vert, frag))


def texture_2d(arr: np.ndarray, fmt: str = "RGBA32F") -> gpu.types.GPUTexture:
    """(h, w, 4) float array, row 0 = first texel row (v = 0)."""
    h, w = arr.shape[:2]
    a = np.ascontiguousarray(arr, np.float32).ravel()
    return gpu.types.GPUTexture((w, h), format=fmt, data=gpu.types.Buffer("FLOAT", a.size, a))   # numpy: no list copy


def read(tex: gpu.types.GPUTexture) -> np.ndarray:
    a = np.array(tex.read().to_list(), np.float32).reshape(tex.height, tex.width, -1)
    if a.shape[-1] < 4:                                  # e.g. R11G11B10 reads back as 3 channels
        a = np.concatenate([a, np.ones(a.shape[:2] + (4 - a.shape[-1],), np.float32)], -1)
    return a


def batch(shader, attrs: dict, indices=None) -> gpu.types.GPUBatch:
    """Float vertex attributes by name. The vertex format is built explicitly: Blender 5.x cannot fill a
    shader.format_calc() format by attribute name, and an explicit format works on every version."""
    arrays = {k: np.ascontiguousarray(v, np.float32) for k, v in attrs.items()}
    fmt = gpu.types.GPUVertFormat()
    for k, a in arrays.items():
        fmt.attr_add(id=k, comp_type="F32", len=int(a.shape[1]) if a.ndim > 1 else 1, fetch_mode="FLOAT")
    n = len(next(iter(arrays.values())))
    vbo = gpu.types.GPUVertBuf(fmt, n)
    for k, a in arrays.items():
        vbo.attr_fill(k, a)
    if indices is None:
        return gpu.types.GPUBatch(type="TRIS", buf=vbo)
    ibo = gpu.types.GPUIndexBuf(type="TRIS", seq=np.asarray(indices, np.int32).reshape(-1, 3).tolist())
    return gpu.types.GPUBatch(type="TRIS", buf=vbo, elem=ibo)


_LAYER_SWAPPED: list = []     # [bool] once known: does this Blender read the slot dict's texture / layer swapped?


def layer_framebuffer(tex, layer: int) -> gpu.types.GPUFrameBuffer:
    """A framebuffer on one layer (cube face) of `tex`. Blender 4.4 reads the slot dict's "texture" and "layer"
    values swapped (4.3 and 5.x read them as documented), so try the documented form once and remember."""
    if not _LAYER_SWAPPED:
        try:
            fb = gpu.types.GPUFrameBuffer(color_slots={"texture": tex, "layer": layer})
            _LAYER_SWAPPED.append(False)
            return fb
        except (TypeError, ValueError):
            _LAYER_SWAPPED.append(True)
    if _LAYER_SWAPPED[0]:
        return gpu.types.GPUFrameBuffer(color_slots={"texture": layer, "layer": tex})
    return gpu.types.GPUFrameBuffer(color_slots={"texture": tex, "layer": layer})


_ATTR_LEN = {"pos": 3, "nor": 3, "tng": 4, "uv": 2}


def part_batch(part, names) -> gpu.types.GPUBatch:
    """A batch over a MeshPart's per-corner attributes `names`, each uploaded once and shared by every
    batch of the part (surface, depth pre-pass, shadow casters), cached in part.cache."""
    key = "batch:" + ",".join(names)
    b = part.cache.get(key)
    if b is not None:
        return b
    vbos = []
    for n in names:
        vbo = part.cache.get("vbo:" + n)
        if vbo is None:
            fmt = gpu.types.GPUVertFormat()
            fmt.attr_add(id=n, comp_type="F32", len=_ATTR_LEN[n], fetch_mode="FLOAT")
            data = np.ascontiguousarray(part.attrs[n], np.float32)
            vbo = gpu.types.GPUVertBuf(fmt, len(data))
            vbo.attr_fill(n, data)
            part.cache["vbo:" + n] = vbo
        vbos.append(vbo)
    b = gpu.types.GPUBatch(type="TRIS", buf=vbos[0])
    for vbo in vbos[1:]:
        b.vertbuf_add(vbo)
    part.cache[key] = b
    return b


FULLSCREEN = np.array([[-1, -1], [1, -1], [1, 1], [-1, -1], [1, 1], [-1, 1]], np.float32)


class Draw:
    """Binds UBOs and samplers and keeps every GPU object alive until the draw has been issued.
    (A GPUUniformBuf freed before the draw is read as zeros, silently.)"""

    def __init__(self, shader):
        self.shader = shader
        self._keep = []

    def ubo(self, inst: str, data: np.ndarray):
        buf = gpu.types.GPUUniformBuf(np.ascontiguousarray(data, np.float32).tobytes())
        self._keep.append(buf)
        self.shader.uniform_block(inst, buf)
        return self

    def sampler(self, name: str, tex):
        self._keep.append(tex)
        self.shader.uniform_sampler(name, tex)
        return self

    def run(self, b: gpu.types.GPUBatch):
        self._keep.append(b)
        b.draw(self.shader)
        return self


def offscreen_draw(size, fn, target=None, clear=(0.0, 0.0, 0.0, 0.0), fmt="RGBA32F"):
    """Run fn() with a framebuffer of `size` (w, h) bound; returns the colour texture."""
    w, h = size
    tgt = target or gpu.types.GPUTexture((w, h), format=fmt)
    fb = gpu.types.GPUFrameBuffer(color_slots=tgt)
    vp = gpu.state.viewport_get()
    with fb.bind():
        if clear is not None:
            fb.clear(color=clear)
        gpu.state.viewport_set(0, 0, w, h)
        gpu.state.depth_test_set("NONE")
        fn()
        gpu.state.blend_set("NONE")
    gpu.state.viewport_set(*vp)
    return tgt
