"""Surfaces: Blender meshes and materials -> the Roblox surface shader.

Meshes are read from the evaluated depsgraph (modifiers applied), split by material slot, with
corner normals, MikkTSpace tangents and the active UV map. Materials are read, never changed:
the Principled BSDF's Base Color / Alpha / Roughness / Metallic / Normal (through a Normal Map node)
/ Emission Color inputs give image textures or constants; Roblox-only settings (object type,
AlphaMode, colours, emissive) come from the material's Roblox settings when present.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import gpu
import numpy as np

from . import gpu_util as gu

FRAME_STRUCT = """
struct SurfaceFrame {
  mat4 viewProj;
  vec4 cameraPos;
  vec4 sunDir;
  vec4 lamp0;
  vec4 lamp1;
  vec4 ambient;
  vec4 outdoorAmbient;
  vec4 cube[12];
  vec4 gradTop;
  vec4 gradBottom;
  vec4 exposure;
  vec4 fade;
  vec4 features;
  vec4 fogParams;
  vec4 fogColor;
  vec4 shadowParams;
  vec4 cascade[4];
  vec4 cascadeAxes[3];
  vec4 cascadeMap[4];
  vec4 gridOrigin;
  vec4 gridDims;
  vec4 aoParams;
};
struct SurfaceObject {
  mat4 model;
  mat4 normalMatrix;
};
struct SurfaceMaterial {
  vec4 baseColor;
  vec4 params;
  vec4 mode;
  vec4 hasMaps;
  vec4 hasMaps2;
  vec4 surfaceColor;
  vec4 partColor;
  vec4 emissive;
};
"""
FRAME_VEC4 = 44
F = {  # vec4 offsets into SurfaceFrame
    "viewProj": 0, "cameraPos": 4, "sunDir": 5, "lamp0": 6, "lamp1": 7, "ambient": 8, "outdoorAmbient": 9,
    "cube": 10, "gradTop": 22, "gradBottom": 23, "exposure": 24, "fade": 25, "features": 26, "fogParams": 27,
    "fogColor": 28, "shadowParams": 29, "cascade": 30, "cascadeAxes": 34, "cascadeMap": 37, "gridOrigin": 41,
    "gridDims": 42, "aoParams": 43,
}
assert FRAME_VEC4 == F["aoParams"] + 1
ENV_SAMPLERS = [f"envOut{k}" for k in range(6)] + [f"envIn{k}" for k in range(6)]
MAP_SAMPLERS = ["baseTex", "roughTex", "metalTex", "normalTex", "emissiveTex"]
FEATURE_SAMPLERS = [("FLOAT_2D", "evsmTex"), ("FLOAT_3D", "skyGridTex"), ("FLOAT_2D", "aoTex")]
_SH: dict = {}
# Blender (x, y, z) -> Roblox (-x, z, y): a model facing Blender's front (-Y) faces Roblox's front (-Z),
# so Blender's Front view (numpad 1: looking along +Y, +X right, +Z up) is Studio's view-cube Front
# (looking along +Z, -X right, +Y up) with the same sun, light and shadows. 1 Blender unit = 1 stud.
TO_RBX = np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]], np.float64)


def shader():
    if "surface" not in _SH:
        ci = gpu.types.GPUShaderCreateInfo()
        for i, (t, n) in enumerate((("VEC3", "pos"), ("VEC3", "nor"), ("VEC4", "tng"), ("VEC2", "uv"))):
            ci.vertex_in(i, t, n)
        iface = gpu.types.GPUStageInterfaceInfo("surface_iface")
        for t, n in (("VEC3", "v_pos"), ("VEC3", "v_nor"), ("VEC4", "v_tan"), ("VEC2", "v_uv")):
            iface.smooth(t, n)
        ci.vertex_out(iface)
        ci.typedef_source(FRAME_STRUCT)
        ci.uniform_buf(0, "SurfaceFrame", "frame")
        ci.uniform_buf(1, "SurfaceObject", "obj")
        ci.uniform_buf(2, "SurfaceMaterial", "mat")
        slot = 0
        for n in MAP_SAMPLERS:
            ci.sampler(slot, "FLOAT_2D", n); slot += 1
        for n in ENV_SAMPLERS:
            ci.sampler(slot, "FLOAT_CUBE", n); slot += 1
        ci.sampler(slot, "FLOAT_2D", "brdfLut"); slot += 1
        for t, n in FEATURE_SAMPLERS:
            ci.sampler(slot, t, n); slot += 1
        ci.fragment_out(0, "VEC4", "out_color")
        ci.vertex_source(gu.glsl("surface_vert.glsl"))
        ci.fragment_source(gu.glsl("common_lib.glsl") + gu.glsl("surface_env_lib.glsl") + gu.glsl("surface_features_lib.glsl") + gu.glsl("surface_frag.glsl"))
        _SH["surface"] = gu.compile_shader(ci, ("surface_vert.glsl", "surface_frag.glsl"))
    return _SH["surface"]


# ---------------------------------------------------------------------------------------------
# Meshes
# ---------------------------------------------------------------------------------------------
_PART_UIDS = itertools.count(1)


@dataclass
class MeshPart:
    material_index: int
    attrs: dict                       # pos, nor, tng, uv (per corner)
    tris: int
    cache: dict = field(default_factory=dict)      # GPU batches per shader, shared by instances
    uid: int = field(default_factory=lambda: next(_PART_UIDS))   # unique for the session (id() is reused)


def _read_tangents(me) -> tuple:
    nl = len(me.loops)
    t = np.empty(nl * 3, np.float32); me.loops.foreach_get("tangent", t)
    sgn = np.empty(nl, np.float32); me.loops.foreach_get("bitangent_sign", sgn)
    return t.reshape(-1, 3), sgn


def _mikk_tangents(me, uvmap: str, corner_normals: np.ndarray):
    """MikkTSpace tangents per corner of `me`: (tangent (n, 3), sign (n,)), or None if they can't be made.
    Blender computes them only for tris and quads. With n-gons, the n-gons of `me` are triangulated in place
    (`me` is the temporary to_mesh() copy, read in full before this is called), its corner normals are set back
    to the original ones (custom normals, sharp edges, Smooth by Angle), and the tangents are mapped back to
    the original corners. No data-block is created (this runs inside viewport engine callbacks), the user's
    mesh is never touched, and no failure leaves this function."""
    try:
        me.calc_tangents(uvmap=uvmap)                    # tris / quads: exactly as before
        return _read_tangents(me)
    except Exception:                                    # noqa: BLE001
        pass
    bm = None
    try:
        nl = len(me.loops)
        sides = np.empty(len(me.polygons), np.int32)
        me.polygons.foreach_get("loop_total", sides)
        if not (sides > 4).any():
            return None                                  # failed for another reason (e.g. degenerate UVs)
        import bmesh
        bm = bmesh.new()
        bm.from_mesh(me)
        src = bm.loops.layers.int.new("_studio_src_corner")
        i = 0
        for f in bm.faces:                               # same face and corner order as `me`
            for lp in f.loops:
                lp[src] = i
                i += 1
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4],
                              quad_method="BEAUTY", ngon_method="BEAUTY")
        bm.to_mesh(me)                                   # the temporary copy only
        bm.free()
        bm = None
        idx = np.empty(len(me.loops), np.int32)
        me.attributes["_studio_src_corner"].data.foreach_get("value", idx)
        me.normals_split_custom_set(corner_normals[idx].tolist())
        me.calc_tangents(uvmap=uvmap)
        t, sgn = _read_tangents(me)
        tan = np.zeros((nl, 3), np.float32); w = np.ones(nl, np.float32)
        tan[idx], w[idx] = t, sgn                        # a split corner gets one of its triangles' values
        return tan, w
    except Exception:                                    # noqa: BLE001 - any failure: no tangents
        return None
    finally:
        if bm is not None:
            bm.free()


def extract_mesh(me, tangents: bool = True) -> list[MeshPart]:
    """Per-corner arrays grouped by material slot. `me` must be a to_mesh() copy: it allows calc_tangents and,
    when it has n-gons and tangents are wanted, its n-gons are triangulated in place (read it before, not after).
    tangents=False skips MikkTSpace (only normal maps read them); the tangent is then (1, 0, 0, 1).
    If tangents can't be made (no UVs, degenerate UVs), w = 0 and the surface ignores its normal map."""
    me.calc_loop_triangles()
    lt = me.loop_triangles
    n = len(lt)
    if n == 0:
        return []
    nl = len(me.loops)
    tl = np.empty(n * 3, np.int32); lt.foreach_get("loops", tl)
    cv = me.attributes.get(".corner_vert")
    lv = np.empty(nl, np.int32)
    if cv is not None and cv.domain == "CORNER":
        cv.data.foreach_get("value", lv)
    else:
        me.loops.foreach_get("vertex_index", lv)
    tv = lv[tl]
    ma = me.attributes.get("material_index")
    if ma is None or len(me.polygons) == 0:
        mi = np.zeros(n, np.int32)
    else:
        pm = np.empty(len(me.polygons), np.int32); ma.data.foreach_get("value", pm)
        tp = np.empty(n, np.int32); me.loop_triangle_polygons.foreach_get("value", tp)
        mi = pm[tp]
    P = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get("co", P)
    cn = me.corner_normals
    N = np.empty(len(cn) * 3, np.float32); cn.foreach_get("vector", N)
    uv = np.zeros((nl, 2), np.float32)
    tan = np.zeros((nl, 4), np.float32); tan[:, 0] = 1.0; tan[:, 3] = 1.0
    failed = tangents and me.uv_layers.active is None
    layer = me.uv_layers.active
    if layer is not None:
        at = me.attributes.get(layer.name)
        if at is not None and at.domain == "CORNER" and at.data_type == "FLOAT2":
            at.data.foreach_get("vector", uv.ravel())
        else:
            layer.data.foreach_get("uv", uv.ravel())
        if tangents:
            got = _mikk_tangents(me, layer.name, N.reshape(-1, 3))
            if got is not None:
                tan[:, :3], tan[:, 3] = got
            else:                              # no usable tangents: w = 0 tells the shader to skip the map
                failed = True
    if failed:
        tan[:, 3] = 0.0
    P3, N3 = P.reshape(-1, 3), N.reshape(-1, 3)
    out = []
    mats = np.unique(mi)
    for m in mats:
        if len(mats) == 1:
            v, c = tv, tl
        else:
            sel = np.repeat(mi == m, 3)
            v, c = tv[sel], tl[sel]
        part = MeshPart(int(m), {"pos": P3[v], "nor": N3[c], "tng": tan[c], "uv": uv[c]}, int(len(v) // 3))
        part.cache["tangents"] = tangents
        if failed:
            part.cache["tangents_failed"] = True
        out.append(part)
    return out


class SceneItem:
    """One drawable: a mesh part with its world matrix and material inputs."""

    def __init__(self, part: MeshPart, matrix, material, key=(), cast_shadow: bool = True):
        self.part, self.matrix, self.material, self.key = part, matrix, material, key
        self.cast_shadow = cast_shadow                   # Roblox CastShadow
        self.object_ubo = object_ubo(matrix)

    def _get(name):
        return property(lambda self: self.part.cache.get(name),
                        lambda self, v: self.part.cache.__setitem__(name, v))
    batch = _get("surface")
    caster_batch = _get("caster")
    pre_batch = _get("pre")
    del _get


def object_ubo(matrix_world) -> np.ndarray:
    M = np.array(matrix_world, np.float64)
    Nm = np.eye(4)
    Nm[:3, :3] = np.linalg.inv(M[:3, :3]).T
    return np.concatenate([M.T, Nm.T]).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------------------------
@dataclass
class MaterialInputs:
    base_image: object = None
    base_color: tuple = (0.8, 0.8, 0.8, 1.0)        # linear
    alpha_from_base: bool = False
    rough_image: object = None
    roughness: float = 0.5
    metal_image: object = None
    metallic: float = 0.0
    normal_image: object = None
    emissive_image: object = None
    # Roblox settings
    surface_mode: int = 0          # 0 SurfaceAppearance (MeshPart), 1 Part / SpecialMesh TextureId
    alpha_mode: int = 0            # 0 Overlay, 1 Transparency, 2 TintMask, 3 cut-out, 4 Opaque
    surface_color: tuple = (1.0, 1.0, 1.0)          # SurfaceAppearance.Color (0..1)
    part_color: tuple = (163 / 255, 162 / 255, 165 / 255)
    emissive_tint: tuple = (1.0, 1.0, 1.0)
    emissive_strength: float = 1.0
    plastic_roughness: float = 0.6
    double_sided: bool = False
    extra: dict = field(default_factory=dict)


ALPHA_MODES = {"OVERLAY": 0, "TRANSPARENCY": 1, "TINTMASK": 2, "ALPHATEST": 3, "OPAQUE": 4}


def _image_into(socket):
    """Image feeding a socket (directly or through reroutes): (image, output name) or (None, None)."""
    while socket is not None and socket.is_linked:
        node = socket.links[0].from_node
        out = socket.links[0].from_socket.name
        if node.type == "TEX_IMAGE":
            return node.image, out
        if node.type == "REROUTE":
            socket = node.inputs[0]
            continue
        return None, None
    return None, None


def read_material(mat) -> MaterialInputs:
    mi = MaterialInputs()
    if mat is None:
        return mi
    rs = getattr(mat, "roblox", None)
    if rs is not None:
        mi.surface_mode = int(rs.surface_mode == "TEXTUREID")
        mi.alpha_mode = ALPHA_MODES[rs.alpha_mode]
        mi.surface_color = tuple(rs.surface_color)
        mi.part_color = tuple(rs.part_color)
        mi.emissive_tint = tuple(rs.emissive_tint)
        mi.emissive_strength = float(rs.emissive_strength)
        mi.plastic_roughness = float(rs.plastic_roughness)
        mi.double_sided = bool(rs.double_sided)
    if not mat.use_nodes or mat.node_tree is None:
        mi.base_color = tuple(mat.diffuse_color)
        mi.roughness, mi.metallic = float(mat.roughness), float(mat.metallic)
        return mi
    nodes = mat.node_tree.nodes
    p = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if p is None:
        return mi
    img, out = _image_into(p.inputs["Base Color"])
    if img is not None:
        mi.base_image = img
    else:
        mi.base_color = tuple(p.inputs["Base Color"].default_value)
    aimg, aout = _image_into(p.inputs["Alpha"])
    if aimg is not None and aimg == mi.base_image and aout == "Alpha":
        mi.alpha_from_base = True
    else:
        mi.base_color = mi.base_color[:3] + (float(p.inputs["Alpha"].default_value),)
    mi.rough_image, _ = _image_into(p.inputs["Roughness"])
    mi.roughness = float(p.inputs["Roughness"].default_value)
    mi.metal_image, _ = _image_into(p.inputs["Metallic"])
    mi.metallic = float(p.inputs["Metallic"].default_value)
    ns = p.inputs["Normal"]
    if ns.is_linked and ns.links[0].from_node.type == "NORMAL_MAP":
        mi.normal_image, _ = _image_into(ns.links[0].from_node.inputs["Color"])
    eimg, _ = _image_into(p.inputs["Emission Color"])
    if eimg is not None:
        mi.emissive_image = eimg
        if rs is None:
            mi.emissive_strength = float(p.inputs["Emission Strength"].default_value)
    return mi


# Cut-outs: the cut-out option writes no depth where its alpha is under 0.5; as in Studio, Transparency and
# cut-out texels under 0.252 alpha cast no sun shadow. Overlay, TintMask and Opaque stay solid.
CUT_DEPTH = 0.5
CUT_SHADOW = 0.252
CUTOUT_MODES = (3,)                # the cut-out option: drawn opaque, alpha-tested in every pass
SHADOW_CUT_MODES = (1, 3)          # Transparency, cut-out


def _texture_alpha(mi: MaterialInputs) -> bool:
    return bool(mi.alpha_from_base and mi.base_image is not None)


def blended(mi: MaterialInputs) -> bool:
    """Transparency with an alpha below 1: drawn after the opaque surfaces, back to front, writing no depth."""
    return mi.alpha_mode == 1 and (_texture_alpha(mi) or mi.base_color[3] < 1.0)


def depth_cutoff(mi: MaterialInputs) -> float:
    return CUT_DEPTH if mi.alpha_mode in CUTOUT_MODES and _texture_alpha(mi) else 0.0


def shadow_cutoff(mi: MaterialInputs) -> float:
    return CUT_SHADOW if mi.alpha_mode in SHADOW_CUT_MODES and _texture_alpha(mi) else 0.0


def material_ubo(mi: MaterialInputs) -> np.ndarray:
    u = np.zeros((8, 4), np.float32)
    u[0] = mi.base_color
    u[1] = (mi.roughness, mi.metallic, mi.plastic_roughness, 0.0)
    u[2] = (mi.alpha_mode, mi.surface_mode, 0.0, 0.0)
    u[3] = (mi.base_image is not None, mi.rough_image is not None, mi.metal_image is not None,
            mi.normal_image is not None)
    u[4] = (mi.emissive_image is not None, 0.0, 0.0, mi.alpha_from_base)
    u[5, :3] = mi.surface_color
    u[6, :3] = mi.part_color
    et = np.asarray(mi.emissive_tint, float)
    u[7, :3] = et * et * mi.emissive_strength
    return u


_DUMMY: dict = {}


def dummy(kind="2d"):
    if kind not in _DUMMY:
        if kind == "2d":
            _DUMMY[kind] = gpu.types.GPUTexture((1, 1), format="RGBA16F", data=gpu.types.Buffer("FLOAT", 4, [1, 1, 1, 1]))
        else:
            _DUMMY[kind] = gpu.types.GPUTexture((1, 1, 1), format="RGBA16F", data=gpu.types.Buffer("FLOAT", 4, [1, 1, 1, 1]))
    return _DUMMY[kind]


def image_texture(img):
    return gpu.texture.from_image(img) if img is not None else dummy()


# ---------------------------------------------------------------------------------------------
# Frame constants
# ---------------------------------------------------------------------------------------------
def frame_ubo(fr, view_proj_b, camera_pos_r, *, quantize10=True, dither=True, skylight=1.0, fade=0.0,
              extra: dict | None = None) -> np.ndarray:
    u = np.zeros((FRAME_VEC4, 4), np.float32)
    u[0:4] = np.asarray(view_proj_b, np.float64).T
    u[F["cameraPos"], :3] = camera_pos_r
    u[F["sunDir"], :3] = fr.sun_dir
    u[F["lamp0"], :3] = fr.lamp0
    u[F["lamp1"], :3] = fr.lamp1
    u[F["ambient"], :3] = fr.ambient
    u[F["outdoorAmbient"], :3] = fr.outdoor_ambient
    u[F["cube"]:F["cube"] + 12, :3] = fr.cube
    u[F["gradTop"]] = (*fr.grad_top, fr.env_specular)
    u[F["gradBottom"]] = (*fr.grad_bottom, fr.env_diffuse)
    u[F["exposure"]] = (fr.exposure, float(quantize10), float(dither), 0.0)
    u[F["fade"], 0] = fade
    u[F["features"], 0] = skylight
    u[F["fogParams"]] = fr.fog
    u[F["fogColor"], 3] = 1.0 if fr.fog_enabled else 0.0
    for k, v in (extra or {}).items():
        v = np.asarray(v, np.float32).reshape(-1, 4) if np.size(v) % 4 == 0 else np.asarray(v, np.float32)
        o = F[k]
        if v.ndim == 2:
            u[o:o + len(v)] = v
        else:
            u[o, :len(v)] = v
    return u


def bind_environment(dr: gu.Draw, env):
    for k in range(6):
        dr.sampler(f"envOut{k}", env.outdoor[k])
        dr.sampler(f"envIn{k}", env.indoor[k])
    dr.sampler("brdfLut", env.brdf)


def draw_parts(items, frame_u: np.ndarray, env, features: dict | None = None):
    """items: SceneItem list (batches are built on first use and cached on the item)."""
    sh = shader()
    feats = {"evsmTex": dummy(), "skyGridTex": dummy("3d"), "aoTex": dummy(), **(features or {})}
    # opaque first (in order), then blended surfaces back to front from the camera
    cam = frame_u[F["cameraPos"], :3].astype(np.float64)
    see_through = [it for it in items if blended(it.material)]
    if see_through:
        far = lambda it: -float(np.linalg.norm(TO_RBX @ np.asarray(it.matrix, np.float64)[:3, 3] - cam))  # noqa: E731
        items = [it for it in items if not blended(it.material)] + sorted(see_through, key=far)
    for it in items:
        if it.batch is None:
            it.batch = gu.part_batch(it.part, ("pos", "nor", "tng", "uv"))
        mi = it.material
        gpu.state.face_culling_set("NONE" if mi.double_sided else "BACK")
        is_blended = mi.alpha_mode == 1                  # Transparency: blended over what is drawn
        if is_blended:
            gpu.state.blend_set("ALPHA")                # (depth writes are already off: depth comes from the pre-pass)
        sh.bind()
        dr = gu.Draw(sh).ubo("frame", frame_u).ubo("obj", it.object_ubo).ubo("mat", material_ubo(mi))
        dr.sampler("baseTex", image_texture(mi.base_image)).sampler("roughTex", image_texture(mi.rough_image))
        dr.sampler("metalTex", image_texture(mi.metal_image)).sampler("normalTex", image_texture(mi.normal_image))
        dr.sampler("emissiveTex", image_texture(mi.emissive_image))
        bind_environment(dr, env)
        for k, t in feats.items():
            dr.sampler(k, t)
        dr.run(it.batch)
        if is_blended:
            gpu.state.blend_set("NONE")
    gpu.state.face_culling_set("NONE")
