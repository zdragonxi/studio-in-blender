"""One frame: sky -> sun / moon -> surfaces -> tonemap, offscreen, for any camera.

Cameras are given in Blender space (world -> view matrix and projection, as Blender's viewport
uses them); the sky and the sun / moon get the camera's rotation in Roblox space.
"""
from __future__ import annotations

import traceback

import gpu
import numpy as np

from . import ao, assets, env, gpu_util as gu, image_process, lighting, post, shadows, skylight, sky, surface

TO_RBX = surface.TO_RBX
# Optional passes that failed on this GPU (e.g. a shader its graphics backend can't compile): each is
# turned off for the rest of the session and named in the Roblox Lighting panel; the frame still draws.
LABELS = {"shadows": "Shadows", "skylight": "Voxel skylight", "hbao": "Ambient occlusion", "bloom": "Bloom",
          "sunrays": "Sun rays"}
DISABLED: dict = {}
PROFILE = None           # dev only: a dict to fill with per-pass times (ms, GPU-synchronised); None = off


def _mark(name, tex=None):
    """Profiling hook: wait for the GPU to finish `tex`, then charge the time since the last mark to name."""
    if PROFILE is None:
        return
    import time
    if tex is not None:
        fb = gpu.types.GPUFrameBuffer(color_slots=tex)
        with fb.bind():
            fb.read_color(0, 0, 1, 1, 4, 0, "FLOAT")
    now = time.perf_counter()
    if name == "start":                                  # one frame per profile: start the clock here
        PROFILE["_t"] = now
        PROFILE["frames"] = PROFILE.get("frames", 0) + 1
    last = PROFILE.get("_t", now)
    PROFILE[name] = PROFILE.get(name, 0.0) + (now - last) * 1000.0
    PROFILE["_t"] = now


def optional_pass(name, fn):
    """Run one optional pass; on failure turn only that feature off (once, with the reason in the console)."""
    if name in DISABLED:
        return None
    vp = gpu.state.viewport_get()
    try:
        return fn()
    except Exception as e:                               # noqa: BLE001 - any failure: drop the feature, keep the frame
        DISABLED[name] = f"{type(e).__name__}: {e}"
        print(f"Roblox Studio: {LABELS[name]} turned off - this GPU could not run it: {type(e).__name__}: {e}")
        traceback.print_exc()
        gpu.state.viewport_set(*vp)
        gpu.state.depth_test_set("NONE"); gpu.state.depth_mask_set(False)
        gpu.state.blend_set("NONE"); gpu.state.face_culling_set("NONE")
        return None


def disabled_labels() -> list:
    return [LABELS[k] for k in LABELS if k in DISABLED]


def camera_terms(view_b: np.ndarray, proj: np.ndarray):
    """-> (view_proj_b, camera position (Roblox), sky clip->world (Roblox), sky view_proj (Roblox))."""
    view_b = np.asarray(view_b, np.float64)
    proj = np.asarray(proj, np.float64)
    cam_b = np.linalg.inv(view_b)[:3, 3]
    rot_r = view_b[:3, :3] @ TO_RBX.T                      # Roblox direction -> view
    R4 = np.eye(4); R4[:3, :3] = rot_r
    sky_vp = proj @ R4
    return proj @ view_b, TO_RBX @ cam_b, np.linalg.inv(sky_vp), sky_vp, rot_r.T @ np.array([0.0, 0.0, -1.0]), rot_r


def roblox_look_at(pos_r, look_r):
    """Blender view matrix for a camera at pos_r looking at look_r (Roblox space, CFrame.lookAt)."""
    f = np.asarray(look_r, float) - np.asarray(pos_r, float); f /= np.linalg.norm(f)
    r = np.cross(f, [0.0, 1.0, 0.0]); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    rot_r = np.stack([r, u, -f])                           # Roblox -> view
    V = np.eye(4)
    V[:3, :3] = rot_r @ TO_RBX                             # Blender -> view
    V[:3, 3] = -V[:3, :3] @ (TO_RBX.T @ np.asarray(pos_r, float))
    return V


def roblox_cframe_view(pos_r, right_r, up_r, look_r):
    """Blender view matrix for a Roblox camera CFrame (position + right / up / look vectors)."""
    rot_r = np.stack([np.asarray(right_r, float), np.asarray(up_r, float), -np.asarray(look_r, float)])
    V = np.eye(4)
    V[:3, :3] = rot_r @ TO_RBX
    V[:3, 3] = -V[:3, :3] @ (TO_RBX.T @ np.asarray(pos_r, float))
    return V


def perspective(vfov_deg, aspect, near=0.1, far=10000.0):
    t = np.tan(np.radians(vfov_deg) / 2)
    return np.array([[1 / (t * aspect), 0, 0, 0], [0, 1 / t, 0, 0],
                     [0, 0, -(far + near) / (far - near), -2 * far * near / (far - near)], [0, 0, -1, 0]])


class Renderer:
    def __init__(self):
        image_io = assets.mod("image_io")
        rd = lambda n: gu.texture_2d(image_io.read(assets.data(n), "RGBA").astype(np.float32) / 255.0)  # noqa: E731
        side = rd("sky/side.png")
        self.faces = {"lf": side, "rt": side, "bk": side, "ft": side, "up": rd("sky/up.png"), "dn": rd("sky/dn.png")}
        self.bodies = {"sun_BUILTIN": rd("sky/sun.jpg"), "sun_PLACE": gu.texture_2d(sky.place_sun_image()),
                       "moon": rd("sky/moon.jpg")}
        self.env = env.Environment()
        self.shadows = shadows.ShadowMaps()
        self.ao = ao.AmbientOcclusion()
        self.skylight = skylight.SkylightGrid()
        self.frame = None

    def set_lighting(self, lighting_props: dict, atmosphere=None, sky_props=None):
        self.frame = lighting.frame(lighting_props, atmosphere, sky_props, self.env.indoor_irr)
        self.env.update(self.frame.sky, self.faces, self.frame.key)

    def render(self, items, view_b, proj, size, *, srgb_decode=True, features=None, frame_extra=None,
               skylight=1.0, tonemap="Default", sun_shadows=True, hbao=True, voxel_skylight=True,
               ao_patterns=6, effects=None, skylight_bake=True):
        """effects: {"bloom": (Intensity, Size, Threshold) or None, "sunrays": (Intensity, Spread) or None}"""
        """items: SceneItem list. -> (display tex, scene tex, depth tex)."""
        w, h = size
        fr = self.frame
        vp_b, cam_r, sky_c2w, sky_vp, view_dir_r, rot_r = camera_terms(view_b, proj)
        _mark("start")
        features = dict(features or {})
        frame_extra = dict(frame_extra or {})
        if sun_shadows and items:
            def _shadows():
                self.shadows.render(items, cam_r, view_dir_r, proj, fr.sun_dir, fr.shadow_softness)
                return self.shadows.atlas, self.shadows.frame_extra(fr.sun_dir)
            got = optional_pass("shadows", _shadows)
            if got is not None:
                features["evsmTex"] = got[0]
                frame_extra.update(got[1])
            _mark("shadows", self.shadows.atlas)
        if voxel_skylight and items:
            def _skylight():
                if skylight_bake:
                    self.skylight.update(items)
                return (self.skylight.texture, self.skylight.frame_extra()) if self.skylight.texture is not None else None
            got = optional_pass("skylight", _skylight)
            if got is not None:
                features["skyGridTex"] = got[0]
                frame_extra.update(got[1])
            _mark("skylight")
        self.ao.prepass(items, vp_b, (w, h))
        _mark("prepass", self.ao.position)
        if hbao and items:
            ao_tex = optional_pass("hbao", lambda: self.ao.compute(cam_r, ao_patterns))
            if ao_tex is not None:
                features["aoTex"] = ao_tex
                frame_extra["aoParams"] = (1.0, 0.0, 0.0, 0.0)
            _mark("hbao", self.ao.full)
        # UNORM like Studio's 10-bit scene target (the shaders quantise to 10 bits): additive passes
        # (sun / moon) saturate at 1.0 encoded,
        # i.e. 4.0 linear, which is what Bloom's threshold sees.
        scene = gpu.types.GPUTexture((w, h), format="RGBA16")
        depth = self.ao.depth                                        # from the pre-pass
        fb = gpu.types.GPUFrameBuffer(depth_slot=depth, color_slots=scene)
        frame_u = surface.frame_ubo(fr, vp_b, cam_r, skylight=skylight, extra=frame_extra)
        vp = gpu.state.viewport_get()
        with fb.bind():
            fb.clear(color=(0.0, 0.0, 0.0, 1.0))
            gpu.state.viewport_set(0, 0, w, h)
            gpu.state.depth_test_set("NONE")
            gpu.state.depth_mask_set(False)
            sky.draw_sky(fr.sky, self.faces, sky_c2w, fr.exposure, quantize10=True)
            sky.draw_bodies(fr.sky, self.bodies, sky_vp, fr.exposure, quantize10=True)
            gpu.state.depth_test_set("LESS_EQUAL")
            surface.draw_parts(items, frame_u, self.env, features)
            gpu.state.depth_mask_set(False)
            gpu.state.depth_test_set("NONE")
        gpu.state.viewport_set(*vp)
        _mark("surfaces", scene)
        effects = effects if effects is not None else {}
        bl = effects.get("bloom")
        bloom_tex = optional_pass("bloom", lambda: post.bloom(scene, w, h, *bl)) if bl else None
        _mark("bloom", bloom_tex)
        sr = effects.get("sunrays")
        sun = fr.sun_body if fr.sun_body is not None else fr.sun_dir
        rays_tex = optional_pass("sunrays", lambda: post.sunrays(self.ao.position, w, h, cam_r, view_dir_r, rot_r, proj, sun, *sr)) if sr else None
        e = fr.exposure / 0.25
        display = gu.offscreen_draw((w, h), lambda: image_process.draw(scene, tonemap, srgb_decode=srgb_decode,
                                                                       bloom=bloom_tex, rays=rays_tex, exposure_e=e),
                                    fmt="RGBA16F")
        _mark("sunrays+tonemap", display)
        return display, scene, depth
