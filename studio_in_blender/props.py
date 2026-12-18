"""Settings stored in the .blend: Roblox Lighting / Atmosphere / effects (scene) and the Roblox
surface settings of a material. Names and ranges follow Roblox's own properties."""
from __future__ import annotations

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, IntVectorProperty, \
    PointerProperty, StringProperty


def _c255(name, default, desc=""):
    return IntVectorProperty(name=name, size=3, min=0, max=255, default=default, description=desc, subtype="NONE")


class RobloxSceneSettings(bpy.types.PropertyGroup):
    # Lighting
    clock_time: FloatProperty(name="ClockTime", min=0.0, max=24.0, default=14.5, step=10, precision=2,
                              description="Lighting.ClockTime (hours)")
    geographic_latitude: FloatProperty(name="GeographicLatitude", min=-90.0, max=90.0, default=0.0, step=10)
    brightness: FloatProperty(name="Brightness", min=0.0, max=10.0, default=3.0, step=5)
    ambient: _c255("Ambient", (70, 70, 70))
    outdoor_ambient: _c255("OutdoorAmbient", (70, 70, 70))
    color_shift_top: _c255("ColorShift_Top", (0, 0, 0))
    color_shift_bottom: _c255("ColorShift_Bottom", (0, 0, 0))
    environment_diffuse_scale: FloatProperty(name="EnvironmentDiffuseScale", min=0.0, max=1.0, default=1.0)
    environment_specular_scale: FloatProperty(name="EnvironmentSpecularScale", min=0.0, max=1.0, default=1.0)
    exposure_compensation: FloatProperty(name="ExposureCompensation", min=-3.0, max=3.0, default=0.0, step=5)
    global_shadows: BoolProperty(name="GlobalShadows", default=True)
    shadow_softness: FloatProperty(name="ShadowSoftness", min=0.0, max=1.0, default=0.2)
    # Atmosphere
    atmosphere: BoolProperty(name="Atmosphere", default=True)
    atmosphere_density: FloatProperty(name="Density", min=0.0, max=1.0, default=0.3)
    atmosphere_offset: FloatProperty(name="Offset", min=0.0, max=1.0, default=0.25)
    atmosphere_color: _c255("Color", (199, 199, 199))
    atmosphere_decay: _c255("Decay", (106, 112, 125))
    atmosphere_glare: FloatProperty(name="Glare", min=0.0, max=10.0, default=0.0)
    atmosphere_haze: FloatProperty(name="Haze", min=0.0, max=10.0, default=0.0)
    # Sky
    celestial_bodies_shown: BoolProperty(name="CelestialBodiesShown", default=True)
    sun_angular_size: FloatProperty(name="SunAngularSize", min=0.0, max=60.0, default=11.0)
    sun_texture: EnumProperty(name="Sun Image", default="PLACE", items=(
        ("PLACE", "New Place Sky", "The soft disc of a new place's Sky object"),
        ("BUILTIN", "Built-in", "Studio's built-in sun image (no Sky object, or SunTextureId rbxasset://sky/sun.jpg; "
                                "Studio then uses SunAngularSize 21)")))
    moon_angular_size: FloatProperty(name="MoonAngularSize", min=0.0, max=60.0, default=11.0)
    # Post effects
    bloom: BoolProperty(name="Bloom", default=True)
    bloom_intensity: FloatProperty(name="Intensity", min=0.0, max=1.0, default=1.0)
    bloom_size: IntProperty(name="Size", min=0, max=56, default=24)
    bloom_threshold: FloatProperty(name="Threshold", min=0.0, max=4.0, default=2.0)
    sunrays: BoolProperty(name="SunRays", default=True)
    sunrays_intensity: FloatProperty(name="Intensity", min=0.0, max=1.0, default=0.01, precision=3)
    sunrays_spread: FloatProperty(name="Spread", min=0.0, max=1.0, default=0.1)
    tonemapper: EnumProperty(name="TonemapperPreset", items=(("Default", "Default", ""), ("Retro", "Retro", "")),
                             default="Default")
    # Scene / quality
    baseplate: BoolProperty(name="Baseplate", default=False,
                            description="The default place's Baseplate: a 2048 x 16 x 2048 Plastic Part (top at height "
                                        "0) with its 8-stud grid Texture")
    baseplate_color: _c255("Baseplate Color", (91, 91, 91))
    hbao: BoolProperty(name="Ambient Occlusion", default=True, description="Studio's screen-space HBAO")
    voxel_skylight: BoolProperty(name="Voxel Skylight", default=True,
                                 description="Sky visibility on Studio's 4-stud grid (SurfaceAppearance objects)")
    ao_patterns: IntProperty(name="AO Samples", min=1, max=6, default=6,
                             description="Jitter patterns averaged per frame (Studio converges over frames)")
    # preview toggle bookkeeping
    saved_engine: StringProperty(default="")
    saved_view: StringProperty(default="")


class RobloxMaterialSettings(bpy.types.PropertyGroup):
    surface_mode: EnumProperty(
        name="Object Type",
        items=(("SURFACEAPPEARANCE", "MeshPart + SurfaceAppearance", "PBR maps (ColorMap, MetalnessMap, NormalMap, "
                                                                     "RoughnessMap)"),
               ("TEXTUREID", "Part / SpecialMesh + TextureId", "Colour texture only, Plastic material")),
        default="SURFACEAPPEARANCE")
    # Fixed numbers: a .blend stores the number, so ALPHATEST keeps 3 from before Opaque was added
    alpha_mode: EnumProperty(name="AlphaMode",
                             items=(("OVERLAY", "Overlay", "The texture's alpha blends it over Part Color", 0),
                                    ("TRANSPARENCY", "Transparency", "The texture's alpha makes the part see-through", 1),
                                    ("TINTMASK", "TintMask", "The texture's alpha masks where Color tints it", 2),
                                    ("OPAQUE", "Opaque", "The texture's alpha is ignored", 4),
                                    ("ALPHATEST", "Cut-out (not in Roblox)",
                                     "Hard cut at alpha 0.5 in every pass. Roblox Studio has no such AlphaMode", 3)),
                             default="OVERLAY")
    surface_color: FloatVectorProperty(name="Color", subtype="COLOR_GAMMA", size=3, min=0.0, max=1.0,
                                       default=(1.0, 1.0, 1.0), description="SurfaceAppearance.Color")
    part_color: FloatVectorProperty(name="Part Color", subtype="COLOR_GAMMA", size=3, min=0.0, max=1.0,
                                    default=(163 / 255, 162 / 255, 165 / 255))
    emissive_tint: FloatVectorProperty(name="EmissiveTint", subtype="COLOR_GAMMA", size=3, min=0.0, max=1.0,
                                       default=(1.0, 1.0, 1.0))
    emissive_strength: FloatProperty(name="EmissiveStrength", min=0.0, max=40.0, default=1.0)
    plastic_roughness: FloatProperty(name="Plastic Roughness", min=0.0, max=1.0, default=0.6,
                                     description="Roughness of a TextureId (Plastic) surface")
    double_sided: BoolProperty(name="DoubleSided", default=False)


CLASSES = (RobloxSceneSettings, RobloxMaterialSettings)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.roblox = PointerProperty(type=RobloxSceneSettings)
    bpy.types.Material.roblox = PointerProperty(type=RobloxMaterialSettings)


def unregister():
    del bpy.types.Material.roblox
    del bpy.types.Scene.roblox
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)


def lighting_dicts(s: RobloxSceneSettings):
    """-> (lighting, atmosphere, sky, effects) in the form the renderer takes."""
    lighting = {
        "ClockTime": s.clock_time, "GeographicLatitude": s.geographic_latitude, "Brightness": s.brightness,
        "Ambient": tuple(s.ambient), "OutdoorAmbient": tuple(s.outdoor_ambient),
        "ColorShift_Top": tuple(s.color_shift_top), "ColorShift_Bottom": tuple(s.color_shift_bottom),
        "EnvironmentDiffuseScale": s.environment_diffuse_scale,
        "EnvironmentSpecularScale": s.environment_specular_scale,
        "ExposureCompensation": s.exposure_compensation, "ShadowSoftness": s.shadow_softness,
    }
    atmosphere = {"Enabled": s.atmosphere, "Density": s.atmosphere_density, "Offset": s.atmosphere_offset,
                  "Color": tuple(s.atmosphere_color), "Decay": tuple(s.atmosphere_decay),
                  "Glare": s.atmosphere_glare, "Haze": s.atmosphere_haze}
    sky = {"CelestialBodiesShown": s.celestial_bodies_shown, "SunAngularSize": s.sun_angular_size,
           "MoonAngularSize": s.moon_angular_size, "SunTexture": s.sun_texture}
    effects = {}
    if s.bloom:
        effects["bloom"] = (s.bloom_intensity, float(s.bloom_size), s.bloom_threshold)
    if s.sunrays:
        effects["sunrays"] = (s.sunrays_intensity, s.sunrays_spread)
    return lighting, atmosphere, sky, effects


def reset_to_default_place(s: RobloxSceneSettings):
    for p in s.bl_rna.properties:
        if p.identifier in ("rna_type", "name", "saved_engine", "saved_view") or p.is_readonly:
            continue
        s.property_unset(p.identifier)
