# studio-in-blender

See your asset exactly as **Roblox Studio** renders it in a default new place, live in **Blender's 3D Viewport**.

Free and open source under the [MIT license](LICENSE). Issues and pull requests are welcome.

The add-on is a viewport render engine, **Roblox Studio**. It re-implements Studio's frame pass by pass:
- the sky;
- sun shadows;
- ambient occlusion;
- voxel skylight;
- Studio's surface shading;
- fog;
- Bloom and SunRays;
- the tonemapper.

Your materials, world and objects are never modified; the only thing added to the file is a small grid image when you turn the optional Baseplate on. Switch back to EEVEE or Cycles and everything is as it was.

It is the Blender sibling of [studio-in-substance-painter](https://github.com/zdragonxi/studio-in-substance-painter).

## Install

Requires **Blender 4.3 or newer** and a desktop GPU (see [Limits](#limits)).

1. Download `studio_in_blender-<version>.zip` from the **Releases** page.
2. In Blender, open **Edit > Preferences > Get Extensions**.
3. Open the **⌄** menu at the top right and choose **Install from Disk…**, then pick the zip.

To update, install the newer zip. To uninstall, remove it from the same Preferences page.

## Use

- Pick **Studio Preview**, the fifth viewport shading option. It is in three places:
  - the **Z** shading pie, top left (numpad **7** while the pie is open);
  - the globe button after Blender's four shading buttons in the 3D Viewport header;
  - **Ctrl+Alt+R** or **View > Roblox Studio Preview**.

  It does three things:
  - sets the render engine to **Roblox Studio**;
  - switches the viewport to **Rendered** shading;
  - sets colour management to **Standard** and turns dithering off.

  Your viewport lens is left as it is. Pick any of the other four shading options (pie or header), or press Ctrl+Alt+R again, to leave it: your engine, view transform and dithering come back.
- To set it up by hand instead: choose **Render Properties > Render Engine > Roblox Studio** and use **Rendered** viewport shading.
- **Render Properties > Roblox Lighting** has Studio's Lighting properties under their Studio names: ClockTime, GeographicLatitude, Brightness, Ambient, OutdoorAmbient, ColorShift, EnvironmentDiffuseScale/SpecularScale, ExposureCompensation, GlobalShadows and ShadowSoftness. Its sub-panels hold:
  - Atmosphere and Sky;
  - Post Effects (Bloom, SunRays, TonemapperPreset);
  - Scene and Quality (Baseplate, ambient occlusion, voxel skylight).
- Every Lighting, Atmosphere, Sky and post-effect setting starts at a new place's value. **Reset to Default Place**, at the top of the panel, puts them back in one click. The Baseplate (with its 8-stud grid) is an optional toggle under Scene and Quality, off by default.
- The engine draws final display colours, so keep colour management on **Standard**. The panel warns you and offers a fix button if it isn't.

### Materials

Maps are read from each material's **Principled BSDF**:

| Studio (SurfaceAppearance) | Blender |
|---|---|
| ColorMap | Image Texture into **Base Color** (its Alpha into **Alpha** for AlphaMode) |
| RoughnessMap | Image Texture into **Roughness** |
| MetalnessMap | Image Texture into **Metallic** |
| NormalMap | Image Texture into a **Normal Map** node into **Normal** (OpenGL, green up, as Studio reads it) |
| EmissiveMaskContent | Image Texture into **Emission Color** (red channel) |

Inputs without an image use the socket's value. **Material Properties > Roblox Surface** sets what Blender has no equivalent for:
- the object type: MeshPart + SurfaceAppearance, or Part/SpecialMesh + TextureId;
- AlphaMode: Overlay, Transparency, TintMask or Opaque, as in Studio (use Transparency for see-through textures such as leaves), plus a "Cut-out (not in Roblox)" option that cuts hard at alpha 0.5;
- the SurfaceAppearance and Part colours;
- EmissiveTint and EmissiveStrength;
- DoubleSided.

**Units and axes:** 1 Blender unit = 1 stud. A model that faces Blender's front (-Y) faces Studio's front (-Z), so the sun, light and shadows fall on it the same way in both. Blender's **Front** view (numpad 1) shows what Studio's view cube calls **Front**.

The full correspondence (Studio = (-Blender X, Blender Z, Blender Y)):

| Blender view | Studio view cube |
|---|---|
| Front (numpad 1) | Front |
| Back (Ctrl+numpad 1) | Back |
| Right (numpad 3) | Left |
| Left (Ctrl+numpad 3) | Right |
| Top (numpad 7) | Top |

Studio names its side views after the model's own right and left; Blender names them after the viewer's.

Roblox's own Blender export settings keep a model 1:1: **Forward Z**, **Up Y**, **Apply Scalings: FBX Unit Scale**, **Scale 1.0**. The file then holds the vertex positions in exactly Studio's X, Y, Z.

## What it reproduces

Each part was compared against Roblox Studio (2026) captures of the same scene, camera and lighting.

- **Surface shading.** Studio's SurfaceAppearance model:
  - its BRDF table;
  - the indoor/outdoor ambient cube;
  - Ambient and OutdoorAmbient;
  - GGX sun specular;
  - reflections of the prefiltered sky and of Studio's static indoor environment;
  - the gamma-2 scene target with its dither and 10-bit storage.
- **Sky.** The Sky's six images through the Atmosphere, with the sun and moon. ClockTime and GeographicLatitude move them live.
- **Reflections.** The sky is prefiltered into a 6-level GGX chain each time the lighting changes (about 4 ms).
- **Sun shadows.** Exponential variance shadow maps in four camera-following cascades, blurred by ShadowSoftness.
- **Ambient occlusion.** Studio's half-resolution horizon-based AO and its multibounce composite.
- **Voxel skylight.** Studio's 4-stud sky visibility grid for SurfaceAppearance objects.
- **Atmosphere** on geometry; **Bloom** and **SunRays**; the **Default** and **Retro** tonemappers.

Typical error against Studio, as mean per-sample error out of 255 on a calibration scene of spheres, cards and a wall:

| setup | error |
|---|---|
| clear afternoon | 3.0 |
| golden hour with coloured light | 3.5 |
| default new place with Atmosphere, Bloom and SunRays | 3.8 |
| sky alone, side by side with a live default place | 0.3–0.9 |

Details are in [`docs/how-it-works.md`](docs/how-it-works.md).

## Limits

- **Viewport only.** F12 renders are not supported.
- **GPU.** The surface shader uses 21 textures per stage. That's fine on current NVIDIA, AMD, Intel and Apple GPUs. It is tested on Windows with Blender's OpenGL backend (Blender 4.3, 4.4, 5.1 and 5.2). Blender's Vulkan backend isn't supported; use the default OpenGL backend (Preferences > System > Backend). On macOS (Metal) it is confirmed working with Blender 5.2; Mac testing is otherwise still limited, and its colours haven't been calibrated against Studio on a Mac yet. If one of the optional passes (shadows, voxel skylight, ambient occlusion, bloom, sun rays) fails, for example because your GPU can't run it, it turns itself off, and the Roblox Lighting panel says which; the rest of the preview keeps drawing.
- **Soft lighting style.** In the default place, Studio darkens metal reflections that face nearby geometry. This isn't reproduced: metals near other objects read up to about 20/255 brighter than in Studio.
- **Baseplate.** Its grid is drawn from a procedural pattern of the same layout (8-stud tiles, 1- and 4-stud lines, black at Transparency 0.8), not from Studio's own texture. The template's SpawnLocation isn't included.
- **Sun, moon and stars.** The new-place sun is a procedural soft disc; the moon uses Studio's built-in image, not the new-place Sky's own moon. Stars aren't drawn.
- **Local lights.** PointLight, SpotLight and SurfaceLight, clouds and Haze above 0 are not covered.
- **Large scenes.** Orbiting and moving objects stay smooth up to a few million triangles.
  - The voxel skylight is re-baked in the background half a second after the scene stops changing.
  - A dense mesh whose update takes more than about 40 ms (Edit Mode, sculpting, modifiers) keeps its last version in the preview while you work. It refreshes 0.25 s after you pause, which takes about 0.2 s at 300k triangles and 1.5 s at 2M.

## Repository

| Path | Contents |
|---|---|
| `studio_in_blender/` | The extension: Python, GLSL shaders, and the data Studio's renderer needs |
| `docs/` | How it works, and how it was checked |

## Contributing

- **Bug reports:** open an issue with your Blender version, GPU, OS, what you did, and any `Roblox Studio:` lines from Blender's console. To see the console on Windows, use Window > Toggle System Console. On macOS, start Blender from Terminal with `/Applications/Blender.app/Contents/MacOS/Blender`. On Linux, start Blender from a terminal. For a visual difference, attach a Studio and a Blender screenshot of the same asset from the same angle.
- **Pull requests:** say what you compared against in Studio. The extension must run on Blender's own Python with only its bundled numpy.
- Contributions are released under the same MIT license.

## License

The code is under the MIT license ([`LICENSE`](LICENSE)). Some data files are Roblox assets and aren't covered by it; see [`NOTICE.md`](NOTICE.md). This project isn't affiliated with or endorsed by Roblox Corporation or the Blender Foundation.
