# How it works

The extension is a Blender `RenderEngine` that draws the viewport itself with Blender's `gpu` module. Every viewport redraw runs the frame below. Coordinates are converted to Roblox space: Blender (x, y, z) is Roblox (−x, z, y), so a model facing Blender's front (−Y) faces Studio's front (−Z), and one Blender unit is one stud.

| # | Pass | What it does |
|---|---|---|
| 1 | Lighting constants | Lighting, Atmosphere and Sky properties become the per-frame values (below) |
| 2 | Environment | The sky is rendered into a 128² cube with no sun or moon, then prefiltered: level k = 32-sample GGX of level k−1 at roughness k/5. Levels are stored like R11G11B10 floats, rounded toward zero, and rebuilt only when the lighting changes |
| 3 | Sun shadows | Four cascades around the camera (view depths 20, 45, 140, 600 studs; maps 384 to 2048 texels). Caster depth → exponential moments → horizontal + vertical blur sized by ShadowSoftness |
| 4 | Voxel skylight | SurfaceAppearance objects are voxelized on a 4-stud world grid and sky light is propagated downward; sampled at P + 6N. Re-baked only when geometry changes |
| 5 | Pre-pass + AO | Position, normal and depth, then horizon-based AO at half resolution (4 directions × 7 steps) and its composite |
| 6 | Sky, sun, moon | One full-screen pass for the sky box seen through the Atmosphere; the sun and moon are added as billboards |
| 7 | Surfaces | Studio's surface shading, written to a gamma-2 scene target (sqrt of radiance × exposure, 10 bits) with dither |
| 8 | Bloom, SunRays | Bloom: threshold, a downsample chain and a tent upsample. SunRays: a sky mask and rays toward the sun with a Henyey-Greenstein phase |
| 9 | Tonemap | Decode, add Bloom and SunRays, then the Default or Retro tonemapper `T(x) = s·x(ax+b)/(x(ax+c)+d)` |

## Lighting values

| Value | Rule |
|---|---|
| Sun direction | (cos λ cos φ, sin λ cos φ, sin φ), λ = (ClockTime − 6)·15°, φ = GeographicLatitude − 23.5° (the moon at night) |
| Sun colour | 0.5 · Brightness · (sun table(time) / 0.75)², shaped by ColorShift_Top |
| Ambient | Ambient² + (max(Ambient, OutdoorAmbient)² − Ambient²) · skylight |
| Ambient cube | EnvironmentDiffuseScale · sky irradiance per axis, split into an indoor part and the outdoor excess that scales with skylight |
| Exposure | 2^ExposureCompensation · 0.25 into the scene target, so radiance clips at 4 before post |
| Fog | visibility exp(−0.1 · Density⁴ · distance), towards the prefiltered sky behind the point |

## Surface shading

- **Albedo:** texel². A SurfaceAppearance ColorMap texel is g^1.1 of the image value g; a TextureId texel is g.
- **Roughness:** r = 0.089 + 0.911 · roughness map. **Metal:** m = metalness · EnvironmentSpecularScale.
- **Diffuse:** emissive + ((1 − m) − envF·kSpec)(indoor cube + outdoor cube · s) + ambient + ((1 − m) − F·kSpec) · sun · sat(N·L · shadow), all multiplied by albedo. AO multiplies only the ambient terms.
- **Specular:** mix(indoor environment, sky environment · gradient, s) · envF · EnvironmentSpecularScale + F · D_Vis(r) · sat(N·L · shadow) · sun.
- **Fresnel:** envF comes from the BRDF table, (F0·A + B)/(A + B), and F is Schlick's.
- **Direct specular:** D_Vis = (a² + a⁴) / (d²(3 L·H + 0.5)(0.75 N·H + 0.25)), with a = r² and d = (N·H)²(a² − 1) + 1.

## How it was checked

1. **Whole frames, against Studio captures** of a calibration scene: spheres of every roughness, dielectric and metal, grey cards, a wall and a textured orb. The scene uses Studio's camera, and each capture's lighting preset is reproduced in the add-on's settings. The metric is the mean per-sample error out of 255:

   | setup | error |
   |---|---|
   | clear afternoon | 3.0 |
   | golden hour, coloured light | 3.5 |
   | default place, Atmosphere + Bloom + SunRays | 3.8 |

2. **Side by side with a live default place**, same camera, mean error per pixel out of 255:

   | view | error |
   |---|---|
   | sky, several directions including into the sun | 0.3–0.9 |
   | SurfaceAppearance spheres and Plastic parts with shadows | 1.8–2.1 |
   | fog at distance | 1.0 |

The captures also settled two details:
- **Environment storage rounding.** Round-toward-zero fits better (3.63 against 3.92 for round-to-nearest).
- **Sun.** Two additive draws on a quad 3° wider than SunAngularSize match Studio's disc at both 11° and 21°; replacing instead of adding is worse on every view that shows it.
