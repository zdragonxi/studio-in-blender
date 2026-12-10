/* Roblox SurfaceAppearance shading (Future / Realistic lighting), per fragment, Roblox space.
 *
 * albedo   = texel^2. A SurfaceAppearance ColorMap texel is g^1.1 of the 8-bit value g (albedo
 *            g^2.2); a classic TextureId is g (albedo g^2).
 * r        = 0.089 + 0.911 * roughness map, alpha = r^2;  m = metalness * EnvironmentSpecularScale
 * F0       = mix(0.04, albedo, m);  envF = (F0 A + B) / (A + B), (A, B) = BRDF table (r, N.V)
 * kSpec    = EnvironmentSpecularScale * (1 - m)
 * diffuse  = (emissive + ((1 - m) - envF kSpec) (indoorCube(N) + outdoorCube(N) s) + ambient(s)
 *             + ((1 - m) - F kSpec) Lamp0 sat(N.L shadow)) * albedo        (s = skylight)
 * specular = mix(indoorEnv(R), outdoorEnv(R) * skyGradient(R.y), s) * envF * EnvironmentSpecularScale
 *            + F * D_Vis(r) * sat(N.L shadow) * Lamp0
 * D_Vis    = (a2 + a2^2) / (d^2 (3 L.H + 0.5)(0.75 N.H + 0.25)), d = (N.H)^2 (a2 - 1) + 1, a2 = alpha^2
 * Ambient occlusion multiplies the diffuse ambient terms by ao^2. The result goes into the scene
 * target as sqrt(clamp(hdr * exposure)), with a +-1/2048 interleaved-gradient dither. */

vec3 outdoor_level(int k, vec3 d)
{
  if (k == 0) return textureLod(envOut0, d, 0.0).rgb;
  if (k == 1) return textureLod(envOut1, d, 0.0).rgb;
  if (k == 2) return textureLod(envOut2, d, 0.0).rgb;
  if (k == 3) return textureLod(envOut3, d, 0.0).rgb;
  if (k == 4) return textureLod(envOut4, d, 0.0).rgb;
  return textureLod(envOut5, d, 0.0).rgb;
}

vec3 indoor_level(int k, vec3 d)
{
  if (k == 0) return textureLod(envIn0, d, 0.0).rgb;
  if (k == 1) return textureLod(envIn1, d, 0.0).rgb;
  if (k == 2) return textureLod(envIn2, d, 0.0).rgb;
  if (k == 3) return textureLod(envIn3, d, 0.0).rgb;
  if (k == 4) return textureLod(envIn4, d, 0.0).rgb;
  return textureLod(envIn5, d, 0.0).rgb;
}

/* Trilinear across the separately stored levels. */
vec3 outdoor_env(vec3 d, float lod)
{
  lod = clamp(lod, 0.0, 5.0);
  int l0 = int(floor(lod));
  int l1 = min(l0 + 1, 5);
  return mix(outdoor_level(l0, d), outdoor_level(l1, d), lod - float(l0));
}

vec3 indoor_env(vec3 d, float lod)
{
  lod = clamp(lod, 0.0, 5.0);
  int l0 = int(floor(lod));
  int l1 = min(l0 + 1, 5);
  return mix(indoor_level(l0, d), indoor_level(l1, d), lod - float(l0));
}

/* Six-axis ambient cube with squared-normal weights; `base` 0 = outdoor part, 6 = indoor part. */
vec3 ambient_cube(vec3 n, int base)
{
  vec3 n2 = n * n;
  vec3 c = vec3(0.0);
  c += n2.x * (n.x >= 0.0 ? frame.cube[base + 0].rgb : frame.cube[base + 1].rgb);
  c += n2.y * (n.y >= 0.0 ? frame.cube[base + 2].rgb : frame.cube[base + 3].rgb);
  c += n2.z * (n.z >= 0.0 ? frame.cube[base + 4].rgb : frame.cube[base + 5].rgb);
  return c;
}

float d_vis(float nh, float lh, float r)
{
  float a2 = r * r * r * r;
  float d = nh * nh * (a2 - 1.0) + 1.0;
  return (a2 + a2 * a2) / ((d * d) * (3.0 * lh + 0.5) * (0.75 * nh + 0.25));
}

vec3 linear_to_srgb(vec3 c)
{
  c = clamp(c, 0.0, 1.0);
  return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), c));
}

float scene_dither()
{
  float n = fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(0.06711056, 0.00583715))));
  return (n - 0.5) / 1024.0;
}

void main()
{
  /* ---- material inputs ---- */
  vec4 base = mat.hasMaps.x > 0.5 ? texture(baseTex, v_uv) : vec4(mat.baseColor.rgb, 1.0);
  float alpha = mat.hasMaps2.w > 0.5 ? base.a : mat.baseColor.a;
  vec3 g = linear_to_srgb(base.rgb);                       /* the 8-bit colour value */
  vec3 texel = mat.mode.y > 0.5 ? g : pow(g, vec3(1.1));   /* TextureId : SurfaceAppearance */
  vec3 tinted = texel * mat.surfaceColor.rgb;
  vec3 col = tinted;
  float out_alpha = 1.0;
  int alpha_mode = int(mat.mode.x + 0.5);
  if (alpha_mode == 0) {
    col = mix(mat.partColor.rgb, tinted, alpha);           /* Overlay */
  }
  else if (alpha_mode == 1) {
    out_alpha = alpha;                                     /* Transparency */
  }
  else if (alpha_mode == 2) {
    col = mix(texel, tinted, alpha);                       /* TintMask */
  }
  else if (alpha < 0.5) {
    discard;                                               /* AlphaTest */
  }
  vec3 albedo = col * col;

  float rough_map = mat.hasMaps.y > 0.5 ? texture(roughTex, v_uv).r : mat.params.x;
  float metal_map = mat.hasMaps.z > 0.5 ? texture(metalTex, v_uv).r : mat.params.y;
  if (mat.mode.y > 0.5) {
    rough_map = mat.params.z;                              /* Part / SpecialMesh texture: fixed */
    metal_map = 0.0;
  }

  /* ---- geometry ---- */
  vec3 to_cam = frame.cameraPos.xyz - v_pos;
  float dist = length(to_cam);
  vec3 V = to_cam / dist;
  float facing = gl_FrontFacing ? 1.0 : -1.0;
  vec3 Ng = normalize(v_nor) * facing;
  vec3 N = Ng;
  if (mat.hasMaps.w > 0.5 && mat.mode.y < 0.5) {
    vec3 n_ts = texture(normalTex, v_uv).rgb * 2.0 - 1.0;
    float nfade = clamp(1.0 - dist * frame.fade.x, 0.0, 1.0);
    n_ts = mix(vec3(0.0, 0.0, 1.0), n_ts, nfade);
    vec3 T = normalize(v_tan.xyz) * facing;
    vec3 B = cross(Ng, T) * v_tan.w;
    N = normalize(T * n_ts.x + B * n_ts.y + Ng * n_ts.z);
  }

  float spec_fade = frame.gradTop.w * clamp(1.0 - dist * frame.fade.x, 0.0, 1.0);   /* ESS * fade */
  float r = 0.089 + 0.911 * rough_map;
  float m = metal_map * spec_fade;
  vec3 F0 = mix(vec3(0.04), albedo, m);
  float k_spec = spec_fade * (1.0 - m);

  float sky = lighting_skylight(v_pos, Ng);
  vec3 ao2 = lighting_ao2(albedo);
  float shadow = lighting_shadow(v_pos, Ng);

  /* ---- image based ---- */
  vec3 R = reflect(-V, N);
  float lod = r * 5.0;
  vec2 ab = texture(brdfLut, vec2(r, max(1e-4, dot(N, V)))).rg;
  vec3 envF = (F0 * ab.x + ab.y) / (ab.x + ab.y);
  vec3 diff_ibl = (vec3(1.0 - m) - envF * k_spec) * (ambient_cube(N, 6) + ambient_cube(N, 0) * sky);
  vec3 amb = frame.ambient.rgb + frame.outdoorAmbient.rgb * sky;
  diff_ibl *= ao2;
  amb *= ao2;
  vec3 grad = mix(frame.gradBottom.rgb, frame.gradTop.rgb, clamp(R.y * 1.58823529, 0.0, 1.0));
  vec3 env = mix(indoor_env(R, lod), outdoor_env(R, lod) * grad, sky);
  vec3 spec_ibl = env * envF * spec_fade;

  /* ---- sun ---- */
  vec3 L = frame.sunDir.xyz;
  float ndl = dot(N, L) * shadow;
  float atten = clamp(ndl, 0.0, 1.0);
  vec3 H = normalize(V + L);
  float nh = max(0.001, dot(N, H));
  float lh = dot(L, H);
  float f5 = pow(1.0 - lh, 5.0);
  vec3 F = vec3(f5) + F0 * (1.0 - f5);
  vec3 diff_sun = (vec3(1.0 - m) - F * k_spec) * frame.lamp0.rgb * atten +
                  frame.lamp1.rgb * ((1.0 - m) * clamp(-ndl, 0.0, 1.0));
  vec3 spec_sun = F * (d_vis(nh, lh, r) * atten) * frame.lamp0.rgb;

  vec3 emissive = vec3(0.0);
  if (mat.hasMaps2.x > 0.5) {
    emissive = texture(emissiveTex, v_uv).r * mat.emissive.rgb;
  }
  vec3 hdr = (emissive + diff_ibl + amb + diff_sun) * albedo + spec_ibl + spec_sun;
  hdr = lighting_fog(hdr, V, dist);

  vec3 e = sqrt(clamp(hdr * frame.exposure.x, vec3(0.0), vec3(1.0)));
  if (frame.exposure.z > 0.5) {
    e += scene_dither();
  }
  if (frame.exposure.y > 0.5) {
    e = floor(clamp(e, 0.0, 1.0) * 1023.0 + 0.5) / 1023.0;
  }
  out_color = vec4(e, out_alpha);
}
