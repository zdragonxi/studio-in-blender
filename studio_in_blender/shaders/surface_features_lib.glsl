/* Lighting features the surface shader reads through these hooks: sun shadow, voxel skylight,
 * ambient occlusion and fog. Neutral until each feature is enabled in the frame constants. */

/* Voxel skylight: sampled at p + 6 n on the 4-stud grid (texel centres 4 i + 2, trilinear,
 * clamped), 1 outside the grid; features.x scales it (1 = as Studio). */
float lighting_skylight(vec3 p, vec3 n)
{
  if (frame.gridOrigin.w < 0.5) {
    return frame.features.x;
  }
  vec3 q = (p + 6.0 * n - frame.gridOrigin.xyz) / 4.0;
  vec3 dims = frame.gridDims.xyz;
  if (any(lessThan(q, vec3(0.0))) || any(greaterThanEqual(q, dims))) {
    return frame.features.x;
  }
  return frame.features.x * texture(skyGridTex, q / dims).r;
}

/* Ambient occlusion, applied to the diffuse ambient only: multibounce with the albedo, squared.
 *   ao' = max(ao, ((ao a + b) ao + c) ao),  a = 2.0404 alb - 0.3324, b = -4.7951 alb + 0.6417,
 *   c = 2.7552 alb + 0.6903. */
vec3 lighting_ao2(vec3 albedo)
{
  if (frame.aoParams.x < 0.5) {
    return vec3(1.0);
  }
  float ao = texelFetch(aoTex, ivec2(gl_FragCoord.xy), 0).r;
  vec3 a = 2.0404 * albedo - 0.3324;
  vec3 b = -4.7951 * albedo + 0.6417;
  vec3 c = 2.7552 * albedo + 0.6903;
  vec3 m = max(vec3(ao), ((ao * a + b) * ao + c) * ao);
  return m * m;
}

/* EVSM: first cascade whose sphere contains p; one bilinear fetch of the blurred moments;
 * Chebyshev bound with a variance floor, light-bleed remap, the smaller of the two warps. */
float evsm_bound(float t, float mean, float m2)
{
  float c = frame.shadowParams.y;
  float floor_ = t * c * frame.shadowParams.z;
  float var = max(m2 - mean * mean, floor_ * floor_);
  if (mean >= t) {
    return 1.0;
  }
  float p = var / (var + (t - mean) * (t - mean));
  return clamp((p - 0.2) * 1.25, 0.0, 1.0);
}

float lighting_shadow(vec3 p, vec3 n)
{
  if (frame.shadowParams.x < 0.5) {
    return 1.0;
  }
  for (int k = 0; k < 4; k++) {
    vec4 cs = frame.cascade[k];
    vec3 q = p - cs.xyz;
    if (dot(q, q) >= cs.w * cs.w) {
      continue;
    }
    vec4 mp = frame.cascadeMap[k];          /* texel, size, atlas x offset */
    vec2 xy = vec2(dot(q, frame.cascadeAxes[0].xyz), dot(q, frame.cascadeAxes[1].xyz)) / mp.x + 0.5 * mp.y;
    xy = clamp(xy, vec2(0.5), vec2(mp.y - 0.5));
    vec2 atlas = vec2(frame.cascadeAxes[0].w, frame.cascadeAxes[1].w);
    vec4 m = texture(evsmTex, (vec2(mp.z, 0.0) + xy) / atlas);
    float d = clamp((dot(q, frame.cascadeAxes[2].xyz) + cs.w + 32.0) / (2.0 * cs.w + 64.0), 0.0, 1.0);
    float w = 2.0 * d - 1.0;
    float c = frame.shadowParams.y;
    return min(evsm_bound(exp(c * w), m.x, m.y), evsm_bound(-exp(-c * w), m.z, m.w));
  }
  return 1.0;
}

/* Atmosphere on geometry: visibility exp2(z * distance + x), fog colour = the prefiltered sky seen
 * through the point at lod 5 * max(y, visibility). For an Atmosphere: x = 0, y = Offset,
 * z = -0.14427 * Density^4 (i.e. exp(-0.1 Density^4 d)). fogColor.w enables it. */
vec3 outdoor_env(vec3 d, float lod);

vec3 lighting_fog(vec3 hdr, vec3 V, float dist)
{
  if (frame.fogColor.w < 0.5) {
    return hdr;
  }
  float vis = clamp(exp2(frame.fogParams.z * dist + frame.fogParams.x) - frame.fogParams.w, 0.0, 1.0);
  vec3 fog = outdoor_env(-V, max(frame.fogParams.y, vis) * 5.0);
  return mix(fog, hdr, vis);
}
