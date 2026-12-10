/* The prefiltered outdoor / indoor environment levels, sampled trilinearly. Defined ahead of the
 * features library, which uses outdoor_env for the fog colour. Each cube has one level; it is read
 * with zero gradients (= that level) because Blender cannot translate textureLod on a cube to Metal. */

vec3 outdoor_level(int k, vec3 d)
{
  if (k == 0) return textureGrad(envOut0, d, vec3(0.0), vec3(0.0)).rgb;
  if (k == 1) return textureGrad(envOut1, d, vec3(0.0), vec3(0.0)).rgb;
  if (k == 2) return textureGrad(envOut2, d, vec3(0.0), vec3(0.0)).rgb;
  if (k == 3) return textureGrad(envOut3, d, vec3(0.0), vec3(0.0)).rgb;
  if (k == 4) return textureGrad(envOut4, d, vec3(0.0), vec3(0.0)).rgb;
  return textureGrad(envOut5, d, vec3(0.0), vec3(0.0)).rgb;
}

vec3 indoor_level(int k, vec3 d)
{
  if (k == 0) return textureGrad(envIn0, d, vec3(0.0), vec3(0.0)).rgb;
  if (k == 1) return textureGrad(envIn1, d, vec3(0.0), vec3(0.0)).rgb;
  if (k == 2) return textureGrad(envIn2, d, vec3(0.0), vec3(0.0)).rgb;
  if (k == 3) return textureGrad(envIn3, d, vec3(0.0), vec3(0.0)).rgb;
  if (k == 4) return textureGrad(envIn4, d, vec3(0.0), vec3(0.0)).rgb;
  return textureGrad(envIn5, d, vec3(0.0), vec3(0.0)).rgb;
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
