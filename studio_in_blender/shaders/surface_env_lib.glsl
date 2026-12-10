/* The prefiltered outdoor / indoor environment levels, sampled trilinearly. Defined ahead of the
 * features library, which uses outdoor_env for the fog colour. */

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
