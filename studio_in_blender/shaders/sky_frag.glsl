/* Roblox sky: the Sky's six skybox images on a box around the camera, seen through the
 * Atmosphere.
 *
 * The box has half-size 1350 studs. Its vertex colour is a vertical gradient,
 * mix(bottom, top, clamp(height / 1700, 0, 1)). That is linear in height except at height 0,
 * which lies on mesh edges, so evaluating it per pixel gives exactly the interpolated value.
 *
 * radiance = mix(atmosphere, (texel * gradient)^2, T)
 *   T          = exp2(hazeScale / (0.001 + pow(max(d.y, 1e-5), hazePower)))
 *   atmosphere = irradianceCube(d) * fogColor + sunColor * glare
 *   glare      = clamp(pow(0.5 + 0.5 * dot(d, toSun), extinction) * (1 - T), 0, 1) * glareAmount
 */

vec4 skybox_texel(vec3 d)
{
  vec3 a = abs(d);
  vec2 f; /* face coordinates in [-1, 1], v pointing down the image */
  if (a.y < max(a.x, a.z)) {
    if (a.x >= a.z) {
      if (d.x > 0.0) { f = vec2(d.z, -d.y) / a.x; return texture(skyboxLf, f * 0.5 + 0.5); }
      f = vec2(-d.z, -d.y) / a.x; return texture(skyboxRt, f * 0.5 + 0.5);
    }
    if (d.z > 0.0) { f = vec2(-d.x, -d.y) / a.z; return texture(skyboxBk, f * 0.5 + 0.5); }
    f = vec2(d.x, -d.y) / a.z; return texture(skyboxFt, f * 0.5 + 0.5);
  }
  if (d.y > 0.0) { f = vec2(-d.z, -d.x) / a.y; return texture(skyboxUp, f * 0.5 + 0.5); }
  f = vec2(-d.z, d.x) / a.y; return texture(skyboxDn, f * 0.5 + 0.5);
}

vec3 irradiance_cube(vec3 d)
{
  vec3 p = clamp(d, 0.0, 1.0); p *= p;
  vec3 n = clamp(-d, 0.0, 1.0); n *= n;
  return sky.irradiance[0].rgb * p.x + sky.irradiance[1].rgb * n.x +
         sky.irradiance[2].rgb * p.y + sky.irradiance[3].rgb * n.y +
         sky.irradiance[4].rgb * p.z + sky.irradiance[5].rgb * n.z;
}

void main()
{
  vec4 w = sky.clipToWorld * vec4(ndc, 1.0, 1.0);
  vec3 d = normalize(w.xyz / w.w);

  float height = 1350.0 * d.y / max(abs(d.x), max(abs(d.y), abs(d.z)));
  vec4 gradient = mix(sky.gradientBottom, sky.gradientTop, clamp(height / 1700.0, 0.0, 1.0));
  vec4 texel = skybox_texel(d);
  vec4 tinted = texel * gradient;
  vec3 surface = tinted.rgb * tinted.rgb;

  float T = exp2(sky.haze.x / (0.001 + pow(max(d.y, 1e-5), sky.haze.y)));
  float Tc = clamp(T, 0.0, 1.0);
  vec3 glare = clamp(pow(vec3(0.5 + 0.5 * dot(d, -sky.lightDir.xyz)), sky.glare.xyz) * (1.0 - T),
                     vec3(0.0), vec3(1.0)) * sky.glare.w;
  vec3 atmosphere = irradiance_cube(d) * sky.fogColor.rgb + sky.sunColor.rgb * glare;
  vec3 radiance = mix(atmosphere, surface, Tc);

  float alpha = max(1.0 - Tc, step(0.5, min(texel.r, texel.a)));
  if (sky.mode.y > 0.5) {
    vec3 lin = radiance * tinted.a; /* linear (environment capture) */
    out_color = vec4(sky.mode.w > 0.5 ? quantize_r11g11b10(lin, sky.mode.w) : lin, alpha);
  }
  else {
    out_color = vec4(encode_scene(radiance, sky.mode.x, sky.mode.z) * tinted.a, alpha);
  }
}
