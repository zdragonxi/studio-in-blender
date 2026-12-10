/* Horizon-based ambient occlusion at half resolution.
 *
 * Per pixel: 4 directions rotated by (j - 0.25 + k) * 90 deg, 7 steps each at (j + s - 0.25) * unit
 * half-res pixels (step 0 at least 1 pixel, step 1 at least 2), unit = max(4 / |P|^2, 21) / 8.
 * Each sample S (the surface seen at that pixel) adds max(1 - d^2 / 16, 0) * c with d = |S - P| and
 * c = sat(N.V / |V|) when that exceeds 0.18 (else 0), V = S - P. AO = 1 - min(0.043571 * sum, 1).
 * The jitter j in [0, 1.5) changes from frame to frame; the converged average over `patterns`
 * evenly spaced jitters is computed in one pass. */
void main()
{
  ivec2 px = ivec2(gl_FragCoord.xy);
  ivec2 full = px * 2;
  vec4 Pw = texelFetch(positionMap, full, 0);
  if (Pw.w < 0.5) {
    out_color = vec4(1.0);
    return;
  }
  vec3 P = Pw.xyz;
  vec3 N = texelFetch(normalMap, full, 0).xyz;
  ivec2 size = textureSize(positionMap, 0);
  vec3 to_eye = ao.cameraPos.xyz - P;
  float unit = max(4.0 / max(dot(to_eye, to_eye), 1e-4), 21.0) * 0.125;
  int patterns = int(ao.params.x + 0.5);
  float total = 0.0;
  for (int pi = 0; pi < 6; pi++) {
    if (pi >= patterns) {
      break;
    }
    float j = (float(pi) + 0.5) / float(patterns) * 1.5;
    float sum = 0.0;
    for (int k = 0; k < 4; k++) {
      float a = (j - 0.25 + float(k)) * 1.5707963;
      vec2 dir = vec2(cos(a), sin(a));
      for (int s = 0; s < 7; s++) {
        float step_px = (j + float(s) - 0.25) * unit;
        if (s == 0) step_px = max(step_px, 1.0);
        if (s == 1) step_px = max(step_px, 2.0);
        ivec2 q = (px + ivec2(round(dir * step_px))) * 2;
        if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, size))) {
          continue;
        }
        vec4 Sw = texelFetch(positionMap, q, 0);
        if (Sw.w < 0.5) {
          continue;
        }
        vec3 V = Sw.xyz - P;
        float d2 = dot(V, V);
        if (d2 < 1e-8) {
          continue;
        }
        float c = dot(N, V) * inversesqrt(d2);
        c = c > 0.18 ? clamp(c, 0.0, 1.0) : 0.0;
        sum += max(1.0 - d2 * 0.0625, 0.0) * c;
      }
    }
    total += 1.0 - min(0.043571 * sum, 1.0);
  }
  out_color = vec4(total / float(patterns));
}
