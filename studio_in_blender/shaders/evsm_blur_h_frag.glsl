/* EVSM moments of the caster depth, then the horizontal blur (discrete weights w0..w8, mirrored).
 * Moments of depth d: w = 2 d - 1, (e^{c+ w}, e^{2 c+ w}, -e^{-c- w}, e^{-2 c- w}). */
vec4 moments(float d)
{
  float w = 2.0 * d - 1.0;
  float p = exp(blur.params.x * w);
  float n = -exp(-blur.params.y * w);
  return vec4(p, p * p, n, n * n);
}

float weight(int j)
{
  return blur.w[j / 4][j % 4];
}

vec4 tap(ivec2 c, int size)
{
  return moments(texelFetch(depthMap, clamp(c, ivec2(0), ivec2(size - 1)), 0).r);
}

void main()
{
  int size = int(blur.region.z);
  ivec2 c = ivec2(gl_FragCoord.xy);
  vec4 s = tap(c, size) * weight(0);
  for (int j = 1; j < 9; j++) {
    float wj = weight(j);
    if (wj != 0.0) {
      s += wj * (tap(c + ivec2(j, 0), size) + tap(c - ivec2(j, 0), size));
    }
  }
  out_color = s;
}
