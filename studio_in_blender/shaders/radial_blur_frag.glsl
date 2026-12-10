/* Sun rays blur: mean of N bilinear taps toward the sun over half the distance. */
void main()
{
  vec2 inv = 1.0 / rays.size.xy;
  vec2 uv = gl_FragCoord.xy * inv;
  vec2 p = uv * 2.0 - 1.0;
  vec2 s = rays.sun.xy;
  vec2 dn = s - p;
  float ex = (sign(dn.x) - p.x) / dn.x;
  float ey = (sign(dn.y) - p.y) / dn.y;
  ex = ex < 0.0 ? 1.0 : ex;
  ey = ey < 0.0 ? 1.0 : ey;
  float tl = min(min(ex, ey), 1.0);
  float N = rays.params.x;
  vec2 st = (uv - (s * 0.5 + 0.5)) * tl / N;
  vec3 acc = vec3(0.0);
  for (int k = 1; k <= 12; k++) {
    if (float(k) > N) {
      break;
    }
    acc += texture(source, uv - float(k) * st * 0.5).rgb;
  }
  out_color = vec4(acc / N, 1.0);
}
