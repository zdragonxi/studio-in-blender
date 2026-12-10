/* Sun rays (quarter resolution): count open-sky samples on the way to the sun's screen position
 * (N point taps, jittered by an 8 x 8 pattern, stopping at the screen edge), times a
 * Henyey-Greenstein phase g between the pixel's ray and the sun, times the colour and intensity. */
void main()
{
  vec2 inv = 1.0 / rays.size.xy;
  vec2 uv = gl_FragCoord.xy * inv;
  vec2 p = uv * 2.0 - 1.0;
  vec2 s = rays.sun.xy;                             /* sun position, NDC */
  vec2 dn = s - p;
  float ex = (sign(dn.x) - p.x) / dn.x;
  float ey = (sign(dn.y) - p.y) / dn.y;
  ex = ex < 0.0 ? 1.0 : ex;
  ey = ey < 0.0 ? 1.0 : ey;
  float tl = min(min(ex, ey), 1.0);
  float N = rays.params.x;
  vec2 st = (uv - (s * 0.5 + 0.5)) * tl / N;
  ivec2 q = ivec2(gl_FragCoord.xy) & 7;
  float j = texelFetch(noise, q, 0).r;
  float cnt = 0.0;
  for (int k = 1; k <= 12; k++) {
    if (float(k) > N) {
      break;
    }
    vec2 t = clamp(uv + st * (j - float(k)), vec2(0.0), vec2(1.0));
    cnt += texelFetch(source, ivec2(t * rays.size.xy), 0).r >= 0.999 ? 1.0 : 0.0;
  }
  cnt *= 12.0 / N;
  vec3 ray = normalize(vec3(p.x * rays.tanHalf.x, p.y * rays.tanHalf.y, -1.0));
  float g = rays.params.y;
  float den = clamp(1.0 + g * g - 2.0 * g * dot(ray, rays.sunView.xyz), 0.01, 1.0);
  float phase = (1.0 - g * g) * pow(den, -1.5);
  out_color = vec4(cnt * rays.params.z * phase * rays.color.rgb, 1.0);
}
