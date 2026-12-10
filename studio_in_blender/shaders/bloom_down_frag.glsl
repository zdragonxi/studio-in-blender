/* Bloom downsample: 9 bilinear taps in destination-texel units (centre, +-0.75 on each axis, and the
 * four diagonals at 0.705123), averaged. The first level decodes the scene target per tap at half the
 * tonemapper's scale (e^2 * 2, so a saturated pixel reads 2.0) and keeps what exceeds the threshold:
 * c * max(m - T, 0) / (m + 0.001) * Intensity, m = max channel. Measured against Studio: Threshold 2
 * leaves even the sun untouched, 1.9 / 1.5 / 1.0 add a glow of the size this predicts. */
vec3 tap(vec2 uv)
{
  vec3 t = texture(source, uv).rgb;
  return bloom.params.w > 0.5 ? t * t * 2.0 : t;
}

void main()
{
  vec2 inv = 1.0 / bloom.size.xy;
  vec2 uv = gl_FragCoord.xy * inv;
  const float D = 0.705122768878936767578125;
  vec3 acc = tap(uv) + tap(uv + vec2(0.75, 0.0) * inv) + tap(uv - vec2(0.75, 0.0) * inv) +
             tap(uv + vec2(0.0, 0.75) * inv) + tap(uv - vec2(0.0, 0.75) * inv) +
             tap(uv + vec2(D, D) * inv) + tap(uv - vec2(D, D) * inv) +
             tap(uv + vec2(D, -D) * inv) + tap(uv - vec2(D, -D) * inv);
  vec3 c = acc * 0.111111111938953399658203125;
  if (bloom.params.w > 0.5) {
    float m = max(c.r, max(c.g, c.b));
    c *= max(m - bloom.params.x, 0.0) / (m + 0.001) * bloom.params.y;
  }
  out_color = vec4(c, 1.0);
}
