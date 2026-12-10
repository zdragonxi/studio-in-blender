/* Quarter resolution: the largest of four bilinear taps at +-1/4 texel. */
void main()
{
  vec2 inv = 1.0 / rays.size.xy;
  vec2 uv = gl_FragCoord.xy * inv;
  vec2 o = 0.25 * inv;
  float m = max(max(texture(source, uv + vec2(-o.x, -o.y)).r, texture(source, uv + vec2(o.x, -o.y)).r),
                max(texture(source, uv + vec2(-o.x, o.y)).r, texture(source, uv + vec2(o.x, o.y)).r));
  out_color = vec4(m);
}
