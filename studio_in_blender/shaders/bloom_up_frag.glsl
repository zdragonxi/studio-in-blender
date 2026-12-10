/* Bloom upsample: 3 x 3 tent (1 2 1 / 2 4 2 / 1 2 1, / 16) of the next smaller level at +-1 of its
 * texels, times a weight; added onto this level by the blend state. */
void main()
{
  vec2 inv = 1.0 / bloom.size.xy;
  vec2 uv = gl_FragCoord.xy * inv;
  vec2 o = 2.0 * inv;
  vec3 acc = vec3(0.0);
  for (int y = -1; y <= 1; y++) {
    for (int x = -1; x <= 1; x++) {
      float w = (x == 0 ? 2.0 : 1.0) * (y == 0 ? 2.0 : 1.0);
      acc += w * texture(source, uv + vec2(x, y) * o).rgb;
    }
  }
  out_color = vec4(acc * 0.0625 * bloom.params.z, 1.0);
}
