/* Full-resolution AO: 0.75 * own half-res texel + 0.25 * the mean of the 2 x 2 half-res
 * neighbourhood, floored at 0.5. */
void main()
{
  ivec2 full = ivec2(gl_FragCoord.xy);
  ivec2 h = full / 2;
  ivec2 hs = textureSize(aoHalf, 0) - 1;
  float c = texelFetch(aoHalf, h, 0).r;
  ivec2 o = ivec2((full.x & 1) == 1 ? 1 : -1, (full.y & 1) == 1 ? 1 : -1);
  float g = 0.25 * (c + texelFetch(aoHalf, clamp(h + ivec2(o.x, 0), ivec2(0), hs), 0).r +
                    texelFetch(aoHalf, clamp(h + ivec2(0, o.y), ivec2(0), hs), 0).r +
                    texelFetch(aoHalf, clamp(h + o, ivec2(0), hs), 0).r);
  out_color = vec4(max(0.75 * c + 0.25 * g, 0.5));
}
