/* Vertical blur with bilinear taps at fractional offsets o1..o4 (weights w0..w4), written into
 * this cascade's region of the shadow atlas. */
void main()
{
  float size = blur.region.z;
  vec2 c = gl_FragCoord.xy - blur.region.xy;          /* texel centre inside the cascade */
  vec2 uv = c / size;
  float dy = 1.0 / size;
  vec4 s = texture(momentsMap, uv) * blur.w[0].x;
  for (int j = 1; j < 5; j++) {
    float wj = blur.w[j / 4][j % 4];
    if (wj != 0.0) {
      float o = blur.o[j / 4][j % 4] * dy;
      s += wj * (texture(momentsMap, uv + vec2(0.0, o)) + texture(momentsMap, uv - vec2(0.0, o)));
    }
  }
  out_color = s;
}
