/* Pre-pass for cut-out materials: texels whose alpha is under the cut-off (dpass.params.x = 0.5)
 * write no depth, position or normal, so what is behind them stays visible. */
void main()
{
  if (texture(baseTex, v_uv).a < dpass.params.x) {
    discard;
  }
  float facing = gl_FrontFacing ? 1.0 : -1.0;
  out_position = vec4(v_pos, 1.0);
  out_normal = vec4(normalize(v_nor) * facing, 1.0);
}
