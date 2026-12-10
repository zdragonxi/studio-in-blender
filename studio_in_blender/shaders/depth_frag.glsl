/* Pre-pass: world position (Roblox space) and normal for ambient occlusion; depth for the
 * surface pass that follows. */
void main()
{
  float facing = gl_FrontFacing ? 1.0 : -1.0;
  out_position = vec4(v_pos, 1.0);
  out_normal = vec4(normalize(v_nor) * facing, 1.0);
}
