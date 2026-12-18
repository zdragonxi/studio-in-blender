/* Sun shadow casters with an alpha cut-out: evsm_caster_vert plus the texture coordinate. */
void main()
{
  vec4 wb = obj.model * vec4(pos, 1.0);
  vec3 p = vec3(-wb.x, wb.z, wb.y) - caster.center.xyz;
  float r = caster.center.w;
  depth01 = (dot(p, caster.fwd.xyz) + r + 32.0) / (2.0 * r + 64.0);
  v_uv = uv;
  gl_Position = vec4(dot(p, caster.right.xyz) / r, dot(p, caster.up.xyz) / r, depth01 * 2.0 - 1.0, 1.0);
}
