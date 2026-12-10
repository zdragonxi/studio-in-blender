/* Sun shadow casters: orthographic view along the light. The depth maps to [0, 1] over a span of
 * 2 r + 64 studs centred on the cascade. It is passed unclamped, so very large triangles (the
 * Baseplate) keep their exact depth inside the map; whatever lies outside the span is clipped. */
void main()
{
  vec4 wb = obj.model * vec4(pos, 1.0);
  vec3 p = vec3(-wb.x, wb.z, wb.y) - caster.center.xyz;
  float r = caster.center.w;
  depth01 = (dot(p, caster.fwd.xyz) + r + 32.0) / (2.0 * r + 64.0);
  gl_Position = vec4(dot(p, caster.right.xyz) / r, dot(p, caster.up.xyz) / r, depth01 * 2.0 - 1.0, 1.0);
}
