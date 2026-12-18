/* As in Studio: texels under 0.252 alpha (caster.fwd.w) cast no sun shadow, so a leaf card's
 * shadow has the shape of its leaves. */
void main()
{
  if (texture(baseTex, v_uv).a < caster.fwd.w) {
    discard;
  }
  out_color = vec4(clamp(depth01, 0.0, 1.0), 0.0, 0.0, 1.0);
}
