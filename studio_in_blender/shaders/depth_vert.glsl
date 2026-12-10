/* Depth-only geometry (shadow casters, depth / normal pre-pass). */
void main()
{
  vec4 wb = obj.model * vec4(pos, 1.0);
  vec3 nb = normalize(mat3(obj.normalMatrix) * nor);
  v_pos = vec3(-wb.x, wb.z, wb.y);
  v_nor = vec3(-nb.x, nb.z, nb.y);
  gl_Position = dpass.viewProj * wb;
}
