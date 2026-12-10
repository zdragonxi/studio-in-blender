/* Mesh vertices in Blender space -> clip space, with the shading vectors in Roblox space
 * (Roblox (x, y, z) = Blender (-x, z, y): Blender's front -Y is Roblox's front -Z; 1 Blender unit = 1 stud). */
void main()
{
  vec4 wb = obj.model * vec4(pos, 1.0);
  vec3 nb = normalize(mat3(obj.normalMatrix) * nor);
  vec3 tb = mat3(obj.model) * tng.xyz;
  v_pos = vec3(-wb.x, wb.z, wb.y);
  v_nor = vec3(-nb.x, nb.z, nb.y);
  v_tan = vec4(-tb.x, tb.z, tb.y, tng.w);
  v_uv = uv;
  gl_Position = frame.viewProj * wb;
}
