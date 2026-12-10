/* Linear depth for the sun rays: sky = 1, geometry = min(viewDepth * 0.002, 0.998). */
void main()
{
  vec4 p = texelFetch(positionMap, ivec2(gl_FragCoord.xy), 0);
  float z = dot(p.xyz - rays.cameraPos.xyz, rays.viewDir.xyz);
  out_color = vec4(p.w < 0.5 ? 1.0 : min(z * 0.002, 0.998));
}
