/* Sun / moon image: radiance = (texel * colour)^2 * brightness; colour.a = CelestialBodiesShown. */
void main()
{
  vec4 c = texture(bodyImage, uv) * body.color;
  vec3 radiance = c.rgb * c.rgb * body.params.y;
  out_color = vec4(encode_scene(radiance, body.params.x, body.params.z) * c.a, 1.0);
}
