/* Sun and moon: a camera-facing quad 2700 studs away, positioned on the CPU (sky.py). */
void main()
{
  uv = texcoord;
  vec4 clip = body.viewProj * vec4(pos, 1.0);
  clip.z = 0.0;
  gl_Position = clip;
}
