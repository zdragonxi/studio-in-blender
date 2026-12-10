/* Full-screen triangle pair. `ndc` is the clip-space position of the pixel. */
void main()
{
  ndc = pos;
  gl_Position = vec4(pos, 0.0, 1.0);
}
