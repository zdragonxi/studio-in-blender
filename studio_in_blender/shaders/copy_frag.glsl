/* Copy a 2D image into the bound target texel for texel (row 0 = texel row 0). */
void main()
{
  out_color = texelFetch(sourceImage, ivec2(gl_FragCoord.xy), 0);
}
