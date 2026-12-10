/* Final pass: decode the scene target, apply the tonemapper and the colour matrix.
 *
 * Tonemapper (ColorGradingEffect.TonemapperPreset):
 *   T(x) = s * x (a x + b) / (x (a x + c) + d)
 *   Default: a 0.30, b 0.40, c 0.38, d 0.12, s 1.  Retro: a 0.88, b 0.16, c 1.34, d 0.028, s 2.18.
 * Bloom and SunRays are added to the decoded radiance before the tonemapper.
 * Output: display values, or (`post.mode.x` > 0.5) their sRGB-decoded values. Blender applies
 * the scene's view transform to whatever the engine draws, so with the Standard view the
 * decoded values reach the screen as exactly T(x). */
void main()
{
  vec3 x = decode_scene(texelFetch(sceneColor, ivec2(gl_FragCoord.xy), 0).rgb);
  vec2 uv = gl_FragCoord.xy / vec2(textureSize(sceneColor, 0));
  if (post.mode.y > 0.5) {
    x += texture(bloomTex, uv).rgb;                       /* Bloom (already x Intensity) */
  }
  if (post.mode.z > 0.5) {
    x += texture(raysTex, uv).rgb * post.mode.w;          /* SunRays x 2^ExposureCompensation */
  }
  vec4 k = post.curve;
  vec3 t = (x * (k.x * x + k.y)) / (x * (k.x * x + k.z) + k.w) * post.curveScale.x;
  vec3 display = vec3(dot(t, post.matrixR.xyz) + post.matrixR.w,
                      dot(t, post.matrixG.xyz) + post.matrixG.w,
                      dot(t, post.matrixB.xyz) + post.matrixB.w);
  out_color = vec4(post.mode.x > 0.5 ? srgb_to_linear(clamp(display, 0.0, 1.0)) : display, 1.0);
}
