/* Prefiltered environment: one face of mip k of the chain, from mip k-1.
 *
 * 32-sample GGX around the texel direction N (view = normal = N), roughness r = k / 5,
 * alpha = r^2, the sample set i = 0..31 with xi = radical inverse of i (base 2) and
 * phi = i * 2 pi / 32, weight = saturate(N.L). The source is read at lod 5 r - 1 = k - 1, so
 * each mip filters the previous one (a chained filter). */

float radical_inverse(uint i)
{
  return float(bitfieldReverse(i)) * 2.3283064365386963e-10; /* / 2^32 */
}

void main()
{
  vec3 N = normalize(conv.face[0].xyz * ndc.x + conv.face[1].xyz * ndc.y + conv.face[2].xyz);
  float r = conv.params.x;
  float a2m1 = r * r * r * r - 1.0;
  vec3 up = abs(N.z) < 0.999 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
  vec3 T = normalize(cross(up, N));
  vec3 B = cross(N, T);
  vec3 sum = vec3(0.0);
  float wsum = 0.0;
  for (uint i = 0u; i < 32u; i++) {
    float xi = radical_inverse(i);
    float cos_t = sqrt((1.0 - xi) / (1.0 + a2m1 * xi));
    float sin_t = sqrt(1.0 - cos_t * cos_t);
    float phi = float(i) * (6.283185307179586 / 32.0);
    vec3 H = T * (sin_t * cos(phi)) + B * (sin_t * sin(phi)) + N * cos_t;
    vec3 L = 2.0 * dot(N, H) * H - N;
    float w = clamp(dot(N, L), 0.0, 1.0);
    /* Base level with zero gradients: textureLod on a cube does not translate to Metal in Blender. */
    sum += textureGrad(sourceCube, L, vec3(0.0), vec3(0.0)).rgb * w;
    wsum += w;
  }
  vec3 c = sum / wsum;
  out_color = vec4(conv.params.y > 0.5 ? quantize_r11g11b10(c, conv.params.y) : c, 1.0);
}
