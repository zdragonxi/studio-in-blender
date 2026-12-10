/* Shared helpers. */

/* The scene colour target stores sqrt(radiance * exposure), clamped to [0, 1]: radiance up to
 * 4 / exposure survives, anything brighter is clipped before post-processing. With
 * `quantize10` the value is rounded to the 10 bits per channel of the original target. */
vec3 encode_scene(vec3 radiance, float exposure, float quantize10)
{
  vec3 e = sqrt(clamp(radiance * exposure, vec3(0.0), vec3(1.0)));
  return quantize10 > 0.5 ? floor(e * 1023.0 + 0.5) / 1023.0 : e;
}

vec3 decode_scene(vec3 e)
{
  return e * e * 4.0;
}

vec3 srgb_to_linear(vec3 c)
{
  return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c));
}

/* Round half to even, exactly as GLSL roundEven (which Metal lacks). v - floor(v) and
 * mod(f, 2) are exact in float, so this matches it bit for bit, signed zero included. */
float round_even(float v)
{
  float f = floor(v);
  float d = v - f;
  float r = d > 0.5 ? f + 1.0 : (d < 0.5 ? f : f + mod(f, 2.0));
  return (r == 0.0 && v < 0.0) ? -0.0 : r;   /* roundEven keeps the sign of a zero result */
}

/* Round to the unsigned small-float formats of an R11G11B10 target (6, 6, 5 mantissa bits,
 * 5-bit exponent). */
float quantize_small_float(float x, float mbits, float toward_zero)
{
  x = clamp(x, 0.0, 65024.0);
  if (x <= 0.0) {
    return 0.0;
  }
  float e = max(floor(log2(x)), -14.0);
  float q = exp2(e - mbits);
  return (toward_zero > 0.5 ? floor(x / q) : round_even(x / q)) * q;
}

/* mode 1 = round to nearest even, 2 = round toward zero */
vec3 quantize_r11g11b10(vec3 c, float mode)
{
  float z = mode > 1.5 ? 1.0 : 0.0;
  return vec3(quantize_small_float(c.r, 6.0, z), quantize_small_float(c.g, 6.0, z), quantize_small_float(c.b, 5.0, z));
}
