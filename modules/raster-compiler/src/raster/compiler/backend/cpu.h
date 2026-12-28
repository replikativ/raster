/* Functions of the C text for a CPU (raster.compiler.backend.c). Every one is
   free of branches, so that a compiler can compute several elements at once, and
   uses only operations whose result IEEE 754 fixes, so that the numbers do not
   depend on the target. Compile without contraction (-ffp-contract=off). */
#include <math.h>
#include <stdint.h>
#include <string.h>

#define RSTR static inline __attribute__((always_inline))

RSTR float rstr_from_bits_f32(uint32_t i) { float x; memcpy(&x, &i, 4); return x; }
RSTR double rstr_from_bits_f64(uint64_t i) { double x; memcpy(&x, &i, 8); return x; }
RSTR uint32_t rstr_bits_f32(float x) { uint32_t i; memcpy(&i, &x, 4); return i; }
RSTR uint64_t rstr_bits_f64(double x) { uint64_t i; memcpy(&i, &x, 8); return i; }

/* The first operand that is a NaN, else the extremum; -0 is less than 0. Two equal
   numbers other than zeros have the same bits, which `and` and `or` keep. */
#define RSTR_EXTREMUM(NAME, T, S, LESS, BOTH) \
  RSTR T rstr_source_##NAME##_##S(T a, T b) { \
    T r = a LESS b ? a : b; \
    T e = rstr_from_bits_##S(rstr_bits_##S(a) BOTH rstr_bits_##S(b)); \
    r = a == b ? e : r; \
    return a != a ? a : r; }
RSTR_EXTREMUM(max, float, f32, >, &)
RSTR_EXTREMUM(max, double, f64, >, &)
RSTR_EXTREMUM(min, float, f32, <, |)
RSTR_EXTREMUM(min, double, f64, <, |)

/* `test ? a : b` by bits. gcc moves the computation of b behind a branch when b is
   used in a conditional expression only, and then computes one element at a time. */
RSTR float rstr_pick_f32(int test, float a, float b) {
  uint32_t m = -(uint32_t)(test != 0);
  return rstr_from_bits_f32((rstr_bits_f32(a) & m) | (rstr_bits_f32(b) & ~m)); }

/* Java's pow is a NaN where that of C is 1: 1 or -1 to the power of an infinity, and
   1 to that of a NaN. */
RSTR double rstr_pow_f64(double x, double y) {
  return y != y || (fabs(x) == 1.0 && fabs(y) == INFINITY) ? y - y : pow(x, y); }
RSTR float rstr_pow_f32(float x, float y) { return (float)rstr_pow_f64(x, y); }

/* exp and log of a float, computed in double. The result is StrictMath's rounded to
   float, for every argument (`raster.compiler.native-test`). The coefficients are those
   that design/v0.3/float_math.py prints. */

/* e^x = 2^k e^r with |r| <= ln2/2, and e^r = 1 + r + r^2 q(r). Adding 1.5 * 2^52 rounds
   to an integer, which is then in the low bits. Beyond 160 the result is 0 or infinite. */
RSTR float rstr_exp_f32(float x) {
  double z = x;
  z = z < -160.0 ? -160.0 : z;
  z = z > 160.0 ? 160.0 : z;
  double k = z * 0x1.71547652b82fep+0 + 0x1.8p52;
  uint64_t scale = (rstr_bits_f64(k) + 1023) << 52;
  k -= 0x1.8p52;
  double r = z - k * 0x1.62e42fefa39efp-1;
  double q = ((((((((0x1.2880411bad1aap-22 * r + 0x1.72c72ca338dfp-19) * r + 0x1.a019c9a5652d3p-16)
      * r + 0x1.a019ada3609f3p-13) * r + 0x1.6c16c1738ff55p-10) * r + 0x1.1111111c478ebp-7)
      * r + 0x1.5555555554cb7p-5) * r + 0x1.5555555553b78p-3) * r + 0x1.p-1);
  return (float)((1.0 + (r + r * r * q)) * rstr_from_bits_f64(scale)); }

/* x = 2^k m with sqrt(1/2) <= m < sqrt(2), and log m = 2s + s^3 g(s^2), s = (m-1)/(m+1).
   ln2 is the sum of two numbers, of which the first has trailing zeros, so that k
   times it is exact. A subnormal float is a normal double. */
RSTR float rstr_log_f32(float x) {
  uint64_t b = rstr_bits_f64(x), e = (b - 0x3fe6a09e667f3bcdULL) & 0xfff0000000000000ULL;
  double m = rstr_from_bits_f64(b - e);
  /* The exponent as a double: 12 bits with a sign, by way of the low bits of a double. */
  double k = rstr_from_bits_f64((e >> 52) ^ 0x4338000000000800ULL) - 0x1.80000000008p52;
  double f = m - 1.0, s = f / (2.0 + f), w = s * s;
  double g = (((((((0x1.0c04595972ab8p-3 * w + 0x1.0fbe83c2cbcf3p-3) * w + 0x1.3b1c360763b8ap-3)
      * w + 0x1.745cf901605f7p-3) * w + 0x1.c71c720160b47p-3) * w + 0x1.2492492476c87p-2)
      * w + 0x1.9999999999a38p-2) * w + 0x1.5555555555555p-1);
  float r = (float)(k * 0x1.62e42fefa38p-1 + (2.0 * s + (s * (w * g) + k * 0x1.ef35793c7673p-45)));
  r = rstr_pick_f32(x == 0.0f, -INFINITY, r);
  r = rstr_pick_f32(x < 0.0f, NAN, r);
  return rstr_pick_f32(!(x < INFINITY), x, r); }
