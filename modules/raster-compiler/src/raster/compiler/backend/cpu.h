/* The C text for a CPU (raster.compiler.backend.c) begins with this and functions.h.
   Compile without contraction (-ffp-contract=off). */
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

/* Java's pow is a NaN where that of C is 1: 1 or -1 to the power of an infinity, and
   1 to that of a NaN. */
RSTR double rstr_pow_f64(double x, double y) {
  return y != y || (fabs(x) == 1.0 && fabs(y) == INFINITY) ? y - y : pow(x, y); }
RSTR float rstr_pow_f32(float x, float y) { return (float)rstr_pow_f64(x, y); }
