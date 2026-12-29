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

#ifdef RSTR_VECTOR
/* Vectors of so many bytes: rstr_v_T, with a load and a store at any place, one number in all lanes, and x * y + z rounded once.
   The arithmetic of C holds for each lane. */
#define RSTR_VECTORS(T, FMA) \
  typedef T rstr_v_##T __attribute__((vector_size(RSTR_VECTOR))); \
  typedef T rstr_u_##T __attribute__((vector_size(RSTR_VECTOR), aligned(sizeof(T)), may_alias)); \
  RSTR rstr_v_##T rstr_load_##T(const T* p) { return *(const rstr_u_##T*)p; } \
  RSTR void rstr_store_##T(T* p, rstr_v_##T x) { *(rstr_u_##T*)p = x; } \
  RSTR rstr_v_##T rstr_all_##T(T x) { return x - (rstr_v_##T){}; } \
  RSTR rstr_v_##T rstr_fma_##T(rstr_v_##T x, rstr_v_##T y, rstr_v_##T z) { return FMA; }
#define RSTR_LANES(T, F) ({ rstr_v_##T r; for (int i = 0; i < RSTR_VECTOR / (int)sizeof(T); ++i) r[i] = F(x[i], y[i], z[i]); r; })
/* Not every compiler finds the instruction in a loop over the lanes. */
#if __has_builtin(__builtin_elementwise_fma)
RSTR_VECTORS(float, __builtin_elementwise_fma(x, y, z))
RSTR_VECTORS(double, __builtin_elementwise_fma(x, y, z))
#elif defined(__FMA__) && RSTR_VECTOR == 32
RSTR_VECTORS(float, __builtin_ia32_vfmaddps256(x, y, z))
RSTR_VECTORS(double, __builtin_ia32_vfmaddpd256(x, y, z))
#else
RSTR_VECTORS(float, RSTR_LANES(float, fmaf))
RSTR_VECTORS(double, RSTR_LANES(double, fma))
#endif
#endif
