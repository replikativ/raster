# Porting scalar methods between Julia and Raster 0.3

Start by matching the methods called, including their result types and
failure cases. The following pair implements floating division on Int64 inputs.

```julia
f(x::Int64, y::Int64)::Float64 = x / y
```

```clojure
(require '[raster.core :refer [deftm]] '[raster.numeric :as n])
(deftm f [x :- Long y :- Long] :- Double (n// x y))
```

Use Integer for Int32, Long for Int64, Float for Float32 and Double for
Float64. Use explicit widths when porting Julia Int. Clojure literals such
as 3 are typically Long. Use (int 3) to exercise the Integer method.

## Dispatch and specialization

The [numeric hierarchy](../../src/raster/types/number_types.clj) registers
logical membership for JVM classes. A Long belongs to Signed even though
the JVM class cannot implement a newly declared interface. A method on
Signed can therefore accept that Long using an Object carrier. Preserve
the logical signature for selection. Never cast the value to the marker.

For method families containing abstract dispatch interfaces, runtime and
specialization use the [same relation](../../modules/raster-core/src/raster/compiler/core/applicability.clj).
Prefer direct matches over widening, then discard methods dominated by
a narrower applicable tuple. Incomparable candidates retain Raster priority.
Add a method at the intersection if a port depends on the choice. Julia
ambiguity diagnostics and the full Julia parametric type system remain
outside this guarantee. Numeric widening also has its own ordering so an
Integer pair reaches the Integer method before a Long overload.

Promotion determines a common domain. Conversion produces a value in a
specified domain. Neither operation adds subtype edges. Keep structured
values such as defvalue instances independent of their JVM representation.
When porting arrays, check indexing and layout separately. Julia's usual
one-based column-major indexing needs explicit adaptation for JVM arrays.

## Arithmetic changes on this branch

* For equal-width Integer or Long pairs, n// now returns Double even when
  the quotient is integral. The former integer result could discard the
  fraction. Floating division by zero gives infinity or NaN.
* Use n/quot for Julia div. It truncates toward zero in the original
  width and throws ArithmeticException on zero or minimum divided by -1.
  Never implement it by converting the floating quotient back to an integer.
  Even division by one loses integer precision above 2^53 for some values.
* Integer addition wraps. Long addition still uses checked Clojure addition.
  Julia code relying on wrapping Int64 arithmetic needs explicit attention.
  Core Clojure arithmetic is unchanged.
* TypedClojure gets Raster operator signatures from method declarations.
  For a reducible binary generic without higher arities, A,B → R and
  R,B → R justify a left fold over further B arguments for concrete
  primitive signatures. This gives no permission to reassociate or to
  fold literals using the corresponding Clojure core operator.

## Declared results in the experimental checked frontend

The [B2 prototype](../../modules/raster-core/src/raster/compiler/core/checked.clj) treats a declared result as a
boundary obligation. It keeps matching returns unchanged. For a different
carrier it emits a call to raster.types.promote/convert on that exit,
using the target type token. The ordinary selector must agree with the
exact registered method and its declared result. Token changes invalidate
the compiled call. A Long to Double conversion is available. A generic
Number fallback is insufficient evidence for Double to Long, so B2
declines that case. This experiment does not change all deftm returns.

The initial audit of 286 retained methods preceded the mixed arithmetic
changes. It checked all 81 math methods and 187 of
205 numeric methods. Of those 187, 22 still lack matching inferred and
declared result tags. Inspect the conversion semantics before extending
coverage. A type mismatch alone cannot authorize a cast.

## Reproduce the division check

From the repository root with Julia 1.11.6 and JDK 25, run

```sh
mkdir -p .internal
julia --startup-file=no design/v0.3/division_oracle.jl > .internal/division.edn
(cd modules/raster-core && clojure -Srepro -M ../../design/v0.3/division_probe.clj ../../.internal/division.edn)
```

The oracle checks 133 same-width input pairs, including signed extrema,
zeros and values around 2^53. Compare raw Float64 bits, integer widths and
values, and division errors through ordinary and nested typed calls.
The fixture does not establish mixed-width, GPU or general Julia parity.

## Differential corpus

Run `bash design/v0.3/port_matrix.sh` at the repository root with JDK 25
and the Clojure CLI. Set JULIA to the executable path if needed. It generates
fresh EDN using Julia, runs the port corpus and repeats the division check
in the isolated core module. Julia is only a test dependency.

The [oracle](port_oracle.jl) and [probe](port_probe.clj) exercise these boundaries.

* All 16 ordered pairs of Int32, Int64, Float32 and Float64 exercise multiple
  dispatch, addition and the first component of promotion. Reverse pairs
  cover the other component. Four more additions cross the Float32 integer
  precision boundary.
* Conversions include integral, fractional and out-of-range inputs.
  A missing method and an explicitly converted call test dispatch failure. Signed
  addition crosses the maximum of each integer width.
* A Point uses defvalue field access and a squared norm. The stock fallback
  uses deftype with lookup and value semantics. The preview backend can use
  a JVM value class. This test checks results, without assuming flat storage.
* A parametric sum of squares uses empty, singleton and nonempty Float32
  and Float64 arrays, including a reduction sensitive to accumulation order.

The probe checks ordinary calls against calls inside concrete deftm methods.
These sites may retain dynamic dispatch. For the parametric reduction it
compares lazy JIT with explicit compile-aot. It repeats the rows backwards
in the same process to exercise warmed dispatch. Five rows pin known
differences on both sides. Julia rejects the ambiguous tuple while Raster
uses priority, Julia wraps Int64 addition while Raster throws, and three
inexact Float64 to Int64 conversions use JVM truncation or saturation
in Raster. Changes on either side require revisiting these expectations.

### Dispatch before conversion

The compiler selects methods on the supplied argument tuple. The same
JVM widening and logical membership rules apply at runtime. Existing
parametric specialization and contextual literal typing are separate
steps. A missing overload no longer triggers a compiler search for casts.

```clojure
(deftm only [x :- Double y :- Double] :- Double (+ x y))
(deftm wrap [x :- Float y :- Double] (only x y))
(deftm converted [x :- Float y :- Double] (only (double x) y))

(only (float 1) 2.0)      ;; no matching method
(wrap (float 1) 2.0)      ;; same failure
(converted (float 1) 2.0) ;; 3.0
```

Before this change, wrap silently succeeded. A similar error arose when
the compiler substituted a binary fold after a declared three-argument
method rejected the tuple. A reducible generic now folds only when the
requested arity is absent and a binary method family exists.

The same rule applies during forward AD. Check nested methods against
the actual argument tuple after source conversions. A Float operand
cannot stand in for a required Double. The carrier tests check both a
safe differentiated path and one that would lose a derivative.

### Mixed arithmetic in the library

Adding one to Float32(16777216) must round to Float32(16777216). Searching
independently for casts to available overloads previously gave Float64
and 16777217. A Number method can implement arbitrary semantics, so the
compiler cannot assume it always promotes. Keeping the generic fallback
alone also left runtime dispatch inside compiled normalization kernels.

Raster therefore defines concrete mixed methods for built-in primitive
arithmetic in raster.numeric. A private declaration macro covers the 12
ordered mixed pairs of int, long, float and double for four binary operations.
It generates 48 methods, replacing eight handwritten ones. The promotion rule
chooses the input domain. The homogeneous method declares the result, which
can differ from that domain for integer division. Missing evidence fails
at declaration time. The resulting bodies explicitly convert their operands
and call the homogeneous method. Dispatch, checking, inlining and AD can
therefore inspect ordinary code.

The cost is additional registrations and a deliberate restriction on later
changes. A concrete method takes precedence over subsequent changes to
fallback promotion rules. Custom types retain the extensible fallback.
Measure registration cost before extending this finite set to more types.

This corpus leaves aliasing, redefinition after compilation and user-defined
promotion rules outside its coverage.

## Dynamic dispatch cost

From the root, run the [dispatch probe](dispatch_cost.clj) in a fresh process.

```sh
clojure -Srepro -J--add-modules=jdk.incubator.vector -J-Xss8m -M design/v0.3/dispatch_cost.clj
```

The probe passes the multiplication generic as a function and repeats
the same Long pair before and after loading raster.sym.core. Adding
abstract methods used to force a scan of the entire arity table. The
dispatcher now indexes unique exact class tuples in those tables. The
index holds positions in the immutable method vector, so JIT replacement
can change a target without leaving behind an obsolete implementation.
Registration rebuilds the index. Duplicate tuples, nil, widened arguments
and tables containing shape constraints retain the full selector. Neither
selected subtypes nor failed lookups are cached.

Signed JVM byte multiplication has a separate contract. A Byte pair
widens to Long before accumulation. This makes the product width explicit
even when loading symbolic methods would otherwise change selection
between an Integer overload and the Number fallback. It does not specify
the width of a later kernel accumulator or the Int8 value type.

## Compiled contraction cost

Run the [linear probe](contraction_cost.clj) in a fresh process at the root.

```sh
clojure -Srepro -J--add-modules=jdk.incubator.vector -J--enable-native-access=ALL-UNNAMED \
  -J-Xss8m -M design/v0.3/contraction_cost.clj
```

The 4 × 8 input and 16 × 8 weight matrix require 512 products. The
typed contraction projected a bare + into CPU code, where raster.dl.nn
refers to raster.numeric/+. Capturing the operator in that namespace
caused a dynamic call for every accumulation. The shared contract IR now
defines the default as clojure.core/+. Both the fallback macro and
scheduled lowering preserve that identity. Explicit combiners keep their
source meaning.

On JDK 25 with symbolic methods loaded, comparison against 99d251e2
gave the following medians of five 25-call batches after ten warmup
calls. Allocation is current-thread JVM allocation, including the
returned array. The trace is collected outside the timed loop.

| CPU linear | Generic additions | Time per call | Bytes per call |
| --- | ---: | ---: | ---: |
| Float64 before | 512 | 5.017 ms | 3,966,994 |
| Float64 after | 0 | 0.062 ms | 2,066 |
| Float32 before | 512 | 5.333 ms | 3,962,642 |
| Float32 after | 0 | 0.057 ms | 1,810 |

This isolates a small generated CPU loop. Compilation is excluded and
JVM warmup affects individual batches. No claim follows about BLAS,
GPU execution or end-to-end training. Other compiled helpers still emit
Object parameter diagnostics. Establish presence as well as scalar type
before changing their calling conventions.
