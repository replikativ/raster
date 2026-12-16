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

The [B2 prototype](checked_frontend.clj) treats a declared result as a
boundary obligation. It keeps matching returns unchanged. For a different
carrier it emits a call to raster.types.promote/convert on that exit,
using the target type token. The ordinary selector must agree with the
exact registered method and its declared result. Token changes invalidate
the compiled call. A Long to Double conversion is available. A generic
Number fallback is insufficient evidence for Double to Long, so B2
declines that case. This experiment does not change all deftm returns.

The audit of 286 retained methods checked all 81 math methods and 187 of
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
* Conversions include integral, fractional and out-of-range inputs. Signed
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

For a Float32 and an Int64, the applicable Number method of n/+ promotes
the pair to Float32. Selecting the first overload reachable via independent
casts previously gave Float64 inside a typed caller. Adding one to 16777216
then produced 16777217 instead of 16777216. The compiler now honors
applicable methods before searching for conversions. A user-defined
Number method may do anything, including ignoring promotion entirely.

The legacy compiler still searches for implicit casts when no applicable
method exists. The corpus makes no equivalence claim for that case. Before
expanding that behavior, specify whether the generic explicitly admits
conversion and require ordinary calls and specialized calls to agree on
failure as well as success. The current corpus also leaves aliasing,
user-defined promotion rules and changes to definitions after compilation
outside its coverage.

### Open counterexample for missing methods

Reproduce in the core REPL after requiring deftm and raster.numeric.

```clojure
(deftm only [x :- Double y :- Double] :- Double (+ x y))
(deftm wrap [x :- Float y :- Double] (only x y))
(only (float 1) 2.0) ; throws, no matching method
(wrap (float 1) 2.0) ; returns 3.0
```

The equivalent Julia method `only64(x::Float64,y::Float64) = x + y`
rejects the mixed tuple. The discrepancy is outside the 80 passing or
explicitly classified rows. The typed caller gets a synthetic conversion
from try-promote-tags. The walker emits casts, and forward AD coverage
uses the resulting tuple to check nested carrier methods. In particular,
the promoted-safe example in carrier_tuple_test.clj relies on this behavior.

Proposed policy for the next iteration is to make the default missing
method fail consistently. Move intentional promotions into explicit
method bodies or a single conversion policy shared by dispatch,
specialization and AD. A method taking Float64 alone cannot establish
that its caller intends to coerce other numbers. Preserve the AD tests
for correct carrier tracking with explicitly converted arguments.
