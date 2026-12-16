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
