# Where Raster inlines calls

## Current implementation

* Clojure host expansion can replace a call with its Var's inline form
  before the checker sees it. Separately, the B1 walker selects a typed
  method. A selected `.invk` still has a call boundary.
* The inherited [scalar pass](../../src/raster/compiler/passes/scalar/inline.clj)
  substitutes walked forms. `lower-to-ad-primitives` expands composite calls
  in bindings. [Reverse AD](../../src/raster/ad/reverse.clj) also normalizes to
  ANF and repeats expansion, preserving calls with their own derivative rules.
  `expand-for-backends` also descends into nested invocations. See the
  [pipeline](../../src/raster/compiler/pipeline.clj) for consumers and the
  separate Wasm expansion budget. The [GPU C emitter](../../src/raster/compiler/backend/gpu/c_emit.clj)
  has another local `try-inline-deftm`.
* The [JVM emitter](../../modules/raster-core/src/raster/compiler/backend/jvm/bytecode.clj)
  can compile referenced methods into the same class and emit `invokestatic`.
  In a lazily compiled method it does so for scalar operations
  (`intrinsics/operation?`); other methods are called through their receivers.
  HotSpot may inline those calls after profiling. The lazy typed compiler
  considers helper extraction for a leading let containing recognized parallel
  forms in its initializers or body above an estimated 280 bytes in total.
  It extracts the parallel forms and leaves scalar work in the main method.
  The generic [split-for-c2](../../modules/raster-core/src/raster/compiler/backend/jvm/split.clj)
  partitioner has no production caller. The emitter uses its estimator and threshold.
* The AOT [closure pass](../../src/raster/compiler/core/closure.clj)
  hoists substantial bindings into helpers and can further outline large bodies
  and the orchestrator (threshold 6000, target 2500 estimated bytes).
  These are code layout decisions. On the local JDK 25 the default
  MaxInlineSize and FreqInlineSize are 35 and 325 bytes. Neither guarantees
  inlining. Inspect final class files and JIT decisions to evaluate a speed claim.

## Differential case

Run from the root with the [Phase A environment](phase-a.md#running-the-probes).

```sh
raster_probe "$ref" design/v0.3/inlining_probe.clj
(cd modules/raster-core && clojure -Srepro -M:test -n raster.compiler.core.checked-jvm-test)
```

A Double identity helper with a declared Float result rounds 16777217 to
16777216. Widening its result back to Double cannot recover the lost bit.
The inherited resolver returns a tag alongside the body. Substitution can
consume the tag for type propagation while losing the executable conversion.
The [probe](inlining_probe.clj) compares direct execution, unsimplified
bytecode, each expansion and reverse AD. It also reports signed zero, overflow
and NaN. This is a characterization of inherited behavior, outside the jar.

Observed on JDK 25 at 4cd98035 for input 16777217. The same failing paths
return Double/MAX_VALUE on overflow where the direct call gives +Infinity.

| Caller | Original JVM | Pre-AD pass alone | Backend expansion | Reverse primal |
| --- | ---: | ---: | ---: | ---: |
| Let-bound call | 16777216 | 16777217 | 16777217 | 16777217 |
| Nested call | 16777216 | 16777216 | 16777217 | 16777217 |

The isolated pre-AD pass leaves the nested call intact. The full reverse
pipeline also normalizes bindings, exposing that call to expansion.

## B2 experiment

[prepare-inline](../../modules/raster-core/test/raster/compiler/core/checked_jvm.clj) accepts one explicit backing Var to
expand at all matching sites, one level. It uses the same checked import,
ABI adaptation and exact method selection as the caller. Each copy has fresh
slots and call sites. A block supplies the value, a local loop binds arguments
and owns method recursion, and every exiting path keeps its ABI conversions.
The original call site becomes a guard after its arguments. An untaken branch
does no work. A stale guard terminates execution without retry. The reference
interpreter retains the original calls. The JVM experiment runs the rewritten IR.

The [cases](../../modules/raster-core/test/raster/compiler/core/checked_jvm_test.clj) check repeated sites, loops, exact rounding,
guard ordering and stale definitions. This does not enable automatic expansion
or change deployed AD. The prototype still pays for guards and linked calls.

Before migration, exercise the same boundary through JVP and VJP, including
the input tangent carrier, fan-out and rounding before accumulation. An identity
derivative for a floating conversion is an explicit AD convention. It does not
permit erasing the primal conversion. Keeping all Float calls opaque blocked
an inherited reverse transformation. A checked Clojure float cast threw on
overflow. An experimental unchecked-float wrapper with the existing float
adjoint passed the small reverse case but lacks evidence across emitters.
Keep one owner for result adaptation. Allow an AD pass to request expansion
of a composite method, then let each backend choose layout independently.
