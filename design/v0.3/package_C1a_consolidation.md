# Package C1a: consolidation

Started 2026-12-25 at `f747da92`, after the Codex review of 2026-12-21.
Feature work (C1 slices 3–4, C3, D) waits until this package passes.
It serves the [north star](spec_03.md#north-star-what-the-02-compiler-does):
the inherited families stay on the C1 roadmap unchanged.

## Findings

Confirmed means reproduced by a second party on JDK 25.

| # | Finding | State |
| --- | --- | --- |
| 1 | Fusion changes which aliased calls are accepted, in both directions | **Closed** 2026-12-25 (step 2) |
| 2 | An alias of a literal (`(let [a 0.1 h a] …)`) or a shared literal term computes in `double` where the literal itself computes in `float` | Confirmed |
| 3 | A `float` use of a carry through a literal term leaves the carry `double` | Confirmed |
| 4 | A compiled staged function keeps old code after redefinition, silently | Confirmed |
| 5 | Dead-equation removal hides a failure the interpreter raises (`raster.math/round`, whose result carrier is `long`) | Confirmed |
| 6 | A size named `i`, `s0`, `p0` or `d0` collides with generated names in fusion, JVP or VJP; inputs named `a.b` or `&` crash JVM compilation | Confirmed |
| 7 | A constant extent of 2³¹ compiles and fails on call | Confirmed |
| 8 | Forward AD of an operation with a literal gives NaN at infinity (`0 * ##Inf`) where reverse gives the derivative | Confirmed |
| 9 | Decimal literals over integer arrays give zeros, a second `reduce!` accumulator is dropped, and unequal lengths are truncated, in the lazy JIT and `compile-aot` | Confirmed |
| 10 | A fold result captured by a later loop can reach a hoisted helper as an `Object` parameter (47 of 150 random programs). Results are right; the cost is not measured | Found by the generator |

Recorded for D3, in experiments no module uses yet (Codex): a failed page
copy leaks its lease, a copy accepts a range outside its lease (current
callers pass exact ranges), generated index arithmetic overflows at 2³¹
elements, and pool exclusivity fails for the ids `false` and `nil`.

Not a defect: the tangent of `1e308 / x` overflows in an intermediate at
`x = 1e100`. Derivative rules are evaluated in the carrier as written.

## Steps

| Step | Content | Done when |
| --- | --- | --- |
| 1 (done) | Every finding above is an executable claim. A generator compares interpreter, unfused and fused execution, with shared arrays and failures | The claims run in the port gate; a fixed one cannot regress |
| 2 (done) | A destination shares storage with no other input | Finding 1 closed; generator clean |
| 3 | Prototype: one forward literal pass before type checking, from parameter annotations and the dispatch tables, that writes explicit conversions | TypedClojure checks the result without the invoke override and the fold round trip; `nn/softmax` and `nn/cross-entropy` check at `float`; the walker can consume the same output |
| 4 | Adopt it, or decide between a TypedClojure extension point and a fork | Findings 2, 3 and 9 closed; `stage`'s model of the walker deleted |
| 5 | Validation before rewriting, reserved names, extent range, structural zeros in JVP, the redefinition contract | Findings 4 to 8 and 10 closed |
| 6 | One softmax and cross-entropy training step at `float`: gradients and an in-place update through frontend, V2, AD, fusion and storage | Equal to an independent reference within a stated bound; time and bytes per call reported beside 0.2 |

Steps 1 and 2, 2026-12-25: open findings are pinned in
`raster.compiler.open-defects-test` and
`raster.compiler.core.open-defects-test`, each with today's and the
required result. `raster.compiler.passes.differential-test` runs 150
random programs at extents 0, 1 and 5 through the interpreter and the
unfused and fused compiled forms, with `x` and `y` distinct, shared and of
different length. Against the previous alias guard it fails 396
assertions. It does not yet generate gather, scatter-add, mixed carriers,
AD or operations that can fail. Port gate: compiler 315 tests / 13,744
assertions, core 264 / 3,779.

Each step is reviewed by the other model family before the next starts.

## What this narrows against 0.2

| Rule | Refused or changed | Write instead |
| --- | --- | --- |
| Destinations are exclusive | `axpy` into `y` called with `x` and `y` the same array | A program with that array as one input |
| Literals flow forward | `(n/+ 0.1 0.2)` at `float` may differ in the last bit | `(n/+ (n/to-float 0.1) 0.2)` |
