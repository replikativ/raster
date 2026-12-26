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
| 3 (done, reviewed) | Prototype: one forward literal pass before type checking, from parameter annotations and the dispatch tables, that writes explicit conversions | TypedClojure checks the result without the invoke override and the fold round trip; `nn/softmax` and `nn/cross-entropy` check at `float`; the walker can consume the same output |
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

Step 3, 2026-12-25: adopt with changes. The prototype is a pass from
source to source, in front of the type checker. It is 445 lines, not the
small pass this page expected: about 110 are the rule, 190 are forms and
scope, 145 look up facts. It is scratch code and not in the tree.

* 97 methods, 145 method and carrier rows, with every other literal
  mechanism of the checked route switched off. Of the 134 rows with a
  value, 111 equal a hand-written reference bit for bit, none differs, and
  23 decline for reasons that are not literals. Today it is 95 equal,
  3 wrong and 36 declined. No row that stages today is lost. The table was
  reproduced independently, and seven further programs agree with it. One
  of them, a carry of literals only, is a new silent error of today's route.
* `nn/cross-entropy` checks at `float`. It then declines at its selection,
  and `nn/softmax` at a seed that is a call. Both belong to C1.
* Every generic method of `raster.nn` and `raster.par` is covered, and 89 of 92 of
  `raster.dl.nn`. The other three use `product-reduce!`.
* The pass takes about 5% of the time type checking takes.
* Not tested: AD, `compile-aot`, GPU, performance, the root test suites.

Review of step 3, 2026-12-25 (other model family): keep the rule and the
forward pass, do not adopt the prototype code. It replaced a computed value
that contains a constant by the constant, so an exception or a write inside
it disappeared; it changed scopes and argument counts; it expanded macros
several times; it left `catch`, `finally` and `letfn` unconverted; and it
missed array element carriers. The planned order was wrong as well: for some
commits the checked and the lazy route would have given different numbers.
The reviewed cases are the first tests of step 4. The rule was unclear in five
places, now settled in the [numerical model](numerical-model.md#literals).

### Step 4: the literal pass

`raster.compiler.core.literals`, in `raster-core`. One function from the
source of a method and its concrete parameter types to a source in which
every number has its final type and every conversion is written. It runs
once per method and carrier, after type variables are replaced and before
type checking and walking.

1. **Expand once.** Macros are expanded to the closed core that
   `raster.compiler.ir.form` describes, with the lexical environment, before
   anything is decided. `dotimes`, `ftm`, the `raster.par` forms and the
   typed macros (`broadcast`, `reduce!`, `scan`, ...) stay. A local shadows a
   macro. The pass, the type checker and the walker read this one expansion.
2. **Decide.** Kinds flow forward through the closed core: typed, literal
   (decimal or integer), function, unknown, no value. Knowledge of forms
   comes from the form classifier, of generics from the dispatch tables, of
   fields from the type registry. Nothing names an operator. A loop or fold
   repeats the walk of its initial values, body and updates until the carry
   types stand; the expansion is not repeated.
3. **Convert in place.** A number or a name of one becomes the number at its
   carrier. A conversion of `do`, `let*` or `if` converts the tail
   expression and keeps the rest. Everything else is wrapped in a conversion
   call. Every evaluation of the source happens once and in its order.
4. **Report.** The pass returns the undecided literals with their reason. The
   checked route refuses them. A form the pass does not know is reported and
   left alone, never skipped silently.

| Slice | Content | Done when |
| --- | --- | --- |
| 4a | The pass with its tests, called by nothing | The reviewed cases, the 97 methods of the prototype table and a generator of small programs: with every literal replaced by an effect that logs and returns it, source and converted source log the same |
| 4b | One entry from source to walked code: the lazy JIT, `ftm`, `defn*`, both specializers and `compile-aot` all go through `frontend` | Done. `walk-body` has one other caller, which walks code again after AD. No result changed, except that the element specializer expands the macros of a body once instead of twice. A `float` method without a declared result computes in `double` on the JVM, as does its element specialization. 4c changes both together |
| 4c | The switch, one commit: all routes read the converted source | Findings 2, 3 and 9 closed. Deleted: the literal code of the type-checking extension and the importer, `stage`'s model of the walker, the casts in the typed macros, the loop repair and the method-wide element type of the walker. AD templates convert the literals they insert with the same pass. A map is allocated by the carrier of its body on every route. Root suites and the GPU suites pass |
| 4d | The remaining forms: `product-reduce!`, `segmented-fold-map!`, `contract`, `stencil!`, `muladd` | None is reported as unknown |

4c also covers what the C emitters do with a `double` constant in a `float`
kernel: today they print it as `float`. After the switch such a constant is
one that the source asked for, so the emitter declines without `double`
support instead of narrowing. The rest of finding 9 (dropped accumulator,
unequal lengths) is fixed at the typed macros in 4c.

Each slice is reviewed by the other model family before the next starts,
except 4a and 4b, which are reviewed together.

## Beside the steps: the operators

2026-12-25. `raster.numeric` now holds
the contract in the [numerical model](numerical-model.md#rasters-operators-beside-clojures).
The comparison with `clojure.core` found these silent errors, all closed and
claimed in `raster.numeric-host-test` or `numeric-dispatch-test`:

* `nil` passed to a `:- Double` parameter arrived as 0.0.
* `(if c x false)` in a `deftm` returned `nil`, or threw, when `c` was false.
* `quot` and `rem` in a `deftm` took their carrier from the first operand
  and did not return Clojure's values on doubles.
* `(n/< 9007199254740992 9007199254740993N)` was false.
* Compiling a specialized method wrote its implementation into every
  method of the namespace that had none. The checked route reads that
  field.

Root suites that use this code (CPU, 1,055 tests) had 31 failures. The same
tests on the 0.2 code (`676ac1f2`) showed that ten of them were regressions
of this branch. They are fixed:

* Seven (ODE sensitivities over duals, periodic 2D heat, leaky ReLU) came from
  `eb2c26ae`: a `let` local on the JVM was cast to the box of its inferred
  number type. An inferred number type is no proof of the box's class.
* Two (`Float` cotangents) had the tag of the primal but a `double` value.
  A template's gradient is now projected where it is produced.
* One was a missing `pow` of a `Float` and a `Long`.

Most of the others failed for want of a BLAS library. With OpenBLAS given by
`-Draster.openblas.path` the run has 1,070 tests and four failures. All four
build an OpenCL kernel with trapping integer arithmetic, which that backend
declines on 0.2 as well.

## What this narrows against 0.2

| Rule | Refused or changed | Write instead |
| --- | --- | --- |
| Destinations are exclusive | `axpy` into `y` called with `x` and `y` the same array | A program with that array as one input |
| Literals flow forward | `(n/+ 0.1 0.2)` at `float` may differ in the last bit | `(n/+ (n/to-float 0.1) 0.2)` |
| A map has the carrier of its body | Nine generic methods combine a `float` array with a `Double` scalar and store the `double` result at `float`: `gbm-drift`, `gbm-diffusion`, `em-step`, `scale-clamp-exp`, `ddpm-sample-step`, `predict-x0`, `forward-noise`, `mse-grad`, and `par/scale`, which documents it | Declare the scalar `:- T`, or convert the result in the body with `oftype`. Step 4 edits them and keeps their result types |
| An undecided literal is refused | A literal beside a `deftm` call without declared result, or beside an element of a vector | Declare the result |
