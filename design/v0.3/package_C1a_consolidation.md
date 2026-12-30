# Package C1a: consolidation

Started 2026-12-25 at `f747da92`, after the Codex review of 2026-12-21.
Status on 2026-12-30. Step 5 remains open. Work on CPU scheduling and the
ordered tensor route to CUDA has proceeded alongside consolidation. These
experiments exercise the shared IR and do not qualify the legacy device path
or the resident executor for release.
It serves the [north star](spec_03.md#north-star-what-the-02-compiler-does):
the inherited families stay on the C1 roadmap unchanged.

## Findings

Confirmed means reproduced by a second party on JDK 25.

| # | Finding | State |
| --- | --- | --- |
| 1 | Fusion changes which aliased calls are accepted, in both directions | **Closed** 2026-12-25 (step 2) |
| 2 | An alias of a literal (`(let [a 0.1 h a] …)`) or a shared literal term computes in `double` where the literal itself computes in `float` | **Closed** 2026-12-26 (step 4d) |
| 3 | A `float` use of a carry through a literal term leaves the carry `double` | **Closed** 2026-12-26 (step 4d) |
| 4 | A compiled staged function keeps old code after redefinition, silently | Closed 2026-12-27, see [below](#beside-the-steps-code-that-follows-its-definitions) |
| 5 | Dead-equation removal hides a failure the interpreter raises (`raster.math/round`, whose result carrier is `long`) | Closed: such an operation is refused (`carriers-test`) |
| 6 | A size named `i`, `s0`, `p0` or `d0` collides with generated names in fusion, JVP or VJP; inputs named `a.b` or `&` crash JVM compilation | Closed (`sizes-test`, `loops-test`) |
| 7 | A constant extent of 2³¹ compiles and fails on call | Closed: refused as `:extent` before a rewrite (`loops-test`) |
| 8 | Forward AD of an operation with a literal gives NaN at infinity (`0 * ##Inf`) where reverse gives the derivative | Closed (`forward-test`); a fold is finding 13 |
| 9 | Decimal literals over integer arrays give zeros, a second `reduce!` accumulator is dropped, and unequal lengths are truncated, in the lazy JIT and `compile-aot` | Closed (`raster.compiler.array-lengths-test`) |
| 10 | A fold result captured by a later loop can reach a hoisted helper as an `Object` parameter (47 of 150 random programs). Results are right; the cost is not measured | Closed: an ordered program says that its numbers are primitives (`differential-test`) |
| 11 | A device index is computed without range checks: a checked `(int size)` above 2³¹ and a `long` overflow that depend on an input are no errors there. So on 0.2 | Open for live legacy indices. Dead initializers now require full interval containment at every arithmetic step, including intermediate prefixes (index-algebra-test). |
| 12 | `compile-aot` removes an unused conversion or addition of an `Object` that would throw, and shares two of them: `(let [_ (double x)] 42)`. So on 0.2 | Fixed for numeric calls with object operands (array-lengths-test). The checked program records static host ownership and the obligation to convert. A later walk can discharge it for a cast of a known numeric local. See limits below. |
| 13 | The start of a fold that is a literal has no tangent, but forward AD starts the tangent's carry at 0.0. `(* 2.0 x)` computed by a fold has the derivative NaN at infinity | Closed in forward-test. Presence survives a carry, a conditional and a boundary between equations. See [derivatives](tensors.md#5-derivatives). |

**Limits of 11 and 12.** The legacy index algebra still reasons about successful
values for live checked arithmetic. Overlap with the carrier interval cannot
prove absence of a trap. Do not use that proof to discard evaluation. The new
ordered tensor path has its own magnitude checks and declines dynamic table
checks on CUDA. For object operands test both eager failures and repeated
conversions of a stateful Number. Recheck joint LoRA training whenever the
effect analysis changes. The treatment of Character conversion and explicit
static dot syntax in the inherited JIT and AOT routes needs a separate host
semantics check. Preserving the call alone does not verify its lowering.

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
| 4 | The rule inside the checker: [the typed program](typed-program.md) | Findings 2, 3 and 9 closed; `stage`'s model of the walker deleted |
| 5 (partial) | Validation before rewriting, reserved names, extent range, structural zeros in JVP, the redefinition contract | Findings 4 to 8 and 10 to 13 closed |
| 6 (done) | One softmax and cross-entropy training step at `float`: gradients and an in-place update through frontend, V2, AD, fusion and storage | Equal to an independent reference within a stated bound; time and bytes per call reported beside 0.2 |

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

### Step 4: the typed program

Decided 2026-12-26, after two attempts. The first was a separate pass from
source to source. It was correct after its review, and nothing called it. It
had to infer types itself, beside TypedClojure, and most defects of its review came from that second
inference: guesses about what a call, a field or a carry holds. Array forms
would also be described twice. The second attempt is the trial below.

| Slice | Content | Done when |
| --- | --- | --- |
| 4a (done) | The separate pass with its tests | It was the reference for 4c and is deleted |
| 4b (done) | One entry from source to walked code: the lazy JIT, `ftm`, `defn*`, both specializers and `compile-aot` all go through `frontend` | `walk-body` has one other caller, which walks code again after AD. No result changed, except that the element specializer expands the macros of a body once instead of twice. A `float` method without a declared result computes in `double` on the JVM, as does its element specialization. 4d changes both together |
| 4c (done) | `typed-program` in `raster-core`, called by nothing | The [acceptance](typed-program.md#acceptance) of the page. The separate pass is deleted |
| 4d (done) | The switch, one commit: every route reads the typed program | Findings 2, 3 and 9 closed. Deleted: the literal code of the type-checking extension and the importer, the second check of the checked route, `stage`'s model of the walker, the casts in the typed macros, the loop repair and the method-wide element type of the walker. A map is allocated by the carrier of its body on every route. Root suites and the GPU suites pass |
| 4e (done) | The remaining forms: `contract`, `stencil!`, `product-reduce!`, `segmented-fold-map!` and `muladd` | None is unknown to the typed program. The checked route declines each by name until its slice (below) |

4d also covers what the C emitters do with a `double` constant in a `float`
kernel: today they print it as `float`. After the switch such a constant is
one that the source asked for, so the emitter declines without `double`
support instead of narrowing. The rest of finding 9 (dropped accumulator,
unequal lengths) is fixed at the typed macros in 4d.

Each slice is reviewed by the other model family before the next starts.

### The trial in the checker

2026-12-26, on a copy of the tree with TypedClojure 1.4.0, unpatched. Every
registered method with a source, and each generic template at `float` and
`double`: 2,483 methods.

| | Trial | Today |
| --- | --- | --- |
| Accepted | 2,130 fully typed, 307 with unknown values, 46 with a failure inside the checker | 1,609 pass, 874 fail |
| Time per method, median and sum | 4.8 ms, 32.5 s | 12.3 ms, 56.4 s |
| Numbers and conversions against the separate pass | equal on all | |

* 1,500 generated programs and the cases of the rule: no wrong value,
  class, bit or order of effects.
* Of 145 method and carrier rows, 132 equal the reference through the lazy
  JIT and 110 through the checked route after a second check; none is
  wrong there. One differs in the JIT, `par/dot-product`, which is written
  with Clojure's own operators. Given straight to the importer, 44 are
  equal: it does not read the array forms of the tree yet (4d).
* Part of the advantage in accepted methods needs no new rule. With the
  literals converted, the class of a value-type parameter as its hint and
  the right result type of `unchecked-add-int` and its siblings, today's
  check fails on 552 methods instead of 874.

### Slice 4c

2026-12-26. Nine namespaces, `literal-rule` and `typed-*`, none over 450
lines. Before the separate pass was deleted, both were compared on 2,483
library methods and 5,000 generated programs: the same numbers,
conversions and undecided literals in all of them. Six methods have a
result type that the pass did not know. No method fails inside the checker.
Median 4.9 ms per method, 31 s for all.

A review of the loops and calls found eleven defects. The repair keeps the
result of all 2,483 methods. Its main change is the rule for
[carries](numerical-model.md#literals): a carry is closed after those it
waits for, never gets narrower, and an update without a type counts only
when nothing else moves. An evaluator written apart from the checker gives
the same carries for 800 random loops, in any order of the carries.

A second review found that the checker worked out from the syntax tree which
carry waits for which, and so missed some dependencies (an inner `recur`, a
value read from a vector, the elements of `reduce!`) and invented others (a
statement, `finally`). Now the type of a waiting value holds the names of the
carries it waits for, and the walk over the tree is deleted. A decimal beside
an integer is no longer taken for a `double` while it may still become a
`float`, and a decimal default is refused for a field of integers. No library
method changed.
A third review found one more missing dependency (`par/map` with `:like`)
and led to two sharper sentences in the rule: a call waits for all its
operands, and what checking again may change.

### Slice 4d

2026-12-26. Every route reads the typed program. A `deftm` has one
implementation, typed and compiled at its first call; a call the types leave
open dispatches at run time, by reflection for a host member.

| | Before | After |
| --- | --- | --- |
| Library methods that compile on the JVM | 1,701 of 1,702 | all |
| Dynamic calls in them | 598 | 303 |
| Walk and emission of all, in seconds | 74.7 and 78.7 | 18.8 and 34.8 |
| Programs of the coverage corpus on the typed device route, of 253 | 214 | 240 |
| Lines of the checked route (`checked`, `tc-extensions`, `stage`, `inference`) | 3,779 | 2,168 |

Two decisions came with it. A literal never makes a result narrower than
Clojure would, so an integer literal beside an `int` gives a `long`, and
sizes are `long`. A map has the carrier of its body on every route.

The first review (other model family) held the commit with twelve findings:
the pass that removes length checks took conversions for identities and
other conditions for its own, sizes were computed twice, an ownership proof
ignored that `int` arithmetic wraps, `ftm` computed `float` in `double`, and
host calls chose or boxed by the stack slot. All are closed. Random programs
now run through `ftm`, `deftm` and `compile-aot` side by side, and a table of
host calls runs against Clojure's compiler.

The second review found six more, in the fixes and in older code they made
reachable: `compile-aot` took the size of one branch for that of both, two
products of different width compared equal, a size read from a mutable
`Number` was read twice, and index lowering dropped initializers that can
fail or wrap and looped on a shadowed name. The third found the same kind of
error again in index lowering, in the result instead of the initializers.
So the proof now has one rule for every operation of an index: its interval
decides whether it gives the number of the integer ring; if not, the index is
computed in its own width or refused. `index-lowering-random-test` compares
random index programs with their lowering (6,000 without a wrong number).
Findings 11 and 12 came out of these reviews and are older than this branch.

The full run then found two more. An untyped product that the compiler makes
of `int` sizes was taken for one that wraps; it is Clojure's and gives a
`long`. And `muladd` made `Math/fma` calls without a type, which the backend
had to call by reflection. It now writes the types of the sum on them.

All root tests, the GPU ones included, ran for the first time on this branch.
41 test files that pass on 0.2 failed, all broken by earlier commits: the
gate covers only a part of the root tree. 31 had one cause (`2ca94fac`), a
derivative rule that was given its operands without their types. They pass
again. `bin/check-roots` runs them all against a list of
[known failures](root_failures.edn), and [porting](porting.md) says when.

### Slice 4e

2026-12-27. 4d had already typed four of the five forms. `contract` was kept
as written, so the literals in its 17 users in the fixtures and in
`linalg.contract` stayed `double`, and a contraction into a `float` array
added up in `double` on the JVM and in `float` on the device. Now its body,
the lifts of its stages and its epilogue are scopes of the typed program, and
it has the [accumulator rule](numerical-model.md#literals). The `:decode` of
its reads becomes part of the body before typing, no longer in the walker.

The V2 stage has no operation for these forms yet, and 4e adds none: that
would do the work of later slices twice. Until then the checked route names
the form it declines, and the other routes compile it.

| Form | Staged with |
| --- | --- |
| `contract` | C1 slice 4 |
| `muladd` | C1 slice 4, as a scalar operation with one rounding |
| `stencil!` | D1 |
| `product-reduce!`, `segmented-fold-map!` | C3 |

### Step 6: a training step

2026-12-27. The step is `raster.nn/softmax` and `cross-entropy` from their own
source, differentiated, followed by an update of the logits in place. A layer
with weights is not in it: `nn/dense` is a fold inside a map, which waits for the
contraction slice. `training-step-test` compares loss, gradient and update with
the closed form in double, at `float` and `double`. The stated bound is
`u (n + 2 r + 24) (sum |t| + |loss|)` for n classes and logits of range r. The
largest error seen is 3% of it. `float` and `double` are one source.

What the checked route takes since then:

* **A conditional.** A value `if` is a `select`, and a comparison may be its flag
  ([rules](compiler-passes.md#ordered-typedsoac-and-differentiation)).
* **A call of a method.** Its body stands for the call, over numbers inside a
  region and over arrays between equations. A `^:no-inline` method and one that
  calls itself decline. A decline says under `:in` through which calls it was
  reached. The guard of the program holds the selection and the source of each.
* **A spelling.** `(- x)`, `zero?`, `pos?` and `neg?` have no operation in a
  region. A descriptor facet, `:spelling`, says what they mean in others.
* **A constant.** A scalar equation over numbers alone is computed by the
  interpreter, so the seed of `softmax` is the literal `-Inf`.
* **Derivatives** of `exp`, `log`, `max` and `min`. At a tie of `max` the first
  operand has the derivative.
* **`ir/compose`** puts programs together: `fix` an input to a number, `chain` one
  program after another. The step is built with it, because a method that calls
  `value+grad` is not staged yet (C3).

Per call, best of 25 rounds after 3 s of warming, on a busy machine:

| Logits | New, ns | New, bytes | 0.2 (`798bb890`), ns | 0.2, bytes |
|---|---:|---:|---:|---:|
| 10 `float` | 434 | 720 | 248 | 272 |
| 10 `double` | 506 | 1,168 | 173 | 456 |
| 1,000 `float` | 34,200 | 44,280 | 3,780 | 16,208 |
| 1,000 `double` | 38,600 | 88,288 | 7,240 | 32,184 |

Compiling takes 0.3 to 0.4 s in a warm process, on 0.2 3.6 to 8.7 s in a fresh
one, so these two do not compare. The new code is slower, for two reasons. The
exponentials take 11 of the 34 µs, one call each, where 0.2 uses vector
instructions. The five backward loops take 18 µs: each carries presence flags,
27 `select`s in all, although the flag of a fold's cotangent never changes. The
first belongs to the SIMD slice of C1. The second is closed since: reverse AD
sums with `+` and `max` alone, and `raster.compiler.passes.simplify` removes the
carries that never change. The step has 7 equations after fusion instead of 12,
and 1,000 `float` logits take 21.2 µs and 24,200 bytes, 1,000 `double` 29.9 µs.

**LeNet.** A training step on the CPU took 8.9 ms on this branch and 4.7 ms on
0.2. A profile showed `im2col-2d`, an ordinary method that the lazy JIT
compiles: 4,000 µs per call for 19,600 elements. Each `+` and `*` of its
indices was a call through the receiver of a method, with a boxed result, and
`(* i (int k))` a call of the mixed method that called another one. Two rules
close it, for every lazily compiled method:

* A selected method that is a promotion (`dispatch/record-promotion!`) is
  replaced at the call by the method it promotes to, with the conversions
  written at the operands (`inference/promoted`). The record is part of the
  answer that the basis keeps.
* A method of a scalar operation (`intrinsics/operation?`) that gives a number
  or a flag is called as a static method in the class of its caller. C1 had
  rejected this because it ended live redefinition. Since code follows its
  basis, it does not: a new definition of `+` compiles the callers again. Every
  other callee is still called through its receiver.

`im2col-2d` takes 95 µs, the step 4.4 ms with the same values, and it allocates
1.2 MB where it allocated 6.7 MB. `raster.compiler.backend.jvm.operation-test`
claims both rules: no box in a loop, also before HotSpot compiles it, and
callers that follow a new definition. 0.2 was not measured again beside it.

What changed for a reader of the emitted code: replacing the root of the
implementation of such an operation by hand, without defining it, no longer
reaches compiled callers, and its result is a number in the slot of a local and
no `Object`.

## Beside the steps: compile time and reloads

2026-12-27. The full root run took 80 minutes. Most of it was the compiler
repeating itself, so the repairs are in the compiler:

* The question whether a later form reads a binding scanned the rest of the
  method for each binding. It is one pass now (`util/free-syms-after`). A
  method of 800 bindings compiles in 3.2 s, before in 47.5 s.
* The effect of an expression and the validity of an emitted equation were
  derived again for each pass and each caller: 4,870 validations of 23 values
  in one distributed plan. `raster.compiler.core.request` remembers them until
  the request ends. Nothing outlives a request, so a redefinition or a reload
  has nothing to invalidate.
* `^:no-inline` was lost when a generic got another specialization. What a
  compile inlined depended on what ran before.
* The class that dispatchers remember is in a namespace of its own, and the
  declared effects follow the live core namespaces. Reloading `dispatch` or
  `effects` keeps a REPL usable.

Open, found on the way:

| Finding | Where it belongs |
| --- | --- |
| A LeNet training step on the CPU spends three quarters of its 4.4 ms in `im2col-2d!` and `col2im-2d!`, which divide ten times per element to find a row and a column. | C1 slice 4: nested maps, or an index that is counted and not divided |
| AD at run time types and evaluates the template of each operation again on every call. | C3 |
| Convolution helpers keep `^:no-inline`: inlined, the step above takes 12.5 ms. The device then calls them instead of having one program. | D1 |
| Registries of descriptors, typed macros and promotion rules keep what a source file no longer declares, and no basis asks them. | Step 5 |

## Beside the steps: code that follows its definitions

2026-12-27, finding 4 and what it led to. The rule is in the
[numerical model](numerical-model.md#live-and-linked-code). Before, compiled
code silently kept

* a staged function's own source and that of everything inlined by
  `compile-aot`,
* the choice of a method, when a more specific one was added later,
* the gradient of a function that was redefined, in a method that takes it,
* the number in a plain `def`.

Compiled methods also read a dynamic Var's root instead of its binding. All are
closed and claimed in `live-test`, `staged-live-test`, `live-methods-test` and
`live-gradient-test`. The check of a live entry costs about 5 ns
per call and allocates nothing. Asking a basis again after an unrelated
definition took 0.6 ms for a reduction (0.7 to 1.0 ms on a busy machine).

A review found the first version unsound in 20 points. Most came from three
causes: a question recorded something else than the value that was used, a change
did work under the monitor of the changed Var, and a renewed method was another
object than its callers held. Now `world/ask` returns the value it records, a
change only puts stubs back, and the entry of a method keeps its identity
(`:receiver`). `*jit-silent-fallback?*` is gone: there is no second
implementation to fall back to.

The second review left 8 of the 20 points closed and named how definitions and
compilers of several threads still met half way. Now one lock
(`world/definitions`) is held by whoever changes a method table and by whoever
compiles from it, code is put in place only while the stub it was made for is
still there, and the root of a Var changes last. Two more cases came up with the
tests. A question that makes a method from a template moved the world while the
other answers were being compared. And a method that was compiled while its
definition was being replaced failed; it now runs once more from its own source.

A third review found that a method registered while it was being called could keep
old code for good, that a template replaced during its use left the old method,
and four questions that were not recorded or not told apart. These are closed.
Watches and validators on Raster's own Vars, and watches or macros that start
another compile or load while a definition changes, can still block two threads
or leave old code. The [numerical model](numerical-model.md#live-and-linked-code)
excludes them. In Klara a world is a value, and none of this arises.

The old compiler (`src/raster/compiler/pipeline.clj` and the device route) still
returns functions that keep their definitions. They end with that route.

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
| A map has the carrier of its body | Nine generic methods combine a `float` array with a `Double` scalar and store the `double` result at `float`: `gbm-drift`, `gbm-diffusion`, `em-step`, `scale-clamp-exp`, `ddpm-sample-step`, `predict-x0`, `forward-noise`, `mse-grad`, and `par/scale`, which documents it | Declare the scalar `:- T`, or convert the result in the body with `oftype`. Slice 4d edits them and keeps their result types |
| Arrays of one `broadcast`, `reduce!` or `scan` have one length | A second array of another length is an error before the loop. 0.2 read as many elements as the first has | Give `:length` |
| An array form has one accumulator | `(reduce! [a 0.0 b 0.0] …)` is refused; 0.2 dropped the second | One fold each |
| `byte`, `short` and `char` check their range, as in Clojure | `(byte 300)` in a `deftm` was 44 | `unchecked-byte` |
| An undecided literal is refused | A literal beside a `deftm` call without declared result, or beside an element of a vector | Declare the result |
