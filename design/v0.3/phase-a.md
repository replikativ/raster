# Raster 0.3 phase A • proposed decisions before extraction

The reference for production sources is `676ac1f2`. This is a review proposal for
[the original spec](spec_03.md). No source package has moved. Keep the original
ledger column as the reproducible starting partition and the notes as proposed changes.

## Decision before B

Preserve the extraction plan. Separate three decisions that the initial B1 brief
combined. First stabilize inspection, then isolate core, then split large compiler
files with per-phase parity tests. Keep the forward-mode public API while moving
rules for optional libraries with their primal definitions. Keep a shared index
language for AD, SIMD and GPU. Defer the physical module layout until review.

| Gate | Current evidence |
|---|---|
| Behaviour | Ordinary numerical runs can hide a real inspection failure. Check both invocation orders. |
| Speed | Open. The load guard refused recording. Preserve both JVM and device baselines separately. |
| Isolation | Open. The ledger audit enumerates invalid imports. No module was extracted. |
| Model | Two checked arithmetic theorems and bounded agreement with production. No end-to-end claim. |

## Boundary audit

Run `clojure -M design/v0.3/audit.clj --edges`. The reader inspects JVM ns declarations
without evaluating them, checks all 430 files against the ledger and counts unique direct
dependencies. Quote expansion, dynamic loading, registration and runtime data require
separate checks. A successful scan alone cannot certify an isolated module.

* [Core](core-audit.md) accounts for all 38 original cross-module references.
  Three are static requires, ten are delayed lookups, eleven are checker registrations,
  two carry semantic information and twelve are prose. The 43-file proposal leaves
  98 lines under the B1 source budget before any split. Measure scope and duplication
  separately. Splitting four files in a single move would make regressions hard to localize.
* [Compiler and GPU](gpu-audit.md) identifies 108 compiler-to-GPU imports and 15
  more from the shared pipeline. Extract the pure index and extent language, C expression
  support and hardware facts before enforcing the module split. A CPU compilation must
  be runnable without a driver on the classpath. An import can be a validation dependency
  even if it never executes a kernel.
* [AD](ad-audit.md) maps the source, scalar and array routes. Keep reverse AD in
  compiler initially. Move registration to clients. Four imports from compiler and
  three from state point into proposed archive code. Review the live consumers before
  deleting anything. Keep the ledger as a migration inventory, never a deletion script.

## Reference experiments

All three ran the recurrence s = a*s + x, initially zero, a = 0.5 and x = 0,1,2,3.
The final state is 4.25 and the derivative with respect to a is 3.

| Reference | Observation | Decision for Raster |
|---|---|---|
| [Julia 1.11.6 effects](https://github.com/JuliaLang/julia/blob/v1.11.6/base/compiler/effects.jl) and [inference](https://docs.julialang.org/en/v1/devdocs/inference/) | A fold over Float64 returned 4.25. Inference gave Float64. `Base.infer_effects(div, (Int,Int))` reports effect freedom without a no-throw guarantee. Floating addition had both. | Separate type, effects, exceptions, termination and numerical laws. Cache the concrete method and its dependencies. |
| [JAX 0.12.1](https://docs.jax.dev/en/latest/jaxpr.html) | CUDA JIT value-and-grad returned 4.25 and 3. The Jaxpr retains the old scalar carries in an array of length four and scans them in reverse. With a traced upper bound on `fori_loop`, reverse mode declined. | Keep loops explicit. A tape is justified for this recurrence, whereas many additive sums do not need one. Carry trip-count evidence through AD and report why a transform is unavailable. |
| [Futhark 0.30.1 passes](https://github.com/diku-dk/futhark/blob/v0.30.1/src/Futhark/Passes.hs) | The interpreter returned 4.25 and 3. Applying AD directly to the local function failed. Inlining first produced an explicit scratch array and reverse loop. | Validate pass preconditions. Differentiate structured operations before layout. Simplify again after AD. Do not require inlining of unknown effects. |
| [TypedClojure source](https://github.com/typedclojure/typedclojure/tree/a4d60fe/typed) | Raster pins checker 1.4.0. The reference checkout is a separate revision. The runtime API resolves the checker lazily. Raster requests a checked AST for lexical binding information. | Preserve checker precision where needed and attribute startup cost to the operation that forces it. Never silently reinterpret a checker failure as a proof. |

To inspect the JAX result, use `jax.make_jaxpr(jax.value_and_grad(f))(0.5, jnp.arange(4, dtype=jnp.float32))`
with `f = lambda a,x: jax.lax.scan(lambda s,t: (s*a+t,None),0.,x)[0]`.
For Futhark run `futhark dev --inline-aggressively --ad --print recurrence.fut`.

```futhark
def main [n] (a: f32) (xs: [n]f32) =
  let f k = loop s = 0f32 for x in xs do k*s+x
  in (f a, vjp f a 1f32)
```

## Proposed compiler contracts

1. **Resolve once per specialization.** Retain source scope, evaluated operands in
   order, selected method identity, parameter and result representations, conversion
   policy and dependencies. Distinguish a resolved primitive from an arbitrary method
   on a generic. Preserve dynamic calls as such. One source walker serves the lazy JIT
   and AOT. Code derived by AD can require new facts without repeating source expansion.
2. **Make decisions separately.** The existing `compiler/core/op_descriptor.clj`
   and `compiler/backend/intrinsics.clj` already contain complementary information.
   Keep target lowerings with their backends. Resolve descriptors against the concrete
   method and operand types before using any laws. A name recovered from a mangled
   symbol is insufficient. In particular, checked integer addition, wrapping addition
   and floating addition differ. Folding requires inert operands, closed evaluation,
   termination and representation agreement. Preserve a failing call in order.
   Elision also requires totality. Reassociation requires explicit numerical permission.
   Eligibility for AD or a device lowering is independent of the above.
3. **Version evidence.** Reuse the existing method snapshots and compiler definition
   revision. Audit registration of every semantic facet. Currently descriptor registration
   advances that revision for changed intrinsics. Do not assume this covers changes to
   other facets. Start with conservative invalidation. Test method replacement, new
   overloads, namespace reloading, aliases, identical class names from distinct loaders,
   and late registrations before narrowing the cache key.
4. **Keep control and data distinct.** A loop carries its original domain, ordered
   body, state, exit, and read/write regions. AD returns primal, saved values, pullback
   and replay prerequisites. Require independent support for scalar, elementwise,
   reduction and sequential recurrence cases. Preserve strict prefixes and branch-local
   evaluation. An unsupported region stays on its ordinary path when boundaries are
   safe. Otherwise decline the enclosing transformation with location and reason.
5. **Make storage explicit at binding.** Validate shapes, strides, ranges, write
   exclusions, dependencies and target before acquisition. A pure reusable plan names
   allocation identities. An executable binds owners, imported leases and views. A
   schedule may choose among legal implementations. It cannot change the numerical
   contract. A submitted operation holds every referenced allocation until completion.
   An uncertain submission must block reuse and retries until resolved.
6. **Retire by consumer.** Each migration names an ordinary reference, an optimized
   path, a decline case and a deletion criterion. Require a second unrelated consumer
   before promoting an optimization into a general pass. Keep one executable route
   after migration. Compare semantic results, effects and allocation growth independently.

## Formal development

Run from the root on JDK 25 with the separate proof dependency.

```sh
clojure -J-Xss16m -J-Xmx1g -Sdeps '{:deps {org.replikativ/ansatz {:mvn/version "0.2.686"}}}' -M verified/launch.clj
```

[The pilot](../../verified/launch.clj) proved both inequalities
`n ≤ 256g < n + 256` for every natural n where g = floor((n+255)/256).
Raster uses quotient and remainder to avoid overflow. The executable oracle agreed on
4,609 inputs, including the last 512 signed longs. This tests expression evaluation.
A launch can separately clamp the group count to one for n=0 and reject device limits.
Neither the host implementation nor the device launch has been proved equivalent.

Follow Spindel's separation of model, proof and conformance tests for the next two cases.

* **Ownership.** Model allocation generation, view interval, owner, readers, pending
  writes and output leases. Exercise acquire, submit, complete, lose completion evidence,
  borrow, release, close and reopen. Prove that a pending reader prevents free or
  incompatible writes, and that release of one view cannot revoke another. Compare
  traces with a fake driver including failure at each transition, then CUDA and a second
  device API. Test an imported allocation and a forked cache sharing a prefix.
* **Replay.** Model addresses as allocation plus offset and version. Prove that every
  admitted replay sees the original version or a saved copy. Try a sliced alias, repeated
  gather index, zero trips and a write between primal and pullback against the actual
  validator. Keep floating-point accuracy, gradient checks and speed as empirical gates.

## Running the probes

Use a fresh JVM for each command. The new harness reuses the DP5 fixture and SGD
models. The old standalone ODE script remains an entry point. The two MNIST training
files can be fetched from `https://storage.googleapis.com/cvdf-datasets/mnist/`.
Their SHA-256 digests in this run were

```
440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609  train-images-idx3-ubyte.gz
3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c  train-labels-idx1-ubyte.gz
```

For this Linux checkout the reference installations are user-local. On other hosts
supply the equivalent JDK, BLAS and inputs. Use the pinned Beichte from deps.edn for
the reference and only the stated override for the paired experiment.

```sh
export JAVA_HOME="$HOME/opt/jdk-25"
export PATH="$JAVA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$HOME/opt/raster-ref/blas/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MNIST_DIR=.internal/mnist OPENBLAS_NUM_THREADS=1
blas="$HOME/opt/raster-ref/blas/usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.so.0"
ref='{:paths ["src" "modules/raster-core/src" "test" "bench" "examples"]}'
candidate='{:paths ["src" "modules/raster-core/src" "test" "bench" "examples"] :deps {org.replikativ/beichte {:mvn/version "0.2.12"}}}'
raster_probe() {
  local config="$1"
  shift
  clojure -J--enable-native-access=ALL-UNNAMED -J--add-modules=jdk.incubator.vector \
    -J-Xss8m -J-Xmx3g "-J-Draster.openblas.path=$blas" -Sdeps "$config" -M "$@"
}
raster_probe "$ref" -m raster.startup scalar
raster_probe "$ref" -m raster.startup checker
raster_probe "$ref" -m raster.startup aot
raster_probe "$ref" -m raster.phase-a check
raster_probe "$candidate" -m raster.phase-a check
raster_probe "$ref" -m raster.inspection
raster_probe "$candidate" -m raster.inspection
```

Use `-J-Xlog:class+load=info:file=loads.log` before `-M` in a diagnostic run and
`grep -c '] raster.ode.core.DP5 source:' loads.log` to count actual definitions.
Avoid logging during timing. Compare both call orders. The ordinary run compiles
the lazy solver first, and inspection deliberately compiles AOT first.

For timing, run the following on a quiet host using a clean commit. The first command
checks load before starting the compiler. The harness checks it again before and
after measurement. Each workload name is optional. Record the entire log, including
warnings. The final EDN row is emitted only after all requested checks pass.

```sh
raster_probe "$ref" -e "(require 'raster.phase-a-timing) (raster.phase-a-timing/idle!)" &&
  raster_probe "$ref" -m raster.phase-a record lorenz lotka mlp lenet
```

Record mode rejects an unavailable one-minute load average or one above a quarter
of available logical CPUs. This is an admission heuristic. Check competing jobs and
memory pressure separately, run independent fresh processes and keep all samples.
Timings report warm median and mean allocation on the caller thread. The SGD timing
repeatedly updates the same weights on one image. It is a microbenchmark. The loss
and parameter oracle concerns the first update only. It uses the ordinary model and
unfused gradient with per-leaf clipping and SGD. It shares derivative rules with the
compiled path. It cannot detect a wrong rule common to both.

## What the probes found on 2026-12-15

Host Intel i7-8700K, 12 logical CPUs, Temurin 25.0.5.1+2-LTS, Linux x86-64,
OpenBLAS 0.3.33 with one thread. Reference GPU observations are in [§12](spec_03.md#12-proposed-revision-for-the-cuda-host-2026-12-15).
A separate C1-only diagnostic was stopped during LeNet compilation.
The shared host exceeded the load threshold. **No timing here qualifies for G2.**
Valhalla revision 775bcc5bdf2 is absent on this machine. Never fill those rows from
stock JDK 25 or from the overloaded laptop run.

### Inspection can change the program

With the pinned Beichte 0.2.7, the factory Var `raster.ode.core/->DP5` points at the
source declaration `(defvalue DP5 ...)`. Scalar effects analysis asks Beichte for a
descriptor. The old analyzer reads the Var source and passes it to tools.analyzer.jvm
without filtering type declarations. This can define classes again. In the REPL
a single descriptor query for `(raster.ode.core/->DP5 0.1 0.2)` added five DP5 class
definitions to the JVM log. Temporarily replacing `beichte.analyze/source-var` with
`(constantly nil)` added zero. The returned flags also differed. This is a diagnostic
control and cannot be used as a transparent fix.

Compiling AOT first and then calling the lazy solver in a clean JVM raised a cast
error between two classes named raster.ode.core.DP5. Warming the lazy solver first
allows numerical parity while hiding the class churn. Beichte 0.2.12 in a classpath
override kept one DP5 definition and passed the AOT-first probe. In the standalone paired run the original pin logged 81
definitions of the class including its initial load. Immediately after inspection the
factory still constructed the original class while symbol resolution returned a new
one. Both observations stayed stable with the override.

The focused tests were `raster.compiler.effect-cache-validity-test` and
`raster.compiler.passes.scalar.{effects,cse,dce}-test`. With 0.2.7 all 204 assertions
across 44 tests passed. With 0.2.12 five expected `:mutation` and got `:io`. All five
use the global state fixture. The bare Var read alone gives `:io` with the newer
analyzer. `inc` remains pure. Changing just the temporary mutation fixture to
`(defn child [x] (swap! (atom 0) inc) x)` and dropping the declaration made all 204
pass with 0.2.12. This control isolates the difference. It would weaken the test
to replace the global mutation case with the local one in production.

Propose two explicit tests. Preserve the global fixture and assert that redefinition
invalidates prior purity transitively and forbids removal. Pin the exact mutation
level on the independent inline-atom case. Decide whether a read of an unregistered
global should be more precise in Beichte separately. Then evaluate passing `:source-resolver nil`
in compiler-owned analysis and measure which inlining, dead-code and replay decisions
lose evidence. Accept only owned forms, registered facts or a conservative decline.
Do not widen purity by name to regain coverage.

### REPL startup

One loaded-host diagnostic saw roughly 3.1 seconds for core, 5.5 seconds more for
numeric, 20 ms to define a typed square and 14.8 seconds to call it the first time.
The second call returned in 0.11 ms. The checker namespace was absent through
definition and present after invocation. A separate process spent 0.42 seconds on
the TypedClojure API, 13.8 seconds requiring the checker, then 1.35 seconds on its
first check. Do not add numbers from separate processes or infer a speedup ratio.
The reported eight-second pause is plausible. Which stage users observe depends on
what the namespace executes at load time.

The first JIT walk at `core.clj:328` requests binding tags even for explicitly typed
scalar arithmetic. The delay in `compiler/core/inference.clj:27–66` initializes the
checker, namespace and annotation environment. In an isolated diagnostic I replaced
`safe-tc-binding-tags` with a counting function returning nil. The square still returned
9, the JIT asked for tags three times, the checker stayed unloaded and the first
call took 1.7 seconds. This establishes a possible narrow optimization. It establishes
neither equivalence for general functions nor three duplicate analyses of one method.

Proposed experiment for B discussion: trace per-method requests, ask structural
inference for complete evidence on primitive calls, then request checker help for
unresolved bindings. Compare selected methods, result carriers, promotions, effects,
throws and diagnostics with checker-backed compilation. Include closures, shadowing,
recursive calls, polymorphic arrays, macro expansion counts, new overloads and
redefinition. Retain one public language. A global checker-off flag is unsafe.

### Numerical evidence

The ordinary numerical suite passed on the pin and the 0.2.12 override. Both emitted the DP5
surviving-dispatch warning for `make-cache` and `->DP5` and training emitted
object-typed helper diagnostics. Log those as performance risks. A warning alone
does not measure the cost.

| Probe | Observed |
|---|---|
| DP5 Lorenz | Reference, lazy and AOT each made 59 attempted steps (413 RHS calls). All components agreed at t=1 to relative tolerance 1e-9. Only finiteness was checked at t=100. |
| Lotka–Volterra | All eight entries of the two-state, four-parameter Jacobian agreed with central differences at relative tolerance 1e-6. This is the existing array-backed Dual with four partials. No dedicated Dual4 class occurs in the source tree. |
| MNIST MLP | First-example f64 loss 2.0643782910 and all parameters matched an unfused update within 1e-9 absolute error for weights. |
| MNIST LeNet | First-example f64 loss 4.6064113475 and the same full parameter comparison passed. |
| Bessel J1 | `(raster.ad.forward/derivative raster.sci.special/besselj1 0.0)` returned NaN. The symmetric difference at ±1e-6 was 0.5000000000759437. The reverse template has the same expression by inspection. Test both modes and signed zero independently before moving the rule. |

In a 25-second JDK Flight Recorder profile during the late part of LeNet compilation
on 0.2.7, 1,860 of 2,124 main-thread execution samples had a clojure.tools.analyzer
frame. 959 had a beichte.analyze frame. The sets overlap. Stacks were truncated
at depth 64. This localizes a period of intense source analysis, not a fraction
of whole-compilation time or proof that every visit was redundant. For the next
comparison count requests and distinct expression, environment and definition
identities per pass. Separate a fresh analysis from repeated queries about the
same evidence. Never memoize an open expression solely by its printed form.

Keep the release threshold open until fresh quiet-host measurements, Valhalla parity
and downstream checks are available. The CUDA pair checks real device transport,
not public execution, decoding, training or public teardown. The external finetune
checkout remains unavailable. These are separate obligations from the module design.
