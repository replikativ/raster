# C2 · JVM `compile-aot` without the GPU

Implements [spec](spec_03.md) §3 (`raster-compiler`), §5.3 (pipeline
orchestration and hardware detection), R1, R2, R7, R8 and the G1, G2 and G4
rows for DP5 Lorenz. Follows the [porting process](porting.md). The checked
array path and CPU-C emission are separate packages (below).

## Measured starting point (2026-12-17, JDK 25, root tree at `a9d28759`)

| Probe | Result |
| --- | --- |
| `require raster.compiler.pipeline` | 225 Raster namespaces, 30 of them GPU, WASM or WGSL |
| `compile-aot` of `par/dot-product` on the JVM | loads 9 more: the OpenCL, Level Zero and CUDA bindings and `raster.dl.loss` |
| Static closure of the JVM-route pass namespaces | 142 namespaces, 57k root lines, reaching `kernel-body`, `invocation-plan` and `kernel-launch` (V5–V7). With dynamic requires: 245, 34 GPU |
| Same closure for the scalar passes alone | 1–5k lines each, except `rewalk` (50k) through `ir.dialects` |
| DP5 with the scalar passes only | Bitwise equal to the lazy JIT at t=1; no namespace loaded during compilation; same speed as the full list |
| DP5 speed (t=100, one unguarded run) | full list 1,904 µs, scalar list 1,886 µs, lazy JIT 737 µs |

The driver probes come from `segop/compute-launch-params`, which calls
`hardware/init!` inside `soac-lower`. `raster.dl.loss` comes from
`effects/closed-registry-proof` during CSE. The 2.6× regression is in the
scalar route itself, not in the SOAC passes. The generated `compute` method
calls `min`, `max`, `abs`, `sqrt` and `pow` through `.invk` interfaces that return `Object`.
It boxes every result and loop bound. A split helper also receives `n-dim` as `Object`.

## Decision

Port the scalar route and write the entry fresh:
walked → lower → region-copy → inline fixpoint → DCE → late cleanup →
materialize → sequential `par` expansion → hoist → bytecode.

Not in C2, each with its reason:

* Buffer fusion. Futhark-style reuse stays a goal. The inherited pass is
  not the way there: the [resource audit](resource-semantics.md#inherited-code-audit)
  keeps it outside the trusted subset (three alias counterexamples). Reuse
  returns as a pass over V2 equations that consumes last-use and uniqueness
  evidence from the memory model ([rule](resource-semantics.md#when-may-a-result-take-the-storage-of-its-operand)),
  as the ordered storage planner already does for private slots.
* `mem-merge` and `resolve-alength`. They assume SegOp output, and buffer
  merging needs the same resource evidence as fusion.
* Loop lifting, write-read fusion, TypedSOAC fusion, compound detection,
  SegOp lowering and the SIMD backend. They belong to V2–V4 (C1). `par`
  forms therefore run as sequential loops, as in the lazy JIT. SIMD returns
  with the V4 package. No gated C2 workload uses SIMD (DP5 runs `:simd? false`).

## Cuts

1. Split `ir.dialects` by value: the scalar dialects go to the compiler,
   SOAC, SegOp and structured-control dialects stay with their IR (R8).
2. `inline` asks AD three questions (`has-ad-rule?`, `resolve-template`,
   `has-reverse-rule?`) and expands `value+grad` through `raster.ad.reverse`.
   Replace these with one registration point that AD installs in C3 (R7).
   `inline` is 1,939 lines and splits by phase when ported (R8).
3. Make the effect registry open. Owners register their operations. The
   compiler loads no `dl` namespace (R1).
4. `local-products` (300 lines) mixes two responsibilities. Presence
   refinement and replacement of nonescaping local vectors belong to the
   scalar route. The projection of an approved accumulation onto addition
   is an AD client: it requires `raster.ad.accumulation`, and it is the
   only consumer of the result types that come from the KernelBody lowerer
   (`scalar-expression-body`, V5). Split it. The scalar part moves to the
   compiler. The projection stays with AD and installs itself through a
   registration point on the scalar pass. No second typing check is
   written. `normal-return` does not know that a checked primitive result
   is never nil, so that fact still comes from the lowerer, through the
   same registration. Without it the scalar pass refines less and stays
   sound. The fact provider moves to the lowerer's owner when V5 is lifted
   (C1); today `raster.ad.local-products` installs it.
5. The compiler takes hardware as data and never probes a driver (§5.3).
   The JVM route reaches no launch planning. Record the probe in
   `segop` and `opencl-pass/derive-param-types` in `pipeline` as D1
   removals.

## Regression (first task)

Fix the boxing at the source of the lost fact, not in the bytecode.
A test inspects the generated class. In the solver loop it allows no
`Double.valueOf`, `Number.doubleValue`, `RT.intCast(Object)` or `Object`-typed
helper parameter. Done when the DP5 median is at or below the lazy JIT
in the same guarded run.

Fixed so far (1,950 → 1,050 µs, lazy JIT 749 µs in the same run):

* `make-cache` for DP5, Tsit5 and Vern7 left `u0` unannotated. The walker
  does not select a method with an `Object` parameter, so the cache stayed
  dynamic and every field lost its type.
* A method's return tag names its class by a simple name, which only the
  defining namespace could resolve. That namespace now records the class
  for the tag, as method registration already does for parameter tags. The
  tag stays the simple name, because the field and value-type registries
  are keyed by it. Two namespaces that define the same simple name collide
  in these registries; keying them by class is owed to V1.
* A reference local counted as proven although no cast resolved its class.

Open:

* The eight boxing call sites are numeric leaf operations (`min`, `max`,
  `abs`, `pow`, `sqrt`), two inside the per-element error reduction. The
  inliner keeps a scalar operation with a descriptor as a call, so that
  passes and the native backends see the operation and not its body. The
  JVM backend has no emitter for a descriptor, so it calls the method and
  receives an `Object` (`:preserve-source-call-results?`, which stays as it
  is). An experiment that expands these bodies gives 850 µs against 876 µs
  for the lazy JIT and 1,287 µs unchanged, same run, bitwise equal at t=1
  (single run on a loaded machine, not G2-grade).
  Rule for the port: operation identity is kept through the shared passes.
  The JVM route replaces a scalar operation by its primitive body as its
  last step before emission. The experiment did this by redefining
  `inline/canonical-callee`; the port does it as a named step with a
  dialect.
* Each `broadcast` allocates a fresh array per stage and step.

## Workloads and gates

| Gate | Command or check |
| --- | --- |
| G4 | `(cd modules/raster-compiler && clojure -Srepro -M:test)` with only `raster-core`. Compile the fixtures and assert that `loaded-libs` contains no GPU, WASM, WGSL, `dl` or `ad` namespace |
| G1 | Module DP5 fixture without `raster-sci` (records, `broadcast`, `reduce!`, an `Fn` argument) bitwise against the lazy JIT at t=1. The `ode.core` DP5 row runs on the root classpath until B3 |
| G2 | Phase A harness (`-m raster.phase-a record lorenz`) on the new entry, under its load guard. The median is at or below the lazy JIT in the same run. A surviving-dispatch warning on a gated workload is a failure |
| Isolation | `bin/check-ports`, with the new units in [ports.edn](ports.edn) |

Line budget: source 7,500, tests 3,200. The test budget was 2,500. Slices
1 and 2 moved 2,536 lines of existing unit tests with their sources, and
the entry and gate tests are still to come.

## Removals in the same series

The JVM branch of root `pipeline/compile-aot` (`compile-aot-jvm`) is
removed. Callers move to the new entry namespace, `raster.compiler.jvm`.
No compatibility alias. Root `compile-aot` keeps `:target-device` until D
and `:target :c` until the CPU-C package. The ported pass namespaces leave root `src/`.

## Next packages

* CPU-C (`backend.cpu.aot`) on the same scalar route.
* Public entry for the [checked array path](checked-array.md): argument
  and shape guards, artifact lifetime, explicit decline instead of fallback.
* C1 V2–V4 with the JVM SIMD backend, then C3 reverse AD as a client.

Review by the other model family (§8a) before acceptance.
