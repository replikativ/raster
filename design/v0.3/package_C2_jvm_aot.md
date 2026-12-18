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

Resolved by the `:scalar-operations` step (`inline.operation`), the last
before hoisting. The inliner keeps a scalar operation with a descriptor as
a call, so passes and native backends see the operation. The JVM backend
has no emitter for a descriptor, called the method and received an
`Object`. The step replaces the call by the selected method's body when
that body is a pure expression over parameters, literals and host scalar
operations. Arguments are evaluated once, in order. Any other callee stays
a call. The inliner's own policy is unchanged.

Compiled code keeps the body it was compiled with. A later redefinition of
a `raster.numeric` or `raster.math` method no longer reaches code compiled
through this entry, as for every inlined deftm. The step records the
selected definition as a compilation input, so a redefinition during
compilation fails with `:stale-definition-proof-input`. The ordinary
inliner records no such input for the helpers it inlines; that is owed. The live-redefinition contract of
[jvm-float](jvm-float.md) applies to the lazy JIT.

DP5 on `raster.compiler.jvm/compile-aot` (t=100, one run, load 2–3, not
G2-grade): 603 µs against 737 µs for the lazy JIT, bitwise equal at t=1.

Open:

* One box per step remains in the solver loop: `normal-return` cannot
  prove a `loop*` result present, so the `reduce!` result gets an `Object`
  carrier. The class test pins the exact count.
* Outside the loop a split helper still takes `n-dim` as `Object`, because
  the lowerer does not know `(long (alength u0))` is present.
* Each `broadcast` allocates a fresh array per stage and step (11
  `newarray` in the loop). This waits for the reuse rule.

## Workloads and gates

| Gate | Command or check |
| --- | --- |
| G4 | `(cd modules/raster-compiler && clojure -Srepro -M:test)` with only `raster-core`. Compile the fixtures and assert that `loaded-libs` contains no GPU, WASM, WGSL, `dl` or `ad` namespace |
| G1 | Module DP5 fixture without `raster-sci` (records, `broadcast`, `reduce!`, an `Fn` argument) bitwise against the lazy JIT at t=1. The `ode.core` DP5 row runs on the root classpath until B3 |
| G2 | Phase A harness (`-m raster.phase-a record lorenz`) on the new entry, under its load guard. The median is at or below the lazy JIT in the same run. A surviving-dispatch warning on a gated workload is a failure |
| Isolation | `bin/check-ports`, with the new units in [ports.edn](ports.edn) |

**G2 result (2026-12-18, `86e0005c`, JDK 25, start load 1.43, end load
1.30).** Warm medians over 301 samples: AOT 575.8 µs, lazy JIT 708.4 µs,
type-hinted Clojure 2,123.4 µs. All three made 59 attempted steps. AOT and
lazy JIT are bitwise equal at t=100; the Clojure tier differs in the last
digit of one component. The run printed no surviving-dispatch warning. An
earlier run the same day printed the hoist diagnostic for the `n-dim`
`Object` parameter; this one did not, and I have not found why. AOT and lazy JIT both allocate about 1.15 MB per solve on the
caller thread; the per-stage arrays are the open item above. The gate as
written here passes. The spec's G2 (within 5% of `archive/0.2` on the same
machine, Valhalla JDK) is not evaluated: no 0.2 number for this host is
recorded in [phase A](phase-a.md).

Line budget: source 7,800 (used 7,683), tests 3,400 (used 3,322). The
first figures were 7,500 and 2,500. The slices moved about 3,000 lines of
existing unit tests with their sources, and the review moved
`ir.invariants` (371 lines) into the compiler.

## Review (2026-12-18, Opus)

A differential of all 89 methods the scalar-operation step can expand,
bitwise against the lazy JIT on adversarial inputs, found no difference.
Findings fixed in the same series:

* The route has no AD, whatever is loaded. The entry binds no AD client
  and no accumulation projection. An AD application stays an ordinary call.
* The entry runs the structural invariants after every step, as the root
  path does. `ir.invariants` moved to the compiler.
* Four semantic JVM test namespaces run against both entries until the
  root branch is removed. Root needs `:simd? false` in `checked_long`,
  because its SIMD pass has no `:int` clause.
* Isolation is also tested on the root classpath, where it can fail.

Behavior changes to know:

* Loading `raster.dl.loss` after a normalized-scalar function took its
  revision snapshot bumps the template revision, and that function then
  refuses with `:ad-normalized-stale-rules`. Before, effect analysis
  loaded `dl.loss` first. Load the owner before defining such functions.
* `raster.core` names `raster.ad.inline` in a `requiring-resolve` when a
  body contains `value+grad`. This is a core-to-AD reference and is owed
  to C3.

Found on the way, not introduced here:

* Mixed `Double` and `Float` arguments to `min`, `max`, `mod`, `pow` and
  `atan2` are narrowed to `float` by the fixpoint rewalk on both entries,
  where the lazy JIT refuses with "No matching method". Owed to V1d.
* `raster.numeric/pow [Long Long]` does not terminate for a negative
  exponent with base 0, 1 or −1.

## Removals in the same series

Callers for which the scalar route is equivalent moved to
`raster.compiler.jvm/compile-aot`: the DP5 and Phase A benches and 17 test
namespaces. The entry rejects `:simd?`, `:target-device` and `:target`.

The JVM branch of root `pipeline/compile-aot` stays for now. Its remaining
callers need passes that C2 excludes:

| Callers | Need |
| --- | --- |
| `raster.params`, the defmodel train step, `ad/reverse` wrapper compilation, the compiled AD tests | Reverse AD fused with updates (C3) |
| `par_simd_test`, `dl/*`, `quant/*`, `gpt2`, `gsdm` | SIMD and SOAC fusion (C1, V4) |
| Dense contraction and typed fold tests | SOAC and BLAS contraction lowering (C1) |
| `declared_array_storage_test` | `:preserve-declared-array-storage?` |
| `pipeline_e2e`, `semantic_invariants`, `jit_aot_differential` | Root's own regression tests; equal output on both entries |

The root branch is removed when C1 and C3 land their passes on the new
entry. Root `compile-aot` keeps `:target-device` until D and `:target :c`
until the CPU-C package. `pde_test`, `int8_test` and `production_canary`
were not classified.

## Next packages

* CPU-C (`backend.cpu.aot`) on the same scalar route.
* Public entry for the [checked array path](checked-array.md): argument
  and shape guards, artifact lifetime, explicit decline instead of fallback.
* C1 V2–V4 with the JVM SIMD backend, then C3 reverse AD as a client.

Review by the other model family (§8a) before acceptance.
