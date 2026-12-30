# Raster 0.3 — modular rebuild by extraction (spec v2, 2026-12-15)

Read the [Phase A findings](phase-a.md) and the proposed B0 contracts for the
[numerical model](numerical-model.md) and [cluster compilation](cluster.md).
See [Julia porting and scalar dispatch](julia-compatibility.md) for the implemented subset and compatibility changes.
B0 keeps cluster planning in scope from the start. The archive decisions below
concern old implementations and timing of extraction.

Status: draft for review; supersedes v1 of this file. Basis: `origin/main` @ 55006365f
(2026-11-04). §2 numbers are measured (static analysis plus two JVM probes on standard JDK);
everything marked **[confirm]** is inferred and must be checked before an agent relies on it.
Companion: `design/v0.3/ledger_03.tsv` (one row per source namespace; the
`module` column records the original partition and `note` includes the review).

Revision 2 makes the checked frontend B2 and moves the former B2 science
extraction to B3. The [B2 brief](package_B2_frontend.md) defines the
experiment. The [evidence report](frontend-evidence.md) records measured
coverage and open questions. The [linear AD experiment](ad-residency.md)
specifies transposition and residual demand before scheduling. The
[joint array experiment](joint-ad.md) follows them through fusion, placement
and device execution. B1 remains open. The B2 probe does not enable
a second production frontend or waive any release gate.

## 1. Decision

Raster 0.3 is built in a new module layout. Code enters it by being ported from 0.2 under the
rules in §4 and the gates in §6. What is never ported remains on `archive/0.2`. Nothing is
rewritten from scratch except the pieces listed in §5.3.

- Git: tag current main `v0.2-final`, branch `archive/0.2`, keep history. 0.2.x jars stay published.
- One repository, several modules under `modules/`, each with its own `deps.edn`, source root and
  test root. One CI. Module boundaries are classpath boundaries.
- Pre-release policy is unchanged: no compatibility shims between 0.2 and 0.3.

Non-goals until §8 phase E: new backends, new schedules, new workloads, new AD rules, performance
work. The bar is "same numbers, same speed, less code".

## 2. Measured starting point

Size: compiler 130k lines / 256 files; gpu runtime 19k / 30; ad 18k / 16; all source 214k;
all tests 182k (7,091 deftests); design docs 17.8k.

Runtime load probes (standard JDK, fresh JVM, counting `raster.*` in `loaded-libs`):

| Step | Namespaces loaded | Notes |
|---|---|---|
| `require raster.core` | 18 | |
| + numeric, math, arrays | 22 | |
| + define and call a scalar and a loop `deftm` (lazy JIT) | 29 | adds `bytecode`, `split`, `tc-extensions`, `passes.parallel.materialize`, `runtime.callsites` |
| + ode.core, linalg.core, sci.optim/roots/special, par | 39 | |
| + ad.forward | 40 | 32.0k lines total; no GPU namespace |
| + call a `par/reduce` `deftm` | 40 | nothing new |
| + `require raster.ad.reverse` | 143 | +103 |
| `require raster.compiler.pipeline` | 225 | includes 20 `backend.gpu.*` namespaces |
| JVM `compile-aot` of a dot product | 234 | additionally loads `gpu.ocl-runtime`, `gpu.ze-runtime`, `gpu.cuda-driver-probe`, `raster.dl.loss` |

Conclusions:
- The sampled CPU workloads loaded 40 namespaces. The [core audit](core-audit.md)
  found further dependencies on paths outside this sample.
- A JVM AOT workload can load GPU driver bindings. Separate requiring pipeline from
  compiling a specific function when measuring this.

Static structure:
- Typed door and compatibility door share files; no namespace belongs to the old door only.
- Upward edges: `ir → passes.parallel` 10, `passes.parallel → backend.gpu` 11, `core → ad` 4,
  `core → backend.jvm` 3, `core → passes.parallel` 2, `backend.gpu → gpu runtime` 3.
  `ir → gpu runtime`: 1 real (`distributed-plan → gpu.measurement`); the other three are
  docstring mentions.
- GPU coverage corpus (`:ocl:0`, f32): 252 functions; 239 typed-soac, 1 typed-structured-control,
  7 host-only, 5 scalar.

Downstream (`pretrained-rstr`): `gpu.core` (9 requires), `gpu.link` (3), `compiler.pipeline` (3,
via `compile-gpu-program`), `ir.link-plan` (3), and single requires of `ir.numerical-state`,
`ir.paged-kv-append`, `ir.program-stage`, `ir.kernel-executable`, `ir.attention`,
`paged-kv-append-route`, `attention-route`, `runtime.numerical-content`. Datahike and konserve are
dependencies of `pretrained-rstr` only, not of raster source.

## 3. Modules

| Module | Contents (0.2 paths) | May depend on |
|---|---|---|
| `raster-core` | `core`, `numeric`, `math`, `arrays`, `par` (macros), `types/*`, `complex`, `strings`, `traits`, `random`, `ad/forward`, `ad/jet`; `compiler/core/*`, `ir/form`, `ir/par`, `backend/jvm/{bytecode,split,valhalla}`, `backend/intrinsics`, `runtime/{callsites,native-call}` | TypedClojure, beichte, pattern |
| `raster-sci` | `linalg`, `sci`, `ode/{core,sde,pde}`, `sym`, `ga`, `spatial` | core |
| `raster-compiler` | TypedSOAC IR and passes, SegOp, scalar passes, JVM SIMD, CPU-C AOT, `compile-aot` for JVM/CPU targets, reverse AD (`ad/reverse`, `ad/normalized-*`, `ad/templates`, `ad/rrule`) | core |
| `raster-gpu` | KernelBody, kernel graph/artifact/dispatch, schedules, C-family emitters, InvocationPlan, LinkPlan, executor, drivers (ze, ocl, cuda), measurement, tuning | compiler |
| `raster-dl` | `dl`, `nn`, `quant` | compiler; gpu optional |
| `raster-state` | `ir/numerical-state`, `runtime/numerical-content`, `runtime/resident-state`, paged-KV append, KV transfer | gpu |
| not in 0.3 `modules/` | `vk`, `render`, `abm`, games, `cljs-emit`, wasm, WGSL, Vulkan par, distributed and AMR plans, `ode/multilevel_compiler`, `ode/amr_cycle_*` | stay on `archive/0.2` until re-proposed |

Notes:
- `passes.parallel.materialize` is loaded by the lazy JIT today. It moves to core with the
  bytecode backend (§10 item 1).
- `linalg/lapack` and `linalg/blas` bind native libraries; they live in `raster-sci` and load
  lazily. Core has no native dependency.
- `raster-state` is the seam to the Datahike/konserve stack. It defines content-addressed
  snapshots of resident buffers and the read/write/fork operations against the executor (§5.2).
  It contains no store handles; `pretrained-rstr` supplies the store.
- Whether reverse AD stays inside `raster-compiler` or becomes `raster-ad` is decided when it is
  ported; it depends on V2 and nothing in gpu.

## 4. Rules

R1 **Module direction.** A module's `deps.edn` lists only modules to its right in §3's
"may depend on" column. No `requiring-resolve`, `resolve`, or `Class/forName` reaches a namespace
outside the declared dependencies. Allowed exception: an optional-dependency probe behind a
single named function per module, listed in that module's README.

R2 **Layers inside `raster-compiler` and `raster-gpu`.**
```
ir (value definitions + validators) → passes → backend → plan → runtime
```
A namespace requires only its own layer or one to the left. Enforced by a test that parses `ns`
forms and lazy-resolve symbols; the allow-list starts empty in 0.3.

R3 **Values are data with one validator each.** No consumer recovers meaning from symbol names,
marker arities or emitted text.

R4 **Declines are data.** A transformation returns a validated value or
`{:declined reason :op op}`. It never selects another route silently. The coverage report is the
aggregation of declines.

R5 **One door, one executor.** The only public GPU entry is `compile`/`lower` returning
`Compiled`/`Prepared`. The only runtime that executes device work is the LinkPlan executor.

R6 **No workload names in passes or backends.** Attention, GEMM, paged-KV and the like are either
a schedule of a structural SOAC pattern or a registered intrinsic with an op-descriptor (§5.4).

R7 **AD is a client.** `compiler/core` does not require `ad`; AD registers its type-checker
extensions and descriptors from its own side.

R8 **Port rule.** A file enters 0.3 only if (a) its module's tests pass with only that module's
declared dependencies on the classpath, (b) it brings the tests that pin its behaviour, minus
any that assert on emitted source text, and (c) files over 1,500 lines are split by value or
phase as part of the port.

R9 **One owner per fact.** TypedClojure owns source analysis, including
lexical resolution and source types. Extensions must preserve the checked
children of their operation. Raster owns method selection and numerical
representation. Rewrites consume validated evidence and record new
definitions, conversions and dependencies. A backend may reject a missing
fact. It cannot recover a source type from an operation spelling. Existing
heuristic inference is migration debt, never precedent for a new pass.

## 5. Compiler and GPU model

See [inspectable compiler passes](compiler-passes.md) for the staged planning experiment, its relation to these values and the REPL workflow.

### 5.1 Values

| # | Value | 0.2 namespace | Produced by | Consumed by | Module |
|---|---|---|---|---|---|
| V1 | checked, resolved, selected and represented program (§5.1a) | `core.walker`, `core.inference` | checked frontend | CPU, AD and V2 import | core |
| V2 | TypedSOAC program | `ir.soac-dialect` | typed frontend | fusion, AD, scheduling | compiler |
| V3 | ParallelProgram | `ir.parallel-program` | typed route | scheduling, emission | compiler |
| V4 | SegOp | `ir.segop` | `soac-lower` | JVM SIMD, kernel bodies | compiler |
| V5 | KernelBody | `ir.kernel-body` | body passes | C-family emit | gpu |
| V6 | KernelArtifact, KernelGraph, KernelDispatch | `ir.kernel-*` | emit | LinkPlan | gpu |
| V7 | InvocationPlan | `ir.invocation-plan` | `lower` | LinkPlan | gpu |
| V8 | LinkPlan | `ir.link-plan` | `invocation-link` | executor | gpu |
| V9 | Compiled, Prepared | `gpu.compiled` | `compile`, `lower` | user | gpu |

These are responsibilities. V7 arises during V3 promotion, and the graph in V6
precedes emission. Keep immutable templates distinct from V8 bindings to live storage.
V4/V5 is a proposed module boundary. The [dependency audit](gpu-audit.md) identifies
imports that must first be separated. Current reverse AD mostly runs on V1 forms.

### 5.1a Frontend nanopasses

One traversal of the checker produces V1a with the facts of V1c and V1d
recorded at its nodes: [the typed program](typed-program.md). The import
translates and validates them. It decides none again.

| Value | Producer | Invariant checked at handoff |
|---|---|---|
| V1a checked tree | TypedClojure under the defining namespace, with Raster's rules for calls, loops, branches and array forms | Every node has a type or is explicitly unknown. Failures of the checker and undecided literals are reported. A clean root alone does not imply complete child evidence. |
| V1b resolved program | Lexical import | Scoped IDs preserve binding identity, argument order, branch scope, exceptions and simultaneous carries. No source reconstruction or second macro expansion. |
| V1c selected program | Raster dispatch, asked by the checker's rule for calls | Every static call records the selected definition, source operation, dependencies and guards. Otherwise retain an explicit dynamic call or decline. |
| V1d represented program | The literal rule and numerical representation | Each parameter, operand, result, branch join and loop carry has a compatible carrier or an explicit conversion. Representations follow the numerical contract. |

These are refinements of V1, independent of device placement. Admission checks
can reject unsupported boundary carriers before selection. Validate all
exits before execution. Preserve observable ordering and never restart a
partially executed program following invalidation. AD and parallel lowering
must declare which refinements they consume and which evidence they
preserve or invalidate. Pattern may express transformations over these
values. Pattern matches confer no authority to change semantics.
V1 records [conversion semantics](numerical-model.md#conversion-semantics)
at the operation that consumes a value. Every primal and derivative
lowering must preserve the same completion point and exception order.

For typed JVM methods, V1a consumes the same declared parameter carriers
as the typed implementation. The analyzer selects the host descriptor.
V1b preserves the original operand carriers separately from the parameter
classes that the analyzer writes on uses. V1d requires an exact match or
an explicit conversion with specified semantics. See the [host audit](host-evidence.md).

For inline expansion, V1a may retain the checked invocation as provenance.
Only the expansion defines executable evaluation order. Never pair arguments
by position across this boundary. V1b requires lexical links valid in scope
and an explicit correspondence for any checked fact transferred to emitted
code. Missing correspondence leaves that operation opaque or declined.
See the [inline experiment](inline-evidence.md).

A future Klara frontend may enter at V1b with equivalent checked evidence.

### 5.1b Resource evidence

The [resource semantics](resource-semantics.md) connect V1 binding, escape
and effect evidence to V2 logical access footprints and V8 reservations.
Prove the equivalence of a destructive realization and separately authorize
its physical access. The inherited buffer-fusion pass has open counterexamples
and cannot serve as the uniqueness checker. Explicit mutation retains the
source alias and failure contract.

### 5.2 Executor (rewritten, §5.3)

The [execution contract](execution.md) refines the portable planning, runtime and provider boundaries for the v0.3 experiments.

The [resident memory contract](resident-model.md) separates content versions,
recording ownership and allocation retirement. Its executable oracle is the
first differential gate for D.

Input: a validated LinkPlan and a device. State: one owner per distinct owned allocation ID, checked node views and leases on imported
caller buffers; one bound step per LinkInstance in plan order; logical events mapped to driver
handles.

Operations: `instantiate`, `write` (host → node, whole or range), `run`, `read` (node → host,
whole or range), `lease`/`release` an output, `snapshot`/`restore` a node (used by
`raster-state`), `measure`, `close`.

Driver interface (per backend: Level Zero, OpenCL, CUDA): compile module, allocate, free, copy
in/out with ranges, launch with a concrete LaunchGeometry, event wait/release. Nothing else.

Adaptation attaches at two points only: `measure` returns device timings keyed by LinkInstance id,
and KernelDispatch is the only place an alternative schedule is selected. Facts of the hardware, estimates and measurements all come back from 0.2:
[what a machine is good for](tensors.md#what-a-machine-is-good-for) says what exists in the new route and what is still to come.

Multi-device is out of scope for 0.3 but the executor must not preclude it: a LinkPlan names its
target, and the executor holds no global session state.

### 5.3 Written fresh rather than ported

- The V1 importer and validators (§5.1a), retiring the corresponding legacy paths as coverage moves.
- The executor and driver interface (§5.2), replacing the session API, record/replay, chains,
  bare kernel-graph binding, `PreparedParallelProgram`, and the non-plan parts of `gpu.link`.
- Pipeline orchestration: one entry namespace per target, each requiring only its own passes.
  JVM `compile-aot` must not load any gpu namespace or driver.
- Hardware detection: a description passed in as data. The compiler does not probe drivers.

### 5.4 Workload-named code

Each of the 36 `workload-named` ledger rows (11k lines) is ported as exactly one of: a schedule
entry keyed by a structural pattern and named for the structure; a registered intrinsic; or not
ported. `raster-state` keeps paged-KV append as an intrinsic because `pretrained-rstr` depends on it.

## 6. Gates

A module is released, and a port PR merges, only if all hold.

G1 **Numerical.**

| Workload | Module under test | Oracle |
|---|---|---|
| DP5 Lorenz, lazy JIT | core + sci | reference trajectory |
| Lotka-Volterra four-partial Dual sensitivity | core + sci | finite differences |
| DP5 Lorenz, `compile-aot` | compiler | lazy JIT result |
| MLP and LeNet train step, `compile-aot` | compiler + dl | uncompiled `deftm` |
| MLP train step via `Compiled` | gpu + dl | JVM result |
| Gemma decode N tokens, contiguous and paged cache | gpu + state (in `pretrained-rstr`) | CPU token ids |
| QLoRA step | gpu + dl | CPU gradients |
| One PDE stencil step | gpu | JVM result |

G2 **Performance.** Within 5% of the number recorded for the same workload on `archive/0.2`, same
machine, Valhalla JDK for CPU, one named device for GPU. The March figures in CLAUDE.md are not
the baseline; phase A re-measures.

G3 **Coverage.** The corpus ratchet, re-based onto the 0.3 door, does not regress.

G4 **Isolation.** Each module's test suite passes with only its declared dependencies. For
`raster-core`: `loaded-libs` after the G1 core workloads contains no namespace outside core and sci.

G5 **Size.** Each module has a line budget set when its port starts (source and tests
separately). Exceeding it needs a written reason in the PR.

Test policy: validator tests per value are the unit tier; G1 is the integration tier; tests that
assert on emitted source text are not ported; a test of an unported module is not ported.

## 7. Formal model (Ansatz)

Model small observable contracts before implementing high-risk changes. Keep Ansatz in a
separate source root. The [pilot](../../verified/launch.clj) proves two fixed-width arithmetic
properties and compares the model to the existing JVM evaluator. See [Phase A](phase-a.md)
for proposed ownership and replay models. [B0](numerical-model.md#8-evidence-and-limits)
adds executable traces and four arithmetic lemmas with explicit assumptions.

## 8. Phases and packages

| Phase | Package | Output | Owner / reviewer |
|---|---|---|---|
| A | A1 Baseline | G1 harness and G2 numbers on a pinned 0.2 commit. Archive at cut-over (§10) | Fable / — |
| A | A2 Ledger review | every `REVIEW*` row and every **[confirm]** resolved | Fable / — |
| B | B0 Numerical model | Review value, specialization, memory and whole-cluster contracts before extraction | — |
| B | B1 `raster-core` | audited core set ported; G1 core rows, G4; released as 0.3.0-alpha | Sol / Opus |
| B | B2 [checked frontend](package_B2_frontend.md) | V1 contracts, coverage and differential CPU experiment | independent review required |
| B | B3 `raster-sci` | ported on core | Sol / Opus |
| C | [C1](package_C1_array_programs.md) `raster-compiler` IR + [passes](compiler-passes.md#c1-extraction-and-rewrite-boundaries) | V2–V4 with validators, R2 test | Opus / Sol |
| C | [C1a Consolidation](package_C1a_consolidation.md) | one [typed program](typed-program.md), order-independent aliasing, preserved failures, one train step end to end. step 5 remains a release obligation | Opus / Sol |
| C | C2 JVM/CPU AOT entry | `compile-aot` without gpu on the classpath | Opus / Sol |
| C | [C3 Reverse AD](package_C3_reverse_ad.md) | ported onto C1; R7 | Opus / Sol |
| D | D1 `raster-gpu` IR + emit | V5–V8, C-family emitters. Started: [device schedules](compiler-passes.md#device-schedules) for map, reduce and scan, CUDA only | Sol / Opus |
| D | D2 Executor | §5.2 written fresh against one driver (CUDA here), then a second device API. Started with [shape-bound local batches](execution.md#compiled-local-batches), one device and calls that wait | Sol / Opus |
| D | D3 `raster-state` | snapshot/restore and paged-KV on the executor | Sol / Opus |
| D | D4 Decoder cut-over | `pretrained-rstr` on `Compiled`; remaining declines listed | Fable / both |
| D | D5 `raster-dl` | ported; GPU rows of G1 | Sol / Opus |
| E | E1 Adaptation | measurement-driven KernelDispatch selection | — |
| E | E2 Multi-device | Project a checked cluster schedule onto local LinkPlans. Recover distributed and AMR fixtures as needed | — |

The [precision and weight migration gates](weights.md) apply from C1 through D5.
Preserve numerical conversions in the typed program, validate physical layouts
separately and account for every plane in resident execution. Require decoder
and frozen-base training parity before retiring their inherited paths.

Order and risk:
- B2 tests V1 before further extraction. Production replacement requires its own review and the existing B1 release gates.
- C2 is the first real test of the split: it fails if the typed route cannot be separated from
  the GPU emitters at V4/V5.
- D4 is the test of the last three months of GPU work. If the decoder cannot reach parity on the
  typed door, its decline list is the backlog, and `compile-gpu-program` is ported temporarily
  into a clearly named `compat` namespace in `raster-gpu` rather than kept as a second door.

Each package brief given to an agent contains: this spec's relevant sections, the ledger rows in
scope, the module line budget, and the exact gate commands. Review is by the other model family.

## 8a. Process

Apply the [porting process](porting.md) to every change, including new code.
The [live inventory](ports.edn) records extracted units and outstanding splits.

Lessons from 0.2, each paired with the rule that replaces it.

| What happened in 0.2 | Rule in 0.3 |
|---|---|
| New layers were added beside old ones; nothing was retired | A package that introduces a replacement names what it removes, and the removal is in the same PR series |
| Performance regressed unnoticed (`compile-aot` DP5 3.2x slower than lazy JIT) | G2 runs on every package merge, on one fixed machine and JVM; a surviving-dispatch warning on a gated workload is a failure |
| Work was specified by campaign prose and grew by ledger entries | Work is specified by this document's hierarchy: module → value/layer → package → brief. A package brief fits on one page and cites the sections it implements |
| Tests pinned emitted text and accumulated per PR | Two tiers only: one validator test per value, end-to-end oracles per module. Line budgets for source and tests are part of the brief |
| Scope expanded (distributed, AMR, web) before the single-GPU path was adopted | A capability enters a module only when a gated workload needs it. Anything else is a proposal against the archive |
| Agents reviewed their own family's code | Author and reviewer are from different model families; the reviewer gets the brief and the diff, not the author's rationale |
| Environment drifted silently (the Valhalla build directory was removed on 2026-09-01 and benchmarks stopped being run on it) | Gate commands check their prerequisites and fail loudly; the baseline file records JVM build, commit and device |
| Agent worktrees piled up (577 registered on 2026-12-01: 486 under `.internal/worktrees`, 7.5 GB; 69 pointing at deleted `/tmp` paths) on a disk that is 99% full | A package brief names its worktree. The worktree is removed when its PR merges or is abandoned; `git worktree list` is checked at every package boundary and must show only active packages |

Hierarchy of documents (nothing else is normative):
1. This spec — modules, values, rules, gates. Changes by explicit revision.
2. One page per module — its values, its public surface, its line budget.
3. One page per package — scope, ledger rows, removals, gate commands, done-criteria.

Cadence: one package at a time per module; at each package boundary a short review against the
spec (does the spec still describe what was built?) before the next brief is written. If a
package cannot meet a gate, the outcome is a spec revision or a recorded decline, never a
workaround in code.

## 9. Documentation

0.3 `design/` holds this spec (promoted from `.internal/` once agreed), the type-system and
autodiff documents, and one page per module. Campaign and evidence ledgers stay on `archive/0.2`.
PR-level evidence lives in the PR.

## 10. Phase A findings (2026-12-01)

Work happens on branch `v0.3` (worktree `~/Development/raster-0.3`, from `origin/main` @ 55006365f).
`main` keeps receiving 0.2 fixes; the archive tag and branch are cut when `v0.3` merges.
Module assignment for all 430 source namespaces: `design/v0.3/ledger_03.tsv`.

| Module | Files | Lines today | Note |
|---|---|---|---|
| core | 45 | 27.9k | 40 from the load probe plus small leaf namespaces (`noise`, `tree`, `knn`, `tausworthe`, extra `types/*`) assigned by default — review |
| sci | 36 | 14.9k | |
| compiler | 117 | 67.6k | includes reverse AD |
| gpu | 135 | 67.3k | includes ~11k workload-named, ~11k executor to rewrite |
| dl | 22 | 13.7k | |
| state | 9 | 2.5k | |
| pipeline.clj | 1 | 3.0k | rewritten as per-target entries |
| archive | 65 | 17.3k | distributed, AMR, wasm/WGSL, Vulkan, `vk`, `render`, `abm`, compatibility-door-only files, dead leaves |

Resolved:
1. `passes.parallel.materialize` (131 lines) is called once from `bytecode.clj:1084`. It moves
   into core with the bytecode backend.
2. The initial KernelBody inventory missed nine direct compiler pass consumers
   and transitive CPU dependencies. See the updated [GPU audit](gpu-audit.md).
3. Move DL template registrations to DL. Also remove the delayed dependency on DL loss
   in scalar effects and the direct reverse AD require of DL NN. See [AD audit](ad-audit.md).
4. Three of four `ir → gpu runtime` edges were docstring mentions. The real one
   (`distributed-plan → gpu.measurement`) is archived with distributed.
5. AMR and multilevel code (`ode/amr_*`, `ode/multilevel*`, `ir/amr_*`) has no user outside its own
   11 test files and no downstream user. Archived.
6. Dead-leaf check (no source referrer, no downstream referrer): archived are
   `passes.parallel.simd`, `core.shared-memory`, `passes.parallel.schedule-support`,
   `passes.placement`, `gpu.structured-loop`, `passes.scalar.hoist`, `ad.fixed-point`, `raster.gpu`.
   Kept for now because tests exercise them as entry points: `ad.normalized-device` (4 test
   files), `ad.normalized-map-runtime` (15), `gpu.dispatch-benchmark` (6),
   `backend.gpu.layout-transform` (5), `compiler.coverage` (2). `ir.program-stage` goes to state
   (one downstream user).

Baseline (G2):
- The Valhalla source checkout is intact (`~/Development/valhalla-jdk`, `lworld` @ 775bcc5bdf2,
  clean), but its `build/` directory had been removed (directory mtime 2026-09-01). Rebuilt
  2026-12-02 from the same commit with capstone hsdis bundled; GCC 15.2 needs
  `--disable-warnings-as-errors`. Upstream `lworld` is now at 12e87d09246 (not fetched, more than
  nine months ahead). Decision: baseline on the February build; a current-`lworld` build is a
  later comparison, not a prerequisite. The committed `perf_baseline.edn` is keyed to a different, 8-core
  machine. Record fresh runs per host and JVM as decided in §11. The provisional numbers below
  were collected without reliable load isolation and cannot serve as G2 baselines.
- Provisional DP5 Lorenz run on JDK 25, this machine (`.internal/baseline_ode_jdk25.txt`), medians:
  type-hinted Clojure 1121 µs, lazy JIT 534 µs, `compile-aot` 1730 µs. `compile-aot` is 3.2x
  slower than the lazy JIT and the compiler warns that two dispatch calls
  (`ode.core/make-cache`, `ode.core/->DP5`) survive undevirtualized. In March (Valhalla, other
  machine) `compile-aot` was the fastest tier at 400 µs versus 741 µs lazy. Treat as a suspected
  0.2 regression in the AOT ODE path: G2 for this row is gated against the lazy-JIT number, and
  the surviving-dispatch warning must be gone in 0.3.
- The same run ends at different states for the Clojure and Raster solvers at t=100. Lorenz is
  chaotic, so this is not evidence of a bug by itself, but t=100 is not an oracle. G1 for DP5
  compares solvers at a short horizon (t=1) to a stated tolerance, plus step count.
- Devices visible to OpenCL here: Intel Arc (integrated), PoCL CPU, Intel CPU runtime.

## 11. Open items

1. Baseline JVM: decided (February Valhalla build, plus stock JDK 25 as a second row).
2. A2 classified the original core references and annotated the GPU rows. Review proposed moves before B1.
3. Decide `raster-ad` versus AD inside `raster-compiler` at package C3.
4. Choose the first ownership or replay model after the arithmetic pilot (§7).
5. C1 decisions of 2026-12-19, stated in the [numerical model](numerical-model.md)
   (literals, declared destination writes, equal extents, compiled receivers)
   and tracked in the [C1 brief](package_C1_array_programs.md):
   host `loop` and `if` around array operations are admitted by the checked
   frontend and carried in V3, not spliced into walker-route code; a
   destination is an argument of `broadcast`; masked and indexed writes
   (`effect-map`) return in D1 with the finite-volume code.
6. The checked program records literal conversions. The live compilation
   entry tracks the method selected and detects changes to the method table.
7. [C1a](package_C1a_consolidation.md) sets the consolidation obligations.
   Literals flow forward only. A destination shares storage with no other input.
   The checker relaxation proposed on 2026-12-19 was withdrawn because it
   rejected `(n/+ 2 3)` at `long`. The CPU and CUDA schedule experiments in
   §15 continue alongside the remaining legacy checks in step 5.
8. The [live and linked code contract](numerical-model.md#live-and-linked-code)
   governs redefinition. A live entry follows its definitions. An explicitly
   linked artifact keeps its basis. The inherited compiler and loaded device
   functions still keep their definitions.
9. Closed 2026-12-25: `raster.numeric` replaces Clojure's operators in a
   namespace that opts in. The [numerical model](numerical-model.md#rasters-operators-beside-clojures)
   states the contract and the two results that differ. Left open: exact
   ratios, and inlined primitive arithmetic in a plain function.

## 12. Proposed revision for the CUDA host (2026-12-15)

The 0.2 reference here is `676ac1f2`, including #1575–1577. The earlier measurements in
§2 and §10 describe the original host. The local branch combines this reference with the
design commit `f225a297`. Keep both parents. At cut-over archive the then-current 0.2 tip,
check for missed fixes and merge normally. A new source layout needs no history rewrite.

### Start with evidence on both sides of the compiler

Keep B1 first for delivery. Before extraction, pin one example each of scalar dispatch,
a differentiated recurrence, and a dependent GPU launch pair. Preserve their observable
behaviour through each move. Use JDK 25 locally for A1 and collect Valhalla separately.
The ODE suite belongs in cross-module tests. Test the core jar alone in a fresh JVM too.

The CUDA probe uses the existing typed array fixture, one emitted KernelArtifact, two
KernelCalls with reversed buffers and three ordered replays per upload. The tail crosses a
256-thread block boundary. Every element must equal its input divided by 64, on both runs.
Run in a fresh JDK 25 process with CUDA headers in CUDA_HOME/include and NVRTC on the loader path.

```sh
clojure -J--enable-native-access=ALL-UNNAMED -J--add-modules=jdk.incubator.vector -J-Xss8m \
  -Sdeps '{:paths ["src" "modules/raster-core/src" "test" "bench"]}' -M -m raster.cuda-handoff
```

On the RTX 3080 Ti the low-level path passes and reports zero child leases. The public
Compiled path reaches instantiate! and rejects :cuda:0 as compile-only. runtime-root's
shutdown-construction! deliberately refuses teardown of an ever-live root. Zero child
leases alone cannot certify a clean shutdown. cuda-execution submits individual launches
on a stream. This is neither a native CUDA Graph measurement nor a public G1 pass.

### Decisions to test before moving large files

1. **Core and AD.** Trace a resolved numeric overload from V1 to V2. Preserve operand and
   result types, promotion, overflow and floating-point behaviour. Test constant evaluation,
   differentiation and lowering independently. An extensible dispatch name alone licenses
   none of them. Put optional rules with their owners and test unsupported overloads.
   Use a recurrent sum with a nonlinear exit, zero trips, shared bindings and a retained
   trajectory. Compare primal results, gradients, saved bytes and allocation growth.
   Foerster's 608-observation and panel models are external stress cases.
2. **Planning.** Draw the actual producers and consumers of V6–V9 before porting. Prepared
   should contain reusable data. An instantiated executable owns live resources. Use the
   same validated LinkPlan for execution and inspection. Check read/write ranges, aliasing,
   ownership and completion dependencies before allocating. Keep device identity explicit.
3. **Execution.** Try CUDA first for D2 here. Keep the proven ABI, launch, NVRTC and transfer
   tests. Replace session orchestration once. Run the pair through the public entry and
   trace transfers, allocations, compilation count and completion. Require a fresh input,
   a leased output held across reuse, partial initialization failure, a failed submission,
   explicit close and successful reopen. Compare an equivalent OpenCL or Level Zero run on
   the laptop before fixing the driver contract. Native capture is a later optimization
   of a validated plan if host submission time warrants it.
4. **Adoption.** Use one real decoder block and a forked cache before scaling to Gemma.
   Check logits and untouched sibling state against CPU. Verify training with the pinned
   finetune source and CPU gradients once that checkout is available. Compile global placement, communication,
   storage lifetimes and scheduling within an allocated cluster. Keep live transport,
   allocation and resource provisioning with runtime providers. Exercise local plans
   as projections of those contracts before adopting multi-host execution.

For every migrated example record the old route to retire. Remove it after its last
caller moves. A decline is useful evidence. A second production path would invalidate
the exercise.

## 13. Boundary review of the memory experiments (2026-12-17)

Review: four rounds by Codex found the defects fixed below. A fifth Codex
round could not run (usage limit until 2026-12-21). An independent Claude
review of `c0f5675b` found no unsafe admission or divergence within the
contract and reported the recovery gap, fixed below. §8a still requires
the cross-family review before acceptance.

This is the §8a review at the end of the resident and external memory
experiments: [resident model](resident-model.md), [execution](execution.md)
and [external memory](external-memory.md). It checks whether this spec still
describes what was built. Nothing here moves code. An independent review
found two defects in the model, fixed below.

### Decided: an operation may read within a lease

A lease pins one version of a range. An operation's read names a held
lease, for its whole span, or `{:lease t :span s}` with `s` inside it. This
separates permission from access, as the
[resource semantics](resource-semantics.md) require. A planner's footprints,
such as halo reads, tiles or a partial page, need not match how the caller
partitions its leases. Safety is unchanged: the lease already excludes
writers over its whole span, and an outstanding read protects its own
range after the lease is released. A copy's width is the read's width.
The input contract:

* Every request is parsed once, before the transaction and outside its
  retry loop, into fresh data rebuilt from scalar fields: reads, writes,
  placement reads, writes and root generations, batch views and leases,
  narrowed spans, attach kinds and version queries. Placement, width
  checks, generation checks and admission use only the parsed request, so
  no caller code runs inside a transaction.
* Spans are fixed-precision `[lo hi]` with `0 <= lo <= hi`, so width
  arithmetic cannot overflow. Sorted maps are refused as requests and
  descriptors. `persist!` accepts only a lease. `invoke!` refuses
  non-callable driver callbacks before reserving; callbacks must accept
  the arity they are called with.
* The owner's leases and operations are opaque tokens, checked by type
  before any lookup. The oracle's handles are data by design; it checks
  their shape and owner before lookup.
* A malformed request is refused, never thrown, and oracle and owner refuse
  the same requests.
* Preconditions, not refusals: the receiver is an owner, constructors take
  a map of natural capacities and throw otherwise, root IDs and content
  identities are immutable values, and caller collections realize without
  throwing. An exception raised while realizing one propagates before any
  state changes. The [oracle](../../verified/b0/resident.clj)
and [D2 owner](../../modules/raster-core/src/raster/runtime/owner.clj) implement the same rule.

### Fixed: versions are positional

Every byte of a write used to carry the same version. After a partial copy,
two different bytes compared equal, and a persistent root could seal with
durable bytes that differ from its visible bytes. Owned versions now record
the byte's offset in its write, like imported content. Sealed roots refuse
writes by origin, not by the truthiness of their content identity.

### Fixed: recovery forgets unpersisted writes

Recovery used to restore each persistent byte's durable version. A write
completed, failed or outstanding after the last persist may already have
reached the file through writeback, so two roots could report equal
versions over unequal bytes, and the root could seal at once. Such bytes
now become unknown in both views and cannot be read or sealed until
rewritten. All three fixes apply to oracle and owner, with regressions that
fail without them.

### Destinations

| Experiment | Responsibility | Destination |
|---|---|---|
| [raster.runtime.owner](../../modules/raster-core/src/raster/runtime/owner.clj) | Versions, leases, admission, completion, durability, sealing, recovery, atomically across allocations | Done 2026-12-27: `raster-core`, which requires nothing for it and does not load it |
| [b0.resident](../../verified/b0/resident.clj) | Finite byte oracle | Verification only, never on a production classpath |
| [command_plan](command_plan.clj) | Dependencies, pool effects, placement checks | Portable planner (open question 2) |
| [command_device](command_device.clj) | Binding commands to roots, invoking through the owner | Executor, §5.2 |
| [cuda_commands](cuda_commands.clj), [opencl_commands](opencl_commands.clj) | Driver tables | `raster-gpu` providers |
| [paged_access](paged_access.clj) | Host evaluator of `:paged-causal-append`, runs and footprints | `raster-state`, the registered intrinsic of §5.4 |
| [paged_device](paged_device.clj) | One recording per shape, versioned descriptor input, derived reservation | Split: recording with a versioned descriptor goes to the executor; append and attention commands go to `raster-state` |
| [host_transfer](host_transfer.clj) | Direct, pageable and staged-ring transfers; ring download; restore composition over the pool and store | Realizations go to providers. Restore composition goes to `pretrained-rstr` |
| [kv_snapshot](kv_snapshot.clj) | Chunks, packs, routes, BLAKE3, file I/O, export composition, inherited download, owner-mediated staging and persistence | Store and export composition go to `pretrained-rstr` (§3 keeps store handles out of `raster-state`). The inherited download is a provider realization |
| [paged_pool](paged_pool.clj) | Routes, page choice, `settle` | `pretrained-rstr`, as the application owns page selection (execution.md) |
| [kv_plan](kv_plan.clj), [kv_device](kv_device.clj) | One chunk per append, recorded afresh | Short-route correctness reference only. Retire once the paged path covers the contiguous G1 row |
| [training_device](training_device.clj) | Weight rotation across two bindings, output lease retirement, snapshots, allocation closure | Training client of the executor, D5 |
| [joint_plan](joint_plan.clj), [joint_ordered](joint_ordered.clj) | Delayed storage layout and residual planning for ordered pullbacks; `joint_plan` also emits host C and OpenCL | Storage planning goes to the compiler, C3: it produces placements and owns no allocation. The emitter goes with the C-family backends |
| [joint_resident](joint_resident.clj) | Ordered pullbacks executed over owned storage | C3 client of the executor |
| [cuda_ad](cuda_ad.clj) | Split and fused map AD through the owner on CUDA | C3 client of the executor |

The owner, `command_plan` and `paged_access` require nothing. The store and
pool depend on the device fixtures, never the reverse.

### Where the spec no longer describes what was built

* §5.2 lists `snapshot`/`restore` as executor operations, and §3 and D3
  assign snapshots to `raster-state`. The model composes them from lower
  transitions: `attach` of a sealed root, copy writes that inherit content
  versions, `persist` and `seal`. The open point is which layer owns that
  composition. The tested one lives in the application stand-ins.
* §5.2 has one owner per owned allocation inside the executor. D2 is one
  owner that admits, publishes and retires across several allocations in
  one transition, and it also governs host, mapped and persistent roots
  without a device. A CPU simulator that keeps large intermediates
  off-heap needs it, while §5.3 forbids JVM `compile-aot` from loading any
  GPU namespace or driver and C2 requires `raster-gpu` absent from the
  classpath.
* The planner boundary is unresolved rather than contradictory. §3 puts
  InvocationPlan and LinkPlan in `raster-gpu`. [Execution](execution.md)
  calls the split provisional and proposes moving pure validation and
  scheduling into the compiler module. Moving `command_plan` there would
  take dependency ordering, pool effect ordering and placement checks out
  of the `plan` layer of `raster-gpu`. LinkPlan binding to live storage
  would stay.

### Open questions for the next revision

1. **Where the owner lives.** Decided 2026-12-27: in namespaces that load no
   GPU library and that nothing else loads by default. What counts is that
   nobody has to load what they do not use; a module of its own follows only
   when a dependency asks for one (§14). The CPU path and `raster-gpu` both
   use them.
2. **Where the portable planner lives.** Decided 2026-12-27: the checks of
   dependencies, order and placement are in `raster-compiler` and serve a CPU
   walk, OpenCL queues and CUDA graphs alike, as `command_plan` does.
3. **Who composes snapshot and restore.** `raster-state` as a public
   operation over owner transitions and provider realizations, or the
   application, with `raster-state` supplying only checks.
4. **Whether `settle` becomes an owner transition.** It exchanges held
   leases for a new covering partition in two transactions, retaining before
   releasing. Only routes use it. Decide when a second workload, such as
   SMC resampling over resident state, needs the same exchange.

### Not yet established

The application stand-ins are tested but carry no gate. Throughput numbers
in [external memory](external-memory.md) are local measurements, not G2
baselines. Ansatz covers per-byte reservation counting, not the interval
owner, positional versions or the read rule.

## 14. Goal and boundary principle (2026-12-17)

**Goal.** Raster is a numerical compiler that can be read and changed end
to end from the REPL, and that plans, adapts and executes compute workloads
from one machine up to a data center or scientific cluster. It must also be
as easy to pick up as Julia: the typed-dispatch DSL works alone.

**Boundary principle.** A module boundary exists where code needs something
outside the JVM: a native library, a toolchain or hardware. Everything else
is layered inside one pure-JVM body and the layering is enforced by the R2
test. This refines §3. It adds no modules.

| Needs only the JVM | Needs something external |
|---|---|
| Dispatch, numerics, lazy JIT, forward AD (loadable alone) | BLAS and LAPACK (OpenBLAS) |
| Checked frontend, scalar and array passes, reverse AD | CPU-C emission (a C compiler) |
| JVM SIMD through the Vector API | CUDA, OpenCL and Level Zero providers |
| Storage planning, the portable execution planner | WASM for ClojureScript (to be revisited) |
| The memory owner: versions, leases, reservations, recovery | Stores for snapshots (in `pretrained-rstr`) |

Consequences:

* The planner and the memory owner are data and pure JVM code. They do not
  live behind a GPU dependency. This answers §13 questions 1 and 2: a
  CPU-only workload uses off-heap memory and planning without any provider.
* A provider is small: compile, allocate, copy, launch, wait (§5.2). Device
  facts enter the compiler as data.
* HotSpot C2 vectorizes less than LLVM. The pure-JVM path is the portable
  baseline with explicit SIMD. Native backends are the performance path,
  each optional.
* "Loadable alone" is a load-time property, checked by G4: requiring the
  DSL loads no compiler namespace. Whether the pure-JVM layers ship as one
  artifact or several is a packaging decision, deferred.

### North star

[The compiler north star](../compiler-north-star.md) says what the compiler is for:
simulation, and inference that uses the inside of a simulator, with neural
networks as one kind of program among them. It holds for 0.3, and so do its
rules against drift (§10). For 0.3 this means:

* An accepted design is tried on simulators as well as on networks. The programs
  are in [§15](#15-from-one-axis-to-tensors).
* A program says what is computed. The schedule says where, in what order, in which tiles and
  with what kept in memory. For a loop over time it also says
  how it is integrated and what is saved for the derivative. Schedules are data.
* Fidelity and precision are choices of a schedule with an error that is stated,
  never a silent replacement.

What it describes as built is 0.2, and 0.3 has a small part of it today.

### Baseline: what the 0.2 compiler does

The 0.2 compiler is the measure of what 0.3 must reach, in capability and
in speed. It is not the measure of how. It fuses and vectorizes array
programs on the JVM, differentiates whole training steps, plans buffers,
lowers to CUDA, OpenCL and Level Zero, runs resident and paged decoders
and plans distributed and AMR work. 0.3 keeps that reach on one checked
program, so that each of these is a pass over the same values.

* **Capability.** Every inherited family has a package in the
  [C1 roadmap](package_C1_array_programs.md#inherited-functionality). A
  family leaves the root tree only when its workload passes on the new
  path.
* **Speed.** G2 compares with `archive/0.2`. The hardest known row on the
  JVM is map then reduce at 4,096 doubles: 898 ns with 0.2's SIMD, about
  3,700 ns on the JVM in 0.3 today, and 900 ns with 0.3's native code
  (`raster.compiler.native`), with permission to reassociate. The JVM
  follows with C1 slice 3.
* **Simplifications.** A rule that narrows what 0.2 accepted says so,
  says what the user writes instead, and is recorded in the package page.
  It may refuse a program. It may not give another answer silently.
* **Results.** 0.2 is a reference for results, not the definition. Where
  it disagrees with the [numerical model](numerical-model.md), the model
  decides and the difference is listed.

## 15. From one axis to tensors

[The design](tensors.md) is a draft for review: values with any number of axes, equations over named
axes with index maps, schedules as data with a checker of their own, and a plan
that says where each buffer lives. It lists the seven programs that it has to express,
four of them from simulation. Agreed on 2026-12-28 is the rough order: tensors with fusion and derivatives come
before the Vector API, several CPU threads, a fast `exp` for GPUs and the rest of reverse AD.

The review of the same day (Codex, on `692c905b..92c6820e`) asked for these before a schedule can be
edited or searched, and they are part of the order in the design:

* A checker that does not trust the pass that made the schedule.
* Permissions as a set and not one keyword. (Done, with a report of the functions that are called.)
* One way to execute. `raster.gpu.device` consumes a checked local plan
  with concrete placement evidence at reservation. Unification with the
  recorded graph experiments in §5.2 remains open.
* A record of what each rewrite did, on the equations, as `:decisions` has it for schedules only.
* Resolved the R2 dependency in the launch interface. `passes/launch` defines
  parameters and physical extents for both C and CUDA. Workspace planning
  and code emission consume that description independently. The workspace
  checker validates the module's descriptors against its schedule. This
  check does not establish equivalence of the emitted machine code.

The current search surface is narrower than arbitrary schedule editing.
The CPU accepts checked loop choices. The synchronous CUDA experiment
varies independent widths and shared read depths while keeping fold order
fixed across trials. With explicit `:reassociate`, the reduction schedule
may choose between a grid and a block tree per mapped point. The choice
depends on the checked access pattern, state size, fixed cut and bound
dimensions. The independent width and timing results do not decide it. Rebuild a schedule from those choices. Rewriting a compiled module
in place or asynchronously reusing its workspace is outside this contract.
See [device schedules](compiler-passes.md#device-schedules) and the
[diffusion experiment](tensors.md#9-order-of-work).

The [resident trajectory contract](execution.md#resident-trajectory-checkpoints)
extends that local plan across repeated immutable steps. Its budget covers
live allocation capacities including optional adjoint flags. The application
supplies limits and the terminal cotangent. The compiler chooses checkpoints
before upload, independently of timing and provider recording support.

[Resource composition](resource-semantics.md#composition-across-lexical-scopes)
now covers ordered nested calls and escaped derivative environments.
One address space can share private slots across lexical scopes after
their last consumers. The local command plan still owns intra-call
workspace placement. The [resident scope runner](execution.md#resident-ordered-scopes)
binds these slots under the interval owner, with an explicit limit on
additional pool capacity. [Joined execution](execution.md#joining-and-recording)
recomputes dependencies over physical slot ranges and reserves all roots
until one final drain. Computed rank-zero arguments use the same lifetime
and placement rules as arrays. Caller scalar arguments pass by value.
Only public scalar results require a copy after completion. Recording
reuse never transfers ownership or bypasses current admission. The
[adapter probe](execution.md#training-with-changing-state) exercises
these rules across repeated updates to parameters and optimizer state.

[Read-only input storage](weights.md#encoded-inputs-in-immutable-scopes)
specializes a leaf on its physical input representations after AD.
The [checkpoint training check](downstream.md#resident-mlp-training)
composes multiple gated MLPs before taking one reverse derivative. The
current CUDA path consumes BF16 and scaled signed bytes as FP32 values.
Other targets and model-level codec selection remain separate work.
