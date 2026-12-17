# Raster 0.3 — handoff (state as of 2026-12-16)

Read the [promotion review](promotion-review.md) for current module boundaries,
review findings and the next end-to-end acceptance test. Carry the
[precision and weight contracts](weights.md) through FP32, checkpoint loading,
resident quantized projections and adapter training. See the
[downstream release checks](downstream.md) for the mapped Gemma projection,
OpenCL and the UMAP and EVoC migration dependencies. The
[contraction experiment](contractions.md) compares ordered and relaxed
OpenCL schedules against cuBLAS.

The [checked array experiment](checked-array.md) now connects ordinary
homogeneous Float and Double methods to V1, ordered AD and native CPU execution on the
isolated classpath. [Delayed gradients on OpenCL](resident-model.md#delayed-ordered-gradients-on-opencl)
exercise ownership and replay with the inherited driver. Public integration remains open.

Current direction is [spec v2](spec_03.md), [B1 status](package_B1_core.md)
and [B2 checked frontend](package_B2_frontend.md). The original baseline
and proposed work sequence below are historical.

You are picking up a rebuild of Raster, a typed-multiple-dispatch numerical compiler for Clojure.
This file gives you the decision, the current state, what is trustworthy and what is not, and the
next steps. Read it first, then the spec.

## 1. What Raster is and why it is being rebuilt

Raster provides Julia-style typed dispatch (`deftm`, `ftm`), a lazy JIT to JVM bytecode, an
ahead-of-time compiler (`compile-aot`), automatic differentiation, and a GPU backend whose goal
is a resident compute graph on one GPU (later several), with measurement and JIT-like adaptation.

Three months of GPU-backend work (2026-09 to 2026-11, done by Claude and Codex agents) added
about 260k lines and removed 51k. The owner, Christian, judged it to have churned and asked for
a review. The diagnosis:

- New layers were added beside old ones and nothing was retired. There are two GPU entry routes:
  a legacy one (`pipeline/compile-gpu-program` → session API in `gpu.core`) and a typed one
  (TypedSOAC → ParallelProgram → KernelBody → C-family emit → LinkPlan → `Compiled`). They share
  files; no namespace belongs only to the legacy route, so it cannot be deleted file by file.
- The flagship workload (the decoder in `../pretrained-rstr`) still uses the legacy route.
- Layering eroded: a JVM `compile-aot` of a dot product loads GPU driver bindings.
- Passes contain workload-named code (attention, GEMM, paged-KV), about 11k lines.
- Scope grew (distributed, AMR, wasm/WGSL) before the single-GPU path was adopted.
- Tests are large and brittle: 182k lines, 86 test files assert on emitted source text.
- A CPU performance regression went unnoticed (§4 below).

## 2. The decision

Raster 0.3 is a modular rebuild by extraction. Code is ported from 0.2 into modules under rules
and gates; it is not rewritten, except the GPU executor and driver interface, the pipeline
orchestration and hardware detection.

| Module | Contents | Depends on |
|---|---|---|
| `raster-core` | dispatch, lazy JIT, numerics, arrays, `par` macros, forward AD | — |
| `raster-sci` | linalg, sci, ode, sym, ga | core |
| `raster-compiler` | TypedSOAC IR and passes, SegOp, JVM SIMD, CPU-C AOT, reverse AD | core |
| `raster-gpu` | KernelBody onward, emitters, LinkPlan, executor, drivers | compiler |
| `raster-dl` | dl, nn, quant | compiler; gpu optional |
| `raster-state` | numerical state, resident state, paged-KV, KV transfer | gpu |

- One repository, modules under `modules/`, each with its own `deps.edn`. History is kept.
- Work happens on branch `v0.3`. When it merges, current `main` is tagged and kept as
  `archive/0.2`.
- `raster-core` ships first: users asked for the Julia-style CPU functionality alone.
- `raster-state` must not be dropped. `pretrained-rstr` builds a forkable KV cache on the
  Datahike stack (`../datahike.io`) on top of it.
- Formal verification with `../ansatz` is a later option (spec §7), not on the critical path.

The normative documents, in order:

1. `design/v0.3/spec_03.md` — modules, values V1–V9, rules R1–R8, gates G1–G5, phases, process.
2. One page per module (the first is inside the B1 brief).
3. One page per package: `design/v0.3/package_B1_core.md` is the only one written so far.

`design/v0.3/ledger_03.tsv` assigns all 430 source namespaces to a module or to the archive.

## 3. Where things are

| Path | What it is |
|---|---|
| `~/Development/raster-0.3` | worktree on branch `v0.3`, created from `origin/main` @ 55006365f (2026-11-04); pushed as `origin/v0.3`. These documents are in `design/v0.3/`; `.internal/` is gitignored and holds the raw benchmark output |
| `~/Development/raster` | the main checkout, on a stale September branch (`codex/total-kernel-integer-policies`) with 14 uncommitted files. Do not analyse it and do not touch its changes |
| `~/Development/valhalla-jdk` | Valhalla JDK source, `lworld` @ 775bcc5bdf2 (2026-02-17), rebuilt 2026-12-02 |
| `~/Development/pretrained-rstr` | downstream decoder runner; uses `gpu.core`, `gpu.link`, `compile-gpu-program`, `ir.link-plan`, `ir.numerical-state`, `ir.paged-kv-append` |
| `~/Development/ansatz`, `~/Development/datahike.io` | verification tool; storage stack |

`origin/main` may have moved since 2026-11-04. Check before porting and rebase `v0.3` if so.

Valhalla JDK: `~/Development/valhalla-jdk/build/linux-x86_64-server-release/images/jdk`
(`java -version` reports 27-internal). hsdis (capstone) is bundled and verified, so
`-XX:+PrintAssembly` works. It was configured with:

```
bash configure --enable-headless-only --with-boot-jdk=/usr/lib/jvm/java-25-openjdk-amd64 \
  --with-hsdis=capstone --enable-hsdis-bundling --disable-warnings-as-errors
make images JOBS=6
```

Upstream `lworld` is more than nine months ahead. Christian decided to baseline on this February
build; a current build is a later comparison.

Run commands and code conventions are in `~/Development/raster/CLAUDE.md` (same file in the
worktree). The ones that matter most: write numerical code with `deftm`/`ftm` and
`raster.numeric` operators, no `^` type hints, no compatibility shims, scratch notes go in
`.internal/` and never in `design/`.

## 4. What has been measured, and how far to trust it

Trustworthy (static analysis and load probes on `origin/main` @ 55006365f):

- Source 214k lines, tests 182k lines, 7,091 deftests.
- Plain CPU use (core, numerics, lazy JIT, ode, linalg, sci, `par`, forward AD) loads 40 Raster
  namespaces, 32k lines, none of them GPU. This is why `raster-core` and `raster-sci` can be cut
  without compiler surgery.
- `require raster.ad.reverse` adds 103 namespaces; `require raster.compiler.pipeline` loads 225;
  a JVM `compile-aot` loads 234, including the OpenCL and Level Zero runtimes.
- GPU coverage corpus: 252 functions, 239 on the typed SOAC route.

Not trustworthy as a baseline (DP5 Lorenz, t=[0,100], medians in µs):

| Tier | JDK 25 | Valhalla |
|---|---|---|
| Type-hinted Clojure | 1121 | 1970 |
| Raster lazy JIT | 534 | 1094 |
| Raster `compile-aot` | 1730 | 8797 |

- The Valhalla run happened under a load average of about 25 on 8 cores (other sessions' JVMs).
  Load was not checked for the JDK 25 run. Neither column may be used as a G2 baseline.
- What does hold in both runs: `compile-aot` is slower than the lazy JIT (3.2x and 8.0x), and the
  compiler warns that two dispatch calls survive undevirtualized (`ode.core/make-cache`,
  `ode.core/->DP5`). In March `compile-aot` was the fastest tier (400 µs against 741 µs lazy,
  other machine). Christian confirmed this is a regression. Its fix belongs to package C2.
- At t=100 the Clojure and Raster solvers end at different states. Lorenz is chaotic, so the
  numerical gate compares at t=1 instead. Whether the t=100 difference hides a real bug has not
  been checked.

Raw output: `.internal/baseline_ode_jdk25.txt`, `.internal/baseline_ode_valhalla.txt`. The
script that produced them was in a session scratch directory and is gone; write the harness
fresh.

## 5. Known inconsistencies in the documents

Fix these when you next revise them:

- Spec §10 "Baseline (G2)" still contains the sentence "G2 therefore needs a decision: restore a
  Valhalla build here, or fix the baseline JVM as stock JDK 25…". That is resolved (§11 item 1).
- `package_B1_core.md` gates G2 against `.internal/baseline_ode_valhalla.txt`. That file is
  invalid; the gate must point at the re-measured baseline.
- The ledger is rule-based. Seven core leaves are assigned by default, not by evidence: `noise`,
  `tree`, `knn`, `tausworthe`, `types.float16`, `types.int8`, `support`. `tree` statically
  requires compiler namespaces and probably does not belong in core.
- Of the 38 references from core namespaces to other modules listed in the B1 brief, only the
  static ones are certain to be real calls. The "lazy or mention" rows have not been classified.

## 6. Next steps, in order

1. **A1 baseline.** Write a harness that records DP5 Lorenz (lazy JIT and `compile-aot`), the
   Lotka-Volterra Dual4 sensitivity, and the MLP and LeNet train steps
   (`bench/raster/mnist_bench.clj`, data at `~/Development/raster/data/mnist`), on the Valhalla
   build and on stock JDK 25. The harness must refuse to record when the machine is loaded
   (check load average first) and must write JVM build, commit and device into the output. GPU
   rows come later; the visible OpenCL devices are Intel Arc (integrated), PoCL CPU and the
   Intel CPU runtime.
2. **A2 ledger review.** Resolve the seven default-assigned leaves, the gpu rows without a note,
   and classify the 38 references as mention, registration or real call.
3. **B1 `raster-core`.** Execute `package_B1_core.md` after correcting its G2 line. The plan is a
   GPT (Sol) author and an Opus reviewer; the reviewer gets the brief and the diff, not the
   author's rationale.
4. Later packages follow spec §8: B2 checked frontend, B3 sci, C1–C3 compiler, D1–D5 gpu, state, decoder cut-over, dl.

## 7. Constraints

- **Disk is nearly full**: 16 GB free of 828 GB. Create one worktree per package, at the path the
  brief names, and remove it when the package merges or is abandoned. `git worktree list` shows
  76 entries today; 54 older ones under `~/Development/raster/.internal/worktrees` were kept
  because they are dirty or hold gitignored notes. Leave those to Christian.
- **Do not push to `main`**, and do not cut the archive tag or branch, without Christian's
  go-ahead.
- **Shared machine.** Other agent sessions run long JVM jobs here. Do not stop processes you did not start; a benchmark taken while they run is invalid.
- **Shell is zsh.** An unquoted glob with no match aborts the whole command. Quote globs, and
  re-check before reporting that something is missing.
- **No new features** in the GPU backend during the rebuild. The bar is the same numbers and the
  same speed with less code. If a package cannot meet a gate, the outcome is a spec revision or a
  recorded decline, not a workaround.
- **Budget.** Agent budget is limited; keep packages small and briefed on one page.
