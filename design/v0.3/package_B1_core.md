# Package B1 — `raster-core`

Implements spec §3 (module table, row 1), rules R1, R7, R8, gates G1 (rows 1–2), G2, G4, G5.
Reference code at `676ac1f2`. Proposed scope after A2. Worktree for this package: `~/Development/raster-b1-core`
(create from `v0.3`; remove when the PR merges or is abandoned).

Before extraction, review [B0](numerical-model.md) and the [representation design](representations.md), especially closed tree
encoding, definition invalidation and observable effects. Keep cluster planning
optional. B1 supplies local semantics and evidence consumed by larger plans.

## Module page

`raster-core` is typed multiple dispatch with a lazy JIT: `deftm`, `ftm`, `defvalue`,
`specialize`; polymorphic numerics, math and arrays; the `par` macros with their sequential JVM
semantics; forward-mode AD (Dual, Jet). A user who depends only on `raster-core` gets
Julia-style CPU code and nothing else on the classpath.

Public surface: `raster.core`, `raster.numeric`, `raster.math`, `raster.arrays`, `raster.par`,
`raster.types.*`, `raster.random`, `raster.ad.forward`. Everything under
`raster.compiler.core.*` and `raster.compiler.backend.jvm.*` is internal.

Dependencies: Clojure, TypedClojure checker, `beichte`, `pattern`, `boring`. No native
libraries. Valhalla is optional: value-class features are detected at run time.

## Scope

Start with the 45 original core rows and apply the [A2 dispositions](core-audit.md).
This gives 43 files and 27,902 lines before splits. The ledger retains its original
module column so the audit stays reproducible. Confirm the public surface of noise
before archiving. Classify tests by expanded dependencies in a clean JVM.

Out: reverse AD, `compile-aot`, SIMD, anything under `passes/` except the form-level materializer
and the parallel form recognizers needed by the JIT.

## The work

1. Create `modules/raster-core/{deps.edn,src,test}`; move the files with `git mv` so history
   follows.
2. Resolve the 26 substantive pairs in the [audit](core-audit.md). Twelve further
   references are prose. Move registrations to their owners and separate optional
   transforms from ordinary scalar execution. Keep unavailable features explicit.
3. Split bytecode, inference, core and walker by responsibility (R8). Stage each move
   independently from behaviour changes. Pin typed dispatch and class identity in
   cold processes and across REPL redefinition.
4. Removals in this package: none from `main` behaviour. The 0.2 tree keeps working until the
   compiler package lands; `v0.3` may temporarily depend on `modules/raster-core` from the old
   `src/` root.

## Gates and commands

Run on the Valhalla build (`lworld` @ 775bcc5bdf2, see spec §10) and on stock JDK 25.

- G1 DP5 Lorenz, lazy JIT: Raster solver against the type-hinted Clojure solver at t=1,
  relative difference ≤ 1e-9 per component, equal step count.
- G1 Lotka-Volterra sensitivity with four Dual partials against central finite differences,
  relative error ≤ 1e-6. Stock JDK supports the array-backed Dual control.
- G2 DP5 lazy JIT median within 5% of a fresh, load-checked A1 run on the
  same machine and JVM at the pinned 0.2 commit. Discard the provisional December run.
- G4 `clojure -M:test` inside `modules/raster-core` passes with only that module's `deps.edn`;
  the core-only smoke test loads only core. Run G1 ODE workloads separately with sci
  sources available and reject any loaded Raster namespace outside core and sci.
- G5 source ≤ 28.0k lines, tests ≤ 8.7k lines, both measured by `wc -l` over the module roots.

## Done when

All gates pass on both JVMs; the module page above is committed as
`modules/raster-core/README.md`; the reviewer (other model family) has checked every one of the
38 references against its resolution; the worktree is removed.

## Not in this package

Performance work, API changes, new types, and the `compile-aot` DP5 regression (that belongs to
package C2).
