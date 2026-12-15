# Package B1 — `raster-core`

Implements spec §3 (module table, row 1), rules R1, R7, R8, gates G1 (rows 1–2), G2, G4, G5.
Basis: branch `v0.3` @ 55006365f. Worktree for this package: `~/Development/raster-b1-core`
(create from `v0.3`; remove when the PR merges or is abandoned).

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

In: the 45 namespaces with `module = core` in `design/v0.3/ledger_03.tsv` (27.9k lines), and
the tests whose requires stay inside that set (about 60 files, 8.6k lines — the assignment is
by name match and must be checked file by file).

Review before porting (assigned to core by default, not by evidence): `noise`, `tree`, `knn`,
`tausworthe`, `types.float16`, `types.int8`, `support`. `tree` statically requires compiler
namespaces; it probably belongs in `raster-compiler` or `raster-dl`.

Out: reverse AD, `compile-aot`, SIMD, anything under `passes/` except `parallel/materialize`
(131 lines, one caller at `bytecode.clj:1084`).

## The work

1. Create `modules/raster-core/{deps.edn,src,test}`; move the files with `git mv` so history
   follows.
2. Cut the 38 references from core namespaces to other modules. Measured list (counts are
   distinct target namespaces):

   | From | To | Kind | Count |
   |---|---|---|---|
   | `compiler.core.tc-extensions` | sci, compiler, dl | lazy or mention | 11 |
   | `core` | compiler, dl | lazy or mention | 5 |
   | `core` | sci | static | 1 |
   | `compiler.core.op-descriptor` | compiler, dl, sci | lazy or mention | 6 |
   | `par` | gpu, compiler | lazy or mention | 3 |
   | `compiler.core.walker` | gpu, dl | lazy or mention | 2 |
   | `tree` | compiler | static | 2 |
   | `ad.forward` | compiler, sci | static | 2 |
   | `types.complex` | sci | static | 1 |
   | `bytecode`, `dispatch`, `macroexpand`, `types` | compiler, dl | lazy or mention | 5 |

   For each: if it is a docstring mention, leave it. If it is a registration that names another
   module's function (type-checker extensions, op descriptors, AD templates), move the
   registration to the owning module (R7). If it is a real call, either the callee moves into
   core or the call becomes a hook the other module installs. No `requiring-resolve` into
   another module remains (R1).
3. Split `bytecode.clj` (6.8k lines) by emission concern as part of the move (R8). No behaviour
   change; the existing bytecode tests are the check.
4. Removals in this package: none from `main` behaviour. The 0.2 tree keeps working until the
   compiler package lands; `v0.3` may temporarily depend on `modules/raster-core` from the old
   `src/` root.

## Gates and commands

Run on the Valhalla build (`lworld` @ 775bcc5bdf2, see spec §10) and on stock JDK 25.

- G1 DP5 Lorenz, lazy JIT: Raster solver against the type-hinted Clojure solver at t=1,
  relative difference ≤ 1e-9 per component, equal step count.
- G1 Lotka-Volterra Dual4 sensitivity against central finite differences, relative error ≤ 1e-6
  (Valhalla only).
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
