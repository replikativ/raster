# Package B1 — `raster-core`

Implements spec §3 (module table, row 1), rules R1, R7, R8, gates G1 (rows 1–2), G2, G4, G5.
Reference code at `676ac1f2`. See [B0](numerical-model.md) and the
[representation design](representations.md) for the local semantics and
evidence consumed by larger plans. Cluster planning stays optional.

See the [JVM Float32 acceptance cases](jvm-float.md) for the current emitter
review, allocation probe and outstanding size gate.

## Initial extraction snapshot on design/03-baseline

The counts below are historical. See the [porting process](porting.md)
and [live inventory](ports.edn) for current ownership and open splits.

The [standalone CPU module](../../modules/raster-core/README.md) runs with
Clojure and the TypedClojure checker as its only direct runtime dependencies.
On stock JDK 25 the isolated suite passes 179 tests with 1,245 assertions
in both configurations, ordinary and precompiled checker classes.
The root build includes both source trees in one jar. No separate artifact
has been published.

The targeted frontend root run passed 336 tests with 2,112 assertions, overlapping
the module suite. The [audit](audit.clj) checks direct Raster requires for
the 46 extracted namespaces separately from the proposed ledger. The
remaining ledger edge from complex numbers to geometric algebra is outside
the extracted module. Dynamic resolution still needs independent review.

On stock JDK 25 the Lorenz reference, lazy and AOT runs agreed after 59
attempts. Lotka–Volterra sensitivities passed the finite difference check.
DP5 still reports unresolved dispatch for `->DP5` and `make-cache`. Some
generated training helpers still have Object parameters. These correctness
checks provide no timing or GPU guarantee.

The module has 28,936 source lines and 2,530 test lines. G5 remains open.
We moved the structured frontend and shared contraction operations into
core early so structured calls and sequential parallel forms work without
the rest of the compiler. Revisit the budget after splitting the large
namespaces and auditing optional hooks. Scientific Dual overloads now
register when their owning scientific namespace loads.

The [shared frontend](binding-query.md) requests TypedClojure evidence
for annotated scalar code and larger bodies alike. The scalar recognizer
was removed. Typed macro expansion and dispatch error reporting have
separate namespaces. The [B2 experiment](package_B2_frontend.md) tests checked import and IR semantics.
Remaining work includes preserving checked lexical identities, replacing
legacy structural inference, defining representation passes, isolating
optional transforms, splitting the walker and bytecode backend, Valhalla
verification and controlled timing.
The following scope and gates remain design targets.

## Target module page

`raster-core` is typed multiple dispatch with a lazy JIT: `deftm`, `ftm`, `defvalue`,
`specialize`; polymorphic numerics, math and arrays; the `par` macros with their sequential JVM
semantics; forward-mode AD (Dual, Jet). A user who depends only on `raster-core` gets
Julia-style CPU code and nothing else on the classpath.

Public surface: `raster.core`, `raster.numeric`, `raster.math`, `raster.arrays`, `raster.par`,
`raster.types.*`, `raster.random`, `raster.ad.forward`. Everything under
`raster.compiler.core.*` and `raster.compiler.backend.jvm.*` is internal.

Direct runtime dependencies are Clojure and the TypedClojure checker. No native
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

## JVM invocation and specialization

The JVM backend consumes resolved methods, physical signatures and lexical
bindings. TypedClojure and Raster dispatch retain source type and overload
selection. The backend must preserve these observations independently of
whether HotSpot inlines the resulting calls.

| Decision | Owner | Evidence and invariant |
| --- | --- | --- |
| Physical layout | [carrier](../../modules/raster-core/src/raster/compiler/backend/jvm/carrier.clj) | Existing tag definitions and ABI context, or the actual reflected method. The hoisted wrapper consumes this directly. Narrow descriptors remain distinct on the JVM int stack. |
| Live typed invocation | [invocation](../../modules/raster-core/src/raster/compiler/backend/jvm/invocation.clj) | One resolved interface method. Evaluate and cast the receiver before operands. A later root change applies to subsequent reads. Only an immediate floating input can absorb a Number conversion. |
| Same-owner methods | [bytecode](../../modules/raster-core/src/raster/compiler/backend/jvm/bytecode.clj) | Discover inputs in each body's own source namespace. Key typed siblings by Var. Generated binary names must be unique even when two Vars share a name. |
| Static application | Same emitter | Check arity before emitting operands. Evaluate operands exactly once in order on first and cached calls. Use the same signature contract for siblings and external compiled methods. |
| Conditional values | Scoped predicate emitter | Only fold branches after resolving lexical shadowing. Preserve let bindings and all body expressions through pre-expansion. |

This retires late receiver selection in new code, private wrapper lookups,
the unscoped and/or rewrite and static Java body substitution. The latter
duplicated and dropped observable operands even in a one-expression helper.
Legacy call-site support stays available. Source-call substitution with an
identity guard remains an isolated experiment. The general Java overload
resolver, source reconstruction and class emission still require review.

The [measurement history](jvm-float.md#receiver-order-in-the-production-jvm-emitter)
records the allocation regression that ruled out a plain interface call
for all inputs. At d8429236 the isolated module has 28,855 source lines.
The size gate remains open. The DP5 setup still reports dynamic make-cache,
and training still reports Object-carried helper parameters.
