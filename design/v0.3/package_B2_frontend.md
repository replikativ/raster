# B2 · Checked frontend

Implements [spec §4 R3, R4, R9 and §5.1a](spec_03.md) in the existing
`raster-0.3` design worktree. B2 is an experiment. B1 release gates and
line budgets remain open. The historical science extraction is B3.

The [checked array experiment](checked-array.md) now connects ordinary
functional methods to V1, ordered AD and native CPU execution on the
isolated classpath. Public integration remains open.

**Scope.** Ledger rows for `core`, `compiler.core.{inference,walker,dispatch,
types,tc-extensions,method-entry}`, the new `frontend` and `resolved`
namespaces, and a test-only JVM consumer. Reuse the checker adapter and
dispatch selector. Add no production source matcher, user flag, secondary
type solver, backend or entry point. Keep experiments outside the jar.

The [porting process](porting.md) applies to each production dependency.
The guard consumes B1 dispatch selection through `matching-entry`. The
checked importer and linker remain outside the jar.

See the [executable host audit](host-evidence.md) for the follow-up importer,
Math checker findings and isolated comparison.

**Deliverables.** [Audit and retirement map](frontend-evidence.md), one
checked-tree importer, one guarded specializer and a differential JVM
experiment. Require explicit refusals for unsupported nodes, partial
typing, argument or return conversions, and stale dependencies. The
prototype has no automatic fallback. Check failures before execution.
A guard failure during execution terminates the invocation.

See the [inlining map and differential case](inlining.md) for the one-level
checked expansion experiment and the inherited AD boundary.

**Scoped loops.** The B2 resolved unit owns the semantics of
`[:loop slots initial-ids body]`. Initializers run in order once, with each
earlier value available to later initializers. The body captures the outer
scope. A backedge evaluates all operands in order before replacing the
nearest target's slots simultaneously. The importer checks analyzer target
identity and requires exact checker carriers at entry and on every backedge.

**Expression values.** A `[:block body]` binding evaluates once in the
enclosing lexical environment. Its return supplies one slot and subsequent
bindings resume in order. A nested loop owns its backedges. A jump across
a value boundary is invalid. B2 uses this operation for non-tail branches
and loops, including arguments to calls and to `recur`. Every returning arm
must agree with the checked result carrier. Missing or mismatched evidence
declines with `:join-carrier`. Method return conversions stay at method exits.

**Primitive arrays.** The [host audit](host-evidence.md) covers exact array
references, aliasing and ordered mutation. It records the checked-index
migration and the remaining floating conversion gap. Its selection
counts supersede the earlier control flow snapshot below.

**Control flow snapshot on stock JDK 25.** The isolated suite passed 191 tests (1,561
assertions) and the experiment passed 12 tests (204 assertions). Cases
include 10,001 swaps, nested captures, strict discarded carries, untaken
overflow, and comparisons with ordinary Raster and the IR interpreter.
The production walker still owns legacy execution pending the gates below.

The structural audit compared the same 66 checked trees from 98 sampled
methods against the importer at `dd832d18`. Nine first refusals moved
past control flow (eight loops and one branch). Six then failed static
signatures, one a descriptor and two method signatures. Import grew from
18 to 20 methods. Selection stayed at 12 of 98 with the same methods.
The audit runs no numerical bodies and establishes no speedup or AD coverage.

**Reproduce.** Use stock JDK 25 and the environment in [Phase A](phase-a.md#running-the-probes).
Run these separately from the repository root. The two root probes
require the Phase A shell function and classpath including bench and test.

```sh
(cd modules/raster-core && clojure -Srepro -J-Xss8m -J-Xmx3g -M:test)
(cd modules/raster-core && clojure -Srepro -M ../../design/v0.3/checker_host.clj)
(cd modules/raster-core && clojure -Srepro -M:test -n raster.compiler.core.checked-jvm-test)
raster_probe "$ref" design/v0.3/checked_coverage.clj
raster_probe "$ref" design/v0.3/checked_bench.clj
raster_probe "$ref" -m raster.phase-a check lorenz lotka
```

**Exit.** Record all denominators, first refusal reasons, timings and
review findings. A supported program must preserve values, classes,
exceptions and strict evaluation. Diagnostic timings cannot pass G2.
Before production migration, require correspondence for expanded host
calls and typed macros, repeated and simultaneous loop carries, explicit
conversions, cache invalidation and AD. Preserve ordinary dispatch when
evidence is insufficient. Each migration removes the matching legacy
decision in the same series. No duplicate frontend ships.
