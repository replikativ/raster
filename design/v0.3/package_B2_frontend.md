# B2 · Checked frontend

Implements [spec §4 R3, R4, R9 and §5.1a](spec_03.md) in the existing
`raster-0.3` design worktree. B2 is an experiment. B1 release gates and
line budgets remain open. The historical science extraction is B3.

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

**Reproduce.** Use stock JDK 25 and the environment in [Phase A](phase-a.md#running-the-probes).
Run these separately from the repository root. The two root probes
require the Phase A shell function and classpath including bench and test.

```sh
(cd modules/raster-core && clojure -Srepro -J-Xss8m -J-Xmx3g -M:test)
(cd modules/raster-core && clojure -Srepro -M ../../design/v0.3/checker_host.clj)
bin/core-with-checker ../../design/v0.3/checked_cases.clj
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
