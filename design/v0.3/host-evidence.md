# B2 · Executable host calls

[§5.1a](spec_03.md) owns the pass boundaries. This follows the
[inline experiment](inline-evidence.md). No dependency change is required
for these measurements. All Raster probes here use TypedClojure 1.4.0.

## Take the operand from the executable tree

The JVM analyzer's validated static calls record the declaring class, method,
parameter classes on the arguments and return class in `:o-tag`. A parameter
class describes a JVM conversion target. Treating it as the expression's
inferred type would silently authorize that conversion.

The [importer](checked_frontend.clj) uses the expanded argument order and
looks up local reads by binding atom in the current scope. It can consume
the binder's checked type even when the operand has lost its own evidence.
For a local read, this gives the declared carrier, without any narrower
occurrence refinement. The importer never reconstructs a call to the
original inline Var. A test expander emits arguments in reverse order.
Another emits the first argument twice and drops the second. Both tests
execute the expansion with the correct slot IDs.

For now require a single public static method of that name and arity,
validated descriptor, primitive scalar signature and exact equality to
the slot carriers. A method handle runs the call in the existing ordered
region. This is a boxed diagnostic bridge. It grants no purity, AD,
parallelism or device capability. The two execution paths share the host
handle, so compare against ordinary execution as well. Restrict the
experiment to trusted trees. There are no guards for changes to inline
expanders or arbitrary compiler extensions.

## Coverage and a Raster bug

Same 98-method sample, 63 checked methods in all three runs.

| Frontend | Imported | Selected | Validated host nodes |
|---|---:|---:|---:|
| Before host import | 5 | 2 | unmeasured |
| Executable host import | 7 | 4 | 286/342 |
| Also omit Raster Math handlers in isolation | 10 | 7 | 295/342 |

The released checker provides 19 direct argument tags among 530 occurrences.
Including unique checked binders gives 360. This aggregate is an availability
count. Only the importer checks scope at each use. The narrow primitive
signature test admits 2 host nodes with the handlers and 10 without.
New selections include finite?, deg2rad and, in the isolated variant,
acos, exp2 and log10. Numbers are coverage, not speedups.

Raster's unary and binary Math handlers synthesize double results and
return a partially analyzed target. On this stack even Math/sin becomes
an unvalidated instance call. Worse, Math/round(double) and Math/abs(long)
both check as double with no errors. Both JVM methods return long.

Without those handlers, sin and exp on Double work directly. The checker
rejects round on Double and abs on Long or Double without hints. Explicit
primitive hints on the argument restore all three correct descriptors.
sqrt on Long still fails with a long hint. It needs a widening conversion.
Deleting the handlers passed the standalone suite (179 tests, 1,245
assertions) but loses supported calls. Keep that deletion experimental.

The next upstream target is JVM host resolution under exact checked
operand types. Keep overload choice, actual emitted descriptor and
conversion evidence together. Verify the descriptor against compiled
Clojure before relaxing the unique-candidate restriction. A checked
argument tree remains useful for diagnostics. Defer proposing retention
as a required API until measuring remaining gaps after host resolution.

## Verification

The [differential suite](checked_cases.clj) passed 6 tests with 71
assertions, including invalid descriptors, overloaded methods, signed
zero, infinity and NaN. Separately, the local checker retention patch
passed 263 tests with 1,110 assertions across inline-evidence-test,
check.let, check.reify, check.deftype and clojure.core.typed.test.core.
This used the checker overlay documented in the inline experiment and
the pinned dependencies. It is a subset of upstream tests.

From the design worktree, use the [phase A shell setup](phase-a.md).
Run each command in a fresh JVM to isolate the multimethod registrations.

```bash
(cd modules/raster-core && clojure -Srepro -M ../../design/v0.3/checked_cases.clj)
raster_probe "$ref" design/v0.3/checked_coverage.clj
p=raster/compiler/core/tc_extensions.clj
mkdir -p .internal/no-math/raster/compiler/core
sed '/^;; Math static method widening/,/^;; Void-returning static methods/{ /^;; Void-returning static methods/!d; }' modules/raster-core/src/$p >.internal/no-math/$p
raster_probe '{:paths [".internal/no-math" "src" "modules/raster-core/src" "test" "bench" "examples"]}' design/v0.3/checked_coverage.clj
(cd modules/raster-core
 clojure -Srepro -M ../../design/v0.3/math_probe.clj
 clojure -Srepro -Sdeps '{:paths ["../../.internal/no-math" "src"]}' -M ../../design/v0.3/math_probe.clj
 clojure -Srepro -J-Xss8m -J-Xmx3g -Sdeps '{:paths ["../../.internal/no-math" "src"]}' -M:test)
```
