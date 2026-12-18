# B2 · Executable host calls

[§5.1a](spec_03.md) owns the pass boundaries. This follows the
[inline experiment](inline-evidence.md). No dependency change is required
for these measurements. All Raster probes here use TypedClojure 1.4.0.

## Primitive arrays and JVM intermediates

This B2 experiment runs on stock JDK 25 outside the jar. The primitive
array class identifies an exact, non-null argument at entry. It supplies
neither a length nor a storage identity. Slots can alias. The interpreter
and JVM bridge pass references unchanged and evaluate calls in source
order, including unused writes. They grant no purity, movement, buffer
reuse, AD or device permissions. A wrong array class or null argument
declines before execution. The experiment has no retry after effects.

An expanded `aget` may contain an untagged call to `RT.intCast`. Its
validated return descriptor guarantees an int on normal completion.
Only the JVM linker consumes this physical fact. The logical slot remains
untagged. This rule never invents a source type, overrides a checked
carrier, or supplies a dispatch, join, carry or method return tag.
It applies unchanged to nested scalar calls. The descriptor on a consuming
parameter alone cannot justify any conversion.

Keep Object parameters, nullable method boundaries and object arrays
outside this fragment. For example, `(double-array i)` can select an
Object parameter for a long operand. The descriptor omits the source's
boxing step. `aclone` can report a generic array tag even when its JVM
result is a primitive array. Neither licenses silently changing the tag.
A later reference adapter needs explicit boxing, null, alias and escape
semantics, including whether a returned reference can be null.

### Selection and compatibility are different gates

Against 2774d234 on the same 66 clean trees out of 98, imports rose from
25 to 30 and selections from 14 to 19. No previous selection was lost.
The five additions were long-array `oftype`, double-array `aget`, int-array
`alength`, and Float `log` and `sqrt`. Nineteen methods still stop at static
signatures. These counts measure eligibility for the experiment only.

At 044b1fa8 two observations blocked automatic substitution.
The checked-index migration below addresses the first. Reproduce with the
[checked cases](../../modules/raster-core/test/raster/compiler/core/checked_jvm_test.clj) using the [B2 commands](package_B2_frontend.md).

* Earlier JVM `deftm` implicit array indexing narrowed a long with L2I.
  At 2^32, a read accessed element zero and a write changed it. Clojure
  and B2 throw ArithmeticException before the access. The behavior
  persisted after 10,000 warmup calls. Explicit `(int i)` throws on
  both paths, including the sampled `raster.arrays/aget`. The
  [outlined index](../../test/raster/compiler/backend/jvm/array_index_region_test.clj)
  and [reverse AD](../../test/raster/ad/owned_active_index_test.clj)
  then matched the raw narrowing of the old primal.
* Current JVM `float` emission uses D2F. Float log of zero returns negative
  infinity and sqrt of positive infinity returns positive infinity.
  Clojure's RT.floatCast and B2 throw IllegalArgumentException in both cases.

Before migration the checked cases passed 18 tests and 333 assertions. The existing JVM
array-index region, owned active index and whole bytecode gradient suites
passed 32 tests and 462 assertions. The compatibility cases then asserted
both outcomes. For scalar Float probes, use the exact method and
verify its tags. The current `resolve-deftm-var` option `:dtype :float`
looks for a `floats` array and can fall back to a scalar Double overload.

For migration, specify the source conversion operation at V1 before
choosing storage. A checked cast, truncating cast and IEEE rounding can
have the same input and result carriers. Require the same operation and
exception order in the primal, outlined operands and AD. A backend may
elide a check with proof for the actual value range.

### Checked index migration

The extracted JVM backend now uses the explicit integral conversion emitter
for typed reads and writes. Retained reads record `:checked-int` and the
outlined method applies that completion after checking the original operand
carrier. Old observations without this evidence are refused. Recompile old
artifacts before comparing results. Allocation counts retain their separate
raw JVM completion. Targeted index, allocation and reverse tests passed
36 tests and 528 assertions on JDK 25. The standalone core passed 192
tests and 1,612 assertions. Accelerator lowering remains unverified.

### Declared Float results

For a checked Double expression returning Float, B2 now selects an exact
`TFloat, Double` method of `raster.types.promote/convert`. It emits the
conversion as a guarded call on the returning path. The JVM method boundary
and this method agree on IEEE narrowing, including halfway cases, signed
zero, subnormal underflow and infinities. The previous Number fallback
already used `.floatValue`. The new overload exposes the exact signature
and takes precedence for Double arguments. It changes no promotion rule.

The [checked cases](../../modules/raster-core/test/raster/compiler/core/checked_jvm_test.clj) include a Double expression returning
Float and a Float log with a Double body. An isolated experiment removed
outer `float` calls on compound results in a temporary copy of raster.math.
Of 38 all-Float signatures, B2 selected 32. Four stopped at constants and
two at static signatures. For the selected methods the interpreter, JVM
bridge and ordinary typed call agreed on seven inputs each, including both
infinities and NaN. This tested direct calls, with identical inputs for
multi-argument methods. It did not verify inlining.

Keep existing library casts until every inliner carries result completion
into the caller. For example, widening the result of a Double-to-Float
method back to Double must map 16777217.0 to 16777216.0. Copying just the
body and a tag could return 16777217.0. An explicit checked host cast
remains distinct. Automatic substitution of legacy Float bodies still
requires resolving that difference.

The [reverse test](../../test/raster/ad/whole_bytecode_gradient_test.clj)
checks both explicit and declared rounding. The owned JVM pullback uses
the continuous identity rule for this cast and projects the seed into
the Double input space. This convention does not assert differentiability
of the bit-level rounding operation. The isolated core passed 193 tests
and 1,639 assertions, B2 passed 19 tests and 368 assertions, and the
expanded owned gradient suite passed 19 tests and 365 assertions.

## Previous experiment · exact primitive host calls

The [coverage audit](checked_coverage.clj) reports the first refusal per
method. For static calls, `:refused-host` records the original operand
classes, selected parameter classes, declaring class, method and return.
These fields describe the executable analyzer tree. A missing operand
class remains missing. Run the coverage and checked cases commands in
[the B2 brief](package_B2_frontend.md).

In TypedClojure 1.4.0, `typed.clj.analyzer.passes.validate/validate-call`
writes parameter classes onto the arguments' `:tag` and the result class
onto the call's `:o-tag`. Clojure 1.12.0's `Compiler$MethodExpr.emitTypedArgs`
can also insert conversions, including checked or unchecked long-to-int
narrowing. A method handle alone cannot reconstruct that distinction.
An explicit `(int x)` on a long can import as an ordered cast call.
An implicit narrowing at `Integer/reverse` declines even when the analyzer
has selected the correct descriptor.

At c02f66d1, 36 of the 98 sampled methods first stopped at
`:static-signature`. Classifying the failing descriptor in order gave
14 with an array parameter or return, 10 more with Object, three with
primitive mismatches (two float-to-double and one int-to-long), and nine
with exact primitive signatures outside the previous scalar subset.
These counts measure first barriers. Removing one can expose another.

The experiment admits exact non-void primitive descriptors using the core
carrier maps. It independently verifies every input and result slot at link
time. This leaves dispatch, inference and implicit conversion policy intact.
On the same 66 clean trees, imports rose from 20 to 25 and selections from
12 to 14, retaining all previously selected methods. Float signum and
to-float gained selection. Float sqrt and log still lack matching checked
evidence for an inner host call. 29 methods still stop at static signatures.
These are structural results, without a performance measurement.

The isolated checked cases passed 13 tests and 235 assertions on stock
JDK 25. They include signed zero, NaN, integer overflow, float rounding,
and refusals for implicit narrowing and missing nested evidence. The ten
descriptor fixtures below also passed. No production caller was switched.

## Earlier result · typed JVM parameters

The shared checker adapter now uses the same primitive parameter hints
as the typed implementation. The checker still receives the original
logical annotations. This removes the Math override table and its two
synthetic result handlers. TypedClojure selects the descriptor.
The experimental importer looks it up directly and checks the declared
class, invocation kind, original operand carriers, parameter classes,
return class and slot tags. It never ranks competing overloads.

On the 98-method sample, 65 check cleanly, 16 import, and 11 select.
Among 344 host nodes, 332 are validated and 174 pass the experimental
descriptor filter. Passing that filter alone gives no guarantee that a
whole region can execute. No runtime acceleration is inferred from counts.

The [wider audit](math_coverage.clj) compares the same backing Vars against
the previous adapter at 0ea0721e, in fresh JVMs. These counts overlap
the sample above.

| Namespace | Methods | Clean before | Clean now | Projected result equals declared tag now |
|---|---:|---:|---:|---:|
| raster.math | 81 | 74 | 81 | 81 |
| raster.numeric | 205 | 185 | 187 | 162 |

Nine new clean results and no lost clean results. Twelve previously
incorrect double projections now agree with the methods, including round,
signum, abs, min and max. Among numeric bodies, 18 still decline and
25 clean checks have a missing or different result tag. A broader Number
result for division, for example, cannot justify a particular primitive
representation. Keep those cases separate from proven type errors.

The [descriptor probe](descriptor_probe.clj) compares the outer Math
descriptor with the last Math call in each of ten independently compiled
straight-line Clojure fixtures. All ten match. Nine pass checking.
Implicit Long to double widening for sqrt still fails checking. The
explicit double conversion passes and executes as its own ordered call.
The public ordinary path can still execute when the checked plan declines.
This probe does not establish equivalence for arbitrary source rewrites,
boxed method entry points, instance interop or private helper methods.

The standalone suite passed 180 tests and 1,299 assertions. A targeted
root run passed 68 tests and 314 assertions. The experimental importer
passed 7 tests and 109 assertions including nested overflow, rounding
and precision loss at a long-to-double cast. The API and numerical tests
for defvalue, complex, Int8 and float also passed before this change on
stock 25 and Valhalla 28 with and without preview. These suites overlap.

Run the following in addition to the B2 commands.

```bash
(cd modules/raster-core && clojure -Srepro -M ../../design/v0.3/descriptor_probe.clj)
(cd modules/raster-core && clojure -Srepro -M ../../design/v0.3/math_coverage.clj)
```

## Historical experiment at 3808db5b

The remaining sections and isolated override-removal commands describe
the earlier version, before reuse of declared parameter carriers.

### Take the operand from the executable tree

The JVM analyzer's validated static calls record the declaring class, method,
parameter classes on the arguments and return class in `:o-tag`. A parameter
class describes a JVM conversion target. Treating it as the expression's
inferred type would silently authorize that conversion.

The [importer](../../modules/raster-core/src/raster/compiler/core/checked.clj) uses the expanded argument order and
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

### Coverage and a Raster bug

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

### Verification

The [differential suite](../../modules/raster-core/test/raster/compiler/core/checked_jvm_test.clj) passed 6 tests with 71
assertions, including invalid descriptors, overloaded methods, signed
zero, infinity and NaN. Separately, the local checker retention patch
passed 263 tests with 1,110 assertions across inline-evidence-test,
check.let, check.reify, check.deftype and clojure.core.typed.test.core.
This used the checker overlay documented in the inline experiment and
the pinned dependencies. It is a subset of upstream tests.

From the design worktree, use the [phase A shell setup](phase-a.md).
Run each command in a fresh JVM to isolate the multimethod registrations.

```bash
(cd modules/raster-core && clojure -Srepro -M:test -n raster.compiler.core.checked-jvm-test)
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
