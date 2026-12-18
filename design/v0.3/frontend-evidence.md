# Checked frontend evidence · 2026-12-15

[Spec §5.1a](spec_03.md) owns the interfaces. [B2](package_B2_frontend.md)
owns the commands and acceptance criteria. This report describes an
experiment on stock JDK 25 and TypedClojure 1.4.0. Ordinary Raster still
uses the existing walker.

## What was already upstreamed

These are the relevant design discussions. A closed PR alone does not
establish that a particular change reached the pinned dependency.

| Topic | Upstream evidence | Local obligation |
|---|---|---|
| Per-binding checked types, destructuring, loops | [195](https://github.com/typedclojure/typedclojure/pull/195), [247](https://github.com/typedclojure/typedclojure/pull/247), [253](https://github.com/typedclojure/typedclojure/pull/253), [242](https://github.com/typedclojure/typedclojure/pull/242) | Import lexical identity and type together. Never join on spelling. |
| Arithmetic, value propagation and induction | [193](https://github.com/typedclojure/typedclojure/pull/193), [241](https://github.com/typedclojure/typedclojure/pull/241), [243](https://github.com/typedclojure/typedclojure/pull/243), [264](https://github.com/typedclojure/typedclojure/issues/264) | Check operand and result evidence before assigning a carrier. Test mixed arguments, overflow and zero trips. |
| Host receivers, nullability and class initialization | [255](https://github.com/typedclojure/typedclojure/pull/255), [254](https://github.com/typedclojure/typedclojure/pull/254), [276](https://github.com/typedclojure/typedclojure/pull/276) | Verify the actual selected descriptor and receiver. Preserve nil and failure semantics. Avoid initializing classes during lookup. |
| Cache recording overhead | [245](https://github.com/typedclojure/typedclojure/pull/245) | [Cache the checker code separately](binding-query.md). No reuse of unchecked form results. |

## Coverage

[The audit](checked_coverage.clj) sorts retained backing Vars by name per
namespace and takes up to 12 evenly spaced entries. Counts are methods,
not unique source functions or a statistical estimate of application coverage.
Each stage is a subset of the previous one. We count the first import
failure per method and inspect all children in clean checker trees.

| Namespace under raster | Sample | Clean tree | Imported | Selected |
|---|---:|---:|---:|---:|
| numeric | 12 | 10 | 1 | 0 |
| math | 12 | 10 | 0 | 0 |
| arrays | 12 | 9 | 0 | 0 |
| random | 11 | 7 | 0 | 0 |
| sci.special | 12 | 9 | 2 | 2 |
| ode.core | 12 | 3 | 0 | 0 |
| linalg.core | 12 | 5 | 2 | 0 |
| dl.array-ops | 12 | 9 | 0 | 0 |
| dp5-fixture | 3 | 1 | 0 | 0 |
| **Total** | **98** | **63** | **5** | **2** |

Four methods lacked eligible annotated source. Another 31 lacked a usable
clean check. That count combines checker errors and unavailable ASTs.
Of 63 clean trees, 48 first encountered an unsupported static call and
10 an instance call. Three imports failed the experimental signature
restriction. These are prototype declines, not ordinary Raster failures.

* 184 of 189 let and loop binders had projectable tags. This says nothing
  about preserving those identities through a second expansion.
* 283 of 284 invoke nodes had Var callees. Before correcting the Raster
  extension, five callees were unanalyzed. Six invoke handlers now retain
  a checked function child as well as the already checked arguments.
* 225 of 342 JVM host calls had projectable result tags. Only 19 of 530
  argument occurrences had directly projectable tags on their nodes.
  Missing projections can reflect either missing annotations or a type
  outside Raster's current projection. Binding and JVM descriptor evidence
  are separate. No claim that 511 arguments were untyped follows.

[The isolated probe](checker_host.clj) traces the pinned checker's existing
`maybe-check-inlineable` call without loading Raster. For `(< x x)` with
`x :- Double`, both checked locals have RClass evidence. TypedClojure emits
the arguments as forms and analyzes the inline replacement. The returned
`Numbers/lt` has a boolean result but neither child retains its checked
type. The direct `Math/sin` control preserves it. A reflective
`.compareTo` example reports a type error and must be rejected.
An upstream extension could retain the checked source invocation and
the validated host expansion with provenance. Never zip old and new
arguments by index. Inline expansion may reorder, duplicate or omit them.

## Ownership and retirement map

Paths below are relative to the small core's `src/raster/compiler/core`
unless qualified. This maps responsibilities, including consumers that
currently reach outside their layer.

| Existing mechanism | Owner and migration |
|---|---|
| `core.clj` method preparation, `types.clj` parsing, `params_flatten.clj`, `model.clj` | Frontend retains explicit annotations, product paths and source locations. Remove independent source tag guesses. |
| `dispatch.clj` annotation queues, `tc_extensions.clj` value, array, promotion, host and macro rules | Publish signatures to TypedClojure once. Every rule must preserve child evidence. Audit alternate type-check-only expansions before importing them as executable code. |
| `inference.clj` checker setup, check-method-form, tc-analyze-deftm-body and tc-infer-binding-tags | One checker request per source version. Retire source-name projection and post-AD form rechecking as typed transformations take ownership of their outputs. |
| `typed_macros.clj`, `macroexpand.clj`, `walker.clj` classification, scope and hints | Import the checked tree. Remove duplicate expansion and name resolution for migrated forms. Do not execute unchecked macro-generated code. |
| `inference.clj` infer-binding-tag, infer-expr-tag, infer-rewritten-tag, infer-arg-tag, infer-result-tags, local hint and field lookups | Retire the parallel source inference paths. Unsupported evidence stays unknown. Preserve proven facts through typed rewrites. |
| `inference.clj` try-resolve-call and registered-call-selection, `dispatch.clj`, `specialize.clj`, `method_entry.clj`, scalar inline pass | Dispatch owns ordering, promotions, parametric instantiation and guards. Remove re-selection by downstream spelling. Keep logical methods distinct from replaceable JIT implementations. |
| `dtype.clj`, `types.clj` carrier mappings, floating-literal and walked-init narrowing, `source_arithmetic.clj`, array and atomic rules | Representation owns conversions, joins, rounding, overflow and element layout. A storage or calculation dtype cannot retroactively change source typing. |
| `op_descriptor.clj`, backend intrinsics, typed result rules and `infer-scalar-intrinsic-dtype` | Operation owners declare semantics and dependencies. Backends implement proven operations. Remove competing result inference for the same operation. |
| Root pipeline, scalar rewalk, inline, host abstract values, AD and parallel input discovery | Rewrites explicitly preserve or invalidate facts. Keep shape, alias, effect and activity analyses separate from source inference. |
| JVM bytecode and SIMD, GPU C emission and Wasm value-type selection | Check representability of V1d or later values. Remove source-operation recovery and independent source typing as each route migrates. |

## Differential experiment

The experimental cases passed 43 assertions in four tests. The production
change preserves the callee in the existing TypedClojure extensions. The
importer, selection and JVM experiment stay under `design/`. The 179 core
tests passed with both ordinary and precompiled checker classes. A targeted
root run passed 336 tests. These counts overlap. Lorenz and Lotka–Volterra
checks passed. The existing unresolved DP5 dispatches remain open. The
two independent diagnostic reviews do not constitute release approval
under spec §8a.

[The implementation](../../modules/raster-core/src/raster/compiler/core/checked.clj) starts from a selected ordinary
`deftm` backing Var. It imports one checked method into the existing
ordered IR using the shared analyzer binding object as a temporary key.
Locals become integer IDs. Strict calls are retained even when unused.
Only scalar constants, lexical reads, sequential bindings, ordered calls,
do and tail conditionals are supported. Scalar method boundaries require
exact Double, Long or Boolean evidence. Calls accept exact Double or Long
arguments at arities one through three. The existing dispatch selector
supplies the method. Runtime matching confirms it on first use and after
table replacement. Captured functions are passed as closure values to a
Clojure-compiled JVM function. No arbitrary source text is interpolated.

This is a boxed diagnostic bridge. It does not emit direct primitive JVM
instructions or replace the production JIT. Reference execution invokes
generic Vars. Both paths check source identity and argument and return
classes. Guards assume sequential REPL edits. The experiment accepts
trusted checker trees only and does not certify arbitrary extensions,
concurrent mutation, typed macro equivalence or transitive dependencies.

[Adversarial tests](../../modules/raster-core/test/raster/compiler/core/checked_jvm_test.clj) cover two independent review findings.
A cold JIT promotion rebuilds method vectors mid-execution. Reconfirm the
selected callable instead of relying on vector identity alone. A declared
Double method can return a Long literal and require a conversion. Reject
that case and mixed branch exits before execution. Tests also exercise
wrong arity and class, stale roots, more than 20 call sites, strict
discarded overflow, signed zero, NaN, shadowing and missing lexical links.

[The timing probe](checked_bench.clj) compares five inputs per function
and checks equal batch sums. One diagnostic run used five rotating batches
of 5,000 calls after 1,000 warmup calls per path. Median microseconds per call
were 0.54 ordinary, 8.12 interpreted and 2.48 guarded JVM for erfc, and
0.34, 7.85 and 3.84 respectively for logit. This is not G2. Keep the
guarded JVM bridge outside production. Investigate host evidence before
optimizing it or extending the walker.
