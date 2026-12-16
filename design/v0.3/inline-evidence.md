# TypedClojure inline evidence experiment

[Spec §5.1a](spec_03.md) owns admission. [B2 baseline](frontend-evidence.md)
uses the released dependency. This experiment overlays one source file from
local TypedClojure commit `f46f4a80ed74f0f289468f7c75fa21f63ecc7441`.
Its parent copy of that file matched the 1.4.0 jar byte for byte.

Follow-up [executable host audit](host-evidence.md) supersedes the proposed
next experiment below. It imports a subset without retaining the source tree.

## What the checker knows

The JVM checker already checks the invocation before emitting its arguments
and analyzing the inline expansion. An opt-in key in check-config keeps
that invocation outside the expansion's children. The audit visits either
the expansion or the checked call at each such boundary. Counting both as
executable would duplicate work. Retaining nested calls also retains extra
trees, which matters for deep expressions and long-lived caches.

Across 98 backing methods, 63 clean checked trees still yield five imports
and two JVM selections. The executable view has 342 host calls, 214 with a
direct evidence link, and 19 projectable argument occurrences out of 530.
The source view has 299 inline calls including nested calls, all with Var
callees. Raster projects 476 of 487 argument types. In 288 calls it projects
both result and every argument. Different trees have different denominators.
The 11 remaining arguments have checker evidence. Ten are locals with union
types and one is a heterogeneous vector passed to object-array. The current
Raster projection cannot assign them a single tag.

The later analyzer walk can rename a binding again and replace its atom.
For example, in `(let [x (inc x)] (< (inc x) x))` the binding becomes
`x__#1__#0` while the retained uses have `x__#1`. Joining by final atom
matches 453 of 690 source uses. Joining by final name has the same count.
Retaining the atom at check time on checked bindings and locals, using
the analyzer atom where no snapshot exists (including parameters), links
690 uses to unique binders. All 690 also pass a separate scope walk over
method parameters and sequential let and loop bindings. Treat these as opaque identities within one
check only. Never serialize them as program IDs.

## Limit of the result

A custom inline expander in the checker tests ignores its argument and
returns 42.0. Evaluating the expanded expression executes only the other
effectful operand. Replacing it with a call to the source Var would execute
both. The checker tests also cover nested calls, a shadowed inline Var,
shadowed locals, errors, expansion count, and direct host interop.
Four focused tests passed with 51 assertions. No full upstream suite run.

The next experiment should ask the analyzer for explicit links from
emitted uses back to checked arguments, allowing zero or multiple uses.
Keep conversions and evaluation order in the expanded tree. Validate
links after rewriting and decline opaque expansions. Do not feed retained
invocations to dispatch as executable calls. Check aliasing, repeated
operands, nested scopes and retained heap before proposing a stable API.

## Reproduction

From the Raster v0.3 root with the local TypedClojure branch checked out,
use the JDK and raster_probe function in [phase A](phase-a.md). Avoid the
precompiled checker image.

```bash
mkdir -p .internal/inline-overlay/typed/clj/checker
cp ../typedclojure/typed/clj.checker/src/typed/clj/checker/check.cljc .internal/inline-overlay/typed/clj/checker/
raster_probe '{:paths [".internal/inline-overlay" "src" "modules/raster-core/src" "test" "bench" "examples"]}' design/v0.3/checked_coverage.clj inline
cp_inline=".internal/inline-overlay:../typedclojure/typed/clj.checker/test:$(cd modules/raster-core && clojure -Srepro -Spath)"
java -Xmx2g -cp "$cp_inline" clojure.main design/v0.3/inline_probe.clj
java -Xmx2g -cp "$cp_inline" clojure.main -e "(require 'typed-test.clj.checker.inline-evidence-test) (clojure.test/run-tests 'typed-test.clj.checker.inline-evidence-test)"
```

[Warm probe](inline_probe.clj) on JDK 25, eight batches per mode, 20 checks
per batch, alternating order after warmup. Median per check was 5.57 ms
and 954,783 allocated bytes with retention off, 5.50 ms and 955,792 bytes
with it on. One tiny nested expression gives no evidence of a material
timing change. Thread allocation excludes retained heap measurements.
