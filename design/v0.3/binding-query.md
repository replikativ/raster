# One source of type evidence

TypedClojure owns source-language inference. Raster owns specialization and
the representation of numerical values. Both lazy JIT and AOT enter the
[same frontend](../../modules/raster-core/src/raster/compiler/core/frontend.clj).
Annotated methods request binding information there, including scalar
expressions. The previous source recognizer was removed. The explicit
[region interpreter](../../modules/raster-core/src/raster/compiler/core/resolved.clj)
can still serve as a reference for testing transformations.

## Current boundary and remaining debt

[The adapter](../../modules/raster-core/src/raster/compiler/core/inference.clj)
requests a checked AST. Both the ordinary check and compatibility retry
disable form evaluation. Macro expansion can still run user code. A checker
failure or a delayed error yields no usable binding evidence. The legacy
walker still uses structural inference, including on untyped methods, and can
override checker information with tags from earlier rewrites. This is a
migration target. Removing that fallback wholesale would leave existing
interop, generated AD code and parametric programs without a working path.

Two losses of information were reproduced with the pinned checker.

* For `(let [y (if b x nil)] y)` with `x :- Double` and `b :- Boolean`,
  dropping the unrepresentable alternative gave Raster a primitive double.
  Now every union member has to agree on a representable tag.
* For `(let [y x] (let [y nil] x))`, the old adapter dropped the inner
  unknown and exported the outer double for both bindings. Unknown evidence
  now vetoes a shared hint. The return type remains double.

## Proposed nanopass boundary

| Pass | Sole responsibility | Output invariant |
| --- | --- | --- |
| TypedClojure analysis | Expand, resolve lexical scope and infer source types under the current annotations | One checked AST, or an explicit unavailable result |
| Raster import | Translate checked nodes and preserve origins and lexical identities | Every use points to one binder. Missing evidence stays unknown |
| Method selection | Select against Raster's actual method table and retain definition dependencies | A justified selection or a dynamic call |
| Representation | Choose carriers, layout and explicit conversions under the numerical contract | Every narrowing or promotion has a stated reason |
| Lowering | Emit or schedule typed operations | Every target prerequisite is verified before emission |

Start by importing checked binding and local nodes together. In a live
1.4.0 check of `(let [y x] (let [y (str y)] y))`, the two `:binding`
nodes shared the spelling `y` and had distinct identities. Each `:local`
pointed to the appropriate binding via the analyzer's shared `:atom`.
Translate those identities to local IDs during one traversal. Neither
printed uniquified names nor JVM object identities are persistent keys.
Verify this relation across macro expansions, loops and closures before
extending the importer. A second expansion followed by a spelling-based
join cannot guarantee correspondence.

Run the importer against existing workloads before switching lowering.
Compare selected methods, exceptions, evaluation order, aliasing and
representation with reference execution. Retire each redundant inference
path as its consumers migrate. Keep numerical intrinsics as declarations
of backend capabilities. They cannot establish a source type or purity.

## Two different caches

The [experimental Linux launcher](../../bin/core-with-checker) compiles
`typed.clj.checker.check` and its transitive dependencies in an isolated
JVM using the standalone module's jar-only classpath. It keys generated
classes by JVM version, JVM option environment, ordered jar paths and
content hashes. Publication uses a private staging directory. This is local
build output under `modules/raster-core/target/checker`. The first launch
pays the build cost. Nothing is added to the published Raster jar or
ordinary classpath. Use stock JDK 25, Bash, GNU coreutils and Clojure CLI.
This experiment excludes local source overrides, project aliases and user
deps. It does not cache annotations or checked user programs.

TypedClojure 1.4.0's `typed.cljc.checker.check.cache/need-to-check-top-level-expr?`
still returns true on a cache hit. The environment comparison is a TODO.
Raster's form checks also lack the source strings used by the experimental
namespace cache. Keep form reuse with TypedClojure. A future implementation
must account for lexical context, annotations, macro and Var dependencies,
namespace changes and checker configuration. Raster separately owns
invalidation of method selection and emitted code. A fork is worth considering
if the checker cannot expose stable lexical evidence or dependency-aware
reuse through its supported API.

## Reproduce

From the repository root, compare each mode in fresh JVMs after one
`bin/core-with-checker -e 'nil'` build.

```sh
for mode in checker scalar-then-let
do
  code="(raster.startup/-main \"$mode\") (shutdown-agents)"
  (cd modules/raster-core && clojure -Srepro -J-Xss8m -M -i ../../bench/raster/startup.clj -e "$code")
  bin/core-with-checker -i ../../bench/raster/startup.clj -e "$code"
done
```

One paired run on stock JDK 25 after the test jobs finished gave the
following stage timings. Each column used a fresh JVM per mode. The
checker was loaded after the square call in both configurations.

| Stage | Ordinary | Precompiled |
| --- | ---: | ---: |
| Checker require after API load | 11.43 s | 1.65 s |
| First square invocation after definition | 10.83 s | 3.93 s |
| Subsequent function with a local binding | 187 ms | 195 ms |

The first row is an independent process. Do not add the rows. The first
image build took about 6.3 seconds of compilation and produced 37 MiB
locally. These diagnostics exclude launcher and image creation costs.
The warm example shows no clear improvement in analysis time. Measure
larger interactive sessions before adopting this for other projects.
