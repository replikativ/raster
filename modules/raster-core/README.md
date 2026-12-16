# Raster core · B1 extraction

This directory is a runnable CPU subset. Use JDK 25 and run `clojure -M:test`
here for an isolated test, or run the normal suite at the repository root to
include the rest of Raster. The root jar still packages both source trees.

```clojure
(require '[raster.core :refer [deftm]] '[raster.numeric :as n])

(deftm difference
  [w :- (HMap {:k/w (Array double) :q/w (Array double)})]
  :- Double
  (n/- (aget (:k/w w) 0) (aget (:q/w w) 0)))

(difference {:k/w (double-array [5.0]) :q/w (double-array [2.0])})
;; => 3.0
```

The module includes typed dispatch, scalar arithmetic, arrays, CPU bytecode
generation, closed structured arguments, math, random numbers, forward AD
(Dual and Jet) and sequential execution of the parallel macros. TypedClojure
is a dependency. Its checker loads lazily. The full repository provides
`raster.params` training, reverse AD, AOT, scientific extensions and device support.
Use the full build for optional compiler passes. Their integration points
are still being separated.

## Compiler boundaries

* [Model expansion](src/raster/compiler/core/model.clj) and
  [tree lowering](src/raster/compiler/core/params_flatten.clj) serve both
  structured `deftm` and the full build's `defmodel`. Each normalized
  parameter gets canonical slots indexed by its root and full leaf path.
  Host records may supply fields, but the adapter does not promise nominal
  record reconstruction. Runtime wrappers reject shared array identities
  within a tree.
* The [shared frontend](src/raster/compiler/core/frontend.clj) resolves
  simple source expressions to [ordered regions](src/raster/compiler/core/resolved.clj)
  before the required source walk. When there are no local bindings, the
  lazy JIT and AOT can omit the checker query for their tags. This is
  automatic. See [scope and startup measurements](../../design/v0.3/binding-query.md).
* The [reference interpreter](src/raster/compiler/core/source_region.clj)
  can run a supported method against guarded definitions. The lower-level
  region language also supports simultaneous loop carries. Source loops
  still use the regular frontend.
* The [B1 design](../../design/v0.3/representations.md) describes further
  work including definition guards and memory planning. The region emitter
  requires trusted compiler-owned symbols and a matching definition
  environment. It does not validate arbitrary programs for untrusted use.

## Full-build migration note

Optimizer maps preserve simple keys such as `:layers.0.Wq`. Qualified names,
literal dots, slashes and percent characters in field components now have
escaped keys. Regenerate those maps from their original trees. Previously
collapsed entries cannot be recovered from a flat map alone.
