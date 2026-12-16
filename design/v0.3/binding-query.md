# When a source walk needs TypedClojure

The lazy JIT and AOT both call [walk-source](../../modules/raster-core/src/raster/compiler/core/frontend.clj).
They still choose their own parameter environment, defining namespace and element
dtype. The common pass requests optional local binding tags and performs the
required source walk. Only that first query can be omitted. Return inference,
annotation checking on explicit request and other checker consumers keep their
existing policies.

## Evidence

[Source resolution](../../modules/raster-core/src/raster/compiler/core/source_region.clj)
can translate a single expression over parameter references, scalar literals,
direct Raster generic or Clojure core function calls, and tail `if` branches.
Every subexpression must qualify, including the unselected branch. It assigns
lexical IDs to parameters and ordered temporaries, and validates the
[region](../../modules/raster-core/src/raster/compiler/core/resolved.clj).
The temporaries are internal. None is a source binding that can consume a
checker tag. Preserve original source nesting, hints and locations for the
existing walker. Emitting fresh `let` bindings here would change the input
to the very analysis we want to avoid.

A local call head, a typed macro, a host macro, a `let`, a loop, a closure,
an unrecognized call or multiple body forms take the regular checker path.
The same holds when checker or boxed-dispatch diagnostics are requested.
The checker can still load while compiling a callee. No inference is made
about purity, call totality, numerical equivalence or the legality of
inlining. There is no extra dispatch guard on each compiled numerical call.

The [differential test](../../modules/raster-core/test/raster/compiler/core/resolved_dispatch_test.clj)
compares the complete walked forms and each node’s metadata with the proof
enabled and forcibly declined. Five expressions cover nested arithmetic,
tail branches and literals at Double, Long and Float parameter types. These
examples exercise the binding query. They do not establish that all host
numeric operations have the same meaning under every backend.

## Definition changes

A source plan guards the original lookup sites, Var identities, effective
roots, metadata, method table snapshots and typed macro registry.
`prepare-method` also observes the selected backing Var. `interpret` checks
these observations before reference execution, then invokes the generic
Vars in order. The selected backing Var describes one method. It cannot
answer whether a later call would still select that method. Select again
when starting from a generic function.

The JIT and AOT consume this proof during source walking and discard it.
Keeping the whole observation graph on each Var would retain obsolete
methods. The existing code owners remain responsible for publication,
compiled artifact reuse and callsite relinking. The checks cover sequential
REPL changes. They provide no isolation against concurrent mutations or
changes made and reverted between observations. A conservative rejection
after an unrelated typed macro registration is acceptable here.

## Reproduce

From `modules/raster-core` on stock JDK 25, run each mode in a fresh JVM.

```sh
for mode in checker scalar-then-let scalar-control scalar scalar-control
do
  clojure -J-Xss8m -J-Xmx2g -M -i ../../bench/raster/startup.clj \
    -e "(raster.startup/-main \"$mode\") (shutdown-agents)"
done
```

On this machine the isolated checker require took 7.52 and 8.72 seconds.
The square probe calls the same typed multiply with the same arguments.
The control forces the optional source proof to decline. With ordinary
resolution the first call took 1.06 and 0.90 seconds and left the checker
unloaded. The controls took 10.52 and 10.42 seconds and loaded it.
The subsequent `let` example returned 12 and loaded the checker as expected.
These are first invocation times after namespace loading and definition.
Concurrent jobs affected elapsed time. This small diagnostic establishes
which work was deferred. It gives no throughput or general startup bound.
