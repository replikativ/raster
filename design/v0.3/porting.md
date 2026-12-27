# Lifting code into Raster 0.3

A port transfers responsibility for a behavior. Reuse an existing implementation
when its contract holds. Split or replace it when it mixes responsibilities.
Apply the same review to new code and changes inside an extracted namespace.

## For each change

1. **Specify** the package, observable behavior, evidence it consumes and the
   one owner of the decision. Name the old implementation and the workload
   that needs it. For new behavior, explain why it belongs in this package.
2. **Characterize** the behavior with an independent oracle and an adversarial
   case. Use the inherited implementation for comparison. Record intentional
   differences, including refusals and errors. Keep exploratory implementations
   under this design directory, outside production classpaths.
3. **Lift** the smallest complete behavior into its destination module.
   Update [ports.edn](ports.edn) when ownership, namespaces or test suites
   change. A test suite can cover multiple units. Every source has one owner.
   Restrict changes under root `src/` to compatibility wiring, removal or
   explicitly documented maintenance. Keep new semantics in the module.
4. **Switch and retire** callers and remove the superseded decision in the
   same series. Run `bin/check-ports` from the root and the affected consumer
   oracles. Include the owner, evidence, predecessor removed, remaining callers
   and open gates in the review. Apply [§8a](spec_03.md#8a-process) and the
   package gates before declaring a package accepted.

A commit runs the module suites and `bin/check-roots --quick`, which leaves out
the slow root namespaces listed in [root_seconds.edn](root_seconds.edn), and
those slow namespaces that the change touches. The end of a step, and a change
of the type checker, dispatch, the JIT, AD or a shared macro, runs all of
`bin/check-roots`. Its target is ten minutes with three JVMs: a namespace over
twenty seconds needs a reason. `clojure -M:check-roots seconds <results.edn>`
renews the list of durations.

`check-roots` compares with the known failures in
[root_failures.edn](root_failures.edn). That list is part of the commit and
gives a reason for each group. A test leaves it when it passes; it enters it
only with a reason that is not this change. Between commits the touched
namespaces, in a live REPL, are enough.

## What the inventory establishes

[ledger_03.tsv](ledger_03.tsv) records proposed destinations for the inherited
tree. Root `src/` still ships in the combined jar. During B1, integration edits
there touched reverse AD, axis maps, contraction facts, the compiler pipeline,
parameter handling and science overloads. Those callers still need disposition
when their packages are lifted.

The live inventory records physical extraction per module. The
[first compiler units](compiler-passes.md#c1-extraction-and-rewrite-boundaries)
are exercised by the joint AD experiment. CI checks JVM namespace
membership, direct Raster requires, outstanding source files over 1,500 lines
and isolated core and compiler suites. A pending split remains open under R8. Inventory
membership alone says nothing about semantic coverage, dynamic dependencies,
performance or release readiness. Review changes inside existing files against
the same steps even if the inventory stays unchanged.
