# Validation probe · Distributed training

On 7f6a3774 with JDK 25 and the pinned dependencies, [this isolated probe](validation_probe.clj)
certified the existing differentiated training fixture with two and three
logical workers on a single analytic OpenCL target. No session, device
allocation or network traffic. All candidate certificates compared equal to
the ordinary certificate. Ordinary independent verification repeated the
ordinary certification counts.

## What repeats

Each row is one certification of an already assembled plan. The entries
are calls to logical access projection, instance fact derivation, uncached
artifact checking, kernel body validation and typed SOAC validation.
The existing request scope is enabled in every experimental row.

| Worker batch sizes | Experiment | Access | Facts | Artifact | Body | SOAC |
|---|---|---:|---:|---:|---:|---:|
| 1, 3 | Ordinary | 15 | 37 | 916 | 1,886 | 622 |
| | Existing scope | 15 | 37 | 6 | 1,886 | 622 |
| | Share bindings | 5 | 17 | 6 | 950 | 322 |
| | Share structural checks | 15 | 37 | 6 | 54 | 13 |
| | Both | 5 | 17 | 6 | 30 | 13 |
| 1, 2, 4 | Ordinary | 24 | 60 | 1,412 | 2,836 | 944 |
| | Existing scope | 24 | 60 | 7 | 2,836 | 944 |
| | Share bindings | 8 | 28 | 7 | 1,432 | 494 |
| | Share structural checks | 24 | 60 | 7 | 79 | 18 |
| | Both | 8 | 28 | 7 | 43 | 18 |

The ordinary two-worker case involved 54 distinct kernel body objects and
13 SOAC program objects by identity. Fewer fresh bodies are constructed
when repeated binding derivations disappear. These are distinct objects,
not an estimate of semantically distinct programs.

* [Distributed validation](../../src/raster/compiler/ir/distributed_plan.clj)
  derives bindings. Refinement requests [readiness](../../src/raster/compiler/ir/distributed_readiness.clj),
  which derives bindings again and asks for transfer endpoints. Endpoint
  derivation calls [bindings](../../src/raster/compiler/ir/distributed_compute.clj)
  a third time. Each round asks every entry for its logical accesses.
* [LinkPlan](../../src/raster/compiler/ir/link_plan.clj) obtains ordered
  instance facts during validation. The access query derives them again.
  Readiness separately asks for initialization. Both projections could
  consume the checked local facts. That change remains unmeasured.
* [Static validation](../../src/raster/compiler/ir/static_validation.clj)
  already supports bounded request-local reuse. Artifact validation uses
  it. Body and SOAC validation do not use it at their public entry points.

## Timing and interpretation

Milliseconds per certification, three interleaved warm samples per variant
with counters removed. A new scope was created for each experimental call.

| Batches | Ordinary | Both | Median ratio |
|---|---|---|---:|
| 1, 3 | 1495, 1326, 1327 | 244, 253, 269 | 5.26× |
| 1, 2, 4 | 1815, 1814, 1626 | 331, 331, 277 | 5.49× |

This is a feasibility experiment. The timing excludes assembly, cold
compilation, independent verification, execution and any network overhead.
Worker count and model size both change. Do not infer a scaling law.

The probe temporarily wraps validators and reuses one binding result for an
identical plan and equal caller options. It assumes stable compiler inputs,
definitions and callbacks in a single isolated process. Equal certificates
do not establish identical callback traces, general soundness or correct
rejection of malicious plans. Production should first pass checked results
explicitly, as detailed in [the design](representations.md).

## Reproduce

Use separate fresh JVMs at the repository root. Set JDK and OpenBLAS variables
including `blas` as in [Phase A](phase-a.md#running-the-probes).

```sh
clojure -J-Xss8m -J-Xmx2g -M design/v0.3/tree_probe.clj
clojure -J-Xmx4g -J-Xss8m -J--enable-native-access=ALL-UNNAMED \
  -J--add-modules=jdk.incubator.vector -J-Draster.openblas.path="$blas" \
  -Sdeps '{:paths ["src" "modules/raster-core/src" "test"]}' -M design/v0.3/validation_probe.clj
```

Before B1 the first probe returned 0.0 for ordinary fields and 3.0 for distinct
slots. It now asserts that the ordinary model returns 3.0. The second command
reports each counter as a pair of
total invocations and distinct first arguments by identity.
