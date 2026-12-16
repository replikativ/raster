# Inspectable compiler passes

This note records the proposed production architecture and the narrower
[working experiment](joint-ad.md). V1–V9 in [the specification](spec_03.md)
remain the product boundaries. A compiler pass can enrich facts about one
of these values without introducing a new language.

## Architecture

| Boundary | Authority | What remains open |
| --- | --- | --- |
| V1, checked program | TypedClojure evidence, resolved lexical slots, selected methods and guards | Inlining, differentiation, representation |
| V2, functional array equations | TypedSOAC with ordered scalar regions, numerical contracts, shapes, effects and explicit uses | Fusion, transposition, checkpointing |
| V3–V4, parallel plan | Dependence analysis, iteration domains, partitioning and required synchronization | Mapping to physical devices and local memory |
| Storage and V7 invocation | Live logical versions, views, input contracts, leases, transfers and buffer assignments | Choice among compatible physical plans |
| V5–V6, emission | Scheduled operations, kernel ABI, target limits, compiler flags | Compilation and linking for a particular target |
| V8–V9, execution | Bindings, run-time guards, completion evidence and ownership | Replanning the next safe invocation |

Use Pattern dialects for grammatical boundaries and rule selection. Use
ordinary functions for global dataflow, numeric legality and resource
analysis. Keep hardware measurements and speculative proposals outside
the semantic authority. AD consumes typed programs and produces typed
programs. It should not have its own buffer manager or backend.

The inherited [pipeline](../../src/raster/compiler/pipeline.clj) already
checks dialect arrows and provides diagnostics. Reuse that contract during
extraction. Its large namespace imports target implementations, which would
make it a poor dependency of the small standalone checker. Keep the pass
runner independent of those imports and supply the target at emission.

## What is implemented

The [seven passes](joint_passes.clj) currently cover planning between the
[joint array graph](joint.clj) and the [C-family emitter](joint_plan.clj).
These pass labels describe successive sets of facts about the same graph.
They are not the nine production values. The input adapter, AD,
optional TypedSOAC transformation, emission, benchmarking and driver
invocation remain explicit operations around the seven passes.

| Pass | Decision or evidence |
| --- | --- |
| check | Scopes, arities, input order, widths, projection bounds |
| uses | Reachable values and ordered pairs of consumer ID and operand position |
| fusion | Per-value reason for inlining, preserving or discarding a value |
| schedule | Feedback legality, materializations and work-items per problem |
| lifetimes | Inclusive intervals measured at the last actual reader after fusion |
| allocate | Reusable private slots, overlap check, scratch and feedback capacities |
| bind | Physical input planes, offsets and logical input/output extents |

Each descriptor declares its source and destination, required facts,
options and exactly the facts it adds. The runner supplies only the named
inputs, rejects a missing or overwritten fact, and annotates declines with
the pass. The ordinary path takes no trace snapshots. Inspection observes
the same pass results. The optional observer receives data and has no
return channel for edits.

A graph rewrite starts again with nodes and ordered outputs. This
conservatively invalidates all derived facts. Emission recomputes the plan
and compares it with the proposal. This detects stale or altered facts.
It does not independently prove the planner. Future incremental caching
should key each pass on its declared inputs, options, implementation
revision and applicable source/target guards. No cross-edit cache is
implemented here.

## Inspect or change one decision

Run `design/v0.3/check-joint repl` and set PORT to the printed number.
The following query needs no launch.

```sh
clj-nrepl-eval -p "$PORT" <<'CLJ'
(require '[joint :as j] '[joint-passes :as passes] '[joint-plan :as plan])
(def graph (j/program [6 2] (fn [e [a x]] [(j/matvec e 3 2 a x)])))
(prn (passes/pipeline))
(def report (passes/inspect graph {:parallel? true}))
(prn (:stages report))
(prn (passes/explain-value (:plan report) 4))
(println (plan/source (:plan report) :opencl))
(prn (:failure (passes/inspect graph {:parallel? true :fuse? false})))
CLJ
```

Slot 4 writes its three groups directly. Disabling fusion leaves arrays
that this schedule cannot make private to an individual group. The
diagnostic identifies the schedule pass and preserves the successful prefix.

For an interactive measurement use the same session.

```clojure
(require '[joint-probe :as probe])
(def lanes [[[1.0 2.0 3.0 4.0 5.0 6.0] [0.25 -0.5]]])
(def results (probe/explore! graph {} lanes 1))
(mapv #(select-keys % [:mode :failure :cpu-us :opencl-us]) results)
(mapv :mode (probe/rank results :opencl-us))
```

`probe/candidates` is pure. `explore!` compares each legal plan against
the interpreter on the supplied batch and checks device output against
native output. Any disagreement fails the experiment. Selection is local
to the caller. A measurement never authorizes a rewrite. Use
`design/v0.3/check-joint test` and `design/v0.3/check-joint probe` for
fresh processes.

## Three experiments informing the design

**AD and Pattern.** The [bridge](joint_soac.clj) converts closed FP64
add/multiply maps into real TypedSOAC equations, runs the inherited
Pattern fusion fixpoint, and imports its result. A value-numbering check
compares each ordered arithmetic expression and port with the original
before using the imported graph. A valid-looking change from multiply
to add is rejected. Repeated operands are preserved. The example
`(x+y)²` can become one map with two additions. Fewer maps can mean more
arithmetic. The bridge is an explicit post-AD experiment and accepts no
general user forms, effects, reductions or captures. The permanent
direction is one canonical TypedSOAC representation.

The [scalar algebra interpreter](joint_tower.clj) uses Raster Duals
over generated pulls and Taylor jets over primals. For the example in
[joint AD](joint-ad.md), direction [1,−2] gives a Hessian-vector product
[0,−6] and directional second derivative 12. Tests compare the mixed
interpretations with a differentiated pull graph on native C and OpenCL.
Dual/Jet objects are only used by the reference interpreter.

**Independent groups.** For a terminal ordered scatter with a regular
projection, full periods, no feedback and all producers inlined, assign
one work-item to each (problem, group). Evaluate terms in ascending
period and within-group order. The original index is
`(period * groups + group) * stride + k`. Each output has exactly one
writer and no private result array. This parallelizes rows of a matrix
contraction. The sum inside each row stays sequential. It gives no
permission for a parallel floating-point reduction tree. Multi-stage
feedback would require an explicit synchronization and placement plan.

**Graph storage.** Ordered equations plus an occurrence index suffice
for these straight-line programs. In `z*z`, a use of z in position 0
and another in position 1 must both reach AD. A set of neighbors loses
that information. The [optional comparison](joint_bifurcan.clj) stores a
vector of operand positions on each Bifurcan edge, builds linearly and
freezes the graph. Pattern 1.0.452 ships a Kahn implementation over
Clojure maps of sets. I found no Bifurcan dependency in that package.
The data structure used by a separate accelerator compiler is unknown.

Run `design/v0.3/check-joint graph` for the optional Bifurcan 0.2.0
dependency. The test checks exact ordered outgoing occurrences and
compares construction time. On this host the 2,048-node median was
639 µs for a dense consumer vector and 1,629 µs for the graph in one
fresh JVM. Bifurcan also builds the reverse index. This microbenchmark
does not cover persistent branching, incremental updates or placement.
Reconsider it when the workload involves many competing plans with
shared structure. Keep edge order and identity in the IR in either case.

## Measurement snapshot

The contraction probe runs four independent 512×64 matrix-vector products.
On the RTX 3080 Ti one fresh-process run measured 1,828 µs for the
factored per-problem OpenCL schedule and 221 µs for the per-group schedule.
Declared private result storage fell from 512 doubles to zero per work-item.
Native C took 203 µs and 164 µs respectively. A separate interactive
OpenCL run measured 1,611 µs and 205 µs. These are medians over 21
synchronous invocations after six warmups. C includes FFM staging,
OpenCL uses resident arrays, and neither includes compilation.
The experiment exposes concurrency when there are few problems and many
outputs. It does not parallelize a scalar sum or establish a general
speedup. The two optimizer workloads decline the per-group schedule.
The explorer reports that refusal with the scheduling pass.
