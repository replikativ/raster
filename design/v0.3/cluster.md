# B0 · Compiling an allocated cluster

Raster should be able to take a global numerical program and an inventory of
allocated resources and produce **one checked distributed schedule**. Each
worker receives a projection with local computations, transfers, storage
requirements and completion dependencies. A single CPU is the degenerate
case. Keep the small CPU installation independent of topology discovery,
network libraries and accelerator drivers.

The resource manager grants machines and budgets. Raster decides partition,
placement, replication, routes, collective algorithms, overlap and lifetime
within the grant. Runtime providers acquire the concrete resources, execute
the projection and report what completed. Spindel could coordinate epochs
and recovery without moving per-element work through the engine.

## What to recover

| Existing evidence | Contract to retain | Limit |
|---|---|---|
| [DistributedPlan](../../src/raster/compiler/ir/distributed_plan.clj) | Mesh, shards, directed links, shared serialization domains, explicit transfer DAG, capacity checks and simulation | Validating a supplied schedule leaves search and network discovery open |
| [Compute bindings](../../src/raster/compiler/ir/distributed_compute.clj) and [readiness](../../src/raster/compiler/ir/distributed_readiness.clj) | Reuse local LinkPlan views, distinguish owned regions, halo copies and physical boundaries, check initialization and freshness | Structural coverage alone cannot authorize reads |
| [Collective tests](../../test/raster/compiler/ir/distributed_refinement_test.clj) | Preserve contributions, arithmetic, output coverage and completion through projection | A legal mathematical reduction may violate floating-point order |
| [Route cost tests](../../test/raster/compiler/ir/distributed_cost_test.clj) | Separate measurements from legality, reject stale or mismatched contexts | Serialized host timings cannot predict asynchronous overlap by themselves |
| [GPU executor](../../src/raster/gpu/distributed.clj) and [materialization notes](../distributed-materialization.md) | Explicit placement, scoped outputs, checked bindings, teardown | A synchronous executor is insufficient evidence for multi-host delivery |

Keep these fixtures and extract their invariants as consumers move. Avoid
porting the 1,907-line distributed plan namespace as a unit. Use the same
local value, task, view and dependency definitions across scales. A network
transfer adds endpoint guarantees. It does not need a second kernel ABI.

## Compilation contract

1. **Snapshot resources.** Name workers separately from physical hosts,
   NUMA nodes, devices, memory spaces, copy engines and NICs. Include device
   features, driver/compiler compatibility, coherence and registration
   constraints, usable capacities, directed reachability and shared lanes.
   Include PCIe, peer links, network paths and host staging as relevant.
   Unknown capabilities cannot authorize direct access. Use explicit,
   testable staging when available. Keep live handles outside compiler data.
2. **Derive global obligations.** For each value version, record domain,
   dtype, producer, required regions, consumers and numerical policy.
   Partitioning needs exact coverage. Replication needs provenance. A halo
   cell needs the correct neighbor version or an explicit boundary producer.
   A collective needs membership, contributions exactly once, a permitted
   tree and output locations. Keep order-sensitive recurrences ordered.
3. **Generate candidates.** Start from a legal reference assignment. Vary
   sharding, tile size, placement, local kernel, route, staging, overlap and
   checkpointing together where useful. Bound search time. Reject capacity
   excess including overlapping lifetimes of replicas, pinned buffers,
   retained outputs, optimizer state and AD residuals. Recompute readiness
   and alias checks after placement. Unknown legality means decline.
4. **Rank and specialize.** A cut-through estimate adds path latency to
   bytes divided by bottleneck bandwidth. Model store-and-forward legs
   separately. Account for contention on shared switches, NICs, host memory
   and compute lanes. Record measurement scope, sizes, layout, topology,
   versions, load, variance and age. A changed cost may change preference.
   Loss of a required capability invalidates admission. Allow bounded REPL
   exploration with reproducible candidate records and a reason for each
   rejection. Retune on isolated inputs or a replay-safe snapshot.
5. **Validate and project.** Independently check the global schedule,
   including matching send/receive endpoints, byte counts, layout, value
   version, buffer generation and ordering. Each local wait needs a producer.
   Account for blocking transport, receive posting, bounded credits and
   collective order so a logical DAG cannot deadlock on finite buffers.
   Bind worker projections to one plan identity and execution epoch.
   Revalidate physical assumptions before any worker starts. On partial
   acquisition failure release only confirmed acquisitions in dependency order.
6. **Execute and publish.** A send completion permits source reuse only when
   the provider guarantees no more reads. Destination readiness requires
   successful receipt and visibility in the consumer's memory space. Keep
   registrations and outstanding accesses until matching completion. Reject
   stale or duplicate messages using plan, epoch, step, endpoints and version.
   A timeout cannot imply non-delivery. Fence uncertain participants before
   reuse. Publish a training update only when its required results agree on
   the epoch. Recovery requires a consistent checkpoint or a demonstrated
   idempotent replay protocol. Replan only across a safe cut.

### Bound validation work

During the analytic training suite, JVM stack samples reached kernel ABI
validation and SOAC equation checks under distributed plan assembly. This is
a reason to measure repeated work, not an attribution of total runtime.
Count validations separately for unique local artifacts, worker bindings and
schedule edges. Vary worker count with one shared immutable kernel. Check the
kernel once per distinct artifact and dependency snapshot inside a trusted
compiler invocation. Validate each placement and cross-worker dependency.
Recheck changed inputs and untrusted serialized plans. A caller-supplied
certificate flag cannot skip validation.

## Smallest tests that constrain the design

* **Unequal-batch training.** Split 3 and 5 examples across two workers,
  compute local gradient sums, combine and divide by 8 once. Averaging
  worker means equally is wrong. Check each step against the independent
  CPU oracle, including untouched frozen weights. Force both workers onto
  one device, then separate devices and hosts. Charge shared lanes once.
* **Stencil simulation.** Two uneven shards, periodic then explicit boundary,
  two time steps. Delay a halo, overwrite a source, inject a previous epoch
  and test a private interior that can advance independently. Compare all
  cells to a serial implementation. This challenges assumptions specific
  to collective training.
* **Resident inference.** Fork a decoder prefix, retain sibling outputs and
  constrain device and pinned memory. Check logits, transfer bytes and peak
  storage. Require a visible decline if no route fits.

Before extraction, keep the first two as design constraints. Before claiming
network support, run deterministic fake transports with loss, reordering,
duplicate delivery, exhaustion and cancellation, then a real two-host run.
Record end-to-end throughput, synchronization time, traffic by link, memory
peaks, compilation cost and prediction error. Simulated makespan is separate.

The [B0 model](../../verified/b0/model.clj) tests only a single fixed pair of
allocations, one private target and one in-flight transfer. A valid target
completion includes visibility. Source completion and target readiness are
independent. Epoch and version are checked in that fixed context. Extending
this to concurrent workers requires endpoint and step identities, explicit
failure states and a progress argument.

## Existing regression gate

Using JDK 25 and the OpenBLAS environment including `blas` from
[Phase A](phase-a.md#running-the-probes), run from the repository root.

```sh
clojure -J-Xmx4g -J-Draster.openblas.path="$blas" -M:test -r '^raster\.compiler\.ir\.distributed-(plan|cost|refinement|storage-plan|training|math-request)-test$'
```

This targets compiler and numerical fixtures. The analytic device descriptors
in the training tests do not exercise a physical network.
