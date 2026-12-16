# B1 design · Representations and validation

Proposal against 7f6a3774. [B0](numerical-model.md) sets the observable
semantics. This document defines what each consumer can rely on. Keep these
as three views of a program with shared IDs. Only the first two belong in
the small CPU package. An ordinary call need never construct a schedule.

## 1. Values and structured arguments

Retain the source type, a logical value description and a calling convention
separately. Logical descriptions are recursive. Tensor dimensions refer to
scoped values or constants. A scalar has no axes and a distinct kind. A
product describes fields, presence and reconstruction. Opaque values stay
with the host. Keep the source dialect and expansion environment at the
adapter. The checker can establish field facts independently of the machine
representation. Example of a closed two-field parameter after checking:

```clojure
{:root 7
 :fields [{:path [:k/w] :slot 0 :binding 11 :role :param}
          {:path [:q/w] :slot 1 :binding 12 :role :param}]
 :slots [{:kind :tensor :dtype :double :shape [1]}
         {:kind :tensor :dtype :double :shape [1]}]}
```

* Root and binding numbers are local to one resolved program. Key the field
  index by root identity and full path. Preserve namespace and index type.
  Slot ordinals come from canonical schema order, independent of first use.
  Derive parameter lists, accesses, AD paths and reconstruction from the
  same index. Emit fresh, capture-avoiding local symbols at the JVM boundary.
  Key packed class layouts by a checked ordered signature independent of
  generated names. Resolve hash collisions by comparing full signatures.
* Encode after argument evaluation and applicable shape checks. Retain open
  rows, optional presence, host record constructor and metadata as required
  by the observation contract. If the adapter cannot preserve them, use the
  ordinary path or report an unsupported explicit compilation. For pure
  projections the original object can stay with the caller. Never reconstruct
  a whole public record from its required fields alone.
* Decide AD activity per use. Decide trainability per declared leaf. Determine
  actual aliasing only on binding. Two slots may reference the same array.
  Reject unsupported tied updates before writing anything. Large signatures
  may pack into a container without changing path identity or calling order.

**Regression fixed in B1.** In [the tree probe](tree_probe.clj), `defmodel`
formerly computed 5 − 2 as 0 because both `:k/w` and `:q/w` became `w__w`.
The [flattening pass](../../modules/raster-core/src/raster/compiler/core/params_flatten.clj)
now allocates distinct slots at shape preparation and carries them into
deferred body rewriting. The probe checks the public path returns 3.
Test namespace collisions, separator collisions, an ordinary argument named
`w__w`, shadowing, nested vectors, repeated references, aliases and unused
leaves through lazy JIT, AOT and the packed train step.

Ownership of the logical leaf description belongs in core. The existing
[AbstractValue](../../src/raster/compiler/ir/abstract_value.clj) is a later
planning view. Derive it from logical leaves plus layout, sharding and
placement constraints. Keep physical packing separate from source structure.
For example one quantized tensor can require data and scale buffers.

## 2. Resolved program

Use an ordered, lexically scoped expression language in administrative
normal form. Bind each nontrivial computation once. Keep branches and loop
bodies as nested regions with explicit inputs and results. Each instruction
retains its origin for errors. Values cross region boundaries by ID. No
global mutable node registry. The following is illustrative data for the
same difference function under a pinned numerical definition environment.

```clojure
{:params [11 12]
 :bindings [[13 [:read 11 [:const :long 0]]]
            [14 [:read 12 [:const :long 0]]]
            [15 [:call 4 [13 14]]]]
 :return 15}
```

Call 4 indexes a call site, not a function name. Each site records callee
evaluation, lexical or global lookup, selection policy, invocation target,
argument and result conversions, guards, failure behavior and dependencies.
A dynamic receiver is itself an ordered operand. Preserve separate source
and implementation identities from
[call-description](../../modules/raster-core/src/raster/compiler/core/op_descriptor.clj).
[Selected signatures](../../modules/raster-core/src/raster/compiler/core/dispatch.clj) provide
candidate facts. Require actual dispatch correspondence before specialization.
A result type alone grants no right to substitute an intrinsic.

1. Resolve lexical references and control once after frontend expansion.
   Represent literals, local references, global reads, calls, branches,
   loops with simultaneous carry updates, returns and exceptional exits.
   Keep unmodeled Clojure forms in their original host scope. Decline the
   surrounding region when crossing it would lose handlers or tail context.
2. Interpret a region as control, lexical environment, continuation and
   store. The continuation includes the next binding and active handlers.
   A compiled call consumes the already evaluated operands and returns one
   result or failure to that continuation. An async submission returns a
   ticket. Suspension remains a host operation. A guard miss calls the
   ordinary target at the same point, without repeating a read or callback.
3. Specialization runs the same transfer rules over known values, abstract
   facts and residual references. Keep potentially throwing reads in order.
   Terminate loop analysis by widening unstable facts and residualizing the
   loop. Never execute a dynamic callback during inspection. AD transforms
   explicit control and emits new bindings, version requirements and saves.
4. Attach facts to the defining region and its dependencies. An edit to
   method selection invalidates affected calls and their dependents. A new
   placement need only reconsider target-dependent operations. Begin with
   whole-request invalidation. Narrow it only after dependency tests pass.

At a REPL expose the source path, instruction, inferred facts, guard and
decline reason. A pass consumes a declared region, produces replacement
data and reports changed definitions. Validate scope, effects, representation
and numerical obligations at that boundary. Pattern matching can implement
a rewrite. It cannot supply the legality proof. Klara can target this
language when it can express the same lookup and continuation contracts.

## 3. Storage and execution

Lower logical value versions to tasks and typed storage requirements.
A local task names the region, read/write views, prerequisites, produced
versions and completion condition. A transfer names two endpoints with
separate completion guarantees. Preserve [cluster constraints](cluster.md)
through local projection. Keep code generation independent of physical
addresses except when the specialization explicitly guards them.

| Owner | Produces | Recheck when |
|---|---|---|
| Region compiler | Typed operations, effects, ordered exits | Source, definitions, law or policy changes |
| Target compiler | Immutable artifact, launch and ABI obligations | Code, dtype, target features or compiler changes |
| Local linker | Ordered accesses, required inputs, conditional writes | Bindings, layout, caller policy or artifact changes |
| Global planner | Shard coverage, endpoint assignments, freshness and order | Placement, routes, versions or dependencies change |
| Runtime | Binding checks, generation leases, completion evidence | Every acquisition, submission and completion |

The plan names storage symbolically. The executable resolves physical
identity across workers, including borrowed storage, pinning and registered
network buffers. Verify bounds, alias exclusions and memory budgets after
binding. A valid program can fail binding. A successful binding can fail
submission. Only confirmed completion and visibility permit publication.

## Validation belongs to the producer of each fact

The [probe](validation-results.md) motivates a specific extraction order.

1. Use [LinkEffectEvidence](../../src/raster/compiler/ir/link_plan.clj) as the
   source of both logical access summaries and initialization. Project
   `:step-facts` and `:initialization` from one validated local result.
   Keep required versus complete writes distinct. Audit descriptor callbacks
   before sharing results. If a size or scalar function is observable or
   depends on mutable input, preserve its documented evaluation points or
   leave that entry on the ordinary path.
2. Pass the checked binding report explicitly to transfer resolution,
   readiness and refinement. Run coverage, alias, producer, ordering and
   placement checks for each relevant use. Keep standalone public queries
   self-validating. Recompute independently at untrusted verification.
3. Only then reuse expensive structural checks of immutable compiler data
   within one request. Restrict reuse to audited validators and frozen inputs.
   No effectful callbacks, mutable byte contents, ambient policy changes,
   user-provided validation bits or live handles in this authority. Retain
   the thread, size and failure bounds of the existing validation scope.
   Expire authority before invoking user code. Never share across JVMs.

Acceptance requires differential refusal reasons as well as successful
results. Mutate a view, definition, callback result, math policy, artifact
and route independently. Test identical values from distinct loaders,
failed validations, reentrant callbacks and thread handoff. Measure repeated
work on both training and halo simulation. Remove the superseded derivation
when all consumers use the same checked producer.

### Structured value diagnostic

Run [value_probe.clj](value_probe.clj) from modules/raster-core with
`clojure -Srepro -J--enable-preview -M ../../design/v0.3/value_probe.clj`
under each JDK. Check the actual emitted Pair class flags. Each batch
verifies 20 checksums over 65,536 pairs. Five warmup rounds precede seven
measurement rounds. The workloads construct a temporary pair and read it
immediately, scan an existing Pair array, and refill then scan that array.

A stock JDK 25.0.5.1 run with other builds active gave median 1.37, 3.83
and 14.17 ns per pair respectively. Thread allocation was below 0.01 bytes
per pair for the first two and 32.00 for refill plus scan. Thus ordinary
JIT optimization already removes almost all temporary allocation here.
Check stored values separately. An identity-free class alone does not
establish flat storage, particularly for nullable arrays. Measure array
layout separately before claiming flattening. These are diagnostics only.

### Valhalla lworld 12e87d09246d · JDK 28

Run `bash design/v0.3/value_matrix.sh` from the worktree root. The script
runs the same probe in five fresh JVMs. The final run adds the VM-internal
LooselyConsistentValue annotation via an isolated source overlay. This is
a single-threaded layout experiment only. The JDK permits torn reads of
these values under concurrent updates. No Raster runtime code opts in.

| Pair of doubles | VM-reported flat | Temporary ns | Scan ns | Fill + scan ns | Fill + scan allocated bytes |
|---|---|---:|---:|---:|---:|
| JDK 25 fallback | unqueried | 0.93 | 1.17 | 6.59 | 32 |
| JDK 28 fallback | unqueried | 0.95 | 1.24 | 5.86 | 24 |
| JDK 28 preview | no | 0.96 | 1.34 | 7.52 | 32 |
| Preview, null-restricted request | no | 0.92 | 1.13 | 6.47 | 32 |
| Preview, null-restricted and loosely consistent | yes | 1.02 | 1.02 | 2.16 | <0.01 |

Units are per pair. One JVM per variant with seven measured batches.
The array is allocated before measurement. These numbers measure allocation
during replacement and scan, never total live storage. Use within-run
comparisons only. The ordinary nullable and restricted preview arrays both
reported atomic updates. Only the experimental flat array reported non-atomic
updates. All checksums matched.

V1d must distinguish identity freedom, nullability, atomicity and actual
layout. A future backend may consider non-atomic storage only with a
race-freedom argument covering writers and readers, including publication.
Retain ordinary storage semantics otherwise. A product representation in
separate primitive arrays is a useful next comparison under the same
ownership constraints.

### Public value contract

Keep `raster.core/defvalue` in the CPU core. Existing callers include Complex,
Int8, Float16, scientific distributions and agent state. Preserve positional
factories, typed fields, keyword lookup with defaults, dispatch, parametric
specialization and the generated structure-of-arrays helpers. The current
stock fallback uses deftype with ILookup and value equality. Earlier
documentation said defrecord. Full map behavior would introduce collisions
with fields named size and count. Keep those fields accessible on both VMs.
A representation change must preserve observable behavior, including any
existing references inside a product. Identity-free outer storage does not
imply exclusive ownership of its fields.
