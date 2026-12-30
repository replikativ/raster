# Resource semantics for functional numerical programs

B0 design decision for B1, B2, C and D. Finite reference models stay
outside the runtime classpath. The [ordered composition pass](#composition-across-lexical-scopes)
uses the compiler and the existing interval allocator.

## Decision

Keep ordinary numerical functions functional. A compiler may realize a
functional expression by mutating private storage when erasing the storage
operations recovers the same observable computation. An explicit operation
on a caller's mutable array must instead implement the promised writes,
aliases, exception order and partial results. Treating both as pure because
they share a kernel is unsound.

Use one resource judgment over checked operations. TypedClojure supplies the
checked host program. Raster resolves dispatch, conversion and numerical
semantics. Resource analysis consumes those identities and produces facts
about *uses*. It never guesses types or purity from the spelling of a call.

Write the judgment schematically as

    Γ ; Δ ⊢ e : T ⇒ Δ′ ▷ effects, demands

Γ contains reusable value facts. Δ contains outstanding rights and cleanup
obligations. Effects include failures, escapes and suspension. Demands
describe versions read, ranges written, initialization, memory requirements
and completion dependencies. A successful exit must return, transfer or
discharge each obligation. Exceptional exits require their own accounting.
Exclusivity is affine. Required cleanup cannot simply be discarded.

A declaration supplies a precondition to check at a boundary. Inference
can discharge the same precondition from freshness, exact uses, known
callees and control flow. A checked runtime guard can establish a remaining
fact before the operation begins. Missing evidence leaves the reference
implementation available. A requested bounded execution profile must
decline with the first unmet obligation. Never retry effects to try another
plan.

## Evidence by stage

| Owner | Required information | What it permits |
|---|---|---|
| V1 checked program | Binding and call identities, operand order, captures, result paths, control and failure edges | Compute aliases and escapes through branches, returns and callees |
| V2 structured operation | Logical inputs and outputs, iteration domain, old reads, writes, coverage, initialization, arithmetic and ordering laws | Compare functional and destination-passing realizations |
| AD consumer | Required primal versions, saved control and reuse of derivative environments | Extend liveness across delayed and repeated use |
| Physical planner | Allocation, generation, layout, canonical view footprints, budget and schedule | Propose reuse, separate storage, staging or recomputation |
| Executor | Actual aliases, reservations, leases, submission, visibility and completion evidence | Authorize access and retirement on the current state |

A transformation invalidates evidence whose inputs it changes. In particular,
derive required reads and writes from the original checked operation and
compare them with the proposed realization. Inferring both from the optimized
kernel makes the check circular.

## Inherited code audit

[Alias and liveness analysis](../../src/raster/analysis/memory.clj) and
[buffer fusion](../../src/raster/compiler/passes/scalar/buffer_fuse.clj)
already distinguish fresh arrays from borrowed parameters. Keep this
distinction and the backward last-use calculation. Their current S-expression
facts cannot establish uniqueness for general Clojure. The free-variable
walk skips map and set literals, the alias pass tracks a direct symbol
initializer, and an occurrence as a call argument does not say whether
the callee retains it. Annotations of an in-place alternative describe
candidate implementations. They cannot prove the old value is dead here.

The [audit](resource_audit.clj) runs trusted scalar pass inputs in a fresh
JVM with two registered operations. At d8429236 the dead-input, vector
and closure controls agree. These three cases change distinct arrays
containing 7 and 8 into two aliases of the array containing 8.

| Counterexample | Missing fact |
|---|---|
| Return a map containing both arrays | Structured result reachability |
| Keep an alias through a conditional, on its taken path | Union of possible aliases at a control join |
| Pass the array to a storing callback before last local use | Interprocedural escape and retention |

The probe calls fuse-let directly. It establishes a pass-level defect,
without assuming every public entry emits those forms. Keep the inherited
pass outside the trusted subset. Require the strict audit before promoting
any replacement. Do not fix these examples with another partial form walker.

[Parallel map](../../modules/raster-core/src/raster/par.clj) and
[materialization](../../modules/raster-core/src/raster/compiler/passes/parallel/materialize.clj)
already separate functional results and destination writes. Preserve
the logical operation through lowering. The imperative map can write at
an offset. Full coverage of its iteration domain need not initialize the
entire allocation. An accumulating operation reads previous contents.
Hoisting storage across calls additionally requires completion and an
initialization policy for *every* invocation. An output retained by the
caller can outlive a recording.

## One arena, two kinds of authority

[Region oracle](../../verified/b0/region.clj) above the existing
[resident transitions](resident-model.md). The state is committed by one
trusted owner. Copying a historical model state allows counterfactual tests
only. Production forks must consult the same authority.

* A destination token names a slice of one private arena. Move rotates its
  identity. Split consumes one token for two disjoint children. Join consumes
  adjacent, ordered children. No token operation duplicates storage or grants
  permission to ignore readers. Closing requires the reassembled right and
  a successful resident close. The initial capacity check is against one
  supplied budget, with no runtime allocator or global wallet.
* Borrow retains initialized contents. Fork creates an independent read
  lease. Releasing it prevents future submissions through that handle.
  Existing reservations survive. A lease conveys no destination authority.
* Reserve consumes the destination token and groups all external reads with
  an exclusive destination reservation. Rejection returns fresh authority
  to unchanged contents. Uncertain submission keeps authority in flight.
  Definite drained failure returns the right over uninitialized destination
  bytes. Success stamps a new version. Publication retains that version in
  the same transition. Cancellation alone is never proof of a drain.

For example, split eight bytes into [0,4) and [4,8). A pullback can borrow
the left slice and update the right slice using its previous contents.
Even after both host leases on the left have been released, the submitted
read prevents its overwrite. A successful publication on the right prevents
an immediate second update until its output lease is released.

## When can a parallel update reuse its own input?

For this fragment, independent lanes have write intervals Wᵢ that partition
the destination exactly. Each lane reads its own old bytes Rᵢ before any
of its writes, with Rᵢ contained in Wᵢ. Thus Rᵢ and Wⱼ are disjoint for
distinct lanes. An external operand is read through an ordinary retained
view. The owner rejects an overlapping external lease even if the local
lane calculation is valid. The exclusive reservation subsumes the internal
reads and blocks external readers. It requires their old bytes initialized.

A pointwise update qualifies. A shifted neighbor read crosses a lane boundary
and needs a separate output or a different proven schedule. An independent
tile can permute its own bytes if it reads all required old data first.
Reductions, colliding scatters, atomics, and masked partial writes need their
own semantics. A zero-length destination has no lanes.

The oracle trusts the supplied footprints, old-read ordering and complete
writes. The interval owner alone cannot verify a kernel. The model has no
GPU driver, strided layout derivation, general exception semantics or
automatic ownership inference. It models private scratch space. Invalidating
a failed output is insufficient for a public operation promising visible
partial writes.

## When may a result take the storage of its operand?

This is the rule for Futhark-style reuse. It is a rule about one use in a
V2 equation, and it adds no surface syntax. An equation `y = f(x, …)` may
write `y` into the slot that holds `x` when all of the following hold. Each
line names the owner of its evidence. Missing evidence means separate
storage. No pass guesses.

| # | Condition | Evidence |
|---|---|---|
| 1 | The slot is private scratch of this region: produced by an equation here, and neither a borrowed input, a direct output nor storage the caller can name | Physical planner |
| 2 | This equation is the last reader of every value that resides in the slot. That includes views of it, fused reads that reach it through inline operands, and values held for the epilogue | Dataflow last use over the ordered region |
| 3 | No value in the slot escapes: it is not reachable from the result (also through a map, vector or record), not kept by an alias on any control path, and not retained by a callee or callback | V1 checked program |
| 4 | AD needs no version in the slot after this point, for a delayed or repeated pullback | AD consumer |
| 5 | The lane condition of the previous section holds for `f` with `x` as the old contents: each lane reads only its own old elements, before its writes | V2 footprints of the original equation, never of the optimized kernel |
| 6 | `y` covers its extent completely, or `f` is defined as an update of the old contents. Extent, element size and residency match | V2 and planner |
| 7 | A failure inside `f` leaves the slot dead. Nothing can observe the partial write | Follows from 1 and 3 |

Conditions 2 to 4 together are uniqueness: at this use, the equation holds
the only right to the contents. In the judgment above, the use consumes the
affine right in Δ and the result receives a fresh one for the same slot.

Uniqueness is inferred inside a region. After inlining, a region is one
ordered program and last use is exact. A parameter of the region is
borrowed, so condition 1 fails for it. A non-inlined callee receives its
arguments as borrowed and returns fresh storage. A declaration that a
function consumes its argument would let reuse cross that boundary. It is
a precondition checked at the call (the caller must prove 2 to 4), as in
Futhark's `*` types and the declared path in Klara. It is not introduced
now.

The three audit counterexamples each fail condition 3. An explicit
`map!` into a caller's array is not reuse. It is an operation with promised
writes and stays as written.

The planner proposes reuse and an independent replay checks it. Today
[`storage/verify!`](../../modules/raster-compiler/src/raster/compiler/storage.clj)
reserves the destination before it reads any operand, which rejects every
in-place update. The extension admits exactly one operand per equation as
the old contents, and only with a certificate for conditions 5 and 6. All
other operands are still read after the reservation. At run time the
exclusive reservation of the arena owner stands for the same right.

Order of work: the certificate for condition 5 on pointwise maps and
tile-local updates, the verifier extension with the three counterexamples
and a shifted read as refusals, then the planner proposal. Scans,
reductions into their own input, scatters and masked writes stay on
separate storage until each has its own lane argument.

## Composition across lexical scopes

A logical value can have many readers. The right to replace a range is
affine. An outstanding access is a cleanup obligation and has to be
discharged. These three rules apply at every derivative level. A child
scope may reuse its parent's scratch only after the last consumer of
the old version has finished. An enclosing derivative can introduce
that last consumer. Finalize storage after composing the derivatives,
and check placement again when fusion or rematerialization changes uses.

### Reference transitions

[`b0.scope`](../../verified/b0/scope.clj) adds a tree of frames over a
single region oracle. It is a finite reference, with one serialized
authority. Frame names and handles only have meaning in its current state.

* Entering a child moves an exclusive subrange, rotating its token. Each
  captured read gets an independent lease. A parent can split a range
  and admit siblings over disjoint destinations.
* Reserving transfers the destination to the operation. The operation
  protects reads independently of the leases used for admission.
  Only a terminal event returns a fresh destination right. An uncertain
  submission stays outstanding. A rejected reservation leaves old data
  intact. A drained failure leaves its destination uninitialized.
* Leaving requires no child, no outstanding operation and a single
  reassembled destination. Transfer the right and fork exported leases
  into the parent before dropping local leases. Duplicate exports have
  independent release obligations. Invalid transitions refuse atomically.
  An escaped pullback can be called repeatedly until its environment is
  released. Its submitted calls must still drain.
* The oracle declines early exit with pending work. A future asynchronous
  executor would need a checked handoff of those obligations to a longer
  lived owner before permitting that exit.

[Ansatz lemmas](../../verified/scope_proofs.clj) cover the arithmetic of
reader counts at escape, continued exclusion by a retained or pending
reader, and strict separation of inclusive use intervals. The comparison
runs the count projection over 72 actual import/export combinations.
This assumes truthful completion evidence and correct counting of
authority. Neither the allocator nor the full transitions are proved.

### Ordered compiler pass

[`passes.scope`](../../modules/raster-compiler/src/raster/compiler/passes/scope.clj)
plans a finite tree of immutable ordered calls in one address space.
A scope has formal arguments, ordered calls and results. Each call
binds fresh local names, invokes either another lexical scope or an
artifact, and supplies arguments by name. For example, given a compiled
unary operation named `:f`,

```clojure
(def pair '{:inputs [x]
            :calls [[[a] :f [x]] [[b] :f [a]]]
            :outputs [b a]})
(def tree {:inputs '[x]
           :calls [['[a b] pair '[x]] ['[c d] pair '[a]] ['[e] :f '[b]]]
           :outputs '[e c x e]})
(def artifacts {:f [schedule module sizes cut]})
(def layout (scope/plan artifacts tree))
(scope/verify! layout artifacts tree)
```

1. Each artifact uses the existing checked local
   [execution plan](execution.md#compiled-local-batches). It accounts for
   one opaque workspace and every distinct fresh result. Inputs and
   outputs unify at the concrete carrier and shape. Reject untyped root
   arguments, unknown names, ambiguous bindings, mixed targets and
   declared writes. The ordered convention passes scalars by value and
   copies scalar results out of local workspace at call completion.
   For joined execution, use `(:layout (scope/prepare artifacts tree true))`
   and check with `(scope/verify! layout artifacts tree true)`. The
   resident convention materializes a computed scalar when a subsequent
   leaf takes it as an argument or when it escapes the root scope.
   These rank-zero buffers follow the same rules as arrays through the
   last consumer or final copy. Caller scalars still pass by value.
2. Expand names lexically. Every call receives a distinct path and each
   fresh definition an identity. Returning an input or naming a result
   twice preserves its identity. Root array inputs and exported buffers
   stay outside private storage. An inner export used only by another
   child stays eligible for global reuse.
3. For each call, reserve all fresh storage before reading any input.
   Extend every operand, destination and workspace through the last
   reservation of that call. The existing best-fit
   [interval allocator](../../modules/raster-compiler/src/raster/compiler/storage.clj)
   assigns whole slots across scopes. Reuse starts strictly after the
   last consumer. Each leaf still uses its own checked workspace offsets.
4. Rebuild demand from the trusted tree and artifacts. Replay ownership
   of each proposed slot, with all simultaneous writes installed before
   checking reads and destinations. A stale read, colliding destinations
   or insufficient capacity invalidates the assignment. The verifier
   returns reconstructed call data. A layout carries no executable or
   device identity. The runtime must bind the same compiled artifacts and
   check actual generations, capacities, aliases and completion order.

The budget of a fully preallocated instance includes each root in
`:external` and each entry of `:capacities` once, after provider rounding.
The private allocator reserves at least one byte even for an empty buffer.
A full allocation can be pinned by a small borrowed view. On binding an
external view, charge its actual physical root once across aliases. The
logical interface sizes cannot establish the total physical peak by
themselves. Include staging, concurrent invocations and other resident
state separately. Private slots are a feasible assignment for the given
order. Minimum memory is not guaranteed.

### AD environments and implicit differentiation

`scope/pullbacks` takes a concrete program, reverse options, a pull count
and an escape flag. It builds alternatives directly from
`reverse/delayed-options`. Bind every dimension before the split. Even
a vector sum can have a backward call whose only input is a scalar seed,
which says nothing about the gradient length.

The forward child exports exactly the needed borrowed inputs, retained
results and private saves alongside its ordinary results. Each pull gets
its own seeds and shares these versions. Exporting the environment
keeps the captures alive after the last scheduled call. A zero-pull
escape describes a delayed pullback. Replaying can extend the lifetime
of inputs. Compare the capacities of both complete plans, including
escaping roots, before choosing between them.

The [inherited fixed-point rule](../../src/raster/ad/fixed_point.clj)
differentiates an accepted solution on a differentiable, isolated branch.
For z* = g(z*, θ), the implicit pullback at seed v solves

```
(I - D_z g(z*, θ)ᵀ) λ = v
dθ = D_θ g(z*, θ)ᵀ λ
```

This is a different mathematical contract from differentiating a finite
iteration. Never substitute it based on memory pressure. Require an
accepted primal, a nonsingular linearization and a checked adjoint solve.
Preserve the chosen solution, parameter versions and any required
linearization, preconditioner or control data through every consumer.
The primal iteration history can die unless another consumer demands it.
Storage for the adjoint depends on the linear solver. A contraction
iteration can use constant workspace while a growing Krylov basis can
require more. An outer derivative must account for dependence on z*.

The [tests](../../modules/raster-compiler/test/raster/compiler/passes/scope_test.clj)
use known fixed points of two contractions and compare repeated
applications of their generated VJPs with analytic derivatives. The
coupled case g(z, θ) = (θ₀ + z₁/2, θ₁) distinguishes the Jacobian from
its transpose. For seed (1, 2) the parameter cotangent is (1, 2.5).
The 8- and 64-step plans have the same private capacities.
This tests storage for a particular adjoint algorithm. General vector
solving and automatic implicit-rule registration in the new path
remain open.

Additional cases cover nested reverse transforms, multiple seeds,
retained and replayed captures, a frozen matrix with a rank-one update,
two Adam steps differentiated against central differences, corrupted
layouts, and admission by the runtime interval owner. These tests use
the ordered interpreter at call boundaries. The [resident device runner](execution.md#resident-ordered-scopes)
also uses these slots for ordered calls, including delayed pullbacks
and both implicit adjoint examples. The [joined path](execution.md#joining-and-recording)
uses the same assignment with one exclusive reservation per slot for the
whole batch and dependency edges inside it. Multi-queue execution and
cross-call donation remain integration work.

### Reproduction

```sh
clojure -Srepro -Sdeps '{:paths ["verified"]}' -M -m b0.scope-check
clojure -Srepro -J-Xss16m -J-Xmx3g -Sdeps '{:paths ["verified"] :deps {org.replikativ/ansatz {:mvn/version "0.2.686"}}}' -M verified/scope_proofs.clj
(cd modules/raster-compiler && clojure -Srepro -J-Xss8m -M:test -n raster.compiler.passes.scope-test)
```

To inspect storage interactively, start a REPL in `modules/raster-compiler`
with `clojure -Srepro -J-Xss8m -Sdeps '{:paths ["src" "test"]}' -M`.
This example plans two pulls of the
derivative of a nonlinear recurrence.

```clojure
(require '[raster.compiler.passes.scope :as scope]
         '[raster.compiler.passes.scope-test :as fixture]
         '[raster.compiler.passes.reverse :as reverse]
         '[raster.compiler.passes.reverse-test :as r])
(let [p (reverse/vjp (r/recurrence 128 :left))]
  (for [escape? [false true]
        {:keys [mode programs scope]} (scope/pullbacks p {} 2 escape?)
        :let [artifacts (update-vals programs fixture/artifact)
              {:keys [bytes outputs external capacities]} (scope/plan artifacts scope)]]
    [mode escape? {:private (reduce + capacities)
                   :external (reduce + (vals external))
                   :exported (reduce + (vals (select-keys bytes outputs)))}]))
```

On this fixture both strategies reserve 33,792 logical bytes including
external arrays. When the environment escapes, retain exports 13,312
bytes and replay exports 11,264. Exported roots are already in the
external budget. The difference matters when a caller keeps many
environments alive. These figures exclude provider overhead and the
cost of recomputation.

## Cross-project contract

Adopt the distinction between inferred and declared ownership in
[Klara](https://github.com/replikativ/klara/blob/main/design/04-ownership.md).
The inferred path checks erasure against a functional reference. The
declared checker threads rights at branches and recur and restricts
multi-shot capture. A Klara snapshot borrow and a Raster live read lease
have different costs and release obligations. An adapter must say which
it supplies. Across Spindel suspension, move authority to a trusted owner
before capture. A resumable branch can keep a reference to the owner or
a separately granted lease. A duplicated continuation must never recreate
an exclusive token.

[Carpaccio](https://github.com/replikativ/carpaccio) already has explicit
arenas and native shared and exclusive borrows. A foreign import needs a
root allocation identity, layout, bound, owner lifetime and release
protocol. A lexical arena must drain or transfer outstanding work before
leaving scope. A JVM reference alone cannot keep a native arena open.

Follow Meta-Carp's research on [allocator capabilities](https://github.com/replikativ/metacarp/blob/5e5130d582069f5b2a90dcaafbba9698d6bdf740/docs/allocator-parametric-memory.md)
and [library effects](https://github.com/replikativ/metacarp/blob/5e5130d582069f5b2a90dcaafbba9698d6bdf740/docs/standard-library-memory-effects.md).
Attach summaries to selected implementations and their dependency revisions.
Include allocation, growth and possible relocation, aliases returned or
retained, initialization, callbacks, exceptions and suspension. Require
transitive coverage of reachable library, generated and foreign calls.
A measured allocation count is useful for discovering missing summaries.
Zero observed allocations cannot certify a closed program.

Keep three independent questions for AOT. Can all calls be resolved for
the target? Can all live storage fit the admitted capacity including
alignment, staging, saved values and nested temporaries? Can the hot
region execute without requesting new allocations after preparation?
A program can satisfy any one without satisfying the others. Charge the
peak of simultaneously live physical storage, counting each allocation
once. A bump arena may retain its high-water mark after logical death.

[Klara accounting](https://github.com/replikativ/klara/blob/main/design/10-accounting.md)
and Dvergr/Kontor can authorize a budget at entry and settle a receipt at
exit. Split and join conserve byte capacity within the grant. A spend
adds to cumulative cost, while a lease temporarily occupies capacity.
Two halves of the same size may have different locations and contents.
A scalar balance cannot authorize a particular memory access. Keep these
systems independent of the numerical inner loop.

## Evidence and reproduction

From the root on JDK 25, in fresh processes, run

```sh
clojure -J-Xmx1g -Sdeps '{:paths ["verified"]}' -M -m b0.region-check
clojure -J-Xmx1g -Sdeps '{:paths ["verified" "modules/raster-core/src" "modules/raster-core/test"]}' -M -m raster.runtime.owner-test
clojure -J-Xss16m -J-Xmx2g -Sdeps '{:paths ["verified"] :deps {org.replikativ/ansatz {:mvn/version "0.2.686"}}}' -M verified/region_proofs.clj
clojure -Srepro -J-Xmx1500m -J--add-modules=jdk.incubator.vector -M design/v0.3/resource_audit.clj
```

Pass `--strict` to the last script to fail on semantic differences. It
currently reports the three inherited defects above. The other checks
are expected to pass.

* [Region checks](../../verified/b0/region_check.clj) include all 700
  functions selecting one old byte or a constant per output byte for
  one to four bytes. Compare admission with agreement of every serial
  order against immutable reads on a distinguishing input. This tests a
  finite fragment. It is not completeness for equivalent numerical functions.
* [Interval owner differential](../../modules/raster-core/test/raster/runtime/owner_test.clj) checks seven split
  points and five event histories each. The projection compares stamps,
  leases, active ranges and retirement using the existing D2 owner.
* [Ansatz](../../verified/region_proofs.clj) checks width conservation
  and two directions of cross-lane exclusion, and executes the checked
  width against 136 concrete splits. The complete transition system,
  checker soundness and correspondence to a compiled kernel remain open.

Before automatic reuse, require a checked source-to-footprint translation,
the strict escape audit, and tests with aliasing imports and exceptions.
Before AD scheduling, require the derivative transform to expose which
primal versions it retains. A planner can then choose leases, copies or
recomputation without changing the derivative's logical inputs.
