# Resource semantics for functional numerical programs

B0 design decision for B1, B2, C and D. The executable part is a finite
reference model outside the runtime classpath. This introduces no surface
syntax, execution policy or dependency on another language.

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
