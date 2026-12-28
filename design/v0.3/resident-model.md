# Versioned resident memory · D contract experiment

Extends [B0](numerical-model.md#4-memory-and-locality) for the
[AD workloads](ad-residency.md). This is a specification and differential
oracle outside the published classpath. No replacement executor ships here.

The [external memory contract](external-memory.md) adds sealed and
persistent roots, copies that carry versions, early read retirement and
durability. The [region extension](resource-semantics.md) models exclusive subranges
and read-before-write operations above these transitions. The underlying
resident and D2 APIs still reject overlapping independent reads and writes.

## Three independent lifetimes

| Decision | Required evidence |
| --- | --- |
| Overwrite bytes | No overlapping live value lease, reserved reader, pending or uncertain reader, or writer. A future reader must have retained the version before publication. |
| Reuse a recording | Previous submission retired, including owned event or profiling resources. Waiting alone can leave the slot busy. |
| Free the allocation | All views with retained authority, prepared bindings and submissions released. A binding may keep the allocation alive without claiming its current contents. |

For example, a forward invocation owns a saved tensor. Two pullbacks
reserve reads while their leases are live. Releasing those leases prevents
additional invocations. A read survives release even before submission.
Completing one pullback leaves the other's reservation intact. After both
drain the data can be overwritten. The allocation can still be referenced
by the prepared executable. A bound address alone never grants access to
a particular value version.

## Reference transitions

[resident.clj](../../verified/b0/resident.clj) layers immutable grouped
transitions on [B0 reservations](../../verified/b0/model.clj). One owner
scopes device and allocation IDs. Each allocation has a generation and
monotone ticket serial. Reopening advances the generation and starts with
uninitialized storage. A successful complete write stamps byte i of the
covered range with `[:write ticket i]`. Partial overwrites preserve
unrelated stamps.

* `retain` captures the current initialized version. `fork` gives a sibling
  independent release authority. A delayed use supplies its original handle.
  Looking up the latest version by address would change the program.
* `reserve` takes all reads and complete write ranges together or refuses.
  Each read gets its own ticket. Refusal leaves no reservation behind.
  Overlapping in-place reads and writes require a separate kernel contract.
* `:reject` proves no submission happened. `:uncertain` keeps reservations
  intact even if the host cannot tell whether a submission happened.
  Only trustworthy completion evidence resolves uncertainty.
* `:failed` means a definite drain with potentially partial writes. It
  invalidates the entire destination region. `:complete` commits internal
  writes. `publish` commits and retains all escaping outputs atomically.
  Publication never exposes a window for an intervening overwrite.
* `release` retires one handle. An empty lease models an address-only pin.
  `close` requires all outstanding tickets gone.

These transitions assume serialized commits by one trusted owner. Model
tickets are data, not security capabilities. The byte vector is deliberately
small and exact. Production should track intervals or proven equivalent
version groups, with conservative read footprints for strided views. Bounding
a strided partial write by its span does **not** establish that holes were
initialized. The oracle accepts only complete contiguous writes.

* A write `{:update h}` replaces the bytes that the live handle h holds and may
  read them first. This is what a program with a destination does
  (`ordered/place`): each iteration reads its elements before it stores them,
  which the compiler has checked. The handle is retired in the transition that
  reserves the write, so no other use can come between. Any other handle or
  read of these bytes refuses it, which is how two arguments that are one
  buffer are found. `:reject` brings the handle back.

## Evidence on JDK 25

* [Six model tests](../../verified/b0/resident_check.clj), 3,836 assertions.
  The bounded exploration enumerates all 420 shuffles of two independent
  releases, submit → uncertain → complete and submit → failed, after
  reserving both reads. It checks overlapping and adjacent writes and close
  at each of 1,266 prefixes. Other tests cover stale owners and generations,
  duplicate completion, rejected writes, failed publication and empty views.
* [Ansatz](../../verified/resident_proofs.clj) checks five arithmetic lemmas
  about read handoff, positive outstanding counts, retirement, common bytes
  and fresh serials. The executable definitions agree with the model on all
  prefixes and 2,025 span pairs. The proofs assume unique ticket accounting,
  monotone serials and truthful driver evidence. They do not prove the
  transition implementation, concurrent linearizability or device code.
* [Inherited runtime comparison](../../verified/b0/resident_runtime.clj)
  and CUDA execution suite, 12 tests and 744 assertions. The private
  LinkModule write guard agreed on 675 pairs spanning same storage, distinct
  allocations and distinct devices. The fake CUDA driver exercised clean
  retirement and a failed stream drain. The latter keeps the owner pinned.
  The model permits later independent completion evidence, which the
  inherited failed-drain path does not supply.
* [CUDA AD probe](cuda_ad.clj) on RTX 3080 Ti checked eight submissions
  across delayed and fused execution. All 16 premature resubmissions were
  refused, before and after await. The next intended reuse after event
  release succeeded. Values and gradients matched, with zero child leases
  after cleanup. This exercises recording ownership, not a general device
  allocator, native CUDA Graphs, concurrent streams or teardown of the root.

## Reproduce

Use the [Phase A shell environment](phase-a.md#running-the-probes) and
[CUDA setup](ad-residency.md#reproduce). Run each command in a fresh JVM.

```sh
clojure -Sdeps '{:paths ["verified"]}' -M -m b0.resident-check
clojure -J-Xss16m -J-Xmx2g -Sdeps '{:paths ["verified"] :deps {org.replikativ/ansatz {:mvn/version "0.2.686"}}}' -M verified/resident_proofs.clj
raster_probe '{:paths ["src" "modules/raster-core/src" "test" "bench" "examples" "verified"]}' -m b0.resident-runtime
raster_probe "$ref" design/v0.3/cuda_ad.clj
```

## D2 interval owner experiment

[The candidate](../../modules/raster-core/src/raster/runtime/owner.clj) stores sorted change points per allocation.
A lease pins a version of a range. An operation's read names a held lease,
for its whole span, or a subspan of it. The lease is the permission and the
read is the range one operation accesses, so a planner's footprints need
not match how the caller partitions its leases. Releasing the lease leaves
an outstanding read protecting only its own range. The oracle applies the
same rule (`b0.resident/read-view`).
A write splits at its endpoints, replaces interior runs and coalesces equal
neighbours. Nil marks unavailable contents. Tickets are opaque objects.
An owner commits all allocation reservations, publication or retirement by
one compare-and-set. A competing transition can force recomputation of the
pure update. Driver calls run outside the retry loop. Admission finds
conflicts through two indices per allocation: disjoint write spans in a
sorted map and read and lease coverage counts in coalesced runs. Owned
versions are positional, `{:write ticket :offset k}`, like imported content.
This implementation scales with fragmentation and live uses, independent
of byte capacity. Measure contention
and fragmentation before selecting production data structures.

[The differential suite](../../modules/raster-core/test/raster/runtime/owner_test.clj) compares admission, byte stamps,
generation, serial, open state and active use counts on two allocations for
12 seeded traces of 500 actions each. Operations carry up to two reads and
two writes, copies name any read by position, and `:reads-done` retires
several reads. Reads and copies name whole leases,
contained subspans and spans leaving the lease. Some copy destinations have
the wrong width. Targeted cases cover a partial copy that must not seal
with stale durable bytes, malformed reads, writes, spans, handles and
descriptors, overflowing copy widths, a wrapped read passed to `persist!`,
falsy sealed identities, lazy sequences as handles in a hashed lease table,
spans mutated through their backing array after admission, and read, write
and placement collections that change between traversals or during a
retried transaction, including inputs that change the owner on first
traversal to force a retry. Every input is parsed once before the
transaction; see the input contract in [spec §13](spec_03.md). A recovery case checks that bytes written after their last persist, by a
completed, failed or outstanding write, become unknown. It exercises writes near Long/MAX_VALUE,
races reversed multi-buffer reservations, duplicate publication and concurrent
release against reserve. It injects preparation, submission and wait failures
as well as a drained failure. The schedule affects assertion counts. The
concurrency test is bounded evidence, not a proof of linearizability.

```sh
clojure -J-Xmx1g -Sdeps '{:paths ["verified" "modules/raster-core/src" "modules/raster-core/test"]}' -M -m raster.runtime.owner-test
```

The CUDA probe uses this owner to authorize transfers and launches. Each
distinct root buffer has a separate identifier and a lifetime pin until
the recording and prepared bindings are destroyed. A rejected residual
overwrite cannot reach preparation. The low-level transport continues to
own native allocation and destruction. A production binder must canonicalize
aliased views and pin their allocation generations before exposing bindings.
The experiment trusts a fixed driver, synchronous transfer completion,
whole contiguous outputs and caller-provided access declarations. Its
signal operation is private to the trusted execution protocol. It does
not establish recovery of native resources after an unknown driver error.
Require a cleanup owner, generation-bound plan validation, injected failures
during native acquisition and teardown, and measured steady-state costs
before switching any public path.

## Delayed ordered gradients on OpenCL

The [device experiment](joint_resident.clj) accepts an ordered program,
schedule options, a batch of input planes and one packed array per seed
invocation. Run `design/v0.3/check-joint test` to exercise it. The
[checked frontend](checked-array.md) supplies an ordinary composed loss
in the device suite. The OpenCL runtime still comes from the inherited tree.

The [reverse pass](../../modules/raster-compiler/src/raster/compiler/passes/reverse.clj)
offers retention first. On a capacity refusal the [planner](joint_ordered.clj)
can request replay. It follows the backward program's operand dependencies
through the pure forward equations to the original inputs. Each backward
invocation reruns that slice. A separate checkpoint pass can segment private
scan histories within the invocation. Singleton scans with no visible row
results can omit their row storage. Partially visible tuples keep the row
relationships used for shifted views.

The planner accounts for two per-lane budgets independently.

* `:resident-budget-bytes` counts whole packed device buffers held across
  the split. `:leased-bytes` reports the subset protected from writes.
  Neither counts the peak allocation during forward or backward execution.
* `:array-budget-bytes` bounds explicit private FP64 arrays within each
  kernel. Registers, spills and driver allocations need separate measurement.

The executor scales the reported boundary sizes by batch length. After
downloading just the public result planes, it exchanges each published
buffer lease for disjoint subranges in one owner transition. This requires
the original live lease. A stale handle cannot acquire a later version.
Roots with no live planes are freed before allocating seeds and gradients.
Private saves stay on the device. Device calls are synchronous and the
executor owns all buffers. A submission error requires a successful queue
drain before invalidating writes and freeing storage. If draining itself
fails, affected buffers stay quarantined. The experiment has no persistent
recovery service for such a device failure.

The 65-element FP64 product scan test uses two lanes, two seeds and a zero
factor in one lane. Full retention keeps 1,056 bytes per lane across the
split. Replay keeps 528 bytes, the original input and initial carry.
With a 256-byte private budget the backward kernel uses 128 bytes of
checkpoint arrays. Both gradients agree bitwise with the ordered reference.
These are layout counts for this test. Replay has an extra computation cost,
especially when applying many seeds. No speed advantage is assumed.

The next production checks are caller-owned aliases, external mutation,
asynchronous event retirement, and recovery after a failed drain. The
owner tests inject pending and uncertain states. Device tests use blocking
calls and inject failure paths separately.
