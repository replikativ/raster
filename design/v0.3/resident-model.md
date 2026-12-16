# Versioned resident memory · D contract experiment

Extends [B0](numerical-model.md#4-memory-and-locality) for the
[AD workloads](ad-residency.md). This is a specification and differential
oracle outside the published classpath. No replacement executor ships here.

The [region extension](resource-semantics.md) models exclusive subranges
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
uninitialized storage. A successful complete write stamps the covered bytes
with its own ticket. Partial overwrites preserve unrelated stamps.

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

[The candidate](d2/owner.clj) stores sorted change points per allocation.
A write splits at its endpoints, replaces interior runs and coalesces equal
neighbours. Nil marks unavailable contents. Tickets are opaque objects.
An owner commits all allocation reservations, publication or retirement by
one compare-and-set. A competing transition can force recomputation of the
pure update. Driver calls run outside the retry loop. Conflict checks scan
the outstanding uses on the allocation. This implementation scales with
fragmentation and live uses, independent of byte capacity. Measure contention
and fragmentation before selecting production data structures.

[The differential suite](d2/owner_test.clj) compares admission, byte stamps,
generation, serial, open state and active use counts on two allocations for
12 seeded traces of 500 actions each. It exercises writes near Long/MAX_VALUE,
races reversed multi-buffer reservations, duplicate publication and concurrent
release against reserve. It injects preparation, submission and wait failures
as well as a drained failure. The schedule affects assertion counts. The
concurrency test is bounded evidence, not a proof of linearizability.

```sh
clojure -J-Xmx1g -Sdeps '{:paths ["verified" "design/v0.3"]}' -M -m d2.owner-test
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
