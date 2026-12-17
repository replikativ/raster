# Off-heap, mapped and persistent memory · D contract

Extends the [resident contract](resident-model.md) and the
[execution contract](execution.md) to host memory that Raster does not
allocate. Mapped files, pinned staging, simulator outputs, checkpoints and
KV-cache snapshots all fall under one owner together with device memory.
KV caching is the stress test because it combines large volumes, sharing
across forks, frequent partial restores and a latency budget. The same
contract must serve intermediate results of scientific simulators and
read-only training data. This is a specification and differential oracle.
No runtime path uses it yet.

## Workloads

| Workload | Requirement |
|---|---|
| KV snapshots | Restore any prefix into device pages and export new pages. Share pages between forks. Answer whether content is already resident. Make a snapshot durable before advertising it. |
| Simulator intermediates | Stream arrays larger than device memory through bounded windows. Write durable checkpoints and restart from them. Let later analysis read outputs without copying. |
| Weights and data | Map read-only files once. Register them for DMA once. Read them from many recordings. |

## Roots and origins

Every root has an identity, a generation, a capacity, a memory space and an
origin. The owner does not distinguish spaces when checking conflicts.
Spaces determine which transfer realizations a provider may choose.

| Space | Examples |
|---|---|
| Device | Allocations on one device |
| Host pinned | Owned staging rings, registered ranges |
| Host pageable | JVM-external buffers, ordinary allocations |
| Mapped file | Read-only or read-write mappings |

The origin says what the owner may assume about the contents.

| Origin | Initial contents | Writes | Survives restart |
|---|---|---|---|
| Owned | Uninitialized | Through reservations | No |
| Sealed | Initialized, content identity given at attach | Refused for the root's lifetime | Yes |
| Persistent | Previous visible bytes, uninitialized when new | Through reservations | Durable bytes only |

A sealed root is the only way to import data the owner did not write. The
importer must guarantee that the bytes cannot change while the root is open,
for example with a write-once, content-addressed file, a read-only mapping
and a memfd seal or file lease against truncation. Memory that another
party may modify concurrently is not admissible as a root. It must be
ingested by a synchronous copy into an owned or persistent root, whose
completion is the instant the version is taken.

Closing a mapped root unmaps it. Close requires every use to be retired,
including address-only pins. A closed owned root returns through reopen with
a new generation and uninitialized bytes. Persistent and sealed roots return
through attach with the same origin and, for sealed roots, the same content
identity. A persistent root keeps its visible bytes across close, as an
unmapped file keeps its page cache.

## Version identity

A byte's version is either the ticket of the write that produced it or a
position in imported content, `[:content cid offset]`.

* A computation, including a dtype conversion, stamps its own ticket.
* A copy propagates the versions it read, position by position. Copying
  bytes 2 to 6 of sealed content `c` into device memory leaves the
  destination holding `c` at offsets 2 to 6.
* A drained failure leaves the destination uninitialized.

Content versions are independent of generation. After unmapping and
re-attaching the same content, old handles are stale but new leases see
equal versions. Residency questions ("is this prefix already on the
device?") and deduplication therefore compare versions, not addresses.
Only the identity of the bytes propagates. A copy never asserts anything
about layout. Matching dtype, byte order and layout remain obligations of
the plan.

## Transfers

A transfer is an ordinary command. It reads one leased range and writes a
destination range of equal width. It is a copy write in the reservation
`[id span k]`, where `k` names the source read. It is checked like any
other command, including generations, conflicts and initialization.

A transfer has up to three completion facts. Each needs its own evidence.

| Fact | Permits | Evidence |
|---|---|---|
| Reads done | Overwriting, unmapping or recycling the source | Staging copy returned, message sent, DMA source consumed |
| Complete | Reading and publishing the destination | Event or queue completion |
| Durable | Advertising or sealing persisted bytes | msync, fsync or force on the range |

`:reads-done` retires a submitted operation's reads while its writes stay
reserved. A later failure invalidates only the destination. A timeout
establishes none of these facts. For transfers inside one in-order queue
the first two usually coincide. They differ for provider-internal staging,
network sends and asynchronous file I/O.

### Realizations

The logical transfer stays fixed. The provider chooses a realization the
roots' spaces permit, and measurements may guide the choice.

| Realization | Conditions | Notes |
|---|---|---|
| Direct DMA | Source registered or pinned | No host copy. Registration is an address-only pin covering every submission. |
| Pageable copy | Any host source | The driver stages internally. Completion only. |
| Explicit staging | An owned pinned ring in the plan | Two commands, host to ring and ring to device. Ring slots are ordinary versioned ranges. In-flight bytes are bounded by the ring. |
| Internal staging | The provider owns its staging completely | Reports reads-done when the source has been copied |

Prefer explicit staging when staging memory is scarce or shared, so the
planner can bound and reuse it. Registering a mapped range pins its pages.
Register once per opened root against a page-locked budget, never per
transfer.

## Persistence

Persistent roots track visible and durable versions per byte. A persist
operation reads a leased range. Its completion makes those visible bytes
durable. Sealing requires an open persistent root without outstanding
handles or operations, fully initialized and fully durable. It replaces
every version with the supplied content identity, normally a hash computed
by the application. A restart keeps only durable bytes of persistent
roots and the content of sealed roots. Every address, handle and operation
is gone.

Only sealed content may be advertised to other processes, stores or
workers. A durable but unsealed checkpoint can be restarted from locally,
but its identity is still a ticket.

## Large arrays and streaming

Arrays larger than device memory move through windows. A window is a
transfer of a subrange into a slot of a bounded owned region. The
[region oracle](resource-semantics.md) already provides split, join and
move of destination rights over one arena. The planner owes a bound on
in-flight bytes, which plays the role of credits in the
[cluster contract](cluster.md). Window order, prefetch depth and the
realization of each transfer are scheduling choices among legal plans.

## Format guidance

The existing snapshot format need not be kept. A format suited to this
contract has the following properties.

* Each slab starts at a page-aligned offset, so a range can be registered
  or mapped without copying.
* The manifest declares dtype, byte order and layout per slab, and is
  checked against the plan before any transfer.
* Files are written once, persisted, then sealed under a content identity.
  Chunk identities at the granularity of device pages let forks share
  stored prefixes and let restore address pages directly.
* Shared prefixes are stored once and referenced by identity, mirroring
  the copy-on-write page table on the device.

The manifest can remain a small Boring document. The point is the slab
layout and the identities, not the encoding of the manifest.

## Reference model and evidence

[b0/resident.clj](../../verified/b0/resident.clj) implements `attach`,
copy writes, `:reads-done`, `persist`, `seal` and `recover` as pure
transitions. [resident_check.clj](../../verified/b0/resident_check.clj)
adds a sealed import with unmapping and re-attach, copies versus kernels,
two-phase transfer, durability with restart, and every interleaving of a
source release with four transfer event chains (17 histories). The source
is reusable exactly when its lease is released and its read is over. The
destination is free exactly after terminal evidence.

[d2/owner.clj](d2/owner.clj) stores positional content versions as runs
with an offset. It rebases a run when splitting it and coalesces a run that
continues its predecessor. [The differential suite](d2/owner_test.clj)
compares per-byte versions, durable versions, origin, generations and uses
against the oracle. It runs 24 seeded traces of 600 actions over owned,
persistent and sealed roots with copies, early retirement, persistence,
sealing and restarts. A scripted checkpoint case covers sealing, restart,
re-import and restore, because random traces rarely reach a seal. Three
deliberate defects were each detected: a copied offset off by one,
early retirement dropping writes and missing coalescing of continuing runs.

```sh
clojure -Sdeps '{:paths ["verified"]}' -M -m b0.resident-check
clojure -J-Xmx1g -Sdeps '{:paths ["verified" "design/v0.3"]}' -M -m d2.owner-test
```

## Not yet established

* No provider realizes copies, registration or persistence yet. The next
  gate is restoring sealed pages into the paged pool through each
  realization, with versions checked against the snapshot identities and
  throughput compared with the inherited transfer path.
* Address-only pins model registration, but the page-locked budget is not
  modelled.
* The model trusts the importer's immutability claim. Detecting external
  modification or truncation is outside the owner.
* Recovery models one process. Multi-process ownership of a shared file
  needs a separate protocol.
* Ansatz lemmas cover the earlier resident transitions only.
