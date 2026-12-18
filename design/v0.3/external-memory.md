# Off-heap, mapped and persistent memory · D contract

Extends the [resident contract](resident-model.md) and the
[execution contract](execution.md) to host memory that Raster does not
allocate. Mapped files, pinned staging, simulator outputs, checkpoints and
KV-cache snapshots all fall under one owner together with device memory.
KV caching is the stress test because it combines large volumes, sharing
across forks, frequent partial restores and a latency budget. The same
contract must serve intermediate results of scientific simulators and
read-only training data. This is a specification and differential oracle.
Design-tree experiments realize it on CUDA and OpenCL for KV snapshots
(see [Provider realizations](#provider-realizations)). No path under the
root `src/` uses it.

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

## Provider realizations

### Snapshot format

[kv_snapshot.clj](kv_snapshot.clj) implements the format guidance. A header
region of whole 4096-byte pages holds the magic `RSTRKV02`, the manifest
length as a little-endian int32 and a Boring manifest. The manifest records
the format version, dtype, byte order, layout, d, token ids, start position,
header size and each slab's root, offset and length. One slab per root
follows, token-major `[token][d]`, starting at a 4096-aligned offset and
zero-padded to the next one. The file length is a multiple of 4096. The
identity is the SHA-256 of the whole file, which is also its name.
Token-major slabs do not depend on the exporter's page size or placement,
and the cases restore into a pool with a different page size.

Export attaches a persistent root and writes the header and padding as one
host write. It copies each contiguous run of physical pages, so the file
carries the pool's versions until sealing. It then persists the whole root
with `force` and hashes it under the same lease. Finally it seals with the
hash, closes, makes the file read-only, renames it atomically and syncs the
directory. Exporting the same route twice yields the same identity and no
new file.

Import maps the file and checks the magic and the manifest against the
pool geometry before any transfer. It optionally verifies the hash, then
attaches a sealed root `[:snapshot cid]`.

### Restore realizations

[host_transfer.clj](host_transfer.clj) restores a snapshot into fresh pool
pages. It plans one transfer per contiguous run of physical pages, or one
per page, and runs a realization. Each published lease is narrowed to one
lease per page, as appended rows hold, before the route is installed. On
failure every lease is released and the pages are poisoned before they
return. A page whose poison is refused is withheld.

| Realization | Completion facts | Notes |
|---|---|---|
| Inherited | Complete at return | gpu/core range upload. Pinned staging allocated and the stream synchronized per call. Both providers. |
| Pageable | Reads done at return, complete at an event | `cuMemcpyHtoDAsync` from the mapping. The driver copies pageable sources into its staging before returning. |
| Staged | Host copy complete at return; device copy complete at the slot's event | The ring is an owned root. Rewriting a slot before its event is refused by D2. |
| Direct | Complete at an event; reads end only then | Registration is a pin lease held until unregistration. Unregistration is refused while an operation reads the root, and close is refused while pinned. |

Registration on this RTX 3080 Ti (driver 620.73) does not support read-only
registration. The device attribute
`CU_DEVICE_ATTRIBUTE_READ_ONLY_HOST_REGISTER_SUPPORTED` is 0, and the flag
returns `CUDA_ERROR_NOT_SUPPORTED`. A read-only mapping without the flag
returns `CUDA_ERROR_INVALID_VALUE`, because the driver pins for write. A
shared writable mapping registers without copying, in 10 ms for 64 MiB.
However, it makes the sealed file writable through the mapping. Instead,
direct restore maps a read-only descriptor privately, copy-on-write, through
libc, because Java maps privately only through a writable channel. The
driver's write pin copies every page at registration, which took 22 ms warm
and 47 ms cold for 64 MiB. The file cannot change through this mapping, and
the pinned pages are private. Hashing after registration therefore verifies
exactly the bytes the device will read. This is the only realization here
that does not trust the file to stay unchanged between verification and
transfer. Where read-only registration exists, the read-only mapping is
registered directly.

### Differential gate

[snapshot_cases.clj](snapshot_cases.clj) builds three routes in one session.
They have interleaved pages, a fork sharing a partial page and a
copy-on-write. It exports all three, then restores them in fresh sessions,
one per realization, in a different order and into different physical
pages. Each restore is checked three ways.

* For the first and last byte of every restored page, the D2 version is
  `[:content cid offset]` at the slab offset, and each page is one run.
* Every pool byte matches the routes bit for bit, and unrouted bytes stay
  NaN.
* One more decode step on all three lanes matches the FP64 reference.

The cases also cover the following refusals and recoveries:

* re-export to the same identity;
* a tampered copy refused under its name;
* a manifest for another geometry;
* writes to a sealed root;
* a restore into a page with a conflicting reservation, which rolls back
  and withholds that page;
* an unregistered source for direct restore;
* a ring slot rewrite while its device copy is outstanding;
* unregistration while a DMA read is outstanding;
* close while pinned;
* a restore into a pool with page size 8.

OpenCL realizes the inherited path only and runs 280 assertions. CUDA runs
all four realizations, with direct both coalesced and per page, in 810
assertions. Four deliberate defects were each detected:

* a device offset one row off (42 failures);
* ring slot reuse without waiting for its event (D2 refuses the reuse);
* export reading the wrong root (58 failures);
* a wrong page mapping for ring chunks (narrowing refused).

```sh
design/v0.3/check-snapshot opencl
design/v0.3/check-snapshot cuda
KVSNAP_DIR=$HOME/.cache/raster-kvsnap design/v0.3/check-snapshot cuda --probe
```

### Throughput

The [probe](snapshot_probe.clj) restores one 1008-token route of 8 layers
at d = 1024 with 16-token pages, a 63 MiB snapshot. It reports the median of
five runs. A cold run evicts the file with `posix_fadvise` first. `/tmp` is
tmpfs on this machine, where `force` and eviction mean nothing, so the probe
writes to `KVSNAP_DIR` on ext4.

The measured ceilings on this PCIe Gen3 link are:

* 10.7 GB/s from pinned memory;
* 6.9 GB/s pageable;
* 7.2 GB/s for a single-threaded host copy.

With 16 coalesced transfers:

| Realization | Warm restore | Cold restore | Registration, warm / cold |
|---|---:|---:|---:|
| Inherited | 80 ms, 0.83 GB/s | 112 ms | |
| Pageable | 16.9 ms, 3.9 GB/s | 49 ms | |
| Staged, 4 × 2 MiB ring | 27 ms, 2.5 GB/s | 56 ms | |
| Direct, private mapping | 12.4 ms, 5.3 GB/s | 12.1 ms | 23 / 47 ms |

With 1008 per-page transfers, inherited takes 1,265 ms, pageable 85 ms,
staged 171 ms and direct 70 ms.

* **Inherited.** The per-call pinned allocation dominates, at 1.25 ms per
  transfer.
* **One-shot restore.** Pageable is fastest on this machine. Direct
  registration copies more than direct DMA saves.
* **Repeated restore.** Direct wins when the same snapshot is restored
  again while registered, as for a shared prefix. Of its 12 ms, the DMA
  takes 6 ms at the link ceiling and narrowing to per-page leases about
  5 ms.
* **Staged.** The single-threaded host copy (about 9 ms) and the
  bookkeeping run serially, so the ring does not beat the driver's internal
  staging here. Its value is an explicit, plannable bound on pinned memory.
* **Cold reads.** Reading from disk adds about 33 ms for 63 MiB.
* **Export and verification.** Both are dominated by SHA-256 at 430 MB/s,
  because this CPU has no SHA extensions. Opening with verification takes
  143 ms, and export takes 335 ms.

The first probe exposed a scaling defect in D2 admission, which scanned
every use of a root. A streamed restore keeps each copy's read on the
snapshot root until its event, so admission was quadratic. Page-granular
direct restore spent about 80% of its 147 ms in `acquire`. Uses are now
indexed. Write spans are pairwise disjoint and sit in a sorted map. Read and
lease spans are coverage counts in coalesced runs, like versions. The
differential suite checks after every step that the indices equal those
derived from the uses, and two index mutations were detected. The same
restore now takes 69 ms.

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
against the oracle, and checks the admission indices against the uses. It runs 24 seeded traces of 600 actions over owned,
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

* OpenCL realizes only the inherited path.
* Snapshots do not share prefixes. Each stores its whole route, and restore
  does not reuse resident pages with the same content. Per-page chunk
  identities would provide both. A chunked hash would also spread the hash
  across cores, and the hash dominates export and verification.
* Narrowing to per-page leases costs about 5 µs per page. Run-length
  leases in the pool would remove most of it.
* Address-only pins model registration, but the page-locked budget is not
  modelled. Direct restore pins the whole file. The staging ring is
  bounded.
* Restores wait on the host before decode continues. Overlapping restore
  with compute needs asynchronous submission.
* The model trusts the importer's immutability claim. Detecting external
  modification or truncation is outside the owner.
* Recovery models one process. Multi-process ownership of a shared file
  needs a separate protocol.
* Ansatz lemmas cover the earlier resident transitions only.
