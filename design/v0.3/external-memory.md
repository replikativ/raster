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

A byte's version is either a position in the write that produced it,
`[:write ticket offset]`, or a position in imported content,
`[:content cid offset]`. Versions are positional, so equal versions imply
equal bytes even after a copy moves part of a write.

* A computation, including a dtype conversion, stamps its own ticket and
  each byte's offset within the written range.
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
by the application. A restart keeps the content of sealed roots and, of a
persistent root, each byte that nothing wrote after it became durable.
Writeback may already have stored a later or partial write, so a byte
written after its last persist, or under a write outstanding at the crash,
becomes unknown in both the visible and durable views. It cannot be read or
sealed until rewritten. Every address, handle and operation is gone.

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

### Route leases

A route pins its rows in every K and V root with leases, so no write can
change them while it exists. The partition of those rows into leases is
canonical. `paged-access/runs` splits a route's used rows into maximal runs
of physically contiguous pages in logical order, and the pool holds exactly
one lease per run and root, as `{[root span] lease}`. The access
derivation computes a submission's reads with the same function from the
rows before the submission. D2 admits any subspan of a held lease as a
read. Because the pool's partition is canonical, every derived read here
is exactly one route lease, so it is found by lookup without cutting or
joining. Appended rows are written as maximal spans per lane.

Every change of a route's pages or length goes through one step, `settle`:

* the leases handed in (the route's old leases, a submission's published
  writes, a copy-on-write's copies or a restore's transfers) must cover
  every new run, together with spans whose content the caller has
  established otherwise, such as resident chunks a restore shares;
* the missing runs are retained in one transaction while everything handed
  in is still held, so they pin the same versions;
* everything not kept is released in one transaction.

Bytes stay pinned throughout, since a retain happens before any release.
Restore, append and copy-on-write use this step. Fork duplicates each
lease with `fork!` and drop releases them all, since neither changes the
partition. A route of
63 contiguous pages over 16 roots holds 16 leases instead of 1,008, and a
decode step over it admits 16 reads.

Page choice therefore decides the lease count, and the pool chooses pages
to keep runs few (`paged-pool/choose`, a pure function of the free set and
the routes):

* every request first continues the route's last run;
* a restore takes the smallest free run that holds the rest whole, or the
  largest run and repeats;
* an append starts the largest free run, or that run's middle when another
  route's last page could grow into its start, so routes growing together
  do not interleave;
* a copy-on-write continues the run before the copied tail page.

[page_choice_cases.clj](page_choice_cases.clj) checks that choices are free
and distinct and that requests continue their run. It also checks the rules
above. It simulates decode lanes appending one page each per round to a
64-page pool. With three, four or eight lanes, filling 70%, 94% and 88% of
the pool, every route stays one run. Taking the first free page instead
gives every page its own run in the same cases. At 98% occupancy three
lanes hold at most three runs each.
Removing the middle rule or continuation fails these checks.

```sh
clojure -Srepro -Sdeps '{:paths ["src" "modules/raster-core/src" "modules/raster-compiler/src" "design/v0.3"]}' \
  -M design/v0.3/page_choice_cases.clj
```

### Content-addressed store

[kv_snapshot.clj](kv_snapshot.clj) stores routes as chunks, packs and route
manifests. Every identity is a BLAKE3 hash, computed by the C library,
which selects SSE4.1, AVX2 or AVX-512 at run time. Build the library from
the [BLAKE3 repository](https://github.com/BLAKE3-team/BLAKE3) and point
`RASTER_BLAKE3` at it, or put it on the loader path:

```sh
cd BLAKE3/c && gcc -O3 -shared -fPIC -o libblake3.so blake3.c blake3_dispatch.c \
  blake3_portable.c blake3_sse2_x86-64_unix.S blake3_sse41_x86-64_unix.S \
  blake3_avx2_x86-64_unix.S blake3_avx512_x86-64_unix.S
```

* **Chunk.** The rows of one logical page across every root. Its identity
  is the hash of a geometry tag (hash, dtype, byte order, d, root count,
  rows) followed by those rows, root by root. Chunks hash independently.
* **Pack.** A write-once file of chunks. A header region of whole 4096-byte
  pages holds the magic `RSTRKP04`, the manifest length as a little-endian
  int32 and a Boring manifest listing each chunk's identity and rows. One
  slab per root follows, starting 4096-aligned, with the pack's chunks for
  that root back to back as `[row][d]` float32. Slabs are zero-padded. The
  pack's identity is the hash of its header region. The header commits to
  every chunk identity and padding must be zero, so the identity fixes
  every byte. The file is named by it.
* **Route.** A small Boring file with token ids, the start position and,
  for every logical page, its chunk identity, pack and index. It is named
  by the hash of its bytes.

A fork's route refers to its parent's chunks, so a shared prefix is stored
once. The store's index from chunk to pack location is rebuilt from pack
headers when the directory is opened.

Export takes the pool's page size as the chunk size. A page whose chunk the
pool knows (see residency below) and the store holds is referenced without
being downloaded or hashed. Only the remaining chunks go into a new pack,
written through a persistent D2 root in one pass:

1. A download realization delivers the pack's data in file order, one
   piece at a time, each as a published lease of host staging. The pieces
   are contiguous runs of physical pages, cut to the staging size.
2. Each piece is written with `pwrite`, and in parallel its rows are fed
   into the hashers of the chunks it covers. Both read under the piece's
   lease. The write is a copy into the pack root, so the pack carries the
   pool's versions, and the lease is released after both finish.
3. Each write starts the piece's writeback with `sync_file_range`. This is
   only a scheduling hint, so the final `fsync` waits for the tail alone.
4. Padding, then the header with the final identities, as host writes.
5. Persist with `fsync` over the whole root. Then hash the header, seal,
   close, make the file read-only, rename atomically and sync the
   directory.

There are two download realizations. **Inherited** downloads through
`gpu/core` into one native staging buffer, an owned D2 root, and runs on
both providers. **Ring** issues asynchronous device-to-host copies into the
pinned ring of the staged restore. Each piece is consumed when its slot's
event has completed, oldest first. A slot is reused only after its
consumer released the lease, which D2 enforces.

Writing the device's bytes straight into the pack is not possible on this
machine. Linux 6.5 and later refuse long-term pins of writable,
file-backed shared mappings, and `cuMemHostRegister` of the pack mapping
fails with `CUDA_ERROR_INVALID_VALUE`. Writing through a fresh shared
mapping is also slow: faulting in 63 MiB costs about 16 ms before any
copy. So export writes from pinned staging with `pwrite`.

The route file follows the same write, force and rename discipline.
Exporting an unchanged route again writes nothing and returns the same
identity.

Opening a pack maps it, checks the magic, the manifest against the pool
geometry and the header hash against the name, and attaches a sealed root
`[:pack cid]`. `verify!` hashes chosen chunks on the store's threads and
checks the padding.

### Residency

The pool keeps a hint for each page: its first `rows` rows hold chunk
`cid`, together with the D2 versions of those rows when the hint was
recorded. A hint is honoured only while the versions are unchanged. Every
write gets a fresh ticket, including the poison of a freed page, and
content versions name immutable bytes. So an honoured hint cannot name
stale bytes, however the hints are maintained. Export and restore record
hints, and freeing a page discards them.

When chunk and page sizes agree, restore shares every chunk still resident
in a routed page, as a fork shares pages. Appending into a shared partial
page goes through the existing copy-on-write. Other chunks are transferred
into fresh pages. Chunk and page sizes may differ, and transfers are cut at
page boundaries.

### Restore realizations

[host_transfer.clj](host_transfer.clj) restores a route. It shares the
resident chunks and plans transfers for the rest into fresh pool pages:
one transfer per contiguous run of the same pack and root, or one per
piece, and cut at page boundaries. A realization runs the plan. Every
transfer must lie within the route's rows. The published transfer leases
and the shared pages' rows then settle into the route's runs. On failure
every lease is released and fresh pages are poisoned before they return. A
page whose poison is refused is withheld.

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
copy-on-write. Export is checked by counting downloads:

* both fresh routes store every chunk, with one download per run and root;
* the fork stores only its tail, one download per root, and refers to the
  prefix without reading it;
* exporting a route again writes nothing and returns the same identity;
* the store holds exactly three packs.

On CUDA the routes are exported again into a second store through the
ring. Its slots are one and a half pages, so pieces cut chunks and each
chunk's hash is fed in several steps. The routes and packs must get the same
identities as through the inherited path. A one-gigabyte device copy is
queued ahead of each of these exports to keep the stream busy. A consumer
that does not wait for its slot's event then reads stale bytes and names
the wrong content.

Each realization then restores the routes in a fresh session, in reverse
order and into different physical pages. The last route shares its two
resident prefix pages with the fork's restore, and seven distinct pages
hold the three routes. Each restore is checked three ways.

* For every restored row, the D2 version is `[:content pack offset]` at
  that row's slab offset, or the page's own write where it was copied.
* Every pool byte matches the routes bit for bit, and unrouted bytes stay
  NaN.
* One more decode step on all three lanes matches the FP64 reference.

Two more sessions use the same store with other page sizes. One uses
8-row pages, which join the pieces of two chunks per page. The other uses
2-row pages handed out in interleaved order, which cuts each chunk across
scattered pages.

The cases also cover the following refusals and recoveries:

* a flipped chunk byte, refused by that chunk's identity while the other
  chunks still verify;
* a flipped header byte, refused at open;
* nonzero padding;
* manifests and routes for another geometry;
* writes to a sealed root;
* a residency hint after its page is poisoned, and after the page is freed
  and rewritten by another route;
* a restore into a page with a conflicting reservation, which rolls back
  and withholds that page;
* an unregistered source for direct restore;
* a ring slot rewrite while its device copy is outstanding;
* unregistration while a DMA read is outstanding;
* close while pinned.

OpenCL realizes the inherited path only and runs 772 assertions. CUDA runs
both export realizations and all four restore realizations, with direct
both coalesced and per page, in 1,957 assertions. After every step and
restore, each route must hold exactly its canonical run leases, all live in
D2. These deliberate defects
were each detected:

* a device offset one row off;
* ring slot reuse without waiting for its event, which D2 refuses;
* export reading the wrong root;
* a wrong page mapping for ring chunks, refused by per-page narrowing
  before route leases became runs (not rerun since);
* residency trusted without comparing versions, which the reallocation
  case catches;
* a transfer cut that ignores page boundaries, which the span check
  refuses in the scattered 2-row session;
* a restore that skips its last transfer, which settling refuses for
  incomplete coverage;
* settling without retaining missing runs, and reads derived row by row
  instead of as runs, both refused for a missing read lease;
* a piece hashed from the wrong offset within staging;
* a ring export consuming a slot before its event, which the busy stream
  exposes.

One mutant is equivalent. Export joins consecutive chunks into one copy
only when the earlier page is full. Every page of a route except the last
is full, so removing that test changes nothing observable. It stays as a
statement of the assumption.

```sh
design/v0.3/check-snapshot opencl
design/v0.3/check-snapshot cuda
KVSNAP_DIR=$HOME/.cache/raster-kvsnap design/v0.3/check-snapshot cuda --probe
```

### Throughput

The [probe](snapshot_probe.clj) exports one 1008-token route of 8 layers
at d = 1024 with 16-token pages: 63 chunks in one 63 MiB pack. It then
restores the route, reporting the median of five runs per realization. A
cold run evicts the pack with `posix_fadvise` first. `/tmp` is tmpfs on this
machine, where `force` and eviction mean nothing, so the probe writes to
`KVSNAP_DIR` on ext4. The machine has 12 hardware threads and was shared
with other work, so the figures vary by roughly 20% between runs.

The measured ceilings on this machine are:

* 10.7 GB/s from pinned memory over PCIe Gen3, and 6.9 GB/s pageable;
* 7.2 GB/s for a single-threaded host copy;
* about 4 GB/s of BLAKE3 per core with AVX2, against 430 MB/s of SHA-256,
  since this i7-8700K has no SHA extensions;
* about 24 ms to write and flush 64 MiB to the NVMe disk with writeback
  started early, and 39 ms when the flush starts at the end.

| Store operation | 1 hash thread | 8 hash threads |
|---|---:|---:|
| Export, fresh, ring download | 45 ms | 45 ms |
| Export, fresh, inherited download | 96 ms | 106 ms |
| Open and verify every chunk, warm | 27 ms | 9 ms |
| Open and verify every chunk, cold | | 33 ms |
| Export of a fork, all 63 chunks reused | | 4 ms |

With SHA-256 and writes through the mapping, export took 154 ms with
eight threads and verification 32 ms. The remaining ring export splits as
follows:

* `pwrite` with writeback: 18 ms, close to the disk;
* `fsync`: under 1 ms, since writeback is then nearly done;
* hashing: hidden behind the writes;
* waits for the ring's device copies: 4 ms;
* recording residency for 63 pages: 4 ms;
* D2 bookkeeping and sealing: about 7 ms.

The inherited download allocates pinned memory and synchronizes on every
call, as the inherited restore does. A fork's export downloads and hashes
nothing: it writes only the route file. A restore in which every chunk is
resident shares 63 pages with no transfers. Restoring and dropping it
takes 3.6 ms, and the route holds 16 leases, one per root. With a lease per
page and root, it took 15 ms.

Restore with 16 coalesced transfers:

| Realization | Warm restore | Cold restore | Registration, warm / cold |
|---|---:|---:|---:|
| Inherited | 65 ms, 1.0 GB/s | 99 ms | |
| Pageable | 11.4 ms, 5.8 GB/s | 67 ms | |
| Staged, 4 × 2 MiB ring | 22 ms, 3.0 GB/s | 58 ms | |
| Direct, private mapping | 8.4 ms, 7.9 GB/s | 8.0 ms | 29 / 59 ms |

With 1008 per-page transfers, inherited takes 1,332 ms, pageable 77 ms,
staged 160 ms and direct 70 ms. The pageable and direct rows come from the
latest run, with run leases and a load average of 5. The inherited and
staged rows come from an earlier, quieter run.

* **Inherited.** The per-call pinned allocation dominates, at 1.2 ms per
  transfer.
* **One-shot restore.** Pageable is fastest on this machine. Direct
  registration copies more than direct DMA saves.
* **Repeated restore.** Direct wins when the same pack is restored again
  while registered. Of its 8.4 ms, the DMA takes about 6 ms, near the link
  ceiling. Settling the transfer leases into the route's 16 run leases
  takes 0.3 ms, where narrowing to per-page leases took about 5 ms.
* **Staged.** The single-threaded host copy and the bookkeeping run
  serially, so the ring does not beat the driver's internal staging here.
  Its value is an explicit, plannable bound on pinned memory.
* **Cold reads.** Reading from disk adds about 35 ms for 63 MiB.

The first probe exposed a scaling defect in D2 admission, which scanned
every use of a root. A streamed restore keeps each copy's read on the
snapshot root until its event, so admission was quadratic. Page-granular
direct restore spent about 80% of its 147 ms in `acquire`. Uses are now
indexed. Write spans are pairwise disjoint and sit in a sorted map. Read and
lease spans are coverage counts in coalesced runs, like versions. The
differential suite checks after every step that the indices equal those
derived from the uses, and two index mutations were detected. The same
restore now takes 69 ms.

Settling and dropping a route take several leases at once. `retain-all!`
admits a set of leases in one transition, all or none, and
`release-all!` releases a set, refusing stale or duplicate leases. Dropping
the probe route, then with a lease per page and root, fell from about 13 ms
to 4 ms. A scripted case checks that
a batch equals its sequential retains and that one conflicting, stale or
duplicate lease leaves the owner unchanged.

## Reference model and evidence

[b0/resident.clj](../../verified/b0/resident.clj) implements `attach`,
copy writes, `:reads-done`, `persist`, `seal` and `recover` as pure
transitions. [resident_check.clj](../../verified/b0/resident_check.clj)
adds a sealed import with unmapping and re-attach, copies versus kernels,
two-phase transfer, durability with restart, and every interleaving of a
source release with four transfer event chains (17 histories). The source
is reusable exactly when its lease is released and its read is over. The
destination is free exactly after terminal evidence.

[The owner](../../modules/raster-core/src/raster/runtime/owner.clj) stores positional content versions as runs
with an offset. It rebases a run when splitting it and coalesces a run that
continues its predecessor. [The differential suite](../../modules/raster-core/test/raster/runtime/owner_test.clj)
compares per-byte versions, durable versions, origin, generations and uses
against the oracle, and checks the admission indices against the uses. It runs 24 seeded traces of 600 actions over owned,
persistent and sealed roots with copies, early retirement, persistence,
sealing and restarts. A scripted checkpoint case covers sealing, restart,
re-import and restore, because random traces rarely reach a seal. Three
deliberate defects were each detected: a copied offset off by one,
early retirement dropping writes and missing coalescing of continuing runs.

```sh
clojure -Sdeps '{:paths ["verified"]}' -M -m b0.resident-check
clojure -J-Xmx1g -Sdeps '{:paths ["verified" "modules/raster-core/src" "modules/raster-core/test"]}' -M -m raster.runtime.owner-test
```

## Not yet established

* OpenCL realizes only the inherited paths, for export and restore.
* Export is durable before it returns. A recomputable cache could skip the
  `fsync` and instead verify packs found after a crash, which content
  identities allow. O_DIRECT writes are untried: they need 4096-aligned
  pieces and leave the page cache cold for the next restore.
* Page choice keeps runs few but does not move pages. A pool that is
  nearly full or fragmented by drops leaves routes over many runs, and
  compaction would need copies under D2.
* Freed pages lose their residency at once. Keeping clean freed pages as a
  cache would let a restore after an eviction share them.
* Export recognizes only chunks the pool recorded as resident. A page
  written by decode is hashed and stored even if an identical chunk exists
  in the store, since checking would require the hash anyway. The new pack
  then holds a duplicate that the store index ignores.
* Packs are never deleted. Garbage collection needs a reachability root
  set of routes and a protocol against deleting a pack that is open.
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
