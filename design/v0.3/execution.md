# Execution contract for the v0.3 experiments

This refines §5.2 of [the extraction spec](spec_03.md) and the
[resident](resident-model.md) and [cluster](cluster.md) contracts. The
experiments stay outside the published classpath until the package gates
pass. Keep the following ownership split when extracting them.

| Owner | Input and output | Must stay outside |
|---|---|---|
| Numerical compiler | Typed equations → operations, ports, effects, numerical obligations | Drivers and live addresses |
| Portable planner | Operations and versioned uses → checked dependencies, placements, views and completion obligations | CUDA handles, JVM closures, model-specific routing |
| Runtime | Bind actual storage, recheck ranges and generations, reserve versions, submit, publish, retire | Numerical rewrites and policy inference |
| Provider | Local command sequence → device-specific executable and completion evidence | Allocation authority and logical model state |
| Application | Decode routes, training policy, cache retention, checkpoint and recovery choices | Raw device lifetime decisions |

A fixed command template is immutable data. A value ID denotes one
definition, even if successive invocations bind the same address. The
initial subset accepts total single-output operations, with all input
reads explicit, fresh outputs and no hidden effects. Preserve every
terminal operation, even when no returned value depends on it. Reject
in-place overlap until a separately checked destructive realization
exists. Check byte ranges again after placement. Completion must dominate
every terminal operation before publication. Independent commands may be
serialized. Hardware costs can choose among legal schedules only.

The same dependency relation must support an ordinary CPU walk, an
in-order queue such as OpenCL, and an instantiated CUDA graph. Lower a
local sequence only after the schedule is checked. A native recording
is a context-specific implementation choice. A bound executable may pin
addresses, never their contents. A submission reserves concrete input
versions and output ranges before any native work. Allow one outstanding
submission per recording initially. Failed or ambiguous submission
requires a confirmed drain or retained reservations. Never retry through
another route after enqueue. Wait, publication, event retirement and
allocation destruction have separate preconditions.

## Workloads that constrain the contract

* A training step consumes current weights and produces the next version.
  Two alternating bindings share a template. Temporary weights, seeds and
  gradients stay private unless requested as diagnostics.
* Prefill consumes only the missing prefix suffix. Decode may retain an
  immutable prefix and append to private pages. K and V for all layers
  must become visible before publishing the new length. Forking retains
  versions. A partial shared page requires a private copy or an independently
  addressable suffix. Failed writes cannot advance a route. The application
  owns page selection and eviction. Raster owns access checks and completion.
  A mutable page table must itself be a versioned input covering exactly
  the proven physical access set, or the executable must bind a fixed view.
* A worker projection adds explicit transfer operations. Source release
  and receiver visibility are different events. Validate epoch, endpoint,
  version, credits and progress before accepting a distributed schedule.
  This local subset does not implement transport.

The compiler split remains provisional. Move pure validation and scheduling
into the compiler module, ownership into an execution module independent
of GPU libraries, and native bindings behind provider boundaries. The small
CPU path must load without hardware discovery. Do not create another
frontend, AD-specific allocator, or decoder-specific executor.

## Executable slice

[command_plan.clj](command_plan.clj) accepts an already topologically
ordered command vector and derives producer indices and terminal commands.
It checks dataflow, extents and overlap. It does not prove that a provider
implements the specified operation, that a kernel has no undeclared effects,
or that different root names correspond to distinct allocations. The
compiler/provider and allocator owe those guarantees. The operation table
and its specialization parameters (including the learning rate) must be
part of any executable cache identity. The schedule alone is insufficient.

[training_plan.clj](training_plan.clj) describes the six-command projection
step. [training_cpu.clj](training_cpu.clj) interprets it with finite BF16
inputs and wide reference sums. [command_device.clj](command_device.clj)
checks each implementation's ordered ports and storage extent before
binding. Both GPU providers use whole, independently allocated buffers
and two fixed placements. They share one reserve, submit, wait and publish
loop. The training fixture owns the two-way weight rotation and snapshot
policy. Neither belongs in the portable planner.

[joint_contraction.clj](joint_contraction.clj) derives matrix axes, port
order and transposition for both providers from the forward or pullback
equation. [opencl_training.clj](opencl_training.clj) lowers each output
element to a scalar FP32 reduction over BF16 inputs on a little-endian
device. It caps local width at 64 and the device limit. The in-order
queue records a single completion event on the final launch. A dedicated
test exercises 31 updates with three initial uploads, two recordings and
no snapshot downloads. Each step still waits on the host. This baseline
makes no claim about tiling, peak throughput or vendor portability.

[cuda_training.clj](cuda_training.clj) selects the CUDA lowering.
The native executable serializes all commands in program order.
Its final event covers both the input gradient and the independent weight
update. Graph destruction retires submissions before the executable, graph,
prepared calls and context lease. Per-command profiling remains on ordered
submission. A native graph is optional and requires the 64-bit driver ABI.

D2 checks the concrete input leases, write spans, allocation generations
and capacities atomically with reservation. The scalar forked cache case
exercises publication and failure rules only. Dynamic page tables,
asynchronous overlap and distributed transfers remain separate integration
gates. For multiple queues, require explicit producer events and a join
over every terminal command. A last-launch event suffices only when every
other command is ordered before it.

Run from the repository root with JDK 25. The first two commands are CPU only.
The OpenCL test requires an available OpenCL device and driver.
The last two need CUDA and NVRTC with CUDA_HOME set.

```sh
clojure -Srepro -Sdeps '{:paths ["design/v0.3"]}' -M design/v0.3/command_cases.clj
clojure -J-Xmx1g -Srepro -Sdeps '{:paths ["verified" "design/v0.3"]}' -M -m d2.owner-test
design/v0.3/check-opencl-training
design/v0.3/check-cuda-training
design/v0.3/check-cuda-training --probe
```

The probe checks every final weight after 400 resident steps per run.
It prints medians for successive 100-step windows, with the order reversed
on the second pass. Submission is a host interval inside reserve-to-publish
time and can overlap kernel execution. Neither interval includes graph
construction or snapshot download. On one RTX 3080 Ti, final-window
submission in the reverse pass took 109 µs native, 275 µs batched and
209 µs ordered. Corresponding full intervals were 698, 841 and 675 µs.
Warmup materially affected results. Keep ordered submission as the default.

## Resident prefill and decode experiment

[The KV schedule](kv_plan.clj) and [device fixture](kv_device.clj) use the
same checked bindings, lease owner and queue adapters as training. Every
append produces an immutable packed FP32 KV chunk per layer. Attention
consumes the corresponding prefix chunks and the causal part of the new
chunk. Each output channel computes online softmax with a running maximum.
The resulting implementation favors inspectability over score reuse.

The experiment follows pretrained-rstr's continuation semantics. Prefill
checks the cached prefix and projects only the missing suffix through the
penultimate prompt token. Decode appends the pending final token. A fork
retains all prefix leases. New chunks are private, so even a short shared
prefix needs no copy. The caller selects a free block of the exact size.
The entire append has one completion boundary. The single caller publishes
all new KV leases and token IDs together after success. An ambiguous wait
requires a drain before the affected block can be reclaimed. Optional
diagnostic output reads follow publication. A diagnostic failure therefore
does not authorize a retry.

Run each provider separately under the same environment as training.

```sh
design/v0.3/check-kv opencl
design/v0.3/check-kv cuda
```

[The differential test](kv_cases.clj) supplies two layers of deterministic
projected Q/K/V and compares every diagnostic attention row with a full
FP64 softmax over the causal history. It exercises a prefix hit, mismatch,
diverging routes, a busy block, an injected wait failure, page reuse and
an append without download. Each route has one head per layer. The fixture
does not run model projections, feed the output of one layer into another,
or implement pretrained-rstr's allocator.

The physical realization uses one whole buffer per chunk per layer and
specializes and records each append afresh. Compilation work and argument
count grow with route length. This is a correctness reference for short
routes. For reusable recordings, separate fixed pool geometry from a
versioned route input. Derive both route bytes and the precise reservation
set from one checked mapping, keep that version immutable through completion,
and test stale mappings, partial shared pages and reallocation. A pool
pointer alone provides no evidence about the pages touched by a kernel.

## Paged access specialization

The fixed-chunk experiment above is the numerical reference. The next
slice lifts the host contract used by pretrained-rstr at 47aaa32.
[paged_access.clj](paged_access.clj) is pure apart from materializing
fresh upload arrays. It has no dependency on the decoder or a GPU library.

| Boundary | Responsibility |
|---|---|
| Application | Choose active continuations, reserve append slots, perform partial-tail copy-on-write and pin prospective routes |
| Compiler | Fix page size, batch shape, rows, page table stride and participating slab layouts. Establish the address formulas, causal masking and append-before-attention order |
| Invocation | Check the pinned batch, derive descriptor contents and byte ranges together, validate allocation generations at reservation |
| Provider | Keep the descriptor version immutable while queued work can read it. Signal completion covering all layers |
| Application | Release the prospective lease after completion and commit the batch. Abort pending reservations only when no further device work can touch them |

The current host pass accepts one row per decode lane, or one sequence
with a fixed multi-row prefill tile. Idle lanes have an empty route and
slot -1. Logical token t maps to physical token
`pages[t div page-size] * page-size + t mod page-size`. Absolute positions
include the start position, while physical offsets are relative to the
route. Slots must agree with both representations in the reservation.
Full prefix pages can be shared. A page containing an append must be
private even if another lane reads a disjoint portion. Only the allocator
can establish privacy relative to continuations outside the batch.

For each backing slab, the pass scales token intervals by that slab's
bytes per token. The old prefix is read-only. Newly appended rows are
exclusive writes throughout the invocation, including subsequent causal
reads of those rows. This requires a complete overwrite before the first
read. The pass assumes full causal history, distinct slab roots and a
provider that honors the declared intervals. It cannot authorize speculative
loads of padding or unlisted pages. A sliding window would require a
separate access proof or a conservative full-prefix reservation.

The derived arrays are slots, row offsets, positions, page table, lengths
and start positions. Materialization rechecks a candidate against the
supplied snapshot and produces new arrays. Equal metadata does not establish
a live lease. Keep the allocator lease through completion even when the
numerical mapping is unchanged. D2 checks the individual backing allocation
generations and supplied read leases. It does not establish descriptor
ownership or continuation identity.

### Differential gates

Run from the Raster root with JDK 25. Only the second command needs
a sibling pretrained-rstr checkout.

```sh
clojure -Srepro -Sdeps '{:paths ["design/v0.3"]}' -M design/v0.3/paged_access_cases.clj
design/v0.3/check-paged-parity
```

[Access checks](paged_access_cases.clj) enumerate physical bytes independently
for 237 shapes and exercise stale placements, conflicts and uncertain
completion. [Decoder parity](paged_parity.clj) invokes the actual
`prefill-range!` and `step-lanes!` paths, intercepts their prospective
lease and compares all six arrays at the upload boundary. Embedding lookup,
GPU copies, uploads, execution and downloads are simulated. This exercises
the allocator's copy decisions, commit and rollback, without testing the
copied data or decoder numerics.

The next device gate is one fixed recording with stable slab addresses.
Vary descriptor contents, preserve the exact descriptor version through
completion and reserve its backing storage alongside the derived indirect
ranges. Compare outputs against the chunk reference and verify untouched
sentinel rows. The current whole-buffer command adapter has no such indirect
access contract. Keep this extension separate from ordinary direct calls.
