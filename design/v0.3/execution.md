# Execution contract for the v0.3 experiments

This refines §5.2 of [the extraction spec](spec_03.md) and the
[resident](resident-model.md) and [cluster](cluster.md) contracts. Host,
mapped and persistent memory follow the [external memory contract](external-memory.md). The
experiments stay outside the published classpath until the package gates
pass. Keep the following ownership split when extracting them.

| Owner | Input and output | Must stay outside |
|---|---|---|
| Numerical compiler | Typed equations → operations, ports, effects, numerical obligations | Drivers and live addresses |
| Portable planner | Operations and versioned uses → checked dependencies, placements, views and completion obligations | CUDA handles, JVM closures, model-specific routing |
| Runtime | Bind actual storage, recheck ranges and generations, reserve versions, submit, publish, retire | Numerical rewrites and policy inference |
| Provider | Local command sequence → device-specific executable and completion evidence | Allocation authority and logical model state |
| Application | Decode routes, training policy, cache retention, checkpoint budgets and recovery choices | Raw device lifetime decisions |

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

## Compiled local batches

The synchronous device runner consumes
[`passes.execution/plan`](../../modules/raster-compiler/src/raster/compiler/passes/execution.clj).
This is the first local subset of the link contract. Its source is the
checked workspace for one concrete shape of an already compiled module.
The separate design experiments below still cover broader command graphs.

```clojure
(require '[raster.gpu.device :as device]
         '[raster.compiler.passes.execution :as execution])
(let [{:keys [schedule module]} (device/lower gpu program options)
      p (execution/plan schedule module sizes (device/cut gpu))]
  (select-keys p [:target :capacities :views :commands :sinks]))
```

Here `sizes` binds every symbolic dimension of the lowered program. The
normal resident call infers it and checks actual input lengths first.
Each loaded function caches these plans by shape. A command names a launch
and its argument recipe. Scalar inputs remain symbolic. Dimensions and
geometry become literals. Each address is an allocation ID plus byte
offset. Neither native pointers nor caller leases enter the cached plan.
The module supplies code identity. Comparing two plans alone cannot
establish that they compute the same function.

* `:views` gives logical allocation IDs and half-open byte ranges.
  `:capacities` gives required bytes before pool rounding. A fresh
  workspace is private to one invocation. Each independent output
  array gets one allocation. Returning an existing input or a repeated
  result creates another lease. Only the checked `ir/place` form can
  request an update and consume a caller's lease.
* `:waits` names earlier active commands by index. A read follows
  overlapping writers. An output or update follows overlapping readers
  and writers. Forget a prior access only when a subsequent write covers
  all its bytes. This includes reuse between unrelated workspace values.
  Empty spans have no hazards. Every command reaches a terminal index in
  `:sinks`, including commands independent of the last launch.
* Rebind input roots, fresh allocations and current generation/capacity
  evidence each time. The owner checks all expected concrete read and
  write ranges in the same transaction that reserves them. Input
  allocations may coincide for reads only. The device serializes calls
  and the provider drains the entire ordered batch before publication.
  Host binding failure rejects the reservation and restores consumed
  leases. Once submission is attempted, an exception leaves the operation
  uncertain. No other implementation is tried.
* Scalar downloads after a call and explicit array fetches reserve their
  source range separately. A failed download keeps this read outstanding
  after its source lease is released. The pool cannot recycle that
  allocation and a destructive update cannot overwrite those bytes.
  Host staging allocation and upload preparation precede submission.
  The provider must drain before teardown can free allocations. The CUDA
  provider uses one stream for launches and both copy directions.

The runtime constructs plans internally. `verify!` reconstructs a
canonical plan for inspection. It assumes a trusted schedule and module.
The compiler does not verify machine code, provider ordering or physical
disjointness of allocator returns. Independent queues and page routing
remain separate gates.

## Resident ordered scopes

[`device/load-scope`](../../src/raster/gpu/device.clj) realizes the
[lexical resource plan](resource-semantics.md#composition-across-lexical-scopes)
on one open device. Its inputs are a map from keywords to concrete
immutable programs, the call tree, and the same numerical and scheduling
options as `device/lower`. For example, suppose `p` maps one array to
one array of the same type, and `x` already lives on `gpu`.

```clojure
(let [tree '{:inputs [x]
             :calls [[[a] :step [x]] [[b] :step [a]]
                     [[c] :step [b]] [[d] :step [c]]]
             :outputs [d x d]}
      run (device/load-scope gpu {:step p} tree
                             {:permissions #{} :max-extra-bytes 1048576})]
  (if (:declined run)
    run
    (let [results (run x)]
      (try
        {:extra-bytes (:extra-bytes (meta run))
         :answer (device/fetch (first results))}
        (finally (run! device/release! results))))))
```

The result is always a vector. Each occurrence of an array owns a
separate lease, even when the caller also holds the input. Scalar
results are JVM numbers. For delayed derivatives use `:programs` and
`:scope` from one alternative of `scope/pullbacks`. Retain every
exported capture needed by later backward calls.

**Compilation.** The compiler lowers each program with the device cut,
target limits and requested permissions. [`scope/prepare`](../../modules/raster-compiler/src/raster/compiler/passes/scope.clj)
derives the layout, local batches and retirement lists together. One
last-use calculation determines both interval ends and lease retirement.
A separate replay checks slot collisions. Only referenced programs are
installed. Compilation or width failure rolls back the whole group,
attempting every unload once. The callable closes over the original
batches and compiled modules. Metadata is for inspection.

**Scalar ports.** Link lexical values before selecting storage. Caller
scalars retain their by-value ABI. In a joined plan a computed scalar
consumed by another call or exported from the root gets a rank-zero
buffer. Its identity follows aliases. Unused scalar results can remain
in local workspace. [Launch parameters](../../modules/raster-compiler/src/raster/compiler/passes/launch.clj)
and workspace planning agree on which ports take addresses. Specialize
each leaf module once per distinct set of indirect inputs. Changing
only the destination of a scalar result changes the storage plan and
leaves the compiled module reusable. The same function can consume
a host argument on one call and a device result on another.

**Budget.** Round each private slot and each distinct fresh exported
buffer to the pool allocation unit, currently 256 bytes with a one-unit
minimum. Their sum is `:extra-bytes`. A smaller `:max-extra-bytes`
declines with `:live-budget` and `:required` before provider compilation.
The pool can satisfy the reservation with previously freed allocations.
Already held inputs, other users, cached free storage, executable code,
driver allocations and host state are outside this limit. The budget
alone cannot guarantee available device memory.

**Execution.** Validate all actual inputs first. Take the private slots
and fresh exported roots once per invocation under the device lock. In ordered mode each
call binds its own checked batch to these roots using the same reservation,
launch, completion and publication path as a standalone program.
A private lease ends after its last consumer drains. A root stays out
of the free pool across all local calls even while it has no lease.
After the final call, move or fork outputs before returning unused
roots. On failure, release intermediates and try to close every acquired
root. Uncertain work still holds its own reservations, preventing reuse.

**Evidence.** The [device tests](../../test/raster/gpu/device_scope_test.clj)
inspect the actual address arguments on an instrumented provider and
exercise partial allocation, compilation, unload, launch, wait and scalar
copy failures. CUDA tests cover empty arrays, duplicates, first and
second derivatives, escaping environments and fixed-point adjoints.
On an RTX 3080 Ti, both two-element adjoint examples needed five
private slots and one fresh output. The measured extra capacity was
1,536 bytes for both 8 and 64 iterations. Four borrowed array roots
used another 1,024 bytes. Warm runs made no provider allocations or
host transfers inside the solve. The diagonal contraction still had
a gradient error of 0.015625 after eight steps. At 64 steps both
examples agreed with their analytic gradients to within 1e-14.

**Submission.** The default `:submission-mode :auto` chooses a joined
batch for at least two active launches when the provider supports it.
Use `:ordered` to drain each call for reference, `:joined` to force a
single stream batch, or `:graph` to require native recording. An explicit
request declines when its preconditions fail. If materializing scalars
exceeds the budget, automatic mode checks the ordered layout against
the same budget. It can also retry installation in ordered mode after
a clean rollback on a width refusal. Both choices precede submission.
Fewer than two launches stay ordered in automatic mode.

### Joining and recording

[`execution/join`](../../modules/raster-compiler/src/raster/compiler/passes/execution.clj)
relocates each checked command's arguments and views to final roots,
preserving its module key and offsets. It runs the same hazard pass used
for local batches over the entire sequence. A read waits for overlapping
writers. A write waits for overlapping readers and writers. Only a
covering write can remove an earlier access from the history. Independent
terminal nodes all belong to the completion obligation. The
[compiler test](../../modules/raster-compiler/test/raster/compiler/passes/scope_test.clj)
reconstructs every pair of conflicting byte ranges from local views
and checks reachability, including shared workspace and slot reuse.

A joined invocation reserves every array input for reading and each
private slot and fresh output once for writing. Slots stay private for
the whole batch. The owner checks current placement, capacities, leases
and generations on each invocation. The stream implementation serializes
a topological order. CUDA records the actual predecessor arrays with
[cuGraphAddKernelNode](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__GRAPH.html).
The driver copies argument values at node addition. One stream wait
after the graph launch covers every sink. Publication requires this
completion. Each distinct computed scalar requested by the caller is
downloaded once after the drain. Repeated results reuse the host value.
A failed transfer keeps its own read reservation until safe teardown.
A failed preparation rejects the reservation. An ambiguous
submission or wait retains both the reservation and any executable for
teardown, without retry.

**Cache.** Each loaded scope remembers at most two binding signatures
on its device. Automatic mode uses a joined stream on first use of each.
On the next match it records if the provider supports the entire graph
lifecycle. Subsequent matches replay. This accommodates a training
loop that alternates between two sets of immutable input and output
buffers. A third signature evicts the least recently used entry.
The signature covers physical allocation identities and scalar
argument bits, including signed zeros.
It is local to the compiled modules, context, commands and layout.
A pool root can reopen with a different generation at the same address.
A recorded command stores only the address. A fresh reservation always
authorizes the new generation and versions. Before a physical free, the
device discards idle recordings. Recording on the second use is a
heuristic. Short runs and changing bindings may be cheaper with `:joined`.

**Measurement.** The [probe](scope_probe.clj) runs the two-element
diagonal fixed-point adjoint for 64 iterations with 129 kernel launches
on an RTX 3080 Ti. It times admission through completion and release,
excluding compilation, input upload and verification. The JDK 25 REPL was warm.
Each mode had 75 timed calls in five rotating rounds after warmup.
All modes returned the analytic answer. The same 1,536 extra pool bytes
sufficed. The joined stream still issues individual kernel launches.

| Mode | Host waits | Median ms | P10–P90 ms |
|---|---:|---:|---:|
| Ordered calls | 129 | 28.567 | 23.658–32.090 |
| Joined stream | 1 | 3.273 | 2.771–4.019 |
| Native graph | 1 | 0.589 | 0.425–0.950 |
| Automatic | 1 | 0.657 | 0.404–2.285 |

The first invocation with forced recording took 13.27 ms. Automatic mode
took 4.59 ms on its first call and 8.26 ms on its recording call.
These are single observations. A separate JDK 27 process using the
command below gave medians of 38.932, 4.246, 0.951 and 0.898 ms in
the same order while device tests ran concurrently. This tiny workload
emphasizes host and launch overhead. Large compute-bound workloads need
separate measurements.

```sh
clojure -Srepro -J--enable-native-access=ALL-UNNAMED -J--add-modules=jdk.incubator.vector -J-Xss8m \
  -Sdeps '{:paths ["src" "modules/raster-core/src" "modules/raster-compiler/src" "modules/raster-compiler/test"]}' \
  -M design/v0.3/scope_probe.clj
```

### Training with changing state

The [adapter probe](adapter_probe.clj) uses an FP32 frozen linear layer
`XW + (XA)B` and a fixed synthetic minibatch. Raster differentiates
the sum of squared errors with respect to A and B with a seed of
`0.5 / batch`. Each of four steps per invocation advances two powers
of beta and shares the resulting scalar bias corrections across both
Adam updates. No special training operators are involved. The
[tests](../../test/raster/gpu/adapter_training_test.clj) check both
factor gradients against direct matrix formulas on a small asymmetric
case and Adam against independently weighted gradient history. They
also compare twelve CUDA updates with ordered execution and check that
the frozen base is unchanged.

The probe runs both fixed inputs and feedback. In feedback, the next
invocation takes both updated factors, four moment arrays and one
two-element power vector. Each trial starts from the same initial
values and runs 25 invocations (100 steps). A separate profiling call
measures pool capacity. Each mode contributes 84 samples after dropping
four warmup calls per trial across four rotating rounds. Timings cover
submission, completion and, for feedback, retirement of the previous
state. Compilation, initial uploads, output verification and final
cleanup are outside the timed interval. All seven final arrays must be finite and bitwise equal
to the ordered reference. The probe checks that all live pool bytes
return to zero after each trial.

Feedback medians in milliseconds for **four steps**, RTX 3080 Ti,
warm JDK 25 REPL. The last two columns give additional in-use pool
bytes measured during the profiling call. All three joined modes used
the same pool capacity.

| Batch × width × rank | Ordered | Joined | Graph | Auto | Ordered bytes | Joined bytes |
|---|---:|---:|---:|---:|---:|---:|
| 16 × 128 × 4 | 10.491 | 2.425 | 1.809 | 1.789 | 81,664 | 84,224 |
| 64 × 512 × 8 | 10.097 | 2.577 | 2.169 | 2.265 | 1,037,568 | 1,054,464 |
| 128 × 1024 × 16 | 12.830 | 3.794 | 3.646 | 3.614 | 4,146,432 | 4,212,480 |

At each size ordered execution downloaded twelve scalars per invocation
(the loss and both corrections per step). Joined submission eliminated
all twelve transfers. Automatic mode replayed all 84 measured calls,
including with feedback. Its fixed-input medians were 1.820, 2.058
and 3.505 ms. Most of the time saved came from joining. The difference
between joined and recorded execution shrank on the largest projection.

Timing depends on host load. In a fresh JVM with concurrent tests the
feedback medians for automatic mode were 2.475, 5.428 and 3.698 ms.
At the middle size joined execution took 2.810 ms in that run. Treat
recording on reuse as a heuristic. These results measure one synthetic
layer on one GPU. They do not establish full-model throughput or
compare contraction kernels against vendor libraries.

```sh
clojure -Srepro -J--enable-native-access=ALL-UNNAMED -J--add-modules=jdk.incubator.vector -J-Xss8m \
  -Sdeps '{:paths ["src" "test" "modules/raster-core/src" "modules/raster-compiler/src" "modules/raster-compiler/test"]}' \
  -M design/v0.3/adapter_probe.clj
```

**Next boundary.** Independent queues require
completion evidence before reuse. Cross-device transfers require
distinct evidence for source retirement and destination visibility.

## Resident trajectory checkpoints

[`trajectory/load`](../../src/raster/gpu/trajectory.clj) compiles a
deterministic ordered step and its pullback once on the same device.
Its first input and only output have the same floating array shape and
carrier. All other inputs are fixed. Declared writes are ineligible.
The application chooses the terminal loss, the number of steps and the
limits. The compiler chooses the partition after the sizes are known.

```clojure
(require '[raster.gpu.trajectory :as trajectory])
(let [run (trajectory/load gpu program {:permissions #{}})]
  (if (fn? run)
    (run [initial rates] [3 5 7] 17
         {:max-live-bytes 19200 :max-replays 10}
         (fn [terminal] (double-array (map - terminal observed))))
    run))
```

Arguments and results are host arrays or scalars. The dimensions follow
`ir/given-sizes`. The runner uploads each array once and snapshots each
scalar in its declared carrier. It retains only block starts on the
forward traversal, including the initial state. It downloads and releases
the terminal before uploading the seed. The callback receives a copy
once. Reverse traversal reconstructs each block's missing inputs in
forward order, then consumes them from last to first. States and state
cotangents stay resident. Each fixed parameter's contributions are
downloaded and accumulated on the host in reverse chronological order in
its own carrier. Results are `:terminal`, `:gradients` in floating input
order and `:plan`. A failed call releases every lease held by the runner.
Uncertain submissions keep their reservations until a confirmed drain.

A step boundary is internal to reverse AD. [`reverse/step-vjp`](../../modules/raster-compiler/src/raster/compiler/passes/reverse.clj)
first propagates an always-present seed. If the resulting state cotangent
can be absent, it repeats transposition with a presence input. A guarded
gradient has a second output of the same shape and carrier. An absent
term is skipped when accumulating fixed gradients. A present numerical
zero still participates. Only the public boundary forgets absence.
Ordinary single-call `vjp` keeps its existing ports.

### Bounds and objective

`device/execution-plan` uses the same checked dimensions, grid limits and
cached plan as launch. Let F and R be the sums of `device/pool-capacities`
for one forward and one reverse invocation, including inputs, seeds,
outputs, flags and workspace, each allocation once. S is the rounded
state capacity for a fresh output. M is the additional state presence array,
zero or S. For a step returning an input lease set S and M to zero in
the formulas below. That step adds no retained roots and needs no replay.

For n positive steps and k starts, replay costs exactly n − k additional
forward calls. This excludes the n mandatory reverse calls, each of which
also computes its own primal. In block j (zero based) of length L, the first reverse
call holds j + L − 1 extra states. If L > 1, the last replay call holds
the seed and its optional mask alongside j + L − 2 extra states. With
maximum j + L bounded by h, the block lengths fit under h, h − 1, …, 1.
Thus the minimum height h satisfies h(h+1)/2 ≥ n. Using fewer than h
starts cannot improve the peak and increases replay. For k ≥ h
the least replay height m satisfies m(m−1)/2 ≥ n − k. Fill the earliest
blocks first under m, m − 1, …, then use singletons. The predicted peak is

```
max(F, R) + (k - 1) * S                      for full retention
max(max(F, R) + (k - 1) * S,
    F + M + (m - 1) * S)                     with replay
```

The [planner](../../modules/raster-compiler/src/raster/compiler/passes/checkpoint.clj)
maximizes k within that bound. The least candidate k is the larger of
the inverse triangular bound and n minus the replay limit. Since m ≤ k
and M ≤ S, the peak at k is at most max(F, R) + k S, the lower bound
at k + 1. A refusal reports `:reason :live-budget` and
`:required` bytes before any upload. Without a byte limit the plan saves
every start. The solver stores constant-size descriptors and enumerates
lengths only on demand. [Small cases](../../modules/raster-compiler/test/raster/compiler/passes/checkpoint_test.clj)
check every partition against independently counted call peaks.

Optimality is within this family of single-replay partitions. The limit
covers in-use pool capacities attributable to a successful run. It excludes
idle pool buffers, driver memory, host storage, callback work and other
clients. It does not guarantee physical allocation success. Time remains
a synchronous host loop. Nested rematerialization, time-varying steps,
asynchronous execution and device-side parameter accumulation remain open.

The [device tests](../../test/raster/gpu/device_test.clj) exercise budget
refusal, launch counts, aliasing and failed transfers with a recording
provider that needs no GPU. The [tensor tests](../../test/raster/gpu/device_tensor_test.clj)
compare the predictions with the [CUDA measurements](tensors.md#9-order-of-work)
and check gradients against host calculations and manual replay.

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
clojure -J-Xmx1g -Srepro -Sdeps '{:paths ["verified" "modules/raster-core/src" "modules/raster-core/test"]}' -M -m raster.runtime.owner-test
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

## Reusable paged recordings

One executable per batch shape now serves every route. Pool addresses,
geometry and kernels are fixed when it is recorded. Descriptor contents and
the reservation derived from them change with each invocation.

### Planner contract

[command_plan.clj](command_plan.clj) accepts optional `:pools` and `:access`
entries. A pool is persistent storage, never a value. No command defines it.
`:access` names one host-evaluable access function, the descriptor input it
reads and the pools it covers. The descriptor must be an `:int` program
input, so the host knows it before submission. A command may declare
`:effects`, an ordered vector of `[pool :read|:write]`. A command with a
pool write may omit its direct `:write`.

The planner orders pool effects without assuming disjointness. Each effect
waits for the pool's last writer. A writer also waits for every reader since
that writer. These edges join the dataflow waits and determine the sinks.
When a pool has any writer, its first effect must be a write. The appended
rows must be completely written before a causal read. Whether a kernel
writes every derived row remains a provider obligation. `bind` places each
pool on an exclusive whole root whose capacity equals its extent. No direct
view may share that root. `interpret` declines pool programs. An effectful
CPU interpreter is still outstanding.

### Device realization

[paged_device.clj](paged_device.clj) builds two commands per layer, an
append and a causal attention, and records each shape once. It refuses any
access function other than `:paged-causal-append`, the only one with a host
evaluator. The six descriptor arrays are packed into one `:int` buffer. Its
upload is an ordinary D2 write, and the resulting lease is one of the
submission's reads. The descriptor version therefore cannot change while
queued work can read it. Uploads happen outside the recording and complete
before submission. A recorded copy would read host memory at execution time
and would require reserving its staging buffer as well.

A submission reserves the direct input and output spans together with the
read and write ranges derived from the descriptor, in one D2 transaction.
The recording pins the generation of every root. After a pool is closed and
reopened, the recording is refused before any upload. Each derived read
must lie within a lease held by the caller. The pool's canonical runs make
each one exactly a held lease. Every load inside
the kernels is bounded by the lane's logical length. Padding entries of the
page table are never dereferenced.

### Application stand-in

[paged_pool.clj](paged_pool.clj) mirrors pretrained-rstr's page pool for
the test. It does not replace it. It chooses pages, copies a shared partial
tail before a private append and holds one lease per root and maximal
physically contiguous run of each route. Append, copy-on-write and
restore go through `settle`, which retains the new runs while the old
leases are still held and then releases the rest. Fork and drop keep the
partition and use `fork!` and `release-all!`. See
[route leases](external-memory.md#route-leases). All lanes of an invocation
commit together. On failure it re-poisons every row
the invocation could have written. A page whose poison is refused, because
a use may still be outstanding, is withheld from reuse.

### Differential gate

[paged_cases.clj](paged_cases.clj) runs one decode recording with three
lanes and one six-row prefill recording. Every pool starts filled with NaN,
and freed or aborted rows are re-poisoned. After each step the test downloads
every pool, outside D2 while nothing is outstanding. It compares each word
bit for bit with the contents implied by the routes. Routed slots must hold
their token's K or V. All other slots must still be NaN. Attention rows are
compared with a full-history FP64 softmax.

The sequence covers a prefill across a page boundary, a fork and two lanes
appending into the shared partial page with one copy. It then covers an
injected wait failure with rollback, a conflicting write reservation refused
before submission, a missing read lease, page reuse after a drop, a route at
capacity and a stale recording after pool reallocation. Throughout, exactly
two recordings serve all submissions. A negative control extends one lane's
length by one row inside its poisoned tail. The output must become NaN, which
shows that the poison detects reads.

Mutated kernels were run once on OpenCL to check that the gate can fail. A
write one slot too far, a read one row too far, a skipped newest row, a
skipped first row and a wrong page offset each failed 24 to 54 assertions.
The over-read also failed on CUDA. The earlier [KV data](kv_cases.clj) used
amplitude 4. Its scores reached about 35, so softmax approximated an argmax.
Dropping the newest row then failed only the two rows without history.
Both fixtures now use unit amplitude, and the same mutation fails the KV
test as well.

```sh
design/v0.3/check-paged opencl
design/v0.3/check-paged cuda
design/v0.3/check-paged cuda --probe
```

The [probe](paged_probe.clj) times one decode lane per step after a 16-row
prefill, with two layers, d = 64 and 16-token pages. Each interval covers
host preparation, uploads, submission, waiting and publication, with no
download. Paged medians come from the last of 20 episodes of 48 steps.
The fixed-chunk path compiles and records each append, so eight appends
were measured. On one RTX 3080 Ti:

| Provider | Reusable paged step | Fixed-chunk append | Paged upload, each | Submit | Wait |
|---|---:|---:|---:|---:|---:|
| OpenCL | 0.97 ms | 1,208 ms | 52 µs | 113 µs | 37 µs |
| CUDA native graph, inherited uploads | 3.3–7.2 ms | 373–648 ms | 1,170–2,542 µs | 116–342 µs | 99–115 µs |
| CUDA native graph, ring-staged uploads | 1.04 ms | | in step | 116 µs | 115 µs |

Each step makes two uploads, the projected rows and the descriptor. The
inherited range transfer allocates pinned host staging and synchronizes
the stream for every call, which cost 2.3 to 5 ms per step across runs.
[host_transfer.clj](host_transfer.clj) replaces it with explicit staging
through a persistent pinned ring that is an owned D2 root. Each array is a
host write into its own slot. An asynchronous copy moves each slot to its
buffer, and one event completes both copies. `paged_cases` runs every case
a second time on CUDA through the ring. On both providers about 0.7 ms of
host-side Clojure remains per step, covering route checks, D2 transactions
and page bookkeeping. Neither cost is inherent to the recording.

### Still outstanding

The kernels are written by hand for this layout. The access function is
named in the plan, but its host evaluator is hand-written in
[paged_access.clj](paged_access.clj). The next step derives both from one
index map in the array IR, with the current pass as the oracle. One
submission per recording may be outstanding, and each step waits on the
host. A descriptor ring and asynchronous retirement come later. Neither the
allocator stand-in nor the kernels have been run against pretrained-rstr's
actual page pool or model weights. Restoring sealed snapshots into the
pool is covered in [external-memory.md](external-memory.md#provider-realizations).
