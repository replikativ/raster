# Scheduling projected sums on OpenCL

This experiment compares schedules for the existing graph of gathers,
pointwise operations and a final projected sum. It lives in the v0.3
design harness. It does not change public dispatch or select a default
layout for pretrained-rstr.

## Admission and arithmetic

The [scheduler](joint_passes.clj) requires a single materialized scatter
result, no feedback, a static stride and complete periods of the projection.
Each group receives a contiguous run from each period. The existing ordered
schedule assigns one worker to each result and batch lane. Storage may be
transposed without changing summation order.

The optional [OpenCL reduction](joint_plan.clj) defaults to one workgroup
per result across all lanes. Each thread walks a stripe of its group's runs, evaluates the
same fused scalar expression for each lane, then combines its partials in
a local-memory tree. Threads with no elements contribute zero and participate
in every barrier. This both reorders and reassociates terms. A caller must
separately permit that behavior with `:sum-policy :unordered`. Reassociation
permission alone would be insufficient. Neither path enables fast math or
multiply-add contraction. Overflow, cancellation, signed zero and NaNs may
differ under the relaxed policy. A small measured error on one model gives
no bound for another program.

The low-level schedule option `:reduction {:width 64 :lanes 3}` specializes
a plan to three lanes. The launch bound counts work items, including the
threads within each workgroup. The runner checks the batch, device group
limits and local memory. This path accepts FP32
and widths 32, 64 and 128. Larger batches than 32 require another schedule.
The ordinary C backend declines the tree. Tests include a non-matrix sum
with repeated periods and a partial stripe.

Adding `:tile [r c]` covers r projection groups and c batch lanes per
workgroup. The default is [1 lanes]. The grid has ceil(groups/r) ×
ceil(lanes/c) workgroups. Each uses 4 × width × r × c bytes of local
memory. The experimental limit is 64 cells per tile. Ragged tiles mask
the scalar expression and final store. All threads reach each barrier.
Dynamic index planes are excluded because their validation requires a
lane before the workgroup enters the tree.

For i = (qG + g)S + k, 0 ≤ k < S and 0 ≤ g < G, gathering by i mod S
can use k directly, and gathering by floor(i/S) mod G can use g.
The emitter propagates this coordinate through pointwise operations.
Reindexing drops the fact, including in nested gathers. This exposes
common loads across the unrolled rectangle to the device compiler.
The argument applies to any complete projected sum.

## Physical inputs

`:transposes {k [r c]}` describes a prepacked stream. Consecutive logical
r × c tiles are stored as c × r tiles. Only complete tiles on a single
physical plane are admitted. The caller supplies the correct packed bytes.
The experiment accepts shared streams and fixed-batch inputs. It excludes
multi-plane Q8 because moving individual codes across blocks without moving
scale references would change their values. The tree benchmark uses the
original row-major weights and contiguous activation vectors, one per lane.
The ordered alternatives transpose blocks of weight rows instead. Neither
choice changes logical tensor axes. The layout must be part of artifact
identity before sharing cached allocations across compiled programs.

## Reproduction

Use JDK 25, Clojure CLI and a Python environment with NumPy, PyOpenCL,
safetensors and CUDA-enabled PyTorch. Point `--cublas` at the installed
shared library if its name differs from libcublas.so.13. Use a single
NVIDIA GPU visible to both runtimes.

```sh
python design/v0.3/contraction_bench.py "$BASE_FILE" model.language_model.layers.0.self_attn.q_proj.weight
python design/v0.3/contraction_bench.py "$BASE_FILE" model.language_model.layers.0.mlp.down_proj.weight
```

The [benchmark](contraction_bench.py) builds [actual compiler output](contraction_sources.clj)
in a temporary directory and launches it through PyOpenCL. CUDA uses
cublasGemmEx with default algorithm, BF16 operands, FP32 compute and FP32
output. Raster uses BF16 weights and FP32 activations. Activations are
seeded multiples of 1/16 exactly representable in both formats. The two
systems use their respective input and output layouts. Ordered results
are checked bitwise against FP32 cumulative sums. Relaxed and cuBLAS
outputs are checked against that reference with absolute and relative
tolerances of 1e-4. The script reports actual maximum absolute deviations.

## Device timings

One run per matrix, RTX 3080 Ti, driver 620.73.04, local Gemma checkpoint
identified in [downstream checks](downstream.md). Median microseconds of
31 calls after eight warmups, measured by OpenCL profiling events and
CUDA events. Compilation, host packing, transfers and framework invocation
costs are outside the comparison. CUDA events bracket the library call
and can include enqueue gaps. These are separate from the synchronous
JVM residency measurements. Small differences need repeated trials.

| Projection | Batch | Ordered row-major | Ordered 32-row tiles | Unordered tree | cuBLAS |
|---|---:|---:|---:|---:|---:|
| Query 4096 × 3840 | 1 | 489 | 378 | 44 | 53 |
| Query | 3 | 386 | 399 | 50 | 54 |
| Query | 8 | 358 | 430 | 144 | 54 |
| Query | 32 | 825 | 1222 | 532 | 54 |
| Down 3840 × 15360 | 1 | 1917 | 1512 | 143 | 162 |
| Down | 3 | 1391 | 1469 | 171 | 157 |
| Down | 8 | 1208 | 1720 | 534 | 158 |
| Down | 32 | 3076 | 4031 | 2263 | 161 |

Maximum absolute differences were 5.25e-6 for the tree and 3.91e-5 for
cuBLAS across these inputs. Repacking 32-row weight tiles on CPU took
about 9 ms for query and 55 ms for down in these runs. The benefit at
batch one needs many uses to pay for that conversion.

## Rectangular tiles

A second run on the same GPU compares the default width-64 tree against
an untiled width-32 control and a width-32 tree with 8 × 8 tiles. The
benchmark reads the launch geometry from the compiler. Tile results had
identical FP32 bits to the width-32 control on all four workloads.
The two widths may differ since they group terms differently.

| Projection | Batch | Tree 64 µs | Tree 32 µs | Tiled 32 µs | cuBLAS µs |
|---|---:|---:|---:|---:|---:|
| Query | 8 | 141 | 106 | 80 | 54 |
| Query | 32 | 431 | 375 | 173 | 55 |
| Down | 8 | 523 | 343 | 253 | 157 |
| Down | 32 | 1995 | 1795 | 586 | 171 |

Before coordinate simplification the same 8 × 8 tile took 309 and
1199 µs at batch 32. At batch 8 it was slower than its untiled
control for both matrices. A schedule search must account for emitted
index arithmetic as well as tile shape. These separate runs cannot
attribute changes to specific hardware counters.

Keep width 64 as a candidate for narrow batches. At batches 1 and 3
the untiled width-32 kernel was slower on both projections. Next
measure register pressure, local traffic and spills, and compare
larger cooperative tiles with a mixed-precision matrix instruction
path under a separate input precision contract. General FP32 activations
cannot silently be rounded to BF16.

## Cooperative CUDA feasibility probe

[warp_dot.cu](warp_dot.cu) is an isolated instruction-level experiment.
It measures a possible lowering target. Raster does not emit this kernel
or select it for user programs. [warp_bench.py](warp_bench.py) uses
NVRTC, CUDA Python bindings, CUDA-enabled PyTorch, safetensors and NumPy.
Run on one visible NVIDIA GPU. The local setup used CUDA 13 and SM86.

```sh
python design/v0.3/warp_bench.py "$BASE_FILE" model.language_model.layers.0.self_attn.q_proj.weight --sweep
python design/v0.3/warp_bench.py "$BASE_FILE" model.language_model.layers.0.mlp.down_proj.weight --sweep
python design/v0.3/warp_cases.py
python design/v0.3/warp_cases.py --adapter "$BASE_FILE" "$W_NAME" "$ADAPTER_FILE" "$A_NAME" "$B_NAME"
```

The measured primitive consumes aligned, contiguous BF16 W[M,K] and
X[N,K] and returns contiguous FP32 Y[M,N]. Both K axes have unit stride.
Each block computes a rectangle of complete rows across all N lanes.
Four threads per row each load eight BF16 elements in a 16-byte vector.
Two MMA instructions consume each 32-element stripe per 16 × 8 fragment.
Warps partition the stripes, publish FP32 partials in shared memory and
synchronize once. The final reduction visits warps in order. No global
scratch or atomic accumulation is required.

Admission requires SM80 or later, K a multiple of 32, M a multiple of
the row tile and N in {8,16,24,32}. The harness also checks alignment,
index bounds and a conservative 48 KiB shared-memory budget.
These conditions only establish the physical interface. A compiler must
also require explicit permission for tensor-core arithmetic. Unordered
FP32 addition alone does not grant this permission. BF16 conversion,
MMA accumulation, exceptional values and denormals need a numerical
contract. The tests cover finite inputs. No FP32 model is implicitly
converted by this probe.

### Measurements

RTX 3080 Ti. Fixed schedule of 16 rows, four warps and unroll factor two,
used on both matrices and all batches. Each cell is the median across
three process runs in microseconds per call. After eight eager warmups
per implementation, CUDA graphs replay 16 identical calls on the same
stream. Alternate which graph goes first and discard the first two pairs,
then take 31 paired device-event measurements. Both implementations
return the same physical row-major output. Compilation, graph capture,
transfers, layout changes and adapter execution are excluded.

| Projection | Batch | CUDA probe µs | cuBLAS µs |
|---|---:|---:|---:|
| Query | 8 | 39.7 | 60.4 |
| Query | 16 | 41.2 | 62.5 |
| Query | 32 | 44.2 | 44.7 |
| Down | 8 | 142.2 | 160.9 |
| Down | 16 | 143.9 | 159.9 |
| Down | 32 | 152.8 | 150.6 |

Output layout matters. In a separate run allowing cuBLAS column-major
output, query at batch 8 took 44.6 µs and down took 152.0 µs. Earlier
OpenCL tables used individual launches and a different activation sample.
Compare only within a common protocol. Maximum absolute differences
against CPU FP64 for the fixed schedule were 4.89e-6 for the probe and
1.23e-5 for cuBLAS. The activation samples are dyadic.

At batch 32 the fixed CUDA kernel reported 68 registers per thread,
8192 shared bytes and zero local bytes per thread. Expanding to 32 rows
used 108 registers and 16384 shared bytes, and slowed both projections.
The earlier OpenCL 8 × 8 kernel reported 167 registers and zero spills on
query at batch 32. Changing the reduction to one barrier with a private
tree per output gave only a modest gain in an exploratory run. Hardware
counters were restricted, so actual DRAM traffic and occupancy remain
unmeasured. The CUDA kernel logically reads each weight once, and each
activation once per row tile. Cache effects can change physical traffic.

[Device checks](warp_cases.py) include idle warps, uneven stripe counts,
changing inputs and rejected layouts. The local FP32 rank-16 adapter
from [downstream checks](downstream.md) passed at batch 32. This check
uses the CUDA probe for the frozen base only. PyTorch computes
Y = W Xᵀ + B (A Xᵀ) with unit adapter scale and differentiates half the
squared output norm with respect to A and B. The check compares Y and
both gradients against CPU FP64 equations. It does not test a full
training step, quantized weights or gradients through the frozen base.

The next compiler decision is how to represent contraction axes,
storage strides and admissible accumulation separately. Derive a tile
from those facts and target limits, then verify the emitted candidate
against this probe and the ordinary ordered path under their respective
contracts. Keep this standalone kernel out of the dispatch table.

## Generated CUDA path

The v0.3 design harness can now lower a checked projected sum directly
to CUDA. It leaves the public API and the default ordered path unchanged.
Use the same checkpoint and device as above, plus JDK 25 and Clojure CLI.

```sh
design/v0.3/emit-contractions --check
python design/v0.3/warp_bench.py "$BASE_FILE" model.language_model.layers.0.self_attn.q_proj.weight --generated
python design/v0.3/warp_bench.py "$BASE_FILE" model.language_model.layers.0.mlp.down_proj.weight --generated
python design/v0.3/warp_cases.py --generated --adapter "$BASE_FILE" "$W_NAME" "$ADAPTER_FILE" "$A_NAME" "$B_NAME"
```

### Compiler boundaries

1. [Recover](joint_contraction.clj) checks the graph with the existing
   array checker. It accepts a single scatter of a binary product of two
   distinct input ports, each optionally gathered once. Every projection
   floor(i/s) mod g selects digits between the boundaries s and s×g.
   Sort the union of these boundaries, 1 and the domain length. Adjacent
   boundaries must divide exactly. Their ratios give the axis extents.
   Each access retains its selected digits and broadcasts on the others.
   The axes missing from the result are summed in original lexical order.
   No source symbols or caller-supplied indices establish those facts.
2. Batch binding prepends a lane axis and derives physical element strides
   from shared, lane-major or interleaved input storage. The existing
   plane calculation supplies byte counts. Output lanes are contiguous.
   For W[M,K] and X[N,K] the domain is [N,M,K], with strides [0,K,1],
   [K,0,1] and [1,N,0] respectively for W, X and Y. Operand order can vary.
3. [CUDA admission and scheduling](contraction_cuda.clj) require dense
   strides, two BF16 inputs and explicit authorization
   of unordered summation and BF16 MMA with FP32 accumulation. The
   benchmark opts into this arithmetic. Neither BF16 storage nor permission
   to reorder alone is sufficient. No bound on rounding error is implied.
   Device limits constrain row tiles, warps, grid and shared memory.
   Preference order is fixed for now. An unsupported plan returns a
   structured refusal via exception. The harness also offers the limited
   scalar fallback described below.
4. The emitter traverses the scheduled fragments to generate vector loads,
   paired MMA instructions, shared stores and a block reduction. It only
   consumes a freshly constructed plan. The handwritten reference and
   generated source share [the inline PTX instruction](mma.cuh). The
   reference's kernel body is never read by the compiler. The Python
   harness checks contiguous aligned device buffers, shape and compiled
   resource limits, then submits the generated launch through CUDA.

Inspect a plan outside the benchmark with an existing absolute output
directory. After M and K the arguments are SM version, warp size, maximum
threads, shared bytes, grid X limit and batch sizes. The driver writes
EDN, CUDA body and launch dimensions per batch. The benchmark obtains
these limits from the active device and uses a fresh temporary directory.

```sh
design/v0.3/emit-contractions --cuda "$OUT" 4096 3840 86 32 1024 49152 2147483647 8 16 32
```

### Generated kernel measurements

One process per projection, same CUDA graph timing protocol as above.
The reference and generated outputs were bitwise equal in all six cases.
The cuBLAS column is the paired measurement for the generated candidate.

| Projection | Batch | Handwritten µs | Generated µs | cuBLAS µs |
|---|---:|---:|---:|---:|
| Query | 8 | 39.6 | 39.8 | 60.3 |
| Query | 16 | 40.6 | 40.2 | 59.1 |
| Query | 32 | 43.1 | 42.7 | 44.0 |
| Down | 8 | 140.9 | 140.5 | 155.4 |
| Down | 16 | 142.3 | 141.6 | 159.3 |
| Down | 32 | 152.4 | 155.8 | 150.1 |

These initial measurements cover one dense layout family. The recovered digit
representation also describes other aligned projections, including
multiple reduction axes, but those do not automatically admit MMA.
The device measurements exclude compilation and use resident buffers.
They establish neither a general performance advantage nor training
throughput. Before integrating with a resident runtime, derive the port
bindings from its actual storage and precision contracts and validate
the compiled candidate against those bindings at submission.

## Seeded pullbacks on resident CUDA buffers

For a bilinear sum the pullback for either operand exchanges its access
strides with the output strides and replaces it in the product with a
seed. Every zero stride of the new result denotes a summed axis. The
rule in [joint-contraction](joint_contraction.clj) acts on the bound IR,
so a shared weight receives a sum over lanes while individual activation
gradients keep the lane index. [Tests](contraction_cases.clj) compare
against the independent per-example reverse transform in joint/derive,
including both lane-major and interleaved activations.

With W[M,K], X[N,K] and seed S[M,N], the three results are W Xᵀ,
Sᵀ W and S X. The instance uses BF16 operands and an explicit BF16
seed. Outputs are FP32. This models the real bilinear pullback computed
under the requested arithmetic. No gradient is defined for a cast or
quantizer. Converting an upstream FP32 cotangent to BF16 would require
a separate policy and operation.

### Layouts and fallback

The scheduler recovers the row, column and reduction axes from strides.
The target admits one reduction axis and dense inputs in either
orientation. It tiles both output dimensions. If only the opposite
orientation fits a 16 × 8 fragment it exchanges the operands inside the
kernel and reverses the store coordinates. A transposed load uses
warp-wide movmatrix instructions. With a 32-element tile each thread
loads four packed pairs together. The resulting permutation is undone
during the final shared-memory read. No full transposed buffer is needed.

K must be a multiple of eight for vector loads. A final partial
32-element stripe substitutes zero for missing vectors on both sides.
The masks protect loads only. Every lane executes the same matrix
instructions. The planner bounds warp count by the number of stripes.
For incompatible fragment dimensions or resource limits, compile-best
can use one thread per result with explicit FP32 multiply and add.
The scalar route still checks grid limits and requires the same authorized
BF16 family. Invalid precision, layouts and missing policy remain refusals.
The strict plan and compile-graph entry points still decline unsupported
tiles. Public dispatch remains unchanged.

### Reproduction and results

```sh
design/v0.3/emit-contractions --check
python design/v0.3/warp_pull.py --batches 1 7 8 16 24 32 40 64
python design/v0.3/warp_pull.py --weights "$BASE_FILE" model.language_model.layers.0.self_attn.q_proj.weight
python design/v0.3/warp_pull.py --weights "$BASE_FILE" model.language_model.layers.0.mlp.down_proj.weight
```

[The device harness](warp_pull.py) allocates W, X and S once per
comparison and binds each generated kernel to those device addresses.
The three launches share one CUDA stream. Two input and seed values
are checked against GPU FP64 matrix products. Each launch is then timed
separately against torch.mm with BF16 inputs, equivalent transpose views
and FP32 output using the paired graph replay protocol above. These
medians in microseconds are from one run per matrix on the RTX 3080 Ti.
The comparison library here is PyTorch, distinct from the direct cuBLAS
measurements above.

| Projection | Batch | Forward / Torch | Input gradient / Torch | Weight gradient / Torch |
|---|---:|---:|---:|---:|
| Query | 8 | 39.8 / 59.4 | 42.6 / 44.8 | 75.9 / 76.7 |
| Query | 32 | 42.4 / 43.6 | 47.5 / 41.3 | 77.0 / 76.4 |
| Down | 8 | 140.8 / 155.6 | 161.2 / 144.3 | 274.6 / 285.9 |
| Down | 32 | 158.0 / 150.4 | 219.8 / 167.7 | 275.7 / 283.2 |

The batch-32 down input gradient initially took 1046 µs with scalar
strided loads. Register transposition and changing the tile reduced
it to 367 µs. Wider loads brought it to about 220 µs. The batch-8
down weight gradient took 470 µs with the scalar fallback and 275 µs
with a masked stripe. These are separate trials without traffic counters.

The Python harness owns the allocations and synchronizes before module
unload. Launch handles are valid only on their original stream inside
the scope. Raster's native resource owner, asynchronous retirement,
cross-stream dependency tracking, optimizer updates and automatic AD
pipeline selection remain outside this experiment.

## Native training replay

[The Clojure experiment](cuda_training.clj) uses the inherited CUDA runtime
directly with the v0.3 contraction compiler and interval owner. No Python
process or PyTorch allocation participates. Run from the checkout with JDK
25, Clojure CLI, the NVIDIA driver and NVRTC on the library path. Set
CUDA_HOME to the toolkit prefix if needed.

```sh
design/v0.3/check-cuda-training
design/v0.3/check-cuda-training --probe
```

The workload trains one dense layer on a fixed batch. The objective is
half the sum of squared errors. Its derivative is the residual. The
six stages perform these operations in order.

1. Round the current FP32 master weights to BF16, ties to even.
2. Compute Y = W Xᵀ with BF16 operands and FP32 output.
3. Subtract the FP32 targets and round the resulting seed to BF16.
4. Compute the input gradient Sᵀ W.
5. Compute the shared weight gradient S X.
6. Subtract the scaled FP32 weight gradient into the other master buffer.

The three contractions come from the same checked graph. Casts,
residual and SGD are explicit pointwise fixture kernels. The design
uses a straight-through update of master weights. It does not attempt
to differentiate rounding. Loss reporting uses downloaded Y at selected
checkpoints, outside the update. BF16 payloads travel as opaque bytes
in the inherited ABI. The native binding checks entry names, argument
order, buffer types, alignment and launch geometry.

Two prepared command lists exchange the weight buffers on alternate
steps. One interval reservation covers the full submission. Each root
has its own allocation and each output is written once in the list.
The owner publishes the new version only after event completion.
The synchronous harness waits once per step. Intermediate values stay
on the GPU between checkpoints. The current CUDA graph abstraction
performs ordered stream submissions rather than native graph capture.

[Tests](cuda_training_cases.clj) exercise dense, masked and scalar routes
with nonzero data. They compare BF16 payloads byte for byte and FP32
outputs, both gradients and updated master weights against independent
CPU equations. They also check conflicting writes, early close, stale
leases and cleanup after injected binding and event-wait failures.
The runtime reports zero child leases afterward. Its root deliberately
refuses live teardown, so the script uses a fresh JVM.

The larger probe uses a synthetic 4096 × 3840 matrix and 32 basis vectors.
An independent scalar recurrence checks every final master weight after
400 updates. The four windows each cover 100 steps. Host elapsed time
starts before reservation and ends after publication, excluding setup,
compilation, initial uploads, snapshot downloads and lease release.
Submission is a nested interval and can include driver stalls. These
times cannot be compared directly with isolated CUDA event timings.

On the RTX 3080 Ti, median replay times were 3.12, 2.41, 3.18 and
2.16 ms across the four windows. Median submission times were 2.25,
1.76, 2.38 and 1.61 ms respectively. This single run motivates separating
host preparation, driver submission and device work before choosing an
optimization. The experiment uses the existing runtime in the source
tree. It is not a packaged training API.
