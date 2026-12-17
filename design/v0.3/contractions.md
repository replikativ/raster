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
