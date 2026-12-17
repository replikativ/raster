# Downstream release checks

Run from the Raster checkout on JDK 25 with Clojure CLI and Clang.
The CPU checkpoint test uses the two candidate modules and reader source.
The OpenCL and neighbor tests also require the inherited source tree.
Do a clean run using only packaged candidate artifacts before release.

## Checkpoints and adapters

Use pretrained-rstr at 47aaa32 or later in the sibling checkout. The
optional namespace pretrained.safetensors.mapped requires JDK 22+. It
maps the selected tensors read-only under a caller-owned arena. Keep the
source files immutable until all consumers finish.

```bash
design/v0.3/check-checkpoint
RASTER_CHECK_OPENCL=1 design/v0.3/check-checkpoint \
  "$BASE_FILE" "$W_NAME" "$ADAPTER_FILE" "$A_NAME" "$B_NAME"
```

Supply absolute paths. Without arguments the test writes a small local
F32 checkpoint. No weights are downloaded. With arguments it checks one
row-major projection and a unit-scale, additive adapter. It expects
W[out,in], A[rank,in] and B[out,rank]. Use a matching pair with α/rank
equal to one, no transposition, dropout or alternate scaling. The harness
does not infer architecture, scale or checkpoint pairing from the names.

[The harness](checkpoint_cases.clj) constructs the array graph directly
from three existing matvec operations and addition. Each matvec is gather,
pointwise multiply and ordered scatter. The inputs are shared read-only
planes except for x. Compiled CPU code accesses the original segments
through the JDK foreign function interface. The isolated [Java reference](ProjectionOracle.java)
visits one example at a time. Both routes use ordered FP32 arithmetic.
The optional OpenCL check runs the base matrix separately, assigning one
work item to each output row and batch lane. It compares staging encoded
weights on each call with one scoped upload from the mapped segment.
Both paths stage activations and read results back synchronously.

On the local Gemma 4 12B checkpoint at revision
`55cdba0740a9765956f49501f689a66b098feda3`, the layer-zero attention
query matrix starts at byte 2,448,873,346. Its BF16 shape is [4096,3840].
The local adapter has rank 16 and FP32 parameters. All outputs matched
the Java reference for one and three lanes, on CPU for W·x + B·(A·x)
and OpenCL on the RTX 3080 Ti for W·x. The base occupies 31,457,280 bytes
for either batch. A and B occupy 245,760 and 262,144 bytes. CPU scratch
is 49,216 bytes per lane. The row-parallel GPU plan needs zero private
array bytes. These are compiler counts, excluding driver allocations,
register spills and staging.

For device-event timings, numerical policy and a cuBLAS comparison see
[projected sum scheduling](contractions.md).

### Warm OpenCL projection

The [resident scope](joint_resident.clj) uses the existing interval owner.
It uploads each shared plane once, publishes a read lease on completion and
reserves all of those leases for each synchronous kernel call. Input order
follows the physical ABI, including separate signed Q8 codes and scales.
The scope is confined to its calling thread. Reopen to change a weight.
If submission fails and a queue drain cannot be confirmed, preserve the
reservation and withhold destruction of the uncertain buffer. This can
leave device memory allocated. There is no asynchronous recovery service.

On the RTX 3080 Ti, one local run measured the following wall times.
Each row uses three warmups then the median of 15 completed calls.
The resident scope spans all three rows, including the changed input.
The staged baseline starts from a preconverted host array. Neither
measurement includes compilation, checkpoint IO or initial resident upload.
Resident measurements ran first. Repeat before using these as performance
thresholds. This comparison isolates reuse within this runner and gives
no estimate for full decoder latency or performance against vendor GEMM.

| Batch | Staged ms | Resident ms |
|---|---:|---:|
| 1 | 28.27 | 2.31 |
| 3 | 27.97 | 2.13 |
| 1 with changed input | 28.14 | 1.88 |

Before cut-over, establish cross-kernel reuse and asynchronous retirement,
full adapter forward and backward
execution, and a complete decoder with cache parity. Obtain the actual
finetune-rstr checkout and run its training and resume tests. The local
adapter comes from a separate training pilot.

## Neighbor and clustering libraries

```bash
design/v0.3/check-neighbors
```

Use sibling checkouts or set UMAP_RSTR and EVOC_RSTR to absolute paths.
Set RASTER_OPENBLAS and the dynamic loader path as for check-weights.
This command includes EVoC's test/resources directory. It bypasses the
downstream projects' published Raster dependencies.

| Consumer baseline | Required before switching dependencies |
|---|---|
| umap-rstr e7ea4e6 | Preserve sparse CSR, iterative and eigen solvers, kNN, NN-descent, Tausworthe RNG and parallel execution. Check spectral initialization and devirtualization as well as embedding. |
| evoc-rstr 1f6071a | After UMAP, preserve k-d trees, approximate neighbor search, clustering and all five gold-fixture comparisons. |

Both currently pin Raster 0.2.258. EVoC also pins UMAP 0.1.8.
Keep the application packages outside the compiler. Port the shared
numerical and spatial dependencies once and repeat the same suites without
the inherited source path. A passing baseline alone cannot authorize a bump.
