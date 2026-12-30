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

Before cut-over, establish asynchronous retirement and a complete
decoder with cache parity. Obtain the actual
finetune-rstr checkout and run its training and resume tests. The local
adapter comes from a separate training pilot.

## Resident MLP training

From the Raster checkout with CUDA, NVRTC, JDK 25 and the sibling
checkpoint reader available, run either of these commands.

```bash
design/v0.3/check-gemma-training
design/v0.3/check-gemma-training "$MODEL_SAFETENSORS" "$ADAPTER_DIR"
```

The first uses small generated projections with non-unit adapter scale.
The second expects absolute paths to a single BF16 Gemma 4 text checkpoint
and a matching adapter directory containing `adapter_config.json` and
`adapter_model.safetensors`. The [reader](gemma_checkpoint.clj) checks
shapes, dtypes and standard uniform LoRA scaling. The caller supplies
the pairing. Mappings live only until the selected host arrays are copied.
The [script](check-gemma-training) compiles the Java reference in a
temporary directory and uses the Raster test classpath.

[The program](gated_adapter.clj) applies a frozen projection and an
additive low-rank update to each of gate, up and down. It computes
`down(GELU(gate(x)) * up(x))` with the tanh approximation. It composes
the MLPs from layers 0 and 1 directly, then differentiates the complete
stack with a squared error seed of 0.5 / batch. Each case uses two
alternating synthetic minibatches of two rows. It omits attention,
normalization, residuals, token prediction and data loading. The stacked
case checks gradient flow across MLPs in isolation.

The [driver](gemma_training.clj) checks predictions, loss, input
cotangents and every adapter cotangent against [independent Java
loops](GemmaOracle.java), followed by the first Adam update. It limits
max absolute error divided by max(reference peak magnitude, 1e-12)
to 1e-4 per forward or gradient array and 1e-3 per optimizer array.
All 16 automatic updates must reach the same final state as ordered
CUDA execution, bit for bit. A host round trip of all factors, moments
and beta powers must reproduce step 17. Frozen bytes must be unchanged.
This checks an in-memory continuation on one device. The downstream
file format for optimizer state and data position remains untested.

The scaled-byte case explicitly requantizes the BF16 weights. Each
32-value record uses a float scale of max absolute value / 127 (one
for an all-zero record) and nearest-even codes clamped to ±127. The
oracle expands the records on the CPU for comparison. Kernels decode
individual operands during use. No full FP32 base is needed on the GPU.
This is a separate experiment from GGML Q8_0, NF4 and double quantization.

With the Gemma 4 12B revision above and the pilot rank-16 adapter,
each MLP uses two 15,360 × 3,840 matrices and one 3,840 × 15,360.
The RTX 3080 Ti ran all three cases under JDK 25. Each first automatic
step used exactly the additional pool capacity predicted by the plan.
Peak counts include both resident minibatches, the frozen base, initial
state and step capacity. Driver memory and unused pool storage are excluded.

| MLPs and storage | Launches | Frozen bytes | Additional bytes | Peak in-use bytes | Largest relative error in output or gradients |
|---|---:|---:|---:|---:|---:|
| One BF16 | 43 | 353,894,400 | 15,514,624 | 380,591,360 | 4.30e-7 |
| One scaled int8 | 43 | 199,065,600 | 15,514,624 | 225,762,560 | 5.63e-7 |
| Two BF16 | 81 | 707,788,800 | 30,659,840 | 760,690,176 | 1.85e-6 |

The largest first-step optimizer error was 8.65e-5. Relative output
change from **requantization** was 0.003926 on the first minibatch.
This is separate from error against the same decoded reference. All
twelve factors changed in the stacked case. In each case all eleven
measured automatic steps replayed without host transfers. Ordered
execution downloaded three scalars per step.

The driver times updates 6 through 16 including input binding, execution,
the wait and retiring prior state. Automatic runs first. Two processes
under concurrent load gave these median wall times in milliseconds.

| MLPs and storage | Auto run 1 | Ordered run 1 | Auto run 2 | Ordered run 2 |
|---|---:|---:|---:|---:|
| One BF16 | 23.27 | 58.14 | 32.46 | 41.99 |
| One scaled int8 | 19.72 | 47.21 | 17.23 | 25.08 |
| Two BF16 | 29.88 | 90.08 | 26.91 | 36.59 |

The second process released the saved final state before timing ordered
execution. Earlier REPL probes measured 17.71 ms for one BF16 MLP and
24.84 ms for scaled int8. The storage reduction is reproducible. Timing
variance precludes ranking the encodings or estimating full decoder speed.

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
