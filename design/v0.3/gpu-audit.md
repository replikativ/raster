# Phase A2 · GPU and compiler boundary

See the [resident AD experiment](ad-residency.md) for the later CUDA
forward, transpose and fusion checks.

Static audit of Raster `676ac1f2` and pretrained-rstr `98bad4d`. The ledger's module column
records the starting partition. The 72 previously blank GPU notes now propose destinations
and removals. The other 63 already have broad dispositions. Of 135 GPU rows (67,285 lines),
13 exceed the 1,500-line limit (28,826 lines). The ledger flags **36** workload rows
(11,584 lines), including reference implementations and Intel block IO. Count these as
review candidates, not a deletion target.

## Where to cut

The proposed V4/V5 boundary is a goal. Moving files by ledger module alone would leave
**108 direct imports from 37 compiler namespaces to 27 GPU namespaces**. To reproduce,
use the initial ledger at `f22ebbf7`, map dotted names to underscore-normalized source paths,
collect distinct pairs of `[raster.…]` libspecs in the opening namespace forms after removing
strings and comments, and filter `compiler → gpu`. This excludes the shared pipeline (15 more),
generated forms and dynamic lookups.

| Problem | Source evidence under src/raster | Extraction rule |
|---|---|---|
| Core contraction expansion | `par.clj:357–416`, `compiler/core/walker.clj:1053` resolve contract stages and facts lazily | B1 keeps the sequential semantics with core. Pull out the necessary helpers before separating axis proofs and schedules. |
| Shared semantics filed under GPU | `compiler/ir/soac_dialect.clj:100–102` needs contraction closure and numerical contracts. `ad/reverse.clj:46` imports index-expression, which loads KernelBody. Axis maps and AD use kernel-launch. | C1 extracts arithmetic policy, index grammar, symbolic extents and closure facts. GPU owns lowering to scheduled body arithmetic and device launch limits. |
| Nine compiler-assigned passes directly import KernelBody | `passes/parallel` contains segmap, segred, segscan, segfoldmap and segstencil body builders plus layout-transform-schedule, packed-stage-fragment, scalar-expression-body and scalar-region-lower | D1 moves body construction to GPU. First extract semantic checks also used by the frontend. Split mixed scheduling from promotion in structured-control-route. |
| GPU dependencies in CPU code | `compiler/backend/cpu/{aot,codegen,csimd}.clj` share gpu.c-emit. `ir/segop.clj:18` loads runtime.hardware, which can require CUDA, ZE and OpenCL at lines 230, 279, 328. | C2 shares the C expression emitter in compiler. Give compilation a descriptor. Load device discovery only in the corresponding runtime. Move normalized-device AD integration to the GPU side. |
| Validators depend on scheduling | `ir/emitted_parallel_equation.clj:13–18` imports six passes. `ir/emitted_parallel_program.clj:18` imports scheduled-equation-graph. | D1 isolates deterministic verification of a concrete schedule from choosing that schedule. Preserve independent checks for altered evidence. |
| GPU reaches into state | `gpu/compiled.clj:2090` and `gpu/storage_representation.clj:25` call runtime.numerical-content | Extract the small content addressing primitive or move the consuming evidence functions to state. Keep the driver independent of persistence. |

## Actual data flow

The V numbers denote responsibilities. They do not describe a strict sequence.

1. **V2/V3 with V7.** `compiler/equation_first.clj:666–754` runs shared frontend passes,
   promotes TypedSOAC into a typed ParallelProgram and retains an InvocationPlan. See
   `structured_control_route.clj:761`. Its public arguments, allocation, shape, scalar and
   alias steps are needed before emission. The source-free `compile-typed` entry converges
   on the same `compile-semantic`.
2. **V4/V5/V6.** `structured_control_route.clj:1270` schedules by equation. Host equations
   remain on the host. Loops preserve iteration structure. Ordinary numerical equations
   go through SegOp lowering. Segmented weighted reductions have their own scheduling
   branch. KernelGraph already expresses buffers and ordering before C-family emission.
   Preserve that topology when replacing scheduled operations with artifacts. Preserve
   equation-specific consent to reassociation or approximation before selecting among
   ABI-compatible candidates (`ir/emitted_equation_dispatch.clj`, `ir/kernel_dispatch.clj`).
3. **V7 + emitted program → V8.** `equation_first.clj:756` specializes the invocation and
   calls invocation-link. Keep one typed program and its public argument mapping. The bound
   plan may carry mutable host arrays or memory segments as node sources
   (`ir/link_plan.clj:252`). Cache the template separately. Revalidate borrowed inputs
   and mutable state at binding. A shape match gives no lifetime authority.
4. **V9.** `gpu/compiled.clj:1204,1270` separates lowering from live instantiation. Both
   the default **resident descriptor** and explicit **equation-first** routes converge
   on gpu.link. A successful Compiled invocation alone does not identify the compiler.
   Record the route and declines with every parity result.

## What to retire and what to preserve

* **Retire the return to markers.** `compiled.clj:734–761` invokes compile-gpu-program
  and resident-plan. `pipeline.clj:2003–2257` extracts descriptor steps. Some typed
  programs even project back to the marker ABI via resident-program-projection. Move
  the parameter typing currently reused from opencl-pass and the shared frontend out
  first. Remove the projection, marker extraction and descriptor conversion together
  after the last client moves. A failed typed compile must stay visible.
* **Unify resource ownership.** LinkPlan admits descriptor, program and graph instances.
  `gpu/link.clj:279–480` uses session binding and PreparedParallelProgram callbacks,
  including a static recording path. Preserve host-repeated loops, imported buffers,
  init-only work and per-operation completion. A single owner allocates once per
  **allocation ID** (`gpu/link.clj:88`), with checked node views. Distinct nodes can alias.
  Submission order alone cannot justify temporary reuse across outstanding events.
* **Keep ordered execution as a separate question.** The private
  `prepare-ordered-equation-first` in `gpu/compiled.clj:1046` is called only from tests
  in the audited tree. Its execution path acquires successive stages during invocation
  (`gpu/link.clj:1220–1331`). Preserve failure-order tests. Require either explicit
  stage boundaries validated before each acquisition or a decline for programs that
  cannot be bound eagerly. Do not port a second executor on speculation.
* **Specify teardown before D2.** Check that a pending launch keeps its buffers alive,
  a held output prevents overwrite, imported storage survives close, and an uncertain
  completion cannot trigger release or duplicate submission. Model these transitions
  against a fake driver and inject failure after each acquisition. Keep the CUDA
  handoff probe as a separate hardware check. Test close and reopen in one JVM.

## Downstream retirement gates

Use explicit typed selection while comparing with the 0.2 reference. Test the following
pretrained-rstr paths separately before retiring the descriptor route.

| Caller under src/pretrained | Existing dependency and acceptance case |
|---|---|
| `arch/modernbert_gpu.clj:53,89`, `decision/laya_gpu.clj:175` | Public lower/compose without compiler selection. Verify packed layer connections, final normalization and head outputs on the typed route. |
| `decoder_gpu.clj:402,646`, `continuation/block_transfer.clj:41,156` | Descriptor compilation and linked execution over shared external buffers. Verify one block, then token logits, partial transfers and caller ownership. |
| `continuation/paged_decoder.clj:179–300`, `paged_append.clj`, `paged_attention.clj` | Direct allocation, scheduling routes and graph composition. Preserve append-before-read visibility, sibling snapshot isolation and release order. |
| `asr/qwen3_asr.clj:471–524` | Direct descriptor, session, step binding and recording. Decoder parity alone cannot retire this caller. |

The separate finetune source pinned by `test/raster/acceptance/finetune_chain.clj` was
unavailable here. Its recorded source selection and actual training parity remain distinct
checks. No downstream model execution or performance claims are implied by this audit.

## Follow-up from the reduction and checkpoint review

The reference revision for this comparison is `676ac1f2`. Preserve these
tests as design inputs when replacing the corresponding implementations.

* [Cooperative segment folds](../../src/raster/compiler/passes/parallel/segfoldmap_body.clj)
  include multiple folds and a row epilogue. The new device scheduler covers
  rectangular reductions with independent mapped points. Test irregular
  lengths, mixed dependent folds and cooperative epilogues separately. Keep
  empty lanes absent, including when the value type has a signed zero.
* [Register tiles](../../src/raster/compiler/passes/parallel/register_tiled_body.clj)
  separate contiguous physical loads from canonical shared layout. Preserve
  transposed reads, mixed precision, register costs including widened values,
  guarded tails and bank traffic when topology is known. The new search
  currently explores invariant reads along one ordered fold.
* [Attention device cases](../../test/raster/gpu/attention_device_test.clj)
  include an empty query segment between two live sequences. Vary physical
  routing independently of logical visibility. Share a score across value
  components and specify the merge order for bounded history tiles before
  comparing with prefill and cached decode.
* [Diffusion](tensors.md#9-order-of-work) now measures pool capacities.
  Compare future checkpoint placement against both replay work and peak
  in-use bytes. A lower live peak alone does not return memory to the driver.
