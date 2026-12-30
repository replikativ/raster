# Precision, checkpoint import and frozen weights

These are migration requirements for C1–D5. The evidence below runs on the
inherited stack. The [isolated checked array experiment](checked-array.md#fp32-and-frozen-inputs)
supports ordered Float and Double arithmetic separately. Its CPU projection consumes
F16, BF16 and signed Q8 training rows directly in the forward and backward
passes. The [downstream checks](downstream.md) add a mapped CPU
projection with LoRA and an OpenCL base projection with scoped resident
weights. The [resident MLP check](downstream.md#resident-mlp-training) exercises
CUDA training on the new scope path. Canonical GGML blocks, asynchronous execution and full model
tests remain open.

## Contracts to establish during C1–C3

* **Logical program.** Import type and method facts once from TypedClojure
  and V1 dispatch. Preserve shape, axis order, scalar results, explicit casts,
  rounding points and reduction order. A scalar method returning half may
  round after every operation. Widening an entire expression changes it.
* **Numerical policy.** Specify decode, operand, product, accumulation,
  output, cotangent and optimizer state precision independently where they
  differ. Start with F16 or BF16 storage decoded to FP32 and FP32 accumulation.
  Test FP32 master weights for trainable parameters. Quantizing activations,
  contracting multiply-add, reassociating a sum or rounding a scale needs
  permission from the program's numerical policy. Hardware availability
  alone grants none of these.
* **External representation.** Record source identity, tensor name, shape,
  axis mapping, encoding revision, byte range and any tied weights.
  pretrained-rstr owns checkpoint readers, model configuration and roles.
  Keep block codecs and their scalar reference semantics in raster-dl.
  Lower their operations into ordinary compiler IR. Keep core usable without
  model readers, a device driver or a list of supported model families.
* **Physical plan.** Give each buffer its own extent, alignment, strides,
  element format, padding, lifetime and version. Validate all planes together.
  Charge actual bytes including scales, metadata, padding, temporary copies
  and staging to their respective memory budgets. Distinguish a shared base
  from private per-batch data. Retain every plane through the last asynchronous
  use or delayed pullback. Reject replay after any required version changes.

A **repack** must preserve decoded values under the declared codec. A
**requantization** changes the model and needs an explicit policy and its own
error measurement. Cache packed data by source content, tensor and slice,
logical transform, numerical policy, codec and layout revision, and target
constraints. Include model configuration and alias relationships in model
identity. Replacing a shard or a scale must invalidate dependent artifacts.

## Encoded inputs in immutable scopes

An immutable device scope accepts `:input-storage`, a map from root
argument names to [physical record layouts](../../modules/raster-compiler/src/raster/compiler/ir/input_storage.clj).
Omitting an input preserves dense storage. Bind an encoded argument
with `(device/put-encoded gpu encoding bytes)`. A handle keeps the
layout and its physical byte length. Fetch returns the raw bytes.
A layout mismatch is an error even for identical byte counts. Returning
an encoded root forks its read lease and preserves the encoding.

| Physical record | Logical read at linear offset i |
|---|---|
| `{:kind :bf16}` | Read the little-endian 16 bits at 2i, shift left by 16, reinterpret as FP32 |
| `{:kind :scaled-int8 :block n}` | In record floor(i/n), read one little-endian FP32 scale followed by n signed octets. Multiply the scale by coefficient i mod n in FP32. |

These records require concrete nonscalar FP32 inputs. Each row must
contain whole records. A transpose changes the logical index into the
original row-major plane. It never changes which scale a coefficient
uses. Byte loads avoid alignment assumptions on the scale. The device
emitter currently supports these reads on CUDA. There are no implicit
conversions, padding, model-specific names or writes into encoded
planes. The checkpoint client selects the representation and owns any
lossy conversion. The compiler cannot infer a file codec from the shape.

After differentiation and lexical linking, `scope/prepare` propagates
each root representation through aliases. Its fourth argument and the
fifth argument of `scope/verify!` are the same root encoding map. Each
distinct input ABI gets its own module. Ordered execution, automatic
fallback and graph replay preserve that choice. Workspace checks and
reservations use physical spans. The logical FP32 program can use the
same frozen value in forward and transposed derivative contractions.
Asking for a derivative with respect to a decoded logical input would
give an FP32 cotangent. There is no derivative through packing or rounding.
The training client requests gradients only for activations and adapters.

## Inherited evidence to preserve

| Existing path | Contract |
|---|---|
| [Float16](../../src/raster/types/float16.clj) | Short bits in a defvalue, JDK conversion, widened scalar arithmetic and half rounding. Test promotion with integers, Float and Double. |
| [GGML](../../src/raster/quant/ggml.clj) | Canonical Q8_0 and Q5_0 use 34 and 22 bytes per 32 values. Q4_K and Q6_K use 144 and 210 bytes per 256. Preserve Q8_K activation blocks and reference dot products too. |
| [CPU](../../src/raster/compiler/backend/cpu/quant.clj) | Q8 uses unsigned offset 128 and a Float scale derived from the signed extremum. Q4 pairs nibbles across half-blocks with offset 8. |
| [Device packs](../../src/raster/quant/pack.clj) | Signed Q8 packs four bytes per little-endian word with separate Float scales. Q4_K uses wp, da, db, aq and bq with row padding. |
| [Frozen training](../../src/raster/quant/train.clj) | Signed Q8 bytes and Float scales per row per 32 columns. The fixture checks equivalence with unpacked signed words. |

For example, 32 Q8 weights in canonical storage take 34 bytes including
the half scale. The signed training representation takes 36 bytes before
alignment. A label like Q8_0 cannot select a compatible decoder. The CPU
offset quantizer also uses a different scale rule from the signed training
quantizer. A byte shuffle alone cannot generally reproduce its quantization.

## Acceptance order

1. **C1–C3 — FP32 and conversion boundaries.** Compare the scalar evaluator,
   JVM emission, ordered JVP and VJP across cancellation, overflow, signed
   zero and subnormals. Exercise storage budgets on either side of a replay
   decision using real element widths. Test Float16 registration in both
   namespace load orders (see [core audit](core-audit.md)), record fallback
   and Valhalla. Keep BF16 distinct. The bits 0x3c00 decode to 1 in F16
   and 1/128 in BF16. Establish conversion before native half arithmetic.
2. **C2/D1 — one projection, several layouts.** Start with
   Y = X · decode(W)ᵀ. Compare dense FP32, half storage, signed Q8 and
   canonical Q8_0, then Q4_K and remaining codecs. Check byte equality
   against the pinned llama.cpp fixtures, decoded values after repacking
   and output against the same decoded weights. Report loss against the
   original FP32 weights separately. Exercise widths 31/32/33 and
   255/256/257 with multiple rows. Require explicit per-row padding or a
   decline. Never discard a tail or join blocks across rows.
   Expose unpack, widening dot, offset correction, scale and reduction to
   the passes. Fuse decode into the consumer when legal. Select vector or
   packed instructions from device facts and measurements. Verify ranges,
   rounding and tails before selecting a schedule.
3. **D2/D3 — resident execution.** Prove a second call with changed inputs
   reuses the packed base. Count upload bytes, peak live storage and scratch.
   Check that no full dense weight is materialized on the packed path.
   Exercise early release, stale scales, failed uploads and forked KV state.
   Measure cold import, repack and warm execution separately.
4. **D4 — pretrained-rstr.** Pin a tiny local safetensors checkpoint and run
   against the candidate modules explicitly. Check eager and lazy decoding,
   sharded indexing, tied embeddings, transposes and tensor roles. Test
   malformed offsets, unsupported types and oversized ranges before allocation.
   The inherited reader expands to float arrays, which can lose integer
   information. Require exact integer handling or decline for index tensors.
   Compare one block's hidden values and logits before checking Gemma token
   IDs with contiguous and paged KV. Include cache identity and bounded
   streaming tests. Codec fixtures alone establish no GGUF file import.
5. **D5 — frozen-base training.** For Y = X·Wᵀ + α·(X·Aᵀ)·Bᵀ with decoded
   frozen W, propagate the base contribution dY·W to dX and differentiate
   the adapter branch for dX, dA and dB. Produce no code or scale gradients.
   Compare finite differences, the independent CPU training fixture and
   resident updates on changed batches. Check clipping, optimizer state,
   checkpoint resume and byte-identical frozen planes. Repeat with actual
   finetune-rstr adapter targets and scaling once pinned. A Q8 LoRA test
   establishes neither NF4 nor double quantization support.

## Reproduce the inherited baseline

From the repository root with JDK 25, Clojure CLI and OpenBLAS available,
run `design/v0.3/check-weights`. Set `RASTER_OPENBLAS` to the library path
if needed and put its dependencies on the loader path. Set `PRETRAINED_RSTR`
to override the sibling checkout. The script uses its reader source directly
and creates a temporary checkpoint. It downloads no weights.

At Raster fa33a8e0 and pretrained-rstr 98bad4d the three probes and inherited
GGML, packing and training tests passed (20 tests, 769 assertions). They
exercise all 65,536 half bit patterns with NaNs checked by classification,
mixed scalar operations, both safetensors readers and four Q8 representations.
This CPU run includes the frozen LoRA optimization test. Device execution,
a real decoder checkpoint and finetune-rstr remain separate gates.

Relevant downstream entry points are pretrained.safetensors, pretrained.decoder,
pretrained.decoder-gpu and pretrained.arch.qwen3-moe. The development runner
pretrained.laya-benchmark imports finetune.decision.adapters.laya from a
separate checkout. Keep the production reader independent of that dependency.
