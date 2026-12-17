# Raster 0.3 promotion review, 2026-12-16

Reviewed local baseline `0ad29321` against the inherited compiler and the
[phase plan](spec_03.md). The fixes described below follow that baseline.
A pass qualifies for extraction when it has a documented input and output,
a checked failure path, independent semantic tests and an isolated classpath.
An application qualifies for migration only after it runs through the public
entry point on those modules.

The [checked array experiment](checked-array.md) now connects ordinary
functional methods to V1, ordered AD and native CPU execution on the
isolated classpath. Public integration remains open.

## Where the rebuild stands

| Phase | Evidence | Open gate |
| --- | --- | --- |
| A, baseline | Pinned comparison tree and porting ledger | Resolve remaining dispositions and repeat the G2 performance comparison on the load-checked build |
| B, language | Isolated core with dispatch, lexical slots, loops and checked guards | Move frontend import and linking out of the experiments, split oversized units and check the SCI surface |
| C, compiler and AD | Isolated pass infrastructure, ordered IR, forward and reverse differentiation, checkpoint planning, lifetimes and workgroup analysis | Promote the isolated source-to-CPU experiment and validate the public API |
| D, devices and applications | C and OpenCL differential probes, CUDA launch experiments and a tested ownership model | Connect delayed pullbacks to actual resident storage, then test the decoder, fine-tuning and simulation |
| E, scheduling | Local candidate measurements and hardware contracts | Gather complete device facts, validate placement and measure transfers before multi-device search |

The broadest operator tests still start at ordered IR. The earlier bridge in
[joint.clj](joint.clj) covers a narrow straight-line Double map. It cannot
establish that the same programs can be expressed through ordinary Raster
functions. The [combined inspector](joint_schedule.clj) still imports the
inherited catalogue. Its planning dependencies reach the legacy frontend,
and the SOAC comparison harness also uses the old optimizer as an oracle.
Keep those dependencies in the experiments.

## Findings from this review

* A shared sum in a four-element FP64 square needed 64 bytes under retention.
  Recomputing the sum from immutable inputs admits the same result at 32 bytes.
  The inspector now retries eligible shared expressions after a budget refusal.
* Inspection admitted a 257-node graph and a nonfinite loop literal that source
  emission rejected. Inspection and emission now share those static checks.
  The interpreter remains available for nonfinite literals.
* A total workgroup limit alone allowed widths of 32 and 128 on a simulated
  device with an axis limit of 16. Candidate selection and launch now intersect
  supplied constraints. The inherited OpenCL probe still lacks complete axis,
  local memory and per-kernel facts. Missing evidence limits what the inspector
  can guarantee. Retain the inherited geometry, dispatch and link checks as
  parity requirements when moving the runtime.

Run `bin/check-ports` for module isolation and `design/v0.3/check-joint test`
for the combined reference and target checks. Use `design/v0.3/check-joint trees`
for device measurements. Timings depend on the local driver and hardware.

## Acceptance sequence

The isolated array path now covers steps 1–3 for the tested FP64 fragment,
including composed methods and shared intermediates. Step 4 has a logical
split, native CPU differential tests and an experimental [OpenCL executor](resident-model.md#delayed-ordered-gradients-on-opencl)
with versioned leases and replay. External ownership and asynchronous
event retirement remain open.

1. Start with a user-defined squared loss over two inputs, then a nonlinear
   scan whose reverse pass crosses a memory budget. Use the functional
   combinators directly. Loop recognition can be tested separately.
2. Import TypedClojure facts once, resolve dispatch through V1 and lower to
   ordered V2. Exercise a changed method root and an unsupported call.
   Invalidate stale assumptions and return an explicit decline where needed.
3. Compile the primal, JVP and VJP on CPU without the repository root on the
   classpath. Compare values and derivatives with independent references.
   Require the same results on both sides of the storage budget transition.
4. Extract reusable planning facts independently of the catalogue, device
   measurement and source emission. Make residual identities, borrowed inputs,
   ordered seeds and replay permissions explicit before buffer assignment.
   Compare delayed and combined derivatives and test stale inputs, uncertain
   completion and teardown against the [resident model](resident-model.md).

Keep one differentiation path when promoting this work. The resident experiment
shares a physical layout between the earlier derivative graph and ordered
pullbacks. Retire the earlier adapter after application parity tests. For Foerster, also require Float32,
division, log and ordered repeated-index accumulation. The [migration
gates](compiler-passes.md#remaining-migration-gates-from-the-inherited-compiler-review)
record the numerical counterexamples.
