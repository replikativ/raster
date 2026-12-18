# Linearization and resident GPU values

B2 and D design experiment, following the [AD audit](ad-audit.md) and
[GPU audit](gpu-audit.md). Two independent oracles, no public compiler switch.

## What should cross the boundary?

The derivative of a program at a point depends on **values at that point**.
For y = x² the transpose reads x, even when the forward output y is retained.
Recovering x from y loses its sign. A logical use of x does not require a
new allocation if the original version remains available.

| Invocation | Required evidence | Legal implementation |
| --- | --- | --- |
| Joint value and VJP | Seed ready, no intervening observer, immutable inputs, legal lane order | Share the lane input and fuse both results |
| Delayed VJP, stable input | Enforceable read lease through all transposes | Borrow the input version across kernels |
| Delayed VJP, mutable input | No such lease, mutation or new upload allowed | Save the old version, or fork storage on write |
| Nonlinear recurrence | Exact dynamic sequence of required carries | Save, or recompute from pinned checkpoints under a verified replay policy |
| Additive recurrence with carry-independent derivative | No live coefficient depends on the carry | Omit the primal carry tape, still account for control and other coefficients |

These choices are independent of whether the JVM inlines a call. Early
scheduling can destroy information needed for the decision. Preserve the
unscheduled region, use identities and selected methods through differentiation.

## Checked scalar evidence

[checked_ad.clj](checked_ad.clj) instruments calls in the existing V1
interpreter. The original interpreter owns branches, blocks and simultaneous
loop transitions. Each dynamic arithmetic result receives its own ID.
The test uses exact Double add/multiply witnesses, two passive Long operations
and the checked Float/Double ABI adapters. Unknown sites decline before
evaluation. This closed set is for the oracle only.

One linearization supports both push and pull. Fan-out retains repeated
edges, each conversion projects to the destination tangent carrier on push
and the source carrier on pull. This is the conventional floating AD
approximation, not the mathematical derivative of rounding. An absent
cotangent skips work. A present zero can multiply infinity and yield NaN.
Dead linear rows are removed after the strict primal executes.

In a 1,000-step sum, no primal coefficients survive. The oracle still stores
1,000 linear rows. For a := a² + x, each executed step saves one value of a,
including when two successive values compare equal. It shares the value
between both product edges. This measures logical demand, not total heap
use. The dynamic trace is a test oracle, unsuitable as a GPU loop lowering.
Production AD should derive a structured loop once, describe its residuals
per iteration and keep the original trip and exit semantics.

## Linear program and transpose

[checked_linear.clj](checked_linear.clj) gives push and pull one executable
language. Linearization returns the primal value, the saved primal values,
a program and a delayed transpose. A pull builds the transpose once per
linearization. The same program can run with different saved values when
the complete linear structure agrees. Two calls of the same method can
take different branches or trip counts. Signature equality alone is
insufficient for reuse.

* Inputs define unique tangent IDs. Outputs select IDs, including repeated
  selections, or explicitly have no contribution. Ports carry Float or
  Double. The checked frontend still produces one scalar output.
* A row defines a fresh ID with an ordered nonempty list of weighted uses
  of earlier IDs. Each coefficient is identity, a floating literal or a
  read of a typed primal residual. A residual ID never names a tangent.
  The validator checks both namespaces independently.
* Transposition starts with one seed per output occurrence in port order.
  Visit rows backwards. Gather the pending contributions for this result
  into one row, then append a weighted use of that row to each operand's
  pending list in operand order. Finish at the original inputs. An unused
  input receives an absent result. The original program and its transpose
  share a residual signature. Neither determines a storage location.
* Execution skips absent contributions and rounds each live contribution
  and addition to the destination carrier. There is no implicit leading
  positive zero. Reassociation, deduplication and zero elimination would
  change observable results. Push materializes a typed zero at a passive
  scalar result. Pull retains absence for unused inputs.

The [Ansatz model](../../verified/linear_proofs.clj) checks two local laws
over integers. For a row with tangent a·u + b·v and seed s, moving the row
across the pairing adds a·s and b·s to **existing** input adjoints.
For a repeated input, both contributions go to the same accumulator.
These laws specify the algebraic step. They do not establish an IEEE
identity, prove the traversal or verify a backend. The script compares
2,430 small exact cases against the executable definitions. Run at the
repository root with JDK 25.

```sh
clojure -Srepro -J-Xss16m -J-Xmx2g -J-XX:ActiveProcessorCount=4 \
  -Sdeps '{:paths ["verified" "design/v0.3" "modules/raster-core/src"]
           :deps {org.replikativ/ansatz {:mvn/version "0.2.686"}}}' \
  -M verified/linear_proofs.clj
```

## Structured loop experiment

[checked_loop.clj](checked_loop.clj) stages a linear program for each
executed path through a loop body and each distinct incoming layout of
active values. It annotates entry, backedges and returns with observation
calls. V1 still executes the checked primal once, including strict unused
calls, conditionals and simultaneous updates. The observers never change
the operands of a transition. Unsupported shapes decline. There is no
automatic retry after executing any primal work.

A layout maps each active lexical slot to a representative. For example,
in `a := a² + x` starting at x, the first multiplication and the direct
use of x all contribute to the same input. On the next trip the carry
has a separate identity. Passing the original x and a as two independent
ports on the first trip could regroup floating additions in the transpose.
The layout tracks identity through copies, permutations and resets. It
never compares floating values. Each distinct output becomes one port,
ordered by first destination, and the next segment consumes those ports
in that order.

The schedule records consecutive uses of a segment as a run. Each run
stores a count, invariant coefficients once and one frame per use only
when there are varying residuals. Push walks runs and frames in order.
Pull walks both backwards with a delayed transpose per segment. The
same push and pull interface accepts either representation. No derivative
action reexecutes the primal or reads the current method table.

* At 10 and 10,000 steps, the additive test has the same four programs
  (entry, initially shared input, steady state, exit). Only the count
  changes. There are no coefficient frames.
* Squaring that sum at the exit saves one coefficient. The recurrence
  with a square on every step saves one per iteration.
* A changing path or layout can require a run on every iteration.
  Residual pruning is local to the segment. A future overwrite can make
  a whole carry dead, and the experiment can still record it.

Scope is a single top-level loop with branching, straight-line initializers
and exits, and the same checked primitive rules as the trace oracle.
Nested loops, scoped blocks and general recursion remain open. The cache
lives for one primal invocation. This is an executable specification for
structured lowering, with interpreter and allocation costs still present.
A backend should preserve the loop and lower its transitions directly.

## Storage and runtime contract proposed for the port

1. AD supplies value IDs, dynamic instances, derivative consumers, numerical
   precision and any evidence permitting recomputation. A result that
   escapes as a callable pullback is a future reader, even before submission.
2. Typed fusion consumes that demand and the available outputs and seeds.
   Establish same-index access, alias freedom, compatible domains, ordering
   of possible traps, and numerical policy. A residual may become a lane
   local, borrowed value or saved result. Keep an unfused legal candidate.
3. Placement maps outstanding versions to allocation IDs and byte ranges.
   Account for both saved bytes and borrowed storage kept alive, including
   cross-device copies. A small view may pin a large allocation. Prefer
   measured schedules using launch cost, transfer bytes, register pressure,
   spills, occupancy and recomputation cost. Minimize time within a memory
   budget. A lower launch count alone cannot establish optimality.
4. Execution binds those ranges to a runtime generation. An overlapping
   write needs a different version or proof that every previous reader has
   finished and no callable or external lease remains. Physical reuse on
   another stream needs a completion dependency. Releasing a pullback stops
   new uses but cannot retire already submitted work. Uncertain completion
   prevents reuse. Apply the same rule to transfers and remote readers.

Preserve the checks in gpu/link_module.clj for dependency identity,
generation and overlapping writes. Its entry leases and the driver's
prepared-use tokens cover different lifetimes. The eventual LinkPlan
executor needs both. Test release during submission, repeated seeds,
forked views, partial overlap, stale generations and failed completion
before moving the public runtime. Do not infer safety from shape or reuse
a buffer simply because its last kernel has been submitted.

## CUDA differential experiment

[cuda_ad.clj](cuda_ad.clj) starts from the inherited normalized V2 square
map fixture. Its primal produces y and a saved copy of x. Its transpose
takes a seed and that copy. The split test overwrites x in device memory
with 99 after each primal and invokes the pullback twice, checking that
both results still use the old input and that y survives. It never reads
the residual back to the host.

For the joint test the seed is ready and the input is private to the
invocation. Merely joining the original equations left two kernels in
the exploratory run. Vertical fusion requires a single producer result.
Here the second result is literally the lane input, proven by the typed
lambda. The test removes this redundant result, substitutes the original
input ID in the transpose, and keeps the input's original ownership.
The existing typed horizontal fusion pass then combines independent maps.
The fixture-specific adapter is an experiment, not a general alias rewrite.
The emitted argument order differed from the logical output order. Bind
by value ID and check the physical ABI before launch.

This uses the CUDA transport directly in a fresh JDK 25 process. The
checked scalar oracle is separate. It does not generate these GPU kernels.
The probe waits for completion on each replay. It does not exercise async
overlap, the public Compiled route, native CUDA Graph capture, runtime
shutdown or automatic scheduling. Fresh-process cleanup checks child leases.

### Observed results

On the RTX 3080 Ti, 513 Float lanes crossed two 256-thread boundaries.
Two split primals and four delayed transposes passed with 2,052 residual
bytes per primal. Four joint invocations passed with one horizontal fusion,
one emitted kernel and no separate residual buffer. Both paths used the
same two inputs and two seeds. The child lease count returned to zero.
These are buffer sizes and correctness observations, not timings or total
device memory measurements. The independent checked suites passed 21 tests
with 401 assertions and four AD tests with 124 assertions on JDK 25.

### Reproduce

Run from the repository root with the JDK and shell function in
[Phase A](phase-a.md#running-the-probes). The CUDA toolkit path below
is specific to the comparison host.

```sh
(cd modules/raster-core && clojure -Srepro -M:test -n raster.compiler.core.checked-jvm-test)
bin/core-with-checker ../../design/v0.3/checked_ad_cases.clj
export CUDA_HOME="$HOME/opt/raster-ref/jax/lib/python3.12/site-packages/nvidia/cu13"
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
raster_probe "$ref" design/v0.3/cuda_ad.clj
```

### JVM cross-check for simultaneous loop updates

Run the isolated experiment from modules/raster-core with
`clojure -Srepro -J-Xmx2500m -J-Xss8m -M ../../design/v0.3/checked_ad_cases.clj`.
The JDK 25 suite includes 64 generated programs compared with independently
propagated dense matrix columns. The experiment exercises the resolved
interpreter, its emitted JVM implementation and ordinary Raster calls.

The coupled recurrence starts with x = a and y = b, then advances both
to (x × y + a, x), using the old values. Thirty seeded cases include
negative, zero and positive trip counts through 23 iterations. Directional
finite differences check the forward derivative. The inner product with
the reverse derivative checks the transpose. A second primal with
different inputs runs before a repeated pull on the first linearization.
An inactive input has no contribution, which stays distinct from a
numerical zero seed.

For an additive recurrence with a squared exit, the two edges of the
square need one saved final coefficient, even after 1,000 iterations.
This counts saved scalar values. The trace oracle builds linear rows
per executed operation. The structured experiment above reuses the linear
programs.

### Allocation probe

Run [checked_loop_alloc.clj](checked_loop_alloc.clj) in place of the cases
script above. HotSpot 25, 1,000 steps at x = 0.125, calling-thread allocated
bytes per invocation, median of seven after six warmups. Both paths reuse
prepared evaluators. Linearization includes the primal. The repeated pull
excludes initial transposition. These counts include temporaries and say
nothing about elapsed time or peak live memory.

| Loop | Representation | Linearize | Repeated pull |
| --- | --- | ---: | ---: |
| Sum | Trace | 11,988,296 | 547,280 |
| Sum | Structured | 5,491,816 | 2,520,872 |
| Squared carry plus x | Trace | 19,913,744 | 1,537,744 |
| Squared carry plus x | Structured | 7,674,128 | 3,282,696 |

The structured representation reduces construction allocation in both
examples. Repeated pulls allocate more. The interpreter still passes
vectors through checked segment boundaries and creates fresh environments
per iteration. The next lowering should keep the state in typed loop
locals across segment applications and measure this cost again.

## Typed loops on OpenCL and native C

[checked_loop_c.clj](checked_loop_c.clj) lowers a batch of equal derivative
schedules to one C-family body. Each GPU work-item or CPU iteration owns
one lane. Each run becomes a typed loop. A single transition can change
the signature. Repeated transitions must feed the same ordered carriers
back to their inputs. Their counts are checked int32 arguments. Changing
a repeat count while keeping the run structure reuses the source. No
primal values, seed values or residuals are embedded in it.

The [old OpenCL emitter](../../src/raster/compiler/backend/gpu/c_emit.clj)
stages every recur operand in a temporary of the declared destination
type. [Wasm](../../src/raster/compiler/backend/wasm/emit.clj) stacks the
coerced values and writes locals in reverse order. Both implement the
same simultaneous update. Here each output has a typed temporary and a
presence flag, and all outputs are assigned before feedback. This also
protects slot swaps. The inherited [CPU backend](../../src/raster/compiler/backend/cpu/codegen.clj)
shares its expression emitter with OpenCL. We reuse its compiler, cache
and ordinary Panama invocation and the existing OpenCL ABI and runtime.
The derivative body consumes checked rows directly. It needs no second
pass over user syntax or numerical method selection.

The [old reverse pass](../../src/raster/ad/reverse.clj) can avoid the
carry tape for additive reductions by proving the term replayable and
regenerating it. This experiment avoids replay altogether. The primal
has already executed on the host. Adjoint updates consume only recorded
coefficients, in reverse frame order for a pull. Residuals and seeds
travel as FP64 planes with adjacent lanes contiguous. Presence travels
in a separate plane for each port. Float destinations round each
contribution and addition, and both compilation paths disable contraction.
This transport requires FP64 even for Float ports.

### Reproduction and limits

Run the [device checks](checked_loop_device.clj) from the root in a fresh
process with JDK 25, Clang and an OpenCL GPU supporting cl_khr_fp64.
Set RASTER_CC to the Clang binary if it is outside PATH. Registrations
are released by arena. The inherited runtime reserves live context
teardown for process exit.

```sh
clojure -Srepro -J--enable-native-access=ALL-UNNAMED \
  -J--add-modules=jdk.incubator.vector -J-Xss8m -J-Xmx3g \
  -J-XX:ActiveProcessorCount=4 -M design/v0.3/checked_loop_device.clj
```

On a GeForce RTX 3080 Ti, driver 620.73.04, and native Clang 22,
nine batches (539 lanes total) matched trace derivatives for both pushes
and pulls on both targets. Compare carrier, absence and floating bits
with NaNs canonicalized. Include partial workgroups, signed zeros,
infinities, subnormals, repeated inputs, inactive results, changes of
control flow, empty loops and Float exits.

The single-lane sum pull used about 3 KB of calling-thread heap per
warm native invocation at 10, 1,000 and 10,000 steps. Measure 1,000 calls
after 1,000 warmups, including ordinary FFM staging of packed arrays.
Compilation, primal evaluation, packing, result decoding and native
memory are excluded. This establishes no end-to-end speedup. The GPU
test stages arrays for every launch and measures correctness only.

This probe accepts trusted schedules from checked-loop, up to 64 runs
per batch to bound source expansion. It rejects different paths or
lengths within a batch, missing frames, wrong carriers and oversized
counts before launch. Numbers of runs and port layouts are specialized.
There is no heterogeneous scheduling policy, device-resident primal,
checkpoint planner or automatic production path here. The next useful
comparison is a joint primal and pull with explicit ownership of each
saved coefficient, including delayed consumers that prevent fusion.
