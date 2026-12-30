# Inspectable compiler passes

This note records the proposed production architecture and the narrower
[working experiment](joint-ad.md). V1–V9 in [the specification](spec_03.md)
remain the product boundaries. A compiler pass can enrich facts about one
of these values without introducing a new language.

## Architecture

| Boundary | Authority | What remains open |
| --- | --- | --- |
| V1, checked program | TypedClojure evidence, resolved lexical slots, selected methods and guards | Inlining, differentiation, representation |
| V2, functional array equations | TypedSOAC with ordered scalar regions, numerical contracts, shapes, effects and explicit uses | Fusion, transposition, checkpointing |
| V3–V4, parallel plan | Dependence analysis, iteration domains, partitioning and required synchronization | Mapping to physical devices and local memory |
| Storage and V7 invocation | Live logical versions, views, input contracts, leases, transfers and buffer assignments | Choice among compatible physical plans |
| V5–V6, emission | Scheduled operations, kernel ABI, target limits, compiler flags | Compilation and linking for a particular target |
| V8–V9, execution | Bindings, run-time guards, completion evidence and ownership | Replanning the next safe invocation |

Use Pattern dialects for grammatical boundaries and rule selection. Use
ordinary functions for global dataflow, numeric legality and resource
analysis. Keep hardware measurements and speculative proposals outside
the semantic authority. AD consumes typed programs and produces typed
programs. It should not have its own buffer manager or backend.

The inherited [pipeline](../../src/raster/compiler/pipeline.clj) already
checks dialect arrows and provides diagnostics. Reuse that contract during
extraction. Its large namespace imports target implementations, which would
make it a poor dependency of the small standalone checker. Keep the pass
runner independent of those imports and supply the target at emission.

## Inspecting the schedule

The files `joint_*.clj`, `workgroup_probe.clj`, `ordered_probe.clj` and `opencl_training.clj` are experiments of
the first weeks, on the program language of that time and with its workgroup planner. They run at commit
`c660725a` and are not carried on. What replaces them is `passes/schedule` with its backends
(see below) and [the design for tensors](tensors.md).

The [inspection entry point](joint_schedule.clj) accepts a V2 program.
For a derivative, run the AD pass before inspection. The ordered branch
runs scan fusion and physical planning. The cooperative branch analyzes
the same original equations, because moving a map across a loop boundary
can change the proof needed for a parallel tree. Neither branch can
authorize reassociation. Inspection keeps the ordered alternative even
when a device is present. It performs no launches or timing.

```clojure
(require '[joint-schedule :as schedule]
         '[ordered-probe :as examples]
         '[raster.compiler.passes.reverse :as reverse-ad])

(def p (examples/loss 65))
(def choices
  (schedule/inspect p {:policy :reassociate
                       :device {:max-work-group-size 64 :local-mem-bytes 128}
                       :batch-size 2 :workspace-bytes 79}))
(get-in choices [:cooperative :candidates])
(get-in (schedule/inspect (reverse-ad/vjp p)) [:ordered :plan :array-bytes])
```

The example device has room for 16 FP64 lanes per group. Two problems
with five tiles each require 80 bytes of intermediate global storage.
That candidate is declined. A single group per problem requires no such
buffer. The target-independent workgroup pass analyzes the scalar region
once per search and shares the launch calculation with the device harness.
The catalogue adapter supplies hints only. Emission and invocation still
recheck against the program and the selected device.

On a private array budget refusal the ordered planner can retry a shared
addition or multiplication of immutable inputs. It reuses the lowered graph,
records the retry under the same retention or replay mode and keeps the
failed attempt for inspection. This is a bounded search. Inspection shares
the graph size, index count, private array and finite loop literal checks
with C-family emission. It does not guarantee driver acceptance.

The one-dimensional workgroup planner intersects supplied per-axis and
total width limits, checks the group count against the grid and accounts
for local memory separately from global workspace. Missing limits remain
unknown. See the [promotion review](promotion-review.md) for runtime gaps.

## What is implemented

The [seven passes](joint_passes.clj) currently cover planning between the
[joint array graph](joint.clj) and the [C-family emitter](joint_plan.clj).
These pass labels describe successive sets of facts about the same graph.
They are not the nine production values. The input adapter, AD,
optional TypedSOAC transformation, emission, benchmarking and driver
invocation remain explicit operations around the seven passes.

| Pass | Decision or evidence |
| --- | --- |
| check | Scopes, arities, input order, widths, projection bounds |
| uses | Reachable values and ordered pairs of consumer ID and operand position |
| fusion | Per-value reason for inlining, preserving or discarding a value |
| schedule | Feedback legality, materializations, direct results, checkpoint layout and work-items per problem |
| lifetimes | Inclusive intervals measured at the last actual reader after fusion |
| allocate | Reusable private slots, overlap check, checkpoint arena, scratch and feedback capacities |
| bind | Physical input planes, offsets and logical input/output extents |

### C1 extraction and rewrite boundaries

The standalone [pass runner](../../modules/raster-compiler/src/raster/compiler/pass.clj)
checks dialect arrows, unique pass names, availability of reads and ownership of
results once at pipeline construction. A pass receives just its reads and options.
Every returned fact conservatively depends on all reads. Replacing a fact requires
an explicit read and write. The runner removes all transitive dependents, even for
equal replacements. Newly produced evidence travels with the replacement.
Unrelated facts such as device limits survive. An invalidated read fails during
pipeline construction. Successful deltas are visible to an optional observer.
An observer that throws interrupts the caller. No results are cached across runs.

The [Pattern bridge](joint_soac.clj) uses the same runner. Export produces a
TypedSOAC program. Fusion produces a proposal. Verification imports the proposal
and compares ordered arithmetic before replacing the graph. The runner kills the
old program and proposal. Explicit before/after snapshots remain for inspection.
The bridge owns the semantic check. A dialect name alone establishes sequencing
only. Inspect the rewrite from the REPL with

```clojure
(require '[joint-soac :as bridge] '[joint-pass-cases :as examples])
(bridge/optimize (examples/offset-square)
                 #(prn (select-keys % [:pass :from :to :invalidates])))
```

The [dataflow analysis](../../modules/raster-compiler/src/raster/compiler/dataflow.clj)
uses an ordered operand projection of a checked pure region. It knows no operation
names. A backward pass moves inline reads to the final consumer and holds returned
values through the epilogue. The [scratch allocator](../../modules/raster-compiler/src/raster/compiler/storage.clj)
sweeps inclusive intervals with two private ordered indexes. Each expired slot
becomes available by capacity and slot ID. A separate forward check reserves
the destination and follows reads through inline operands to their current
physical owners. This catches stale reads even if the interval analysis was
wrong. The checker assumes a validated placement, disjoint external planes and
sequential execution. It cannot authorize in-place updates, views or asynchronous
reuse. Emission still re-plans from source and compares the proposal.

[check-storage.clj](check-storage.clj) compares exact slot choices and times the
old exhaustive search against the sweep. In one JDK 25 run with 2,048 definitions
and cyclic widths 1–32, median planning time for the allocation step fell from
36.5 to 2.1 ms with last reads 1,024 definitions later and from 3.0 to 2.6 ms
at distance two. This measures no generated code. See the script for reproduction.

### Disposition of inherited passes

| Existing implementation under src/raster/compiler | What to retain or change |
| --- | --- |
| pipeline, dialects | Retain checked sequencing and observable failures. Separate grammar checks from dependency tracking. Keep backend imports outside the runner. |
| passes/scalar/dce, cse | Preserve effects, mutation targets and lexical binding identity. Pure reachability covers only closed equations. Ordered value numbering currently verifies map proposals only. |
| passes/scalar/buffer_fuse, write/read fusion | Require version, alias and completion evidence before destructive reuse. See [resource counterexamples](resource-semantics.md). |
| passes/parallel/typed_soac_fusion, fusion_placement | Keep Pattern for local transformations. Separate checks of legality from prices for duplication, locality and recomputation. |
| passes/parallel/scheduled_equation_graph | Derive consumer indexes from the same ordered ports. Keep operand multiplicity through adjoint generation. |
| passes/parallel/segred_body, contraction_schedule | Carry axis order, tails, synchronization, layouts and tile constraints into V3–V4. Require a numerical policy for new reduction trees. Hardware-specific instructions belong in lowering. |

### Ordered TypedSOAC and differentiation

The standalone [Pattern dialect and interpreter](../../modules/raster-compiler/src/raster/compiler/ir/ordered.clj)
own the programs V2. Program facts name immutable values, each with a carrier and a shape of integers and sizes.
The validator checks the order of the bindings, the scope of regions and index expressions, effects,
aliases, carriers, arity and shapes. A region contains the operations of `ir/scalar-op`, literals, references to its
parameters, locals and a pure select. There is no method lookup in this IR. The frontend
must already have resolved the numerical operations.

* An equation is `(= id [results] (kind attrs [reads] (lambda [parameters] region)))`. Its axes have names and
  extents, `:axes` those that are mapped and `:over` those that are folded, the last one fastest. The
  matrix product is

  ```clojure
  (= e [c] (reduce {:axes [[i n] [j m]] :over [[l k]] :order :left :identities [0.0] :dtypes [:double]}
                   [[a [i l]] [b [l j]]]
                   (lambda [r x y] (region [(let-value p :double (raster.numeric/* x y))]
                                           [(raster.numeric/+ r p)]))))
  ```
* A read `[x [i (+ j 1)]]` has an index expression for each axis of the value x: an axis, a size, an integer, a sum, a
  difference, a product with one factor that is no number, or `(at table [e])`, an element of a value of positions.
  The validator proves that the element exists. `[x [(- i 1)] 0.0]` says instead what is outside. What a table gives is
  checked when the program runs, against the axis and against 2^31, so that no sum of places leaves the numbers of
  64 bits. The second check holds also where the read says what is outside.
  `[x []]` is a number, and an index expression alone is a position.
* The parameters of a region are the carries and then the reads. A consumer of the final value of a fold cannot be
  fused into that fold.
* `map` gives a row of results for each point of its axes. Over no axis it computes numbers. `reduce` gives the fold
  for each point of `:axes`. `scan` folds over one axis and gives a row for each step besides.
  `scatter-add` adds each number to the place `:to` of zeros, in the order of its axes.
* What reads through a table checks every index, also when nobody reads the result: simplification keeps the first
  equation that reads by it. The transpose of such a read is a `scatter-add`, and a second one counts
  the contributions. This distinguishes an element that nobody read from one that
  received an explicit zero, even before a nonfinite product.
* The interpreter and simplification cover the validated language. Forward mode has [presence and write restrictions](tensors.md#5-derivatives). Fusion puts a map into its only reader over any axes, and composes further only
  equations over one axis that read at their own place (`ir/line`, else the reason `:index-map`). The reverse pass takes them too, but for two
  cases (below). The JVM and C print [trees of loops](#loops-over-several-axes).
  CUDA takes the [independent mapped prefix](#device-schedules) of a checked tree.
* The flag of a `select` is a number, where zero means the last operand, or a
  comparison of two terms of one carrier: `(select (raster.numeric/< x y) a b)`.
  A comparison is no value: no name, row or port holds one. Its operands can
  have another carrier than the choice. No derivative passes through a flag.
* A `:long` is a position. A region compares positions, chooses between them and
  carries them, and does no arithmetic on them, no conversion and no
  comparison with a number of another carrier. Equations give positions to later
  ones, and a program takes and gives them. A position has no derivative: it
  has no tangent, and an output that is one takes no seed.
* A reduce with `:order :left` visits indices in increasing order. Each
  transition reads the same incoming tuple, then replaces all carries
  together. On an empty domain it returns its initial tuple unchanged.
  No associative law or neutral element is required. The inherited
  `reduce` requires a reassociation certificate, so ordered folds stay
  outside that optimizer.
* A scan can run left or right. The first k results are final carry
  scalars. Remaining results are vectors of per-step emissions, always
  written at their original indices. The lambda returns the k next
  carries and the emissions together, all computed before the update.
  An initial value is a number or a position, or an earlier scalar value ID.
* Output positions may repeat. For example the two partial derivatives
  of `(x+y)²` share a value. The legacy fusion adapter supplies distinct
  roots, restores the projection and checks the full ordered result.

The [forward pass](../../modules/raster-compiler/src/raster/compiler/passes/forward.clj)
maps a checked program back into the same dialect. Each scalar operation
produces named primal and tangent locals. Each loop carries both tuples.
Constant initial values have zero tangents. Dynamic initial values use
the tangent of the corresponding scalar port. Inputs and
outputs place all primal ports first and all tangent ports second. Applying
the pass again gives higher directional derivatives. Both the reference
interpreter and code generation use the same region traversal. No user form
is evaluated by the pass.

The [reverse pass](../../modules/raster-compiler/src/raster/compiler/passes/reverse.clj)
takes the same program and produces another checked program. Its input
ports are the primal inputs followed by a seed for each output that is a number.
By default the results are primal outputs followed by one cotangent per
input. For example, `(vjp p {:wrt '[scale offset]})` requests only the
two named gradients in that order. A forward pass marks equations that
may depend on the selected inputs. Passive observations remain available
as coefficients without requiring observation cotangent arrays. Requested
inputs with no contribution receive shape-correct zeros.

An equation has its pullback in one of two ways.

**From that of one point**, in [`transpose`](../../modules/raster-compiler/src/raster/compiler/passes/transpose.clj). This is the way of a map, of a fold
that adds up, of one that chooses, and of all equations over several axes. It takes the region at one
point, and solves the index map of each read for the points that read an element. This gives a `map`, a `reduce` over the free axes or a
`scatter-add` ([the rules](tensors.md#5-derivatives)). A number is an array without axes, so the cotangent of a captured scalar is a `reduce` over all of
them. It declines a fold with dependent steps over several folded axes (`:recurrence`), and a read with a number outside whose
map it does not solve (`:index-map`).

**As one loop from the end**, in `reverse`, for a recurrence over one axis at its own place. There a captured scalar's cotangent is a carry of the
reverse loop, and those of the arrays are its rows. One loop is less than the way above needs, which runs the recurrence first
and then reads its rows, and the checkpoint planner cuts such pairs of loops:

1. Trace the region once symbolically into scalar SSA. Close the live
   output set over incoming carry dependencies until it stops growing.
2. Transpose active arithmetic in reverse definition order. Slice the
   resulting region from its returned cotangents. The surviving reads
   identify primal arrays and exact incoming carries needed at each step.
3. Reuse a scan row that already emits the corresponding carry parameter.
   Otherwise append a row for that carry. No row is needed for an additive
   accumulator whose pullback never reads its primal state. A row that costs a
   call of a mathematical function is read again too, not computed again.
4. Run the transposed region as an oppositely directed scan. Seed the
   final carry cotangents, read row seeds at the original indices, and
   propagate the resulting initial cotangents to dynamic initial values.
   On an empty domain the carry cotangents pass through unchanged.

Each occurrence of a captured scalar adds up separately, in the order of the reverse loop for a recurrence and in ascending order otherwise. Repeated ports
combine in the order of the reads after that. A sum starts absent, which keeps a lone negative zero. The result is a program of the same
language, so it can be differentiated again. Activity is conservative across the results of a single equation. It
does not minimize all carry storage.

The set of possibly active results is an upper bound. At a loop boundary
an unobserved terminal state has no cotangent, even when an earlier
iteration needs one. Substituting a numeric zero can evaluate zero times
infinity and contaminate an observed derivative. For unconditional regions
with fixed carry demand, the compiler can represent activity statically.
Where demand varies, it threads presence flags, the numbers zero and one,
through the backward scan and preceding equations. The value beside a zero
flag may be any number and is read only under its flag. A sum of contributions
takes -0.0 for an absent one, which changes no other number, so the sum is a
fold by `+` and its flag a fold by `max`. Both are associative folds that a
parallel schedule can recognise; an output whose flag is zero is 0.0.

`max` and `min` give one of their operands, and the derivative is that of
this operand: the first one when it wins, at a tie and when it is NaN. A fold
that takes the greatest element gives one of its numbers too, or its initial
value. Its pullback needs no history. A second fold finds the position of the
element, by comparing each one with the result, and the cotangent goes there,
or to the initial value when that is the result. With the carry as the
first operand it is the first such element of the traversal. The second fold
therefore goes the other way and writes the position over at each match, so
that it is a choice whose steps compose, without permission. A fold is taken this way when its
step is one `max` or `min` of the carry and an element and it has no rows. Any
other fold with a choice has the pullback of its steps. Both give the same numbers,
which `reverse-test` compares with special values and an evaluator that follows
the operand.

The scalar `select` operation chooses a value by a nonzero flag. It is
pure, and every operation of a region is total. So a backend may compute both
arms or one; the JVM lowering skips a mathematical function that only the other
arm needs. Its derivative
follows only the selected operand. Presence flags cost extra storage when
needed. A supplied zero seed remains present, including for IEEE exceptional
arithmetic. The cooperative planner declines conditional regions.

This retains the old reverse pass's exact checkpoint requirement. Each
saved carry costs one FP64 value per iteration. Scalar intermediates are
recomputed from those inputs. A later schedule can replay
segments when those logical values do not fit in private memory. See the [transpose and
numerical checks](../../modules/raster-compiler/test/raster/compiler/passes/reverse_test.clj)
for mixed derivatives, repeated arguments, inactive carries and zero trips.

### Simplifying before composing

[`simplify`](../../modules/raster-compiler/src/raster/compiler/passes/simplify.clj)
runs before fusion. It removes what is known or read by nobody: a carry that
each step gives on as it got it is its initial value, so a fold whose carries
all are such is a map and does not wait for the previous step; a result that is
a literal or a captured scalar is put in where it is read; a `select` by a
literal flag is its arm. It computes no operation, reorders none and identifies
none with another, so no number changes, and 0.0 and -0.0 stay two. Reverse AD
needs it most: it writes the general rule with a flag for every contribution,
and most flags of a program are known.

Differentiate first and simplify then. Simplifying makes two uses of one captured
scalar one, and the pullback adds up the contributions of each use separately. So the
order of additions in a gradient changes when the program is simplified before, although
its own results do not.

### A map in its only reader

A map gives each element by a region without effects, so `y[e]` is that region at the place `e`. The
[fusion pass](../../modules/raster-compiler/src/raster/compiler/passes/fusion.clj) first puts each map where it is read, if this saves the array and computes
nothing twice:

* one equation reads the values of the map, at one place, and nobody else does: no output, no initial value, no index of a table;
* the place is another one at each point of the reader, so `y[i]` in a fold over i and l stays an array;
* a table that the map reads by keeps all its checks: the reader goes over the same axes.

The place may be any index expression. Where it may not exist, the reader has said what is outside, and a `select` by the place chooses between that number and the
element. `fusion/inspect` has these maps under `:inlined`. The gradient of the diffusion step, a chain of maps, becomes one stencil, and a stencil
with a border written with four calls of a helper goes from five equations to one, its gradient from 19 to 10.

What this leaves are equations that share loops without being one equation, as a product and a function of its result. That belongs to the
[schedule](tensors.md#6-schedules).

### Composing scan consumers

Functional combinators are the primary source of recurrence structure.
Recovering equivalent structure from imperative loops is a separate frontend
optimization for porting code. The [fusion pass](../../modules/raster-compiler/src/raster/compiler/passes/fusion.clj)
works on validated equations and needs no source pattern recognition.
The joint experiment runs it automatically before lowering. The inherited
public compiler and its combinator entry points are unchanged.

The placement pass considers a consumer at the latest loop that supplies
one of its array arguments. A map reads the row at the same index. A
downstream scan or reduction also needs the same traversal direction and
all its initial values available before that loop starts. In particular,
a loop seeded from the first loop's final state must wait. Pointwise maps
can follow either direction because the fragment excludes effects, traps
from user code and explicit index arithmetic. Opposite-direction scans
remain separate, including a backward scan that reads a forward tape.

Composition concatenates carry tuples in program order. Each old lambda
is interpreted over fresh scalar names. Intermediate row results are
reused as local values without re-evaluating their defining expressions.
Rows that escape the group remain results. The public output projection,
including repeated positions, is unchanged. No arithmetic is reassociated.
This is a greedy placement policy. It does not search over alternative
loop orders or merge independent scans horizontally.

The backend packs identical row references once when they name exactly
the same scalar binding. Literal equality would conflate signed zeros.
Final carries retain independent slots even when their update expressions
agree because their initial values can differ. Read-only projections keep
their packed owner live through result export and simultaneous feedback.

The same packing pass recovers the inherited
[inclusive checkpoint reuse](../../src/raster/ad/reverse.clj#L3878).
When both an incoming carry and its exact next SSA value occur as rows,
keep just the next-state row. A read of the incoming state at index i
becomes a read at i−1 for left scans or i+1 for right scans. At the first
iteration in traversal order the view returns the original initial value.
The conditional guards the load. This works even when the update has no
inverse. Only a non-carry SSA name qualifies as the source, ruling out
cycles through simultaneous carry permutations. FP64 storage is exact in
this fragment. Future narrowing stores require a new proof.

For a length-3000 product history and its seeded pullback, one forward
plane and one reverse plane plus two terminals require 6,002 doubles.
A separate incoming tape would raise that to 9,002 and exceed the
experimental emitter's 8,192-double cap. This is a capacity calculation.
The native tests use smaller sizes and check both directions, literal
and dynamic boundaries, signed zero and a non-invertible update.

For feedback an exported shifted view must observe the old boundary.
Materialize that output before the first state write. Only shifts whose
source is a slice of a packed fold qualify as views, which also prevents
recursive duplication of shared shifts during source generation.

### Device schedules

[`schedule`](../../modules/raster-compiler/src/raster/compiler/passes/schedule.clj)
turns a fused program into launches: data that says what each one reads and
writes, over how many elements, with its arithmetic still as regions. Target facts can guide the choice and enable a permitted contraction. [`launch/kernels`](../../modules/raster-compiler/src/raster/compiler/passes/launch.clj)
describes each signature, extent and work-group shape before any target text is emitted.
[`kernel/module`](../../modules/raster-compiler/src/raster/compiler/backend/kernel.clj)
writes the source text of the launches in one C dialect, CUDA so far. All three are
pure JVM code in `raster-compiler` (spec, 13).

For several axes, `schedule/device` separates the residual equations after
fusion. It accepts one complete mapped prefix in ascending order, with a
single point or fold as its leaf. A `:grid` launch gives each work-item a
row-major point, last axis fastest. The same `backend/c-nest` emits the leaf
on the CPU and device. A fold keeps its order, with private carries and
a loop over the full folded domain. A scalar fold has one mapped point.
An empty mapped domain launches nothing. An empty folded domain still
writes the initial values. Values that cross launches live in workspace or
an input or output buffer. A scatter or an incompatible tree declines with
`:nest`. A dynamic table check declines with `:index`.

For an explicit [shared read tile](tensors.md#6-schedules), the logical grid
remains unchanged. Kernel lowering derives the physical `:strips` extent from
the chosen width, padding each row separately. All lanes, even inactive ones,
cooperate to fill the shared buffers and meet both barriers per tile. Only
active lanes compute the step and write outputs. The second barrier finishes
all uses before any lane can overwrite a shared slot. A reverse-order fold
visits the same positions in the same order as its untiled form.

**Cooperative reductions over mapped points.** A read-only reduction may
use the same block tree independently at each point when `:reassociate` is
allowed. The final folded coordinate must move at least one read by a
unit stride. Other reads must move by a unit stride or broadcast. Tables,
explicitly tiled grids and steps without composition laws stay outside this
choice. The compiler checks the shared bytes of every state component
against available memory. The ordered grid and the cooperative kernels
use the same checked index maps and boundary values. A private carry, such
as a derivative's presence flag, needs no result array.

The descriptor `[:segments mapped-dimensions folded-dimensions]` denotes
a rectangular family of folds. The module contains three kernels. At
shape binding `schedule/partition-for` chooses exactly one of two paths.

* Use the ordered grid for at most one group width of steps, or if the
  folded length or partial-state count would exceed the array limit.
  This path allocates no partial states.
* Otherwise each mapped point owns a consecutive range of blocks. Decode
  the block number into a point and a block within that point, flattening
  each domain last-axis-fastest. The combine launch reads only that range
  and writes one tuple per point. Right folds reverse the folded domain
  alone. Inactive lanes supply no numerical padding.

The schedule interpreter, launch binder and workspace planner share this
choice. The threshold uses the fixed cooperative cut. Changing independent
map width cannot change rounding. Multidimensional scans remain ordered.

**Composition laws.** These apply both to the grouped reductions above
and to single-axis equations that read their own position.

A `map` is one launch of independent work-items. A fold is parallel when its
steps compose. The pass evaluates the region over names and finds, for each
carry x, one of these forms, where p, k, a and v read no carry:

| Step | One or more steps together |
|---|---|
| `(op x a)` | `(op a b)` |
| `seen ? (op x a) : a` with simultaneous `seen ← 1` | combine nonempty contributions, apply the incoming seed only if present |
| `p ? (op x a) : x` | which steps took part, and their `a` combined |
| `k ? x : v` | whether x is still there, and the last v |
| `k ? (op x a) : v` | the same, with what was combined since the last v |

A fold is then two launches: blocks reduced side by side, and one work-item that
combines the blocks in order, from the initial value. A group goes over its
block in rounds of one element per work-item, so that a round reads
neighbouring elements. When every step commutes, each work-item instead keeps
the sum of its own elements and the group combines once. When a row reads a
carry, a third launch computes all rows of the equation from the start of each
block. Otherwise the first launch writes them. The same forms serve sums, a masked sum,
segmented scans and the fold that finds the position of the greatest element.

For the optional seed rule the flag must be another carry of the same type,
overwritten with one on every step. Both occurrences of the contribution must
be the same atom, including the sign of a literal zero. Applying the state
reads the old flag. Empty groups contribute nothing, and an empty reduction
retains both initial values. The rule uses no AD-specific names.

An operation that rounds gives other numbers when its steps are combined, so
it needs the permission `:reassociate`. `min`, `max` and the choice between
values do not: the registry marks them `:exact`. A fold without permission
(`:order`) and one whose steps do not compose (`:carry-dependence`) runs as it is
written on one work-item, and `:decisions` says which it was. That is correct
and slow. Two known cases that are refused and need not be: `x - a`, which is
`x + (-a)`, and a fold that shares its equation with one that does not compose,
since fusion chose the equation for the CPU.

With permission the result depends on the number of elements, on the cut (the
width of a group, the limit of groups and the least number of rounds in one), and, with the
permission `:target-functions`, on the mathematical functions of the target
([numerical model](numerical-model.md#what-a-target-may-change)). `:functions` in the metadata says which these are. It does not depend on timing. `schedule/interpret` computes
it on the JVM. Checks:

* Without permission the schedule equals the ordered interpreter bit for bit, on
  random programs. With it, both compute in a field, where every order gives
  one result (`schedule-test`).
* The CUDA kernels equal `schedule/interpret` bit for bit, with special values
  and with `float` and `double` in one program. The sign of a NaN is excepted,
  and so is what `copysign` makes of it. The interpreter takes the values
  of mathematical functions from the device (`raster.gpu.device-test`, which
  needs a device).
* The training step of softmax and cross-entropy equals the closed form within
  the bound that the CPU has to keep.

[`workspace/plan`](../../modules/raster-compiler/src/raster/compiler/passes/workspace.clj)
then places the temporaries of one call in one buffer, for given sizes. Two
values share bytes when no launch needs both. `verify!` first checks that the module has the descriptors for this schedule and width. It then computes the launches, their
groups and numbers, and the bytes of each value again from the program, the module,
the sizes and the cut. It then replays the launches: each one, like the caller after the
last one, reads what an input holds or what the last writer of these bytes put
there. It relies on the schedule and on `schedule/blocks`. A checker that does not is
needed before schedules can be edited or searched ([spec](spec_03.md#15-from-one-axis-to-tensors)).

[`passes.execution`](../../modules/raster-compiler/src/raster/compiler/passes/execution.clj)
binds the active workspace to argument recipes and dependencies. A checked
[local batch](execution.md#compiled-local-batches) can serve repeated calls
of one shape. [`raster.gpu.device`](../../src/raster/gpu/device.clj)
reserves each call against its current allocations and runs the result.

```clojure
(with-open [gpu (device/open)]
  (let [step (device/load gpu program {:permissions #{:reassociate :target-functions}})
        x (device/put gpu xs) t (device/put gpu ts)
        [loss x] (step x t 0.1)]
    (device/fetch x)))
```

An array on the device is a value. A program that writes an input in place uses
the array up and gives the new one, and the old handle is refused from then on
(`:released`). A call is also refused for lengths inconsistent with the declared shapes (`:size`), one
array for two inputs of which one is written (`:alias`), and an input to be
written whose bytes another handle holds as well (`:in-use`). A refused call
changes nothing. A program that writes an input and does not return it is
declined when it is loaded (`:not-returned`), because the caller would lose the
array. So is one whose groups are too wide for the device or need more shared memory
than it has (`:width`), and a cut wider than the device allows is refused when it is opened.

A device does one operation at a time, and the other threads wait. That covers
an operation from its admission to its clean-up, so closing the device or giving
an array up waits for a running call. A failure during preparation rejects
the reservation. A failed submission or wait leaves its buffers reserved.
Both CUDA copy directions use the launch stream. A successful drain at close
releases pending host staging memory before device teardown. If that drain
fails, the runtime skips individual frees and unloads, including the host
allocations that could still be in use.

A scalar download has a separate read reservation after kernel completion.
On a failed download the call throws, releases unpublished results and drops
the workspace lease. The pending read still pins its source allocation.
An in-place update has already consumed the original input. The device
tests inject failures during these transitions.

One step in `float` on an RTX 3080 Ti, in microseconds, least of 20 rounds with
the loss copied to the host. All columns were measured one after the other, on a
machine with other work, so take the numbers as rough. 0.2 has no CUDA runtime for this program ("use :opencl"),
so it ran in its `:equation-first` mode through OpenCL, without returning the loss.

| Elements | 0.3, CUDA | the same with the pullback of each `max` | 0.2, OpenCL |
|---:|---:|---:|---:|
| 1,000 | 184 | 192 | 147 |
| 100,000 | 200 | 216 | 187 |
| 1,000,000 | 297 | 376 | 211 |
| 10,000,000 | 1,294 | 1,934 | 1,443 |

0.3 has 13 launches and 0.2 has 11, which decides the small sizes. Known steps, by
expected gain: folds over the same elements computed in one launch, although
neither reads what the other gives; the blocks combined as a tree; and
one-element launches joined to the launch before.

### Native code for the CPU

[`native/compile-program`](../../modules/raster-compiler/src/raster/compiler/native.clj)
compiles the same schedule with the C compiler of the machine:

```clojure
(let [step (native/compile-program program {:permissions #{:reassociate :target-functions}})]
  (step xs ts 0.1))
```

The function takes and returns Java arrays, with the rules of
`jvm/compile-program` for sizes and for arrays that are written. An array of another
class is refused. A number is converted to the carrier of its input. It is optional: nothing loads the namespace by itself, and
without a C compiler (`cc`, or the one that RASTER_CC names) the program is
declined with `:compiler`.

[`backend/c`](../../modules/raster-compiler/src/raster/compiler/backend/c.clj)
writes the text. HotSpot does not compute several elements at once when a loop
contains `exp`, or adds up in order. The text is therefore made of loops that a C
compiler can treat so without a permission of its own:

* A round of a group is a loop over arrays of the group's width. Its iterations do
  not depend on each other, and neither do the pairs of one level of the tree that
  combines them.
* A fold without permission first computes for a round what needs no carry, and
  then folds in order.
* `exp` and `log` of a `float` are functions of
  [functions.h](../../modules/raster-compiler/src/raster/compiler/backend/functions.h) without
  branches. They give the numbers of `StrictMath` (numerical model, 5). Other
  functions are those of the C library, one element at a time.

The numbers are those of `schedule/interpret`, bit for bit, for any cut, as on a
device. Excepted are the functions that come from the C library: for these the
test gives the interpreter the library's values. `native-test` checks this on random programs, together with a computation
that is split into several calls and with calls from several threads. The code runs
on one thread.

C works on the Java arrays themselves, during which the garbage collector has to
wait. A long computation is therefore cut into calls of 262,144 elements, about a
millisecond of `exp`. A group is not cut further, so with the default cut a call
takes longer from 67 million elements on. What the C compiler could evaluate
itself, such as `exp` of a literal, it must leave to the library, whose last digit
can differ. A program is declined when its arrays and numbers are more than a call
from Java takes, about 75 arrays (`:arguments`), and when the arrays of a round would take
more than 256 KiB of the stack (`:width`).

The training step in `float`, in microseconds, on one core of an i7-8700K with
other work on the machine:

| Elements | JVM | C, in order | C, `:reassociate` |
|---:|---:|---:|---:|
| 1,000 | 27 | 17 | 8 |
| 10,000 | 280 | 117 | 65 |
| 100,000 | 2,700 | 1,160 | 670 |
| 1,000,000 | 32,000 | 13,000 | 8,500 |

A map and a sum of 4,096 doubles take 0.9 µs, as with the SIMD of 0.2, and 3.7 µs on
the JVM. A call costs about 0.3 µs, and to compile a program takes about 0.7 s, so
the JVM stays the better choice for small arrays and at the REPL. The Vector API is
the next step for the JVM: in a trial it computed `exp` in 2.9 ns, C in 1.9 ns and
`Math/exp` in 7.1 ns, with the same functions and the same numbers.

### Loops over several axes

Which loops the equations run in is a tree of loops ([`passes/nest`](../../modules/raster-compiler/src/raster/compiler/passes/nest.clj),
[design](tensors.md#one-tree-of-loops)), which the JVM (`passes/loops`) and C (a launch `:nest`) print. An equation joins the loops of the last one whose
values it reads, as far as it reads what the same round gives. Such a value has room for one round only: it is a row, or a number.
For the devices and the grouping of folds, equations over one axis at their own place that share loops only with each other keep launches of their own. A launch is cut into calls along
the last loop at the top of its tree, and a fold goes on where the last call stopped.

A mapped axis runs inside of a folded one if its elements are next to each other in memory and those of the folded axis are not. The result has the same bits,
and both compilers compute several elements at once. Two matrices of `float` with 340 × 340 elements, on one core of an i7-8700K:

| | JVM 25, fold inside | JVM 25 | C, fold inside | C |
|---|---:|---:|---:|---:|
| product | 46 ms | 18 ms | 35 ms | 5.4 ms |
| product, a vector added, cubed, `max` with 0 | 46 ms | 17 ms | 35 ms | 3.1 ms |

**Tiles.** With the facts of a machine (`raster.compiler.target`, which the native route takes from the host), a fold that uses what it reads more than once, along rows and along columns, is computed in tiles
([design](tensors.md#one-tree-of-loops)). The bits stay the same. The same machine, one core, least of several runs while others used it too:

| 340 × 340, native | rows | tiles | tiles, `:contract` |
|---|---:|---:|---:|
| `float`, a b | 3.0 ms | 1.5 ms | 1.1 ms |
| `float`, a bᵀ | 33 ms | 1.5 ms | 1.1 ms |
| `double`, a b | 6.0 ms | 2.8 ms | 1.9 ms |
| `float`, a b, 1000 × 1000 | 80 ms | 35 ms | 24 ms |

These are for clang 22. gcc 15 is between a tenth faster and a third slower. The loop over a whole block of columns is written in vectors (`cpu.h`): from plain loops gcc made tiles of `double` that were twice as slow as rows. An operation that vectors do not have, as `max` or a
choice, leaves the plain loop there. OpenBLAS takes 0.7 ms for the first row. Not there yet: tiles on the JVM and for folds over several axes, packing of the
rows of `a` (aᵀ b takes a tenth to a third longer), and a call is not cut within a block of rows, which takes 6 ms for 1000 × 1000.

`{:choice {:folds {e {:rows 5 :columns 8 :depth 256 :height 125}}}}` changes the loops of one equation, and `raster.tuning` [finds such choices by measurements](tensors.md#6-schedules). For the products above it
found the default the best for `float`, and 4 or 5 rows an eighth faster for `double`; for aᵀ b half the depth takes a tenth less. `{:loops (fn [program groups] …)}` lets a caller write all loops. They are checked by the same rules, and refused with a reason if they compute
something else. `nest-test` changes trees of fixed and of random programs at random and compares the bits of those that the checker accepts, all in the interpreter
and a part of them in C. This does not find every mistake of the checker: `what-a-copy-gets` has those that a review found and the random trees did not.

The JVM needs some care for this. An index is computed and an element is loaded in the outermost loop where the place is known to exist, as the JVM does not see that a load gives the
same number after a store. Offsets are `int`, which `unchecked-int` makes of a `long` without a call. JVM 25 does not use vector instructions where a load and a store may meet in one array; a
copy of the loop in Java took 0.42 ns for each step there and 0.12 ns on JVM 27, which tests for it at run time.

* A value of several axes is a flat Java array, the last axis fastest. [`ir/places`](../../modules/raster-compiler/src/raster/compiler/ir/places.clj)
  lowers index maps for both backends, so that they check the same places.
* A flat array does not tell its shape. The sizes that are the length of no input with one axis
  (`ir/given-sizes`) therefore follow the inputs as `long` arguments, and the call checks that they give the length
  of each array (`{:reason :size}`). Element counts are computed without overflow.
* A table with a place that does not exist ends the call with `{:reason :index :value table}`. A program that writes an
  input and checks a table is declined (`:checked-write`), as the input could be half written by then. A
  check of all tables before the first write would lift this.
* An index expression that may leave the numbers of 64 bits, for the largest extents, is declined (`:index`).
* Relations of the sizes are facts of the program (`:where`), as `[= m (- n 2)]` or `[<= n k]`. The proofs that a place exists use
  them ([`ir/affine`](../../modules/raster-compiler/src/raster/compiler/ir/affine.clj)), derivatives, fusion and composition keep them, and each entry
  checks them (`{:reason :size}`).
* A staged method takes tensors apart: their arrays are the inputs, and their dimensions the sizes. A call first checks the relations that
  staging assumed (`:assumed`). Where one does not hold, it runs the method itself. A loaded CUDA program takes explicit dimensions after the inputs in `ir/given-sizes` order and refuses invalid sizes before allocating outputs.

`axes-test` compares the interpreter, simplification, the JVM and C bit for bit on products, stencils, tables and
random programs of up to three equations, with empty axes and with tables that leave the range. `affine-test` compares
the proofs with counting all points for small sizes.

### Bounded checkpoint replay

Across invocations, [trajectory planning](execution.md#resident-trajectory-checkpoints)
uses concrete live allocation capacities of a step and its pullback.
Within one kernel the private scan history has a separate budget.

The [checkpoint planner](../../modules/raster-compiler/src/raster/compiler/passes/checkpoint.clj)
consumes checked ordered IR after differentiation and fusion. The ordered
planner first attempts normal storage, including exact history reuse.
Only a private array budget refusal triggers a second attempt. A last-use
analysis then closes adjacent opposite, equal-extent FP64 scans over
their inputs. It exports every result needed by later equations or the
caller. No equations move across the pair. The second may consume the
first scan's terminal scalars and private history planes. The region
language guarantees determinism and immutable inputs. A history that
also escapes as output is outside this schedule.

For n steps, k forward carries, r distinct history planes and uniform
segment size b, the required private array capacity in doubles is

```
k * floor((n - 1) / b) + r * b
```

The initial tuple already exists. For each constant quotient interval,
only its smallest b can minimize capacity. The planner checks those
candidates and reports the minimum on a budget refusal. The
[experimental emitter](joint_segments.clj) saves carries at segment
boundaries and replays each segment once in original traversal order.
The reverse loop consumes the local rows in the opposite order.
Scalar locals, compiler spills, borrowed inputs and output buffers sit
outside this budget. A 4,097-step scalar product needs 64 checkpoints
and 64 local rows, or 1,024 bytes. Full private history takes 32,776
bytes. Each closed pair becomes one scheduled operation. Both targets
use the [same transition emitter](joint_region.clj) and the same kernel
ABI as unsegmented programs. If the entire output projects the tuple
in order with no feedback or internal reader, writes go directly to
the output buffer. Otherwise normal liveness and allocation govern the
packed tuple. This keeps the launcher independent of checkpointing.

The allocation pass reserves one arena sized to the largest sequential
region, disjoint from live slots and feedback. The per-lane requirement
is eight times the sum of scratch and feedback doubles, plus the arena
in bytes. Tests compose two regions with a scalar between them and a
repeated output. Both use one 128-byte arena. A one-byte shortfall
declines the schedule. The returned `:ordered` report retains the attempts,
the chosen mode, the grouped equation IDs and either a plan or a failure.

The experimental [lowering](joint_soac.clj) maps a fold to one closed
equation and a packed vector of final carries followed by emitted rows. The [emitter](joint_plan.clj)
uses generated C names and snapshots all next values before the commit.
For each pointwise producer, placement follows every live use. If all
paths preserve the index and reach the same fold, the emitter calculates
that value once per iteration in a scalar local. A visible result, a second
loop or an intervening gather blocks this placement. The ordinary single-use
inlining policy remains available independently.
Differentiate before lowering. The graph-level transpose declines lowered
recurrences. The backend requires positive input widths and finite literals. Empty vectors remain interpreter-only.

Try this in the joint REPL. The loss is the sum of squared elementwise sums.

```clojure
(require '[ordered-probe :as example] '[raster.compiler.ir.ordered :as ir]
         '[raster.compiler.passes.forward :as forward] '[joint-soac :as bridge]
         '[joint-passes :as passes] '[raster.compiler.passes.reverse :as rev])
(def d (forward/jvp (example/loss 2)))
(ir/interpret d [[1.0 2.0] [2.0 2.0] [1.0 1.0] [0.0 0.0]])
;; [25.0 14.0]
(def pull (rev/vjp (example/loss 2)))
(ir/interpret pull [[1.0 2.0] [2.0 2.0] 1.0])
;; [25.0 [6.0 8.0] [6.0 8.0]]
(select-keys (:plan (passes/inspect (bridge/lower d))) [:scratch :decisions])
```

Inspect the composition of a prefix sum, pointwise square and left fold.

```clojure
(require '[raster.compiler.passes.fusion :as scans])
(def prefix (example/prefix-loss 608))
(select-keys (scans/inspect prefix) [:decisions :removed])
;; Both consumers join prefix. The eliminated rows are [row squares].
(mapv #(-> (% prefix) (passes/inspect) :plan :scratch)
      [bridge/lower-unfused bridge/lower])
;; [610 2]
```

Run `design/v0.3/check-joint ordered` for the 608-element schedule
comparison. Each of 64 problems has an independent numerical check.
C and OpenCL outputs are compared with the interpreted graph. The
`:separate` case bypasses V2 scan composition. The later placement
options, including `:fuse?`, only govern the physical array graph.

| Workload | Earlier scratch doubles per problem | Current |
| --- | ---: | ---: |
| Prefix sum, square, sum | 610 with separate loops | 2 |
| Squared loss, forward derivative | 4 with copied output planes | 2 |
| Squared loss, reverse derivative | 1,826 before composition and shared planes | 1,218 |

These are planned scratch capacities, excluding registers, driver spills
and caller-owned inputs and outputs. For the prefix example the two
remaining values are the final prefix and the accumulated loss. Tests
check lengths 1, 7 and 608, including using the first result as the next
initial state. The reverse example still retains a shared primal array
and a packed scan result. Alternating measurements on the RTX 3080 Ti
with 64 and 1,024 problems showed no consistent OpenCL latency win.
Legality and measured profitability remain separate decisions.

C1 remains open. Extend this grammar as operations acquire interpreters,
AD rules and backend coverage. Open questions include relative replay
costs and placement of independent computations between scans. Keep the inherited optimizer as a differential reference.
The standalone compiler has no production jar entry yet.

## Inspect or change one decision

Run `design/v0.3/check-joint repl` and set PORT to the printed number.
The following query needs no launch.

```sh
clj-nrepl-eval -p "$PORT" <<'CLJ'
(require '[joint :as j] '[joint-passes :as passes] '[joint-plan :as plan])
(def graph (j/program [6 2] (fn [e [a x]] [(j/matvec e 3 2 a x)])))
(prn (passes/pipeline))
(def report (passes/inspect graph {:parallel? true}))
(prn (:stages report))
(prn (passes/explain-value (:plan report) 4))
(println (plan/source (:plan report) :opencl))
(prn (:failure (passes/inspect graph {:parallel? true :fuse? false})))
CLJ
```

Slot 4 writes its three groups directly. Disabling fusion leaves arrays
that this schedule cannot make private to an individual group. The
diagnostic identifies the schedule pass and preserves the successful prefix.

For an interactive measurement use the same session.

```clojure
(require '[joint-probe :as probe])
(def lanes [[[1.0 2.0 3.0 4.0 5.0 6.0] [0.25 -0.5]]])
(def results (probe/explore! graph {} lanes 1))
(mapv #(select-keys % [:mode :failure :cpu-us :opencl-us]) results)
(mapv :mode (probe/rank results :opencl-us))
```

`probe/candidates` is pure. `explore!` compares each legal plan against
the interpreter on the supplied batch and checks device output against
native output. Any disagreement fails the experiment. Selection is local
to the caller. A measurement never authorizes a rewrite. Use
`design/v0.3/check-joint test` and `design/v0.3/check-joint probe` for
fresh processes.

An optional `:array-budget-bytes` for `probe/candidates` or `explore!`
limits the per-lane FP64 arrays for scratch and feedback state. The
allocator reports required and available bytes on refusal. A candidate
can rematerialize shared pointwise arithmetic on direct inputs. This
bounds duplication to one layer and leaves evaluation order inside each
expression intact. For a length-four `(x+y)²` result a 32-byte budget fits
the output by recomputing the sum, while storing both arrays takes 64.
A 31-byte budget refuses all current schedules. These counts exclude
borrowed input and output buffers, scalar locals, index tables and driver
spills. A budget refusal describes the explored schedules only.

## Three experiments informing the design

**AD and Pattern.** The [bridge](joint_soac.clj) converts closed FP64
add/multiply maps into real TypedSOAC equations, runs the inherited
Pattern fusion fixpoint, and imports its result. A value-numbering check
compares each ordered arithmetic expression and port with the original
before using the imported graph. A valid-looking change from multiply
to add is rejected. Repeated operands are preserved. The example
`(x+y)²` can become one map with two additions. Fewer maps can mean more
arithmetic. The legacy fusion proposal accepts closed maps only. The ordered
backend accepts folds separately.

The [scalar algebra interpreter](joint_tower.clj) uses Raster Duals
over generated pulls and Taylor jets over primals. For the example in
[joint AD](joint-ad.md), direction [1,−2] gives a Hessian-vector product
[0,−6] and directional second derivative 12. Tests compare the mixed
interpretations with a differentiated pull graph on native C and OpenCL.
Dual/Jet objects are only used by the reference interpreter.

**Independent groups.** For a terminal ordered scatter with a regular
projection, full periods, no feedback and all producers inlined, assign
one work-item to each (problem, group). Evaluate terms in ascending
period and within-group order. The original index is
`(period * groups + group) * stride + k`. Each output has exactly one
writer and no private result array. This parallelizes rows of a matrix
contraction. The sum inside each row stays sequential. It gives no
permission for a parallel floating-point reduction tree. Multi-stage
feedback would require an explicit synchronization and placement plan.

**Graph storage.** Ordered equations plus an occurrence index suffice
for these straight-line programs. In `z*z`, a use of z in position 0
and another in position 1 must both reach AD. A set of neighbors loses
that information. The [optional comparison](joint_bifurcan.clj) stores a
vector of operand positions on each Bifurcan edge, builds linearly and
freezes the graph. Pattern 1.0.452 ships a Kahn implementation over
Clojure maps of sets. I found no Bifurcan dependency in that package.
The data structure used by a separate accelerator compiler is unknown.

Run `design/v0.3/check-joint graph` for the optional Bifurcan 0.2.0
dependency. The test checks exact ordered outgoing occurrences and
compares construction time. On this host the 2,048-node median was
639 µs for a dense consumer vector and 1,629 µs for the graph in one
fresh JVM. Bifurcan also builds the reverse index. This microbenchmark
does not cover persistent branching, incremental updates or placement.
Reconsider it when the workload involves many competing plans with
shared structure. Keep edge order and identity in the IR in either case.

## Measurement snapshot

The contraction probe runs four independent 512×64 matrix-vector products.
On the RTX 3080 Ti one fresh-process run measured 1,828 µs for the
factored per-problem OpenCL schedule and 221 µs for the per-group schedule.
Declared private result storage fell from 512 doubles to zero per work-item.
Native C took 203 µs and 164 µs respectively. A separate interactive
OpenCL run measured 1,611 µs and 205 µs. These are medians over 21
synchronous invocations after six warmups. C includes FFM staging,
OpenCL uses resident arrays, and neither includes compilation.
The experiment exposes concurrency when there are few problems and many
outputs. It does not parallelize a scalar sum or establish a general
speedup. The two optimizer workloads decline the per-group schedule.
The explorer reports that refusal with the scheduling pass.

### Cooperative trees

The workgroup planner of these experiments (`passes/workgroup` at commit `c660725a`)
separates structural eligibility from numerical consent. The caller must
explicitly supply `:reassociate` at each invocation. The reference executor
otherwise runs the ordered V2 program. No proposed plan can grant itself
permission. The device probe rejects a decline and leaves the ordinary
backend available. Run differentiation before fusion and tree scheduling.
Fusing repeated operands before a transpose can change cotangent addition
order even when the primal is identical.

The planner symbolically executes pointwise maps and one terminal loop.
Each carry must be the left operand of its own addition or multiplication
with a carry-independent term. Trace locals transitively. A scan can emit
the incoming or computed carry. The fused prefix loss fails this test
because its loss accumulator reads the updated prefix. Separate independent
primal and tangent sums qualify. The initial tuple is applied exactly once.

The [OpenCL experiment](workgroup_probe.clj) can assign one group to
each problem. That group traverses tiles sequentially, with adjacent pair
trees for reductions and Hillis–Steele prefixes for scans. Right scans
reverse traversal and retain original output indices. Each stage separates
reads and writes with full-group barriers. Tail lanes skip invalid accesses
and arithmetic, never the barriers. There is no padding with an FP identity.
A V2 exclusive row has length n and the final carry is separate. The
public scan-exclusive adapter still needs to assemble its n+1 result.

The alternative assigns one group per contiguous tile. A reduction
writes one partial per carry and tile. A second kernel combines these
in traversal order, starting at the given initial tuple. A scan writes
tile-local inclusive prefixes instead. The second kernel uses the last
valid entry in each tile to compute its successor's initial tuple. A third
kernel injects those carries, recovers exclusive rows at tile boundaries
and projects terminal outputs. Temporary buffers stay on the device.
The middle kernel is deliberately serial per problem to match the
single-group tree exactly, including right scans and partial tiles.

`workgroup-probe/explore!` checks each candidate against the tree
interpreter at its own width. It ranks accepted schedules by median
time for the supplied batch. Measurements include a host wait after
each launch. The workspace limit covers intermediate global buffers
for the batch, separate from per-group local storage. A width capped
by tuple storage and device group size keeps wide tuples eligible.

Run `design/v0.3/check-joint trees` to compare median resident OpenCL calls
after warmup. The RTX 3080 Ti with driver 620.73.04 gave these medians
in microseconds for a single FP64 squared loss. Each cooperative column
uses the faster of widths 32 and 128 for that row.

| Terms | Ordered | One group | Multiple groups | Winning width |
| ---: | ---: | ---: | ---: | ---: |
| 608 | 1,007 | 495 | 991 | 32 |
| 65,537 | 4,857 | 1,037 | 715 | 32 |
| 262,144 | 15,553 | 2,871 | 1,077 | 128 |

The baseline assigns one work-item to the problem. Inputs are exactly
representable dyadics. Other inputs can give different answers under
reassociation. Launch overhead is included, compilation and staging are
excluded. Timings vary across runs. An earlier run overlapping tests
measured 427 µs for the largest multi-group case. The 128-lane choice
uses 16 KiB for 2,048 partials. No claim of optimal width follows.

The experimental limits are 2–128 lanes and 8 KiB declared local storage.
The probe checks the selected device's FP64 extension and group-size limit.
The `trees` measurement uses the inherited GPU catalogue to suggest one
through four warp widths alongside generic 32 and 128 lane trials. A
small device also gets a trial capped at its reported group limit.
The experiment records the driver name and catalogue hint. A missing
match leaves only the generic controls. The catalogue's warp width is
a price hint, never a required OpenCL subgroup size, a resource limit
or permission to change arithmetic. This adapter lives in the experimental schedule layer.
The standalone compiler and the ordered runner have no catalogue dependency.

The driver still enforces kernel-specific limits and actual local memory.
A production selector needs those queries plus measured results keyed
by device, driver, numerical policy, problem shape and generated kernel.
The experiment installs no persistent winner. General affine composition
and integration with automatic graph scheduling remain open.

### Remaining migration gates from the inherited compiler review

* Replay currently uses a greedy, disjoint partition of adjacent pairs
  and tries all eligible pairs together. Explore sparse placement when
  intervening equations or multiple legal pairings matter. Keep effect
  boundaries and externally visible histories intact.
* Exercise the old [scalar capture tests](../../test/raster/ad/normalized_scalar_capture_test.clj)
  and [indexed scan tests](../../test/raster/ad/scan_gather_test.clj) before
  replacing inherited AD. The FP64 fragment now covers scalar captures and
  active input selection and repeated runtime group indices. The grouped
  loss test uses two group assignments in a single launch. The experimental
  ABI packs checked indices as exact doubles within signed 32-bit bounds.
  Native code guards indirect access even for callers bypassing the checked
  packer. Raw invalid launches have no defined output. Native integer
  buffers, Float coverage, log and division are still needed for parity.
* Explicit gather transposition sums by increasing row index. A gather
  inside an inherited left-scan pullback accumulates in descending order.
  For terms [1e20, -1e20, 1] these give 1 and 0 respectively. Lifting
  such a read to an outer gather must preserve its order or decline.
* A structural proof of independent associative updates does not grant
  permission to reorder elements. The current tree uses contiguous ranges.
  Any future strided reduction must separately justify permutation.
