# C1 · Array programs (V2–V4) on the JVM

Implements [spec](spec_03.md) §5.1 (V2–V4), R2, R3, R4, R6, R8 and the
compiler half of the G1 row "MLP and LeNet train step". Follows the
[porting process](porting.md). **Status: draft.** Confirmed by the user on
2026-12-18: decision 1, on the condition recorded under "Inherited
functionality", and ordered reductions by default with reassociation as an
explicit permission (decision 5). The rest is proposed.

## Measured starting point (2026-12-18, JDK 25, tree at `01404953`)

**Two implementations of V2 exist.**

| | Inherited (root `src/`) | New (`modules/raster-compiler`) |
| --- | --- | --- |
| IR | `ir.soac-dialect` 3,067 lines; all of `ir/` 32k | `ir.ordered`, 235 lines, validator and interpreter |
| Frontend | `typed_soac_frontend` 6,403 lines | none in the module. An experiment under `design/v0.3` (`checked_frontend` 408, `checked_array` 137) stages a checked `deftm` |
| Passes | `passes/parallel`, 42k lines | forward and reverse AD, scan fusion, checkpoint, workgroup: 760 lines |
| JVM lowering | 11 S-expression passes after the scalar ones, then `par_simd` 710 and `segop_simd` 1,333 | none. The experiment lowers to C (`joint_ordered`, `joint_plan`) |
| Storage | `buffer_fuse`, `mem_merge` (outside the trusted subset, [audit](resource-semantics.md#inherited-code-audit)) | `dataflow`, `storage`: interval sweep plus a forward read check |

The new IR admits rank ≤ 1 tensors with concrete extents, one floating
precision per program, `Long` index vectors, and regions built from `+`,
`*`, `select` and literals. Operations: `map`, `reduce` (left order),
`scan`, `scalar`, `gather`, `scatter-add`.

**What the inherited passes buy** (n = 4,096 doubles; warm median ns per
call and caller-thread bytes per call; one run, load 0.6–1.7):

| Workload | lazy JIT | root, SIMD | root, `:simd? false` | C2 entry |
| --- | --- | --- | --- | --- |
| `dot-product` | 5,001 / 539 | 3,751 / 83 | 3,667 / 83 | 3,874 / 83 |
| `norm` | 4,031 / 299 | 3,657 / 83 | 4,122 / 83 | 3,925 / 83 |
| `axpy` | 5,542 / 33,515 | 3,483 / 32,883 | 3,053 / 32,883 | 2,811 / 32,883 |
| `cumsum` | 6,043 / 33,003 | 4,903 / 32,843 | 4,801 / 32,843 | 4,854 / 32,843 |
| map then reduce | 11,561 / 33,307 | **898** / 131 | 7,047 / 83 | 6,017 / 32,867 |
| map then map | 11,531 / 65,947 | **2,633** / 32,843 | 5,747 / 32,843 | 5,086 / 65,627 |

Script: `.internal/c1/m1.clj` (scratch; it becomes the slice 1 gate
fixture).

1. A single operation gains nothing from the inherited route. The C2
   entry already matches it.
2. Fusion removes the intermediate array (32.8 kB here) but no time at
   this size.
3. SIMD on a fused pipeline is worth 2× (maps) to 7× (map then reduce).
4. The fused SIMD reduction returns `4096.705129943312`; every other
   entry returns `…309`. The inherited route reassociates the sum
   without a numerical policy. The spec's numerical model requires
   permission for that.
5. `dot-product` alone is not vectorized by the same route, so the 7×
   depends on which syntactic shape the reduction arrives in.

> Feature work paused 2026-12-25 for [C1a](package_C1a_consolidation.md).
> Its rules for literals and destinations replace the ones noted below.

## Decision (proposed)

1. **V2 is the ordered IR. It grows; the inherited dialect is not
   ported.** Inherited passes are a source of cases and tests, taken one
   family at a time ([disposition](compiler-passes.md#disposition-of-inherited-passes)).
2. **A region is scalar-route code.** The IR stops listing `+` and `*`.
   A region is a checked scalar form over operations that carry a
   descriptor, and the C2 scalar route compiles it. Laws used by AD and
   fusion come from the descriptor (R3, R6), never from the spelling.
3. **Extents are symbolic.** A program is valid for every extent that
   satisfies its recorded equalities. The entry checks them on call.
4. **The frontend stages the array regions of a checked `deftm` into
   V2** (the experiment's bridge, moved into the module). The rest of the
   method stays scalar-route code around them. A region outside the
   fragment is a reported decline (R4): it gets the C2 sequential
   expansion, and the report says so. See the layout review.
5. **JVM lowering emits loops into the scalar route**, in three steps:
   sequential fused loops; SIMD for maps; SIMD for reductions only where
   the program's numerical policy permits reassociation. Without the
   permission the reduction stays ordered and the report names the
   reason.
6. **Storage comes from the memory model.** Fusion decides what is never
   materialized. `storage` places what is. Taking an operand's storage
   follows the [reuse rule](resource-semantics.md#when-may-a-result-take-the-storage-of-its-operand)
   and is checked by `storage/verify!` before the planner may propose it.
7. **V3 and V4 stay separate values where the program changes shape.**
   V3 (`ParallelProgram`) is the ordered spine of values and equations
   that carries scheduled operations. V4 (`SegOp`) is an equation after
   the execution strategy is chosen: its index space, its level, and its
   phases (a parallel reduction becomes a per-block phase and a combine
   phase; a parallel scan becomes three). A phase split is a different
   program, not an annotation, so V4 is not reduced to facts. On the JVM
   the strategy is one thread and one phase, so C1 produces only that
   case: a V4 value with one phase and a lane width. The multi-phase
   forms, launch geometry and device limits arrive with D1. The V3 spine
   and the V2 program may be one record if the validator can state both
   contracts; that is decided in slice 1 with the code in hand.

## Inherited functionality

Growing the small IR must not close off what the inherited compiler does.
Two rules follow.

**No restriction in the IR's shape, only in its admitted set.** Today's
limits (rank ≤ 1, concrete extents, one precision, two operations, no
effects, no views) are checks in the validator. Each is lifted by adding
a case with its evidence, never by a second IR. Slice 1 reviews the
record layout against the list below before any code moves, so that
rank, layout, effects, aliasing, placement and multi-phase lowering each
have a place to go.

**Every inherited family is on the roadmap with a package.** A family is
retired from the root tree only when its workload passes on the new path.

| Family (inherited source) | Returns in |
| --- | --- |
| `broadcast`, `reduce!`, `scan`, `gather`, `scatter!` | C1 slices 1–3 |
| Whole-array writes to caller-owned arrays (`map-void!` with one result per lane) | C1 slice 2 (destinations) |
| Masked and indexed writes (`effect-map` with a conflict contract) | D1, with the finite-volume code that uses them |
| Array regions under host `loop` and `if` (`structured_control_route`) | C1 slice 2 |
| Map–map, map–reduce, write–read and scan fusion (`typed_soac_fusion`, `write_read_fuse`) | C1 slice 2 |
| CPU-C (`cpu/codegen`, `cpu/aot`) for maps, folds and scans | Done: [native code for the CPU](compiler-passes.md#native-code-for-the-cpu) |
| JVM SIMD (`par_simd`, `segop_simd`) | C1 slice 3, from the same schedule |
| Contraction, matrix bodies, BLAS (`contract_route`, `contraction_schedule`, `matrix_body_plan`) | C1 slice 4 |
| Loop lifting of scalar loops into array forms (`loop_lift`) | C1, after slice 2 |
| Reverse AD of all of the above; train step | C3 |
| Product and keyed reductions (`product_reduction_*`, `reduce-by-key`, `segmented_weighted_reduction_*`) | C3 with Foerster, which uses them |
| Stencils (`segstencil_body`), PDE step | D1, with the G1 stencil row |
| `collect!`, `atomic-add!`, `active-ids!`, RNG fills | D3, with SMC resampling |
| Multi-phase reductions and scans, launch geometry (`segop_lower_pass`, `segred_body`, `segscan_body`) | D1 |
| Attention, paged KV, quantized bodies | D1–D5, as schedules or registered intrinsics (R6) |
| Resident and distributed plans (`typed_soac_resident`, `distributed_plan`, `amr_plan`) | D2, E2 |

## Slices

| # | Content | Gate |
| --- | --- | --- |
| 1 | Bridge into the module; open regions; symbolic extents; mixed carriers with explicit conversion; sequential JVM lowering; the R2 layer test | The six workloads above bitwise equal to the lazy JIT, across three extents with one compilation; `loaded-libs` as in C2 |
| 2 | Map–map and map–reduce fusion as checked V2 rewrites; regions under host control; caller-owned destinations; storage placement and the reuse rule's verifier | "map then reduce" allocates no array; "map then map" allocates one; every refused reuse has a named condition |
| 3 | SIMD maps, then SIMD reductions under a policy | Maps bitwise equal and within 10% of the inherited SIMD time; a reduction without permission is bitwise equal to the ordered result |
| 4 | [Tensors of any rank](tensors.md): named axes, index maps and schedules as data, with BLAS as one candidate | MLP forward equal to uncompiled `deftm`; no workload name in a pass (R6) |

Slice 4 is what the C3 train-step gate needs. Slices 1–3 are enough to
move `par_simd_test` and the typed fold tests off the root JVM branch.

## Progress

| Sub-step | State |
| --- | --- |
| 1.1 Open region operations | Done 2026-12-18. `ir.scalar-op` admits Raster generic functions with a descriptor (`:infix` and `:fn` kinds; host arithmetic such as `clojure.core/+` is refused). Derivative rules for `+`, `*`, `-`, `/` in `passes.derivative`; an operation without a rule declines AD by name. Laws are an `:algebra` facet on the `:+` and `:*` descriptor rows. Emitted code for existing programs is unchanged (410 recorded pass calls byte-identical). 168 source and 186 test lines |
| 1.2 Symbolic extents | Done 2026-12-18. A dimension is an integer or a size parameter declared in `:sizes`; sharing a symbol is the equality. `bind-sizes`, `infer-sizes` (the call guard) and `free-sizes` (sizes no input fixes, supplied by the caller; the split pullback of a sum has one). AD and scan fusion commute with binding over 11 fixtures at sizes 0, 1, 2, 3, 7. Checkpoint, workgroup and storage refuse a symbolic program with `:symbolic-extent`. Dimension expressions (`n+1`) are not admitted yet |
| 1.3a Checked importer into `raster-core` | Done 2026-12-18. `raster.compiler.core.checked` (295 lines: importer, specializer, guard), moved unchanged from B2's experiment file. The differential JVM consumer is test support in the core test tree (`checked-jvm`), outside the jar, so all 21 importer tests (401 assertions) run in the module. Not run: `checked_coverage.clj`, `checked_bench.clj` (Phase A environment) |
| 1.3b Array bridge into `raster-compiler` | Done 2026-12-18. `raster.compiler.passes.stage` (197 lines). Operation from the selected method; size parameters unified per operation; declines as data. `chain` and `two-maps` stage and equal the lazy JIT bitwise at lengths 0, 1, 17 with one staging. The four `raster.par` helpers decline (below) |
| 1.3c Library helpers stage | Done 2026-12-18, in part. `stage` resolves a generic Var through `core/resolve-deftm-var`, so an `(All [T])` method stages at its `:dtype` specialization. `par/axpy` now uses `raster.numeric` and stages at `:double`. Still declining: `dot-product`, `sum`, `norm`, `scale` (a `Double` accumulator or scalar over `T`: host arithmetic today, and replacing it with `raster.numeric` would round float products to float, so they wait for mixed carriers); `cumsum`, `cumprod` (inside `raster.par` the name `scan` is that namespace's own macro, which the checker rejects) |
| 1.3d Mixed carriers with explicit conversion | Done 2026-12-18 in the IR and the passes; not reachable from source yet. A program may mix `float` and `double` values. `(convert {:from f :to t} x)` is the only form that changes a carrier; every other mismatch is refused with `:carrier`. Tangents and cotangents take their primal's carrier, and a conversion transposes to the opposite conversion. Scan fusion and checkpoint sizing handle mixed programs; the workgroup planner and the experimental C lowering refuse them (`:domain`, `:mixed-carrier`). Staging produces no `convert`, and `par.clj` is unchanged (below). 274 source and 200 test lines |
| 1.3e Conversions and trailing scalar code from source | Done 2026-12-18. The source spelling of a conversion is the generic functions `raster.numeric/to-double` and `to-float`, declared with a `:conversion` descriptor facet. Staging maps a site to `convert`, or to its operand when both carriers are one (the guard is kept); a `long` source declines with `:conversion`. `to-float` on a `Double` now rounds as `d2f` and no longer throws out of range. A call of an admitted operation over rank-zero staged values becomes one `scalar` equation, through the same import, selection and guard path as a region. `par/sum` and `par/norm` are spelled with `raster.numeric` (24 lazy-JIT results bitwise unchanged) and stage at `:double`. `par/dot-product` is unchanged and still declines (below). 118 source and 80 test lines |
| 1.4 Sequential JVM lowering, R2 test | Done 2026-12-18. `raster.compiler.passes.loops/lower` turns a program into one sequential loop per equation (`scalar`, `map`, `reduce`, `scan`; any carries, both orders, mixed carriers). `raster.compiler.jvm/compile-program` compiles it and `compile-staged` stages, guards, lowers and compiles a Var; `compile-aot` is unchanged. About 30 programs (IR fixtures and their jvp and vjp) are bitwise equal to the interpreter at extents 0, 1, 2, 7 with one compilation each. `chain`, `two-maps`, `axpy`, `sum`, `norm` and the two mixed workloads are bitwise equal to the lazy JIT at three extents. `gather` and `scatter-add` decline with `:lowering`, a free size with `:free-size`. At 4,096 doubles `compile-staged` equals `compile-aot` in time (`sum` 3,729 against 3,689 ns, `axpy` 2,638 against 2,625 ns; one run, load 2.5); `sum` allocates 66 bytes per call. 300 source and 206 test lines |
| 2.1 Map–map and map–reduce fusion | Done 2026-12-18. `passes.scan-fusion` is now `passes.fusion`: a consumer joins the group of the latest producer of its arrays when that group starts with a `map` or a `scan`. The kind of a fused equation follows from its members: no carries, a `map`; carries and no visible row, a `reduce` (left only, as the validator admits); otherwise a `scan`. Only an output or a value read outside its group stays an array. `compile-program` and `compile-staged` fuse before lowering, with no flag; `compile-staged` returns the decisions under `:fusion`. Fused equals unfused bitwise, interpreted and compiled, at extents 0, 1, 2, 7 on finite and special values, for all fixtures and their jvp and vjp. Gate met: compiled `chain` allocates 88 bytes per call at 4,096 doubles (no array), `two-maps` 32,848 (one array of 32,784). Time at 4,096 doubles (one run, load 1.4): `chain` 3,600 ns fused against 6,188 unfused, 6,035 `compile-aot`, 11,069 lazy JIT; `two-maps` 2,551 against 5,110, 5,032 and 10,960. 31 net source and 170 test lines |
| 2.2a Caller-owned destinations in the IR | Done 2026-12-18, IR, fusion and lowering only; no source spelling yet. `:destinations {result input}` places an array row of a `map` or a `scan` in an input array: a declared write, `[:write input]` in the effects of the writing equation and of the program (`ir/place`). The validator admits old-content reads only by earlier equations and by the writer, one result per input, same dtype and shape, and refuses the input as an output. Fusion keeps a placed row visible and does not move a writer above a reader of the old contents (reason `:destination`). The lowering stores into the input array, allocates nothing and returns the same object; an entry check throws `{:reason :alias}` when another input that is read later, is an output or is a destination is the same array. AD, checkpoint, workgroup and the joint experiment's graph builder decline such a program by name. `axpy` placed into `y` allocates 96 bytes per call at 4,096 doubles. 130 source and 183 test lines |
| 4.1 Equations over named axes | Done 2026-12-28 in validator, interpreter, simplification, forward pass and composition. One grammar with index maps replaces arrays, captures, `scalar`, `gather` and the value that stood for positions ([tensors](tensors.md)). The other passes take equations over one axis as before and decline the rest with a reason. |
| 4.2 Loops over several axes | Done 2026-12-28 for the JVM and C: one nest for each equation, sizes as arguments, tables checked. CUDA declines them. A matrix product is as fast as a loop written by hand in the same order; tiles and fusion follow. |
| 4.3 Tensors in source | Done 2026-12-28 for the JVM: `(Tensor T n)` as a type of methods, `tabulate`, `fold` and `sum` ([tensors](tensors.md#in-source)), staged into equations over several axes. A product, a layer with a non-linear function and a sum in two stages equal the uncompiled methods bit for bit, and the product equals `par/contract`. |
| 4.4 Sizes with relations | Done 2026-12-28 for the JVM: relations of sizes are facts of a program and are proved, inferred and checked (`ir/affine`). Stencils in the inner part of a plane or with a border, parts of longer arrays, positions as numbers and in tests, and methods called in a body are staged ([tensors](tensors.md#in-source)). |
| 4.5 Derivatives over several axes | Done 2026-12-28 in `passes/transpose`: the pullback of a point, and the index map of a read solved for the points that read an element. A product gives its two products, a stencil a stencil, a table a `scatter-add` ([tensors](tensors.md#5-derivatives)). Every method of the staging tests has a gradient, which is that of forward mode and the same bits from the interpreter and the JVM. |
| 4.6 A map in its only reader | Done 2026-12-28 in `passes/fusion`, over any axes and at any place ([compiler passes](compiler-passes.md#a-map-in-its-only-reader)). Writing regions and moving reads is `ir/rewrite`, which derivatives use too. |
| 4.7 One tree of loops | Done 2026-12-28 in `passes/nest` for the JVM and C: equations share loops, values that one round makes and uses have room for one round, and a mapped axis can run inside of a fold ([design](tensors.md#one-tree-of-loops)). A checker accepts any tree that computes the same, and an interpreter runs it. Tiles and packing are nodes of it for C, with sizes from facts of the machine, and callers can write trees (`:loops`). Work-items will be one. |

Owed to core, found in 1.3c (the lineage gap found there is closed, see
"Core gaps, second pass"). The typed
macro registry is keyed by the bare symbol `scan`, so a namespace that
defines its own `scan` cannot use the directive.

Found in 1.3d, both open:

- **No conversion reaches staging.** An element of a region is bound from
  `raster.arrays/aget`, whose JVM tag is `Object`. So `(double x)` on an
  element is the host call `RT.doubleCast(Object)`, and the importer
  refuses it with `:static-signature` before a site exists. The importer
  records `:conversion` sites only for the return adaptation of a method.
  Owed to core: the element binding carries its primitive tag, and a
  `double` or `float` cast on a primitive operand becomes a recorded
  exact conversion.
- **The float folds do not compute what `raster.par` says.** The comment
  reads "accumulate in Double for stability" and the accumulator is
  declared `0.0`, but at `T = float` the lazy JIT keeps the whole fold of
  `dot-product`, `sum` and `norm` in `float` and widens only the result
  (17 elements: `-519.9755859375` against `-519.9755940963566` in
  double). No explicit spelling can be bitwise equal to this and also
  match the declaration, so the three functions are unchanged until the
  meaning is decided.

Decided for 1.4 (2026-12-18):

- **A lowered program enters the JVM route at the `:sequential` dialect**,
  the input of `:scalar-operations`. The lowering writes its own loops; it
  does not emit the inherited `reduce`/`map!` forms (a fused loop has
  several results, which they cannot express) and never runs the walker.
  Running the walker would select every operation a second time, and the
  two frontends disagree (bare `0.0` accumulator, promotion casts, `aget`
  element type, guard checking other entries than the code calls).
- **An operation at a carrier denotes one method**: the method of that
  generic function whose parameter tags and return tag are all the scalar
  tag of the carrier. Staging admits an operation only when the checker
  selected that method; the lowering finds it by exact lookup in the
  dispatch table (`scalar-op/method`), never by ranking. Operations that
  AD and fusion generate have the same meaning.

Found in 1.4, open:

- **Not every admitted operation becomes primitive code.**
  `:scalar-operations` keeps a call whose method body is not a primitive
  expression, and a kept call boxes its result. This holds for both
  conversions (`to-double [float]`, `to-float [double]`), so a `convert`
  in a loop boxes per element, and for 29 other operation and carrier
  pairs (`cbrt`, `cosh`, `expm1`, `log10`, `tanh`, `trunc`, `hypot`,
  `clamp` among them). `+ - * /` and `sqrt` are primitive. Owed to C2.
- `raster.math/round` at both carriers and `raster.numeric/clamp` at
  float have no method with one carrier throughout, so they decline with
  `:method`.
- A fold with several carries returns the later ones through one small
  array per carrier, and three vjp fixtures box one value per call that
  crosses from top level into an extracted loop helper. Each loop reads
  its bound from the input length for the same reason. All three are the
  C2 items "loop box" and "`n-dim` `Object` helper".
- The layer test allows `raster.compiler.backend.intrinsics` by name
  (owed since 1.1).
- Slice 1 gate: five of the six workloads pass. `dot-product` and
  `cumsum` do not stage, each for a core gap recorded here (lazy-JIT
  cost of `raster.numeric` calls; the `scan` registry key).

Slice 1 gate work (2026-12-18). The gate is not met: `dot-product` and
`cumsum` do not stage, both for the lazy-JIT cost below.

- **Done: boxed operations.** `:scalar-operations` now treats a static
  call of `Math` or `StrictMath` over primitives and a primitive cast as
  primitive code, by structure and reflection, with no operator names.
  87 of 93 admitted operation and carrier pairs expand (62 before). Kept:
  `trunc` and `flipsign` at both carriers (an `if` in the body) and the
  two identity conversions, which staging replaces by their operand. A
  test asserts that set exactly. Allocation of the staged `float-sum` is
  56 bytes per call at 1,024 and at 4,096 floats (152 before); it never
  grew with the length, because the JIT removed the box.
- **Done: the `scan` directive by Var name.** The five built-in directives
  are also registered under their `raster.core/…` names, so a namespace
  with its own `scan` writes `raster.core/scan`. A test workload written
  that way stages and equals the lazy JIT.
- **Open: the lazy JIT keeps `raster.numeric` calls as interface calls.**
  Its chain (`bytecode.clj:5232`) has no step that expands scalar
  operations; each call reloads the Var root, calls an interface that
  returns `Object`, and unboxes. Measured cost against host arithmetic at
  4,096 doubles: `dot-product` +21 %, `cumsum` and `cumprod` +70 %
  (15,900 ns against 9,250 ns, load 2.2). So these three keep host
  arithmetic and do not stage. The fix is not local. Options: (a) move
  the expansion (`inline/operation.clj`, `callee.clj`, about 540 lines)
  into raster-core and run it in the lazy JIT, about 0.4 ms per body,
  which changes one float test's expectation and ends live redefinition
  of `raster.numeric` methods under compiled callers; (b) bind typed
  calls through a call site with a primitive return, which keeps
  redefinition; cost not measured; (c) leave it and let `compile-aot`
  and the staged route be the fast paths. To be decided with the user.
- **A literal seed of another carrier declines** with `:seed-carrier`.
  The walker narrows a bare `0.0` seed to the carrier of the first array
  operand also in a non-generic method over floats, so for
  `(reduce! [a 0.0] [xs] (n/+ a (n/to-double xs)))` the lazy JIT and the
  checked method differed (`31.619999408721924` against
  `31.61999977566302`). Owed to core: one rule for the seed.
- Today's `cumsum` is not bitwise stable on a NaN plus NaN step between
  interpreted and compiled runs (`7ff8…` against `fff8…`). Not fixed.

Research for 2.2 (2026-12-18; probes in `.internal/c1/h_probe*.clj`):

- **In the gated library no array region sits syntactically under a host
  `loop`.** DP5's regions are in the loop-free `dp5-step!`, between
  effectful calls (`f`, `acopy!`), and reach the solver loop by inlining.
  Regions under `if` occur only in `clip-grad-norm!`, under `dotimes`
  only in `dense-backward-dW-into!`. No gated method carries an array
  across loop iterations; all of them write caller-owned arrays in place.
- **The module DP5 fixture does not pass the checker** (`muladd` outside
  a `deftm` body, record field access typed `Any`, `Fn` arguments,
  `acopy!`, `make-cache`). No checked route can stage it until core's
  checker covers these. `muladd` yields a host `Math/fma`; a staged
  region must keep `fma` (`raster.math/fma` exists) to stay bitwise equal.
- **The checked AST has what staging needs** for regions under `:loop`
  and `:if`: `tc/array-region` is a per-node test and operands are locals
  of the host binders. Missing: an island case in the importer and in the
  resolved region IR; a selection rule for array-valued sites; `stage`
  cases for host control; a lowering of the resolved region to
  `:sequential`.
- **Three shapes for host control.** (a) Islands in walker-route code:
  each staged region is spliced as `:sequential` loops into the form the
  C2 route produces; about 300–450 lines; the host part keeps the
  walker's selection and the loop is not data. (b) Host control in the
  checked route (spec value V3): the importer's resolved region is the
  spine and array programs are equations in its blocks; single selection
  and the loop as data for storage and for C3; more than 1,000 lines,
  mostly checker and importer coverage (records, `Fn` calls, effectful
  array calls, inlining of callees). (c) Control inside V2: duplicates
  (b) and breaks the pure-equation contract. Both (a) and (b) start with
  the same step: islands in the importer, the resolved IR and `stage`,
  run by the interpreters. Choice between (a) and (b): open, with the
  user.
- **DP5's per-stage arrays** are passed to the user's `f`, which may
  retain them, so the reuse rule's escape condition fails on every route.
  Closing that C2 item needs a borrowing contract on `Fn` parameters.
- **Destinations.** `resource-semantics.md` says a write into a caller's
  array is a declared write, not reuse; the layout review's wording
  "under the reuse rule" was wrong and is corrected here. A destination
  is a frontend fact on a V2 result (the result is placed in a named
  input, which the program declares as written), verified separately:
  only the destination's own lane may be read as old contents, the write
  covers the whole extent, no later reader of the old contents, and a
  runtime identity guard against another input aliasing it. All gated
  writers (`sgd-step!`, `fill`, `dense-backward-dx-into!`, DP5's
  `utilde`, Adam with three results) fit this. `effect-map` is needed
  only for masked or indexed writes, whose users are in the finite-volume
  code (D1). Proposed: move its roadmap row to D1; the row is unchanged
  until the user confirms. The checked language has no source spelling
  for a destination yet (its directives are `broadcast`, `reduce!`,
  `scan`, `stencil!`, `muladd`), so the first step is in the IR only.
- The bitwise reference is the lazy JIT. The C2 note "bitwise equal
  AOT/lazy at t=100" was an observation of one run; the module test
  asserts t=0.05 and t=1 only.

Notes from 2.1:

- A valid program cannot reach the `:extent` refusal: the validator makes
  every array operand share its consumer's extent. The check stays as a
  guard.
- A consumer of arrays from two groups joins the later one, and the other
  value stays a row of its own loop. Fusing again then merges the two
  groups, so the pass is not idempotent there. To be settled when fusion
  runs to a fixed point.
- A right-ordered fold with no visible row stays a `scan` without rows,
  because the validator admits only a left `reduce`.
- The joint experiment's `shared-pointwise-values` test now feeds its
  graph planner the unfused lowering: V2 fusion leaves it nothing to
  share.

Core gaps, second pass (2026-12-18):

- **Done: a derived specialization carries its source lineage.**
  `register-parametric-specialization!` now records the lookups and a
  source entry for the derived method, with its concrete annotations.
  `par/axpy` stages and compiles at `:float`, bitwise equal to the lazy
  JIT at lengths 0, 1, 17 on finite and special values. Redefining the
  generic method makes the old guard decline with `:stale-source`. At
  `:float`, `sum` and `norm` decline with `:operation` (`[double float]`,
  the bare `0.0` seed) and `dot-product` with `:descriptor`.
- **Open: `broadcast` allocates like its first operand.** The walker
  takes the first array symbol in the body before the body's own type
  (`walker.clj:1350`). `compile-aot` is worse than the lazy JIT here:
  `widen` and `narrow` throw `ClassCastException` at the declared return.
  Allocating by the body's type breaks `par/scale`, which relies on the
  rule as a narrowing store (`alpha :- S` times `(Array T)` stored at
  `T`; its test pins a `float[]`). Options: an explicit conversion to `T`
  in `scale` (no generic spelling exists, the same gap as a zero of `T`);
  the checker's type of the expression passed to the walker; an explicit
  store type on the directive (`:like x`, which the walker has for
  `par/map`). The `:carrier-change` decline stays. To be decided with
  the seed rule: all three are one question, what a generic method writes
  for "the element type".
- Seen, older and not from this work: root `jit-aot-differential-test`
  has 6 failures and 1 error at `078c24cc`.

Slice 1 review (Opus, 2026-12-18) and its fixes:

- **Fixed.** The validator refuses a NaN literal that is not the canonical
  NaN of its carrier (the lowering lost the payload), a bound name that is
  not a simple symbol (it crashed the compiler without a decline), and an
  operation of arity 0. Staging admits a conversion only through the one
  generic function that declares its target carrier
  (`scalar-op/converter`). The operation cotangents and `scatter-add`
  accumulate with is named once (`scalar-op/accumulation`). The layer test
  reads the requires of all ten IR and pass namespaces of the slice and
  lists five exceptions by name. The lazy-JIT comparison also runs on NaN,
  signed zeros, infinities and subnormals, and a test checks that the
  lowering's method is the checker's selection at every site of the gate
  workloads (`stage` returns `:selected`).
- **A map that changes carrier declines** with `:carrier-change`. For
  `(broadcast [xs] (n/to-double xs))` over floats declared
  `(Array double)`, the lazy JIT returns a `float[]`: core's `broadcast`
  allocates like the first operand, against the declared type. The staged
  program is right, but the routes would disagree. Owed to core; a fold
  whose carrier differs from its elements is not affected. Closed by step
  4d of [package C1a](package_C1a_consolidation.md#step-4-the-typed-program):
  a map has the carrier of its body on both routes and is staged.
- **Equal lengths are the contract of the compiled entry.** All array
  operands of one operation share a size, and the entry throws
  `{:reason :size}` otherwise. The lazy JIT iterates over the first
  operand's length: a shorter first operand returns a value, a longer one
  throws an index error. Both behaviours are pinned in a test. Proposed,
  not yet confirmed by the user.
- **For slice 4:** sizes are read from array lengths, so a flat rank-2
  array cannot fix two sizes; it needs shape arguments.
- **For the owed operations:** `scalar-op/method` looks a method up by one
  carrier. Comparisons that produce flags, `pow` with an integer exponent
  and float `round` and `clamp` need a lookup keyed by a tag vector.
- Layer exceptions now listed in the test: `ir.scalar-op` to
  `backend.intrinsics`; `passes.stage` to `raster.core` and to the
  TypedClojure extension; `passes.derivative` to `raster.numeric`;
  `passes.scan-fusion` to `raster.compiler.pass`.

Found in 1.3e, both open:

- **`raster.numeric` calls cost time in the lazy JIT.** `dot-product`
  spelled `(n/+ acc (n/* a b))` is bitwise identical but about 21 %
  slower at 4,096 doubles (about 5,080 ns against 4,180 ns, separate
  JVMs, load 1.1 to 4.4). The walked body keeps `.invk` calls where host
  arithmetic is inline. `sum` (+2 %) and `norm` (+5 %) were kept.
  `dot-product` stays on host arithmetic and does not stage until the
  scalar route inlines these calls or 1.4 replaces the route for it. The
  `axpy` rewrite of 1.3c was not timed and is owed the same check.
- **The two frontends disagree on a bare `0.0` accumulator.** In an
  `(All [T])` method the walker narrows it to `T` (`nn/softmax` relies on
  this), so the float fold runs in float. The checker reads it as
  `Double`, so at float the fold would be a mixed `[double float]`
  operation, which staging declines. Float staging is blocked earlier by
  the missing lineage, so nothing diverges today. Owed to core: a spelling
  for a zero of type `T`.

Older root-tree errors seen while checking 1.3c (present with and without
the `axpy` change): `raster.polymorphic-scalar-dtype-test`
`leaky-relu-is-element-typed` (a `Float` cast to `Double` in the compiled
`leaky-relu-backward` at float) and `optimizer-kernels-are-element-typed`
(no `pow` method for `[Float, Long]`). `raster.par-test` passes.

Owed from 1.3b: the method entry has no return tag, so staging reads it
from the importer's verified result slot; `raster.numeric/floating-operation`
and `double-operation` remain for two experiment callers (`checked_ad.clj`,
`checked_array_cases.clj`);
`norm` (a fold inside `sqrt`) waits for regions inside scalar code (1.4).

Owed from 1.1: comparisons and flag carriers; unary minus; the operation
table sits in `raster-core` under `backend.intrinsics`, so `ir.scalar-op`
reads against R2's direction by name (it becomes an op-descriptor facet);
the experimental C lowering knows only `+` and `*` and declines the rest.

Decided with the user (2026-12-19):

- **Host control goes into the checked route** (the spec's V3): the
  checker and importer admit `loop` and `if` around array operations, and
  the loop is data for storage placement and for reverse AD. Staged
  islands spliced into walker-route code are not built. The ODE and
  train-step gates wait for the checker coverage this needs.
- **A destination is spelled as a destination argument of `broadcast`.**
  This is an addition to the core language.
- **`effect-map` moves to D1.** Its users are the masked and indexed
  writes of the finite-volume code. Whole-array writes are covered by
  destinations.
- **A literal does not fix the precision of generic code.** The proposal
  "a literal keeps its JVM type" is rejected: a method written once must
  stay in `float` when it is compiled for `float`, and a bare `0.0` seed
  or constant must not widen it to `double`. That was the reason for the
  bytecode backend in the first place. The rule for literals is therefore
  the walker's adaptation, written down and implemented by the checker;
  its exact statement follows the research below.
- **`raster.numeric` calls in the lazy JIT**: see the research below. My
  first reading, "inherited, not new", was wrong for `dot-product`.
- **Still open: unequal lengths** at the compiled entry.

Research for the literal rule (Opus, 2026-12-19; probes under
`.internal/c1/lit_*`, 22 cases at four signatures, compared by raw bits):

- **The walker has four mechanisms and no stated rule.** The typed macros
  cast every number in a `broadcast` or `reduce!` body to the first
  array's carrier (`typed_macros.clj:135`, `:177`; not `scan`); a
  method-wide element dtype narrows `Double` literals in bindings, seeds
  and call arguments (`walker.clj:796`, `:1099`, `:1422`); a loop slot is
  widened after the fact (`walker.clj:828`); and a concrete method with
  only array parameters is walked at definition time without the dtype
  (`core.clj:243`).
- **Its consistent results are what the library relies on**: generic
  code at float computes in float. 210 `(All [T])` methods contain a bare
  decimal literal; `nn/softmax`, `nn/cross-entropy`, `par/sum`, `norm`
  and `dot-product` at float equal hand-written float folds bitwise.
- **Its side effects are bugs**: a decimal literal over an integer array
  becomes `(long 0.5)`, so the result is zeros; a fold whose update is
  double but whose seed is stamped float rounds the accumulator to float
  before every add; a method with a float and a double array narrows
  literals used only with the double array; a concrete array-only method
  gives different bits on the lazy route and `compile-aot`; an `if`
  branch literal makes a scalar method return `Float` or a boxed
  `Double` by branch; a second `reduce!` accumulator is silently dropped.
- **A hole in staging**: for `[xs :- (Array float), ys :- (Array double)]`
  with a literal used on `ys`, `stage` accepts the program and the lazy
  JIT returns other bits. `:seed-carrier` does not see it.
- **Proposed rule** (to be confirmed by the user): a number literal has
  no precision of its own. It takes the carrier of the value it is
  combined with (the other operands of its operation, the other branch of
  its `if`, the update of the fold it seeds, the parameter or declared
  result it is passed to), rounded to nearest. A literal that meets
  nothing becomes `double` or `long`. A decimal literal never takes an
  integer carrier. A finite literal that would become infinite, or a
  nonzero one that would become zero, is refused at compile time.
- **Result type of a map**: the body's carrier after adaptation; the
  declared type is checked against it, not converted at the store.
- **Size**: about 270–350 source lines (a literal element in the
  importer's carrier lattice with one re-pass for carries, a handler so a
  literal argument to an `(All [T])` callee unifies, the map allocation)
  and 150–250 test lines.

Research for lazy-JIT calls (Opus, 2026-12-19; `.internal/c1/lazy/`,
interleaved forks, load 2 to 6):

- **`dot-product` is a v0.3 regression.** On `main` a global typed call
  is an `invokedynamic` site bound to `compute_prim` and relinked by a
  root watch. `ec96a6c1` (2026-12-16) replaced it with a `Var.getRawRoot`
  read per call, to select the receiver before the operands and to
  convert any `Number` a replacement returns (`jvm-float.md`). C2 removes
  the box; what stays per element is the volatile root read and the
  receiver check: +7 to +11 % at 4,096, +14 to +18 % at 10⁶.
- **`cumsum` and `cumprod` never reach the bytecode JIT**, on `main`
  either. A signature of arrays only gets no typed interface
  (`types.clj:437`, read at `core.clj:243`); the Clojure compiler
  compiles the body and boxes the accumulator, 24 bytes per element. The
  1.3e attribution to interface calls was wrong.
- **Done 2026-12-19.** A global typed receiver is read with
  `invokedynamic "root"` (`raster.runtime.callsites/root-bootstrap`,
  `bytecode.clj` `emit-root-read!`). Interleaved forks, load 3.3 to 4.9:
  `dot` in the `raster.numeric` spelling against host arithmetic goes
  from +7 % to between −2 % and +4 % at 4,096 and from +18 % to equal at
  10⁶. New `root-callsite-test` (7 tests, 34 assertions): redefinition
  under C2-compiled callers, one shared watch, weak sites, a concurrent
  swap. One difference: `unbindRoot` does not notify watches, so a linked
  site keeps its root until `callsites/invalidate!`. Left on
  `getRawRoot`: the guarded source-call receiver (`bytecode.clj` near
  3005). Pinned as a known limitation: a compiled caller does not see a
  new, more specific method.
- **Fix for the first, chosen:** the Var root becomes a call-site
  constant (`invokedynamic "root"` with a `MutableCallSite` relinked from
  a root watch); the rest of the v0.3 sequence stays. Prototype: `dot` at
  host speed at 10⁶ (930–937 µs against 932), 202 assertions of the JVM
  backend tests pass, redefinition of a same-signature method stays live
  under hot callers. About 100 lines.
- **Fix for the second, open:** array-only signatures on the typed
  interface and the lazy JIT. With both fixes `cumsum` in the
  `raster.numeric` spelling is within noise of host arithmetic. It ends
  the definition-time walk that is mechanism 4 of the literal research,
  so it is decided with the literal rule.
- Rejected: a primitive-returning interface method (no gain; the box is
  already removed), `invokestatic` and operation expansion in the lazy
  JIT (both end live redefinition; no index of lazily compiled callers).
  Since 2026-12-27 compiled code follows its basis, so scalar operations are
  static calls ([package C1a, step 6](package_C1a_consolidation.md#step-6-a-training-step)).
- Not addressed: about 400 ns and 344 bytes of generic dispatch per REPL
  call; an already compiled caller does not see a new, more specific
  method (older than all of this); CLAUDE.md's 1.5 ms first-call latency
  is stale, measured about 11 ms.

Literal rule in the checked route (2026-12-19). Replaced by step 4d of
[package C1a](package_C1a_consolidation.md#step-4-the-typed-program): the
importer reads the typed program, and staging has no model of the walker.

- **Done.** `checked/adapt-literals` runs between import and
  `verify-abi`: a literal element below the carriers, a forward pass,
  carries decided by their recurrence with bounded re-passes, defaulting
  parents-first, then re-selection of every site whose operand carriers
  changed. A `let`-bound constant is re-materialized per use. An
  out-of-range literal declines `:literal-range`. A literal argument of a
  generic with no arm for its JVM class is checked against the parameter
  (`tc_extensions.clj`, `-invoke-special :default`). Staging stages
  literal seeds and operands at float; a rank-zero float result declared
  double gets a `convert` equation.
- **Gate.** Generic and concrete float cases (seed, literal operands,
  integer literal, `let`-bound literal in a map and a fold, scan,
  `alpha :- T`), `par/sum` and `par/norm` at float stage and equal the
  lazy JIT bitwise at lengths 0, 1, 17 and on special values. Every
  double workload is unchanged. Port gate: compiler 306 tests / 8,159
  assertions, core 259 / 3,583.
- **Literal-seeded fold carries, done.** For a `reduce!` or `scan` whose
  seed is a literal (`checked/literal-seed`: a constant, a `let`-bound
  constant or a closed literal term), the checker assumes the carry at
  the first array's element carrier, reads the step's carrier from the
  importer (`update-carrier`), and checks once more at a wider carrier
  when the step is wider. `(reduce! [m 0.0] [xs] (n/max m xs))` at float
  stages and equals the lazy JIT bitwise. A test asserts that the
  checker's carry carrier equals the importer's for every such fold.
  Port gate: compiler 307 / 8,261, core 261 / 3,601. An integer-seeded
  fold over doubles now checks (double carry); it failed before.
- **Still not met at float.** `nn/softmax` passes the checker and declines
  `:initial` in staging: a literal term such as `(n/neg-inf-val 0.0)` is
  not admitted as a fold seed. `nn/cross-entropy` fails the checker: an
  `if` with a literal branch is typed `(U Float (Val 0.0))`, so `n/+`
  falls to `[Number Number]`. A literal operand with a mixed method,
  `(n/* 0.1 xs)`, is typed `Double` by TypedClojure and corrected only by
  the importer.
- **Debt: the rule is patched into the checker per construct** (call
  arguments, fold carries; `if` branches and operands still open), next
  to the importer's one pass. To be replaced by one mechanism; design
  review commissioned 2026-12-19.
- **Debt: staging models the walker.** `stage/walker-carrier` and
  `literal-route!` predict the carrier the lazy JIT gives each literal and
  decline `:literal-route` (cases `:seed`, `:definition-walk`,
  `:mixed-arrays`, `:operand`) where it differs from the rule. This
  closes the `mixed-lit` hole. It is removed when the walker follows the
  rule or is retired; the staged program is the specified one.
- Not literal problems, still declined: comparisons in a region
  (`:operation`), a literal-only map body (`:carrier-change`), a decimal
  literal over an integer array (`:checker`).

Review of the literal mechanism (Opus, 2026-12-19;
`.internal/c1/literal_mechanism_review.md`, prototype
`.internal/c1/literal_mechanism.patch`):

- **F1, silent route difference.** Staging exempts every integer literal
  outside a typed macro from `:literal-route`. `(n/max 3 fold)` and
  `(n/pow fold 2)` at float stage and return a value; the lazy JIT throws
  "No matching method". The exemption holds only where the walker finds a
  registered promotion method.
- **F2, against the specification.** A call of literals is classified as
  a literal term whenever it returns `float` or `double`, so
  `(n/to-float 0.0)` counts as a literal and the checker types a carry
  seeded by it `double`. Nothing wrong stages today.
- **F3.** Carries are fixed from the recurrences known in one pass. A
  loop with two literal-seeded carries where one feeds the other declines
  `:recur-carrier` although the rule types it. No wrong values found.
- **No single place inside TypedClojure.** Its application takes the
  first arm in registration order, its loops type a binding by its
  initial value, and an intersection literal type is `Nothing`. The
  importer is the one owner; the checker only has to stop failing.
- **Recommended mechanism**, prototyped (60 tests, 1,703 assertions pass;
  4 fail, all pinning today's disagreement): in checks made for the
  checked route only, a number `(Val v)` is a subtype of each carrier `v`
  fits (R1), and a loop binding seeded by a literal is checked at the
  narrowest carrier that closes (L). This deletes the
  `-invoke-special :default` override, which is global and also changes
  the lazy JIT's binding-tag checks, and the importer round trip for
  fold carries; about 100 source lines fewer. It makes
  `nn/cross-entropy`, `(n/* 0.1 xs)` and user loops check at float.
- **Staging's walker model**: no decimal misprediction found; replace the
  per-literal prediction by a guard by class (typed entry, one array
  carrier, every decimal literal at that carrier).
- Smaller: the carrier lattice is written four times
  (`checked.clj:198`, `tc_extensions.clj:373`, `stage.clj:102`, next to
  `raster.types.promote`); `verify-abi` admits a narrowing `d2f` for a
  declared `Float` over a double body against its own comment (older).

Review defects F1 to F3, fixed 2026-12-19:

- **F1.** A mixed method records on its dispatch-table entry that it is a
  promotion of the homogeneous method (`dispatch/record-promotion!`,
  written by `def-mixed-arithmetic`). Staging admits an integer literal
  outside a typed macro only where the walker's method at `long` is such
  a promotion; otherwise `:literal-route` case `:integer-operand`.
  `(n/max 3 fold)` declines at float and double, `(n/pow fold 2)` at
  float.
- **Owed:** `(n/pow fold 2)` at double also declines, although the lazy
  JIT runs it through `pow [Double Long]` and returns the rule's value.
  That method is a promotion in meaning but not registered as one.
- **F2.** `checked/literal-term?` is the one definition: a call of
  literals is a term only if at each carrier its literals fit the method
  there returns that carrier. `to-float` and `to-double` are not terms.
  Consequence: `(n/sqrt 2)` with an integer literal is a value, not a
  term.
- **F3.** `carry-fixpoint`: all literal-seeded carries rise together to
  the join of their uses and non-literal recurrences until nothing
  changes, then the undecided ones default. Tested in both listing
  orders.
- `checked.clj` reads the carrier lattice from `raster.types.promote`.
  Copies that remain: `tc_extensions` (`literal-parameters`,
  `promote-numeric-types`), `stage.clj` (`tags-of`, `carriers`,
  `array-carriers`), the domain list of `def-mixed-arithmetic`.
- Port gate: compiler 308 tests / 8,283 assertions, core 263 / 3,772.

## Not in C1

* The GPU values V5–V9 (D1, D2).
* Reverse AD beyond what already runs on the ordered IR (C3).
* The families listed for later packages under "Inherited functionality".

## Layout review (2026-12-18)

Read against `ir.soac-dialect`, `ir.abstract-value`, `ir.parallel-program`,
`ir.segop` and `ir.numerical-contract` in the root tree.

**The envelope is already the same.** `ir.ordered` is a fragment of the
inherited TypedSOAC surface, not a different IR:
`(soac-program facts [(= id [result…] (kind attrs [array…] [capture…] lambda))…] [output…])`
with `(lambda [param…] (region [(let-value local dtype init)…] [result…]))`.
Value descriptions carry the inherited `AbstractValue` keys; the new
validator requires most of them to be empty. Growth is therefore a matter
of admitted cases. The cases, and where each is first needed:

| Area | Inherited | New today | Change |
| --- | --- | --- | --- |
| Values | `AbstractValue` record: kind (tensor, record, opaque), dtype, symbolic shape, logical layout, representation, memory space, placement, sharding, ownership, effects | plain map, tensor only, rank ≤ 1, integer shape, the rest empty | Port the record and its validator (127 lines) as the one description of a value. Admit symbolic shape in slice 1, rank 2 in slice 4. The remaining keys stay required-empty until their package |
| Program facts | values, inputs, equations, effects, diagnostics, provenance, attributes | values, inputs, equations, effects | Add provenance in slice 1: the bridge has the source site, and reports and declines need it (R3, R4) |
| Equation facts | effects, aliases, provenance, attributes, `:result-storage` | effects and aliases, both empty | Provenance in slice 1. `:result-storage` in slice 2, written by the storage plan, never by a rewrite |
| Region | symbols, literals, `if`, `do`, `let*`, `.invk` and calls, `scalar-convert`, `write` | symbols, literals, `+`, `*`, `select` | Slice 1: calls with a descriptor and `scalar-convert`. `if` stays distinct from the eager `select`: a guarded division must not evaluate the discarded arm |
| Operations | `scalar`, `map`, `reduce`, `scan`, `scatter`, `effect-map`, `stencil`, `segmented-reduce`, `contract`, `product-reduce`, `segmented-fold-map`, folds | `scalar`, `map`, `reduce`, `scan`, `gather`, `scatter-add` | One form per roadmap row. `gather` and `scatter-add` are new and stay |
| Reduction law | `:algebra` certificate per accumulator; order implicit | `:order :left` or `:right`; no certificate | Keep both keys. Order is the meaning; the certificate is evidence that a different order is equal up to a stated model. Neither is a permission (below) |
| Captures | rank-zero operands plus `:stable-array-captures` | rank-zero only | Array captures arrive with gather inside a lambda and with stencils |
| Effects | `effect-map` with explicit destinations and a conflict contract per write | none | **Missed in the first roadmap.** Slice 2, see below |
| Host control | `ParallelProgram.source`: the host form around the equations | none: a method is staged whole or declined | **Missed in the first draft.** See below |
| Schedule | `ProgramEquation.operations`: `SegMap`, `SegRed`, `SegScan`, `SegStencil`, `SegFoldMap`, `SegContract`, each with space, level, grid, phase | none | Port the records without `KernelGrid` computation. `ir.segop` requires `runtime.hardware`; the compiler never probes a driver (§5.3) |

**Two gaps the review found.**

1. *Writes to caller-owned arrays.* `map-void!` is the most used array
   form after `broadcast` in the libraries (ode 3 files, dl 3, quant 3,
   abm 1, runtime 1). The inherited IR represents it as `effect-map`: every
   destination explicit, every write with an injectivity proof or a
   commutative-reduction contract. The new IR is purely functional. The
   plan: keep V2 functional and express an in-place update as a map whose
   result takes a caller-owned destination under the reuse rule, with the
   destination in `:result-storage`. Writes that are not a whole-array
   result (conditional or indexed writes) need the `effect-map` form
   itself. Both belong to slice 2, because both rest on the storage
   verifier.
2. *Array equations inside host control.* DP5 runs `broadcast` and
   `reduce!` inside a `loop`. A whole-method bridge declines it, and its
   11 per-stage arrays would never reach the storage plan. V3 exists for
   this: equations on an ordered spine, embedded in the host form. Since
   the JVM lowering emits loops into the scalar route anyway, the host
   form is the scalar-route form and a staged region is an island in it.
   Decision 4 changes accordingly: the bridge stages maximal array regions
   of a method and leaves the rest to the scalar route; it declines a
   region, not the method. Slice 1 stages straight-line regions. Regions
   under `loop` and `if`, with storage hoisted out of the loop, are
   slice 2.

## Numerical policy

Three things are kept apart.

| | What | Who writes it | Where |
| --- | --- | --- | --- |
| Meaning | The order of a fold; where a conversion rounds | the frontend, from the source | equation attributes (`:order`, `scalar-convert`) |
| Permission | What may differ from the meaning: `:reassociate`, later contraction and approximate intrinsics | the user, per compilation or per definition | program facts, key `:numerical-policy`; default `{}` |
| Attestation | What a pass actually did: `:exact`, `:reassociated`, `:bounded-error` | the pass | the inherited `ir.numerical-contract` value (202 lines), ported |

A pass may produce a non-exact attestation only if the permission is in
the program facts, and the validator checks exactly that. A certificate in
`:algebra` is evidence a pass needs in addition; it never substitutes for
the permission. `ir.numerical-contract` requires `backend.intrinsics`
today, which breaks R2; the port cuts that edge.

Entry spelling, proposed: `(compile-aot #'f :numerical-policy {:reassociate true})`.
The report lists each reduction as ordered or reassociated, with the
reason.

## Users of each family

Static count of library files using each form (compiler and `par`
excluded). It shows who waits for which roadmap row; it is not a measure
of which passes fire.

| Form | Library files |
| --- | --- |
| `broadcast` | dl 5, ode 3, sci 2, nn 1, ad 2 |
| `map-void!` | quant 3, ode 3, dl 3, runtime 1, abm 1 |
| `reduce!` | sci 3, ode 2, dl 2, nn 1, linalg 1 |
| `par/map`, `pmap`, `map2!` | dl 2, sci 1, nn 1, ad 1 |
| `scan` | ad 2, dl 1, abm 1 |
| `contract` | linalg 1, dl 1, ad 1 |
| `gather`, `scatter!` | dl 1, ad 1 each |
| `stencil!` | ode 1 |
| `collect!`, `atomic-add!`, `active-ids!`, `rng-fill!` | abm only (plus one gpu file) |
| `reduce-by-key`, `product-reduce!`, `segmented-fold-map!`, `butterfly!` | none in the libraries; tests only |

Downstream checkouts on this machine: `foerster-raster` and
`foerster-marketing` use `par/reduce`, `par/map` and one `par/scan`;
`pretrained-rstr` uses `par/map!` and `par/axpy`. 41 root test files
compile through the root AOT entry (compiler 15, ad 10, dl 5, others 11).
Which parallel passes each needs was not measured; that takes a run of
each file under the pass observer and is done per slice, for the files
the slice claims.

## Budgets

Set when each slice is briefed, from the files it names. Slice 1 as a
first figure: 1,800 source lines and 1,500 test lines, against 760 source
lines in the module's array passes today and about 550 lines of bridge
code under `design/v0.3`.
