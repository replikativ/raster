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
4. **The frontend stages a checked `deftm` into V2** (the experiment's
   bridge, moved into the module). A method outside the fragment is a
   reported decline (R4). The caller then gets the C2 sequential
   expansion, and the report says so.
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
| Map–map, map–reduce, write–read and scan fusion (`typed_soac_fusion`, `write_read_fuse`) | C1 slice 2 |
| JVM SIMD (`par_simd`, `segop_simd`) | C1 slice 3 |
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
| 2 | Map–map and map–reduce fusion as checked V2 rewrites; storage placement and the reuse rule's verifier | "map then reduce" allocates no array; "map then map" allocates one; every refused reuse has a named condition |
| 3 | SIMD maps, then SIMD reductions under a policy | Maps bitwise equal and within 10% of the inherited SIMD time; a reduction without permission is bitwise equal to the ordered result |
| 4 | Rank 2 and contraction, with BLAS as a registered intrinsic | MLP forward equal to uncompiled `deftm`; no workload name in a pass (R6) |

Slice 4 is what the C3 train-step gate needs. Slices 1–3 are enough to
move `par_simd_test` and the typed fold tests off the root JVM branch.

## Not in C1

* The GPU values V5–V9 (D1, D2).
* Reverse AD beyond what already runs on the ordered IR (C3).
* The families listed for later packages under "Inherited functionality".

## Still owed in this brief

* A caller table for the inherited parallel route (which root tests and
  workloads need which family), as C2 has for the JVM branch.
* Line budgets per slice.
* The numerical-policy value: where a program states that a reduction may
  be reassociated, and who may set it.
