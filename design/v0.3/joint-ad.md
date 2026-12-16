# Joint array AD and optimizer experiment

This is a B2 experiment outside the published classpath. It tests the
[transformation boundaries](numerical-model.md) against native C and OpenCL.
It uses the [existing scalar AD experiment](ad-residency.md) and root
runtime. It does not enable automatic selection in a user program.

See [inspectable compiler passes](compiler-passes.md) for the subsequent
pass split, mixed AD checks, TypedSOAC bridge and group-parallel schedule.

## One path through the six phases

1. [Equation construction](joint.clj) imports the exact Double add and
   multiply witnesses of the checked frontend for straight-line lane maps.
   It checks the source and selection at staging time without executing a
   numerical target. The result is a frozen value. Re-stage after a change.
   More general programs use a data builder. Each ordered equation names
   existing input slots and has a concrete FP64 width. The interpreter,
   linearization and both backends use the same graph.
2. Differentiate array equations by lifting the scalar partials and adding
   linear operators for data movement. A projection sends each position to
   one group by an index vector or a periodic stride. Gather and ordered
   scatter-add are transposes. Prefix and suffix inclusive sums are
   transposes. Sum and broadcast are projections with one group. A
   row-major matrix-vector contraction uses column gather, multiply and
   row accumulation. The scalar and array passes use the same reverse
   traversal. Both push and pull expand to ordinary equations. A test
   differentiates a gradient again.
3. At the cut between primal and derivative equations, collect every
   original slot read by the derivative, including a direct output. The
   [split plan](joint_plan.clj) borrows input planes, reuses visible
   primal results and adds only missing residuals. For least squares
   differentiated in the weights, the matrix stays borrowed and the error
   vector is saved. The original predictions, products and squares need
   no delayed copies.
4. Inline single-use, unobserved pointwise and gather expressions into
   consumers. Preserve shared computations, reduction order and scan
   order. Fused leaves are live until the final consumer reads them.
   A separate schedule enumerates complete periods in panel, group and
   within-group order. This is the original increasing index sequence.
   Partial periods and irregular indices keep the original loop.
5. Allocate private arrays by last use. A slot is reusable only after its
   final reader and only if its capacity suffices. Recompute the plan
   before code emission and check interval overlap. Input bindings and
   sizes are validated separately. [Delayed execution](joint_resident.clj)
   uses D2 leases on distinct root allocations and synchronous OpenCL
   completion. It refuses overwrites, accepts multiple seeds and leaves
   uncertain buffers quarantined. It holds the entire input slab while
   borrowing even a single plane. Smaller leases require finer bindings.
6. [Training](joint_examples.clj) adds the learning rate and weight update
   to the same derivative graph. Loop feedback is simultaneous. A lane
   reports the last pre-update loss and post-update weights. One launch
   can run all iterations without a gradient or activation transfer. Each
   work-item processes a complete independent problem serially, with
   parallelism across problems.

The small example uses rows [1,0], [0,1], [1,1], observations [1,2,3]
and initial weights [0,0]. The squared error is 14. A seed of −0.5 gives
the unit-variance Gaussian log-likelihood gradient [4,5] in the weights.
This checks a Foerster-style numerical target. There is no inference engine
or Foerster dependency in this experiment. With seed 1 and signed step
−0.1, the first weights are [0.8,1.0]. After 60 steps the weights are
within 0.000001 of [1,2].

## Interactive compiler work

Use JDK 25 from the repository root. Set RASTER_CC to Clang if necessary.
The device tests require OpenCL with cl_khr_fp64. The REPL requires
nREPL 1.3.1 and listens on a random loopback port. Stop it with Ctrl-C.

```sh
design/v0.3/check-joint repl
```

In another shell set PORT to the printed number. This example changes the
schedule while retaining the same checked graph.

```sh
clj-nrepl-eval -p "$PORT" <<'CLJ'
(require '[joint-examples :as ex] '[joint-plan :as p] '[joint-runner :as r])
(def spec (ex/optimizer 3 2))
(def args [[1.0 0.0 0.0 1.0 1.0 1.0] [0.0 0.0] [-1.0 -2.0 -3.0] [1.0] [-0.1]])
(doseq [opts [{:fuse? false :reuse? false} {} {:factored? true}]]
  (let [plan (p/plan (:graph spec) (merge spec opts))
        b (r/batch plan [args] 60)]
    (prn (select-keys plan [:fused :intervals :buffers :scratch :state]))
    (r/gpu! b)
    (prn (r/unpack b))))
CLJ
```

Use `(p/source plan :opencl)` to inspect generated code. Reload the changed
pass with `(require 'joint-plan :reload)`, rebuild the plan, and run
`(require 'joint-cases :reload)` followed by
`(clojure.test/run-tests 'joint-cases)`. Reload changed dependencies
explicitly in dependency order. Do not reload the OpenCL runtime while it
owns live allocations. Kernel registrations are scoped to a fresh arena
and a unique entry per invocation. The wall cost of clj-nrepl-eval for
a warm inspection was around 0.13–0.2 s here. Cold loading of the compiler
and runtime took about 7.6 s after nREPL startup.

The independent checks below have no nREPL dependency or session state.

```sh
design/v0.3/check-joint test
design/v0.3/check-joint probe
```

## Interpretation limits

The array IR is an executable specification for a future TypedSOAC pass.
It duplicates a small slice of expression and fusion functionality for
comparison. Port the rules into the canonical dialect before shipping.
The source adapter accepts checked straight-line arithmetic only. The
array builder has fixed, positive extents. There is no general einsum,
dynamic indexing, arbitrary differentiation of effectful code, automatic
choice of AD mode or change to value+grad. Dense scatter sums start with
positive zero, including empty groups. A zero component of a dense seed
participates in multiplication. Entirely passive outputs and unused
requested input ports decline. Transposition represents the formal
linearization, with ordinary FP64 rounding at each step. It makes no
claim of bitwise pairing between forward and reverse evaluation.

This compiler checks trusted experimental IR, assumes sequential edits
and uses conservative emission budgets. The tests cover finite differences,
pairing, scalar source invalidation, repeated ports, delayed storage,
malformed graphs, aliasing proposals and target agreement. The existing
Ansatz results concern local scalar laws. They do not prove the array
rules, schedule or emitted code.

## Measurement snapshot

One fresh process on JDK 25, Clang 22 and RTX 3080 Ti, driver 620.73.04.
Median wall milliseconds over 21 synchronous calls after six warmups.
The 31×7 workload runs 512 independent fits of 12 steps. The 608×4
workload runs 128 fits of five steps. Every timed variant is checked
against the other generated outputs. The separate test uses the graph
interpreter and an analytic small example.

| Shape | Schedule | Private scratch doubles per lane | Native C ms | OpenCL ms |
| --- | --- | ---: | ---: | ---: |
| 31×7 | Materialize | 1,114 | 9.60 | 1.65 |
| 31×7 | Fuse | 108 | 8.67 | 1.02 |
| 31×7 | Fuse and reuse | 100 | 8.80 | 0.97 |
| 31×7 | Also factor indices | 100 | 4.76 | 1.08 |
| 608×4 | Materialize | 14,001 | declined | declined |
| 608×4 | Fuse | 1,833 | 7.17 | 3.36 |
| 608×4 | Fuse and reuse | 1,828 | 6.83 | 3.30 |
| 608×4 | Also factor indices | 1,828 | 6.93 | 2.81 |

Scratch counts exclude feedback state (seven or four doubles), input and
output storage, and codegen temporaries. They are declared array capacities,
not measured device memory usage. The experimental private budget is
8,192 doubles including state. This is a diagnostic choice, not a hardware
limit. It rejects the large materialized program before either compilation.

The CPU path includes ordinary FFM heap staging and runs a serial lane loop.
OpenCL uses preuploaded buffers and includes launch and completion. Packing,
compilation and GPU transfers are outside the timer. Each call starts from
the same weights. These measurements do not rank devices end to end.
Absolute times and even schedule rankings varied on this shared host. For
example, an earlier 31×7 OpenCL run took 0.61 ms materialized and 0.69 ms
fused. Keep proposals, semantic checks and hardware evidence separate.
The next useful experiment is to place reductions across work-items and
measure the tradeoff against private memory and ordering constraints.
