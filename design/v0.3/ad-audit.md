# Phase A · Automatic differentiation

Static audit of 0.2 at `676ac1f2`. Paths below start at `src/raster/`. The AD facade,
`ad/**` and `compiler/ad/**` total 19,063 lines. The three largest files contribute
13,489. This note proposes boundaries for C1–C3. No new performance results are claimed.

See the [checked AD and CUDA residency experiment](ad-residency.md) for
the later v0.3 boundary tests and proposed memory contract.

**Keep reverse AD inside the compiler for the first extraction.** The compiler inliner
and AD still call each other. Resolve those dependencies before considering a separate
artifact. Keep the [existing linearization contract](../autodiff.md) and extend the
checked program envelope one family at a time. The claim that AD consumes V2 describes
the target. Most gradient users currently enter through V1.

## What executes today

| Entry | Preparation and execution |
|---|---|
| `ad.forward/derivative`, `gradient`, `jacobian` and `ad.jet` | Overloaded Dual or Taylor arithmetic through regular dispatch. The Dual gradient supports chunking. These capabilities can live with core. |
| `ad.reverse/value+grad` (default) | `reverse.clj:5993,7667` selects and prepares the walked body. `ad-prepare` (5133) inlines composites, projects products, lifts loops, materializes maps and hoists bindings. `transform-body` (4087) builds primal and pullback forms. `compiler/ad/flatten` seeds a scalar loss and recovers a flat program with positional gradients. Runtime evaluation and compiler inlining share this preparation. |
| `vjp` and owned helpers | `reverse.clj:4204–4640` caches paired functions by definition and template generations. A pullback retains primal state. If a derived call lacks portable source ownership, `prepare-value+grad` can reenter through the selected JVM emission. Exact method, operand completion order, physical return carrier and live dependency guards are essential. |
| `ad.jvp/jvp` | A separate tangent fold over prepared forms uses template rules. JVP and higher-order coverage differ from VJP. This is distinct from `value+grad :mode :forward`, which evaluates with Dual seeds per active scalar. |
| `:representation :normalized-scalar` | Opt-in runtime JVP or reverse gradient. `normalized_scalar.clj:3622` requires homogeneous Float or Double parameters, builds checked primal, linear and transpose equations and guards the generated runtime. Both APIs reject `:compile? true` on this representation. |
| Typed array programs | `normalized_scalar.clj:2936,3254` handles selected maps, indexed maps, reductions and segmented forms. `normalized_program_bundle.clj:190–276` validates and adapts maps, ordered map sums and indexed maps. CPU and leased device adapters consume these families separately. A valid V2 program alone does not imply a derivative or a runnable device plan. |

The source path already reuses parts of the typed frontend. It projects fresh maps at
the end of preparation. Full typed routing can happen **after** constructing the gradient.
Keep the unscheduled typed source as the derivative authority for migrated regions.
Retain ordered host control around unsupported regions when its derivative is known.
An unsupported active operation must decline explicitly.

## Changes to the module ledger

- **B1/B3.** Move the eleven `sci.special` Dual extensions at `ad/forward.clj:583–709`
  to sci. Assign `ad.jet` to core as in §3 and check its two-argument constructors against
  the unary declarations at `compiler/core/tc_extensions.clj:54,112`. The aggregate
  `raster.ad` requires reverse and belongs with compiler. Isolate the `value+grad` branches of `sym/fn_algebra.clj:177,257`
  in integration code with both dependencies. Keep core and sci classpaths independent
  of reverse. Move registrations for scientific and DL templates to their owning packages
  through a lower-level rule interface or explicit integration namespaces.
- **C1.** Preserve numerical policy and checked contraction views in compiler.
  `normalized_scalar.clj:2178,2223–2238` uses extent evaluation and contraction facts.
  `reverse.clj:2954` calls `index-expression/lower` solely to check replay grammar, pulling
  in KernelBody. Factor out shared index admission and extent arithmetic. GPU owns
  emission and launch geometry. Replay must retain original conversions and array roots.
- **C2/C3.** `passes/scalar/effects.clj:67,88` dynamically loads `dl.loss` and reverse
  while building the Beichte context. `reverse.clj:61` imports `dl.nn` eagerly. Moving
  templates alone leaves these edges. Register effects from clients and test both load
  orders. Replace the return call from `passes/scalar/inline.clj:977` to reverse with a
  pass consuming an already prepared derivative. Check residual AD calls before emission.
- **D.** `normalized_device.clj` directly requires GPU and two archived namespaces,
  `link-module-plan` and `gpu.link-module`. Retain its lease tests. Retire the adapter
  only after ordinary LinkPlan execution can pass primal residuals to a transpose,
  enforce version and lifetime checks and release all leases. The CPU map adapter
  also imports `typed-soac-route`, which currently imports resident scheduling.
- **Retirement candidates.** `ad.activity/analyze-activity!` operates on TypedExpr and
  has only test callers in this tree. The source loop transform computes activity itself.
  `pipeline.clj:539` annotates a recommended mode through `compiler.ad.mode-select`
  and brings in sci. No source consumer reads the annotation. Archive both once external
  references have been checked. Preserve tests for activity and actual mode selection.

## Minimal contract and retirement test

1. **Frontend** retains binding and occurrence identities, selected overload and revisions,
   evaluation order including traps, types, array versions, reads, writes and loop domain.
   An owner-private JVM method stays private until a faithful portable projection exists.
2. **Linearization** consumes that source, active input selection and rule evidence.
   It returns primal, residual requirements, push and pull capabilities or a reasoned
   decline. Keep unknown tangent, no tangent, inactive input, absent seed and numeric
   zero distinct. An absent seed skips the pullback. A present zero can still produce NaN.
3. **Storage and schedule** decide where to save, recompute or reuse a value. For an
   additive update independent of the carry, verify replay before omitting the carry
   tape. For an ordered nonlinear reduction save exact carries or per-step pullbacks.
   A scan can reuse its trajectory only at the original precision and version. Preserve
   repeated-index scatter sums. Storage optimization failure keeps a valid derivative.
4. **Execution** exposes requested and selected modes, actual backend, decline, tape kind
   and retained bytes. Current `:auto` uses parameter count and Dual admissibility,
   forces reverse for explicit `:wrt` and drops `:compile?` when recurring (7861).
   The source wrapper at 7593 can fall back on any Throwable. Require explicit outcomes
   and compare only identical targets when gating performance.

For each migrated region compare against the original primal and an independent analytic
or finite-difference oracle. Also check the pairing of JVP and VJP on the same fixed
primal and random directions. Preserve public slot shape, exception order and refusals.
Remove the equivalent old rule and projection when all supported consumers pass. Keep
other source regions until covered. Do not add a third representation.

## First adversarial checks

| Risk | Witness and acceptance |
|---|---|
| Shared wrong derivative | Both `forward.clj:689` and `templates.clj:731` evaluate J₀(x) − J₁(x)/x at zero. The primal in `sci/special.clj:291` has local slope 72362614232 / 144725228442 ≈ 0.5. Test zero and both sides independently. Agreement between AD modes misses a shared singularity. |
| Domain narrowing | With i starting at 0, i < 1.5, s initially zero, s += x and exit 2s, expect value 12 and gradient 4 at x = 3. Test direct recur and let-bound term. `loop_lift.clj:261` checks invariance while `reverse.clj:3465,3487` casts counts to int. The narrower carry rewrite has its own gate at 4937. Preserve the original domain or decline the lift. |
| Shared region and alias safety | Extend `loop_terminal_tape_test`, `reduction_exit_test` and `scan_gather_test` across zero, one and many iterations, Float checkpoints, repeated group indices, local array aliases and a write between primal and pullback. Assert single evaluation of prelude and exit, correct gradient or explicit replay refusal. |
| Allocation cliffs | `local_products.clj:287–296` retries the whole expression on escape or budget overflow. Add one unrelated escaping vector and a wide branch suffix. Track per-field presence, boxing, helper signatures and materialization. Hold output shape fixed and vary rows without recompiling. A tape-free scalar sum should incur no row-dependent temporary allocation. |
| Real consumers | Re-run the original Foerster 608-observation golf and 100k-row Marketing fixtures before tuning. Compare flat and indexed layouts separately. Record compile time, warm latency, caller and worker allocations, residual bytes and gradient parity. Historical runs used experimental Raster commits, so rebaseline on the pinned reference. |

A small Ansatz model could check replay safety over finite sequences of reads, writes and
aliases. Require every replayed read to see the original version or an exact saved copy.
Generate counterexamples with repeated indices and overlapping views, then test the actual
validator on those traces. Floating-point law accuracy and allocation still need their own
oracles.
