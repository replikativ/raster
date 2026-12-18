# C3 · Reverse AD as a client

Implements [spec](spec_03.md) R7 and the C3 row of §9. Follows the
[porting process](porting.md) and the boundaries proposed in the
[AD audit](ad-audit.md). This brief is incomplete: only the parameter
section is written. The sections still owed are listed at the end.

## Parameters

### What exists (measured 2026-12-18, tree at `0ef27e57`)

Structured parameters are a source expansion. `deftm` calls
`model/expand-model` ([core.clj:841](../../modules/raster-core/src/raster/core.clj)),
which rewrites a body over `HMap`/`HVec` trees into a flat function with
one positional argument per leaf. The checker, the walker, the JIT and AD
see no tree. B1 ported this to `raster-core` (unit `:b1` in
[ports.edn](ports.edn)); it stays there. Each leaf keeps
`{:path :sym :type :kind}` in the treedef, with `:kind` one of `:param`,
`:frozen`, `:plain`.

Both AD routes already take a selection:

| Route | Selection | Excluded slot |
| --- | --- | --- |
| Source route, `ad.reverse/value+grad` | `:wrt` as indices over the flat parameters (`tangent-parameter-plan`) | `nil` in its result position |
| V2 route, `passes.reverse/vjp` | `:wrt` as input names | no cotangent output |

Nothing connects the leaf kind to that selection. Probe
(`f = p·z·x`, `p` a `Param`, `z` a `Frozen`, `x` an ordinary argument, at
2, 3, 5):

| Call | Result |
| --- | --- |
| `(raster.params/value+grad #'f)` | `[30.0 {:p 15.0, :z 10.0} 6.0]` |
| `(reverse/value+grad flat)` | `[30.0 15.0 10.0 6.0]` |
| `(reverse/value+grad flat :wrt [0])` | `[30.0 15.0 nil nil]` |

So a `Frozen` leaf and a data argument both get a full gradient today. The
fused train step does the same: it calls `value+grad` with no `:wrt` and
reads only the `Param` slots. Whether later cleanup removes the unused
cotangents was not measured. For frozen-base training
([weights](weights.md), acceptance step 5) the unused cotangent has the
size of the base weights.

### Decision

1. **Flattening is not AD's concern.** AD takes flat, named leaves and a
   selection. It does not read trees, wrappers or treedefs.
2. **One selection input.** `:wrt` is the only way activity enters AD. A
   single function projects a model's treedefs onto it, as indices for the
   source route and as names for the V2 route. Both come from the same leaf
   index (root identity and full path, as
   [representations §1](representations.md#1-values-and-structured-arguments)
   requires), not from generated symbol spellings.
3. **Roles constrain the default; they are not the default.**

   | Leaf | Default | Explicit `:wrt` |
   | --- | --- | --- |
   | `(Param T)` | selected; refuse if `T` has no tangent space | may be dropped |
   | `(Frozen T)` | excluded | selecting it refuses |
   | plain leaf, ordinary argument | as for a flat function: selected if it has a tangent space | may be dropped or kept |

   A training client passes an explicit set, the `Param` leaves. It does not
   rely on the default.
4. **Absent is not zero.** The result keeps the public slot shape. An
   excluded slot is `nil`, at its position or at its path in the gradient
   tree. This is what `:wrt` returns today, and it keeps "no cotangent
   requested" distinct from a numeric zero
   ([audit](ad-audit.md#minimal-contract-and-retirement-test), point 2).
   **Behavior change:** `raster.params/value+grad` returns `nil` at
   `Frozen` paths instead of a gradient.
5. **`Frozen` says nothing about the primal.** It removes a cotangent
   output and its storage. The primal of a frozen leaf is still read by
   pullbacks and still has to be retained or replayed. It proves neither
   immutability nor exclusive ownership
   ([numerical model](numerical-model.md#structured-inputs-are-a-useful-first-boundary)).
   Activity inside the body is derived per use from the selection.
6. **Tied leaves are refused before any write.** The call wrapper already
   rejects two leaves of one tree with the same array identity. That check
   stays at the wrapper. C3 adds the cross-tree case to the tests (weights
   against optimizer state), and does not add tied updates.

### Ownership

`raster.params` (452 lines, root) requires reverse AD, the root pipeline
and `dl.optim`. It splits three ways:

| Part | Owner |
| --- | --- |
| `defmodel`, treedefs, the call wrapper | `raster-core` (already there as `compiler.core.model`) |
| `value+grad` on a model: projection to `:wrt`, gradient tree | the AD module |
| `compile-train-step`, optimizer state, leaf containers | `raster-dl` (D5) |

Not in C3:

* **Packing.** A flat signature above the JVM's argument limit has to be
  packed. Today only the train step packs, into a generated value class
  built by hand in `raster.params`. Packing is a calling-convention choice
  of the JVM backend and must not change path identity or order. It moves
  there with the train step. Whether a plain `defmodel` above the limit
  fails today was not checked.
* **Optimizer state for `Param` leaves only.** `init-adam-state` allocates
  for every leaf, frozen ones included. D5.

### Tests

Each on both routes where the route admits the program.

1. A tree with `Param`, `Frozen` and plain leaves plus a data argument:
   default selection, and explicit selections that drop and keep slots.
2. `nil` against numeric zero: a `Param` leaf with a true zero gradient
   beside a `Frozen` leaf.
3. A `Frozen` leaf whose primal a pullback needs (the probe above).
4. Refusals: `(Param Long)` under differentiation; an explicit selection of
   a `Frozen` leaf; an unknown path; a repeated path.
5. Indices and names for one model come from one projection and agree,
   with colliding key spellings (`:k/w`, `:q/w`).
6. The fused train step contains no cotangent binding for a `Frozen` leaf
   or a data argument (inspect the form), and updates equal today's.
7. Tied leaves across two trees are refused before any leaf is written.

## Sections still owed

* The AD module boundary (spec §11 item 3: `raster-ad` or inside
  `raster-compiler`; the audit recommends inside for the first extraction).
* Which route owns which program family, and the retirement rule for the
  source route.
* The `raster.core` → `raster.ad.inline` reference left by C2, and the root
  JVM branch of `compile-aot`.
* Residual storage on the memory model (save, replay, reuse).
* Workloads and gates, including the Foerster checkpoint.
* Budgets.
