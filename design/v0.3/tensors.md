# Tensors, axes and schedules

Draft of 2026-12-28 for review. Equations with axes and index maps are those of `ir/ordered` since the same day, without
extents that depend on axes, remainders, `:skip`, `search` and loops, and with `scatter-add` alone of the scatters. The rest is a design.
All of section 3 runs in a small interpreter,
[tensor_probe.clj](tensor_probe.clj), with the programs of section 8 in
[tensor_examples.clj](tensor_examples.clj). Derivatives in them are written by hand, and schedules (sections 6 and 7)
are on paper only. The one measurement is marked. This replaces the row "Rank 2 and contraction, with BLAS as
a registered intrinsic" of [C1 slice 4](package_C1_array_programs.md#slices): BLAS
becomes one candidate among schedules.

## 1. What changes

Before, a value of V2 had at most one axis, a size was the length of an array, and
fusion decided what is computed together before the schedule saw the program.

* A value has a shape of any number of axes, and a layout that says where an element lies.
* An operation runs over named axes, and reads each array through an index map.
* What is computed together, in which tiles and by which instructions is a schedule:
  data that can be written, checked, measured and kept.

The program itself stays a list of equations. It names no tile, device or library.

## 2. Values

`:shape` is a vector of dimensions, each an integer or a size of the program. The layout is
separate: the order of the axes, strides, an offset, blocks. A transpose or a
slice can so be another view of the same bytes. The element count of a value and each byte offset
are computed without overflow before a call does anything. A dimension may be zero.

In source a tensor is an array with a shape, without a copy. A Java array remains a
tensor of one axis. The number of axes is part of the type. The dimensions are found when
the method is staged and checked when it is called, as lengths are today.

An array may be longer than what is used of it, as a cache of keys and values is. So the extent of
an axis may be smaller than the dimension it reads. The entry checks that it is not greater.

A quantized matrix is a value with several buffers: codes `int8 [m b 32]` and scales `[m b]`. Its
meaning is written as equations over them. No pass knows the format. This needs `int8` and
`int32` as carriers of a region, with their own rules for overflow.

## 3. Equations

```clojure
;; c[i j] = the sum over l of a[i l] * b[l j]
(= e [c] (reduce {:axes [[i m] [j n]] :over [[l k]] :identities [0.0] …}
                 [[a [i l]] [b [l j]]]
                 (lambda [acc u v] (region [] [(+ acc (* u v))]))))
```

`:axes` are mapped, and `:over` is folded, in the order given, the last axis fastest. A number is an array
without axes, read as `[x []]`, so captures need no list of their own. An index map
has one entry for each axis of the array:

| Entry | Example | Use |
|---|---|---|
| an axis | `[i l]`, `[l i]`, `[i i]`, `[i]` for a row | product, transpose, diagonal, broadcast |
| an affine sum | `(+ i s -1)`, `(* 2 i)` | stencil, stride, window |
| a remainder or a bound | `(mod (+ i 1) m)`, `(min p (- n 1))` | periodic or repeated borders |
| a table | `(at nbr [i s])` | neighbours, resampling |

A read may also be an index expression alone. It gives the position, which a region can compare and convert to a number.

**Outside of an array.** An affine read is proved to be in range, or says what happens outside: `[u [(+ i 1) j] 0.0]` reads a
number there, and `[u [(+ i 1) j] :skip]` leaves the step out of a fold. The first gives a stencil with a fixed border, and
its derivative is of the same form. The second is for derivatives in which `0 * ∞` would appear. A schedule
turns both into bounds of loops where it can. The indices of a table are checked before the call
computes, as those of `gather` are today.

**Extents that depend on an axis.** An axis is `[i to]` or `[i from to]`, and both may read the axes before it:
`[l (+ i 1)]` for the past of a position, `[s (at degree [i])]` for the neighbours of a point, and
`[s (at starts [i]) (at starts [(+ i 1)])]` for a row of a sparse matrix. A result over such an axis names its `:shape` and the
number `:else` for the places that no point reaches.

**One frame, several kinds.** All kinds share axes, index maps and regions. What differs
between them stays a kind with rules of its own:

| Kind | What it adds |
|---|---|
| `map`, `reduce` | nothing. Every product, broadcast and stencil is one of these |
| `scan` | the one axis that is ordered, and the states in between as a result |
| `scatter` | an index map for the place that is written, in an array that is given or zero. `:by :add` adds in the order of the axes. `:by :set` needs places that differ, and writes one row into a cache |
| `search` | the place of a number in a sorted array. It is defined as the result of one certain bisection, so all targets agree even when the array is not sorted |
| a loop over time | equations inside, a condition to stop. It is host control (V3), not an equation |

`gather` becomes a read through a table, and segments are an extent that depends on an axis. The review of 2026-12-28 argued for this split and against one
form for everything, since conflicts, order and stopping would otherwise be hidden in index maps. Futhark
has the same structure: one space of axes and four kinds of operation in it.

**Loops.** A loop has carries, each with the value that it begins with and the one that the equations give for the next round. Its axis can
be used in index maps, so a loop from the end reads `[before [(- T 1 t) i j]]`. `:stack` keeps a value of every round. `:while` names a
carry that says whether to go on. When the loop has members (`:axes`), each has a flag of its own. A member that is
done keeps its carries, and the loop ends when all are.

**One more axis for a whole program** (`add-axis`) puts an axis in front of what depends on the given inputs, and leaves the rest as it is.
It changes index maps and extents, never a region. An ensemble of simulations, a batch of examples and solutions of an ODE with
steps of their own are all written for one member.

**Recognized early.** The staging pass writes the axes and maps from the source form. No later
pass recovers them from arithmetic on a flat index, which cost the 0.2 compiler a
normal form for index expressions (`ir/axis_map.clj`).

## 4. Order, and what a tile may change

Without permission each result is folded in the order of `:over`. That still leaves a schedule free
in everything else: the order of the mapped axes, tiles over them, and blocks of a folded axis
that are taken one after the other.

Measured on one core of an i7-8700K, for a product of two 340 × 340 `float` matrices, written by hand in
C with AVX2, least of 15 runs on a machine with other work:

| | ms | GFLOP/s | Same bits as the plain loop |
|---|---:|---:|---|
| plain loop | 35.8 | 2.2 | |
| tiles 6 × 16, packed, ordered | 1.61 | 49 | yes |
| the same with fused multiply-add | 0.96 | 82 | no |
| OpenBLAS, one thread | 0.69 | 113 | not compared |

So tiles need no permission and give a factor of 22. A fused multiply-add rounds once and not twice, and
needs a permission of its own, beside `:reassociate` and the one for approximate
functions. Permissions are therefore a set (`schedule/permissions`). The first and the last exist, `:contract`
comes with the tiles:

| Permission | Allows |
|---|---|
| `:reassociate` | another grouping of a fold |
| `:contract` | `a * b + c` with one rounding |
| `:target-functions` | the target's own mathematical functions |

A library such as BLAS needs the first two. A fold of integers that cannot overflow needs none, which is why `int8`
products can use their instructions freely. The report says what was used and where.

## 5. Derivatives

Reverse AD exchanges reading and writing:

* An index map of distinct axes gives another `map` or `reduce`: what the operand does not have is
  folded. The gradient of a product for `a` is `reduce` over `j` of `c̄[i j] * b[l j]`.
* A broadcast gives a fold, and a fold by `+` a broadcast.
* In general a read gives a `scatter` by `:add` with the same index map. Where the map can be inverted, that
  is a `map` or `reduce` again. So the gradient of a stencil is a stencil, with 0.0 outside, and that of a read with a stride
  or through a table stays a `scatter`.
* An operation with a better rule of its own keeps it, as `max` does today.

The order in which contributions add up is part of the result in floating point, and has to be
fixed for several axes: today it is ascending for a map and descending for
a fold. Derivatives are taken from the program as it was staged. A rewrite before that may
change the order, although it does not change the values of the program itself: the review found
that `simplify` before `vjp` merges two uses of a number, so that their contributions add up in another
order. So: differentiate first, then simplify and fuse.

## 6. Schedules

A schedule is a list of steps over the equations:

| Step | Meaning |
|---|---|
| `[:inline e]` | compute the value where it is read. It may then be computed more than once |
| `[:together [e f] [i j]]` | one loop nest for the shared axes |
| `[:split l 64 [lb lt]]`, `[:order [jb ib l i j]]` | tiles |
| `[:run ib :groups]`, `[:run i :items]`, `[:run j [:vector 8]]` | what the axes run on |
| `[:pack b [jb l j]]` | a copy in another layout, and where it is kept |
| `[:combine l :tree]` | grouping of a fold, with permission |
| `[:use instruction …]`, `[:library :gemm …]` | an implementation for a part |

Fusion becomes the choice of `:inline` and `:together`. What fusion checks today becomes the
rule for when these are legal. The compiler has a default schedule for each target, so nobody has to write one.

**Instructions are data**, as in Exo: a text for the target, and a region that says what it computes. For
example `dp4a` is the sum of four products of `int8`, added to an `int32`. The compiler matches the region, and a
test compares both on many arguments. A new instruction so needs no change of a pass.

**The checker comes before the search.** It takes a program and a schedule from anywhere, and
trusts neither the pass nor the person that wrote it:

1. Each point of each equation is computed as often as it has to be, and each element of a result is written once.
2. What is read was written before, by that point's own values or by the caller.
3. The order of each fold is kept, or its permission is there.
4. The groups, the shared memory and the workspace fit the target.
5. For small sizes the result has the bits of the interpreter.

`workspace/verify!` checks a part of 2 and 4 today, and relies on the schedule for 1.

**At the REPL.** `candidates` lists the schedules that pass the checker, `measure` runs them and compares their
results, and `keep` stores the choice with the program, the sizes, the device and the
permissions it holds for. The choice is data, so a person or an agent can change one step and ask again.

## 7. Where buffers live

For each buffer of a call the plan says one of: a Java array, pinned for the length of a call;
memory outside the heap, which may be a mapped file; memory registered with the device; the device. A copy is
a step of the plan, with its bytes, and never a side effect. Nothing is copied that both sides can reach.
An allocation has one owner, and views have leases. The peak of all of it is known before the call.

Two points stay as they are: the garbage collector may wait for a call on a Java array, so
long calls are split and long-lived data goes outside the heap; and what may still be in use after
a failure is not freed.

## 8. Programs the design has to express

| Program | What it needs beyond products and maps |
|---|---|
| Two layers, softmax, cross-entropy, their gradient | several equations over the same rows |
| Attention with a cache | an extent smaller than the dimension, a mask, a fold inside of a row and then a map over it |
| Product of an `int8` matrix with a vector | `int8` and `int32`, a value with several buffers, two nested folds |
| Diffusion on a plane, periodic or with fixed borders | affine maps, guards, two buffers that change roles, a loop |
| Forces from neighbours | tables, a count per row, segments, `scatter-add` in the gradient |
| Resampling of particles | a scan of the weights, a search in it, reads of whole rows through the result |
| Many solutions of an ODE at once, with steps of their own | an axis added to a whole program, a loop that stops when all are done |

All seven run in the small interpreter, and each result is compared with something else (`check` in `tensor_examples`):

| Program | Compared with |
|---|---|
| Layers, springs between neighbours, diffusion | gradients: central differences |
| Attention with a cache, one position after the other | attention for all positions at once, same bits |
| `int8` product | plain Clojure |
| Diffusion for three rates, by `add-axis` | three runs, same bits, and the sum of the plane with a periodic border |
| Resampling | plain Clojure |
| Three pendulums with steps of their own, by `add-axis` | three runs, same bits, and the cosine without damping |

They changed the draft in these points: captures and segments are no separate things, reads say what is outside, `scatter` also sets
and begins from an array, `search` is a kind, and positions and small integers convert to numbers.
Not tried: derivatives by a pass, and extents that depend on an axis in them. The derivative of a fold over
`[l (+ i 1)]` runs over `[i l T]`, while one over `[s (at degree [i])]` needs a `scatter`.

The first simulation that is built is an ensemble of diffusions on a plane with a border, many time steps, a loss on
observations and the gradient for a parameter. It is compared for results, conservation, gradient, memory
and the cost of what is recomputed.

The second is the model of firms that Raster has (`raster.abm.firms`), as it needs what the first does not. It comes in three steps:

1. A period with a fixed set of firms: reads of neighbours through a table, totals per firm by `scatter-add`, a
   smooth choice between firms, and the gradient through several periods. `firms_gradient_test` has the numbers to compare.
2. The whole model, in which firms begin and end: segments of changing length, compaction, random numbers.
3. `city-rstr`, a simulation outside of this repository with inference of its parameters.

Forces between particles stay a small test.

## 9. Order of work

1. The permission as a set, the report, and this design with its programs written out against a small interpreter
   of the new equations. (Done.)
2. Values with axes and equations with index maps: validator and interpreter (done, `ir/ordered`), plain loops on
   the JVM and in C (done, [compiler passes](compiler-passes.md#loops-over-several-axes)), staging.
3. Derivatives, then fusion as steps of a schedule.
4. The checker. After it tiles, packing and instructions on the CPU, then CUDA. `candidates`, `measure`, `keep`.
5. The diffusion ensemble with its gradient. It uses 2 to 4 and needs a loop over time.
6. `int8`, BLAS as a candidate, tables with several axes, segments, the model of firms.

The plan of section 7 starts with step 2, as places of buffers are a part of each schedule.

## 10. Decided on 2026-12-28

1. **How a tensor is written.** A value of an array with its shape, read as `(aget a i l)`, and a form that names
   axes, `(tabulate [i m j n] (sum [l k] …))`, to which `einsum` expands.
2. **`:contract` is off by default.** A product then has the same bits on every target, at about half the speed
   on a CPU with fused multiply-add. One permission turns it on.
3. **The second simulation** is the model of firms (section 8). This one is a proposal still.

### What becomes of `par/contract`

It is the contraction that 0.2 has, a kind of TypedSOAC with free and contracted axes, to which `einsum` and `rearrange` expand.
An equation over named axes takes its place, and its tests are the numbers to compare.

| `par/contract` | Here |
|---|---|
| `(aget A (+ (* i k) l))`, from which a pass finds the axes | `(aget a i l)`, whose axes are never lost |
| `:init`, `:combine` | the identity and the step of a fold |
| `:stages` | steps of a schedule |
| `:epilogue` | fusion with the next equation |
| `:decode` | an equation over the stored numbers, fused |
| a pair of forms for each gradient (`raster.linalg.contract`) | section 5 |
