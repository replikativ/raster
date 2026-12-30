# Tensors, axes and schedules

Draft of 2026-12-28 for review. Equations with axes and index maps are those of `ir/ordered` since the same day, without
extents that depend on axes, remainders, `:skip`, `search` and loops, and with `scatter-add` alone of the scatters. The rest is a design.
Staging accepts tensor source. Direct source dispatch is on the JVM. All of section 3 runs in a small interpreter,
[tensor_probe.clj](tensor_probe.clj), with the programs of section 8 in
[tensor_examples.clj](tensor_examples.clj). Those examples have handwritten derivatives. Sections 5 and 6 distinguish the compiled subset from the proposed extensions. This replaces the row "Rank 2 and contraction, with BLAS as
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

### In source

Built 2026-12-28 in `raster.tensor`, and staged for the JVM:

```clojure
(deftm product (All [T] [a :- (Tensor T 2), b :- (Tensor T 2)] :- (Tensor T 2)
  (tabulate [i (dim a 0), j (dim b 1)]
    (sum [l (dim a 1)] (* (aget a i l) (aget b l j))))))
```

* `(tensor xs [n m])` is an array with its dimensions, without a copy. `elements` gives the array back, `dim`
  and `shape` the dimensions. The number of axes, 1 to 16, is part of the type, and methods are chosen by it. A Java array is the
  tensor of one axis. `aget` takes an index for each axis, each within its dimension. Methods exist up to six axes.
* `tabulate` gives the tensor of what its body is at each place of the axes. `fold` has a carry, which is
  the initial value first, and `sum` is the fold by `+` from 0.0. The last axis is the fastest, and the order is part of the result.
* They are ordinary loops when nothing is compiled, so a method can be tried at the REPL before it is staged. The compiled method
  gives the same bits and has an error where the method has one, though not of the same kind. `tensor-stage-test` compares both for random methods.
* `(aget-or a i j outside)` is the element, or the last argument where there is none: a fixed value outside of the border.
* An axis is a `Long`, so a position or a size can be compared, be a place and be converted to a number.
* A method that takes tensors and positions and gives a number can be called in a body, as the Laplacian of a plane at a place. It is staged where it is called.
* A fold within the body is an equation over the axes that it reads. What is done with its result is another equation, and a value
  that a fold within the body uses is one too. So a sum that does not depend on `j` is computed once for all `j`.

**Sizes.** A dimension is a size of the program, and so are a `Long` argument and a number computed from sizes, as an extent `(- n 2)`. How
sizes relate is a fact of the program, `:where`, in the form `[= m (- n 2)]` or `[<= n k]`. [`ir/affine`](../../modules/raster-compiler/src/raster/compiler/ir/affine.clj)
proves with these facts that a place exists: `(aget u (+ i 2))` for `i` below `(- n 2)`.

Where the proof fails, it says what the sizes have to satisfy for the place to exist. In the product above, `l` runs to `(dim a 1)` and is an index of `b`, so
`(dim a 1)` may not be greater than `(dim b 0)`. `(aget xs 0)` needs one element. The program takes this as a fact and lists it under `:assumed`. A call
checks each fact first. Where one does not hold, the uncompiled method runs, which has the error at the right place, or none if the place is never reached.
A part of a longer array is therefore an ordinary case. Only a place that exists for no size declines, with `:range`.

**Tests.** A test that the sizes decide is gone from the program: `(< i n)` for an axis below `n` is true. One that reads an array stays, as the place it reads may not exist. In the branch of any other test, the places are proved with
the test as a fact, so `(if (== i 0) 0.0 (aget u (- i 1)))` stages. The array is still read at each point, with a number outside that no result shows. A loop without the test
is a matter of the schedule.

**Not staged yet, each with a reason:**

| Reason | What it needs |
|---|---|
| `if`, `mod`, `min` or `max` in an index | a bound or a remainder as an index expression (section 3). A periodic border is written with a branch for each side until then |
| `:extent` | an extent that depends on an axis (section 3) |
| `:view` | another shape for a value that is not an argument. An array and views of it are inputs of the program, each with its own dimensions |
| `:operation` on elements of an `(Array long)` | arithmetic on integers that are data. As a place, `(aget a (+ (aget at i) 1))`, it is there |
| `:index` | integer arithmetic that may leave 64 bits, such as the product of three sizes, where the method has an error |
| `:nested-local` | a fold within a fold that reads the carry of the outer one |
| `:seed` | a fold that begins with another number at each place, `(fold [p (aget xs i)] …)`: an identity with index expressions |
| `:guarded-index` | a place from a table that is read in one branch only |

An element of a table that is used as a place has to be below 2^31. A larger one is an error, even if arithmetic would bring it back.

**What 0.2 had for shapes.** It had five ways, each for a part, and what is worth keeping is taken from them:

| 0.2 | What it showed | Here |
|---|---|---|
| sizes in types, `(Matrix 32 64)`, with a rule for each function (`register-shape-rule!`) | sizes belong to the type of a method. Rules by name are not kept: one was needed for each function, and it knew numbers only | the shape of a result follows from the definition, by staging it |
| values in types of Typed Clojure, `(* 32 64)` as `(Val 2048)` (`tc-extensions`) | the checker can carry a size through arithmetic | arithmetic on sizes is part of the program, for sizes that are not known yet too |
| `:dim-rule` of an operation, for buffers that are allocated once (`core/hoist`) | sizes of buffers follow from those of the arguments | each value has its shape in the program |
| equalities between the sizes of arrays (`shape-equalities`) | relations are needed, not only sizes | `:where`, with `<=` and arithmetic, and a proof |
| known sizes as constants (`pe/specialize-dimensions`) | a test that sizes decide should not be there | tests are decided from relations, and `bind-sizes` puts numbers in |

One idea from it is open: a size with a name in a signature, `[a :- (Tensor T [m l]), b :- (Tensor T [l n])] :- (Tensor T [m n])`. It
would say what is now assumed, be checked when the method is called, and give the names as numbers in the body.

### Dimensions

An array may be longer than what is used of it, as a cache of keys and values is. So the extent of
an axis may be smaller than the dimension it reads. The entry checks that it is not greater. The gradient of such an
array has its whole shape, with 0.0 in the part that is not read.

A program that computes on codes and scales directly needs multiple operands, for
example `int8 [m b 32]` codes and `[m b]` scales. General integer arithmetic on these
needs `int8` and `int32` as region carriers with rules for overflow. For frozen inputs
whose only use is a decoded FP32 read, [physical input storage](weights.md#encoded-inputs-in-immutable-scopes)
can instead describe interleaved records. Arithmetic and AD retain the FP32 interface.
The physical load implements the decode. Model-specific quantization policy stays outside the passes.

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
functions. Permissions are therefore a set (`schedule/permissions`):

| Permission | Allows |
|---|---|
| `:reassociate` | another grouping of a fold |
| `:contract` | `a * b + c` with one rounding. The program then has `fma` at these places ([numerical model](numerical-model.md#what-a-target-may-change)) |
| `:target-functions` | the target's own mathematical functions |

A library such as BLAS needs the first two. A fold of integers that cannot overflow needs none, which is why `int8`
products can use their instructions freely. The report says what was used and where.

## 5. Derivatives

The [nested scope contract](resource-semantics.md#composition-across-lexical-scopes)
covers delayed and repeated derivatives and the distinct storage needs
of implicit fixed-point differentiation. The ordered derivative registry
now handles both Raster square-root operations with the inherited rule
`seed / (2 * result)` in the result carrier. This uses the rounded primal
and preserves IEEE behavior at the boundary, including signed zero.

**Forward mode.** A missing derivative contribution differs from a numeric
zero. Multiplying a zero seed by infinity can produce NaN. A missing term
must not enter the derivative sum. At a fold, infer whether each tangent is
absent, present or conditional by iterating the carry transfer to stability.
Propagate conditional presence across reads, choices and equations. Emit a
flag only when needed. Expose an absent result as positive zero at the public
port. This rule also applies when a literal is named or a producer is fused.

This can cost an extra tensor or a second scatter. Operations with more than
two independent presence flags decline with `:derivative`. The scheduler now composes an optional seed when
each step supplies a contribution and sets presence to one. If presence
itself depends on the step, this rule does not apply. See the
[composition laws](compiler-passes.md#device-schedules).

Built 2026-12-28 in [`transpose`](../../modules/raster-compiler/src/raster/compiler/passes/transpose.clj). Reverse AD exchanges reading and
writing. At one point, the region has a cotangent for each number that it reads. An element gets the sum of those of all points that read it,
and the index map of the read says which these are:

| Read | Points that read the element | Its cotangent |
|---|---|---|
| `a [i l]` in a product over i, j and l | each j | a `reduce` over j. For `a` it is `c̄[i j] * b[l j]`, the product that one writes by hand |
| `u [(+ i 1) j]` | one, if it is within the axes | a `map` with a condition. The gradient of a stencil is a stencil |
| `x [(+ i t)]` in a window, folded over t | one i for each t | a `reduce` over t |
| `x [0]`, `x [i i]` | those of a part of the array | a `reduce` for this part, then a `map` that puts it there |
| `x [(* 2 i)]`, `x [(at table [i])]`, `x [(+ i t)]` in a `map` over both | not solved | a `scatter-add` with the same index map |
| `x [i]` beside `w [(at table [i])]`, where `x` may be longer than the axis | known, but the table has nothing for the rest of `x` | a `scatter-add` too |

Conditions that the relations of sizes prove are left out. An element that no point reads has no cotangent, which is another
thing than 0.0: a factor of infinity before it does not give NaN. A flag says so, one number for the whole array if all elements have it alike.

* A fold of one `max` or `min` has the rule of its own that it has over one axis: a second fold finds the place, with a position for each folded axis.
* A fold whose steps depend on each other, as `(+ (* p x) 1.0)`, runs from its end for each point of the mapped axes, and gives a row of its carry's cotangent
  for the elements to read.
* **Order.** The points that read an element add up in ascending order of the axes that its place leaves free, j for `a [i l]`, the last axis fastest. This holds for a fold
  too, in whichever order it goes, so its pullback can run in the same loop. Only a recurrence goes from its end. The reads of one array in one
  equation add up first: scatters, then the reads with one point each, in one `map`, then the folds, each group in the order of the reads.

Not there yet: a fold with dependent steps over several folded axes (`:recurrence`), and a read with a number outside whose map is not solved,
as `[x [(* 3 i)] 0.0]` or `(aget-or x (aget table i) 0.0)` (`:index-map`), which needs a `scatter-add` that leaves places out.

Derivatives are taken from the program as it was staged. A rewrite before that may
change the order in which contributions add up, although it does not change the values of the program itself: the review found
that `simplify` before `vjp` merges two uses of a number. So: differentiate first, then simplify and fuse.

Two checks go over random programs and random methods: forward and reverse mode give the same number for a direction and a seed, and
the interpreter, the fused program, the JVM and C give the same bits.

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

Fusion becomes the choice of `:inline` and `:together`. Where `:inline` saves an array and computes nothing twice, it is always done, on the
program ([a map in its only reader](compiler-passes.md#a-map-in-its-only-reader)). As a step of a schedule it is for the other cases. What fusion checks today becomes the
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

**At the REPL.** Built 2026-12-28 for C in [`raster.tuning`](../../src/raster/tuning.clj). A choice is data that says what the loops of some equations are instead of the default,
`{:folds {e {:rows 5 :columns 8 :depth 256 :height 125}} :apart #{f}}`, so a person or an agent can change one step and ask again:

```clojure
(def edits (tuning/candidates program options))
(def choices (into [{}] (map :choice) edits))    ; start with the default
(tuning/measure program args options choices)     ; their times, in turns, and that the bits are the same
(def found (tuning/search program args options))  ; steps to better ones, as long as there are any
(tuning/keep! program args options found)
(native/compile-program program (assoc options :choice (tuning/kept program args options)))
```

Each requested edit must take effect or be declined. `:apart` is a set of equation names.
Folds that share an outer block must agree on its height. Put the later fold in `:apart` to choose its height independently.
An incomplete hardware description can limit the changes suggested. It cannot weaken validation.

Compare values outside the timed region, including their carriers, shapes and raw floating-point bits.
A hash is insufficient. Compare every written destination even if it is absent from the return value. A trial must preserve argument identity even when it takes a private copy of writable inputs.
Equality on the supplied inputs is an additional check on execution. Every schedule still goes through the loop checker.

What is kept holds for the C text of the default (so for the program, the permissions, the facts of the target and the compiler as it is), the sizes, the C compiler and the processor. If the compiler version or CPU identity is unknown, search still works, `keep!` refuses and `kept` returns nil. The compiler itself neither
measures nor looks for it. Not there yet: an estimate that orders the candidates, choices of the groups of a fold and of whole libraries. The device search below varies independent work only.

### One tree of loops

Built 2026-12-28 in [`nest`](../../modules/raster-compiler/src/raster/compiler/passes/nest.clj), for the JVM and for C
([compiler passes](compiler-passes.md#loops-over-several-axes)). The steps above are to produce one form that every backend prints: a tree of loops, with the
computations of the equations as leaves.

```clojure
;; c[i j] = the sum over l of a[i l] * b[l j], and then d[i j] = f(c[i j])
{:tree [[:for [i n] :up
         [:for [j m] :up [:start e]]                  ; the initial values of a row
         [:for [l k] :up [:for [j m] :up [:step e]]]  ; each c[j] still adds up in the order of l
         [:for [q m] :up [:point f]]]]
 :private #{c}}                                       ; nobody else reads c: it has room for one row, and none for i
```

* **Sharing.** Equations share a loop if every value that goes from one to the other is read at the place of that loop where it was written. Such a value needs
  only the dimensions of the loops inside: a number, a row or a tile. This is the `:epilogue` of `par/contract`, and it follows from the index maps.
* **Order.** Mapped axes may go anywhere, also inside of a folded one. A carry then becomes a row, one number for each point of the inner axes. The folded axes keep their order, so
  no bit changes, and the inner loop can use instructions for several numbers without a permission.
* **What is legal** is said once, about the tree (`verify!`): a value is written before it is read, an input is read before it is overwritten, each point is computed once, each fold sees its steps in order, and a value that has
  no room for a dimension is used in the round that made it. The checker does not know how the tree was found. `interpret` runs a
  tree with the room that its values have, and random programs and gradients give the bits of the interpreter of the equations.
* **Tiles and packing** are two more nodes (built 2026-12-28, printed by C). `[:block [b i 6] …]` runs over the blocks of 6 elements of the axis i, and a loop over i in it stays in
  the block. `[:copy [y [l j]] mode …]` puts the part of y that the loops and blocks around it leave into an array of its own, with its axes in this order; with the mode `:back` it is
  written back. A copy is refused where an element of it may not exist: an equation says that it does only if it has a point there, so an axis outside of the copy that may be empty counts. A
  copy at the top of a tree is made once, and what is in it is not cut into several calls. So packing is a copy of what is read, and results in registers are a copy of what is written. The device schedule maps a checked prefix to a grid and keeps the leaf.

```clojure
;; c = a b in tiles of 6 rows and 16 columns
[:block [h i 252] :up
 [:for [i n] :up [:for [j m] :up [:start e]]]
 [:block [d l 256] :up
  [:block [q j 16] :up
   [:copy [b [l j]] :in
    [:block [r i 6] :up
     [:copy [c [i j]] :back
      [:for [l k] :up [:for [i n] :up [:for [j m] :up [:step e]]]]]]]]]
 …]                                                    ; what follows, for these 252 rows
```

The backends keep what is theirs: how a number, a loop and a load are written. The default (`plan`) shares the outer loops where this
saves an array, and puts a mapped axis that reads neighbours in memory inside. An equation that joins earlier loops so runs before
equations between that it does not need. It does not yet fold a value in the loop that computes it, join loops that read nothing of each other, or move whole groups.

### What a machine is good for

Three kinds of knowledge decide about a schedule, and they are kept apart:

| | From | Says |
|---|---|---|
| Rules | the program | what computes the same. No fact of a machine makes a schedule legal |
| Facts | the machine, as data (`raster.compiler.target`) | what fits, and what is worth trying: registers, caches, groups, shared memory, bandwidth, the cost of a launch |
| Measurements | runs of this program on this machine | which one is kept |

For the CPU the facts exist: length and number of the vector registers, the first two caches, and whether there is a fused multiply-add. The sizes of the tiles follow from them
(`nest/tile-sizes`), and without them there are no tiles. The passes never ask a machine:
the facts are an argument. `native/compile-program` takes those of the host if the caller gives no `:target`, and its C compiler is always told to build for the host
(`-march=native`), so other facts change the schedule and not the instructions.

For GPUs 0.2 has more than the new route, and nothing of it is given up:

| 0.2 | In the new route |
|---|---|
| A description of a device from its driver, a catalogue and measurements, each fact with its origin (`compiler/core/hardware`, `runtime/hardware`) | `target/device-profile` retains the origin of each fact. The driver sets the limits. |
| An estimate of the time from operations, bytes and launches (`roofline-time-ns`) for schedules, and the balance of computing and memory in fusion | `target/estimate-ns` for supplied work counts. Width search measures every candidate. |
| Tiles and candidates from the registers and the matrix unit (`derive-gemm-tile`, `gemm-tile-candidates`) | CPU register tiles and CUDA shared read tiles. Matrix-unit selection remains open. |
| Alternatives measured, the winner stored with device, driver, source, sizes and numerical mode (`gpu/dispatch-tuning`, `gpu/program-tuning`) | `raster.tuning` over trees, on the CPU. `raster.gpu.device-tuning` for independent launch widths and shared reads |

**Device grids.** The [CUDA schedule](compiler-passes.md#device-schedules) covers rectangular maps and per-point ordered scans and reductions.
The host supplies flat resident arrays followed by dimensions that cannot be read from vector lengths.
Check shapes, relations and driver grid limits before taking workspace. Dimension products can end in a zero even after large leading factors.

**Shared reads.** For example, `(device/load gpu p {:map-width 64 :tiles {'e 32}})`
requests shared reads over 32 consecutive fold positions for equation `e`
of the simplified, fused program. The group covers contiguous columns in one row.
A read may be shared if its index map uses the folded axis and is independent
of the column. A matrix product can share a strip of the left operand while
each lane reads its own column of the right operand. The same rule covers
scans and multiple reads with distinct boundary values. The pass keeps their
port numbers, including reads differing only in the sign of a fallback zero.

Only read-only programs with one folded axis and at least one mapped axis
can use this choice. Unknown names, missing opportunities and invalid depths
decline with `:tile`. The kernel's static shared bytes must fit the device.
Choose widths and tiles through `device/lower` or `device/load`. The derived
launch descriptors are internal. Width search keeps requested depths fixed.
A trial on a 384-square double product found no convincing speedup from
shared reads, so they remain opt-in.

**Device choices.** The compiler accepts a description of a machine as a value.
`device/profile` combines driver facts, an exact catalogue entry when available,
and explicit measured rates. A measurement overrides only a performance estimate.
In particular a rate never authorizes a wider group or a larger allocation.
A missing rate or work estimate is unknown. Candidate widths start from the current setting,
then try whole warps within the driver limits. The loaded kernel may impose a tighter limit.
For a grid that does not fit, reject before reserving any storage.

`device/load` accepts `:map-width` for independent work. Cooperative folds retain their
original cut, so changing this width cannot change the order of a reduction.
Search varies a single width across the independent launches. With
`:search-tiles? true` it also tries up to twelve additional programs at the
starting width. Each adds one tile on an eligible grid, keeping fixed tiles.
Depths start at a warp, a quarter warp and two warps, clipped to shared memory.
Both hardware facts are required for this extra search. The runner checks
the bits of the complete output, then repeats a promising timing against
the baseline. The cache distinguishes search modes and fixed tiles.
It does not choose fusion, the partition of reductions or a library implementation.
This experiment measures the synchronous resident runner. It does not yet select a LinkPlan or use the distributed executor. The cache requires device and compiler identity, including NVRTC version, options and virtual headers for CUDA. Use a dedicated device scope to release all compiled variants together:

```clojure
(require '[raster.gpu.device :as device] '[raster.gpu.device-tuning :as tune])
(with-open [gpu (device/open)]
  (let [found (tune/search gpu program host-args {:rounds 12 :search-tiles? true})]
    (tune/keep! found)
    (:choice found)))
```

Search accepts read-only programs. Upload inputs once, check output bits before
timing, then measure synchronized calls including workspace management and scalar
downloads. Array downloads and the release of the returned values are outside the
clock. Compare the winner with the starting width again before recommending it.
Neither compilation nor a normal call reads the tuning cache. A caller can pass
`(tune/kept gpu program host-args options)` merged into the load options.

Two gaps are old: bandwidth and peak operations are measured on the CPU only (`runtime/microbench`), for a GPU they come from the catalogue; and a choice was measured for one kernel at a
time. In the new route a candidate is the schedule of the whole program, so that a measurement also sees what fusion, copies and launches cost together.

### Rewrites across a graph of equations

`par/contract` was also meant as a language in which larger rewrites and fusions are easy to state: what is contracted, by which
operation, and what is done before and after. That stays a requirement on the equations:

1. **Contraction is a fact, found in an equation and never a form of its own.** The fact holds for a `reduce` whose step is
   `acc ⊕ (f₁ ⊗ f₂ …)`, where each factor reads one array or is a number, and says: ⊕ and ⊗, the factors with their axes, which axes are
   kept and which are contracted. Fusion can hide it, when a non-linear function gets into the body, so it is
   taken from the program before fusion. A step of any other form is no error, and only has no such fact.
2. **Rewrites use laws, and laws belong to the operations.** That ⊗ distributes over ⊕ is registered with the operations, as
   identities are. With it one rule each gives: the order in which a chain of products is computed (the path of `einsum`), a factor taken out
   of a fold, one fold as stages and stages as one fold, two products with a common factor as one. The same rules serve `max` and `+` or
   `or` and `and`.
3. **These change rounding, and need a permission of their own**, `:distribute`, beside `:reassociate`. They differ from fusion and
   tiles, which keep every bit. A person who writes `(A B) v` as `A (B v)` in source needs none.
4. **A rewrite is a step in the list of section 6**, before the steps that place loops, and `measure` compares the results. The
   cost that decides is the number of operations and the largest value in between, both known from the sizes.

Whether an optimizer finds much here is open. In a model the author mostly wrote the good order. Gradients are the case for it: the
pullback of a chain of products has factors in an order nobody chose. So the fact comes with the first use, a
product recognized for a library or for tiles, and the search over orders comes after the diffusion ensemble and only if a gradient there or in the
transformer gets faster by it.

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
Not tried: extents that depend on an axis in derivatives by a pass. The derivative of a fold over
`[l (+ i 1)]` runs over `[i l T]`, while one over `[s (at degree [i])]` needs a `scatter`.

The first simulation that is built is an ensemble of diffusions on a plane with a border, many time steps, a loss on
observations and the gradient for a parameter. It is compared for results, conservation, gradient, memory
and the cost of what is recomputed.

The second is the model of firms that Raster has (`raster.abm.firms`), as it needs what the first does not. It comes in three steps:

1. A period with a fixed set of firms: reads of neighbours through a table, totals per firm by `scatter-add`, a
   smooth choice between firms, and the gradient through several periods.
   The legacy `trajectory-loss` reuses initial efforts and its tests largely
   check finiteness. For a reference, require an explicit transition returning
   next efforts and utility, a distinct second period, and agreement of
   JVP, VJP and central differences. Differentiate the bounded solver and
   the converged interior solution under separate contracts.
2. The whole model, in which firms begin and end: segments of changing length, compaction, random numbers.
3. `city-rstr`, a simulation outside of this repository with inference of its parameters.

Forces between particles stay a small test.

## 9. Order of work

1. The permission as a set, the report, and this design with its programs written out against a small interpreter
   of the new equations. (Done.)
2. Values with axes and equations with index maps: validator and interpreter (done, `ir/ordered`), plain loops on
   the JVM and in C (done, [compiler passes](compiler-passes.md#loops-over-several-axes)), staging (done for the JVM,
   section 2), with relations of sizes, positions as numbers and in tests, borders, parts of longer arrays and inner parts of a plane.
3. Derivatives (done, section 5), then fusion: a map in its only reader (done), and loops that equations share, as steps of a schedule.
4. The checker (done), also for loops that a caller writes (`:loops`). Tiles and packing on the CPU and the permission `:contract` (done). `candidates`, `measure`, `search` and `keep!` on the CPU (done). GPU profiles, measured independent widths and multidimensional CUDA grids are in section 6. General cooperative tiling and device placement remain open.
5. [Diffusion acceptance test](../../test/raster/gpu/device_tensor_test.clj). A staged reflecting stencil over three planes runs for 17 steps on resident arrays.
   Compare every value against a host loop, check conservation, and compare the reverse gradient of the squared observation loss for each rate with central differences.
   Saving every fourth state yields the same terminal values and rate gradients to the bit. It takes 12 extra forward steps and peaks at 7 live forward states including the current output, against 18 for full retention.
   The host drives the time loop and adds the rate derivatives. The
   [automatic policy](execution.md#resident-trajectory-checkpoints) chooses
   variable block lengths under byte and replay limits. Compiled time
   recurrence remains open.

   `(device/measure-memory gpu #(run block))` counts every buffer in the
   synchronous device pool, including seeds, pullback outputs and workspace.
   It returns the result alongside start, end and independent peak byte counts.
   In this three-plane FP64 test, retaining every step peaked at 29,184 bytes
   in use and replay at 18,944. The second run reused the first pool. Both
   peaked at 29,184 bytes reserved, including free buffers. Each returned to
   256 bytes in use for the rates. Counts are rounded capacities of allocations
   still tracked by the pool. Driver resources, modules and allocations lost
   to an uncertain free are outside the accounting. Use a dedicated device
   for attribution and measure timing separately with observation disabled.

   On the same fixture the automatic runner accounts for an additional
   256-byte allocation for gradient presence. On the RTX 3080 Ti the
   measured peaks matched its predictions at all three limits. Full
   retention used 29,440 bytes, ten extra forward calls used 19,200 and
   eleven used 18,176. With ten replays allowed, 19,199 bytes declined
   before upload. State gradients matched full retention bit for bit.
   Terminal values and rate gradients also matched the original manual
   loop. All three runs returned to zero live bytes.
6. `int8`, BLAS as a candidate, tables with several axes, segments, the model of firms.

[Diffusion timing experiment](diffusion_bench.clj), RTX 3080 Ti, FP32,
41 interleaved synchronous samples per variant after 12 warmup rounds.
Inputs stay resident. Compilation, fetch and release are outside the
timed call. This measures the pullback for one step. For eight 256 × 256
planes the ordered median was 11.72 ms and 11.86 ms in two runs. With
`:reassociate` it was 0.63 ms and 0.74 ms. The largest absolute rate
gradient error against a separate FP64 stencil on the same inputs was
0.00119 ordered and 0.0000452 grouped. These timings came from a warm
REPL. Repeating in a separate JVM with other tests active gave ordered
medians of 13.02 and 12.63 ms and grouped medians of 1.20 and 1.15 ms.
The rate errors were identical across these runs. This is one
cancellation-sensitive input. Neither accuracy nor speedup is guaranteed.
The primal and field cotangents matched bitwise. Short folds retained the
ordered kernel. The width threshold is an initial heuristic.

The plan of section 7 starts with step 2, as places of buffers are a part of each schedule.

## 10. Decided on 2026-12-28

1. **How a tensor is written.** A value of an array with its shape, read as `(aget a i l)`, and a form that names
   axes, `(tabulate [i m j n] (sum [l k] …))`, to which `einsum` will expand. `raster.dl.tensor` moves from its global table of
   shapes to these values, and keeps its names.
2. **`:contract` is off by default.** A product then has the same bits on every target, at about half the speed
   on a CPU with fused multiply-add. One permission turns it on.
3. **The second simulation** is the model of firms (section 8). This one is a proposal still.

### What becomes of `par/contract`

It is the contraction that 0.2 has, a kind of TypedSOAC with free and contracted axes, to which `einsum` and `rearrange` expand.
An equation over named axes takes its place, and its tests are the numbers to compare. It stays until then. The
product, a function of its result and two stages are staged today, and the product has the bits of `par/contract`.
For two 340 × 340 `float` matrices on the JVM of a busy machine it took 94 ms, and `par/contract` with `compile-aot` 4.1 s, as
that route leaves the method of the `+` in the fold to be found at each step.

| `par/contract` | Here |
|---|---|
| `(aget A (+ (* i k) l))`, from which a pass finds the axes | `(aget a i l)`, whose axes are never lost |
| `:init`, `:combine` | the identity and the step of a fold |
| `:stages` | a fold in a fold, or steps of a schedule |
| `:epilogue` | fusion with the next equation |
| `:decode` | an equation over the stored numbers, fused |
| a pair of forms for each gradient (`raster.linalg.contract`) | section 5 |
