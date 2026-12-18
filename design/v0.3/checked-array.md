# Checked array methods to native CPU code

Run `design/v0.3/check-array` with JDK 25 and a C compiler. Set
`RASTER_CC` to the compiler executable if it is not `cc`. The command
loads the two standalone Raster modules and the experiment directory.
The inherited source tree, hardware catalogue and GPU runtime are absent.

The [acceptance cases](checked_array_cases.clj) start from ordinary methods.

```clojure
(r/deftm chain [xs :- (Array double) ys :- (Array double)] :- Double
  (let [zs (broadcast [xs ys] (n/+ xs ys))]
    (reduce! [a 0.0] [zs] (n/+ a (n/* zs zs)))))
```

For an interactive experiment in that namespace, inspect the same V2 value
before and after differentiation. `bridge/stage` (`raster.compiler.passes.stage`)
returns a program over size parameters, here one size `n0` shared by both
arrays, or `{:declined reason …}`. The interpreter binds sizes from the
argument lengths. The C lowering needs them bound first.

```clojure
(def linked (bridge/stage (r/resolve-deftm-var #'chain)))
((:guard! linked))
(def d (rev/vjp (:program linked)))
(ir/interpret d [[1.0 -2.0 0.5] [0.0 1.0 0.5] 1.0])
;; [3.0 [2.0 -2.0 2.0] [2.0 -2.0 2.0]]
(def placement (backend/inspect-storage (ir/bind-sizes d '{n0 3}) 65536))
(plan/source (:plan placement) :c)
```

## FP32 and frozen inputs

```clojure
(r/deftm projection [x :- (Array float) w :- (Array float) seed :- Float] :- Float
  (reduce! [a seed] [x w] (n/+ a (n/* x w))))

(def p (ir/bind-sizes (:program (bridge/stage (r/resolve-deftm-var #'projection))) '{n0 3}))
(def x (mapv float [1 2 3]))
(def w (mapv float [0.5 -1 2]))
(ir/interpret (rev/vjp p {:wrt ['a0]}) [x w (float 0) (float 1)])
;; [4.5 [0.5 -1.0 2.0]]
```

The checked signature determines precision. The derivative request selects
only x. The delayed pullback borrows w alone, 12 bytes for three Float values.
Freezing a parameter for differentiation still requires it to stay live.
The [binding pass](joint_passes.clj) can also bind an encoded stream to a
logical Float input. Inspect the three-element projection above with F16
storage using the compiler experiment below.

```clojure
(def split (backend/delayed p {:wrt ['a0] :input-encodings {'a1 :f16}
                               :resident-budget-bytes 6}))
(select-keys split [:borrowed :leased-bytes :resident-bytes])
;; {:borrowed [a1], :leased-bytes 6, :resident-bytes 6}
(:stream-bytes (:forward split))  ;; [16 6]
(:stream-bytes (:backward split)) ;; [6 4]
(plan/source (:backward split) :c)
```

The names above refer to SSA input ports in the compiler harness. A future
loader should supply the encoding from validated tensor metadata. The
projection method stays unchanged. With plain inputs the three weights
share an allocation with x and seed. Only 12 bytes are leased but the
entire 28-byte root stays resident. With a separate F16 stream only six
bytes stay resident. Both plans output FP32. No gradient is requested for
the encoded data. AD acts on decoded logical values.

The [physical layout](joint_storage.clj) specifies planes in C argument
order. Each logical stream contains one or more planes. Pass each plane
as a separate pointer, then the output pointer, step count and lane count.
Ordinary planes are element-major with contiguous lanes. A shared stream
stores one copy across lanes. Use joint-storage/allocated-bytes to obtain
the physical sizes for a concrete batch. The caller must provide
the declared extents multiplied by the lane count, native byte order,
non-overlapping output and unchanged borrowed inputs through the last use.

| Input encoding | Physical input per lane | Load into FP32 |
|---|---|---|
| `:plain` | ordinary inputs packed in port order | direct |
| `:f16` | binary16 words | exact expansion |
| `:bf16` | bfloat16 words | shift into the high bits |
| `:q8-signed-32` | signed bytes followed by a separate Float scale plane | code times scale at floor(index / 32) |

Each encoded input has a dedicated stream. The generated expression reads
the planes at the consumer, including in the delayed pullback. For 64
weights the signed Q8 training layout needs 64 code bytes and eight scale
bytes. Widths must be multiples of 32. No activation quantization or
integer dot substitution occurs. GGML Q8_0 has a different scale format.
The [downstream checks](downstream.md) exercise shared streams on mapped
CPU inputs and both staged and resident OpenCL weights. Automatic model
loading, asynchronous retirement and full training remain [migration gates](weights.md).

Validation enforces one floating precision across ports, fold seeds, local
bindings and literals. Long index arrays are separate. The C harness declines
indexed FP32 programs until it has an integer stream. The delayed device pullback and workgroup tree
scheduling remain FP64. FP32 supports scoped shared weights. The ordered interpreter rounds each FP32
operation. Compile generated C with contraction disabled and without fast math.
The cases cover cancellation, overflow, subnormals, negative zero, a product
that exposes contraction, a broadcast feeding a scan and segmented replay.

## Responsibilities

* The TypedClojure extension owns the generated loop and identifies its
  checked lexical binders, initial carry and transition. The same loop
  template implements broadcast, left reduction and inclusive scan.
  The annotation records the operation and arity. Read binders from the
  final checked tree because later analyzer passes can replace their identities.
* The [bridge](../../modules/raster-compiler/src/raster/compiler/passes/stage.clj) imports that transition through the
  existing V1 importer. Sequential lets extend a lexical environment after
  each initializer. Each combinator contributes one equation, even when
  several consumers reference its result. Captured scalar bindings become
  additional V1 parameters on first use and rank-zero V2 operands. A fold
  seed is a separate dependency even if the body captures the same value.
  The bridge checks the scalar carriers and selected methods. A call site
  becomes the generic function's qualified symbol when `ir.scalar-op` admits
  it at the program's precision and the selected method is the homogeneous
  one at that precision. Laws come from the operation's descriptor.
  Each array parameter starts with its own size; an operation over several
  arrays makes their sizes one.
* The ordered IR owns array semantics. A scan exposes its emitted rows
  while its final carry remains internal. Forward and reverse passes
  produce ordinary ordered programs. The [lowering](joint_ordered.clj)
  is shared with the joint experiments and has no dependency on the old
  fusion oracle. The test harness compiles C with contraction disabled
  and runs it in a subprocess.
* The guard checks the backing definition, retained source Var lookups
  and selected dispatch targets. Call it before using a staged program
  as a live specialization. Exported source is a frozen artifact. The
  harness does not implement relinking or synchronization with edits.

## Delayed gradients

`rev/linearize` builds one ordered VJP and splits its equations before fusion.
Use `:combined` when all seeds are available up front. For delayed evaluation,
`:forward` returns the original results in occurrence order followed by private
saves. The input order of `:backward` is given by four vectors.

| Ports | Meaning |
| --- | --- |
| `:borrowed` | Original inputs still read by the backward equations, including passive indices |
| `:retained` | Computed results also needed by the backward equations, once per value |
| `:saved` | Internal forward results that cross the split |
| `:seeds` | One cotangent per result occurrence, including duplicates |

A value belongs to only one of the first three groups. The backward program
can be absent when no gradients were requested. Both programs are ordinary
checked ordered IR. A caller must preserve the values across the split.

For `chain` only the three sums cross the split. Neither input is needed
for the derivative. The native test runs the forward program once and feeds
its saved sums to two backward calls with different seeds. The test transfers
these values through the host. The separate [OpenCL test](resident-model.md#delayed-ordered-gradients-on-opencl)
keeps private saves on device and checks retention and replay under
independent memory budgets.

## Evidence and limits

The tests cover repeated inputs, nonzero initial carries, analytic JVPs
and VJPs, changed lookups, replaced roots, unsupported arithmetic and
empty domains in the interpreter. The 65-step recurrence has a known
fixed point and unit derivatives. Its native pullback must agree with
full retention and with replay under a 256-byte private array budget.
The three-step scan changes its carry and checks nonuniform gradients.

The composition tests compare ordinary JVM calls with ordered interpretation
and compiled C. They exercise shared producers, aliases, lexical shadowing,
scalar captures, repeated uses of the initial carry and empty input.
Subtraction and division stage; the C lowering declines them by name. An
operation outside the admitted set, such as `raster.numeric/mod`, declines
staging even in a discarded initializer.

This experimental path accepts arrays whose extents are equal where an
operation combines them, and scalar arguments of the same precision (Float or Double). Array results can feed later operations through
lexical bindings. A fold may start from a literal, argument or earlier scalar
result. The method returns one computed value. Slices, nested array operations
inside scalar steps, mixed precision and arbitrary control flow need separate
admission evidence.
Native lowering still requires positive widths. The lookup check is
conservative for lexical shadows and records resolved source Vars only.
It does not establish equivalence for arbitrary macro changes or concurrent
namespace mutation. A full public entry point still needs argument and
shape guards, a lifetime for compiled artifacts and an explicit fallback.
