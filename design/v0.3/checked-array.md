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
before and after differentiation.

```clojure
(def linked (stage #'chain 3))
((:guard! linked))
(def d (rev/vjp (:program linked)))
(ir/interpret d [[1.0 -2.0 0.5] [0.0 1.0 0.5] 1.0])
;; [3.0 [2.0 -2.0 2.0] [2.0 -2.0 2.0]]
(def placement (backend/inspect-storage d 65536))
(plan/source (:plan placement) :c)
```

## FP32 and frozen inputs

```clojure
(r/deftm projection [x :- (Array float) w :- (Array float) seed :- Float] :- Float
  (reduce! [a seed] [x w] (n/+ a (n/* x w))))

(def p (:program (stage #'projection 3)))
(def x (mapv float [1 2 3]))
(def w (mapv float [0.5 -1 2]))
(ir/interpret (rev/vjp p {:wrt ['a0]}) [x w (float 0) (float 1)])
;; [4.5 [0.5 -1.0 2.0]]
```

The checked signature determines precision. The derivative request selects
only x. The delayed pullback borrows w alone, 12 bytes for three Float values.
Freezing a parameter for differentiation still requires it to stay live.
The test decodes one half-precision row on the host before invoking the
program. Packed inputs and in-kernel decoding remain [migration gates](weights.md).

Validation enforces one floating precision across ports, fold seeds, local
bindings and literals. Long index arrays are separate. The C harness declines
indexed FP32 programs until it has an integer stream. The device runner and
workgroup scheduling remain FP64. The ordered interpreter rounds each FP32
operation. Compile generated C with contraction disabled and without fast math.
The cases cover cancellation, overflow, subnormals, negative zero, a product
that exposes contraction, a broadcast feeding a scan and segmented replay.

## Responsibilities

* The TypedClojure extension owns the generated loop and identifies its
  checked lexical binders, initial carry and transition. The same loop
  template implements broadcast, left reduction and inclusive scan.
  The annotation records the operation and arity. Read binders from the
  final checked tree because later analyzer passes can replace their identities.
* The [bridge](checked_array.clj) imports that transition through the
  existing V1 importer. Sequential lets extend a lexical environment after
  each initializer. Each combinator contributes one equation, even when
  several consumers reference its result. Captured scalar bindings become
  additional V1 parameters on first use and rank-zero V2 operands. A fold
  seed is a separate dependency even if the body captures the same value.
  The bridge checks the scalar carriers and selected methods. Only the original
  Float and Double addition and multiplication definitions supply numerical laws.
  Replacing either implementation requires fresh evidence.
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
scalar captures, repeated uses of the initial carry and empty input. An
unsupported operation in a discarded initializer still declines staging.

This experimental path accepts equal-length arrays at a fixed extent
and scalar arguments of the same precision (Float or Double). Array results can feed later operations through
lexical bindings. A fold may start from a literal, argument or earlier scalar
result. The method returns one computed value. Slices, nested array operations
inside scalar steps, mixed precision and arbitrary control flow need separate
admission evidence.
Native lowering still requires positive widths. The lookup check is
conservative for lexical shadows and records resolved source Vars only.
It does not establish equivalence for arbitrary macro changes or concurrent
namespace mutation. A full public entry point still needs argument and
shape guards, a lifetime for compiled artifacts and an explicit fallback.
