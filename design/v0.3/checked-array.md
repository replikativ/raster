# Checked array methods to native CPU code

Run `design/v0.3/check-array` with JDK 25 and a C compiler. Set
`RASTER_CC` to the compiler executable if it is not `cc`. The command
loads the two standalone Raster modules and the experiment directory.
The inherited source tree, hardware catalogue and GPU runtime are absent.

The [acceptance cases](checked_array_cases.clj) start from ordinary methods.

```clojure
(r/deftm loss [xs :- (Array double) ys :- (Array double)] :- Double
  (reduce! [a 0.0] [xs ys]
    (let [z (n/+ xs ys)] (n/+ a (n/* z z)))))
```

For an interactive experiment in that namespace, inspect the same V2 value
before and after differentiation.

```clojure
(def linked (stage #'loss 3))
((:guard! linked))
(def d (rev/vjp (:program linked)))
(ir/interpret d [[1.0 -2.0 0.5] [0.0 1.0 0.5] 1.0])
;; [3.0 [2.0 -2.0 2.0] [2.0 -2.0 2.0]]
(def placement (backend/inspect-storage d 65536))
(plan/source (:plan placement) :c)
```

## Responsibilities

* The TypedClojure extension owns the generated loop and identifies its
  checked lexical binders, initial carry and transition. The same loop
  template implements broadcast, left reduction and inclusive scan.
* The [bridge](checked_array.clj) imports that transition through the
  existing V1 importer. It maps array arguments by binding identity and
  checks the scalar carriers and selected methods. Only the original
  Double addition and multiplication definitions supply numerical laws.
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

## Evidence and limits

The tests cover repeated inputs, nonzero initial carries, analytic JVPs
and VJPs, changed lookups, replaced roots, unsupported arithmetic and
empty domains in the interpreter. The 65-step recurrence has a known
fixed point and unit derivatives. Its native pullback must agree with
full retention and with replay under a 256-byte private array budget.
The three-step scan changes its carry and checks nonuniform gradients.

This is an experimental single-operation path. All arguments must be
equal-length Double vectors, with a fixed extent and a literal Double
initializer for folds. Slices, captures, nested combinators, mixed
precision and arbitrary control flow need separate admission evidence.
Native lowering still requires positive widths. The lookup check is
conservative for lexical shadows and records resolved source Vars only.
It does not establish equivalence for arbitrary macro changes or concurrent
namespace mutation. A full public entry point still needs argument and
shape guards, a lifetime for compiled artifacts and an explicit fallback.
