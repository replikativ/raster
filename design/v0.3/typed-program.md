# The typed program

Decided 2026-12-26. TypedClojure infers types once. The result is one
typed program, and every later step translates it and preserves its types.
This is [R9](spec_03.md) applied to literals, conversions and method
selection. It replaces the separate literal pass of
[package C1a](package_C1a_consolidation.md).

## Contract

`raster.compiler.core.typed-program/check-program` takes a method with
concrete parameter types and returns

* the checked tree,
* the kind of its result,
* what stays undecided, each with its form and reason.

In the tree:

1. **Every node has a type or is explicitly unknown.** An unknown value
   stays local: the values that depend on it are unknown, all others keep
   their types. A call on an unknown value dispatches at run time.
2. **Every number has its carrier, and every conversion is a node.** The
   rule is the [numerical model](numerical-model.md#literals). A later step
   neither infers nor repairs a carrier.
3. **Every static call names the selected method.** Raster's dispatch
   selects it, with the types of the operands. The arms of a TypedClojure
   signature never do. The call keeps the operation of the source beside it.
4. **Every form is expanded once**, with the lexical environment. A local is
   identified by its binding, not by its spelling.
5. **Every evaluation of the source is there once, in its order.** A branch
   that the types prove unreachable is checked like any other: a class
   annotation admits `nil`, and other callers may be wrong.
6. **A failure inside the checker is not a value of unknown type.** It is
   reported with its cause, separately from what the program leaves open.

The routes differ in what they accept, not in what they compute. The
checked route refuses a method with an undecided literal or an unknown
value where it needs a type. The lazy JIT accepts both.

## Consumers

| Consumer | Reads |
| --- | --- |
| Lazy JIT, `ftm`, `defn*`, specializers, `compile-aot` | The source the tree emits, with its conversions, and the types of its bindings. A list whose value is a number or an array brings its type, a host call its member. The walker adds no type of its own to what the tree has typed. `ftm` is compiled by Clojure's compiler, so its source has every operation and loop local written at its carrier |
| Checked route (`checked`, then V2) | The tree itself, array forms included. No emitted source and no second check |
| Reverse and forward AD on walked code | Literals they insert are checked as an expression over the tags of its free names |

The first row is a stage. The JIT keeps the walker, and with it structural
inference for unknown values, until it compiles from the tree. That step
belongs to C1.

## What is ours and what is TypedClojure's

TypedClojure keeps constants, locals, `do`, `let`, `try`, collections,
occurrence typing, subtyping and the annotations of Clojure functions.
Raster adds the rules a general checker has no reason to have:

| Rule | Why the checker's own does not do |
| --- | --- |
| Calls | Dispatch selects; a literal operand takes the carrier of its context |
| Loops and folds | A carry is typed by its seed and its updates, not by its seed alone |
| Branches | A literal branch takes the carrier of the other |
| Host calls and fields | The class of the checked receiver and of the converted operands selects the member |
| Array forms | They stay in the program and bind names of known types |

An unknown value has the type `Unchecked`. A computed literal value has the
type `(I Double DecimalLiteral)` or `(I Long IntegerLiteral)`, with two
marker interfaces, so subtyping, `let` and `do` need no rule. The markers
do not leave the tree: no type shown to a user contains one.

### Changes to TypedClojure

Raster depends on the released checker. A defect there is worked around at
one marked place, fixed in TypedClojure, and the workaround is deleted with
the release that has the fix. Known today, at 1.4.0:

| Change | Kind |
| --- | --- |
| `case` on a `long`: the Integer keys of `case*` count as never equal, so the arm is skipped as unreachable | Defect |
| A union drops an `Unchecked` member: `(if c unknown nil)` has the type `nil` | Defect |
| An `Unchecked` operand selects the first arity of a signature, and makes a predicate true: after `(string? unknown)` the name is a string | Defect |
| `deref` of an `Any` value fails with "No bounds for x" | Defect |
| Emitting a map changes the order of its entries, emitting a set drops equal ones | Defect |
| An option to check branches that count as unreachable | Extension |
| A supported option for the function that checks a node, and for one step of macro expansion. Raster sets both through internal keys today | Extension |

A patched version is used before a release only when a defect cannot be
worked around in one place.

## Evidence

A [trial](package_C1a_consolidation.md#the-trial-in-the-checker)
ran the rule in the checker on 2,483 library methods. Its numbers and
conversions equal those of the separate pass on all of them. 2,130 methods
are fully typed; the check it replaces accepts 1,609. It takes 4.8 ms per
method (median) against 12.3 ms. The lazy JIT already runs that check for
every annotated method, so the checker is no new cost there.

## Costs accepted

* Raster's rules use internal records and functions of TypedClojure. The
  version stays pinned, and an upgrade is a piece of work with the tests of
  this page as its gate.
* An expression costs 15 to 20 times as much to check as in the separate
  pass. A part of a loop is checked again only when the types or the
  propositions of the names it reads have changed, so nested loops stay
  linear in their depth. What a part reads is recorded where a name is
  looked up, and nowhere else.

## Acceptance

* The cases of the literal rule, and generated programs with an effect at
  every literal: same values, classes, bits and order of effects.
* Every library method: the numbers and conversions of the separate pass,
  or a difference explained by the numerical model. The pass is then
  deleted.
* Failures inside the checker over the library: none.
* The type of every binding and call that the tree gives equals the class
  of the value at run time, over generated programs and the hand-written
  methods. The promise holds for code Raster compiles. Clojure's compiler
  keeps a `float` loop local as a `double`, so typed code never goes through
  it once a route reads the tree.
* Checking the emitted source again gives the same types and no further
  conversion, except beside a generic that has a narrower result where an
  operand is wider ([Literals](numerical-model.md#literals)).
* The check of a loop with remembered parts equals the check without.
* No use of the checker outside `typed-program` and the import of its tree.
