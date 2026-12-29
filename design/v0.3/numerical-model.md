# B0 · Raster numerical programming model

Design proposal, before extraction. These are obligations on the rebuild. The
[Phase A measurements](phase-a.md) describe the implementation we have.
A small Clojure application should be able to run a scalar function without
loading a cluster planner. The same semantics must survive compilation of a
training step over a [whole cluster](cluster.md).

## 1. Values and boundaries

A program evaluates expressions in lexical scope, a definition environment
and a store. Its observable result includes the returned value or failure,
ordered visible effects, aliases promised by the API and any outstanding work.
A future CEK interpreter can step argument evaluation, calls, branches and
loops, then enter a compiled region at a call boundary with the same environment
and continuation. Represent bindings by identity and retain source locations.
Keep host objects opaque unless an adapter supplies a checked representation.
A Klara frontend could supply the same information. Neither frontend has to
implement the other's checker or embed a device runtime.

* Scalars have a specified domain, representation and conversion policy.
  Arrays have element type, rank and extents. Layout, storage and placement
  are additional facts about a realization. A rank-zero tensor, a scalar and
  an empty vector are distinct. A tensor of `raster.tensor` is an array with its dimensions, the
  last axis fastest, and shares the array. An index out of a dimension is an error, even where the
  array has an element at the place computed from it, and `aget-or` gives its last argument there. A loop over named axes takes its places in the
  order of the axes, the last one fastest, and `sum` adds in that order from 0.0.
* Structured values have a logical schema. A fixed calling convention also
  needs an ordered tree of paths and leaf representations, a checked encoder
  and a decoder preserving all observations allowed at that boundary.
* A generic function has a definition identity and a set of methods. A
  function passed as data retains its captured environment. Unknown captures
  preclude specializing on their contents.

### Conversion semantics

A V1 consumer needs the source operation, input and result carriers, and
where the operation completes. A carrier pair alone cannot determine
whether overflow throws, wraps or rounds. Keep conversions executable
through specialization and inlining. An implementation may discharge a
check with a proof covering the values and all paths to that use.

* A typed JVM array index completes as a checked signed 32-bit integer.
  A long outside the range raises ArithmeticException. Explicit
  `unchecked-int` can wrap before this boundary. A representable negative
  index reaches the ordinary bounds check. Store operands evaluate in
  array, converted index, value order. Bounds are checked at the store.
  An empty loop does no index work. Counts and shape products require
  independent contracts.
* A declared Float numerical result rounds to binary32 with IEEE
  round-to-nearest, ties-to-even, including signed zero, infinities and
  overflow to infinity. A checked Clojure host conversion retains its
  own exception behavior. The distinction must survive constant folding,
  inlining, storage, and movement to another backend.
* Forward AD evaluates the same primal conversion once and transports
  tangents in the declared spaces. Reverse AD retains the completed index
  or replays an approved pure computation under the same contract. Index
  derivatives are inactive. The transpose of a read scatters to the
  completed index. Floating adjoints project to the input tangent space
  on each edge before fan-in. The choice of derivative for a rounding
  operation must be explicit in the AD rules.
* The cotangent of an element is the sum of those of all points that read it. They add up in ascending order of the points, also for a fold, but for a recurrence,
  which goes from its end to its beginning. [Section 5 of the tensors](tensors.md#5-derivatives) has the exact order, with that of several reads. An element that no point reads, or whose value is not chosen, has none. A program gives 0.0 for it, and
  no factor is multiplied by this 0.0, so that infinity elsewhere does not make it NaN.
* `max` and `min` have the derivative of one operand alone: the one that wins, and
  the first one at a tie and when it is NaN. Zeros of either sign tie here,
  although the value tells them apart: `(max -0.0 0.0)` is `0.0` and has the derivative
  of `-0.0`. So one element of an array has the whole cotangent of the greatest. A
  fold that calls `(max carry x)` gives it to the first of several equal ones that
  it meets, or to the first NaN, and one that calls `(max x carry)` to the last. The reverse
  templates of `raster.ad` still differ in one case: they take the second operand
  when the first is NaN. The value is NaN there, and the same in both.
* Device code must prove equivalent behavior, provide ordered failure
  handling or decline. Replaying a failed kernel after writes is unsafe.

See the [host audit](host-evidence.md) for implementation coverage and
known differences.

### Literals

Revised 2026-12-25. Precision flows forward: it never depends on how a
value is used later. The [typed program](typed-program.md) applies the rule
for every route.

A number literal has no precision of its own. A *literal value* is

* a number literal,
* a name bound to a literal value, through any number of aliases,
* a call whose operands are all literal values, when the generic returns
  the carrier of its operands at every carrier those values fit,
* an `if` whose branches are both literal values,
* a loop or fold carry whose seed and updates are all literal values.

It is computed once. A call computes in `double` when one of its operands
is decimal and in `long` otherwise, and each call decides alone: the
product in `(n/+ 0.5 (n/* 3 4))` is a `long` product, and overflows like
one. Where it meets a typed value it is converted to that carrier,
rounded to nearest. It meets one as an operand beside typed operands, as
the other branch of an `if`, as the seed or an update of a carry that
has a typed update, as the argument of a typed parameter, and as a
declared result. The result of a call with a typed operand is typed.

This keeps code written once type-stable at the element precision: a
generic method compiled at `float` computes `0.5 * x` and a fold seeded
with `0.0` in `float`, and no constant widens it.

* Aliasing or sharing a literal value changes nothing: `(let [a 0.1 h a]
  ...)` means the same with `a` and with `h`. Each meeting converts the
  one value separately.
* Between typed operands of different carriers a literal value takes the
  carrier they promote to. When the generic has no method there, it takes
  the parameter type that all matching methods agree on, and else its own
  default: `(f 1 2)` with `[Float Double]` and `[Long Double]` is `(f 1 2.0)`.
* A decimal literal value never takes an integer carrier. Beside a `long`
  both become `double`. This comes before the parameter that all methods
  agree on: with methods only for `[Long Float]` and `[Double Double]`, a
  call with a `long` and `0.1` takes the second. With `[Long Float]` alone
  all methods agree, and `0.1` becomes a `float`.
* An integer literal value beside an `int` makes both `long`, by the same
  rule: a literal makes no result narrower than Clojure would. A sum over
  `int` values that starts from `0` is a `long`, and so are `(+ i 1)` and
  `(inc i)`; `(unchecked-inc-int i)` is an `int`. Where an `int` is declared,
  as by a parameter, a field, a result or an `int` array that is stored into,
  an integer literal is one. An operation on two `int` values is an `int` and
  wraps, with Raster's operators and with Clojure's in a `deftm`.
* A size is a `long`: `(alength xs)` and `(count xs)` are converted where they
  are read, though Clojure counts in an `int`.
* A constant is a number literal or an alias of one. Converting it is
  checked at compile time: a decimal constant that would become infinite or
  zero is refused, and an integer constant that its carrier cannot hold
  exactly is refused (`(n/* x 16777217)` at `float`; `16777217.0` says that
  rounding is meant). A computed literal value converts at run time like any
  other value.
* A comparison converts a literal like any other call: `(n/< x 0.1)` at
  `float` compares with the `float` nearest to 0.1.
* Conversion never removes, repeats or reorders an evaluation. In
  `(n/+ (do (log!) 0.1) x)` the 0.1 is converted and the call to `log!`
  stays. The checker repairs nothing: a call with a wrong number of arguments
  or a malformed `let` fails as it would without the pass.
* A carry is typed by its seed and its updates. The loop is checked
  repeatedly, and in each round all carries take the type of their parts of
  the round before, but never a narrower one: a `double` carry with a `float`
  update stays `double`, and the update is widened.
  1. A carry whose parts are all literal so far is *open*. An open value is
     no evidence: a call whose numbers are open or literal, and which is no
     literal value itself (`(Math/abs a)`), has no type yet. Beside a typed
     operand it is a literal like any other, so `(n/+ a x)` is typed by `x`.
     The exception is a decimal beside integers only, or an integer beside an
     `int`, in a call or among the parts of a carry. They make both `double`
     or `long` if everything open in it stays literal, but `(n/+ k a)` is a
     `float` once `a` is one. So it has no type yet either, and such a carry
     is still open.
  2. A value that has no type yet, or is an open literal, *waits* for open
     carries: a call for those of all its operands, a collection for those of
     all its elements, any other form for those of the parts that give its
     value. Which operand a function uses is not asked. A statement,
     `finally`, a test or a name that is not used gives no value. When nothing changes any more, open carries are
     *closed*, first those that wait for no other one, and those that wait
     for each other together. One that waits for a carry of a loop around is
     left open, and its value waits for that carry in turn. A closed carry is
     a literal value for the code after the loop. In the loop it has its
     default carrier, so a typed part that comes later meets a `double` or a
     `long`. The rounds go on from there. So the counter of a loop is closed
     before the sum that is computed from it.
  3. When none is left to close, an update without a type leaves its carry
     without one. An update that had none in an earlier round only does not.

  So the rounds end, and the order in which carries are listed does not
  matter. Checking the converted program again changes nothing, unless a
  generic has a narrower result where an operand is wider, as with `[Long
  Long]` to `Double` and `[Long Float]` to `Float`. Then the round in which a
  value was still narrow counts in the first check and is missing in the
  second. Such a generic is legal, and the first check decides. As in Clojure, a later initial
  value that names an earlier carry reads the converted value in its slot. A carry that is no
  number has the class its parts share; what one round adds to the structure
  of a type (a function returning a function returning ...) is dropped.
* A literal `if` or carry with a decimal and an integer part is decimal.
  Its integer constant is held as a `double`, exactly or it is refused.
  From there the value is a decimal one, and meeting a `float` rounds it.
* A collection holds its elements boxed, a literal value at its default
  carrier. What is read from it is a typed value: `(first [1])` is a `long`.
* More than two operands are nested binary calls, folded from the left or
  chained, and each binary call decides alone.
* `(n/+ 0.1 0.2)` meeting a `float` is a `double` sum rounded once. The
  inherited walker adds in `float` and can differ in the last bit. This
  is accepted.
* When the typed parts of a carry differ, the narrower ones are widened to
  the carry's carrier. An `int` branch of an `if` beside a `long` one is
  widened, too, which is exact; branches at `float` and `double` have no
  common carrier. Outside promotion these are the only conversions of a typed
  value.
* An array operand counts with its element carrier and an index counts for
  nothing: `(aset xs i 0.1)` over `float[]` stores a `float`.
* A typed parameter is typed whether or not the callee is a generic.
  Record fields and `(Fn ...)` parameters convert a literal argument.
* A generic without a method for the resulting carriers is refused by
  name: `(n/sqrt 2)` has no `long` method, and `(reduce! [m 0.0] [xs]
  (n/max m xs))` over `long[]` has a `double` carry and no typed `[double
  long]` method. Write the decimal literal, or the integer seed.
* A conversion is typed: `(n/to-float 0.0)` is a `float` and
  `(n/to-double 0.1)` a `double`. So is a host call of literals
  (`(Math/sqrt 2.0)`), at its JVM type.
* A literal the checker cannot decide, for instance beside a call without a
  declared result, is refused by the checked route. It is never guessed.
  The JVM route that is not checked leaves it as written, a `double` or a
  `long`, and dispatches on it.
* A size is the number that is given. An array constructor in a `deftm`
  converts a `long` size with a check, where Clojure wraps it, so the length
  of an array is known from its constructor.
* A `long` operand of an `int` or narrower host parameter is converted with
  a check, as in Clojure. Only an `unchecked-` conversion wraps.
* A host member is selected once, by the checker, as Clojure's compiler
  selects it: an operand of unknown class counts as `Object`. Where Clojure
  refuses a call because several number types fit, the first type that all
  of them widen to is taken.
* Host arithmetic inside `deftm` keeps the operand carrier: `(* a b)` over
  `float` is `float`, as the bytecode compiler already computes it. Decided
  2026-12-25. The checked route declines it until the typed program types it
  this way. See the next section.
* A value is not a literal because it is constant. A `Double` Var, a
  `:- Double` parameter and a host value passed into a kernel keep their
  carrier; converting them is explicit (`oftype`, `to-float`).
* A backend without `double` declines a literal value that is not a
  compile-time constant.
* A map's element type is the carrier of its body. A store does not
  convert. The declared result type and the array given as `:like` declare
  the element type: a literal body takes it, a typed body of another
  carrier is refused. Where the form names a cast (`par/pmap`, `par/map!`),
  the source asks for that conversion and the cast is the element type,
  qualified or not. An element type that is no carrier (`short`) is refused
  as the declared result of a map; store into such an array with `par/map!`.
* The accumulator of a contraction has the carrier its form declares
  (`:acc-dtype`, or the `:dtype` of its outer stage), else that of the
  elements of its output, and starts from the zero of that carrier. A literal
  summand takes it. A typed one of a lower carrier is converted to it, and so
  is any other where the form declares the accumulator. Without a declaration
  a higher one is refused. The same holds for what an epilogue
  stores. Stages are a schedule: the JVM sums a staged contraction without
  them, so its rounding may differ from that of a device.
* A kind is evidence. What a call returns is known only from the method that
  dispatch selects for it, from a declaration, or from the JVM. A keyword
  read is known only for a field the type declares under exactly that key.
  With a default it is typed like an `if` between the field and the default,
  since a value of a class may be `nil`: a literal default takes the carrier
  of the field. The field itself is not converted, so a decimal default is
  refused for a field of integers. Without a default the read of a number
  field is a number, and a receiver that is `nil` is an error there, as when
  a `nil` is unboxed.
  Anything else is unknown, and a refused constant leaves an unknown value.
* A macro is expanded once. It sees the lexical names and their hints in
  `&env`. What else a macro reads there is not specified.

The type checker decides literals, once, and the
[typed program](typed-program.md) it returns holds every conversion. What
follows sees typed values only and needs no knowledge of literals. No later
pass models or repairs this decision.

### Raster's operators beside Clojure's

Decided and implemented 2026-12-25. Numerical code uses the operators of
`raster.numeric`. A namespace opts in, with `ns-raster` or an explicit
`:refer`; no other namespace changes. In a namespace that opted in, plain
Clojure functions keep working, so the operators extend Clojure's:

* Where `clojure.core` returns a value for `Long`, `Double`, `BigInt` and
  `BigDecimal` operands, at any arity and passed as a function, the Raster
  operator returns the same value and type. Where it throws on `nil`, so
  does Raster's.
* Beyond that it is Raster's own: `Float` and `Integer` stay narrow,
  arrays, duals and user types have methods.
* A result type never depends on the operands' values, which a typed kernel
  could not express. So two results differ. `/` of two integers is a
  `Double`, where Clojure returns a `Long` or a `Ratio`; `quot` is the
  integer division. `min` and `max` of mixed operands have the promoted
  type, where Clojure returns the smaller or larger operand itself.
* `Ratio` is outside the contract for now. Operands that are ratios go to
  Clojure's operator.
* Overflow: `(n/quot Long/MIN_VALUE -1)` throws, where Clojure wraps.
  Division by zero is Clojure's compiled form: infinite for `/` of
  doubles, an exception for `quot`, `rem` and `mod`.
* More than two operands fold from the left, or chain for a comparison.
  `set-variadic!` declares which; dispatch, the compiler and the checker's
  signatures read the same declaration. In a `deftm` a fold evaluates like
  Clojure's inlined `+`: an operand is evaluated just before the call that
  uses it, so when `a + b` throws, `c` was not evaluated. A chain evaluates
  all operands first and needs links that return a Boolean; symbolic
  comparisons are combined explicitly.
* Comparison never rounds. A `Long` and a `Float` compare as doubles, a
  `Long` and a `BigInt` exactly.
* `nil` is no value of a parameter the JVM passes as a primitive. A
  `:- Double` parameter refuses it, and `java.lang.Double` accepts it. A
  Boolean is no number: `(double false)` throws.
* A local whose value may be `nil`, `false` or a number, or that comes from
  an operand of unknown type, has no static type. Calls on it dispatch at
  run time.

`raster.numeric-host-test` compares both sets of operators over 23 by 23
values. A generic call from a plain function costs about 100 ns, after 1,400
to 3,200, against about 20 for Clojure's boxed `+`. The rest is dispatch.
Clojure's inlined primitive arithmetic stays far cheaper, so a hot loop
belongs in a `deftm`.

### Structured inputs are a useful first boundary

Raster's [current adapter](../../modules/raster-core/src/raster/compiler/core/params_flatten.clj)
flattens before TypedClojure checks the kernel. It sorts HMap keys by string
and walks HVec indices in order. Raster treats its shorthand as closed.
TypedClojure's HMap parser defaults to open. The concurrent Ansatz CljCore
Malli adapter (c82f18f4) also defaults to open and separates optional presence
from a nullable value. Keep the source dialect on input.

For example, a parameter with this explicit Raster signature

```clojure
(HMap :mandatory {:z (Frozen A) :a (HVec [(Param A) B])} :complete? true)
```

has paths `[:a 0]`, `[:a 1]`, `[:z]`. For `{:a [w nil] :z w}`, shape
checking succeeds. Leaf checking must still decide whether B admits nil.
The two references to w share storage. Param and Frozen describe optimizer
roles. Neither proves exclusive ownership, immutability or that the primal
is dead in a pullback. Before updating w, resolve tied parameters explicitly
or decline that update.

Use full typed path components and fresh binding IDs. The current
`path->sym` drops keyword namespaces, so `:q/w` and `:k/w` can yield the
same spelling. Both produced `w__w` under root `w` in a REPL probe.
A second probe passed `(->P 3)` for `(defrecord P [a])` through
`assert-tree-shape!` with `(HMap {:a A})`. Applying `flatten-value` and
`unflatten-value` returned a PersistentArrayMap. These observations concern
the helpers. Require both end-to-end cases in B1. Generated display names
cannot serve as identities.
For open rows retain extras in a residual value or require an exact-shape
guard with ordinary fallback. Preserve field presence, record identity and
metadata wherever observable. Reject unsupported representations before
execution. The existing closed tree adapter rejects extras and optional
specs. A proof of field presence alone cannot authorize flattening.

## 2. Calls and specialization

Evaluate arguments once in source order. Resolve using the generic's
selection rules, including ambiguity and missing-method behavior. Cache the
resolved call with argument representations, conversions, result contract,
selected method, lookup dependencies and any facts used by lowering.
A new more specific method can invalidate a hit even when the old body is
unchanged. Include relevant negative lookups, capture assumptions, method
table, definitions, laws and target capabilities. Separate dynamic bindings
and classloader identities. Treat shape and value assumptions as guards.

* Late calls resolve at the original call point.
* Guarded calls check the historical dependencies against a coherent current
  observation. On a miss, resolve again with the already evaluated arguments.
* Pinned calls require an explicit snapshot contract. Keep code and resources
  live through completion. Never silently pin an ordinary REPL call.

Guard validation and use need a common linearization point or an immutable
snapshot. Otherwise keep late dispatch. A cache hit cannot justify refreshing
old evidence. [Var snapshots](../../modules/raster-core/src/raster/compiler/core/method_entry.clj)
cover one part of this. The model's revision sum assumes an unchanging registry
identity, monotonic counters, no wrap and complete invalidation. Use exact
dependency records in production until these conditions are demonstrated.

A compiled caller may hold the receiver of a late call as a constant only
while a notification of every change to that binding relinks it before
the next call. On the JVM the root of an implementation Var is such a
constant. Replacing a method of the same signature takes effect at the
next call of an already compiled caller.

### Live and linked code

The words are those of Klara's contract (`klara-lang/contract/language.md`,
"Worlds and reload"), so that Raster's code can move there.

* The **world** is every definition, method table and declaration that a
  compiler reads. Clojure's Vars are mutable, so there is one current world and
  a **revision** that counts its changes. In Klara a world is an immutable
  value, and several can be used side by side.
* The **basis** of compiled code is the questions its compiler asked of the
  world, with the answers: which method these operands select, the declared
  result of a callee, the source of an inlined or differentiated method, the
  value of a Var that became a constant. That no better method exists is part of
  an answer. Compiled code is valid as long as every question has the same
  answer. A definition made again from equal text is another answer.
* Compiled code is **live** by default. A call uses the definitions of one
  world that is current at some time after the call starts. After a change, only code of which an answer changed
  is compiled again, at its next call. If the new definition is outside a
  compiler's fragment, the call runs the method in the ordinary way.
* **Linked** code would keep the definitions it was made from. Linking shall
  always be explicit and is not built. An ordered program is no linked value:
  it names its operations, and `compile-program` takes the methods that these
  have when it runs.
* The names of a definition are resolved when it is evaluated. An alias or a
  referral that changes later does not change the compiled code. If the method
  has to be compiled again and one of its names now means another Var, the call
  fails with `:moved-names` and asks for the definition to be evaluated again.
  Raster never compiles a source under another meaning of its names.
* What only follows from definitions counted before is no change of the world:
  making a method from a registered template, compiling a method, and putting
  its code in place.
* A change has taken effect when the form that made it returns. A call on
  another thread may still use the old code until then.
* Code is made in one world. If a definition changes while a compiler runs and
  gives another answer, the compiler starts again. After eight attempts it gives up with the last failure,
  or with `:unstable-definitions`.
* An answer counts only in one world too. To ask can make a method from a
  template; then all questions are asked again.
* Whoever changes the methods of a generic, and whoever compiles one, holds one
  lock (`world/definitions`). So no compiler reads a method table that is being
  changed. A `def` takes no lock and is found by the questions.

A call that has started keeps the code it entered with. Definitions inlined in
that code therefore belong to one world. A late call inside it reads its
receiver when it is reached, so it can see a definition that changed during the
call. Klara gives the whole call one world. Raster promises that only for one
compiled unit.

A value read from a Var is live too, also with `^:const`: Clojure and Klara
keep such a value in code compiled before, Raster compiles the reader again. A
dynamic Var is read at each use, in the binding of the thread.

Not covered:

* Unbinding a root and `alter-meta!` notify nobody. A caller sees them after the
  next counted change of the same Var. Annotations of Typed Clojure (`t/ann`)
  are not tracked at all.
* The functions of `clojure.core` are taken as fixed.
* A macro is expanded when its caller is compiled, which for a method is its
  first call. A redefined macro does not reach callers compiled before.
* Operation descriptors, typed macros and promotion rules are not questions of a
  basis yet. Their changes are counted, but the code made with them is kept.
* A namespace holds one method per simple name and tags. A second generic with
  the same simple name needs its method for the same tags in another namespace;
  the definition is refused with `:shared-method-name`.
* The Var of an implementation (`…-impl`) belongs to Raster: no watch,
  validator or other root on it is supported.
* A watch on a Var, and a macro when it is expanded, may run while a method is
  compiled or changed. A watch must not define or call typed methods, and a
  macro must not load a namespace, while another thread does so: both can wait
  for each other.

Implementation: [world](../../modules/raster-core/src/raster/compiler/core/world.clj)
(revision, questions, readers), [live entries](../../modules/raster-core/src/raster/compiler/core/live.clj)
for `compile-aot` and `compile-staged`. An entry compares the revision on each
call, and asks its questions again only when it differs. A method compiled at its first call has
no such check. A change puts the compiled methods that asked about the changed
definition back to their state before the first call, and asks nothing itself.
Their next call asks whether the kept code still holds, and compiles only if it
does not.

## 3. Effects and control

Functional values are the default. Track reads and writes by region, allocation,
escape, failure, divergence, external interaction, submission and suspension.
Unknown effects remain ordered. A pure operation may throw or diverge.
Dropping it requires totality and no observable identity or resource change.
Folding also needs closed inputs and matching numerical behavior. Preserve
strict unused bindings, branch-local failures, all recur operands, zero trips,
induction domain and exit. Preserve observable allocation failure and cleanup
order. Confine private mutation to fresh storage or a proved exclusive interval
whose previous contents are dead. Explicit mutation must honor aliases.

An array operation may write its result into an array the caller passed
in. This is a declared write, named on the operation and listed in its
effects and in those of the program. It is not reuse. Only the writing
operation and operations before it may read the previous contents through
that input. No rewrite moves the write above such a read.

A destination shares no storage with any other array input. The entry
checks this before any work and refuses the call. The rule names inputs
only. It does not depend on which operations read them or in what order,
so no rewrite can change which calls are accepted. A caller that wants
to read and write one array names it once, as one input. (Decided
2026-12-25. The earlier rule allowed sharing with an input that was not
read later, and fusion changed which inputs those were.)

A rewrite preserves failures. A program is validated completely before
the first rewrite, and an equation is dropped only when it cannot fail.

All array operands of one operation have the same extent. A compiled
entry checks this before any work and fails with the sizes. It never
reads or writes by the length of one operand alone: off the JVM heap no
bounds check stands behind it.

Sizes are checked first on every compiled route. When a call would also
fail for another reason, the size error may be the one that is reported.
Nothing else about failures is free: a call that succeeds in the source
succeeds, and a check never moves before a store the caller can see or an
unknown call, nor into, out of or across a `try`.

## 4. Memory and locality

See the [versioned resident model](resident-model.md) for grouped access,
publication, failure and device replay checks.

One owner retires each physical allocation generation. Imports retain a
provider lease. Views name the physical identity, offset, byte span, dtype,
shape and strides. Check alignment, bounds and arithmetic overflow before
access. A conservative span may include holes. Never use distinct logical
paths as disjointness evidence. Empty spans touch no bytes but a submitted
handle may still require a lease.

Reserve every access before submission. Readers and borrowed outputs exclude
overlapping writes. Writers exclude overlapping accesses. A retained view or
pending operation prevents retirement. Reuse requires last use including
pullbacks, transfers and other branches. Forked decoder prefixes may share
reads. Append privately or copy before writing a shared region. Pinning,
registration, coherence and locality belong to explicit storage plans with
capacity limits and matching teardown. Count staging and transient peaks.

## 5. Numerical policy
See [scalar dispatch and division](julia-compatibility.md) for the current CPU subset.

Default to the selected source operation's behavior. Record input, accumulator
and result precision, rounding, conversions, integer overflow and division
behavior, signed zero, NaN handling, subnormals and permitted contraction.
Checked addition, wrapping addition and Clojure promotion are distinct.
Any reassociation, mixed precision, approximate intrinsic or different
reduction tree needs explicit permission. Specify whether reproducibility
means fixed order, bitwise equality on a declared target set or a stated
error bound with a comparison procedure. Tolerance in a test grants no
rewrite permission. Preserve random stream identity and draw order unless
the program specifies independent indexed streams.

### What a target may change

`+ - * /`, `sqrt`, comparisons, choices and conversions give the same number on
every target: the correctly rounded one in the carrier of the operation, with
nothing contracted and subnormals kept. A caller may permit that a product and the sum that takes it are rounded once (`:contract`, off by default). The
compiler then writes `fma` into the program ([`passes/fused`](../../modules/raster-compiler/src/raster/compiler/passes/fused.clj)): in `a * b + c * d` it takes the last product, and
differences and grouped folds stay. No compiler of a target chooses, so the numbers are the same on every target that has the instruction, and the report counts these sums (`:fused`). A target without it keeps
two roundings. Two things are the target's own:

* **Mathematical functions, with the permission `:target-functions`.** `exp`, `log`, `sin`,
  `pow` and the others then come from the target and have its documented error, for CUDA up to 2 ulp for `exp`
  in `float`. Whether a result is a NaN, an infinity or a zero, and its sign, are those
  of the source: a target whose function differs there, as C's `pow(1, NaN)`, gets
  a correction. The tests compare this at special arguments, not at each border where a
  result overflows or underflows.

  Decided 2026-12-28, as in Klara: the default will be the same numbers on every
  target, those of `StrictMath` rounded to the carrier, by the fastest code that
  gives them. The permission and the report are there, for CUDA and for native code. Until the default
  changes, a caller who names no permissions gives `#{:target-functions}`. With an explicit set
  without it, a target calls the functions of Raster, and a program that needs another one is
  declined (`:function`). Next are a fast version for GPUs, in
  `float` with `double` only for arguments that are hard to round; then the
  change of the default; then more functions than `exp` and `log`.

  The report is `:functions` in the metadata of the compiled function: for each operation and carrier the
  function that is called, whether its numbers are those of the `:source` or of the `:target`,
  and why (`kernel/with-functions`).

  Raster has the first two of such a library. `exp` and `log` of a `float` in
  [functions.h](../../modules/raster-compiler/src/raster/compiler/backend/functions.h) use only
  operations that are the same on every target. They give the result of
  `StrictMath`, rounded to `float`, for each of the 2^32 arguments, and so does
  `Math` on the JVM of the test machine. Native code for the CPU always uses them.
  With them a training step in `float` has the same bits on CUDA as on the JVM (`device-test`).
  They compute in `double`, which made that step two to three times as slow for a
  million elements and more on an RTX 3080 Ti, so CUDA calls its own when it may.
* **The sign and the payload of a NaN.** That a result is a NaN is specified,
  and which NaN is not. An operation that reads the sign, such as `copysign`,
  may give either sign for one.

A fused multiply-add rounds once where `a * b + c` rounds twice. The compiler does not
make one from the two operations. A permission `:contract`, off by default, comes with the
tiles that need it ([tensors](tensors.md#4-order-and-what-a-tile-may-change)).

A sum that is combined in blocks (`:reassociate`) also depends on the cut, the
width of a group, the limit of groups and the least number of rounds in one
(`schedule/default-cut`). The cut is part of what a caller
chooses, never of what the device happens to be.

## 6. Transformations

| Boundary | Result | Required evidence |
|---|---|---|
| Source to resolved calls | Scoped operands, control and dynamic exits | Evaluation order, lookup and conversion |
| Specialization and simplification | Guarded residual program | Assumptions, laws, effect and failure preservation |
| Differentiation | Primal, saved state, pullback | Activity, derivative domain, accumulation policy, original versions or saved copies |
| Scheduling | Local and distributed tasks, views and dependencies | Coverage, communication, resource bounds, numerical order |
| Lowering and binding | Artifacts, then live executable | Target support, ABI, guards, acquired leases |

These are information boundaries. Use a single resolver and reuse its facts
across lazy compilation and AOT. Recompute invalidated facts after a rewrite.
At the REPL a proposed pass supplies version, accepted inputs, required facts,
transformation, invalidations and validator. Expose before/after forms and
decline reasons. Keep target emitters separate from mathematical laws.
An untrusted rewrite needs independent validation or stays experimental.
Unknown operations retain ordinary execution where the boundary is safe.
Otherwise decline the enclosing transformation. Hardware measurements rank
legal schedules and can trigger replanning at a safe boundary.

## 7. Execution

A synchronous call resumes the caller exactly once with a value or failure.
No hidden suspension inside a synchronous region. Leave callbacks, FRP
bookkeeping and cancellation with the host runtime unless their semantics
are supplied. An asynchronous call returns a ticket. Submission, access
completion and successful publication are separate. Definite rejection
releases reservations. Unknown acceptance retains them and forbids blind
retry. Cancellation of interest cannot release a device's references.
Failed work can become quiescent without producing a valid result. Close
rejects new work and drains or refuses while live. Reopen uses fresh identity.

## 8. Evidence and limits

Run on JDK 25 from the project root.

```sh
clojure -J-Xmx2g -Sdeps '{:paths ["src" "modules/raster-core/src" "verified"]}' -M -m b0.check
clojure -J-Xss16m -J-Xmx1g -Sdeps '{:deps {org.replikativ/ansatz {:mvn/version "0.2.686"}}}' -M verified/b0_proofs.clj
```

* [Model](../../verified/b0/model.clj) and [checks](../../verified/b0/check.clj)
  exercise a single owned generation at a time, delivery, and a toy exact/default
  dispatch. Compare 225 pairs of dense spans with Raster, check nine access
  combinations per pair, and probe tree conversion, Var rebinding and routes.
  The transition traces are specification examples. They do not exercise a
  driver, concurrent dispatch or actual network delivery.
* [Ansatz](../../verified/b0_proofs.clj) checks four arithmetic properties.
  A reader keeps the hold count positive, releasing one of two or more leases
  leaves a hold, ordered spans separate, and equal stamps imply equal monotone
  revisions. This assumes accurate accounting. It leaves transition invariants,
  completeness of dependency capture and implementation refinement open.
* Before retiring a path, compare ordinary, optimized and declined cases on
  independent consumers. Measure cold load, first specialization, warm time,
  allocations, transfers, peak live bytes and retained results separately.
  Include a Foerster recurrence and a structured predictor or decoder. Check
  gradients against independent oracles. Keep the [Phase A gates](phase-a.md)
  and add the [cluster tests](cluster.md) as their consumers move.
