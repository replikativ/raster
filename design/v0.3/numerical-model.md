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
  an empty vector are distinct.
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
* Device code must prove equivalent behavior, provide ordered failure
  handling or decline. Replaying a failed kernel after writes is unsafe.

See the [host audit](host-evidence.md) for implementation coverage and
known differences.

### Literals

A number literal has no precision of its own. It takes the carrier of the
value it is combined with: the other operands of its operation, the other
branch of its `if`, the update of the fold it seeds, the parameter or
declared result it is passed to. It is rounded to nearest on the way. A
literal that meets only other literals stays a literal. A literal that
meets nothing becomes `double` when decimal and `long` when integer. A
decimal literal never takes an integer carrier.

This keeps code written once type-stable at the element precision: a
generic method compiled at `float` or below computes there, and no
constant widens it to `double`.

* A `let`-bound literal stays a literal. Each use adapts on its own.
* Between operands of different carriers a literal takes the carrier
  those operands promote to.
* A finite literal that would become infinite in its carrier, or a nonzero
  one that would become zero, is refused at compile time.
* An integer literal adapts to a floating carrier by the conversion of
  that pair, rounded to nearest (`16777217` at `float` is `16777216`),
  as a decimal literal is rounded.
* Where the operands and the parameter disagree, the operands decide: a
  literal takes the carrier the other operands promote to when the
  generic has a method there, and otherwise the parameter type that all
  matching methods agree on.
* A call whose operands are all literals is itself a literal term, taken
  at its consumer's carrier, when for each carrier its literals fit the
  method there returns that carrier (`(n/neg-inf-val 0.0)`, `(n/sqrt
  2.0)`). A conversion is never a literal term: `(n/to-float 0.0)` is a
  `float`. A host call of literals (`(Math/sqrt 2.0)`) is a value of its
  JVM type.
* A carry seeded by a literal takes the least carrier that all its
  updates and uses fit. The result does not depend on the order in which
  they are read.
* A value is not a literal because it is constant. A `Double` Var, a
  `:- Double` parameter and a host value passed into a kernel keep their
  carrier; converting them is an explicit operation (`oftype`, `to-float`).
* A map's element type is the carrier of its body after adaptation. A
  declared result type is checked against it. A store does not convert.

One pass decides literals: the importer of the checked route. The
selection and return checks that follow it are the type check of the
adapted program. A type checker that runs before it must not reject a
program because of the JVM class of a number literal, and must not accept
anything on that ground that the importer does not verify.

The rule is by use, not by method. The inherited walker narrows by method
and by macro and differs where a literal meets a value that is really
`double`, in a method over arrays of two carriers, and over integer
arrays. The checked route declines those programs by name until the
walker follows the rule or is retired. See the
[C1 brief](package_C1_array_programs.md) for the probed cases.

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
next call of an already compiled caller. Two gaps remain against the
paragraphs above. A new, more specific method is not seen by an already
compiled caller, because the selected implementation is fixed when the
caller is compiled. Unbinding a root does not notify, so the caller keeps
the old root until it is invalidated explicitly.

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
operation and operations before it may read the previous contents. No
rewrite moves the write above such a read. The entry checks that no input
read later, no returned value and no other destination is the same array.

All array operands of one operation have the same extent. A compiled
entry checks this before any work and fails with the sizes. It never
reads or writes by the length of one operand alone: off the JVM heap no
bounds check stands behind it.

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
