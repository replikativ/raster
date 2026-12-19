# JVM Float32 acceptance and review

Keep the typed JVM emitter while reviewing it in slices. It gives Raster
control over physical operands, local slots, array operations and method
descriptors. Replacing that control with ordinary host arithmetic risks
moving a rounding point. Simply preserving the final Float return class
is insufficient.

## First observations

The [isolated tests](../../modules/raster-core/test/raster/compiler/backend/jvm/float_test.clj)
compare ordinary invocation with re-emission of the walked method. In
binary32, 4097 × 4097 rounds down to 16785408 before subtracting 16785408.
The expected result is positive zero. A fused multiply-add or a Double
intermediate would give one. The ordered sum of 16777216, 1 and −16777216
similarly exposes accidental accumulator widening.

These cases passed on JDK 25. The synthetic class contains FADD and FMUL,
and FALOAD for the tested loops, with no F2D, DADD or DMUL in these
homogeneous cases. The mixed Float + Double test widens as intended.
Opcode presence in an emitted class does not prove the executed instruction
sequence in optimized machine code.

The [probe](float_probe.clj) reports dynamic call descriptors and current
thread allocated bytes per reflected invocation, including wrapper overhead.
Run from the root with each JDK's bin directory first on PATH.

```sh
bin/check-ports
bin/core-with-checker ../../design/v0.3/float_probe.clj
# On the local Valhalla JDK 28 build
JAVA_TOOL_OPTIONS=--enable-preview bin/core-with-checker ../../design/v0.3/float_probe.clj
```

At the original baseline, scalar affine calls used (FF)F. Both loop examples used
(FF)Ljava/lang/Object; for arithmetic calls. The emitter propagates
`:preserve-source-call-results?` through loop bodies. Its dot handler
deliberately suppresses primitive return descriptors in that context.
Input operands are still floats. Eliminating the object boundary needs
evidence about all uses, source object semantics and redefinition.

On this machine, warmed dot calls at 64 and 4096 elements allocated about
168 bytes on JDK 25 and 160 on Valhalla. On Valhalla a 64-element sum
initially allocated 1176 bytes per invocation, dropping to 120 after the
4096-element pass and a return to 64. The dot product also showed warmup
sensitivity between processes. Allocation is consistent with elimination
of temporary boxes in the hot cases. These diagnostics establish neither
a compiler tier nor a speed comparison. No value classes were involved.

## Independent Java reference and comparison lowering

Run `design/v0.3/check-float` from the root with JDK 25. It compiles
[the Java reference](FloatOracle.java) in a temporary directory. The
[harness](float_oracle.clj) compares both ordinary dispatch and explicit
re-emission against Java. Float.floatToIntBits preserves signed zero and
canonicalizes NaNs. Each scalar operation (affine, division, ordered choice)
covers 144 pairs of special inputs and 10,000 seeded random bit patterns.
Also check 96 ordered dot products and eight in-place SGD updates at each
of six lengths including empty arrays and 513 elements. The SGD check
compares every weight and the identity of the returned array.

The inherited JVM emitter recognized branches by operator spelling and
guessed comparison types from a few source patterns for value expressions.
A lexical comparator could be ignored. Longs that differ by one above
2⁵³ could collapse to the same Double. Numeric equality was also used to
implement general inequality, including the invalid comparison of nil with
a string. The [regressions](../../modules/raster-core/test/raster/compiler/backend/jvm/comparison_test.clj)
cover both contexts. The first 12 assertions produced seven failures and
two errors before the change.

One branch emitter now consumes both actual JVM carriers in source order.
The existing source-arithmetic owner selects the primitive representation
or the generic reference case. A direct core comparison can branch without
materializing a boolean. Lexical, renamed and generic methods keep ordinary
call semantics. Use Clojure's general equivalence for not= and its numeric
operations for reference comparisons. A Float array loop comparing a Long
counter with an int length now widens the length to Long and uses LCMP.
The original code converted both to Double. Recheck backend-specific
rewrites separately before extending this result beyond the JVM.

The timing diagnostic calls both targets with the same exact MethodHandle
signature. It alternates order for seven samples after warmup and reports
the median per element and per-call allocation. On this shared JDK 25
host, 65,536-element dot products measured 1.37 ns/element for Raster
and 0.91 for Java before the comparison change. Two subsequent runs gave
0.95 and 1.10 for Raster against 0.95 and 1.00 for Java. The final short
64-element pass still trailed Java. Both hot calls measured zero allocated
bytes in these batches. This excludes reflection, dispatch at the public
boundary, compilation and cold allocation. These are observations under
load, insufficient for G2 or attribution to a particular JIT optimization.

## Review order

1. Trace checked operand and result evidence into instructions for scalars,
   loop joins, conditional branches and mixed-width operations. Compare
   against independent rounding oracles including division, subnormals,
   NaN, signed zero and overflow. Preserve explicit contraction policy.
2. Measure call-site return choices, escapes, indexing, allocations and
   throughput in cold, warmed and redefined methods. Check that large
   helpers and outlining preserve conversions, traps and derivative inputs.
3. Compare real Float32 dense layers and training gradients with Float64
   scientific recurrences, including the Foerster panel workload. Check
   the same numerical policy across lazy execution, AOT and CUDA.
4. Split representation, instruction selection and class emission along
   validated boundaries. Retire superseded decisions as each consumer
   moves. Keep TypedClojure as the type authority.

The extracted core currently has 28,864 Clojure source lines against the
28,000 B1 budget. The JVM emitter alone accounts for 6,708. The inventory
and tests pass, while the size and full numerical and performance gates
remain open. Moving code between files inside core cannot close the gap.

## Validation scope after comparison consolidation

On stock JDK 25, the isolated port check passed 206 tests with 2,244
assertions. The 27 inherited JVM test namespaces and pipeline quality
suite passed 266 tests with 6,286 assertions. The Lorenz trajectory
matched at 59 attempts in both tiers and the four-partial Lotka–Volterra
check agreed with central differences. The [Phase A](phase-a.md) setup
includes both the OpenBLAS path and the loader path for its Fortran runtime.

Two warnings prompted the follow-ups below. The original wide-call fixtures
report unresolved dispatch after cleanup. The AOT training fixture reports
Object-typed helper parameters, including extents and cotangents. Check
the actual descriptors, fallback path and allocations under realistic
model sizes before changing the call ABI. This acceptance run establishes
neither GPU equivalence nor production MLP and LeNet throughput.

The Java differential suite also passed on the local Valhalla JDK 28
preview build. In one run the 65,536-element dot measured 0.944 ns/element
for Raster versus 0.948 for Java. The last 64-element sample was 0.649
versus 0.631 respectively. This uses primitive float arrays throughout.
It does not measure value classes or establish an advantage for Valhalla.

## Outlined training and live method replacement

The original three-way experiment is preserved at `fb04a16a`.
Run `raster_probe "$ref" design/v0.3/training-calls.clj` with the
[Phase A environment](phase-a.md) in a fresh process. The experiment
temporarily rebinds compiler functions. Neither trial is a production pass.
The inherited Float64 training step differentiates a dense network and
updates four parameter arrays. Each build passes the small nonzero-rate
finite-difference check. Timing uses a zero rate for repeatability, 16
inputs, equal hidden and output widths and one training example per call.
The probe checks loss agreement and measures calling-thread allocations.
Two warm samples per variant on JDK 25 give an indication of scale only.

| Width | Trial | ns per step | bytes per step |
|---|---|---:|---:|
| 4 | Original | 2,685–3,082 | 8,208–8,232 |
| 4 | Primitive helper captures for explicit conversions | 2,651–2,745 | 8,208 |
| 4 | Primitive calls under stores | 2,046–2,093 | 4,032 |
| 160 | Original | 342,428–384,069 | 1,669,656 |
| 160 | Primitive helper captures for explicit conversions | 337,300–343,317 | 1,669,512 |
| 160 | Primitive calls under stores | 150,612–151,199 | 302,664 |

The helper trial removes 11 of 14 static valueOf sites in compute.
Many execute once per step and small Long values are cached. Leave the
helper ABI alone for now. The store trial removes 16 of 18 static
Number.doubleValue sites. JFR samples show Double.valueOf inside the
generated typed multiplication receiver. At width 160 the saving is
within 48 bytes of two 24-byte boxes per updated parameter (28,480).
The experiment includes all matching stores. It cannot attribute every
allocation to a particular loop or establish a general throughput gain.

### Original admission criteria

The [live caller test](../../modules/raster-core/test/raster/compiler/backend/jvm/float_test.clj)
keeps the same emitted methods across a Float leaf redefinition. Both
the scalar caller and direct array store observe the new definition.
A temporary implementation of the typed interface can return a boxed
Double. The store uses Number.floatValue and writes 7.0f. Running the
same test under the store trial throws ClassCastException because the
primitive linker's MethodHandle.asType cannot narrow Double to float.
This adversary changes the implementation Var directly. Ordinary same-signature
deftm replacement works. The existing scalar primitive ABI already has
the stricter fallback, so those two call contracts must remain distinct.

Give the JVM emitter responsibility for a single immediate consumer's
conversion. Start with resolved floating stores and exact primitive
argument slots. Consume that demand once, leaving lexical initializers,
Object operands and nested expressions in their own contexts. The runtime
linker must preserve the original invk followed by Number conversion on
every unproven root, including after relinking. Only an emitter-owned
equivalent entry with matching carriers and no skipped input guards can
replace that pair. A return annotation or a method named compute_prim
is insufficient. Test nil, custom Number conversions, receiver changes
during operands, invalid roots and repair, and aliased Object results before
switching callers. No additional type inference belongs in this path.

## Lifted immediate floating conversions

The current [probe](training-calls.clj) compares the production path with
the same emitter given no immediate consumer evidence. Run it in its own JVM.
The special case for inferred helper presence and the unsafe store override
have both been removed from the probe.

The JVM emitter owns the conversion at an ordinary Float32 or Float64
array store or a resolved JVM argument. That carrier is an explicit input
to one emission. Only a direct global typed call on the preserved Object
path can absorb it. Child expressions start afresh. A let initializer,
conditional branch, Object argument or lexical receiver gains no permission
from its enclosing context. Source inference and the primitive entry contract
are unchanged. The retained invocation describes the original Object result.

Previously the instruction returned Object and the consumer emitted a
Number checkcast and floatValue or doubleValue. The new invokeNumber
instruction returns the consumer's primitive. Its bootstrap composes
the same two operations using MethodHandles.filterReturnValue. The inner
MutableCallSite has the original Object descriptor and remains registered
with the Var watch. The ConstantCallSite holds the composition via
dynamicInvoker, so replacing the root still changes the selected target.
The conversion handle adapts its input from Object to Number, preserving
virtual dispatch, nil traps and conversion side effects. No new class
registry, primitive method equivalence proof or source-level rewrite is
needed. Box removal depends on JVM optimization.

The port covers immediate inputs only. Explicit casts, control flow,
same-frame loop spills, cross-helper propagation and non-floating conversions
retain their existing lowering. The existing primitive ABI's stricter
replacement behavior remains a separate question. The isolated tests check
the emitted descriptor, same-signature redefinition, a Double result at a
Float store, virtual Number conversion, signed zero, invalid roots, failure
before writing and recovery. The Java differential suite still checks
Float32 arithmetic and SGD.

Two JDK 25 comparison runs (four warm samples per configuration) gave
the following results. Other JVM tests ran concurrently, so compare
within these runs only. The byte counts were more stable than timing.

| Width | Control ns/step | Current ns/step | Control B/step | Current B/step |
|---|---:|---:|---:|---:|
| 4 | 3,823–5,354 | 2,541–3,653 | 8,208–8,232 | 4,032 |
| 160 | 495,795–634,281 | 275,100–299,397 | 1,669,632 | 302,664 |

Explicit doubleValue calls in compute fell from 18 to 2. The control and
current build agreed on loss and passed the nonzero-rate update check.
The isolated port run passed 207 tests with 2,268 assertions. The inherited
JVM, pipeline quality and runtime callsite suites passed 278 tests with
6,332 assertions. These are CPU results for the training fixture above.

## Dispatch diagnostics, recurrence inputs and outlining

The nine late-cleanup warnings from the wide-arity JVM tests all involved
ordinary host calls. The tests deliberately vary the function position,
argument effects, Var root and arity. Replacing these calls with direct
methods would invalidate the tests. CPU diagnostics and REPL inspection
now share the core frontend's scan of walked calls. It reads generic Var
metadata by fully qualified name, skips quoted data, follows completion
operands and counts exact .invk forms. It can see user-defined generics
outside Raster. This is a snapshot of loaded declarations. It cannot
establish dispatch for arbitrary runtime IFn values or historical roots.
The GPU check still rejects the same conservative set of candidate forms.
Its namespace heuristic remains a separate limitation of device admission.

For direct recurrence operands, the existing JVM slot join now supplies
the immediate input carrier. Back-edge conversions still occur in argument
order before assigning any new locals. A reference slot supplies no
conversion. The dot probe now emits two (FF)F calls. The JDK 25 Java
differential tests passed. Warmed dot calls through the exact method handle
again measured zero allocated bytes at lengths 64, 4096 and 65536. The old
path already reached zero in warm runs. No throughput gain is claimed.

### Maintenance of the inherited splitter

Run `raster_probe "$ref" design/v0.3/outline-probe.clj` in the Phase A
environment. A forced cut across a Double binding produced one helper
but dropped metadata from an unchanged array read. The maintenance fix
uses the core reconstruction utilities for original nodes and treats
quoted data as opaque. The occurrence survives with its metadata. The
root splitter still owns its original cut policy. No new frame semantics
were introduced there.

The same cut across a float or Object binding inside a loop produces
zero helpers. A float may be an input, but the inherited live-out frames
only transport doubles, longs and ints in this mode. The separate
straight-line path also supports references. A future port should plan
per-cut physical inputs and outputs, verify lexical scope and use only
required frame types. Include float[] and test rounding across a real
helper boundary. A logical Float annotation alone cannot justify a slot.

### Cost observed while compiling huge helpers

Stack samples during both DCE and SOAC source analysis reached Beichte
and tools.analyzer.jvm/build-ns-map. The [effect probe](effect-cost.clj)
counts calls to the original builder in a separate process. With 239
namespaces, 100 distinct arithmetic expressions produced 500 snapshots
(192 ms of 488 ms). The same expressions repeated immediately produced
zero snapshots and took 9 ms. This measures one synthetic effect-query
batch, not a fraction of total compile time. Check snapshot lifetimes
around macro expansion, Var changes and namespace loading before sharing
any analyzer environment. Keep Beichte as the effect authority.

## Beichte analyzer refresh experiment

The original baseline pinned Beichte 0.2.7. Compare it in separate
JVMs with the 0.2.12 release and the local Beichte change at `a66bda7`.
Use the Phase A environment and a checkout of that change in ../beichte.

```sh
baseline='{:paths ["src" "modules/raster-core/src" "test" "bench" "examples"] :deps {org.replikativ/beichte {:mvn/version "0.2.7"}}}'
raster_probe "$baseline" design/v0.3/effect-cost.clj --pipeline
raster_probe "$candidate" design/v0.3/effect-cost.clj --pipeline
local_beichte='{:paths ["src" "modules/raster-core/src" "test" "bench" "examples"] :deps {org.replikativ/beichte {:local/root "../beichte"}}}'
raster_probe "$local_beichte" design/v0.3/effect-cost.clj --pipeline
```

The probe prints the loaded implementation and namespace count. Loading
the pipeline matters because each full snapshot traverses the entire
loaded environment. On JDK 25 with 331 namespaces, each arithmetic form
triggered an initial build, three inline refreshes and one final refresh.
Beichte uses tools.analyzer.jvm's own map and refresh callback. During a
single AST construction it checks namespace identity, membership and
persistent mapping and alias identities at the original refresh points.
It restores the initial map on a match and delegates on a mismatch. An
existing outer analyzer environment keeps control. Neither ASTs nor effect
classifications acquire a new cache lifetime.

| Implementation | Builds per 100 fresh forms | Allocated bytes per form | Time per 100 forms |
|---|---:|---:|---:|
| 0.2.7 | 500 | 2,674,208–2,674,530 | 480–495 ms |
| 0.2.12 | 500 | 2,688,230–2,688,545 | 342–415 ms |
| Local | 100 | 1,154,333–1,154,335 | 146–199 ms |

Each row excludes the first warmup batch and covers three different sets
of 100 arithmetic expressions. Every descriptor was pure and repeated
queries matched the first results with zero builds. Times are indicative
because other work ran on this machine. Allocation is measured on the
calling thread. These measurements isolate effect queries. They do not
measure whole-program compilation, runtime throughput or cold startup.

An independent short-form check with 60 loaded namespaces saw smaller
allocation savings and overlapping timings. Namespace validation still
scans loaded namespaces at every refresh. Re-evaluate the contract if
tools.analyzer.jvm changes its namespace representation or refresh policy.
No cross-query reuse or atomicity across concurrent namespace edits is
assumed.

Validation with the local Beichte source passed 70 Raster tests with
332 assertions across effects, DCE, CSE, local constructors, normal
returns and huge helper outlining. The native cases used Clang 22 via
`RASTER_CC`. The Beichte suite passed 30 tests with 287 assertions.

### Release integration

Beichte 0.2.13 (squash dde68f3) is now the Raster 0.3 dependency. The
published analyzer source matched the reviewed version byte for byte.
The earlier Phase A references to the 0.2.7 pin describe historical runs.
Use the explicit baseline override above to reproduce those results.

The release also includes Beichte changes since 0.2.7. An unregistered
global Var read contributes :io. The cache tests keep the original global
mutation and check both its level and rejection by dead code elimination.
An independent inline atom update still requires :mutation. A fresh JVM
running raster.inspection retained both the original DP5 factory class and
its namespace mapping after inspection and AOT compilation, then ran the
lazy solver. The effect cache and scalar pass tests passed 73 tests with
346 assertions including the native cases.

## Float32 frame transport in the standalone JVM module

The [outliner](../../modules/raster-core/src/raster/compiler/core/outline.clj)
now lives in raster-core under the JVM port. The original closure pass
still chooses when to request a split. The former root implementation
has been removed. Parameters and call operands use the same ordered set
of frame kinds for each helper. The caller allocates one array per used
kind, sized to the maximum number of simultaneous outputs of that kind.
A chunk without live outputs needs no frame parameters.

A float live-out can cross a cut when the binding has a float tag and the
producer is a Float literal, an explicit qualified core float conversion
or a qualified core array load with matching float-array evidence.
The operation descriptor owns conversion tags and the dtype table owns
the primitive frame tags and constructors. A logical Float result alone
does not justify writing a float slot. Generic calls, nullable branches
and conflicting annotations decline this optimization. A refusal leaves
the original block intact. This change does not prove the inherited
Double and integral carrier selection rules or provide a general proof
for arbitrary scalar expressions.

The [core tests](../../modules/raster-core/test/raster/compiler/core/outline_test.clj)
exercise mixed frame layouts, lexical capture of a local named count,
zero-output chunks, refused producers, and actual generated methods.
Raw Float bits survive an array round trip, including negative zero,
a subnormal and a NaN payload. An ordered sum reuses one slot through
two cuts and multiple iterations. The production-budget regression in
[the closure suite](../../test/raster/compiler/huge_helper_outline_test.clj)
produced five helpers for 512 explicit Float32 additions. Starting at
16777216, every increment rounded back to the original value.

The isolated module passed 214 tests with 2,305 assertions. The inherited
outlining, hoisted, loop-carrier and pipeline-quality suites passed 51
tests with 515 assertions. The production-budget regression passed separately.
No claim about C2 compilation or speed follows from the method count.
The standalone source size is now 29,133 .clj lines, above the 28,000
line B1 budget. That acceptance gate remains open.

## Physical evidence for primitive live-outs

The [JVM carrier module](../../modules/raster-core/src/raster/compiler/backend/jvm/carrier.clj)
owns the physical result of a numeric literal, typed array load and validated
bytecode input completion. The outliner uses the same decisions as emission
and the existing source arithmetic plan for ordered primitive folds. Typed
Clojure remains responsible for source types. A physical result describes
what is on the operand stack if evaluation returns normally. It gives no
permission to delete, duplicate or move evaluation.

The outliner follows earlier bindings, including aliases and the result of
a sequential body. A new binding replaces the prior fact. A reference frame
ends primitive evidence. The next helper takes its parameter type from the
preceding frame even when a use carries a conflicting hint. All four scalar
widths require agreement between the declared binding and the producer.
An Int uses lossless Long storage and a checked conversion on read.

This is a conservative subset of JVM lowering. An unresolved call, an
unproven branch join or an opaque recurrence can still prevent the entire
block from splitting. Existing outer captures and loop parameter decisions
remain separate responsibilities. Extending coverage requires the selected
lowering's actual result and parameter contracts. Speculative overload
predictions and source stamps alone are insufficient.

Run the [controlled probe](outline-bench.clj) in a fresh JDK 25 JVM from
the repository root. It changes a Var during compilation of the control.
The three numbers per row are nanoseconds per call, allocated bytes per
call on the current thread and a checksum. Each call visits eight elements.
Both paths also check empty input, ordinary values and Float32 rounding at
2^24 against an independent per-addition reference.

```sh
clojure -J-Xbatch -J-Xss8m -J--add-modules=jdk.incubator.vector -M design/v0.3/outline-bench.clj
```

Two local runs with blocking compilation gave overlapping times around
3.7–4.1 µs for 512 additions. In the second run HotSpot's compilation log
showed C2 compiling the 4,675-byte unsplit helper. At 1,536 additions the
15,939-byte unsplit helper had no compilation entry. C2 compiled the
637-byte driver and all fifteen 708–709-byte chunks. Across both runs the
unsplit call took 73–123 µs and the split call 11.6–12.0 µs. The split call
allocated 56 bytes, compared with 32–42 bytes for the control. Reproduce the
compilation log with `-J-XX:+UnlockDiagnosticVMOptions -J-XX:+LogCompilation`.
These are synthetic ordered chains on a shared machine. The smaller case
argues for matching the size estimate to measured bytecode before changing
budgets. The experiment gives no general AD throughput estimate.

The independent Java Float32 oracle passed 10,144 inputs per operation
(affine, division and choice), the dot descriptor checks and SGD. The
standalone suite passed 218 tests with 2,342 assertions. Core source grew
by 46 lines to 29,179, still above the B1 target.
The inherited huge-helper, hoisted, loop-carrier and pipeline quality suites
passed 52 tests with 520 assertions. The training fixture still warns about
Object parameters for dimensions and cotangents. With matching losses at
width 160, the existing immediate-consumer optimization allocated 302,640
versus 1,669,632 bytes per call in the control. This compares call conversion
policies independently of the outlining experiment.

## Helper captures and the dense backward pass

I repeated the capture experiment after lifting the shared JVM producer
analysis. The control and trial both kept immediate floating conversions
enabled. In the trial only, closure extraction asked the producer analysis
for an exact matching primitive for inline locals and their lexical aliases.
Calls and extracted reductions retained their existing result descriptors.

* Nine normalized extents and one other dimension had explicit Long
  conversions. The seed cotangent had an explicit Double conversion.
  These accounted for eleven of the 21 Object parameters across 13 helpers.
* The ten remaining parameters came from live invocation results, aliases
  of those results and reduction exits. An Object parameter on a static
  sibling call does not establish dynamic dispatch at that call.
* Static valueOf instructions in compute fell from 14 to 3. At width 160,
  calling-thread allocation fell from 302,640 to 302,472 bytes per step.
  Timing ranges overlapped. Both variants passed the finite-difference SGD
  check and produced identical losses. The capture trial stays out of the
  compiler. It also requires addressing reference observations and changes
  in arithmetic dispatch inside extracted helpers.

The trial exposed a separate correctness problem. In a helper containing
`(if x 1 (if x 2 3))`, zero returned 1 as an Object and 3 as an Int, Long,
Float or Double. The JVM emitter had implemented numeric truth by comparison
with zero. Clojure considers every number truthy. The shared predicate
emitter for `if` and `not` evaluates the operand, consumes numeric values
at their original width, branches on boolean values and checks references
for nil or Boolean.FALSE. The trial and control both returned 1 on recheck.
The [regressions](../../modules/raster-core/test/raster/compiler/backend/jvm/comparison_test.clj)
also cover negative zero, NaN, false, nil and throwing predicates.

### Reproducing allocation attribution

Run [training-calls.clj](training-calls.clj) with the Phase A BLAS setup,
JDK 25 and the test classpath. Set the system property only for the profile
run. The normal experiment still compares immediate conversion policies.

```sh
mkdir -p target
clojure -Sdeps '{:paths ["src" "modules/raster-core/src" "test" "bench" "examples"]}' \
  "-J-Draster.openblas.path=$blas" -J-Xss8m -J--add-modules=jdk.incubator.vector -J--enable-native-access=ALL-UNNAMED \
  -J-XX:+UnlockDiagnosticVMOptions -J-XX:+DebugNonSafepoints \
  -J-Draster.probe.jfr=target/training.jfr -M design/v0.3/training-calls.clj
jfr print --events jdk.ObjectAllocationSample --stack-depth 15 target/training.jfr
```

With production capture policy, 3,474 of 5,218 main-thread samples were
Double allocations under the dense input-gradient reduction, 1,739 were
double arrays and five were Long allocations. These are sample counts.
Use the thread counter for bytes per step. The recording includes warmup
iterations and data setup. The first event can carry a large prior weight.

The statics class contains a typed three-array sibling for
`dense-backward-dx-into!`, yet compute calls the current source Var's
Object-returning implementation under a receiver guard. The sampled stack
passes through that Clojure implementation and the typed addition receiver.
Compare the two implementations under matched inputs before considering
a change. A guarded alternative must preserve receiver selection before
operands, source Var replacement, original exceptions, output buffer
identity and alias behavior. Account separately for gradient array storage.

## Dense input-gradient sibling experiment

In a fresh process use the preceding training command with
`-Draster.probe.jfr` omitted and `--dense-sibling` after the script path.
The [experiment](training-calls.clj) captures the actual static method
generated alongside compute. It compares that method with the original
callable, then temporarily rebinds the source Var in an already compiled
training step. Reflection and the argument array are included in the
sibling measurements. No production call site selects the sibling here.

### Loop control belongs to the compiler

The generated map loop used an unqualified less-than symbol. In raster.nn
it resolved to raster.numeric/<, introducing a generic two-argument call
and boxing both counters on every test. Rebinding that Var to return false
left the three output columns at zero. The original callable returned
[14 19 24]. The compiler had introduced an observable dependency.

The explicit int-counted expansions for map!, its offset variant, map2!,
butterfly!, reduce and the JVM dotimes path now name the core operations
for loop control and address arithmetic. Supplied operands retain their
lexical context. Tests use shadowing functions for int, < and +, including
a body that deliberately invokes the local +. This covers the counted
expansions under test. Other inherited macro builders still need review.

### Results and dispatch policy

Across two exploratory runs after the fix the sibling allocated 224 bytes
per call on all three fixtures. Live allocation was 6,528 bytes for 16×16,
618,240 for 160×160 and 33,792 for 10×128. The 10×128 sibling took 2–3.4 µs
after the change and 59–92 µs before. Measurements on this shared machine
are indicative. Training width 160 uses a 160×16 input-gradient operation,
so the square kernel's savings do not transfer directly. One paired run
reduced allocation from 302,664 to 241,064 bytes per step with overlapping
elapsed times. At width 4, allocation dropped from 4,032 to 2,336 bytes.
Both routes passed the finite-difference parameter update checks. The
probe also compares output identity, raw bits of all buffers, empty
dimensions, aliasing, cancellation and partial writes on a short matrix.

Keep the production source-call path for now. Its receiver-class check
allows invoking the selected instance. It cannot establish that a sibling
compiled from a walked body is equivalent to this instance. In particular
the compiler discovers sibling methods from metadata, while the current
receiver and its dependencies can change.

A first admissible route would use a producer-owned entry for the exact
source definition and compiled body, with a checked parameter and result
contract. Start with proven array inputs and a returned destination alias.
Require that internal calls remain live or carry equivalent invalidation
and evaluation-order guarantees. Select the original receiver before
operands, preserve invalid receiver traps, evaluate operands once, then
call the sibling only with matching evidence. Fall back to the already
selected receiver on any miss. Never retry a kernel after it starts
writing. Exercise replacement during operand evaluation and changes to
nested definitions before enabling that route.

### Guard experiment

Run the [training probe](training-calls.clj) with `--guarded-sibling` in a
fresh process from the repository root. The [experiment](guarded-sibling.clj)
temporarily replaces private emission functions in that process only.
It tests methods with primitive array inputs and an in-place destination
descriptor. It uses the selected definition, its original Clojure body,
the actual pre-qualification forms and the exact selected receiver.
A guard miss calls that same receiver with the completed argument slots.
There is no recovery after the kernel begins writing.

Three dense backward methods qualified. At width 160 the two experimental
routes allocated about 241 kB versus 303 kB per step. Losses and finite
difference checks agreed. Timings on the shared machine varied substantially.
The ordered variant captures each nested typed receiver before operands
and uses its Object-returning interface. The other variant retains the
existing invokedynamic lowering. Replacing the nested addition receiver
with an invalid Object produces a ClassCastException in source and a
call-site relink ExceptionInfo in the invokedynamic variant. Matching the
outer receiver alone is insufficient.

This is a research fixture. The buffer registration does not prove
actual alias behavior. Checked source identity does not prove equivalence
of macroexpansion, conversions, intermediate operands or nested dispatch.
No automatic sibling substitution is enabled.

A valid receiver replacement also changes numeric results. The probe's
multiplication implementation replaces the addition implementation while
evaluating the right operand of the first addition. Source and ordered
execution return [6 7]. The invokedynamic sibling returns [7 7] because
it selects the new addition target after evaluating the multiplication.
The next call after restoration returns [6 8] on all three paths.

### Receiver order in the production JVM emitter

A typed call evaluates its receiver once. A failing interface cast precedes
all argument effects. Null passes the cast, evaluates arguments in order,
and fails at invocation. A replacement during evaluation is visible to the
next receiver read, including a nested call, and cannot retarget the call
already in progress. There is no retry after an operand or callee throws.

The invocation planner consumes the resolved interface method and the
emitter's existing result contract. Object results use the actual invk
descriptor. Stores, loop slots and argument conversions use the same
Number conversion as any other Object producer. Legacy primitive return
contracts use an unbound interface handle with the JVM return adapter,
passing the selected receiver explicitly. This retains the distinction
between JVM unboxing and calling Number.floatValue on an arbitrary Number.

A global receiver is read by `invokedynamic "root" ()Object`, not by
`Var.getRawRoot`. Its `MutableCallSite` returns the implementation Var's
root as a constant and is relinked from the shared root watch with
`setTarget` and `syncAll`, so C2 drops the volatile load and the receiver
check while redefinition stays live (`raster.runtime.callsites/root-bootstrap`).
Unbinding a root does not notify the watch; a site linked earlier keeps its
root until `callsites/invalidate!`. Previously generated callers can still use
the compute_prim bootstrap.

The guarded sibling probe now compares the production source call with
one experimental guarded substitution. Both use production nested dispatch.
Use commit 50dc09c5 to reproduce the earlier three-way comparison and
the historical consumer toggle. The default training probe now measures
only the production path. No sibling promotion follows from these tests.

### Keeping receiver order without the training allocation regression

On JDK 25 the ordered direct interface call followed by an explicit unbox
passed the correctness tests but allocated 1,671,024 bytes per training
step at width 160. The previous late-bound route used 302,640. This ruled
out removing immediate consumer evidence on the strength of dot alone.

The current emitter carries the immediate input carrier one edge. For a
direct Object-returning global typed call consumed as float or double, it
loads a constant unbound interface handle composed with Number.floatValue or
Number.doubleValue via filterReturnValue. The receiver remains the first
runtime argument. No Var or receiver is captured in the constant, there
is no mutable call site, and an intervening let or conditional keeps the
original result contract. The observed method still returns Object.

The two production measurements were 304,104 and 304,080 bytes per step.
The isolated sibling experiment used 242,160 in both runs. Loss was
5.075173815233827 throughout. Both paths matched source in the nested
replacement, invalid receiver and restoration cases. Timings depend on
the shared host. The allocation measurements cover the calling thread.

### Recheck after consolidating static calls

At d8429236 the JVM backend suite plus pipeline quality, parallel and
legacy call-site checks passed 331 tests and 6,527 assertions on JDK 25.
The standalone module passed 222 tests and 2,463 assertions. Nine focused
reverse AD namespaces passed 74 tests and 966 assertions. Phase A check
passed Lorenz (59 attempts in all three implementations), Lotka–Volterra
finite differences and the MLP and LeNet loss and parameter checks.
The setup and helper warnings listed in the B1 brief remain.

The production training probe at width 160 used 303,984–304,008 bytes per
step. The experimental guard used 242,280. Timings overlapped across runs
and the guard did not consistently win. Both retained the same loss and
receiver behavior. No automatic promotion is justified by these results.

Run the Java oracle with the target JDK first on PATH and JAVA_HOME
set to the same installation. Both stock JDK 25 and the local Valhalla
JDK 28 build with preview passed 30,432 scalar comparisons per JVM, dot
and SGD. At 65,536 elements the Java and Raster dot loops respectively
measured 0.913 and 1.385 ns per element on 25, 0.914 and 0.928 on 28.
Both loops allocated zero bytes per call at all measured sizes. These
are shared-host medians. The experiment uses primitive arrays and cannot
attribute the difference to value classes or certify the G2 timing gate.
