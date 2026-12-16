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

The scalar affine calls use (FF)F. Both loop examples use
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

Two warnings deserve independent follow-up. The wide-call fixtures still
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
