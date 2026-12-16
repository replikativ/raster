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

The extracted core currently has 28,969 Clojure source lines against the
28,000 B1 budget. The JVM emitter alone accounts for 6,813. The inventory
and tests pass, while the size and full numerical and performance gates
remain open. Moving code between files inside core cannot close the gap.
