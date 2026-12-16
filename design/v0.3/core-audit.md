# A2 • Core extraction audit

Source at `676ac1f2`, ledger at `f225a297`. This is a static audit and a proposed
revision to [B1](package_B1_core.md). Only an isolated classpath run can certify G4.

## Scope

The ledger covers 428 CLJ and two CLJC files. Two additional CLJS files are outside
this inventory. Its 45 core files total 27,850 lines by `wc -l`. Only 33 carry the
CPU probe note. The 40 namespaces in the spec's cumulative load probe include sci.

| Ledger entry | Proposed owner | Evidence and test to keep |
|---|---|---|
| `noise` | archive | Valley example uses it. No other production source calls it. The WASM test mentions it in a comment. |
| `tree` | compiler | `tree.clj:33` imports parameter flattening. `dl/gsdm.clj:1096` consumes its scan. Keep tree shape and scan tests with the compiler. |
| `knn` | sci | `spatial/nndescent.clj:21` and spatial tests use it. |
| `tausworthe` | sci | Both spatial NN-descent and RP-tree use its mutable RNG. Keep deterministic draw order. |
| `types.float16` | core | Scalar conversion and promotion need only core. Add rounding and promotion tests. The probe in `types/number_types.clj:42` looks up `raster.Float16` while the class belongs to `raster.types.float16`. Register from the type definition and check both load orders. |
| `types.int8` | core | Scalar widening needs only core. Split the pipeline-dependent dot test from `types/int8_test.clj`. |
| `support` | core | The 11-line import macro serves AD, DL, ODE and sci facades. Validate the caller's imported namespaces when checking dependencies. |
| `ad.jet` | core | Spec §3 puts Jet here. Its requires are core-only and `sym/fn_algebra.clj:17` needs it. Keep `ad/jet_test.clj`. |
| `compiler.passes.parallel.descriptors` | core | 85 lines depending only on `clojure.set` and core's `ir.par`. Move these recognizers beside `ir.par`. |

These changes give **43 files, 27,902 lines** before splitting and extracting helpers.
The original 38 external pairs shrink to 34 by reassignment alone.
The other unmarked entries can stay in core. They are `types.complex` (see below),
`random`, `types.traits`, `types.number-types` and `par.runtime`. R8 requires splits
in **four** files, JVM bytecode (6,790), inference (2,258), core (2,127) and walker
(1,852). The 28k budget leaves 98 lines of headroom. Measure
the resulting package and account for moved lines separately.

## All 38 original source-to-target pairs

Count each distinct external ledger namespace per core file, including quoted
symbols, strings and comments. Inspect the matched forms. Names below omit
`raster.` and paths begin at `src/raster/`. There are 26 pairs in executable forms
or semantic data and 12 in prose. This counts literal references, so additionally
check generated forms and dynamic lookups in fresh JVMs.

| Kind | From | Targets and disposition | Pairs |
|---|---|---|---:|
| Static | `ad/forward.clj:23,583–709` | Move the 11 Dual overloads of `sci.special` into sci beside the primal definitions. Verify registration before first use. | 1 |
| Static | `types/complex.clj:13–29` | Move the `Clifford` abstract type from `ga/core.clj:38` into core's algebraic hierarchy. Share its class identity. Register Complex as Field at definition instead of probing before definition in `types/algebraic_types.clj:70`. | 1 |
| Static | `tree.clj:33` | Move tree beside `compiler.core.params-flatten`. | 1 |
| Delayed | `compiler/backend/jvm/bytecode.clj:6258,6380` | Move parallel `descriptors` as above. The JIT resolves `par-form?` for a leading let **before** the size threshold, even without parallel forms. | 1 |
| Delayed | `core.clj:60,63,69,276,368,460` | Scalar `simplify`, JVM `par-simd` and scalar `inline` are compiler features. Install transforms from the compiler. Surface unavailable requested transforms and retain plain sequential JIT by default. | 3 |
| Delayed | `core.clj:849–850` | HMap, HVec and destructuring expand via `params/defmodel`. Move this source expansion to compiler with tree flattening and install it explicitly. Keep training in DL. Loading `params.clj:29–37` today also reaches reverse AD, pipeline and optimizers. | 1 |
| Delayed | `par.clj:357–416` and `compiler/core/walker.clj:1053` | `par` calls `ir.contract-stages`, `ir.contraction-facts` and `ir.axis-map`. Walker also calls `ir.contraction-facts`. Extract shared sequential expansion for flattening, decode, stage validation and lift, and epilogue indexing. Keep GPU scheduling out. Even one reduction axis triggers flattening. Never skip a lift or decode. | 4 |
| Delayed | `compiler/core/op_descriptor.clj:53,88,205` | Move automatic buffer inference and its cache to compiler beside scalar `effects/replay-safe-value?`. Core retains explicit descriptor lookup. Preserve conservative replay checks. | 1 |
| Registration | `compiler/core/tc_extensions.clj:48–132` | 56 annotations on `sym.core`, `sym.fn-algebra`, `ga.core`, `ode.core`, `sci.special`, `sci.distributions`, `linalg.blas`, `linalg.lapack`, `ad.jet`, `ad.reverse`, `dl.optim`. Queue them from the owning modules with the checker registration machinery. | 11 |
| Semantic data | `core.clj:457` | The quoted `ad.reverse` function set triggers inlining. Move detection with the AD transform and test shadowing and quoted data. | 1 |
| Semantic data | `compiler/core/op_descriptor.clj:1391–1399` | Five `linalg.blas` spellings feed `typed_soac_frontend.clj:3361`. Register the contraction property with the operations in sci. | 1 |

The remaining 12 pairs occur only in prose and can stay unchanged.

- `core.clj:8,34,138` names `linalg.core` in examples. `ad/forward.clj:712,802` names `ad`. `tree.clj:6` names `compiler.core.params`.
- `compiler/core/op_descriptor.clj:1346–1357` mentions `ad.reverse`, `dl.nn`, `dl.*` and `ad.*`. The last two match ledger names by prefix.
- `compiler/core/{walker:397,dispatch:1365,macroexpand:100,types:239}` mention `nn`, `dl.nn`, `params` and `compiler.core.params-flatten` respectively. JVM `bytecode.clj:3319` also mentions `nn`.

## Extraction checks

- Keep checker startup lazy. `core.clj:320–340` requests binding tags on first JIT.
  `compiler/core/inference.clj:27–66` initializes the checker, then the source namespace,
  then flushes annotations. Test module loading both before and after that flush. The unary
  annotations for `->Jet` and `jet-const` at `tc_extensions.clj:54,112` disagree with their
  binary signatures in `ad/jet.clj`. The constructor already gets a generated annotation
  from `defvalue`. Check the effective signature after initialization before removing duplicates.
- Core-only tests need scalar and leading-let JIT, large parallel helper splitting, a decoded
  contraction, staged scaling, and zero-axis epilogues. Verify output, the selected route and
  loaded namespaces. A test file's imports alone can mislead. For instance,
  `test/raster/par_contract_test.clj` requires only `raster.par` from Raster but expands
  through GPU-assigned code today.
- B2 has five direct sci-to-compiler requires under the original ledger. Moving Jet resolves
  one. Move template registration in `linalg/blas.clj:22,1114` and `linalg/contract.clj:19,46`
  behind a client that depends on both modules. Separate the reverse operations in
  `sym/fn_algebra.clj:16,177,257` and symbolic simplification in `sym/diff.clj:23,254`
  from the sci-only paths. Test sci without compiler and the combined registration separately.
