(ns raster.dl.array-ops
  "AD-differentiable array primitive operations for graph neural networks.

  Generic indexed-array primitives that can be composed to build any
  graph neural network architecture. Only these primitives need hand-written
  rrules — compositions auto-differentiate through them.

  Core primitives:
    argmax-rows!     - deterministic indexed row reduction into caller-owned storage
    gather-blocks!   - gather indexed contiguous blocks into dense storage
    scatter-blocks!  - scatter dense contiguous blocks to unique destinations
    gather-rows!     - row-oriented compatibility spelling of gather-blocks!
    scatter-add      - scatter values to indexed destinations (adjoint of gather)
    gather           - gather values from indexed sources (adjoint of scatter-add)
    indexed-dot      - batched indexed dot product (multi-head aware)
    scatter-mul-add  - weighted scatter (multi-head aware)
    scale-clamp-exp  - pointwise scale+clamp+exp (attention nonlinearity)
    reduce-axis      - sum-reduce first axis
    segment-div      - divide array by per-segment scalars (normalization)

  Utility ops:
    array-add        - elementwise addition
    array-copy       - array copy utility
    broadcast-add    - h[b*dim+d] + t[d] broadcast

  Domain ops (kept for complex patterns):
    flat-embed-op    - value + space embedding
    dot-rows         - per-row dot product (unembed)
    masked-mse-loss  - MSE on the latent variables (state 0)"
  (:refer-clojure :exclude [aget aset alength aclone])
  (:require [raster.core :refer [deftm ftm broadcast]]
            [raster.arrays :refer [aget aset alength aclone acopy! alloc-like]]
            [raster.math :as m]
            [raster.numeric :as n]
            [raster.par :as par]
            [raster.ad.templates :as tmpl]))

;; ================================================================
;; array-add: out[i] = a[i] + b[i]
;; Exists as a named primitive (rather than using generic +) because:
;; 1. The AD tape needs an explicit op to attach an rrule for skip connections
;; 2. Used by gsdm.clj ResnetBlock and graph attention residual paths
;; 3. Has both a closure rrule and a colocated flat AD template
;; ================================================================

(deftm array-add (All [T] [a :- (Array T) b :- (Array T) n :- Long] :- (Array T)
                      (broadcast [a b] (n/+ a b))))

(deftm array-add-backward
  "Backward for array-add: d_a = dy, d_b = dy (both copies). Expressed as a pure
  `broadcast` copy (the same SOAC the forward uses) so it lowers to a resident
  :map kernel on GPU and stays SIMD-vectorizable on CPU — see residual-add-backward."
  (All [T] [dy :- (Array T) n :- Long] :- (Array T)
       (broadcast [dy] dy)))

;; ================================================================
;; array-copy: utility for gradient copying
;; ================================================================

(deftm array-copy
  [src :- (Array double) n :- Long]
  :- (Array double)
  (let [out (double-array n)]
    (acopy! src 0 out 0 n)
    out))

;; ================================================================
;; broadcast-add: out[b*dim+d] = h[b*dim+d] + t[d]
;; ================================================================

(deftm broadcast-add
  [h :- (Array double) t :- (Array double)
   batch :- Long dim :- Long]
  :- (Array double)
  (let [n (* batch dim)
        out (double-array n)]
    (par/map! out idx n nil
              ;; A nonpositive dimension never enters the original nested loops.
              ;; Retain its zero-filled result even when two negative extents
              ;; multiply to a positive allocation; guard the remainder too.
              (if (> dim 0)
                (+ (aget h idx) (aget t (rem idx dim)))
                0.0))
    out))

(deftm broadcast-add-dh
  "Backward for h: d_h = copy(dy)."
  [dy :- (Array double) n :- Long]
  :- (Array double)
  (let [out (double-array n)]
    (acopy! dy 0 out 0 n)
    out))

(deftm broadcast-add-dt
  "Backward for t: d_t[d] = sum_b(dy[b*dim+d])."
  [dy :- (Array double) batch :- Long dim :- Long]
  :- (Array double)
  (let [out (double-array dim)]
    (par/map!
     out d dim nil
     (par/reduce acc 0.0 b batch
                 (+ acc (aget dy (+ (* b (int dim)) d)))))))

;; ================================================================
;; GENERIC PRIMITIVES
;; ================================================================

(deftm argmax-rows!
  "Write the deterministic argmax of each row in row-major `values[nrows,width]` to
  `indices[nrows]`. Ties choose the smallest column. NaN is ordered above every numeric value,
  so a row containing NaNs returns the first NaN column and exposes numerical corruption rather
  than silently choosing an unrelated finite logit.

  The semantics are one typed segmented product reduction over `(value,index)`. The portable GPU
  schedule assigns one workgroup to each row: lanes fold strided columns and a fixed local-memory
  tree applies the same associative combine. Quantized storage and physical layouts remain operand
  concerns rather than reduction or allocation variants. `width` must be positive."
  [values :- (Array float), indices :- (Array int), nrows :- Long, width :- Long] :- Void
  (par/product-reduce!
   [nil indices]
   [[best-value (float Float/NEGATIVE_INFINITY) :float]
    [best-index (int Integer/MAX_VALUE) :int]]
   [[row nrows]]
   col width
   [candidate (aget values (+ (* row width) col))]
   [candidate (int col)]
   [[left-value right-value] [left-index right-index]]
   [left-nan (int (if (== left-value left-value) 0 1))
    right-nan (int (if (== right-value right-value) 0 1))
    better (int (if (== right-nan 1)
                  (if (== left-nan 1) (if (< right-index left-index) 1 0) 1)
                  (if (== left-nan 1)
                    0
                    (if (> right-value left-value)
                      1
                      (if (== right-value left-value)
                        (if (< right-index left-index) 1 0) 0)))))]
   [(if (== better 1) right-value left-value)
    (if (== better 1) right-index left-index)]
   {:associative? true :commutative? true
    :order {:nan :highest :tie :lowest-index}}))

(defn validate-block-indices!
  "Validate the active prefix of an int block-index buffer before resident execution.

  `indexed-blocks` is the source capacity for gather or destination capacity for scatter.
  `duplicate-policy` is `:allow` for gather or `:unique` for non-reducing scatter. The compiled
  kernels additionally guard every index to preserve device memory safety, but invalid metadata is
  a host contract error and should be rejected here rather than silently ignored by a kernel."
  [indices nblocks indexed-blocks duplicate-policy]
  (when-not (and (integer? nblocks) (not (neg? nblocks))
                 (integer? indexed-blocks) (not (neg? indexed-blocks))
                 (contains? #{:allow :unique} duplicate-policy))
    (throw (ex-info "block-index validation requires nonnegative extents and a duplicate policy"
                    {:reason :block-index-contract
                     :nblocks nblocks :indexed-blocks indexed-blocks
                     :duplicate-policy duplicate-policy})))
  (when (> nblocks (count indices))
    (throw (ex-info "block-index buffer is shorter than its active prefix"
                    {:reason :block-index-count :required nblocks :actual (count indices)})))
  (let [active (mapv #(long (nth indices %)) (range nblocks))]
    (when-not (every? #(and (<= 0 %) (< % indexed-blocks) (<= % Integer/MAX_VALUE)) active)
      (throw (ex-info "block index is outside the indexed block capacity"
                      {:reason :block-index-out-of-bounds
                       :indexed-blocks indexed-blocks :indices active})))
    (when (and (= :unique duplicate-policy)
               (not= (count active) (count (distinct active))))
      (throw (ex-info "non-reducing block scatter requires unique destinations"
                      {:reason :block-index-duplicate-destination :indices active}))))
  indices)

(defn validate-block-transfer!
  "Validate host-visible storage and route metadata for a resident block transfer.

  `direction` is `:gather` (`indexed -> dense`) or `:scatter` (`dense -> indexed`). The active
  buffer extents must fit the supplied primitive arrays and the current 32-bit GPU launch/index
  ABI. Gather permits repeated source blocks; non-reducing scatter requires unique destinations.
  The source and destination must be distinct storage. Returns `indices`."
  [direction src indices out nblocks block-width indexed-blocks]
  (when-not (and (contains? #{:gather :scatter} direction)
                 (integer? nblocks) (not (neg? nblocks))
                 (integer? block-width) (not (neg? block-width))
                 (integer? indexed-blocks) (not (neg? indexed-blocks)))
    (throw (ex-info "block transfer requires a direction and nonnegative integral extents"
                    {:reason :block-transfer-contract :direction direction
                     :nblocks nblocks :block-width block-width
                     :indexed-blocks indexed-blocks})))
  (let [dense-elements (*' nblocks block-width)
        indexed-elements (*' indexed-blocks block-width)]
    (when-not (every? #(<= % Integer/MAX_VALUE)
                      [nblocks block-width indexed-blocks dense-elements indexed-elements])
      (throw (ex-info "block transfer exceeds the current 32-bit GPU index ABI"
                      {:reason :block-transfer-index-width :direction direction
                       :nblocks nblocks :block-width block-width
                       :indexed-blocks indexed-blocks})))
    (when (identical? src out)
      (throw (ex-info "block transfer source and destination must not overlap"
                      {:reason :block-transfer-overlap :direction direction})))
    (let [[required-src required-out]
          (if (= :gather direction)
            [indexed-elements dense-elements]
            [dense-elements indexed-elements])]
      (when (or (< (count src) required-src) (< (count out) required-out))
        (throw (ex-info "block transfer storage is shorter than its declared extent"
                        {:reason :block-transfer-buffer-size :direction direction
                         :required-src required-src :actual-src (count src)
                         :required-out required-out :actual-out (count out)})))))
  (validate-block-indices! indices nblocks indexed-blocks
                           (if (= :scatter direction) :unique :allow)))

(deftm gather-blocks!
  "Copy blocks selected by `indices[nblocks]` from `src[indexed-blocks,block-width]` into
  caller-owned dense `out[nblocks,block-width]`. Source blocks may repeat. Every output element
  has one writer; invalid indices are guarded on device and must be rejected with
  `validate-block-transfer!` before execution. `out` must not overlap `src`."
  (All [T] [src :- (Array T), indices :- (Array int), out :- (Array T),
            nblocks :- Long, block-width :- Long, indexed-blocks :- Long] :- Void
       (par/map-void! i (* nblocks block-width)
                      (let [block (quot i block-width)
                            element (rem i block-width)
                            source-block (aget indices block)]
                        (when (>= source-block 0)
                          (when (< source-block indexed-blocks)
                            (aset out i
                                  (aget src (+ (* source-block block-width) element)))))))))

(deftm scatter-blocks!
  "Copy dense `src[nblocks,block-width]` blocks to indexed locations in
  `out[indexed-blocks,block-width]`. This is a non-reducing permutation/scatter: active destination
  indices must be unique, as certified by `validate-block-transfer!`. Invalid indices are guarded
  on device. `out` must not overlap `src`; unselected destination blocks are unchanged."
  (All [T] [src :- (Array T), indices :- (Array int), out :- (Array T),
            nblocks :- Long, block-width :- Long, indexed-blocks :- Long] :- Void
       (par/map-void! i (* nblocks block-width)
                      (let [source-block (quot i block-width)
                            element (rem i block-width)
                            destination-block (aget indices source-block)]
                        (when (>= destination-block 0)
                          (when (< destination-block indexed-blocks)
                            (aset out (par/unique-index
                                       (+ (* destination-block block-width) element))
                                  (aget src i))))))))

;; Float16 is a physical storage type without a JVM primitive scalar. Its arrays are short[] on
;; the host, so give the bit-preserving layout transforms an explicit storage overload rather than
;; pretending :half is a semantic arithmetic specialization of `All [T]`.
(deftm gather-blocks!
  [src :- (Array short), indices :- (Array int), out :- (Array short),
   nblocks :- Long, block-width :- Long, indexed-blocks :- Long] :- Void
  (par/map-void! i (* nblocks block-width)
                 (let [block (quot i block-width)
                       element (rem i block-width)
                       source-block (aget indices block)]
                   (when (>= source-block 0)
                     (when (< source-block indexed-blocks)
                       (aset out i
                             (aget src (+ (* source-block block-width) element))))))))

(deftm scatter-blocks!
  [src :- (Array short), indices :- (Array int), out :- (Array short),
   nblocks :- Long, block-width :- Long, indexed-blocks :- Long] :- Void
  (par/map-void! i (* nblocks block-width)
                 (let [source-block (quot i block-width)
                       element (rem i block-width)
                       destination-block (aget indices source-block)]
                   (when (>= destination-block 0)
                     (when (< destination-block indexed-blocks)
                       (aset out (par/unique-index
                                  (+ (* destination-block block-width) element))
                             (aget src i)))))))

(deftm gather-rows!
  "Compatibility spelling for dense row gathering. New layout code should use `gather-blocks!`,
  whose explicit source-block capacity also provides a device bounds guard."
  (All [T] [src :- (Array T), indices :- (Array int), out :- (Array T),
            nrows :- Long, width :- Long] :- Void
       (par/map-void! i (* nrows width)
                      (let [row (quot i width)
                            col (rem i width)
                            src-row (aget indices row)]
                        (aset out i (aget src (+ (* src-row width) col)))))))

;; ================================================================
;; slice-strided-2d / scatter-strided-2d
;;
;; Conceptually src is a 2D matrix [rows × row-stride]; we read or write a
;; packed [rows × n-cols] sub-block at column offset col-offset. Used for
;; multi-head attention's head split (slice) and head concat (scatter).
;;
;; Forward:  out[r*n-cols + c]               = src   [r*row-stride + col-offset + c]
;; Forward:  out[r*row-stride + col-offset + c] = packed[r*n-cols + c]
;;
;; Both ops are pure (allocate fresh dst); they're each other's pullbacks
;; (slice ↔ scatter), so the gradient code is just the same op in the dual
;; direction.
;; ================================================================

(deftm slice-strided-2d
  "Read a packed [rows × n-cols] block from src starting at column col-offset
  with row stride row-stride. Returns a freshly allocated array of length
  (rows * n-cols)."
  (All [T] [src :- (Array T)
            rows :- Long row-stride :- Long col-offset :- Long n-cols :- Long]
       :- (Array T)
       (let [out (alloc-like src (* rows n-cols))]
         (dotimes [r rows]
           (let [src-off (+ (* r (int row-stride)) (int col-offset))
                 dst-off (* r (int n-cols))]
             (dotimes [c n-cols]
               (aset out (+ dst-off c)
                     (aget src (+ src-off c))))))
         out)))

(deftm scatter-strided-2d
  "Write a packed [rows × n-cols] block into a freshly allocated
  [rows × row-stride] dst at column offset col-offset, with the rest left as
  zero. Returns a freshly allocated array of length (rows * row-stride)."
  (All [T] [packed :- (Array T)
            rows :- Long row-stride :- Long col-offset :- Long n-cols :- Long]
       :- (Array T)
       (let [out (alloc-like packed (* rows row-stride))]
         (dotimes [r rows]
           (let [src-off (* r (int n-cols))
                 dst-off (+ (* r (int row-stride)) (int col-offset))]
             (dotimes [c n-cols]
               (aset out (+ dst-off c)
                     (aget packed (+ src-off c))))))
         out)))

(deftm pad-strided-2d
  "Embed packed [rows × n-cols] values in a zero-padded [rows × row-stride] result.
  Unlike scatter-strided-2d, this is a pure output-element map: every result coordinate has one
  owner, so padding remains parallel without an indexed-write conflict proof."
  (All [T] [packed :- (Array T)
            rows :- Long row-stride :- Long col-offset :- Long n-cols :- Long]
       :- (Array T)
       (let [out (alloc-like packed (* rows row-stride))]
         (par/map! out i (* rows row-stride) nil
                   (let [r (quot i row-stride)
                         c (rem i row-stride)]
                     (if (< c col-offset)
                       (n/oftype packed 0)
                       (if (< c (+ col-offset n-cols))
                         (aget packed (+ (* r n-cols) (- c col-offset)))
                         (n/oftype packed 0)))))
         out)))

;; ================================================================
;; pack-heads / unpack-heads: multi-head attention layout combinators.
;; Both are parametric (All [T]) and expressed as output-element-parallel
;; permutations. The launch spans seq-len*n-heads*head-dim, so every work item
;; owns exactly one dense output coordinate and the typed SOAC legality proof is
;; simply `out[idx]`. Index math is ordinary clojure.core integer arithmetic;
;; there is no index table, allocation policy, or attention-specific compiler
;; rule. pack-heads and unpack-heads are exact duals (the AD templates below
;; reference each other by name, so the resident rewrite leaves them untouched).
;; ================================================================

(deftm pack-heads-strided
  "Pack a `[seq-len,n-heads*head-dim]` field embedded in a wider row-major
  source into contiguous `[n-heads,seq-len,head-dim]` slabs. `row-stride` and
  `column-offset` describe the source view, so projection fields can feed BLAS
  without first materializing a dense slice."
  (All [T] [x :- (Array T) seq-len :- Long n-heads :- Long head-dim :- Long
            row-stride :- Long column-offset :- Long] :- (Array T)
       (let [out (alloc-like x (* seq-len n-heads head-dim))]
         (par/map! out idx
                   (clojure.core/* (clojure.core/* n-heads seq-len) head-dim)
                   nil
                   (let [^long d (rem idx head-dim)
                         ^long e (quot idx head-dim)
                         ^long h (quot e seq-len)
                         ^long s (rem e seq-len)
                         ^long src (clojure.core/+ (clojure.core/* s row-stride)
                                                   (clojure.core/+ column-offset
                                                                   (clojure.core/* h head-dim)
                                                                   d))]
                     (aget x src))))))

(deftm unpack-heads-strided
  "Unpack contiguous `[n-heads,seq-len,head-dim]` slabs into a field of a
  zero-filled `[seq-len,row-stride]` result. This is the exact linear dual of
  `pack-heads-strided`."
  (All [T] [x :- (Array T) seq-len :- Long n-heads :- Long head-dim :- Long
            row-stride :- Long column-offset :- Long] :- (Array T)
       (let [out (alloc-like x (* seq-len row-stride))
             field-width (clojure.core/* n-heads head-dim)]
         (par/map! out idx (clojure.core/* seq-len row-stride) nil
                   (let [^long s (quot idx row-stride)
                         ^long c (rem idx row-stride)]
                     (if (< c column-offset)
                       (n/oftype x 0)
                       (if (< c (clojure.core/+ column-offset field-width))
                         (let [^long field-column (clojure.core/- c column-offset)
                               ^long h (quot field-column head-dim)
                               ^long d (rem field-column head-dim)
                               ^long src (clojure.core/+ (clojure.core/* h
                                                                         (clojure.core/* seq-len head-dim))
                                                         (clojure.core/* s head-dim)
                                                         d)]
                           (aget x src))
                         (n/oftype x 0))))))))

(deftm pack-heads
  "Reshape [seq-len, n-heads*head-dim] (row-major) → [n-heads, seq-len, head-dim]
  so each head slab is contiguous: out[h*seq*hd + s*hd + d] = x[s*(nh*hd) + h*hd + d].
  Resident strided copy: work-item idx = (h*seq-len+s)*head-dim+d owns out[idx]."
  (All [T] [x :- (Array T) seq-len :- Long n-heads :- Long head-dim :- Long] :- (Array T)
       (let [out (alloc-like x (* seq-len n-heads head-dim))
             result (par/map! out idx
                              (clojure.core/* (clojure.core/* n-heads seq-len) head-dim)
                              nil
                              (let [^long d (rem idx head-dim)
                                    ^long e (quot idx head-dim)
                                    ^long h (quot e seq-len)
                                    ^long s (rem e seq-len)
                                    ^long src (clojure.core/+ (clojure.core/* s (clojure.core/* n-heads head-dim))
                                                              (clojure.core/+ (clojure.core/* h head-dim) d))]
                                (aget x src)))]
         result)))

(deftm unpack-heads
  "Dual of pack-heads: [n-heads, seq-len, head-dim] → [seq-len, n-heads*head-dim]:
  out[s*(nh*hd) + h*hd + d] = x[h*seq*hd + s*hd + d].
  Resident strided copy: work-item idx = (s*n-heads+h)*head-dim+d owns out[idx]."
  (All [T] [x :- (Array T) seq-len :- Long n-heads :- Long head-dim :- Long] :- (Array T)
       (let [out (alloc-like x (* seq-len n-heads head-dim))
             result (par/map! out idx
                              (clojure.core/* (clojure.core/* seq-len n-heads) head-dim)
                              nil
                              (let [^long d (rem idx head-dim)
                                    ^long e (quot idx head-dim)
                                    ^long s (quot e n-heads)
                                    ^long h (rem e n-heads)
                                    ^long src (clojure.core/+ (clojure.core/* (clojure.core/+ (clojure.core/* h seq-len) s)
                                                                              head-dim)
                                                              d)]
                                (aget x src)))]
         result)))

(tmpl/merge-into-template! 'raster.dl.array-ops/pack-heads-strided
                           {:pullback-factory
                            (fn [_result _x seq-len n-heads head-dim row-stride column-offset]
                              (fn [d-out]
                                [(unpack-heads-strided d-out seq-len n-heads head-dim
                                                       row-stride column-offset)
                                 nil nil nil nil nil]))
                            :params '[x seq-len n-heads head-dim row-stride column-offset]
                            :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [x seq-len n-heads head-dim row-stride column-offset]
                                 _result-sym adjoint-sym gensym-fn]
                              (let [dx (gensym-fn "d_x" (tmpl/grad-tag x))]
                                [(update ctx :bindings into
                                         [dx (list 'raster.dl.array-ops/unpack-heads-strided
                                                   adjoint-sym seq-len n-heads head-dim
                                                   row-stride column-offset)])
                                 [dx nil nil nil nil nil]]))})

(tmpl/merge-into-template! 'raster.dl.array-ops/unpack-heads-strided
                           {:pullback-factory
                            (fn [_result _x seq-len n-heads head-dim _row-stride _column-offset]
                              (fn [d-out]
                                [(pack-heads-strided d-out seq-len n-heads head-dim
                                                     _row-stride _column-offset)
                                 nil nil nil nil nil]))
                            :params '[x seq-len n-heads head-dim row-stride column-offset]
                            :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [x seq-len n-heads head-dim row-stride column-offset]
                                 _result-sym adjoint-sym gensym-fn]
                              (let [dx (gensym-fn "d_x" (tmpl/grad-tag x))]
                                [(update ctx :bindings into
                                         [dx (list 'raster.dl.array-ops/pack-heads-strided
                                                   adjoint-sym seq-len n-heads head-dim
                                                   row-stride column-offset)])
                                 [dx nil nil nil nil nil]]))})

(deftm blit-slab!
  "Copy `len` contiguous elements from `src[0..len)` into `dst[dst-off .. dst-off+len)`.
  Both are typed (Array T), so the element aget/aset devirtualize under compile-aot.
  Used to scatter object-array-bundled per-batch gradients — extracted from an Object[]
  via clojure.core/aget, hence UNTYPED (compile-time Object) — back into a strided output
  WITHOUT an Object[]-element re-index. A `(raster.arrays/aget <Object> i)` would
  mis-devirtualize to the Object overload and ClassCast a double[]/float[] at runtime;
  routing the untyped source through this (Array T) param makes compile-aot insert the
  checkcast to the monomorphized element array. Returns dst."
  (All [T] [dst :- (Array T) dst-off :- Long src :- (Array T) len :- Long] :- (Array T)
       (do (dotimes [i len]
             (aset dst (+ dst-off i) (aget src i)))
           dst)))

;; pack ↔ unpack are duals (both are non-diff on the Long shape params). Each has
;; a pullback-factory (interpreted AD) AND a flat grads-fn (compile-aot / resident
;; codegen): pack's gradient is unpack of the adjoint, and vice versa — a single
;; flat let-binding so the reverse pass stays straight-line (no fn* tape closure).
(tmpl/merge-into-template! 'raster.dl.array-ops/pack-heads
                           {:pullback-factory
                            (fn [_result _x seq-len n-heads head-dim]
                              (fn [d-out]
                                [(unpack-heads d-out seq-len n-heads head-dim) nil nil nil]))
                            :params '[x seq-len n-heads head-dim]
                            :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [x seq-len n-heads head-dim]
                                 _result-sym adjoint-sym gensym-fn]
                              (let [dx (gensym-fn "d_x" (tmpl/grad-tag x))]
                                [(update ctx :bindings into
                                         [dx (list 'raster.dl.array-ops/unpack-heads
                                                   adjoint-sym seq-len n-heads head-dim)])
                                 [dx nil nil nil]]))})
(tmpl/merge-into-template! 'raster.dl.array-ops/unpack-heads
                           {:pullback-factory
                            (fn [_result _x seq-len n-heads head-dim]
                              (fn [d-out]
                                [(pack-heads d-out seq-len n-heads head-dim) nil nil nil]))
                            :params '[x seq-len n-heads head-dim]
                            :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [x seq-len n-heads head-dim]
                                 _result-sym adjoint-sym gensym-fn]
                              (let [dx (gensym-fn "d_x" (tmpl/grad-tag x))]
                                [(update ctx :bindings into
                                         [dx (list 'raster.dl.array-ops/pack-heads
                                                   adjoint-sym seq-len n-heads head-dim)])
                                 [dx nil nil nil]]))})

;; ================================================================
;; broadcast-kv-heads / sum-kv-heads: GQA/MQA key-value head fan-out and its
;; dual (fan-in / segment reduce over the query-head group).
;;
;; A grouped/multi-query decoder shares one KV head across `group` query heads
;; (group = n_q / n_kv). Given a packed [n_kv, slab] KV tensor (slab = seq·hd),
;; broadcast-kv-heads REPEATS each kv head `group` times to align with the
;; n_q = n_kv·group query heads:  out[(g·group+r)·slab + i] = src[g·slab + i].
;; Its exact dual sum-kv-heads SUMS the `group` query-head contributions back
;; onto each kv head — this is the MQA dK/dV fan-in gradient. Both are (All [T])
;; and each other's pullback (flat grads-fn, no index array, no loop-carry), so
;; the reverse pass stays straight-line and GPU-lowerable (fan-out = a resident
;; broadcast/map, fan-in = a resident segment reduce).
;; ================================================================

(deftm broadcast-kv-heads
  "Repeat each of n-kv contiguous [slab] KV-head blocks `group` times:
  out[(g*group+r)*slab + i] = src[g*slab + i], for g<n-kv, r<group, i<slab.
  Output length = n-kv*group*slab. Used to align KV heads with query heads in GQA/MQA.

  OUTPUT-ELEMENT parallel (work-item o = e*slab + i over n-kv*group*slab items), the
  same shape as its dual sum-kv-heads. It was BLOCK parallel (one work item per output
  head-block, each serially copying a whole slab), which at gemma-3-270m's MQA shape
  (n_kv=1, group=4) is FOUR work items — 0.05% of this GPU — each streaming a 16384-
  element slab: 0.84 ms to move 0.33 MB (a 0.004 ms roofline), ×4 kernels/layer ×18
  layers = 60 ms/step. The block count is n_q, which is never a machine-filling number;
  the element count always is. Pure fan-out copy, no atomics → resident :map-void kernel."
  (All [T] [src :- (Array T) n-kv :- Long group :- Long slab :- Long] :- (Array T)
       (let [out (alloc-like src (* n-kv group slab))]
         (par/map-void! o (clojure.core/* (clojure.core/* n-kv group) slab)
                        (let [e (quot o slab)
                              i (rem o slab)
                              g (quot e group)]
                          (aset out o (aget src (clojure.core/+ (clojure.core/* g slab) i)))))
         out)))

(deftm sum-kv-heads
  "Dual of broadcast-kv-heads: sum each group of `group` query-head blocks back
  onto its kv head. out[g*slab + i] = Σ_{r<group} src[(g*group+r)*slab + i].
  Output length = n-kv*slab. This is the GQA/MQA dK/dV fan-in accumulation.
  Resident fan-in as an OUTPUT-PARALLEL segment reduce: `par/map-void!` over the
  n-kv*slab output elements (work-item o = g*slab+i), each summing its `group`
  contributing source elements with an in-kernel loop. Because the reduction is
  per output element (disjoint writes) it needs NO atomics — a resident :map-void
  kernel. The accumulator is seeded with the r=0 element (a T-typed aget, not a
  Double literal) so the sum stays polymorphic; n/+ adds T+T (devirtualizes on
  both CPU and GPU)."
  (All [T] [src :- (Array T) n-kv :- Long group :- Long slab :- Long] :- (Array T)
       (let [out (alloc-like src (* n-kv slab))]
         (par/map-void! o (clojure.core/* n-kv slab)
                        (let [g (quot o slab)
                              i (rem o slab)
                              gg (clojure.core/* g group)]
                          (aset out o
                                (loop [r 1
                                       acc (aget src (clojure.core/+ (clojure.core/* gg slab) i))]
                                  (if (< r group)
                                    (recur (inc r)
                                           (n/+ acc (aget src (clojure.core/+ (clojure.core/* (clojure.core/+ gg r) slab) i))))
                                    acc)))))
         out)))

;; broadcast-kv-heads ↔ sum-kv-heads duals. Flat grads-fn (each other) + a
;; pullback-factory for interpreted AD. Long shape params are non-diff (nil grads).
(tmpl/merge-into-template! 'raster.dl.array-ops/broadcast-kv-heads
                           {:pullback-factory
                            (fn [_result _src n-kv group slab]
                              (fn [d-out]
                                [(sum-kv-heads d-out n-kv group slab) nil nil nil]))
                            :params '[src n-kv group slab] :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [src n-kv group slab] _result-sym adjoint-sym gensym-fn]
                              (let [d-src (gensym-fn "d_src" (tmpl/grad-tag src))]
                                [(update ctx :bindings into
                                         [d-src (list 'raster.dl.array-ops/sum-kv-heads
                                                      adjoint-sym n-kv group slab)])
                                 [d-src nil nil nil]]))})
(tmpl/merge-into-template! 'raster.dl.array-ops/sum-kv-heads
                           {:pullback-factory
                            (fn [_result _src n-kv group slab]
                              (fn [d-out]
                                [(broadcast-kv-heads d-out n-kv group slab) nil nil nil]))
                            :params '[src n-kv group slab] :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [src n-kv group slab] _result-sym adjoint-sym gensym-fn]
                              (let [d-src (gensym-fn "d_src" (tmpl/grad-tag src))]
                                [(update ctx :bindings into
                                         [d-src (list 'raster.dl.array-ops/broadcast-kv-heads
                                                      adjoint-sym n-kv group slab)])
                                 [d-src nil nil nil]]))})

;; slice ↔ scatter are duals: gradient of slice goes through scatter, and
;; vice versa. A grads-fn (compile-aot flat codegen) is registered. Indices
;; passed back as nil since they're non-differentiable Long params.

(tmpl/merge-into-template! 'raster.dl.array-ops/slice-strided-2d
                           {:params '[src rows row-stride col-offset n-cols]
                            :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [src rows row-stride col-offset n-cols]
                                 _result-sym adjoint-sym gensym-fn]
                              (let [d-src (gensym-fn "d_src" (tmpl/grad-tag src))]
                                [(update ctx :bindings into
                                         [d-src (list 'raster.dl.array-ops/scatter-strided-2d
                                                      adjoint-sym rows row-stride col-offset n-cols)])
                                 [d-src nil nil nil nil]]))})

(tmpl/merge-into-template! 'raster.dl.array-ops/scatter-strided-2d
                           {:params '[packed rows row-stride col-offset n-cols]
                            :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [packed rows row-stride col-offset n-cols]
                                 _result-sym adjoint-sym gensym-fn]
                              (let [d-packed (gensym-fn "d_packed" (tmpl/grad-tag packed))]
                                [(update ctx :bindings into
                                         [d-packed (list 'raster.dl.array-ops/slice-strided-2d
                                                         adjoint-sym rows row-stride col-offset n-cols)])
                                 [d-packed nil nil nil nil]]))})

(tmpl/merge-into-template! 'raster.dl.array-ops/pad-strided-2d
                           {:params '[packed rows row-stride col-offset n-cols]
                            :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [packed rows row-stride col-offset n-cols]
                                 _result-sym adjoint-sym gensym-fn]
                              (let [d-packed (gensym-fn "d_packed" (tmpl/grad-tag packed))]
                                [(update ctx :bindings into
                                         [d-packed (list 'raster.dl.array-ops/slice-strided-2d
                                                         adjoint-sym rows row-stride col-offset n-cols)])
                                 [d-packed nil nil nil nil]]))})

;; ================================================================
;; gather: out[e*stride+s] = src[indices[e]*stride+s]
;; Adjoint of scatter-add.
;; ================================================================

(deftm gather
  "Gather values from indexed positions.
  out[e*stride+s] = src[indices[e]*stride+s] for e∈[0,n-pairs), s∈[0,stride).
  n-src: number of source entities (for backward scatter allocation).

  Expressed over the par/gather primitive so it lowers to a resident GPU gather
  kernel (and stays a plain vectorizable loop on CPU). (All [T]): T=double on CPU,
  T=float on GPU — no hard-typed precision."
  (All [T] [src :- (Array T) indices :- (Array long)
            n-src :- Long n-pairs :- Long stride :- Long]
       :- (Array T)
       (let [out (alloc-like src (* n-pairs stride))]
         (par/gather out src indices n-pairs stride)
         out)))

;; ================================================================
;; scatter-add: out[indices[e]*stride+s] += vals[e*stride+s]
;; Adjoint of gather.
;; ================================================================

(deftm scatter-add
  "Scatter-add values to indexed destinations.
  out[indices[e]*stride+s] += vals[e*stride+s] for e∈[0,n-pairs), s∈[0,stride).
  n-dst: number of destination entities (output size = n-dst*stride).

  Expressed over the par/scatter! primitive so it lowers to a resident GPU
  scatter-add kernel (atomic += for concurrent fan-in) and stays a plain loop on
  CPU. The output accumulator is alloc-like (zero-initialized). (All [T]):
  T=double on CPU, T=float on GPU — no hard-typed precision."
  (All [T] [vals :- (Array T) indices :- (Array long)
            n-dst :- Long n-pairs :- Long stride :- Long]
       :- (Array T)
       (let [out (alloc-like vals (* n-dst stride))]
         (par/scatter! out vals indices n-pairs stride)
         out)))

;; scatter-add backward = gather, gather backward = scatter-add

;; ================================================================
;; indexed-dot: batched indexed dot product (multi-head aware)
;; out[e*n-slices+s] = Σ_{d=0}^{slice-dim-1} A[idx-a[e]*total-dim+s*slice-dim+d]
;;                                           * B[idx-b[e]*total-dim+s*slice-dim+d]
;; ================================================================

(deftm indexed-dot
  "Batched indexed dot product with multi-head support.
  For each pair e and slice s, computes dot product of slice-dim elements
  from A (at idx-a[e]) and B (at idx-b[e]).
  n-a, n-b: number of entities in A, B (for backward allocation)."
  (All [T] [A :- (Array T) B :- (Array T)
   idx-a :- (Array long) idx-b :- (Array long)
   n-a :- Long n-b :- Long n-pairs :- Long
   slice-dim :- Long total-dim :- Long n-slices :- Long]
  :- (Array T)
  (let [n-out (* n-pairs n-slices)
        out (alloc-like A n-out)]
    (par/map!
     out o n-out nil
     (let [e (quot o n-slices)
           s (rem o n-slices)
           ia (aget idx-a e)
           ib (aget idx-b e)
           off-a (+ (* ia (int total-dim)) (* s (int slice-dim)))
           off-b (+ (* ib (int total-dim)) (* s (int slice-dim)))]
       (par/reduce acc 0.0 d slice-dim
                   (+ acc (* (aget A (+ off-a d))
                             (aget B (+ off-b d))))))))))
(deftm indexed-dot-dA
  "Backward for A in indexed-dot.
  dA[idx-a[e]*total-dim+s*slice-dim+d] += dy[e*n-slices+s] * B[idx-b[e]*total-dim+s*slice-dim+d]"
  (All [T] [dy :- (Array T) B :- (Array T)
   idx-a :- (Array long) idx-b :- (Array long)
   n-a :- Long n-pairs :- Long
   slice-dim :- Long total-dim :- Long n-slices :- Long]
  :- (Array T)
  (let [out (alloc-like dy (* n-a total-dim))]
    (dotimes [e n-pairs]
      (let [ia (aget idx-a e)
            ib (aget idx-b e)]
        (dotimes [s n-slices]
          (let [coeff (aget dy (+ (* e (int n-slices)) s))
                off-a (+ (* ia (int total-dim)) (* s (int slice-dim)))
                off-b (+ (* ib (int total-dim)) (* s (int slice-dim)))]
            (dotimes [d slice-dim]
              (let [a-idx (+ off-a d)
                    b-idx (+ off-b d)]
                (aset out a-idx
                      (+ (aget out a-idx)
                         (* coeff (aget B b-idx))))))))))
    out)))
(deftm indexed-dot-dB
  "Backward for B in indexed-dot.
  dB[idx-b[e]*total-dim+s*slice-dim+d] += dy[e*n-slices+s] * A[idx-a[e]*total-dim+s*slice-dim+d]"
  (All [T] [dy :- (Array T) A :- (Array T)
   idx-a :- (Array long) idx-b :- (Array long)
   n-b :- Long n-pairs :- Long
   slice-dim :- Long total-dim :- Long n-slices :- Long]
  :- (Array T)
  (let [out (alloc-like dy (* n-b total-dim))]
    (dotimes [e n-pairs]
      (let [ia (aget idx-a e)
            ib (aget idx-b e)]
        (dotimes [s n-slices]
          (let [coeff (aget dy (+ (* e (int n-slices)) s))
                off-a (+ (* ia (int total-dim)) (* s (int slice-dim)))
                off-b (+ (* ib (int total-dim)) (* s (int slice-dim)))]
            (dotimes [d slice-dim]
              (let [a-idx (+ off-a d)
                    b-idx (+ off-b d)]
                (aset out b-idx
                      (+ (aget out b-idx)
                         (* coeff (aget A a-idx))))))))))
    out)))
;; ================================================================
;; scatter-mul-add: weighted scatter (multi-head aware)
;; out[dst[e]*total-dim+s*slice-dim+d] += coeffs[e*n-slices+s]
;;                                       * src[src[e]*total-dim+s*slice-dim+d]
;; ================================================================

(deftm scatter-mul-add
  "Weighted scatter with multi-head support.
  For each pair e, slice s, and dim d:
    out[dst[e]*total-dim+s*slice-dim+d] += coeffs[e*n-slices+s] * src[src[e]*total-dim+s*slice-dim+d]
  n-dst, n-src: entity counts for output allocation and backward."
  (All [T] [coeffs :- (Array T) src :- (Array T)
   dst-indices :- (Array long) src-indices :- (Array long)
   n-dst :- Long n-src :- Long n-pairs :- Long
   slice-dim :- Long total-dim :- Long n-slices :- Long]
  :- (Array T)
  (let [out (alloc-like coeffs (* n-dst total-dim))]
    (dotimes [e n-pairs]
      (let [dst-node (aget dst-indices e)
            src-node (aget src-indices e)]
        (dotimes [s n-slices]
          (let [w (aget coeffs (+ (* e (int n-slices)) s))
                off-dst (+ (* dst-node (int total-dim)) (* s (int slice-dim)))
                off-src (+ (* src-node (int total-dim)) (* s (int slice-dim)))]
            (dotimes [d slice-dim]
              (let [dst-idx (+ off-dst d)
                    src-idx (+ off-src d)]
                (aset out dst-idx
                      (+ (aget out dst-idx)
                         (* w (aget src src-idx))))))))))
    out)))
(deftm scatter-mul-add-d-coeffs
  "Backward for coeffs in scatter-mul-add.
  d_coeffs[e*n-slices+s] = Σ_d dy[dst[e]*td+s*sd+d] * src[src[e]*td+s*sd+d]"
  (All [T] [dy :- (Array T) src :- (Array T)
   dst-indices :- (Array long) src-indices :- (Array long)
   n-pairs :- Long slice-dim :- Long total-dim :- Long n-slices :- Long]
  :- (Array T)
  (let [n-out (* n-pairs n-slices)
        out (alloc-like dy n-out)]
    (par/map!
     out o n-out nil
     (let [e (quot o n-slices)
           s (rem o n-slices)
           dst-node (aget dst-indices e)
           src-node (aget src-indices e)
           off-dst (+ (* dst-node (int total-dim)) (* s (int slice-dim)))
           off-src (+ (* src-node (int total-dim)) (* s (int slice-dim)))]
       (par/reduce acc 0.0 d slice-dim
                   (+ acc (* (aget dy (+ off-dst d))
                             (aget src (+ off-src d))))))))))
(deftm scatter-mul-add-d-src
  "Backward for src in scatter-mul-add.
  d_src[src[e]*td+s*sd+d] += coeffs[e*ns+s] * dy[dst[e]*td+s*sd+d]"
  (All [T] [dy :- (Array T) coeffs :- (Array T)
   dst-indices :- (Array long) src-indices :- (Array long)
   n-src :- Long n-pairs :- Long
   slice-dim :- Long total-dim :- Long n-slices :- Long]
  :- (Array T)
  (let [out (alloc-like dy (* n-src total-dim))]
    (dotimes [e n-pairs]
      (let [dst-node (aget dst-indices e)
            src-node (aget src-indices e)]
        (dotimes [s n-slices]
          (let [w (aget coeffs (+ (* e (int n-slices)) s))
                off-src (+ (* src-node (int total-dim)) (* s (int slice-dim)))
                off-dst (+ (* dst-node (int total-dim)) (* s (int slice-dim)))]
            (dotimes [d slice-dim]
              (let [src-idx (+ off-src d)
                    dst-idx (+ off-dst d)]
                (aset out src-idx
                      (+ (aget out src-idx)
                         (* w (aget dy dst-idx))))))))))
    out)))
;; ================================================================
;; scale-clamp-exp: out[i] = exp(clamp(x[i]*scale, -bound, bound))
;; Separates attention nonlinearity from dot product.
;; ================================================================

(deftm scale-clamp-exp
  "Pointwise scale, clamp, and exp.
  out[i] = exp(clamp(x[i] * scale, -clamp-bound, clamp-bound))"
  (All [T] [x :- (Array T) scale :- Double
   clamp-bound :- Double n :- Long]
  :- (Array T)
  (broadcast [x]
             (n/oftype x (m/exp (n/min clamp-bound (n/max (- clamp-bound) (* x scale))))))))
(deftm scale-clamp-exp-backward
  "Backward for scale-clamp-exp.
  dx[i] = dy[i] * out[i] * scale * (|x[i]*scale| <= bound ? 1 : 0)"
  (All [T] [dy :- (Array T) x :- (Array T) result :- (Array T)
   scale :- Double clamp-bound :- Double n :- Long]
  :- (Array T)
  (let [out (alloc-like dy n)]
    (par/map-void! i n
      (let [raw (* (aget x i) scale)
            clamp-mask (if (and (>= raw (- clamp-bound)) (<= raw clamp-bound)) 1.0 0.0)]
        (aset out i
              (* (* (aget dy i)
                    (aget result i))
                 (* scale clamp-mask)))))
    out)))
;; ================================================================
;; reduce-axis: out[d] = Σ_b src[b*n-cols+d]
;; Sum-reduce along first axis.
;; ================================================================

(deftm reduce-axis
  "Sum-reduce along first axis.
  out[d] = Σ_{b=0}^{n-rows-1} src[b*n-cols+d] for d∈[0,n-cols)."
  [src :- (Array double) n-rows :- Long n-cols :- Long]
  :- (Array double)
  (let [out (double-array n-cols)]
    (par/map!
     out d n-cols nil
     (par/reduce acc 0.0 b n-rows
                 (+ acc (aget src (+ (* b (int n-cols)) d)))))))

(deftm reduce-axis-backward
  "Backward for reduce-axis: broadcast dy to each row.
  d_src[b*n-cols+d] = dy[d]"
  [dy :- (Array double) n-rows :- Long n-cols :- Long]
  :- (Array double)
  (let [out (double-array (* n-rows n-cols))]
    (dotimes [b n-rows]
      (dotimes [d n-cols]
        (aset out (+ (* b (int n-cols)) d)
              (aget dy d))))
    out))

;; ================================================================
;; segment-div: out[n*d+h_off+j] = wV[n*d+h_off+j] / (Z[n*nh+h] + eps)
;; Generic normalization: divide array by per-segment scalars with broadcast.
;; ================================================================

(deftm segment-div
  "Divide array by per-segment scalars with broadcast over slice dimension.
  out[node*emb-dim+head*dk+d] = wV[...] / (Z[node*n-heads+head] + eps)
  Generic enough for any per-segment normalization (attention, layer-norm, etc.)."
  (All [T] [wV :- (Array T) Z :- (Array T)
   n-nodes :- Long emb-dim :- Long n-heads :- Long eps :- Double]
  :- (Array T)
  (let [dk (quot emb-dim n-heads)
        out (alloc-like wV (* n-nodes emb-dim))]
    (dotimes [node n-nodes]
      (dotimes [head n-heads]
        (let [z (+ (aget Z (+ (* node (int n-heads)) head)) eps)
              off (+ (* node (int emb-dim)) (* head (int dk)))]
          (dotimes [d dk]
            (let [idx (+ off d)]
              (aset out idx
                    (/ (aget wV idx) z)))))))
    out)))
(deftm segment-div-dwV
  "Backward for wV: dwV[i] = dy[i] / (Z[n*nh+h] + eps)"
  (All [T] [dy :- (Array T) Z :- (Array T)
   n-nodes :- Long emb-dim :- Long n-heads :- Long eps :- Double]
  :- (Array T)
  (let [dk (quot emb-dim n-heads)
        dwV (alloc-like dy (* n-nodes emb-dim))]
    (dotimes [node n-nodes]
      (dotimes [head n-heads]
        (let [z (+ (aget Z (+ (* node (int n-heads)) head)) eps)
              off (+ (* node (int emb-dim)) (* head (int dk)))]
          (dotimes [d dk]
            (let [idx (+ off d)]
              (aset dwV idx
                    (/ (aget dy idx) z)))))))
    dwV)))
(deftm segment-div-jvp-dZ
  "Forward tangent (JVP, §13 A3) of segment-div in the Z direction — the
  quotient rule's second term: out = wV/(Z+eps) so
    d_i = −out_i·dZ_seg/(Z_seg+eps) = −wV_i·dZ_seg/(Z_seg+eps)².
  (The wV-direction term dwV/(Z+eps) is segment-div itself — linear in wV;
  see the :jvp-fn registration below.) Mirrors segment-div's loop structure."
  (All [T] [wV :- (Array T) dZ :- (Array T) Z :- (Array T)
   n-nodes :- Long emb-dim :- Long n-heads :- Long eps :- Double]
  :- (Array T)
  (let [dk (quot emb-dim n-heads)
        out (alloc-like wV (* n-nodes emb-dim))]
    (dotimes [node n-nodes]
      (dotimes [head n-heads]
        (let [z-idx (+ (* node (int n-heads)) head)
              z (+ (aget Z z-idx) eps)
              factor (- (/ (aget dZ z-idx) (* z z)))
              off (+ (* node (int emb-dim)) (* head (int dk)))]
          (dotimes [d dk]
            (let [idx (+ off d)]
              (aset out idx (* (aget wV idx) factor)))))))
    out)))
(deftm segment-div-dZ
  "Backward for Z: dZ[n*nh+h] = -sum_d(dy[..] * wV[..] / z²)"
  (All [T] [dy :- (Array T) wV :- (Array T) Z :- (Array T)
   n-nodes :- Long emb-dim :- Long n-heads :- Long eps :- Double]
  :- (Array T)
  (let [dk (quot emb-dim n-heads)
        n-segments (* n-nodes n-heads)
        dZ (alloc-like dy n-segments)]
    (par/map!
     dZ z-idx n-segments nil
     (let [node (quot z-idx n-heads)
           head (rem z-idx n-heads)
           z (+ (aget Z z-idx) eps)
           z2 (* z z)
           off (+ (* node (int emb-dim)) (* head (int dk)))]
       (- (/ (par/reduce acc 0.0 d dk
                          (+ acc (* (aget dy (+ off d))
                                    (aget wV (+ off d)))))
             z2)))))))
;; ================================================================
;; flat-embed-op: out[v*d+j] = values[v]*We[j] + be[j]
;;                            + space_emb[spaces[v]*d+j]
;;                            + state_emb[states[v]*d+j]
;;                            + pos_emb[v*d+j]
;; ================================================================

(deftm flat-embed-op
  "Embed flat variable values into embedding space.
  Combines value projection, space embedding, state embedding, and position embedding (all additive)."
  (All [T] [values :- (Array T) space-emb :- (Array T) spaces :- (Array long)
   state-emb :- (Array T) states :- (Array long) pos-emb :- (Array T)
   We :- (Array T) be :- (Array T)
   n-vars :- Long emb-dim :- Long n-spaces :- Long n-states :- Long]
  :- (Array T)
  (let [out (alloc-like values (* n-vars emb-dim))]
    (dotimes [v n-vars]
      (let [val-v (aget values v)
            sp (aget spaces v)
            st (aget states v)]
        (dotimes [d emb-dim]
          (let [idx (+ (* v (int emb-dim)) d)
                val-emb (+ (* (aget We d) val-v) (aget be d))
                space-e (aget space-emb (+ (* sp (int emb-dim)) d))
                state-e (aget state-emb (+ (* st (int emb-dim)) d))
                pos-e (aget pos-emb idx)]
            (aset out idx (+ val-emb space-e state-e pos-e))))))
    out)))
(deftm flat-embed-d-values
  "Backward for values: d_values[v] = sum_d(dy[v*d+j] * We[j])"
  (All [T] [dy :- (Array T) We :- (Array T)
   n-vars :- Long emb-dim :- Long]
  :- (Array T)
  (let [out (alloc-like dy n-vars)]
    (par/map!
     out v n-vars nil
     (let [off (* v (int emb-dim))]
       (par/reduce acc 0.0 d emb-dim
                   (+ acc (* (aget dy (+ off d))
                             (aget We d)))))))))
(deftm flat-embed-dWe
  "Backward for We: dWe[j] = sum_v(dy[v*d+j] * values[v])"
  (All [T] [dy :- (Array T) values :- (Array T)
   n-vars :- Long emb-dim :- Long]
  :- (Array T)
  (let [out (alloc-like dy emb-dim)]
    (par/map!
     out d emb-dim nil
     (par/reduce acc 0.0 v n-vars
                 (+ acc (* (aget dy (+ (* v (int emb-dim)) d))
                           (aget values v))))))))
(deftm flat-embed-dbe
  "Backward for be: dbe[j] = sum_v(dy[v*d+j])"
  (All [T] [dy :- (Array T) n-vars :- Long emb-dim :- Long]
  :- (Array T)
  (let [out (alloc-like dy emb-dim)]
    (par/map!
     out d emb-dim nil
     (par/reduce acc 0.0 v n-vars
                 (+ acc (aget dy (+ (* v (int emb-dim)) d))))))))
(deftm flat-embed-d-space-emb
  "Backward for space-emb: d_se[spaces[v]*d+j] += dy[v*d+j]"
  (All [T] [dy :- (Array T) spaces :- (Array long)
            n-vars :- Long emb-dim :- Long n-spaces :- Long]
       :- (Array T)
       (let [out (alloc-like dy (* n-spaces emb-dim))]
         (par/scatter! out dy spaces n-vars emb-dim)
         out)))

(deftm flat-embed-d-state-emb
  "Backward for state-emb: d_ste[states[v]*d+j] += dy[v*d+j]"
  (All [T] [dy :- (Array T) states :- (Array long)
            n-vars :- Long emb-dim :- Long n-states :- Long]
       :- (Array T)
       (let [out (alloc-like dy (* n-states emb-dim))]
         (par/scatter! out dy states n-vars emb-dim)
         out)))

;; ================================================================
;; dot-rows: out[v] = h[v,:] · W + bias[0]
;; ================================================================

(deftm dot-rows
  (All [T] [h :- (Array T) W :- (Array T) bias :- (Array T)
   n-rows :- Long dim :- Long]
  :- (Array T)
  (let [out (alloc-like h n-rows)]
    (par/map!
     out v n-rows nil
     (+ (par/reduce acc 0.0 d dim
                    (+ acc (* (aget h (+ (* v (int dim)) d))
                              (aget W d))))
        (aget bias 0))))))
(deftm dot-rows-dh
  "Backward for h: dh[v*d+j] = dy[v] * W[j]"
  (All [T] [dy :- (Array T) W :- (Array T)
   n-rows :- Long dim :- Long]
  :- (Array T)
  (let [out (alloc-like dy (* n-rows dim))]
    (par/map-void! v n-rows
      (let [dy-v (aget dy v)]
        (dotimes [d dim]
          (aset out (+ (* v (int dim)) d)
                (* dy-v (aget W d))))))
    out)))
(deftm dot-rows-dW
  "Backward for W: dW[j] = sum_v(dy[v] * h[v*d+j])"
  (All [T] [dy :- (Array T) h :- (Array T)
   n-rows :- Long dim :- Long]
  :- (Array T)
  (let [out (alloc-like dy dim)]
    (par/map!
     out d dim nil
     (par/reduce acc 0.0 v n-rows
                 (+ acc (* (aget dy v)
                           (aget h (+ (* v (int dim)) d)))))))))
(deftm dot-rows-dbias
  "Backward for bias: dbias[0] = sum_v(dy[v])"
  (All [T] [dy :- (Array T) n-rows :- Long]
       :- (Array T)
       (let [out (alloc-like dy 1)]
         (par/map! out o 1 nil
                   (par/reduce acc 0.0 v n-rows
                               (+ acc (aget dy v))))
         out)))

;; ================================================================
;; masked-mse-loss: loss = mean((pred[i]-target[i])² for i where states[i]=0)
;; Only latent variables (GSDM state 0) are predicted: observed (1) and
;; intervened (3) values are given, marginalized (2) ones are absent.
;; ================================================================

(deftm masked-mse-loss-into!
  "Reduce masked squared error into caller-owned `out[0]`.

  The sum and active-element count form one typed product reduction. Floating addition permits an
  implementation-defined parallel tree (the same numerical contract used by accelerator loss
  reductions generally); the count remains exact. The singleton partials are compiler-owned
  scratch, while the public result remains the caller's stable resident buffer."
  (All [T] [pred :- (Array T) target :- (Array T)
            states :- (Array long) out :- (Array T) n :- Long]
       :- Void
  (let [sums (double-array 1)
        counts (long-array 1)]
    (par/product-reduce!
     [sums counts]
     [[sum 0.0 :double] [count (long 0) :long]]
     [[segment 1]]
     i n
     [active (long (if (== (aget states i) 0) 1 0))
      diff (- (aget pred i) (aget target i))]
     [(if (== active 1) (* diff diff) 0.0) active]
     [[left-sum right-sum] [left-count right-count]]
     []
     [(+ left-sum right-sum) (unchecked-add left-count right-count)]
     {:associative? true :commutative? true :order :implementation-defined})
    (par/map-void!
     output 1
     (let [count (aget counts 0)]
       (aset out output
             (if (> count 0)
               (/ (aget sums 0) (double count))
               0.0)))))))

(deftm masked-mse-loss
  (All [T] [pred :- (Array T) target :- (Array T)
            states :- (Array long) n :- Long]
       :- Double
       (let [out (alloc-like pred 1)
             _ (masked-mse-loss-into! pred target states out n)]
         (double (aget out 0)))))

(deftm masked-mse-loss-backward
  "Backward for pred in masked-mse-loss.
  d_pred[i] = 2*(pred[i]-target[i])/cnt * dy where states[i]=0, else 0."
  (All [T] [dy :- Double pred :- (Array T) target :- (Array T)
   states :- (Array long) n :- Long]
  :- (Array T)
  (let [counts (long-array 1)
        out (alloc-like pred n)]
    (par/product-reduce!
     [counts]
     [[count (long 0) :long]]
     [[segment 1]]
     i n
     [active (long (if (== (aget states i) 0) 1 0))]
     [active]
     [[left-count right-count]]
     []
     [(unchecked-add left-count right-count)]
     {:associative? true :commutative? true
      :overflow :wrap :order :implementation-defined})
    (par/map!
     out i n nil
     (let [count (aget counts 0)]
       (if (> count 0)
         (if (== (aget states i) 0)
           (* (/ (* 2.0 dy) (double count))
              (- (aget pred i) (aget target i)))
           0.0)
         0.0)))
    out)))
;; ================================================================
;; Flat AD templates
;;
;; Keep these registrations next to the forward op and backward helper code
;; so the closure rrule and flat-codegen rule stay in sync.
;; ================================================================

(tmpl/merge-into-template! 'raster.dl.array-ops/array-add
                           {:params '[a b n] :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [a b n] _result-sym adjoint-sym gensym-fn]
                              (let [da (gensym-fn "da" (tmpl/grad-tag a))
                                    db (gensym-fn "db" (tmpl/grad-tag b))]
                                [(update ctx :bindings into
                                         [da (list 'raster.dl.array-ops/array-add-backward adjoint-sym n)
                                          db (list 'raster.dl.array-ops/array-add-backward adjoint-sym n)])
                                 [da db nil]]))})

(tmpl/merge-into-template! 'raster.dl.array-ops/broadcast-add
                           {:params '[h t batch dim] :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [h t batch dim] _result-sym adjoint-sym gensym-fn]
                              (let [dh (gensym-fn "dh" (tmpl/grad-tag h))
                                    dt (gensym-fn "dt" (tmpl/grad-tag t))
                                    ;; integer element-count intermediate: Π is ⊥
                                    ;; on long — stays untagged by design
                                    n (gensym-fn "ba_n")]
                                [(update ctx :bindings into
                                         [n (list 'raster.numeric/* batch dim)
                                          dh (list 'raster.dl.array-ops/broadcast-add-dh adjoint-sym n)
                                          dt (list 'raster.dl.array-ops/broadcast-add-dt adjoint-sym batch dim)])
                                 [dh dt nil nil]]))})

(tmpl/merge-into-template! 'raster.dl.array-ops/scatter-add
                           {:params '[vals indices n-dst n-pairs stride]
                            :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [vals indices n-dst n-pairs stride]
                                 _result-sym adjoint-sym gensym-fn]
                              (let [d-vals (gensym-fn "d_vals" (tmpl/grad-tag vals))]
                                [(update ctx :bindings into
                                         [d-vals (list 'raster.dl.array-ops/gather
                                                       adjoint-sym indices n-dst n-pairs stride)])
                                 [d-vals nil nil nil nil]]))})

(tmpl/merge-into-template! 'raster.dl.array-ops/gather
                           {:params '[src indices n-src n-pairs stride]
                            :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [src indices n-src n-pairs stride]
                                 _result-sym adjoint-sym gensym-fn]
                              (let [d-src (gensym-fn "d_src" (tmpl/grad-tag src))]
                                [(update ctx :bindings into
                                         [d-src (list 'raster.dl.array-ops/scatter-add
                                                      adjoint-sym indices n-src n-pairs stride)])
                                 [d-src nil nil nil nil]]))})

(tmpl/merge-into-template! 'raster.dl.array-ops/indexed-dot
                           {:params '[A B idx-a idx-b n-a n-b n-pairs slice-dim total-dim n-slices]
                            :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [A B idx-a idx-b n-a n-b n-pairs slice-dim total-dim n-slices]
                                 _result-sym adjoint-sym gensym-fn]
                              (let [dA (gensym-fn "dA" (tmpl/grad-tag A))
                                    dB (gensym-fn "dB" (tmpl/grad-tag B))]
                                [(update ctx :bindings into
                                         [dA (list 'raster.dl.array-ops/indexed-dot-dA
                                                   adjoint-sym B idx-a idx-b n-a n-pairs
                                                   slice-dim total-dim n-slices)
                                          dB (list 'raster.dl.array-ops/indexed-dot-dB
                                                   adjoint-sym A idx-a idx-b n-b n-pairs
                                                   slice-dim total-dim n-slices)])
                                 [dA dB nil nil nil nil nil nil nil nil]]))})

(tmpl/merge-into-template! 'raster.dl.array-ops/scatter-mul-add
                           {:params '[coeffs src dst-indices src-indices n-dst n-src n-pairs
                                      slice-dim total-dim n-slices]
                            :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [coeffs src dst-indices src-indices n-dst n-src n-pairs
                                      slice-dim total-dim n-slices]
                                 _result-sym adjoint-sym gensym-fn]
                              (let [d-coeffs (gensym-fn "d_coeffs" (tmpl/grad-tag coeffs))
                                    d-src (gensym-fn "d_src" (tmpl/grad-tag src))]
                                [(update ctx :bindings into
                                         [d-coeffs (list 'raster.dl.array-ops/scatter-mul-add-d-coeffs
                                                         adjoint-sym src dst-indices src-indices
                                                         n-pairs slice-dim total-dim n-slices)
                                          d-src (list 'raster.dl.array-ops/scatter-mul-add-d-src
                                                      adjoint-sym coeffs dst-indices src-indices
                                                      n-src n-pairs slice-dim total-dim n-slices)])
                                 [d-coeffs d-src nil nil nil nil nil nil nil nil]]))})

(tmpl/merge-into-template! 'raster.dl.array-ops/scale-clamp-exp
                           {:params '[x scale clamp-bound n]
                            :result 'result :adjoint 'dy
                            :grads-fn
                            (fn [ctx [x scale clamp-bound n]
                                 result-sym adjoint-sym gensym-fn]
                              (let [dx (gensym-fn "dx" (tmpl/grad-tag x))]
                                [(update ctx :bindings into
                                         [dx (list 'raster.dl.array-ops/scale-clamp-exp-backward
                                                   adjoint-sym x result-sym scale clamp-bound n)])
                                 [dx nil nil nil]]))})

(tmpl/merge-into-template! 'raster.dl.array-ops/reduce-axis
                           {:params '[src n-rows n-cols]
                            :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [src n-rows n-cols]
                                 _result-sym adjoint-sym gensym-fn]
                              (let [d-src (gensym-fn "d_src" (tmpl/grad-tag src))]
                                [(update ctx :bindings into
                                         [d-src (list 'raster.dl.array-ops/reduce-axis-backward
                                                      adjoint-sym n-rows n-cols)])
                                 [d-src nil nil]]))})

(tmpl/merge-into-template! 'raster.dl.array-ops/segment-div
                           {:params '[wV Z n-nodes emb-dim n-heads eps]
                            :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [wV Z n-nodes emb-dim n-heads eps]
                                 _result-sym adjoint-sym gensym-fn]
                              (let [dwV (gensym-fn "dwV" (tmpl/grad-tag wV))
                                    dZ (gensym-fn "dZ" (tmpl/grad-tag Z))]
                                [(update ctx :bindings into
                                         [dwV (list 'raster.dl.array-ops/segment-div-dwV
                                                    adjoint-sym Z n-nodes emb-dim n-heads eps)
                                          dZ (list 'raster.dl.array-ops/segment-div-dZ
                                                   adjoint-sym wV Z n-nodes emb-dim n-heads eps)])
                                 [dwV dZ nil nil nil nil]]))})

;; segment-div forward tangent (JVP, §13 A3) — quotient rule:
;;   d = dwV/(Z+eps) ⊕ (−out⊙dZ/(Z+eps))
;; The wV term is segment-div ITSELF on the tangent (linear in wV); the Z
;; term is the dedicated segment-div-jvp-dZ kernel above.
(tmpl/merge-into-template!
 'raster.dl.array-ops/segment-div
 {:jvp-fn
  (fn [ctx [wV Z n-nodes emb-dim n-heads eps] tangent-args _result-sym gensym-fn]
    (let [dwV (nth tangent-args 0 nil)
          dZ (nth tangent-args 1 nil)]
      (when-not (or dwV dZ)
        (throw (ex-info "segment-div jvp: no active tangent reached the call"
                        {:op 'raster.dl.array-ops/segment-div})))
      (let [[ctx terms]
            (if dwV
              (let [[ctx' s] (tmpl/bind-jvp-term ctx gensym-fn "jsdiv_wV"
                                                 (list 'raster.dl.array-ops/segment-div
                                                       dwV Z n-nodes emb-dim n-heads eps))]
                [ctx' [s]])
              [ctx []])
            [ctx terms]
            (if dZ
              (let [[ctx' s] (tmpl/bind-jvp-term ctx gensym-fn "jsdiv_Z"
                                                 (list 'raster.dl.array-ops/segment-div-jvp-dZ
                                                       wV dZ Z n-nodes emb-dim n-heads eps))]
                [ctx' (conj terms s)])
              [ctx terms])]
        (tmpl/sum-tangent-contribs ctx terms gensym-fn))))})

(tmpl/merge-into-template! 'raster.dl.array-ops/flat-embed-op
                           {:params '[values space-emb spaces state-emb states pos-emb
                                      We be n-vars emb-dim n-spaces n-states]
                            :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [values space-emb spaces state-emb states pos-emb
                                      We be n-vars emb-dim n-spaces n-states]
                                 _result-sym adjoint-sym gensym-fn]
                              (let [d-values (gensym-fn "d_values" (tmpl/grad-tag values))
                                    d-space-emb (gensym-fn "d_space_emb" (tmpl/grad-tag space-emb))
                                    d-state-emb (gensym-fn "d_state_emb" (tmpl/grad-tag state-emb))
                                    d-We (gensym-fn "d_We" (tmpl/grad-tag We))
                                    d-be (gensym-fn "d_be" (tmpl/grad-tag be))]
                                [(update ctx :bindings into
                                         [d-values (list 'raster.dl.array-ops/flat-embed-d-values
                                                         adjoint-sym We n-vars emb-dim)
                                          d-space-emb (list 'raster.dl.array-ops/flat-embed-d-space-emb
                                                            adjoint-sym spaces n-vars emb-dim n-spaces)
                                          d-state-emb (list 'raster.dl.array-ops/flat-embed-d-state-emb
                                                            adjoint-sym states n-vars emb-dim n-states)
                                          d-We (list 'raster.dl.array-ops/flat-embed-dWe
                                                     adjoint-sym values n-vars emb-dim)
                                          d-be (list 'raster.dl.array-ops/flat-embed-dbe
                                                     adjoint-sym n-vars emb-dim)])
                                 ;; [values space-emb spaces state-emb states pos-emb We be n-vars emb-dim n-spaces n-states]
                                 [d-values d-space-emb nil d-state-emb nil nil d-We d-be nil nil nil nil]]))})

(tmpl/merge-into-template! 'raster.dl.array-ops/dot-rows
                           {:params '[h W bias n-rows dim] :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [h W bias n-rows dim] _result-sym adjoint-sym gensym-fn]
                              (let [dh (gensym-fn "dh" (tmpl/grad-tag h))
                                    dW (gensym-fn "dW" (tmpl/grad-tag W))
                                    dbias (gensym-fn "dbias" (tmpl/grad-tag bias))]
                                [(update ctx :bindings into
                                         [dh (list 'raster.dl.array-ops/dot-rows-dh adjoint-sym W n-rows dim)
                                          dW (list 'raster.dl.array-ops/dot-rows-dW adjoint-sym h n-rows dim)
                                          dbias (list 'raster.dl.array-ops/dot-rows-dbias adjoint-sym n-rows)])
                                 [dh dW dbias nil nil]]))})

(tmpl/merge-into-template! 'raster.dl.array-ops/masked-mse-loss
                           {:params '[pred target states n] :result nil :adjoint 'dy
                            :grads-fn
                            (fn [ctx [pred target states n] _result-sym adjoint-sym gensym-fn]
                              (let [d-pred (gensym-fn "d_pred" (tmpl/grad-tag pred))]
                                [(update ctx :bindings into
                                         [d-pred (list 'raster.dl.array-ops/masked-mse-loss-backward
                                                       adjoint-sym pred target states n)])
                                 [d-pred nil nil nil]]))})
