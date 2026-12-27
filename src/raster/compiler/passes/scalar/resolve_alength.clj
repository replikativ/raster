(ns raster.compiler.passes.scalar.resolve-alength
  "Pre-mem-merge normalization: resolve (alength hoistable-buf) to the
  original allocation size expression.

  After buffer-fuse, hoistable buffers have known allocation sizes:
    buf = (double-array size-expr)
  Into-variant calls return the buffer they write into:
    result = (dense-into! W x b buf)  ;; result aliases buf

  Downstream code may use (alength result) to determine iteration counts.
  If mem-merge later resizes the physical buffer, (alength result) would
  return the wrong value. This pass resolves such alength calls to the
  original size-expr, decoupling iteration counts from physical buffer
  sizes. A size that may give another number or have an effect when it is
  evaluated again is not copied.

  This is semantics-preserving: (alength (double-array k)) == k by
  definition. We're just making this explicit via partial evaluation."
  (:require [raster.compiler.core.op-descriptor :as descriptor]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.util :as util]
            [raster.compiler.ir.form :as form]
            [raster.compiler.passes.scalar.effects :as effects]))

;; ================================================================
;; Allocation detection
;; ================================================================

(defn- alloc-size
  "The length of the array that an allocation bound to `sym` makes, as a `long`
  that has the same number wherever it is written. The compiler makes a hoistable
  buffer with its size. nil for any other expression, and for an allocation whose
  size is not evaluated a second time: mem-merge does not resize that one."
  [sym expr tags]
  (let [size (effects/allocated-length expr tags)
        [argument & more] (when (descriptor/alloc-op? (form/effective-op expr)) (form/effective-args expr))]
    (cond (and size (= 'int (effects/integer-tag size tags))) (list 'clojure.core/long size)
          size size
          (and (:raster.buffer/hoistable (meta sym)) (nil? more) (symbol? argument)
               (nil? (or (types/sym-type-tag argument) (get tags argument))))
          argument)))

;; ================================================================
;; Alias tracking
;; ================================================================

(defn- alength-call?
  "Is expr an alength call? Recognizes:
   - (alength x), (clojure.core/alength x), (raster.arrays/alength x)
   - (.invk raster.arrays/alength_m_*-impl x) — walker devirtualized form
   - (long (alength x)) — walker-wrapped form
   Returns the target symbol or nil."
  [expr]
  (when (seq? expr)
    (cond
      ;; Direct: (alength x) / (clojure.core/alength x) / (raster.arrays/alength x)
      (and (descriptor/alength-op? (first expr))
           (= 2 (count expr))
           (symbol? (second expr)))
      (second expr)

      ;; Devirtualized: (.invk raster.arrays/alength_m_*-impl x)
      (and (= '.invk (first expr))
           (= 3 (count expr))
           (symbol? (second expr))
           (let [s (str (second expr))]
             (and (.contains s "alength_m_")
                  (.endsWith s "-impl")))
           (symbol? (nth expr 2)))
      (nth expr 2)

      ;; Wrapped: (long (alength x)) — recurse
      (and (= 'long (first expr))
           (= 2 (count expr))
           (seq? (second expr)))
      (alength-call? (second expr))

      :else nil)))

(defn- resolve-alength-in-expr
  "Replace (alength sym) with resolved size in a single expression.
  size-map: {sym → size-expr} for all syms with known logical sizes."
  [expr size-map]
  (cond
    ;; Direct alength call on a known sym
    (alength-call? expr)
    (let [target (alength-call? expr)]
      (if-let [size (get size-map target)]
        size
        expr))

    ;; quote is opaque — never resolve inside quoted data
    (and (seq? expr) (= 'quote (first expr))) expr

    (seq? expr)
    ;; A nested binder (let*/loop*/dotimes/fn*/par/...) that SHADOWS a size-map
    ;; name must have that name removed from the map for its inits+body — else
    ;; `(alength shadowed-buf)` inside wrongly resolves to the OUTER alloc size.
    ;; Outer exprs (e.g. a dotimes bound) still see the full map.
    (if-let [{:keys [scopes outer rebuild]} (form/scope-info expr)]
      (rebuild (mapv (fn [{:keys [binders inits body]}]
                       (let [m (apply dissoc size-map (filter symbol? binders))]
                         {:binders binders
                          :inits (mapv #(resolve-alength-in-expr % m) inits)
                          :body  (mapv #(resolve-alength-in-expr % m) body)}))
                     scopes)
               (mapv #(resolve-alength-in-expr % size-map) outer))
      ;; non-binder seq — recurse into all children
      (util/remake-from expr (map #(resolve-alength-in-expr % size-map) expr)))

    :else expr))

(defn- returned-names
  "The names whose values `expression` returns, [nil] for one that returns
  anything else. A branch that jumps or throws returns none."
  [expression]
  (if-not (seq? expression)
    [(when (symbol? expression) expression)]
    (let [[head & arguments] expression]
      (cond (or (form/binding-form? expression) (form/loop-head? head))
            (let [bound (set (take-nth 2 (first arguments)))]
              (map #(when-not (bound %) %) (returned-names (last arguments))))
            (= 'if head) (if (= 3 (count arguments)) (mapcat returned-names (rest arguments)) [nil])
            (contains? '#{recur throw} head) []
            :else [nil]))))

;; ================================================================
;; Main pass
;; ================================================================

(defn resolve-alength-pass
  "Resolve (alength hoistable-buf) to the original allocation size.

  Walks let* bindings forward:
  1. For each hoistable alloc `buf = (double-array size-expr)`, record {buf → size-expr}
  2. For each binding `result = (f ... buf ...)` where buf is a hoistable alloc,
     record {result → size-expr} (result aliases buf via into-variant pattern)
  3. Replace all (alength sym) where sym is in the size-map with the size-expr

  `tags` has the dispatch tags of the free names.

  Returns {:form new-form :stats {:resolved N}}"
  ([form] (resolve-alength-pass form {}))
  ([form tags]
  (if-not (and (seq? form) (form/binding-form? form))
    {:form form :stats {:resolved 0}}
    (let [[let-sym bindings-vec & body-exprs] form
          pairs (vec (partition 2 bindings-vec))
          ;; Forward pass: build size map and rewrite simultaneously
          size-map (atom {})
          tags (into (or tags {}) (keep (fn [[sym]] (when-let [tag (types/sym-type-tag sym)] [sym tag]))) pairs)
          resolved-count (atom 0)

          new-pairs
          (mapv
           (fn [[sym init]]
              ;; First, resolve any alength calls in this binding's init expr
             (let [init' (resolve-alength-in-expr init @size-map)
                   resolved? (not= init init')]
               (when resolved?
                 (swap! resolved-count inc))

                ;; Track ALL allocations — not just hoistable ones.
                ;; mem-merge can resize any buffer, so all alength calls on
                ;; locally-allocated arrays must be resolved to the original
                ;; size expression before mem-merge runs.
               (when-let [size (alloc-size sym init' tags)]
                 (swap! size-map assoc sym size))

                ;; Track aliases: sym = known-size-sym (direct alias).
                ;; Check size-map to handle transitive alias chains like
                ;; d_out = dx__5 = dx (alloc).
               (when (and (symbol? init')
                          (contains? @size-map init'))
                 (when-let [size (get @size-map init')]
                   (swap! size-map assoc sym size)))

                ;; Track call-through aliases: sym = (f ... out-buf ...) where an
                ;; into-variant writes into and RETURNS one of its argument
                ;; buffers, so (alength sym) must resolve to that buffer's logical
                ;; size before mem-merge resizes it.
                ;;
                ;; Identify the output buffer AUTHORITATIVELY from the op-descriptor
                ;; buffer-semantics (:in-place-arg) — never by guessing "the last
                ;; hoistable argument". That heuristic mis-identified the DY *input*
                ;; as the output for into-variants like conv2d-backward-db-into!
                ;; [dy db ...] (whose output db is arg 1, and is often allocated
                ;; out-of-scope so it is the only NON-tracked buffer). It then
                ;; aliased (alength result) to the wrong, larger input buffer,
                ;; overrunning every later reduce/scale loop bound — a runtime OOB
                ;; when the mis-aliased buffer is larger, and a SILENT wrong-count
                ;; miscompile when it is smaller or equal.
                ;;
                ;; SAFE FALLBACK: only pure into-variants (:allocates? false with a
                ;; concrete :in-place-arg) alias, and only when that arg's size is
                ;; already known. Otherwise DO NOT alias — leaving (alength result)
                ;; intact returns the true runtime length, which is always correct
                ;; (the aliased buffer, if any, is then not a mem-merge target).
               (when (and (not (contains? @size-map sym))
                          (form/call-form? init'))
                 (when-let [[bs _] (descriptor/resolve-buffer-semantics
                                    (form/effective-op init'))]
                   (when (and (not (:allocates? bs)) (:in-place-arg bs))
                     (let [args    (vec (form/effective-args init'))
                           out-idx (:in-place-arg bs)
                           out-arg (when (< out-idx (count args)) (nth args out-idx))]
                       (when (and (symbol? out-arg) (contains? @size-map out-arg))
                         (swap! size-map assoc sym (get @size-map out-arg)))))))

                ;; Track loop/let return aliases: sym = (let* [...] (loop* [...]
                ;; (if ... (recur ...) buf))). When the expanded par/map! loop
                ;; returns the output buffer, sym aliases that buffer. Buffers that
                ;; different branches return have to have one size.
                ;; Skip if sym already has a known size to avoid overwriting.
               (when (and (not (contains? @size-map sym))
                          (seq? init'))
                 (let [sizes (set (map @size-map (returned-names init')))]
                   (when (and (= 1 (count sizes)) (first sizes))
                     (swap! size-map assoc sym (first sizes)))))

               [sym init']))
           pairs)

          ;; Resolve alength in body expressions
          new-body (mapv #(resolve-alength-in-expr % @size-map) body-exprs)
          body-resolved? (not= (vec body-exprs) new-body)
          _ (when body-resolved? (swap! resolved-count inc))

          new-bindings (vec (mapcat identity new-pairs))]
      {:form (list* let-sym new-bindings new-body)
       :stats {:resolved @resolved-count}}))))
