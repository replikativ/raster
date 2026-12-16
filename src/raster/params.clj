(ns raster.params
  "User-facing API for HMap/HVec-parameterized deftms.

  Lets you write models with structured params:

      (defmodel mlp [w :- (Params (HMap :mandatory {:W1 (Param (Array double))
                                                    :b1 (Param (Array double))
                                                    :W2 (Param (Array double))
                                                    :b2 (Param (Array double))}))
                     x :- (Array double)] :- (Array double)
        (let [h (relu (linear x (:W1 w) (:b1 w)))]
          (linear h (:W2 w) (:b2 w))))

      ;; user-facing call:
      (mlp {:W1 ... :b1 ... :W2 ... :b2 ...} x)

      ;; compiled:
      (def fast (compile-aot #'mlp))
      (fast {:W1 ... ...} x)

  Internally, the macro pre-flattens the body so the HMap arg becomes a list of
  flat positional args (canonical sorted-key order). The walker, TC, bytecode
  emission, and lazy JIT path see no HMap — they see a flat-arg deftm. A
  user-facing wrapper handles flatten-on-call.

  The wrapper kind on each leaf — `(Param T)` vs `(Frozen T)` — is preserved in
  treedef metadata so AD and the optimizer can dispatch at runtime."
  (:refer-clojure :exclude [compile])
  (:require [raster.core]            ; deftm machinery: ensure-walked-body!, jit-walk-with-tc
            [raster.ad.reverse]      ; AD: resolve-deftm-var, grad-expr, value+grad
            [raster.arrays]
            [raster.compiler.core.params :as params]
            [raster.compiler.core.model :as model]
            [raster.compiler.core.params-flatten :as pf]
            [raster.compiler.pipeline :as pipeline]
            [raster.dl.optim :as optim]))

;; ----------------------------------------------------------------------
(declare gen-container-class! value+grad-positional
         alloc-zeros-like build-container)

(def model-meta-for model/model-meta-for)

;; Value-class container for a param bundle (used by compile-train-step)
;; ----------------------------------------------------------------------
;; A param tree's leaves are packed into ONE typed `defvalue` (a field per leaf),
;; so the compiled train step takes one container arg per role (w/m/v) instead of
;; N positional leaf params — dodging the JVM 255-arg method limit (≤254 leaves).
;; The container is also a GPU-explodable SoA. The loss itself stays POSITIONAL
;; (it is inlined via value+grad, so its N leaf params become locals, no wall);
;; only the top-level train step uses a container.

(defn- container-class-sym
  "Hash the ordered ABI to choose a candidate name. Verify the full
  signature and constructor identity before reusing that name."
  [fn-name arg leaves]
  (let [sig (mapv (juxt :sym :type) leaves)]
    (symbol (str (name fn-name) "__" (name arg) "__C"
                 (Integer/toUnsignedString (hash sig) 36)))))

;; ----------------------------------------------------------------------
;; defmodel macro
;; ----------------------------------------------------------------------

(defmacro defmodel
  "Define a deftm-style typed function whose params can include HMap/HVec
  trees. Body uses (:k m) / (get m :k) / (nth v i) for access; the macro
  pre-flattens the body so the underlying compiled function takes flat
  positional args. The user-facing var accepts the structured args and
  flattens at call time.

  Annotated map bindings also accept :keys, explicit keyword renaming and
  nested map bindings, e.g. [{:keys [x]} :- (HMap {:x Double})]. Runtime maps
  must match the declared closed tree, including its unreferenced leaves.

  See ns docstring for examples."
  {:arglists '([name [params...] :- RetType & body])}
  [fn-name & args]
  (model/expand-model fn-name args))

;; compile-aot for a defmodel var
;; ----------------------------------------------------------------------

(defn compile-aot
  "Compile a defmodel var. If the var has tree treedefs, compile the
  underlying flat deftm via pipeline/compile-aot and wrap with a flatten-shim
  matching the original structured args. Otherwise pass through."
  [model-var & opts]
  (let [m (meta model-var)]
    (if-let [flat-var (::flat-var m)]
      (let [compiled-flat (apply pipeline/compile-aot flat-var opts)]
        (model/compile-flatten-wrapper compiled-flat (::original-args m) (::treedefs m)))
      (apply pipeline/compile-aot model-var opts))))

;; ----------------------------------------------------------------------
;; Trainable-leaf extraction (for AD / optimizer interop)
;; ----------------------------------------------------------------------

(defn leaves-by-kind
  "Return a flat map of {path-key -> leaf-value} for leaves matching `kind`.
  spec is the tree type spec; value is a runtime tree.
  kind ∈ {:param :frozen :plain}."
  [kind spec value]
  (let [descs (pf/flatten-spec spec)
        vals  (pf/flatten-value spec value)]
    (into {}
          (keep (fn [[d v]]
                  (when (= kind (:kind d))
                    [(params/path-key (:path d)) v])))
          (map vector descs vals))))

(defn trainable-leaves
  "Flat {path-key -> array} of trainable (Param) leaves only."
  [spec value]
  (leaves-by-kind :param spec value))

(defn unflatten-by-kind
  "Inverse of `leaves-by-kind`: given a spec, the original full tree, and a
  flat map of {path-key -> updated-leaf-value} for one kind, return a new
  tree with those leaves replaced. Other-kind leaves pass through."
  [kind spec original-value updated-flat]
  (let [descs (pf/flatten-spec spec)
        vals  (pf/flatten-value spec original-value)
        new-vals (mapv (fn [d v]
                         (if (= kind (:kind d))
                           (get updated-flat (params/path-key (:path d)) v)
                           v))
                       descs vals)]
    (pf/unflatten-value spec new-vals)))

(defn value+grad
  "Like raster.ad.reverse/value+grad but works on a defmodel var.
  Returns a function that takes the same structured args as the model and
  produces [value grad-arg-1 grad-arg-2 ...] where tree args yield grad
  trees of the same shape as the input tree (one entry per leaf,
  including Frozen leaves whose grads are typically zero arrays).

  The returned function has the model's fixed arity and the same tree-shape and
  identity-alias validation as forward invocation. For non-tree args, the grad
  is the raw flat output from value+grad."
  [model-var]
  (let [m            (meta model-var)
        flat-var     (or (::flat-var m) (throw (ex-info "Not a defmodel var" {:var model-var})))
        treedefs     (::treedefs m)
        original-args (::original-args m)]
    (value+grad-positional model-var m flat-var treedefs original-args)))

(defn- value+grad-positional
  [model-var m flat-var treedefs original-args]
  (let [;; Avoid hard-required dependency on ad.reverse at namespace load
        vg           (raster.ad.reverse/value+grad flat-var)]
    (model/compile-flatten-wrapper
     (fn [& flat]
       (let [flat-out (apply vg flat)
             value    (first flat-out)
             flat-grads (rest flat-out)]
         ;; Walk arg list in lockstep with flat-grads, restructuring tree grads
         (loop [args original-args
                flat-grads flat-grads
                out  (transient [value])]
           (if-let [a (first args)]
             (if-let [td (get treedefs a)]
               (let [n (count (:leaves td))
                     arg-grads (take n flat-grads)
                     rest-flat (drop n flat-grads)
                     structured (pf/unflatten-value (:spec td) (vec arg-grads))]
                 (recur (rest args) rest-flat (conj! out structured)))
               (recur (rest args) (rest flat-grads) (conj! out (first flat-grads))))
             (persistent! out)))))
     original-args treedefs)))

(defn strip-leaf-wrappers
  "Walk a tree spec and remove Param/Frozen wrappers from every leaf,
  preserving HMap/HVec structure. Used to derive m/v specs from a weights
  spec — optimizer-state arrays don't carry trainability semantics."
  [spec]
  (cond
    (pf/hmap-spec? spec)
    (list 'HMap :mandatory
          (into {} (map (fn [[k t]] [k (strip-leaf-wrappers t)]))
                (pf/hmap-mandatory spec)))

    (pf/hvec-spec? spec)
    (list 'HVec (mapv strip-leaf-wrappers (pf/hvec-elems spec)))

    :else
    (params/inner-type spec)))

(defn- alloc-zeros-like
  "Return a zeroed array of the same dtype + length as `arr`."
  [arr]
  (let [n (alength arr)]
    (cond
      (instance? (Class/forName "[D") arr) (double-array n)
      (instance? (Class/forName "[F") arr) (float-array n)
      :else (double-array n))))

(defn init-adam-state
  "Allocate parallel m and v trees matching the structure of `weights`.
  At every leaf position (regardless of Param/Frozen), allocate a zero array
  of the same dtype and length. Returns {:m <m-tree> :v <v-tree>}.

  Frozen-leaf entries are wasted (the train step never reads them) but the
  shape parallelism keeps pre-flatten and the canonical leaf order trivial."
  [spec weights]
  (let [descs (pf/flatten-spec spec)
        flat  (pf/flatten-value spec weights)
        m-flat (mapv (fn [_ v] (alloc-zeros-like v)) descs flat)
        v-flat (mapv (fn [_ v] (alloc-zeros-like v)) descs flat)]
    {:m (pf/unflatten-value spec m-flat)
     :v (pf/unflatten-value spec v-flat)}))

;; ----------------------------------------------------------------------
;; compile-train-step
;; ----------------------------------------------------------------------

(defn- leaf->arr-tag
  "Array dispatch tag (doubles/floats/longs/ints) for a leaf's `:type`, or nil."
  [l]
  (let [t (:type l)]
    (when (and (sequential? t) (= 'Array (first t)))
      (case (second t) double 'doubles, float 'floats, long 'longs, int 'ints, nil))))

(defn- gen-train-step-body-container
  "Synthesize the train-step body for the VALUE-CLASS CONTAINER parameter model.
  w/m/v arrive as ONE typed `defvalue` container each (a field per leaf), so the
  compiled method takes 3 args instead of 3N positional leaf params — dodging the
  JVM 255-arg method limit (good up to 254 leaves; beyond that nest containers or
  use a flat buffer). Each leaf is read with a TYPED field access `(.leaf v)`
  (direct unboxed array fetch, no checkcast) — OUTSIDE the differentiated region,
  so no AD is needed for it. value+grad runs on the unchanged POSITIONAL loss
  (no container↔container bridging), then per-Param clip+optimizer steps mutate
  the leaf arrays in place (kept alive by the DCE alias-liveness fix). The same
  container is an SoA the GPU backend explodes into per-field array kernel args."
  [loss-flat-var loss-args weights-arg leaves optimizer]
  ;; Fail loud if the weights arg is missing from the loss signature: the
  ;; in-place splice below relies on locating its slot, and without it the
  ;; value+grad args would silently rotate (the block-loss miscompile).
  (when-not (some #(= % weights-arg) loss-args)
    (throw (ex-info "compile-train-step: weights arg not found in loss args"
                    {:weights-arg weights-arg :loss-args loss-args})))
  (let [fld   (fn [cont l] (list (symbol (str "." (:sym l))) cont))
        ;; Unpack ALL leaves from w-cont (typed field access; canonical order =
        ;; loss-flat positional arg order). Bind each to its leaf sym.
        w-syms  (mapv :sym leaves)
        unpacks (vec (mapcat (fn [l] [(:sym l) (fld 'w-cont l)]) leaves))
        ;; value+grad is POSITIONAL: its args must line up with the --flat var's
        ;; parameter order. prepare-deftm-shape expands the weights tree arg
        ;; IN PLACE (the leaves replace `weights-arg` at its original position;
        ;; every other arg keeps its slot). So splice w-syms where weights-arg
        ;; sits — do NOT append them first. Appending weights-first rotates the
        ;; param↔arg zip in inline-value+grad-call whenever the weights arg is
        ;; not the leading parameter (e.g. block-loss takes `x` before `layer`),
        ;; mis-pairing every param up to that slot — a silent-miscompile that
        ;; surfaced as an rms-norm gain (weight) being read from the WRONG norm.
        vg-args (vec (mapcat (fn [a] (if (= a weights-arg) w-syms [a])) loss-args))
        vg-call `((raster.ad.reverse/value+grad
                   (var ~(symbol (str (.ns ^clojure.lang.Var loss-flat-var))
                                 (str (.sym ^clojure.lang.Var loss-flat-var)))))
                  ~@vg-args)
        ;; value+grad returns [loss g0 g1 ...] where gk is the gradient of the
        ;; flat param at position k — so a leaf's gradient slot is (inc <its
        ;; index in vg-args>), NOT (inc <its index among leaves>). These differ
        ;; exactly when non-weight args precede the leaves (the block-loss case).
        leaf->slot (into {} (map-indexed (fn [k s] [s (inc k)]) vg-args))
        ;; Per-Param leaf: grad d__i (tagged so f32/f64 dispatch is correct),
        ;; clip, optimizer step in place; m/v read from their containers by field.
        param-pairs (keep-indexed (fn [i l] (when (= :param (:kind l)) [i l])) leaves)
        d-sym  (fn [i l] (let [t (leaf->arr-tag l) s (symbol (str "d__" i))]
                           (if t (with-meta s {:tag t}) s)))
        grad-binds (vec (mapcat (fn [[i l]] [(d-sym i l) `(clojure.core/nth ~'__vg-out ~(leaf->slot (:sym l)))])
                                param-pairs))
        clip-effs  (map (fn [[i l]] `(raster.dl.optim/clip-grad-norm!
                                      ~(d-sym i l) (raster.arrays/alength ~(:sym l)) ~'max-grad-norm))
                        param-pairs)
        opt-effs   (case optimizer
                     :adam (map (fn [[i l]] `(raster.dl.optim/adam-step!
                                              ~(:sym l) ~(d-sym i l) ~(fld 'm-cont l) ~(fld 'v-cont l)
                                              (raster.arrays/alength ~(:sym l))
                                              (raster.numeric/oftype ~(:sym l) ~'lr)
                                              (raster.numeric/oftype ~(:sym l) ~'beta1)
                                              (raster.numeric/oftype ~(:sym l) ~'beta2)
                                              (raster.numeric/oftype ~(:sym l) ~'eps) ~'adam-t))
                                param-pairs)
                     :sgd  (map (fn [[i l]] `(raster.dl.optim/sgd-step!
                                              ~(:sym l) ~(d-sym i l) (raster.arrays/alength ~(:sym l))
                                              (raster.numeric/oftype ~(:sym l) ~'lr)))
                                param-pairs))]
    `(~'let [~@unpacks
             ~'__vg-out ~vg-call
             ~'loss (clojure.core/nth ~'__vg-out 0)
             ~@grad-binds]
            ~@clip-effs
            ~@opt-effs
            ~'loss)))

(defn- ensure-train-step-deps! []
  ;; The synthesized train-step body uses fully-qualified raster.dl.optim and
  ;; raster.arrays calls; the eval'd defmodel needs these namespaces loaded.
  (require 'raster.dl.optim 'raster.arrays 'raster.ad.reverse))

(defn compile-train-step
  "Build a fused training-step compiled function from a defmodel loss var.

  Options:
    :optimizer  — :adam (default) or :sgd

  Adam returns:
    {:train-fn   IFn (weights, m, v, ...data..., max-grad-norm, lr, beta1, beta2, eps, adam-t)
     :init-state (fn [weights] -> {:m <m-tree> :v <v-tree>})
     :var        underlying defmodel var
     :spec       weights tree spec}

  SGD returns:
    {:train-fn   IFn (weights, ...data..., max-grad-norm, lr)
     :init-state (fn [_] nil)        ;; SGD has no per-Param state
     :var        underlying defmodel var
     :spec       weights tree spec}

  The synthesized body is evaluated as a defmodel inside raster.params, so the
  pre-flatten pass converts all (:k w) / (:k m) / (:k v) accesses to flat args
  and compile-aot fuses value+grad with the per-leaf optimizer updates."
  ([loss-var] (compile-train-step loss-var {}))
  ([loss-var {:keys [optimizer target-device dtype] :or {optimizer :adam}}]
   (ensure-train-step-deps!)
   (when-not (#{:adam :sgd} optimizer)
     (throw (ex-info "Unknown optimizer (expected :adam or :sgd)"
                     {:optimizer optimizer})))
   (let [m-meta        (meta loss-var)
         treedefs      (or (::treedefs m-meta)
                           (throw (ex-info "Not a defmodel var" {:var loss-var})))
         original-args (::original-args m-meta)
         arg-anns      (::arg-annotations m-meta)
         flat-var      (::flat-var m-meta)
         ;; Assume the FIRST tree arg is the weights — common case.
         [w-arg w-td]  (first treedefs)
         spec          (:spec w-td)
         leaves        (:leaves w-td)
         m-spec        (strip-leaf-wrappers spec)
         ;; Build the train-step's arg vector: [w (m v)? ...non-tree-args... +hyperparams]
         non-tree      (vec (keep (fn [[a ann]] (when (not (pf/tree-arg? ann)) [a ann]))
                                  (map vector original-args arg-anns)))
         ;; Optimizer in the name disambiguates overloads when the same loss
         ;; var is compiled under both :adam and :sgd (compile-aot otherwise
         ;; sees two same-name dispatch entries with different arities).
         train-name    (symbol (str (.sym loss-var) "--train-step-" (name optimizer)))
         ;; CONTAINER model: generate a typed `defvalue` (one field per leaf) and
         ;; take w/m/v as ONE container arg each — 3 args, not 3N positional leaf
         ;; params — so no JVM 255-arg wall (good up to 254 leaves; beyond that
         ;; nest containers or use a flat buffer). Field access is typed; value+grad
         ;; runs on the positional loss; the user-facing train-fn builds the
         ;; containers from the param TREES (call contract unchanged). The same
         ;; container is a GPU-explodable SoA (per-field array kernel args).
         target-ns     (.ns ^clojure.lang.Var loss-var)
         cont-sym      (container-class-sym train-name w-arg leaves)
         cinfo         (gen-container-class! cont-sym leaves target-ns)
         body          (gen-train-step-body-container flat-var original-args w-arg leaves optimizer)
         param-vec     (vec (concat
                             ['w-cont :- cont-sym]
                             (when (= optimizer :adam)
                               ['m-cont :- cont-sym
                                'v-cont :- cont-sym])
                             (mapcat (fn [[a ann]] [a :- ann]) non-tree)
                             ['max-grad-norm :- 'Double
                              'lr            :- 'Double]
                             (when (= optimizer :adam)
                               ['beta1  :- 'Double
                                'beta2  :- 'Double
                                'eps    :- 'Double
                                'adam-t :- 'Long])))
         form          `(raster.core/deftm ~train-name ~param-vec :- ~'Double
                          ~body)
         train-var     (binding [*ns* target-ns]
                         (eval form)
                         (find-var (symbol (str (.name target-ns)) (str train-name))))
         ;; Thread :target-device / :dtype so the fused forward+backward+optimizer
         ;; step can be lowered to a GPU program (D2). The container is a
         ;; GPU-explodable SoA (per-field array kernel args); at :dtype :float the
         ;; (All [T]) kernels monomorphize to float for the device.
         compiled      (apply pipeline/compile-aot train-var
                              (concat (when target-device [:target-device target-device])
                                      (when dtype [:dtype dtype])))
         mk            (fn [s tree] (build-container cinfo s tree))
         train-fn      (case optimizer
                         :adam (fn [w m v & rest-args]
                                 (apply compiled (mk spec w) (mk m-spec m) (mk m-spec v) rest-args))
                         :sgd  (fn [w & rest-args]
                                 (apply compiled (mk spec w) rest-args)))]
     {:train-fn   train-fn
      :init-state (case optimizer
                    :adam (fn [weights] (init-adam-state spec weights))
                    :sgd  (fn [_] nil))
      :var        train-var
      :spec       spec
      :optimizer  optimizer})))

;; ----------------------------------------------------------------------
;; Value-class container for tree params (replaces positional-arg splicing)
;; ----------------------------------------------------------------------
;; A tree arg's leaves are packed into ONE typed value-class container instead
;; of N positional flat params — removing the JVM/Clojure ~200-arg ceiling.
;; Each leaf becomes a TYPED field (double[]/float[]/long[]...), so access via
;; (.-<leaf-sym> container) returns the original array type (no Object boxing,
;; no checkcast). On Valhalla this is a real value class (defvalue); otherwise
;; defvalue falls back to a defrecord. The container holds the leaf-array
;; REFERENCES, so it is built once and reused across training steps (the
;; optimizer mutates the arrays in place).

(defonce ^:private container-definition-lock (Object.))

(defn gen-container-class!
  "Use the defining namespace's live factory as the cache. Only a matching
  signature, class and constructor implementation can serve another request."
  [class-sym leaves source-ns]
  (let [factory-sym (symbol (str "->" class-sym))
        signature (mapv (juxt :sym :type) leaves)]
    (locking container-definition-lock
      (when-not (or (ns-resolve source-ns factory-sym) (ns-resolve source-ns class-sym))
        (let [fields (vec (mapcat (fn [[sym type]] [sym :- type]) signature))]
          (binding [*ns* source-ns]
            (eval (list 'raster.core/defvalue class-sym fields)))
          (alter-meta! (ns-resolve source-ns factory-sym) assoc ::signature signature)))
      (let [v (ns-resolve source-ns factory-sym)
            m (meta v)
            {:keys [class implementation]} (:raster.core/value-constructor m)]
        (when-not (and (var? v) (identical? source-ns (:ns m))
                       (= signature (::signature m))
                       (class? class) (identical? class (ns-resolve source-ns class-sym))
                       (identical? implementation @v))
          (throw (ex-info "Packed parameter class conflicts with the requested layout"
                          {:reason :container-layout-conflict :class class-sym
                           :expected signature :existing (::signature m)})))
        {:class-sym class-sym :factory implementation
         :field-syms (mapv :sym leaves) :leaves (vec leaves)}))))

(defn build-container
  "Build a container instance from a runtime tree value, by flattening the
  value to its canonical leaves and calling the generated factory. Leaf order
  matches the value class' field order (both are the treedef canonical order)."
  [{:keys [factory]} spec value]
  (pf/assert-tree-shape! spec value)
  (pf/assert-no-identity-collisions! spec value)
  (apply factory (pf/flatten-value spec value)))

(defn model-treedef
  "Look up the treedef for a defmodel var's first tree arg.
  If multiple tree args, returns the first; for arg-name access use
  (-> (meta v) ::treedefs (get arg-name))."
  [model-var]
  (let [tds (-> model-var meta ::treedefs)]
    (when (seq tds)
      (val (first tds)))))
