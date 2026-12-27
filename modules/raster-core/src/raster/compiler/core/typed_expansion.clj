(ns raster.compiler.core.typed-expansion
  "Source forms as nodes of a typed program, one level at a time. Every form is
  expanded once: its node is made at the first check and kept.

  Macros of the closed core are nodes of their own:

    ::kept        `:kept`, the macro's name, `:scopes`, the parts that bind
                  the names `:binders`, `:outer`, the parts evaluated around it, and
                  `:rebuild`, which makes its form from both
    ::scope       `:params`, the names bound, and `:bodies`
    ::as-written  a form that is not looked into"
  (:require [typed.clj.analyzer :as jana]
            [typed.cljc.analyzer :as ana]
            [typed.cljc.analyzer.passes.uniquify :as uniquify]
            [typed.cljc.checker.lex-env :as lex]
            [raster.compiler.core.literal-rule :as rule]
            [raster.compiler.core.macroexpand :as mex]
            [raster.compiler.core.typed-nodes :as nodes]
            [raster.compiler.core.util :as util]
            [raster.compiler.ir.contract :as contract])
  (:import [java.util IdentityHashMap]))

(defn once
  "What `make` gives for a node, made once in a check."
  [node opts make]
  (let [^IdentityHashMap made (::made opts)]
    (or (.get made node)
        (let [out (make)] (.put made node out) out))))

;; ================================================================
;; Names and macros
;; ================================================================

(defn local
  "The binding that a lexical name of the source stands for at `env`."
  [name env]
  (uniquify/normalize name env))

(defn- local-tag
  "The tag Clojure's compiler knows a lexical name by, as a symbol: its hint,
  else that of its value. A form is expanded once, so what this tells is no
  matter of a later check."
  [name {:keys [locals] :as env} opts]
  (let [hint (:tag (meta (:form (get locals name))))
        k (some-> (lex/lookup-local (local name env) opts) (nodes/kind-of opts))
        tag (or (rule/held-carrier k) (:tag k))
        c (some-> tag rule/tag-class)]
    (cond (symbol? hint) hint
          (nil? c) nil
          (or (.isPrimitive c) (.isArray c)) tag
          :else (symbol (.getName c)))))

(defn- expand
  "What a macro returns for a form, nil where it refuses it. It sees the
  lexical names and their types in `&env`."
  [v form {:keys [locals] :as env} opts]
  (try
    (let [binding (fn [[s {:keys [local]}]]
                    [s (clojure.lang.Compiler$LocalBinding. 0 s (local-tag s env opts) nil (= :arg local) nil)])
          out (apply @v form (not-empty (into {} (map binding) locals)) (rest form))]
      (when-not (identical? out form)
        [(cond-> out (instance? clojure.lang.IObj out) (vary-meta merge (meta form)))]))
    (catch Exception e (util/rethrow-compiler-invariant! e) nil)
    (catch AssertionError _ nil)))

;; ================================================================
;; Forms that stay
;; ================================================================

(defn- as-written
  "The node of a form that is not looked into. `op` names one that is not
  known, which is noted."
  ([form env] (as-written form env nil))
  ([form env op] {:op ::as-written :form form :env env ::unknown op :children []}))

(defn- region [locals results] (list 'let* (vec locals) (vec results)))

(defn- region-scopes
  "The scopes of the two array forms whose parts see different names, as
  `macroexpand/kept-form` describes the others. nil for other forms."
  [op [head outputs & more :as form]]
  (let [out (fn [& parts] (with-meta (list* head outputs parts) (meta form)))
        bounds (fn [segments forms] (mapv #(assoc %1 1 %2) segments forms))]
    (case op
      raster.par/product-reduce!
      (let [[components segments i bound locals results parameters combine-locals combined algebra] more
            indices (into [i] (map first) segments)]
        {:scopes [{:binders (into indices (map first) components) :body [(region locals results)]}
                  {:binders (into indices cat parameters) :body [(region combine-locals combined)]}]
         :outer (vec (concat (map second components) (map second segments) [bound]))
         :rebuild (fn [[{[[_ locals results]] :body} {[[_ combine-locals combined]] :body}] outer]
                    (let [[seeds outer] (split-at (count components) outer)]
                      (out (bounds components seeds) (bounds segments (butlast outer)) i (last outer)
                           locals results parameters combine-locals combined algebra)))})
      raster.par/segmented-fold-map!
      (let [[segments i extent folds results] more
            seen (vec (reductions conj (into [i] (map first) segments) (map first folds)))]
        {:scopes (conj (vec (mapcat (fn [[_ _ _ extent step] before after]
                                      [{:binders before :body [extent]} {:binders after :body [step]}])
                                    folds seen (rest seen)))
                       {:binders (peek seen) :body results})
         :outer (vec (concat (map second folds) (map second segments) [extent]))
         :rebuild (fn [scopes outer]
                    (let [[identities outer] (split-at (count folds) outer)
                          bodies (map :body scopes)]
                      (out (bounds segments (butlast outer)) i (last outer)
                           (mapv (fn [fold identity [[extent] [step]]] (assoc fold 1 identity 3 extent 4 step))
                                 folds identities (partition 2 bodies))
                           (last bodies))))})
      nil)))

(defn- resolved-names
  "`form` expanded, with the names of Vars qualified. `bound` are lexical names."
  [form bound]
  (let [expanded (mex/macroexpand-all-preserving form #(or (contains? bound %) (mex/core-skip-head? %)))
        qualified (fn [s] (let [v (when-not (contains? bound s) (mex/resolve-head *ns* s))]
                            (when (and (var? v) (not (:macro (meta v)))) (symbol v))))]
    (util/subst-syms (into {} (keep #(some->> (qualified %) (vector %))) (filter symbol? (tree-seq coll? seq expanded)))
                     expanded
                     (fn [names s] (if-let [v (names s)] (with-meta v (meta s)) s)))))

(defn decoded
  "A contraction whose body reads the arrays of its `:decode` through these
  expressions, in which `x` is the element read. They become part of the body
  before it is typed. `bound` are the lexical names around the form."
  [[head output free contracted body & options :as form] bound]
  (let [{:keys [decode]} (apply hash-map options)
        bound (into (set bound) (map first) (concat free contracted))]
    (with-meta (list* head output free contracted
                      (contract/apply-load-transforms (resolved-names body bound)
                                                      (update-vals decode #(resolved-names % (conj bound 'x))))
                      (mapcat identity (remove (comp #{:decode} first) (partition 2 options))))
      (meta form))))

(def ^:private effects
  "The forms whose bodies are evaluated for their effects."
  '#{dotimes raster.par/map-void!})

(defn- kept-node [{:keys [op scope]} form env opts]
  (let [{:keys [scopes outer rebuild]} (or (region-scopes op form) scope)
        env (assoc env :context :ctx/expr)
        ;; The parts of an `ftm` are those of a function, which `recur` may call.
        function (when (= 'ftm op) (cons 'fn* (take-while (complement vector?) (rest form))))
        names (fn [{:keys [binders body]}]
                (ana/unanalyzed (if function (concat function [binders] body) (list 'fn* (vec binders) nil)) env opts))]
    {:op ::kept :kept op :form form :env env
     :scopes (mapv names scopes)
     :binders (mapv :binders scopes)
     :bodies (mapv :body scopes)
     :outer (mapv #(ana/unanalyzed % env opts) outer)
     :rebuild (fn [bodies outer] (rebuild (mapv #(assoc %1 :body (vec %2)) scopes bodies) (vec outer)))
     :children [:scopes :outer]}))

(defn- reify-node
  "`reify*` without the class the analyzer would define for it."
  [[_ _ & methods :as form] env opts]
  {:op :reify :form form :env env :children [:methods]
   :methods (mapv #(jana/analyze-method-impls % (assoc env :this 'java.lang.Object) opts) methods)})

;; ================================================================
;; Analysis
;; ================================================================

(defn- special [[head :as form] env opts]
  (cond (not (mex/well-formed? form)) (as-written form env)
        ('#{def deftype* clojure.core/import* catch finally &} head) (as-written form env head)
        (= 'reify* head) (reify-node form env opts)
        :else (jana/parse form env opts)))

(defn- host
  "The node of a call in the short syntax for host members, nil for others."
  [[head & args :as form] env opts]
  (when (and (symbol? head) (not (contains? (:locals env) head)))
    (let [long-form (jana/desugar-host-expr form env opts)
          [_ target member] long-form]
      (cond (identical? form long-form) nil
            (and (nil? target) (empty? args)) nil
            ;; Field syntax takes no operands.
            (and (seq? member) (.startsWith (name (first member)) "-")) (as-written form env)
            :else (assoc (special long-form env opts) ::written form)))))

(defn- analyze-seq [form env opts]
  (let [head (first form)
        kept (mex/kept-form form *ns* (:locals env))
        v (when-not (contains? (:locals env) head) (mex/resolve-head *ns* head))]
    (cond
      (and (symbol? head) (special-symbol? head)) (special form env opts)
      (and (:scope kept) (= 'raster.par/contract (:op kept)) (some #{:decode} (take-nth 2 (drop 5 form))))
      (analyze-seq (decoded form (keys (:locals env))) env opts)
      (:scope kept) (kept-node kept form env opts)
      kept (as-written form env (:op kept))
      (and (var? v) (:macro (meta v)))
      (if-let [[out] (expand v form env opts)]
        (ana/unanalyzed out env opts)
        (as-written form env (symbol v)))
      :else (or (host form env opts) (jana/parse form env opts)))))

(defn analyzed
  "The node of an expression, one level deep. One the analyzer refuses is a
  failure and stays as written."
  [{:keys [form env op] :as expr} opts]
  (once expr opts
        #(let [node (try (cond (not= :unanalyzed op) expr
                               (and (seq? form) (seq form)) (analyze-seq form env opts)
                               :else (ana/analyze-form form env opts))
                         (catch clojure.lang.ExceptionInfo e (assoc (as-written form env) ::refused e)))]
           (if (= :unanalyzed (:op node))
             (analyzed node opts)
             (ana/run-pre-passes node opts)))))

(defn parameter-vectors
  "The parameter vectors of a `fn*` form, one for each arity."
  [form]
  (let [[arity :as arities] (remove symbol? (rest form))]
    (if (vector? arity) [arity] (map first arities))))

(defn scope
  "The scope i of a kept form, with its names and bodies as nodes."
  [{:keys [kept scopes bodies]} i opts]
  (let [method (analyzed (first (:methods (analyzed (nth scopes i) opts))) opts)]
    (once method opts
          #(let [params (mapv (fn [p] (analyzed p opts)) (:params method))
                 env (:env (:body method))
                 forms (nth bodies i)
                 body (fn [j form]
                        (let [value? (and (not (effects kept))
                                          (or (not= 'raster.core/muladd kept) (= (inc j) (count forms))))]
                          (ana/unanalyzed form (assoc env :context (if value? :ctx/expr :ctx/statement)) opts)))]
             {:op ::scope :form (vec forms) :env env :params params
              :bodies (vec (map-indexed body forms)) :children [:params :bodies]}))))
