(ns raster.compiler.passes.scalar.length-checks
  "The checks that the arrays of one `broadcast`, `reduce!` or `scan` have one
  length, seen from the whole program.

  A check that holds by what the program says of its arrays, or that an earlier
  one made, is replaced by the length, and is gone where nobody reads it. Any
  other one moves before the work that nobody sees when it fails, so that
  parallel work is not cut in two by it. A check in a loop, a branch or a `try`
  stays there. Only a check that `typed-macros/with-equal-lengths` marks is one."
  (:require [clojure.set :as set]
            [raster.compiler.core.op-descriptor :as descriptor]
            [raster.compiler.core.typed-macros :as typed-macros]
            [raster.compiler.core.types :as types]
            [raster.compiler.core.util :as util]
            [raster.compiler.ir.form :as form]
            [raster.compiler.ir.par :as par]
            [raster.compiler.passes.scalar.effects :as effects]))

(defn- length-check?
  "Whether `expression` is a marked check that has no other effect than its
  failure."
  [expression]
  (and (seq? expression) (typed-macros/length-check-mark (meta expression))
       (let [{:keys [effect flags]} (effects/descriptor expression)]
         (and (= :pure effect) (set/subset? flags #{:throws :checked-source-cast})))
       (empty? (par/collect-aget-arrays expression))))

(defn- checks?
  "Whether `form` has a marked check in it."
  [form]
  (boolean (some #(typed-macros/length-check-mark (meta %)) (tree-seq coll? seq form))))

;; ---- what is known of the names in scope ---------------------------

(def nothing
  "The lengths of arrays, the definitions of integers and the dispatch tags by
  their names, the arrays made here and the terms of the checks that hold."
  {:lengths {} :definitions {} :tags {} :fresh #{} :held #{}})

(defn- without
  "What stays known when `names` are bound anew."
  [known names]
  (let [names (set names)
        stale? #(seq (set/intersection names (util/free-syms %)))
        valid (fn [m] (into {} (remove (fn [[k v]] (or (names k) (stale? v)))) m))]
    (-> known (update :lengths valid) (update :definitions valid) (update :tags #(reduce dissoc % names))
        (update :fresh #(reduce disj % names)) (update :held #(into #{} (remove stale?) %)))))

(defn- read-length
  "The array whose length `expression` reads."
  [expression]
  (when (and (seq? expression) (descriptor/alength-op? (descriptor/semantic-op expression)))
    (let [[array & more] (descriptor/call-args expression)]
      (when (and (symbol? array) (empty? more)) array))))

(defn- operation-name
  "One name for a call of Clojure's arithmetic and Raster's."
  [expression]
  (let [{:keys [semantic-op operation]} (descriptor/call-description expression)
        operation (or semantic-op operation (first expression))]
    (cond (descriptor/addition-op? operation) 'clojure.core/+
          (descriptor/subtraction-op? operation) 'clojure.core/-
          (descriptor/multiplication-op? operation) 'clojure.core/*
          :else operation)))

(defn- exact-cast?
  "Whether `expression` converts an integer to an integer carrier that has its
  number: a wider one, or any that has taken it already without an error."
  [{:keys [tags evaluated?]} expression [argument & more]]
  (let [operation (descriptor/semantic-op expression)
        target ('#{int long} (descriptor/cast-result-tag operation))
        source (effects/integer-tag argument tags)]
    (and target source (nil? more) (= :reject (descriptor/cast-integral-narrowing operation))
         (or evaluated? (= 'long target) (= source target)))))

(defn- term
  "`expression` over the names it comes from. Equal terms are equal numbers. An
  operation stands with its carrier and those of its operands, which select it."
  [{:keys [lengths definitions tags] :as known} expression]
  (let [array (read-length expression)
        {:keys [arguments]} (when (seq? expression) (descriptor/call-description expression))
        ;; What a name in scope stands for has been evaluated.
        bound (partial term (assoc known :evaluated? true))]
    (cond (symbol? expression) (if-let [d (get definitions expression)] (bound d) expression)
          array (if-let [n (get lengths array)] (bound n) (list 'clojure.core/alength array))
          (not (seq? expression)) expression
          (exact-cast? known expression arguments) (term known (first arguments))
          :else (list* (operation-name expression) (effects/integer-tag expression tags)
                       (map (juxt #(effects/integer-tag % tags) #(term known %)) arguments)))))

(defn- length-of
  "The length of the array that `expression` makes or returns, as a
  `stable-integer?`, nil where it is not told."
  [{:keys [tags]} expression]
  (if (symbol? expression)
    (list 'clojure.core/alength expression)
    (when (seq? expression)
      (let [arguments (vec (descriptor/call-args expression))
            {:keys [return-alias-arg]} (form/form-info expression)
            {:keys [implementation-op]} (descriptor/call-description expression)
            [{:keys [direct-allocation]}] (descriptor/resolve-buffer-semantics implementation-op)
            {:keys [parameters constructor]} direct-allocation]
        (cond return-alias-arg (list 'clojure.core/alength (nth arguments return-alias-arg))
              (par/par-map-pure-form? expression)
              (let [extent (nth expression 2)] (when (effects/stable-integer? extent tags) extent))
              (effects/allocated-length expression tags) (effects/allocated-length expression tags)
              (and constructor (every? symbol? arguments))
              (effects/allocated-length (util/subst-syms (zipmap parameters arguments) constructor) tags))))))

(defn- catches?
  "Whether `expression` has a `try`, which can see that a part of it fails."
  [expression]
  (some #(and (seq? %) (= 'try (first %))) (tree-seq coll? seq expression)))

(defn- fails-at-most?
  "Whether `expression` has a value and no effect, or a cast in it fails."
  [expression]
  (let [{:keys [effect flags]} (effects/descriptor expression)]
    (and (= :pure effect) (set/subset? flags #{:checked-source-cast}))))

(defn- written-array
  "The array that a call of an operation with one declared result buffer writes."
  [expression]
  (when (seq? expression)
    (let [{:keys [implementation-op arguments]} (descriptor/call-description expression)
          [{:keys [buffer-write]}] (when (symbol? implementation-op)
                                     (descriptor/resolve-op-descriptor implementation-op))]
      (when buffer-write (nth arguments (:buf-arg-idx buffer-write) nil)))))

(defn- unobserved?
  "Whether a program that fails after `expression` cannot be told from one that
  fails before it: it has no effect, makes an array or writes only `fresh` ones."
  [expression fresh]
  (let [store? #(and (seq? %) (= 'clojure.core/aset (descriptor/semantic-op %))
                     (contains? fresh (first (descriptor/call-args %))))
        ;; What is left of a loop without its stores to fresh arrays.
        rest-of (util/postwalk-preserving-meta
                 #(if (store? %) (list* 'do (rest (descriptor/call-args %))) %) expression)]
    (and
     (not (catches? expression))
     (or (fails-at-most? rest-of)
        (and (seq? expression) (descriptor/alloc-op? (descriptor/semantic-op expression))
             (every? fails-at-most? (descriptor/call-args expression)))
        (and (or (par/par-map-pure-form? expression) (par/par-map-void-form? expression))
             (every? fails-at-most? (rest rest-of)))
        (and (contains? fresh (written-array expression))
             (every? fails-at-most? (descriptor/call-args expression)))
        (and (= 'raster.par/map! (when (seq? expression) (first expression)))
             (contains? fresh (second expression))
             (fails-at-most? (last expression)))))))

(defn- plain?
  "Whether `expression` binds no names of its own."
  [expression]
  (not-any? #(and (seq? %) (or (form/binding-form? %) (form/introduces-scope? %)))
            (tree-seq coll? seq expression)))

(defn- learn
  "What is known after `symbol` is bound to `expression`."
  [known symbol expression]
  (let [tag (types/sym-type-tag symbol)
        {:keys [fresh tags] :as known} (cond-> (without known [symbol]) tag (assoc-in [:tags symbol] tag))
        ;; A call that may keep one of its arrays makes them visible.
        fresh (if (or (not-any? fresh (util/free-syms expression))
                      (= :pure (effects/analyze-effect expression))
                      (unobserved? expression fresh))
                fresh
                #{})
        known (assoc known :fresh fresh)
        length (let [length (length-of known expression)] (when (plain? length) length))
        returned (cond (symbol? expression) expression
                       (:return-alias-arg (form/form-info expression)) (second expression)
                       :else (written-array expression))]
    (cond-> known
      (and length (not (contains? (util/free-syms length) symbol)))
      (assoc-in [:lengths symbol] length)
      (if returned (contains? fresh returned) length) (update :fresh conj symbol)
      (and (seq? expression) (effects/stable-integer? expression tags)
           (not (contains? (util/free-syms expression) symbol)))
      (assoc-in [:definitions symbol] expression))))

(defn- written-out
  "`expression` with the lengths of arrays made here as the numbers they are
  made with."
  [{:keys [lengths definitions] :as known} expression]
  (letfn [(source [x]
            (let [array (read-length x)]
              (cond (symbol? x) (if-let [d (get definitions x)] (source d) x)
                    (contains? lengths array) (source (get lengths array))
                    (seq? x) (with-meta (apply list (first x) (map source (rest x))) (meta x))
                    :else x)))]
    (util/postwalk-preserving-meta
     #(if (contains? lengths (read-length %)) (source %) %) expression)))

;; ---- checks --------------------------------------------------------

(defn- simplified
  "A check without the comparisons that hold."
  [known expression]
  (if-not (seq? expression)
    expression
    (let [[head a b c] expression]
      (cond (= 'if head) (let [test (simplified known a)]
                           (cond (true? test) (simplified known b)
                                 (and (true? b) (false? c)) test
                                 :else (with-meta (list 'if test (simplified known b) c)
                                         (meta expression))))
            (and (= 'clojure.core/== head) (= (term known a) (term known b))) true
            :else expression))))

(defn- lifted
  "[checks expression'] with the checks that a pure `expression` makes on its
  way to a value, whatever that is, taken out of it."
  [expression]
  (cond
    (and (seq? expression) (form/let-head? (first expression))
         (length-check? (second (second expression))))
    (let [[_ [symbol check & bindings] & body] expression
          named (with-meta (gensym "equal__") (meta symbol))
          rest-of (util/subst-syms {symbol named}
                                   (if (or bindings (next body))
                                     (list* 'let* (vec bindings) body)
                                     (first body)))
          [checks expression] (lifted rest-of)]
      [(into [[named check]] checks) expression])
    (and (seq? expression) (contains? #{:call :invk} (:kind (form/form-info expression))))
    (let [parts (map lifted expression)]
      (if (some (comp seq first) parts)
        [(into [] (mapcat first) parts)
         (with-meta (apply list (map second parts)) (meta expression))]
        [[] expression]))
    :else [[] expression]))

(defn- placed
  "`bindings` with that of a check before the work at their end that is not
  observed."
  [bindings [_ check :as binding] fresh]
  (let [names (util/free-syms check)
        position (loop [i (count bindings)]
                   (let [[symbol work] (when (pos? i) (nth bindings (dec i)))]
                     (if (and symbol (not (contains? names symbol)) (unobserved? work fresh))
                       (recur (dec i))
                       i)))]
    (into (conj (subvec bindings 0 position) binding) (subvec bindings position))))

(declare settle)

(defn- settle-binding
  [{:keys [known bindings settled]} [symbol expression]]
  (if (length-check? expression)
    (let [expression (simplified known expression)
          {:keys [fresh held]} known
          check? (length-check? expression)
          identity-of (when check? (term known (second expression)))
          expression (cond (not check?) expression
                           (contains? held identity-of) (nth expression 2)
                           ;; Over the lengths that arrays made here are made with, a check
                           ;; needs none of them.
                           :else (written-out known expression))
          check? (length-check? expression)]
      {:bindings (if check?
                   (placed bindings [symbol expression] fresh)
                   (conj bindings [symbol expression]))
       :settled (if check? settled (conj settled symbol))
       :known (cond-> (learn known symbol expression) check? (update :held conj identity-of))})
    (let [expression (settle known expression)]
      {:bindings (conj bindings [symbol expression])
       :settled settled
       :known (learn known symbol expression)})))

(defn- needed
  "`bindings` without the `settled` ones that neither the others nor `body`
  read."
  [bindings settled body]
  (let [read (into #{} (mapcat util/free-syms) (concat (map second bindings) body))]
    (remove (fn [[symbol expression]]
              (and (settled symbol) (not (read symbol)) (effects/removable-expr? expression)))
            bindings)))

(defn settle
  "`form` with its checks of lengths settled. `known` describes the names that
  are bound around it, with their dispatch tags under `:tags`."
  ([form] (settle nothing form))
  ([known form]
   (if-not (checks? form)
     form
     (let [[head a & body] form
           within (fn [known forms] (map #(settle known %) forms))
           rebuilt (fn [& parts] (with-meta (apply list* parts) (meta form)))]
       (cond
         (form/let-head? head)
         (let [pairs (mapcat (fn [[symbol expression]]
                               (let [pure? (and (checks? expression) (not (catches? expression))
                                                (= :pure (effects/analyze-effect expression)))
                                     [checks expression] (if pure?
                                                           (lifted expression)
                                                           [[] expression])]
                                 (conj (vec checks) [symbol expression])))
                             (partition 2 a))
               {:keys [known bindings settled]}
               (reduce settle-binding {:known known :bindings [] :settled #{}} pairs)]
           (rebuilt head (with-meta (into [] cat (needed bindings settled body)) (meta a))
                    (within known body)))
         (form/loop-head? head) (rebuilt head a (within (without known (take-nth 2 a)) body))
         (= 'dotimes head) (rebuilt head a (within (without known [(first a)]) body))
         (contains? '#{if do} head) (rebuilt head (within known (rest form)))
         :else form)))))
