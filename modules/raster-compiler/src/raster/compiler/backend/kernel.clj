(ns raster.compiler.backend.kernel
  "The source text of the launches of a device schedule
  (`raster.compiler.passes.schedule`). One kernel per launch, in the C dialect
  of a target (`dialects`). Its arithmetic is that of the regions: one C
  operation per operation, in the carrier of the region, with nothing
  contracted. The result of `+ - * /` and of a choice is the one that the JVM
  computes. Which mathematical function is called follows from the permissions of
  the schedule (`with-functions`)."
  (:require [clojure.java.io :as io]
            [clojure.string :as str]
            [raster.compiler.backend.intrinsics :as intrinsics]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.scalar-op :as scalar-op]
            [raster.compiler.passes.schedule :as schedule :refer [per-carry]]))

(def functions
  "The text of the functions that give the numbers of the source on every target."
  (delay (slurp (io/resource "raster/compiler/backend/functions.h"))))

(def own-functions
  "The names in `functions`, by those of C and the carrier."
  {["exp" :float] "rstr_exp_f32" ["log" :float] "rstr_log_f32"})

(def dialects
  {:cuda-c
   {;; Java's pow is a NaN where that of C is 1: 1 or -1 to the power of an
    ;; infinity, and 1 to that of a NaN.
    :prelude (str/join (for [[t s] [["float" "f"] ["double" ""]] :let [one (str "1.0" s)]]
                         (str "static __device__ inline " t " rstr_pow" s "(" t " x, " t " y) {\n"
                              "  return y != y || (fabs" s "(x) == " one " && isinf(y)) ? y - y : pow" s "(x, y); }\n")))
    :kernel "extern \"C\" __global__ void "
    :buffer #(str % "* ")
    :shared "__shared__ "
    :inline "static __device__ inline "
    :barrier "__syncthreads();"
    :group "blockIdx.x"
    :item "threadIdx.x"
    ;; What `functions` needs.
    :numbers (str "#define RSTR static __device__ inline\n"
                  "typedef unsigned int uint32_t;\ntypedef unsigned long long uint64_t;\n"
                  "RSTR float rstr_from_bits_f32(uint32_t i) { return __int_as_float((int)i); }\n"
                  "RSTR double rstr_from_bits_f64(uint64_t i) { return __longlong_as_double((long long)i); }\n"
                  "RSTR uint32_t rstr_bits_f32(float x) { return (uint32_t)__float_as_int(x); }\n"
                  "RSTR uint64_t rstr_bits_f64(double x) { return (uint64_t)__double_as_longlong(x); }\n")
    :math (fn [f dtype] (str ({"pow" "rstr_pow"} f f) (when (= :float dtype) "f")))
    ;; Not a finite number: its bits.
    :bits (fn [dtype x] (if (= :float dtype)
                          (format "__int_as_float(0x%08x)" (Float/floatToIntBits x))
                          (format "__longlong_as_double(0x%016xLL)" (Double/doubleToLongBits x))))}})

(defn literal
  "The C text of a number."
  [{:keys [bits]} x]
  (let [dtype (ir/literal-dtype x)]
    (cond (= :long dtype) (if (= Long/MIN_VALUE x)
                            ;; C has no such literal: its digits are too great before the sign.
                            "(-9223372036854775807LL - 1LL)"
                            (str "(" x "LL)"))
          (not (Double/isFinite x)) (bits dtype x)
          (= :float dtype) (str "(" (Float/toHexString x) "f)")
          :else (str "(" (Double/toHexString x) ")"))))

(defn with-functions
  "The dialect with `:function`, which gives the C name for an operation, its C
  function and its carrier. `:called` is a volatile set of what it said of the
  mathematical functions: the `:op` and `:dtype`, the C name as `:function`, and
  whose `:numbers` it gives with the reason `:why`:

    :source  :faster         our own function, the fastest on this target
             :not-permitted  our own function, as that of the target is not permitted
    :target  :permitted      that of the target, which is faster than ours
             :only-one       that of the target, as there is no other

  Without the permission `:target-functions` the last one is a decline."
  [{:keys [math own-is-faster?] :as dialect} permissions]
  (let [called (volatile! #{}) permitted? (contains? permissions :target-functions)]
    (assoc dialect :called called
           :function (fn [op f dtype]
                       (if-not (scalar-op/library-call? op)
                         (math f dtype)
                         (let [own (own-functions [f dtype])
                               [f numbers why] (cond (and own own-is-faster?) [own :source :faster]
                                                     (and own (not permitted?)) [own :source :not-permitted]
                                                     permitted? [(math f dtype) :target (if own :permitted :only-one)]
                                                     :else (throw (ex-info "No function with the numbers of the source"
                                                                           {:declined :function :op op :dtype dtype :permission :target-functions})))]
                           (vswap! called conj {:op op :dtype dtype :function f :numbers numbers :why why})
                           f))))))

(defn called
  "What a dialect `with-functions` was asked for, in a fixed order."
  [{:keys [called]}]
  (vec (sort-by (juxt :op :dtype) @called)))

(defn- operation
  "The C expression of an operation on C atoms."
  [{:keys [function]} op dtype args]
  (let [{:keys [key]} (scalar-op/operation op)
        {:keys [kind] c :op} (when-not (#{:min :max} key) (intrinsics/op->c-lowering op false))
        call #(str % "(" (str/join ", " args) ")")]
    (cond (#{:min :max} key) (call (intrinsics/c-floating-extremum-name key dtype))
          (= :infix kind) (str (first args) " " c " " (second args))
          (and (= :fn kind) (re-matches #"\w+" c)) (call (function op c dtype))
          (= :fn kind) (call c)
          :else (throw (ex-info "Operation without a C form" {:declined :method :op op :dtype dtype})))))

(defn writer
  "Collects lines. `:fresh` names a new local, `:bind` defines one."
  []
  (let [lines (volatile! []) n (volatile! -1)
        line (fn [& xs] (vswap! lines conj (apply str xs)) nil)
        fresh (fn [] (str "v" (vswap! n inc)))]
    {:lines lines :line line :fresh fresh
     :bind (fn [dtype x] (let [v (fresh)] (line "const " (name dtype) " " v " = " x ";") v))}))

(defn emit-region
  "Write the locals of a region over C atoms; return those of its results."
  [dialect {:keys [bind]} f dtypes args]
  (ir/region f dtypes args
             {:constant (partial literal dialect)
              :apply (fn [op args dtype] (bind dtype (operation dialect op dtype args)))
              :convert (fn [{:keys [to]} x] (bind to (str "(" (name to) ")" x)))
              :compare (fn [op [a b] _]
                         {:test (str a " " (:op (intrinsics/op->c-lowering op false)) " " b)})
              :select (fn [flag yes no dtype] (bind dtype (str (or (:test flag) (str flag " != 0")) " ? " yes " : " no)))}))

(defn- parameters
  "The parameters of a launch in order: a buffer once per storage, then scalar
  inputs by value, then what the caller computes from the size."
  [{:keys [program values]} {:keys [kind reads rows finals slots starts identities source locals]}]
  (let [[_ {:keys [inputs destinations] facts :values}] program
        by-value? #(and (some #{%} inputs) (empty? (:shape (facts %))))
        place #(get destinations % %)
        ;; Of a group: what it reads and has not written, and what it writes and others need or has more than one number.
        made (into [] (mapcat #(nth % 2)) (:equations source))
        needed (when source (remove (set made) (mapcat ir/operands (:equations source))))
        scalars (if source
                  (filter #(empty? (:shape (facts %))) needed)
                  (concat (map first (filter ir/rank-zero? reads)) (filter symbol? identities)))
        [slots-read slots-written starts-read starts-written]
        (case kind :blocks [[] slots [] []] :combine [slots [] [] starts] :rows [[] [] starts []] [[] [] [] []])
        reads (concat (map place (if source (filter #(seq (:shape (facts %))) needed) (map first (filter ir/element? reads))))
                      (remove by-value? scalars) slots-read starts-read)
        writes (concat finals (map place (if source (remove locals made) rows)) slots-written starts-written)
        read? (set reads) written? (set writes)]
    (vec (concat
          (map-indexed (fn [i x] {:name x :c-name (str "b" i) :dtype (:dtype (values x))
                                  :kind (cond (not (written? x)) :input (read? x) :inout :else :output)})
                       (distinct (concat reads writes)))
          (map-indexed (fn [i x] {:name x :c-name (str "s" i) :dtype (:dtype (values x)) :kind :scalar})
                       (distinct (filter by-value? scalars)))
          (map (fn [x] {:name x :c-name (name x) :dtype :long :kind :scalar})
               (case kind (:map :sequential) [:n] :combine [:blocks] :nest [] [:n :chunk]))
          (when source
            (map-indexed (fn [i size] {:name [:size size] :c-name (str "n" i) :dtype :long :kind :scalar}) (ir/sizes program)))))))

(defn- body
  [{:keys [program values]} width dialect parameters
   {:keys [kind order reads step rows finals identities dtypes slots starts carries strided?] f :region}]
  (let [{:keys [lines line bind] :as w} (writer)
        {:keys [group item shared barrier]} dialect
        {:keys [destinations]} (second program)
        c-name (into {} (map (juxt :name identity)) parameters)
        at (fn [x i] (let [{:keys [c-name kind]} (c-name (get destinations x x))]
                       (if (= :scalar kind) c-name (str c-name "[" i "]"))))
        scalar #(if (symbol? %) (at % 0) (literal dialect %))
        types (mapv (partial ir/read-dtype values) reads)
        index (fn [p] (if (= :right order) (str "n - 1 - (" p ")") p))
        open (fn [& xs] (apply line (concat xs [" {"]))) close #(line "}")
        emit (partial emit-region dialect w)
        ;; The operands of the element i.
        operands (fn [] (mapv (fn [r d] (if (ir/rank-zero? r) (scalar (first r)) (bind d (if (vector? r) (at (first r) "i") "i")))) reads types))
        store (fn [names xs i] (doseq [[x v] (map vector names xs)] (line (at x i) " = " v ";")))
        define (fn [prefix dtypes xs] (mapv (fn [j d x] (let [v (str prefix j)] (line (name d) " " v " = " x ";") v)) (range) dtypes xs))
        ;; All at once: an x may be the old value of another name.
        assign (fn [dtypes names xs]
                 (doseq [[a x] (map vector names (if (next xs) (mapv bind dtypes xs) xs))] (line a " = " x ";")))
        k (count dtypes)
        per-slot (vec (mapcat #(repeat (:width %) (:dtype %)) carries))
        compose (fn [a b] (vec (per-carry carries (fn [c a b] (emit (:compose c) (repeat (:dtype c)) (into (vec a) b))) a b)))
        applied (fn [xs a] (vec (per-carry (mapv #(assoc %1 :x %2) carries xs)
                                           (fn [c a] (emit (:apply c) (repeat (:dtype c)) (into [(:x c)] a))) a)))
        cell (fn [j t] (str "w" j "[" t "]"))
        slot-ids (range (count slots))
        as (mapv #(str "a" %) slot-ids)
        shared-cells (fn [] (doseq [[j d] (map-indexed vector per-slot)] (line shared (name d) " w" j "[" width "];")))
        items (fn []
                (line "const long g = " group ", t = " item ";")
                (line "const long lo = g * " width " * chunk;")
                (line "const long m = n - lo < " width " * chunk ? n - lo : " width " * chunk;")
                (shared-cells))
        ;; One element per work-item at a time, so that a round reads neighbours.
        open-round (fn []
                     (open "for (long r = 0; r < m; r += " width ")")
                     (line "const long active = m - r < " width " ? m - r : " width ";")
                     (line "const long i = " (index "lo + r + t") ";"))
        zeros (fn [] (doseq [[a d] (map vector as per-slot)] (line (name d) " " a " = 0;")))
        ;; The state of the element i, after its rows are stored.
        element (fn []
                  (let [out (emit f types (operands))]
                    (store rows (subvec out (count slots)) "i")
                    (subvec out 0 (count slots))))
        cells (fn [t] (mapv #(bind %2 (cell %1 t)) slot-ids per-slot))
        publish (fn [xs] (assign per-slot (map #(cell % "t") slot-ids) xs))
        tree (fn []
               (open "for (long d = 1; d < " width "; d *= 2)")
               (open "if (t % (2 * d) == 0 && t + d < active)") (publish (compose (cells "t") (cells "t + d"))) (close)
               (line barrier) (close))]
    (case kind
      :map (do (line "const long i = " group " * (long)" width " + " item ";")
               (line "if (i >= n) return;")
               (store rows (emit f types (operands)) "i"))
      :sequential
      (let [cs (define "c" dtypes (map scalar identities))]
        (open "for (long p = 0; p < n; ++p)")
        (line "const long i = " (index "p") ";")
        (let [out (emit f (into (vec dtypes) types) (into cs (operands)))]
          (store rows (subvec out k) "i")
          (assign dtypes cs (subvec out 0 k)))
        (close)
        (store finals cs 0))
      :blocks
      (do (items)
          (zeros)
          (if strided?
            (do (line "const long active = m < " width " ? m : " width ";")
                (open "for (long p = t; p < m; p += " width ")")
                (line "const long i = " (index "lo + p") ";")
                (let [state (element)]
                  (open "if (p != t)") (assign per-slot as (compose as state)) (close)
                  (open "else") (assign per-slot as state) (close))
                (close)
                (open "if (t < active)") (publish as) (close)
                (line barrier)
                (tree)
                (open "if (t == 0)") (store slots (map #(cell % 0) slot-ids) "g") (close))
            (do (open-round)
                (open "if (t < active)") (publish (element)) (close)
                (line barrier)
                (tree)
                (open "if (t == 0 && r != 0)") (assign per-slot as (compose as (cells 0))) (close)
                (open "if (t == 0 && r == 0)") (assign per-slot as (cells 0)) (close)
                (line barrier)
                (close)
                (open "if (t == 0)") (store slots as "g") (close))))
      :combine
      ;; One work-item combines in order. The group fetches the states for it.
      (let [_ (line "const long t = " item ";")
            _ (shared-cells)
            cs (define "c" dtypes (map scalar identities))]
        (open "for (long r = 0; r < blocks; r += " width ")")
        (open "if (r + t < blocks)") (publish (mapv #(bind %2 (at %1 "r + t")) slots per-slot)) (close)
        (line barrier)
        (open "for (long g = r; t == 0 && g < blocks && g < r + " width "; ++g)")
        (store starts cs "g")
        (assign dtypes cs (applied cs (cells "g - r")))
        (close)
        (line barrier) (close)
        (open "if (t == 0)") (store finals cs 0) (close))
      :rows
      (let [_ (items)
            cs (define "c" dtypes (map #(at % "g") starts))
            step-types (into (vec dtypes) types)]
        (open-round)
        (open "if (t < active)") (publish (subvec (emit f types (operands)) 0 (count slots))) (close)
        (line barrier)
        ;; The states of the elements up to t.
        (open "for (long d = 1; d < " width "; d *= 2)")
        (zeros)
        (line "const int on = t >= d && t < active;")
        (open "if (on)") (assign per-slot as (compose (cells "t - d") (cells "t"))) (close)
        (line barrier)
        (open "if (on)") (publish as) (close)
        (line barrier) (close)
        (open "if (t < active)")
        (let [xs (define "x" dtypes cs)]
          (open "if (t > 0)") (assign dtypes xs (applied cs (cells "t - 1"))) (close)
          (store rows (subvec (emit step step-types (into xs (operands))) k) "i"))
        (close)
        (open "if (r + " width " < m)") (assign dtypes cs (applied cs (cells (dec width)))) (close)
        (line barrier) (close)))
    @lines))

(defn kernels
  "What is known of the kernels of a schedule for work-groups of `width` before
  they have a text: one per launch, in order, as `module` describes them."
  [{:keys [launches values] :as schedule} width]
  (mapv (fn [i {:keys [kind equation equations extent slots points] :as launch}]
          (let [one? (#{:sequential :nest} kind)]
            {:name (str "k" i) :kind kind :equations (or equations [equation]) :extent extent :points (or points [[]])
             :width (cond one? 1 (= kind :map) (get schedule :map-width width) :else width) :parameters (parameters schedule launch)
             :shared-bytes (if one? 0 (* width (transduce (map #(ir/element-bytes (:dtype (values %)))) + slots)))}))
        (range) launches))

(defn module
  "The kernels of a schedule for a target of `dialects` and work-groups of
  `width`, or a decline as data: {:target :width :source :kernels :functions}, the
  last as `with-functions` has it. There is
  one kernel per launch, in order: {:name :kind :equations :extent :points :width
  :shared-bytes :parameters}. `:points` has, for each thing that one unit of the extent computes, the dimensions of its loops. The arrays in shared memory are declared in the
  source, and `:shared-bytes` says what they take. A parameter has the :name of one of the
  schedule's values, or :n, :chunk or :blocks for a number that `sizes` gives.
  A program with values of several axes or with loops over such is declined."
  [{:keys [launches permissions program] :as schedule} target width]
  (let [{:keys [prelude numbers kernel buffer inline] :as dialect} (with-functions (dialects target) permissions)
        signature (fn [{:keys [c-name dtype kind]}]
                    (str (when (= :input kind) "const ")
                         (if (= :scalar kind) (str (name dtype) " ") (buffer (name dtype)))
                         c-name))]
    (try
      (when-let [declined (cond (some :source launches) {:declined :nest :equations (into [] (mapcat :equations) launches)}
                                (some #(next (:shape %)) (vals (:values (second program)))) {:declined :rank}
                                (seq (ir/given-sizes program)) {:declined :free-size :sizes (ir/given-sizes program)})]
        (throw (ex-info "Not for a device" declined)))
      (let [kernels (kernels schedule width)
            text (str/join "\n" (for [[{:keys [name parameters width]} launch] (map vector kernels launches)]
                                  (str kernel name "(" (str/join ", " (map signature parameters)) ") {\n"
                                       (str/join "\n" (body schedule width dialect parameters launch)) "\n}\n")))
            called (called dialect)]
        {:target target :width width
         :source (str prelude (when (some (comp #{:source} :numbers) called) (str numbers @functions))
                      (str/replace (intrinsics/c-floating-extremum-helper-sources text) "inline " inline) text)
         :kernels kernels :functions called})
      (catch clojure.lang.ExceptionInfo e
        (if (:declined (ex-data e)) (ex-data e) (throw e))))))

(defn sizes
  "What a launch of a kernel over n elements needs: its number of work-groups, and the
  numbers of its parameters :n, :chunk and :blocks. `cut` is that of
  `schedule/blocks`, with the width of the module. No launch is needed when `:groups` is 0."
  [{:keys [kind width]} n cut]
  (let [{:keys [chunk blocks]} (schedule/blocks n cut)]
    {:groups (case kind :map (cond-> (quot n width) (pos? (rem n width)) inc) (:sequential :combine :nest) 1 blocks)
     :numbers {:n n :chunk chunk :blocks blocks}}))
