(ns raster.compiler.backend.c
  "The launches of a schedule (`raster.compiler.passes.schedule`) as C for a CPU.
  It is the schedule of the devices, with the same groups, so the numbers are
  those of `schedule/interpret` as well. A round of a group is a loop over
  arrays of its width, whose iterations do not depend on each other: the C
  compiler computes several of them at once and needs no permission for it."
  (:require [clojure.java.io :as io]
            [clojure.string :as str]
            [raster.compiler.backend.intrinsics :as intrinsics]
            [raster.compiler.backend.kernel :as kernel]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.places :as places]
            [raster.compiler.ir.scalar-op :as scalar-op]
            [raster.compiler.passes.nest :as nest]
            [raster.compiler.passes.schedule :refer [per-carry]]
            [raster.compiler.passes.workspace :as workspace]))

(def library-functions
  "The functions of the C library whose results are its own. The compiler must
  not evaluate one itself: its result may differ in the last digit."
  (into (sorted-set) (keep (fn [[_ {:keys [c kernel-body-math-realization]}]]
                             (when (= :target-library kernel-body-math-realization) (:fn c))))
        intrinsics/table))

(def ^:private stack-bytes
  "The most that the arrays of a round may take. They are on the stack of the calling thread."
  262144)

(def ^:private dialect
  {;; Several elements at once, where the library computes one.
   :own-is-faster? true
   :math (fn [f dtype]
           (cond (= "pow" f) (if (= :float dtype) "rstr_pow_f32" "rstr_pow_f64")
                 (= :double dtype) f
                 ;; As on the JVM: computed in double, then rounded.
                 (library-functions f) (str "(float)" f)
                 ;; The others have one correct result, in each carrier.
                 :else (str f "f")))
   :bits (fn [dtype x] (if (= :float dtype)
                         (format "rstr_from_bits_f32(0x%08xU)" (Float/floatToIntBits x))
                         (format "rstr_from_bits_f64(0x%016xULL)" (Double/doubleToLongBits x))))})

(defn- split
  "The region of a loop with k carries in two parts: `:ahead` computes from the
  other parameters what needs no carry, and `:step` the rest, from all parameters
  but with the values of `:ahead` for the first `:crossing` of its
  results. The other results of `:ahead` are the rows numbered in `:rows`."
  [[_ params [_ locals results]] k dtypes]
  (let [symbols (fn [x] (filter symbol? (tree-seq seq? seq x)))
        carried (reduce (fn [carried [_ x _ e]] (cond-> carried (some carried (symbols e)) (conj x)))
                        (set (subvec params 0 k)) locals)
        free? (fn [e] (not-any? carried (symbols e)))
        {before true after false} (group-by #(free? (nth % 3)) locals)
        ahead-rows (filterv #(free? (results %)) (range k (count results)))
        rest-rows (filterv #(not (free? (results %))) (range k (count results)))
        finals (into (subvec results 0 k) (map results) rest-rows)
        used (into #{} (mapcat symbols) (concat (map last after) finals))
        dtype (into (zipmap (subvec params k) dtypes) (map (fn [[_ x d]] [x d])) before)
        crossing (filterv #(and (used %) (dtype %)) (concat (subvec params k) (map second before)))]
    {:ahead (list 'lambda (subvec params k) (list 'region (vec before) (into crossing (map results) ahead-rows)))
     :step (list 'lambda (into (subvec params 0 k) crossing) (list 'region (vec after) finals))
     :crossing (mapv dtype crossing) :rows (mapv #(- % k) ahead-rows) :rest (mapv #(- % k) rest-rows)
     :worth? (boolean (seq before))}))

(defn- lanewise
  "The C of an operation on vectors of this dtype as a function of its operands, or nil if there is none (`cpu.h`)."
  [op dtype]
  (let [{:keys [kind] c :op} (intrinsics/op->c-lowering op false) {:keys [key]} (scalar-op/operation op)]
    (cond (= :infix kind) (fn [a b] (str a " " c " " b))
          (= :fma key) (fn [x y z] (str "rstr_fma_" (name dtype) "(" x ", " y ", " z ")")))))

(defn- lanes
  "How to compute the step of a fold for neighbours along the axis j at once: {:dtype :loads}, where each load is :vector or, for a number that all share, :all.
  Or nil, if an operation is none of vectors, or an element has its neighbour elsewhere. `axes-of` gives the axes of the copy of a value."
  [values axes-of j [_ _ results [_ _ reads [_ _ [_ locals outs]]] :as eq]]
  (let [dtypes (distinct (concat (ir/parameter-dtypes values eq) (map #(nth % 2) locals))) dtype (first dtypes)
        operations (filter seq? (mapcat #(tree-seq seq? (partial filter seq?) %) (concat (map last locals) outs)))
        loads (map (fn [r]
                     (cond (ir/rank-zero? r) :all
                           (not (vector? r)) nil
                           :else (let [at (or (axes-of (first r)) (second r)) in? (fn [e] (some #{j} (ir/index-names e)))]
                                   (cond (not-any? in? at) :all
                                         (and (or (axes-of (first r)) (= 2 (count r))) (= j (peek at)) (not-any? in? (pop at))) :vector))))
                   reads)]
    (when (and (= [dtype] dtypes) (#{:float :double} dtype) (every? some? loads) (every? #(= j (peek (axes-of %))) results)
               (every? (fn [[op]] (and (not (#{'select 'convert} op)) (lanewise op dtype))) operations))
      {:dtype dtype :loads (vec loads)})))

(defn- nest
  "The lines of a group of equations (`raster.compiler.passes.nest`): its loops, as the tree says. The last node at the top is cut
  into units, and gets those `from` to `to`. What is before it runs with the first ones. The loops under a copy that is written back are there up to three times: for
  whole blocks, whose lengths are constants, so that the C compiler has the copy in registers, for whole ones of the innermost axis only, and for any. The innermost loop over a whole block
  is written in vectors where this is possible, as not every C compiler finds them. A place that a table gives is checked before it is used. The
  function returns the number that `wrong` has for a value when an index from it, or for it, is out of range."
  [{:keys [program target]} dialect parameters wrong {:keys [locals] {:keys [equations tree values places] :as group} :source}]
  (let [{:keys [lines line bind fresh] :as w} (kernel/writer)
        [_ {:keys [destinations where]}] program
        c-name (into {} (map (juxt :name identity)) parameters)
        ;; A number of one round has a name in its loop.
        numbers (volatile! {})
        at (fn [x i] (let [{:keys [c-name kind]} (c-name (get destinations x x))]
                       (if (= :scalar kind) c-name (str c-name "[" (or i 0) "]"))))
        dtype (comp :dtype values)
        axes (into {} (mapcat (fn [[_ _ _ [_ attrs]]] (ir/axes-of attrs))) equations)
        index (into {} (map-indexed (fn [j i] [i (str "i" j)]))
                    (concat (keys axes) (keep (fn [x] (when (and (vector? x) (= :block (first x))) (first (second x)))) (tree-seq vector? seq tree))))
        ;; The place in a block of an element of this block (`nest/rooms`). No other expression has the name of a block.
        in-block (into #{} (keep (fn [x] (when (and (vector? x) (= :block (first x))) (let [[_ [b i]] x] (list '- i b))))) (tree-seq vector? seq tree))
        ;; A dimension is a size, also where an axis has its name.
        extent (fn [x] (if (integer? x) (str x "L") (:c-name (c-name [:size x]))))
        number (fn [x] (or (index x) (extent x)))
        written (into #{} (mapcat #(nth % 2)) equations)
        ;; Numbers are read once: a load inside of a loop would hinder the compiler.
        held (into {} (map-indexed (fn [j x] [x (str "h" j)]))
                   (distinct (for [[_ _ _ [_ {:keys [identities]} reads]] equations
                                   x (concat (map first (filter ir/rank-zero? reads)) (filter symbol? identities)) :when (not (written x))] x)))
        scalar #(if (symbol? %) (or (held %) (@numbers %) (at % 0)) (kernel/literal dialect %))
        open (fn [& xs] (apply line (concat xs [" {"])))
        close #(line "}")
        ;; What the blocks around a node leave of an axis: where it starts, how much it is, and the constant that this may be.
        span (fn [{:keys [spans]} i] (or (spans i) {:start "0" :count (extent (axes i))}))
        ;; The loop over the axis i around what `inside` writes. A cut one runs over the units.
        around (fn [scope i down? cut? inside]
                 (let [c (index i) {:keys [start count]} (span scope i) u (str c "_")]
                   (cond cut? (do (open "for (long p = from; p < to; ++p)")
                                  (line "const long " c " = " (if down? (str count " - 1 - p") "p") ";"))
                         (= "0" start) (open "for (long " c " = " (if down? (str count " - 1; " c " >= 0; --" c) (str "0; " c " < " count "; ++" c)) ")")
                         :else (do (open "for (long " u " = " (if down? (str count " - 1; " u " >= 0; --" u) (str "0; " u " < " count "; ++" u)) ")")
                                   (line "const long " c " = " start " + " u ";")))
                   (inside)
                   (close)))
        ;; The blocks of t elements of the axis i around what `inside` writes in the scope of one.
        in-blocks (fn [scope [b i t] down? cut? inside]
                    (let [c (index b) {:keys [start count]} (span scope i) all (str "(" count " + " (dec t) ") / " t) m (str c "_")]
                      (if cut?
                        (do (open "for (long p = from; p < to; ++p)")
                            (line "const long " c " = " (if down? (str "(" all " - 1 - p)") "p") " * " t ";"))
                        (do (open "for (long " m "p = 0; " m "p < " all "; ++" m "p)")
                            (line "const long " c " = " start " + " (if down? (str "(" all " - 1 - " m "p)") (str m "p")) " * " t ";")))
                      (line "const long " m " = " start " + " count " - " c " < " t " ? " start " + " count " - " c " : " t ";")
                      (inside (assoc-in scope [:spans i] {:start c :count m :whole t}))
                      (close)))
        ;; The place in the copy of the value x at a point of its axes, or nil without one.
        copied (fn [{:keys [copied]} x]
                 (when-let [{:keys [c-name axes extents starts]} (copied x)]
                   (let [terms (map (fn [i b] (if b (str "(" (index i) " - " (index b) ")") (index i))) axes starts)]
                     (str c-name "[" (reduce (fn [offset [n x]] (str "(" offset ") * " n " + " x)) (or (first terms) 0) (map vector (rest extents) (rest terms))) "]"))))
        leaf
        (fn [scope tag [_ _ results [_ {:keys [over identities dtypes order] :as attrs} reads f] :as eq] extra]
          (let [k (count identities)
                types (ir/parameter-dtypes values eq)
                backend {:axes (or (:domain extra) (ir/axes-of attrs)) :values values :where where :atom number :extent extent :sure in-block
                         :op (fn [op a b] (str "(" a " " op " " b ")"))
                         :bind (partial bind :long)
                         :load (fn [x offset] (bind (dtype x) (at x offset)))
                         :within (fn [a b] (str "0 <= " a " && " a " < " b))
                         :small (fn [a] (str "-" ir/most-elements "L < " a " && " a " < " ir/most-elements "L"))
                         :check (fn [condition x] (line "if (!(" condition ")) return " (wrong x) ";"))}
                offset (fn [x at] (:offset (places/place backend x at false)))
                operand (fn [r d]
                          (cond (and (vector? r) (copied scope (first r))) (bind d (copied scope (first r)))
                                (ir/rank-zero? r) (scalar (first r))
                                (not (vector? r)) (bind d (places/index backend r))
                                (= 2 (count r)) (bind d (at (first r) (offset (first r) (second r))))
                                :else (let [{:keys [offset inside]} (places/place backend (first r) (second r) true)]
                                        (bind d (if (seq inside)
                                                  (str "(" (str/join " && " inside) ") ? " (at (first r) offset) " : " (kernel/literal dialect (nth r 2)))
                                                  (at (first r) offset))))))
                point (fn [carries] (kernel/emit-region dialect w f types (into (vec carries) (mapv operand reads (subvec types k)))))
                store (fn [ys xs]
                        (doseq [[y x] (map vector ys xs)]
                          (if (locals y)
                            (if-let [v (get-in scope [:outer y])] (line v " = " x ";") (vswap! numbers assoc y x))
                            (line (or (copied scope y) (at y (offset y (places y)))) " = " x ";"))))]
            (case tag
              ;; What a copy gets at a point, and gives back.
              :in (let [{y :value :keys [read]} extra] (operand read (dtype y)))
              :back (let [{y :value} extra] (at y (offset y (places y))))
              :lanes (let [{:keys [dtype loads]} extra t (name dtype)
                           fresh-vector (fn [x] (let [v (fresh)] (line "const rstr_v_" t " " v " = " x ";") v))
                           all #(str "rstr_all_" t "(" % ")")
                           here (fn [r] (or (copied scope (first r)) (at (first r) (offset (first r) (second r)))))
                           carries (mapv #(fresh-vector (str "rstr_load_" t "(&" (copied scope %) ")")) results)
                           operands (mapv (fn [load r d] (if (= :vector load) (fresh-vector (str "rstr_load_" t "(&" (here r) ")")) (fresh-vector (all (operand r d)))))
                                          loads reads (subvec types k))
                           xs (ir/region f types (into carries operands)
                                         {:constant #(all (kernel/literal dialect %)) :apply (fn [op args d] (fresh-vector (apply (lanewise op d) args)))})]
                       (doseq [[y x] (map vector results xs)] (line "rstr_store_" t "(&" (copied scope y) ", " x ");")))
              :point (store results (point []))
              :start (store results (map scalar identities))
              :step (store results (point (mapv (fn [y] (bind (dtype y) (or (copied scope y) (at y (offset y (places y)))))) results)))
              :add (let [[y] results d (dtype y) [x] (point []) place (bind :long (offset y (places y)))]
                     (line (at y place) " = "
                           (first (kernel/emit-region dialect w (list 'lambda '[a b] (list 'region [] [(list scalar-op/accumulation 'a 'b)])) [d d] [(at y place) x]))
                           ";"))
              :fold (let [carries (vec (repeatedly k fresh))]
                      ;; A part that is not the first goes on where the last one stopped.
                      (doseq [[c d x y] (map vector carries dtypes identities results)]
                        (line (name d) " " c " = " (when extra (str "from ? " (at y 0) " : ")) (scalar x) ";"))
                      ((reduce (fn [inside [j [i]]] #(around scope i (= :right order) (and extra (zero? j)) inside))
                               (fn []
                                 (let [out (point carries)]
                                   (store (subvec results k) (subvec out k))
                                   ;; All at once: an x may be the old value of another name.
                                   (doseq [[c x] (mapv vector carries (mapv bind dtypes (subvec out 0 k)))] (line c " = " x ";"))))
                               (reverse (map-indexed vector over))))
                      (store (subvec results 0 k) carries)))))
        equation (into {} (map (juxt second identity)) equations)
        write (fn write [scope cut? [tag x order & more]]
                (case tag
                  :for (let [[[child id] & others] more i (first x) {:keys [start count whole]} (span scope i)
                             {:keys [dtype] :as by} (when (and (= :step child) (nil? others) whole (= count whole) (:vector-bytes target))
                                                      (lanes values #(:axes ((:copied scope) %)) i (equation id)))
                             n (when by (quot (:vector-bytes target) (ir/element-bytes dtype)))]
                         (if (and by (< 1 n) (zero? (rem whole n)))
                           (let [c (index i) u (str c "_")]
                             (open "for (long " u " = 0; " u " < " whole "; " u " += " n ")")
                             (line "const long " c " = " start " + " u ";")
                             (leaf scope :lanes (equation id) by)
                             (close))
                           (around scope i (= :down order) cut? #(run! (partial write scope false) more))))
                  :block (in-blocks scope x (= :down order) cut? (fn [scope] (run! (partial write scope false) more)))
                  :copy
                  (let [{y :value :keys [axes extents]} x c-name (str "k" (fresh)) inner (assoc-in scope [:copied y] (assoc x :c-name c-name))
                        eq (if (= :in order) (equation (:equation x)) (first (filter (fn [[_ _ ys]] (some #{y} ys)) equations)))
                        each (fn [f] ((reduce (fn [inside i] #(around scope i false false inside)) f (reverse axes))))]
                    (when (< stack-bytes (* (ir/element-bytes (dtype y)) (reduce *' extents))) (throw (ex-info "A copy too long" {:declined :copy :value y :extents extents})))
                    (line (name (dtype y)) " " c-name "[" (reduce * extents) "] __attribute__((aligned(64)));")
                    (each #(line (copied inner y) " = " (leaf scope (if (= :in order) :in :back) eq x) ";"))
                    (if (= :in order)
                      (run! (partial write inner false) more)
                      (let [;; A number that is made in it, and may be used after it, has a name outside of the braces.
                            made (distinct (for [[tag id] (filter vector? (mapcat (partial tree-seq vector? seq) more)) :when (#{:point :fold} tag), y (nth (equation id) 2) :when (locals y)] y))
                            inner (reduce (fn [scope y] (let [v (fresh)] (line (name (dtype y)) " " v " = 0;") (vswap! numbers assoc y v) (assoc-in scope [:outer y] v))) inner (remove (or (:outer scope) {}) made))
                            blocks (filter (fn [i] (let [{:keys [whole count]} (span scope i)] (and whole (not= count whole) (not ((:parts scope) i))))) axes)]
                        ;; Whole blocks, then a last one of the outer axes with whole ones of the innermost, then any.
                        (doseq [whole (distinct (remove empty? [blocks (take-last 1 blocks)]))]
                          (open "if (" (str/join " && " (map (fn [i] (let [{:keys [count whole]} (span scope i)] (str count " == " whole))) whole)) ")")
                          (run! (partial write (reduce (fn [scope i] (assoc-in scope [:spans i :count] (get-in scope [:spans i :whole]))) (update inner :parts into blocks) whole) false) more)
                          (close)
                          (line "else"))
                        (open "")
                        (run! (partial write (update inner :parts into blocks) false) more)
                        (close)
                        (each #(line (leaf scope :back eq x) " = " (copied inner y) ";")))))
                  (leaf scope tag (equation x) cut?)))
        write (partial write {:spans {} :copied {} :parts #{}})]
    (doseq [[x h] held] (line "const " (name (dtype x)) " " h " = " (at x 0) ";"))
    (let [places (for [[_ _ [y] [kind]] equations :when (= 'scatter-add kind)] y)]
      (when (or (seq places) (next tree))
        (open "if (from == 0)")
        (doseq [y places] (line "for (long i = 0; i < " (str/join " * " (map extent (:shape (values y)))) "; ++i) " (at y "i") " = 0;"))
        (run! (partial write false) (pop tree))
        (close)))
    (write true (peek tree))
    (line "return 0;")
    @lines))

(defn- body
  "The lines of one launch over the units `from` to `to`: elements of a map,
  positions of a loop, groups of a fold."
  [{:keys [program values]} width dialect parameters
   {:keys [kind order reads step rows finals identities dtypes slots starts carries strided?] f :region}]
  (let [{:keys [lines line bind] :as w} (kernel/writer)
        {:keys [destinations]} (second program)
        c-name (into {} (map (juxt :name identity)) parameters)
        at (fn [x i] (let [{:keys [c-name kind]} (c-name (get destinations x x))]
                       (if (= :scalar kind) c-name (str c-name "[" i "]"))))
        open (fn [& xs] (apply line (concat xs [" {"]))) close #(line "}")
        ;; Numbers are read once: a load inside of a loop would hinder the compiler.
        held (into {} (map-indexed (fn [i x] [x (str "h" i)])) (distinct (concat (map first (filter ir/rank-zero? reads)) (filter symbol? identities))))
        scalar #(if (symbol? %) (held %) (kernel/literal dialect %))
        types (mapv (partial ir/read-dtype values) reads)
        index (fn [p] (if (= :right order) (str "n - 1 - (" p ")") p))
        emit (partial kernel/emit-region dialect w)
        operands (fn [] (mapv (fn [r d] (if (ir/rank-zero? r) (scalar (first r)) (bind d (if (vector? r) (at (first r) "i") "i")))) reads types))
        store (fn [names xs i] (doseq [[x v] (map vector names xs)] (line (at x i) " = " v ";")))
        define (fn [prefix dtypes xs] (mapv (fn [j d x] (let [v (str prefix j)] (line (name d) " " v " = " x ";") v)) (range) dtypes xs))
        ;; All at once: an x may be the old value of another name.
        assign (fn [dtypes names xs] (doseq [[a x] (mapv vector names (mapv bind dtypes xs))] (line a " = " x ";")))
        k (count dtypes)
        per-slot (vec (mapcat #(repeat (:width %) (:dtype %)) carries))
        compose (fn [a b] (vec (per-carry carries (fn [c a b] (emit (:compose c) (repeat (:dtype c)) (into (vec a) b))) a b)))
        applied (fn [xs a] (vec (per-carry (mapv #(assoc %1 :x %2) carries xs)
                                           (fn [c a] (emit (:apply c) (repeat (:dtype c)) (into [(:x c)] a))) a)))
        slot-ids (range (count slots))
        ;; w holds the states of a round, y the results of a step on them.
        cells (fn [array t] (mapv #(str array % "[" t "]") slot-ids))
        fits? (fn [dtypes] (<= (* width (transduce (map ir/element-bytes) + dtypes)) stack-bytes))
        round-arrays (fn []
                       (when-not (fits? (concat per-slot per-slot))
                         (throw (ex-info "Groups too wide" {:declined :width :width width :states (count slots)})))
                       (doseq [array ["w" "y"] [j d] (map-indexed vector per-slot)]
                         (line (name d) " " array j "[" width "] __attribute__((aligned(64)));")))
        copy-back (fn [from to] (open "for (long t = " from "; t < " to "; ++t)") (assign per-slot (cells "w" "t") (cells "y" "t")) (close))
        groups (fn []
                 (round-arrays)
                 (open "for (long g = from; g < to; ++g)")
                 (line "const long lo = g * " width " * chunk;")
                 (line "const long m = n - lo < " width " * chunk ? n - lo : " width " * chunk;"))
        ;; The loop over a round. A whole one has a constant number of iterations.
        each (fn [f]
               (open "if (active == " width ")") (open "for (long t = 0; t < " width "; ++t)") (f) (close) (close)
               (open "else") (open "for (long t = 0; t < active; ++t)") (f) (close) (close))
        ;; The state of the element i, after its rows are stored.
        element (fn []
                  (let [out (emit f types (operands))]
                    (store rows (subvec out (count slots)) "i")
                    (subvec out 0 (count slots))))
        states (fn [] (each #(do (line "const long i = " (index "lo + r + t") ";") (assign per-slot (cells "w" "t") (element)))))
        ;; Neighbours are combined until one state is left, and put into w[0].
        ;; The levels of a whole round are loops of constant length, from one array to the other.
        pairs (fn [from to] (assign per-slot (cells to "t") (compose (cells from "2 * t") (cells from "2 * t + 1"))))
        tree (fn []
               (open "if (active == " width ")")
               (loop [c width from "w" to "y"]
                 (if (< 1 c)
                   (do (open "for (long t = 0; t < " (quot c 2) "; ++t)") (pairs from to) (close)
                       (when (odd? c) (assign per-slot (cells to (quot c 2)) (cells from (dec c))))
                       (recur (quot (inc c) 2) to from))
                   (when (= "y" from) (assign per-slot (cells "w" 0) (cells "y" 0)))))
               (close)
               (open "else")
               (open "for (long c = active; c > 1; c = (c + 1) / 2)")
               (open "for (long t = 0; t < c / 2; ++t)") (pairs "w" "y") (close)
               (open "if (c % 2)") (assign per-slot (cells "y" "c / 2") (cells "w" "c - 1")) (close)
               (copy-back 0 "(c + 1) / 2") (close) (close))
        rounds (fn [] (open "for (long r = 0; r < m; r += " width ")") (line "const long active = m - r < " width " ? m - r : " width ";"))]
    (doseq [[x h] held] (line "const " (name (:dtype (values x))) " " h " = " (at x 0) ";"))
    (case kind
      :map (do (open "for (long i = from; i < to; ++i)")
               (store rows (emit f types (operands)) "i") (close))
      :sequential
      ;; A part that is not the first goes on where the last one stopped.
      (let [cs (define "c" dtypes (map (fn [x final] (str "from ? " (at final 0) " : " (scalar x))) identities finals))
            {:keys [ahead crossing worth?] :as parts} (split f k types)
            among (fn [ids] (mapv rows ids))]
        (if (and worth? (pos? k) (fits? crossing))
          ;; What needs no carry is computed for a round at once, and folded in order.
          (let [zs (map (fn [j] (str "z" j "[t]")) (range))]
            (doseq [[j d] (map-indexed vector crossing)] (line (name d) " z" j "[" width "] __attribute__((aligned(64)));"))
            (open "for (long q = from; q < to; q += " width ")")
            (line "const long active = to - q < " width " ? to - q : " width ";")
            (each (fn []
                    (line "const long i = " (index "q + t") ";")
                    (let [out (emit ahead types (operands))]
                      (doseq [[z x] (map vector zs (subvec out 0 (count crossing)))] (line z " = " x ";"))
                      (store (among (:rows parts)) (subvec out (count crossing)) "i"))))
            (open "for (long t = 0; t < active; ++t)")
            (line "const long i = " (index "q + t") ";")
            (let [out (emit (:step parts) (into (vec dtypes) crossing) (into cs (map #(bind %1 %2) crossing zs)))]
              (store (among (:rest parts)) (subvec out k) "i")
              (assign dtypes cs (subvec out 0 k)))
            (close) (close))
          (do (open "for (long p = from; p < to; ++p)")
              (line "const long i = " (index "p") ";")
              (let [out (emit f (into (vec dtypes) types) (into cs (operands)))]
                (store rows (subvec out k) "i")
                (assign dtypes cs (subvec out 0 k)))
              (close)))
        (store finals cs 0))
      :blocks
      (do (groups)
          (if strided?
            (do (line "const long active = m < " width " ? m : " width ";")
                (line "long r = 0;")
                (states)
                (open "for (r = " width "; r < m; r += " width ")")
                (line "const long active = m - r < " width " ? m - r : " width ";")
                (each #(do (line "const long i = " (index "lo + r + t") ";")
                           (assign per-slot (cells "w" "t") (compose (cells "w" "t") (element)))))
                (close)
                (tree)
                (store slots (cells "w" 0) "g"))
            (let [as (define "a" per-slot (repeat (count slots) "0"))]
              (rounds)
              (states)
              (tree)
              (open "if (r)") (assign per-slot as (compose as (cells "w" 0))) (close)
              (open "else") (assign per-slot as (cells "w" 0)) (close)
              (close)
              (store slots as "g")))
          (close))
      :combine
      (let [cs (define "c" dtypes (map scalar identities))]
        (open "for (long g = 0; g < blocks; ++g)")
        (store starts cs "g")
        (assign dtypes cs (applied cs (mapv #(at % "g") slots)))
        (close)
        (store finals cs 0))
      :rows
      (do (groups)
          (let [cs (define "c" dtypes (map #(at % "g") starts))
                step-types (into (vec dtypes) types)]
            (rounds)
            (states)
            ;; The states of the elements up to t.
            (open "for (long d = 1; d < active; d *= 2)")
            (open "for (long t = d; t < active; ++t)")
            (assign per-slot (cells "y" "t") (compose (cells "w" "t - d") (cells "w" "t"))) (close)
            (copy-back "d" "active") (close)
            ;; Those of the elements before t.
            (open "for (long t = 1; t < active; ++t)") (assign per-slot (cells "y" "t") (cells "w" "t - 1")) (close)
            (assign per-slot (cells "y" 0) (repeat (count slots) "0"))
            (each (fn []
                    (line "const long i = " (index "lo + r + t") ";")
                    (let [xs (mapv #(bind %1 (str "t ? " %3 " : " %2)) dtypes cs (applied cs (cells "y" "t")))]
                      (store rows (subvec (emit step step-types (into xs (operands))) k) "i"))))
            (assign dtypes cs (applied cs (cells "w" "active - 1")))
            (close) (close))))
    @lines))

(def ^:private prelude (delay (str (slurp (io/resource "raster/compiler/backend/cpu.h")) @kernel/functions)))

(defn module
  "The C text of a schedule for groups of `width`, or a decline as data. It has
  the :kernels and :functions of `kernel/module`, one `static` function for each kernel, and one function
  that a caller sees:

    long run(<arrays>, <numbers>, char* w, const long* a, long only, long from, long to)

  It runs all launches in order, or the launch `only` over the units `from` to
  `to`. :arrays and :numbers are the values that the caller gives, in this order.
  Every other value is in the workspace w, from the byte that `a` has for its
  place in :inside. After these places, `a` has :n, :chunk and :blocks of each
  kernel, and then the sizes of the program. The result is 0, or i + 1 when an index that the value i of :checked gives, or that
  is one for it, is out of range. Then nothing is known of what was written, so a program that writes an input and checks an
  index is declined."
  [{:keys [launches program values permissions] :as schedule} width]
  (try
    (let [[_ {:keys [inputs destinations] facts :values} equations] program
          _ (when (and (seq destinations) (some ir/checks-index? equations))
              (throw (ex-info "A check after a write" {:declined :checked-write})))
          checked (vec (sort (keys facts)))
          wrong (zipmap checked (rest (range)))
          size-names (zipmap (ir/sizes program) (range))
          dialect (kernel/with-functions dialect permissions)
          kernels (kernel/kernels schedule width)
          array? #(seq (:shape (facts %)))
          arrays (into (filterv array? inputs) (workspace/own-outputs program))
          numbers (filterv (complement array?) inputs)
          given (into {} (map-indexed (fn [i x] [x (str "p" i)])) (concat arrays numbers))
          inside (into [] (comp (mapcat :parameters) (map :name) (remove #(or (given %) (keyword? %) (and (vector? %) (= :size (first %))))) (distinct)) kernels)
          place (zipmap inside (range))
          a (fn [i j] (str "a[" (+ (count inside) (* 3 i) j) "]"))
          size-place (fn [s] (str "a[" (+ (count inside) (* 3 (count kernels)) (size-names s)) "]"))
          pointer #(str (name (:dtype (values %))) "*")
          signature (fn [{:keys [c-name dtype kind]}]
                      (str (when (= :input kind) "const ") (name dtype) (if (= :scalar kind) " " "* restrict ") c-name))
          call (fn [i {:keys [name parameters]} from to]
                 (str name "("
                      (str/join ", " (concat (for [{x :name} parameters]
                                               (or (given x) (some->> ({:n 0 :chunk 1 :blocks 2} x) (a i))
                                                   (when (and (vector? x) (= :size (first x))) (size-place (second x)))
                                                   (str "(" (pointer x) ")(w + a[" (place x) "])")))
                                             [from to]))
                      ");"))
          units (fn [i kind] (a i (if (#{:map :sequential :nest} kind) 0 2)))
          run-one (fn [i {:keys [kind] :as k} from to]
                    (if (= :nest kind) (str "{ const long e = " (call i k from to) " if (e) return e; }") (call i k from to)))
          texts (mapv (fn [{:keys [name parameters]} launch]
                        (str "static __attribute__((noinline)) " (if (:source launch) "long " "void ") name "("
                             (str/join ", " (concat (map signature parameters) ["long from" "long to"])) ") {\n"
                             (str/join "\n" (if (:source launch)
                                              (nest schedule dialect parameters wrong launch)
                                              (body schedule width dialect parameters launch))) "\n}\n"))
                      kernels launches)]
      {:target :c :width width :kernels kernels :functions (kernel/called dialect) :arrays arrays :numbers numbers :inside inside :checked checked
       :source (str (when-let [n (:vector-bytes (:target schedule))] (str "#define RSTR_VECTOR " n "\n")) @prelude "\n" (str/join "\n" texts)
                    "\nlong run(" (str/join ", " (concat (for [x arrays] (str (pointer x) " " (given x)))
                                                         (for [x numbers] (str (name (:dtype (values x))) " " (given x)))
                                                         ["char* w" "const long* a" "long only" "long from" "long to"])) ") {\n"
                    "switch (only) {\n"
                    (str/join (for [[i k] (map-indexed vector kernels)] (str "case " i ": " (run-one i k "from" "to") " return 0;\n")))
                    "}\n"
                    (str/join "\n" (for [[i {:keys [kind] :as k}] (map-indexed vector kernels)] (run-one i k "0" (units i kind))))
                    "\nreturn 0;\n}\n")})
    (catch clojure.lang.ExceptionInfo e
      (if (:declined (ex-data e)) (ex-data e) (throw e)))))
