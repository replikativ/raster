(ns raster.compiler.backend.c-nest
  "Print a checked nest for either a range of CPU units or a device work-item."
  (:require [clojure.string :as str]
            [raster.compiler.backend.c-scalar :as scalar]
            [raster.compiler.backend.intrinsics :as intrinsics]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.ir.places :as places]
            [raster.compiler.ir.scalar-op :as scalar-op]))

(def stack-bytes "Maximum temporary array bytes on a CPU thread." 262144)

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

(defn- grid-point
  "Decode a row-major work-item. A strip pads its last axis so the group
  has a single outer coordinate. The inactive lanes must reach barriers."
  [line {:keys [item group]} {:keys [width axes tile]} extent index]
  (line "long linear = " group " * (long)" width " + " item ";")
  (when-not tile (line "if (linear >= n) return;"))
  (doseq [[i d] (reverse axes)]
    ;; A constant zero extent has no launch. Avoid a literal division by zero.
    (let [n (extent (if (= d 0) 1 d))
          strip? (and tile (= i (first (peek axes))))
          size (if strip? (str "((" n " + " (dec width) "L) / " width " * " width ")") n)]
      (line "const long " (index i) " = linear % " size ";")
      (when strip? (line "const int active = " (index i) " < " n ";"))
      (line "linear /= " size ";"))))

(defn- shared-fold
  "Every lane copies and waits, including a partial last group. Only active
  lanes evaluate the step. A second barrier protects the next overwrite."
  [{:keys [line fresh]} {:keys [shared barrier item]} {:keys [width tile]}
   i n down? dtype reads operand step]
  (let [{:keys [depth ports]} tile
        buffers (mapv (fn [p] [p (fresh) (dtype (first (reads p)))]) ports)
        position (if down? (str n " - 1 - base - slot") "base + slot")]
    (doseq [[_ b d] buffers] (line shared (name d) " " b "[" depth "];"))
    (line "for (long base = 0; base < " n "; base += " depth "L) {")
    (line "const long count = " n " - base < " depth " ? " n " - base : " depth ";")
    (line "for (long slot = " item "; slot < count; slot += " width ") {")
    (line "const long " i " = " position ";")
    (doseq [[p b d] buffers] (line b "[slot] = " (operand (reads p) d) ";"))
    (line "}")
    (line barrier)
    (line "if (active) for (long slot = 0; slot < count; ++slot) {")
    (line "const long " i " = " position ";")
    (step (into {} (map (fn [[p b]] [p (str b "[slot]")])) buffers))
    (line "}")
    (line barrier)
    (line "}")))

(defn- access
  "Use the same index proofs, offsets and boundary values for ordered and cooperative reads."
  [dialect {:keys [bind line]} axes values where number extent in-block at scalar copied wrong]
  (let [dtype (comp :dtype values)
        backend {:axes axes :values values :where where :atom number :extent extent :sure in-block
                 :op (fn [op a b] (str "(" a " " op " " b ")"))
                 :bind (partial bind :long)
                 :load (fn [x offset] (bind (dtype x) (at x offset)))
                 :within (fn [a b] (str "0 <= " a " && " a " < " b))
                 :small (fn [a] (str "-" ir/most-elements "L < " a " && " a " < " ir/most-elements "L"))
                 :check (fn [condition x] (line "if (!(" condition ")) return " (wrong x) ";"))}
        offset (fn [x at] (:offset (places/place backend x at false)))
        operand (fn [r d]
                  (cond (and (vector? r) (copied (first r))) (bind d (copied (first r)))
                        (ir/rank-zero? r) (scalar (first r))
                        (not (vector? r)) (bind d (places/index backend r))
                        (= 2 (count r)) (bind d (at (first r) (offset (first r) (second r))))
                        :else (let [{:keys [offset inside]} (places/place backend (first r) (second r) true)]
                                (bind d (if (seq inside)
                                          (str "(" (str/join " && " inside) ") ? " (at (first r) offset) " : " (scalar/literal dialect (nth r 2)))
                                          (at (first r) offset))))))]
    {:offset offset :operand operand}))

(defn group-operands
  "Decode the row-major mapped point and folded position of a block lane."
  [dialect {:keys [line] :as w} [_ {:keys [values where]}] c-name at scalar
   {:keys [axes over] :as domain} reads types]
  (let [all (ir/axes-of domain)
        index (zipmap (map first all) (map #(str "i" %) (range)))
        extent (fn [x] (if (integer? x) (str x "L") (:c-name (c-name [:size x]))))
        number #(or (index %) (extent %))
        wrong #(throw (ex-info "Dynamic check on device" {:declined :index :value %}))
        {:keys [operand]} (access dialect w all values where number extent #{} at scalar (constantly nil) wrong)]
    (doseq [[coord axes] [["segment" axes] ["i" over]] :when (seq axes)]
      (line "long q_" coord " = " coord ";")
      (doseq [[x d] (reverse axes)]
        (let [n (extent (if (= d 0) 1 d))]
          (line "const long " (index x) " = q_" coord " % " n ";")
          (line "q_" coord " /= " n ";"))))
    (mapv operand reads types)))

(defn emit
  "The lines of a group of equations (`raster.compiler.passes.nest`): its loops, as the tree says. The last node at the top is cut
  into units, and gets those `from` to `to`. What is before it runs with the first ones. The loops under a copy that is written back are there up to three times: for
  whole blocks, whose lengths are constants, so that the C compiler has the copy in registers, for whole ones of the innermost axis only, and for any. The innermost loop over a whole block
  is written in vectors where this is possible, as not every C compiler finds them. A place that a table gives is checked before it is used. The
  function returns the number that `wrong` has for a value when an index from it, or for it, is out of range."
  [{:keys [program target]} dialect parameters wrong {:keys [locals grid] {:keys [equations tree values places] :as group} :source}]
  (let [{:keys [lines line bind fresh] :as w} (scalar/writer)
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
        scalar #(if (symbol? %) (or (held %) (@numbers %) (at % 0)) (scalar/literal dialect %))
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
                {:keys [operand offset]} (access dialect w (or (:domain extra) (ir/axes-of attrs)) values where
                                                 number extent in-block at scalar (partial copied scope) wrong)
                point (fn [carries shared]
                        (let [load #(or (get shared %1) (operand %2 %3))]
                          (scalar/emit-region dialect w f types (into (vec carries) (mapv load (range) reads (subvec types k))))))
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
                                         {:constant #(all (scalar/literal dialect %)) :apply (fn [op args d] (fresh-vector (apply (lanewise op d) args)))})]
                       (doseq [[y x] (map vector results xs)] (line "rstr_store_" t "(&" (copied scope y) ", " x ");")))
              :point (store results (point [] nil))
              :start (store results (map scalar identities))
              :step (store results (point (mapv (fn [y] (bind (dtype y) (or (copied scope y) (at y (offset y (places y)))))) results) nil))
              :add (let [[y] results d (dtype y) [x] (point [] nil) place (bind :long (offset y (places y)))]
                     (line (at y place) " = "
                           (first (scalar/emit-region dialect w (list 'lambda '[a b] (list 'region [] [(list scalar-op/accumulation 'a 'b)])) [d d] [(at y place) x]))
                           ";"))
              :fold (let [carries (vec (repeatedly k fresh))
                          step (fn [shared]
                                 (let [out (point carries shared)]
                                   (store (subvec results k) (subvec out k))
                                   ;; All at once: an x may be the old value of another name.
                                   (doseq [[c x] (mapv vector carries (mapv bind dtypes (subvec out 0 k)))] (line c " = " x ";"))))]
                      ;; A part that is not the first goes on where the last one stopped.
                      (doseq [[c d x y] (map vector carries dtypes identities results)]
                        (line (name d) " " c " = " (when extra (str "from ? " (at y 0) " : ")) (scalar x) ";"))
                      (if (:tile grid)
                        (let [[[i d]] over]
                          (shared-fold w dialect grid (index i) (extent d) (= :right order) dtype reads operand step)
                          (open "if (active)"))
                        ((reduce (fn [inside [j [i]]] #(around scope i (= :right order) (and extra (zero? j)) inside))
                                 #(step nil) (reverse (map-indexed vector over)))))
                      (store (subvec results 0 k) carries)
                      (when (:tile grid) (close))))))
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
    (if grid
      (do (grid-point line dialect grid extent index)
          (write false (:leaf grid)))
      (do (write true (peek tree))
          (line "return 0;")))
    @lines))
