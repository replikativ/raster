(ns raster.compiler.passes.launch
  "The calling convention of a scheduled program. Before emitting code,
  give each launch its ordered parameters, physical extent, work-group
  width and static shared bytes. Bind concrete sizes separately at call
  time. Neither operation loads a backend or inspects a device."
  (:require [raster.compiler.ir.input-storage :as storage]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.schedule :as schedule]))

(defn buffer?
  "Arrays and explicitly resident rank-zero ports cross the ABI by address."
  [{:keys [program resident-scalars]} x]
  (or (contains? resident-scalars x) (seq (:shape (get-in (second program) [:values x])))))

(defn- parameters
  "The parameters of a launch in order: a buffer once per storage, then scalar
  inputs by value, then what the caller computes from the size."
  [{:keys [program values] :as schedule} {:keys [kind reads rows finals slots starts identities source locals domain]}]
  (let [[_ {:keys [inputs destinations] facts :values}] program
        by-value? #(and (some #{%} inputs) (not (buffer? schedule %)))
        place #(get destinations % %)
        ;; Of a group: what it reads and has not written, and what it writes and others need or has more than one number.
        made (into [] (mapcat #(nth % 2)) (:equations source))
        needed (when source (remove (set made) (mapcat ir/operands (:equations source))))
        scalars (if source
                  (filter #(empty? (:shape (facts %))) needed)
                  (concat (map first (filter ir/rank-zero? reads)) (filter symbol? identities)))
        [slots-read slots-written starts-read starts-written]
        (case kind :blocks [[] slots [] []] :combine [slots [] [] starts] :rows [[] [] starts []] [[] [] [] []])
        reads (concat (map place (if source (filter #(seq (:shape (facts %))) needed) (map first (filter #(and (vector? %) (seq (second %))) reads))))
                      (remove by-value? scalars) slots-read starts-read)
        writes (concat (remove (or locals #{}) finals) (map place (if source (remove locals made) rows)) slots-written starts-written)
        read? (set reads) written? (set writes)]
    (vec (concat
          (map-indexed (fn [i x]
                         (let [encoding (get-in schedule [:input-storage x])]
                           (cond-> {:name x :c-name (str "b" i) :dtype (:dtype (values x))
                                    :kind (cond (not (written? x)) :input (read? x) :inout :else :output)}
                             encoding (assoc :storage encoding))))
                       (distinct (concat reads writes)))
          (map-indexed (fn [i x] {:name x :c-name (str "s" i) :dtype (:dtype (values x)) :kind :scalar})
                       (distinct (filter by-value? scalars)))
          (map (fn [x] {:name x :c-name (name x) :dtype :long :kind :scalar})
               (case kind (:map :sequential :grid) [:n] :combine [:blocks] :nest [] (cond-> [:n :chunk] domain (conj :blocks))))
          (when (or source (and domain (= kind :blocks)))
            (map-indexed (fn [i size] {:name [:size size] :c-name (str "n" i) :dtype :long :kind :scalar}) (ir/sizes program)))))))

(defn kernels
  "What is known of the kernels of a schedule for work-groups of `width` before
  emission. There is one entry per launch in program order."
  [{:keys [launches] :as schedule} width]
  (let [{:keys [inputs values destinations]} (second (:program schedule))]
    (doseq [[x encoding] (:input-storage schedule)]
      (when-not (and (some #{x} inputs) (not (some #{x} (vals destinations))))
        (throw (ex-info "Encoding requires a read-only input" {:declined :input-storage :input x})))
      (storage/byte-count encoding (values x))))
  (mapv (fn [i {:keys [kind equation equations extent carries points] :as launch}]
          (let [one? (#{:sequential :nest} kind)
                threads (cond one? 1 (#{:map :grid} kind) (get schedule :map-width width) :else width)
                tile (get-in launch [:grid :tile])]
            {:name (str "k" i) :kind kind :equations (or equations [equation]) :points (or points [[]])
             ;; Derive both padding and indexing from the selected kernel width.
             :extent (if tile (into [:strips threads] (rest extent)) extent)
             :width threads :parameters (parameters schedule launch)
             :shared-bytes (or (:bytes tile)
                               (if one? 0 (schedule/shared-bytes width carries)))}))
        (range) launches))

(defn sizes
  "What a launch of a kernel over n elements needs: its number of work-groups, and the
  numbers of its parameters :n, :chunk and :blocks. `cut` is that of
  `schedule/blocks`, with the width of the module. No launch is needed when `:groups` is 0."
  [{:keys [kind width]} units cut]
  (if-let [{:keys [n segments]} (schedule/partition-for kind units cut)]
    (let [{:keys [chunk blocks]} (schedule/blocks n cut)]
      {:groups (case kind (:map :grid) (cond-> (quot n width) (pos? (rem n width)) inc)
                     (:sequential :combine :nest) segments (*' segments blocks))
       :numbers {:n n :chunk chunk :blocks blocks}})
    {:groups 0}))
