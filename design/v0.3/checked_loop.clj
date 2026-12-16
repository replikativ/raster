(ns checked-loop
  "Loop experiment. Add observations at transitions of a checked V1 region.
  The resolved interpreter still executes every primal operation and branch."
  (:require [checked-ad :as ad]
            [checked-linear :as lin]
            [raster.compiler.core.resolved :as ir]
            [raster.compiler.core.types :as types]))

;; A layout lists [lexical slot, tangent representative] for active slots.
;; Carries can duplicate, permute or drop sources, including captured inputs.
;; Keep one cotangent per distinct source, never per equal numeric value.
(defn- transition [moves active]
  (let [pairs (keep (fn [[dst src]] (when-some [id (active src)] [dst id])) moves)
        reps (into {} (map (fn [[dst id]] [id dst])) (reverse pairs))]
    {:layout (mapv (fn [[dst id]] [dst (reps id)]) pairs)
     :outputs (vec (distinct (map second pairs)))}))

(defn- kernel [classes ops bindings moves result layout]
  (let [step (fn [[active rows] [id [kind site args]]]
               (let [terms (when (= kind :call)
                             (ad/edges (ops site) args active #(vector :read %)))]
                 (if (seq terms)
                   [(assoc active id id) (conj rows [id (classes id) terms])]
                   [active rows])))
        [active rows] (reduce step [(into {} layout) []] bindings)
        {next-layout :layout outputs :outputs}
        (if moves (transition moves active) {:outputs [(active result)]})
        rows (ad/live-rows rows outputs)
        ports (fn [ids] (mapv #(vector % (classes %)) ids))
        reads (into #{} (keep (fn [[_ k]] (second k))) (mapcat last rows))
        program {:inputs (ports (distinct (map second layout)))
                 :outputs (if moves (ports outputs) [[(first outputs) (classes result)]])
                 :rows rows :residuals (select-keys classes reads)}]
    (assoc (lin/prepare program) :layout next-layout)))

;; Consecutive uses of the same kernel need only one count plus the actual
;; varying residuals. No row, branch token or empty frame per iteration.
(defn- record-step [runs k stable varying]
  (let [last-run (peek runs)
        same? (identical? k (:kernel last-run))
        run (if same? last-run {:kernel k :count 0 :stable stable :frames []})]
    (conj (if same? (pop runs) runs)
          (cond-> (update run :count inc)
            (seq varying) (update :frames conj varying)))))

(defn- execute [runs reverse? args]
  (reduce
   (fn [args {:keys [kernel stable frames count]}]
     (let [f (if reverse? (:backward kernel) (:forward kernel))]
       (loop [i 0 args args]
         (if (= i count) args
             (let [saved (if (empty? frames) stable
                             (into stable (frames (if reverse? (- count i 1) i))))]
               (recur (inc i) (f saved args)))))))
   args (if reverse? (rseq runs) runs)))

(defn linearize [plan args]
  (let [{:keys [region ops targets tags parameters result]} (ad/prepare-primal plan args)
        {:keys [params body]} region
        [kind slots inits header] (:exit body)
        _ (ad/admit! (= kind :loop) :loop-shape)
        classes (into {} (keep-indexed (fn [i tag]
                                         (let [c (types/primitive-info tag)]
                                           (when (ad/fp? c) [i c])))
                                       tags))
        outer (filterv classes (into params (map first (:bindings body))))
        inputs (filterv classes params)
        _ (ad/admit! (= (mapv classes inputs) (filterv ad/fp? parameters)) :loop-inputs)
        moves (fn [sources] (into (mapv vector outer outer) (map vector slots sources)))
        layout (volatile! (mapv vector inputs inputs))
        runs (volatile! [])
        calls (volatile! targets)
        ;; Checked slot IDs index the frontend tag vector. Observations
        ;; live beyond it and have no consumers in the original region.
        fresh (volatile! (count tags))]
    (letfn [(observe [block bindings moves result-id]
              (ad/admit! (not-any? #(= :block (first (second %))) bindings) :loop-block)
              (let [id (vswap! fresh inc)
                    site (keyword "checked-loop" (str id))
                    _ (ad/admit! (not (contains? @calls site)) :loop-site)
                    candidates (vec (distinct (mapcat (fn [[_ [kind op ids]]]
                                                        (when (= kind :call)
                                                          (keep second (ad/partials (ops op) ids)))) bindings)))
                    cache (volatile! {})
                    capture (fn [& values]
                              (let [k (or (get @cache @layout)
                                          (let [k (kernel classes ops bindings moves result-id @layout)]
                                            (vswap! cache assoc @layout k)
                                            k))
                                    reads (:residuals (:program k))]
                                (if (empty? reads)
                                  (vswap! runs record-step k {} {})
                                  (let [saved (select-keys (zipmap candidates values) (keys reads))]
                                    (vswap! runs record-step k (select-keys saved outer)
                                            (apply dissoc saved outer))))
                                (vreset! layout (:layout k))))]
                (vswap! calls assoc site capture)
                (update block :bindings conj [id [:call site candidates]])))
            (walk [path {:keys [bindings exit] :as block}]
              (let [path (into path bindings)
                    [kind arg yes no] exit]
                (case kind
                  :if (assoc block :exit [:if arg (walk path yes) (walk path no)])
                  :recur (observe block path (moves arg) nil)
                  :return (observe block path nil arg)
                  (ad/admit! false :nested-loop))))]
      (let [body (-> (observe body (:bindings body) (moves inits) nil)
                     (assoc :exit [:loop slots inits (walk [] header)]))
            value (ir/interpret (assoc region :body body) @calls args)
            schedule @runs]
        (ad/admit! (= result (class value)) :result)
        {:value value :domain (mapv classes inputs) :runs schedule
         :forward #(execute schedule false %)
         :backward #(execute schedule true %)}))))
