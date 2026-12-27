(ns raster.compiler.ir.compose
  "Put ordered programs together. A program is a function of its inputs, so one
  that follows another is a substitution of names, and a fixed argument a
  constant. No equation is changed, moved or removed."
  (:require [raster.compiler.ir.ordered :as ir]))

(defn- decline! [ok reason data]
  (when-not ok (throw (ex-info "Programs that do not compose" (assoc data :declined reason)))))

(defn- used [[_ {:keys [values sizes]} body]]
  (-> (set (keys values)) (into sizes) (into (map second) body)))

(defn- fresh
  "A name for each of `names`, itself where `taken` has it not."
  [taken names]
  (second
   (reduce (fn [[taken renamed] id]
             (let [id' (first (remove taken (cons id (map #(symbol (str id "_" %)) (range)))))]
               [(conj taken id') (assoc renamed id id')]))
           [(set taken) {}] names)))

(defn fix
  "The program with the scalar `input` fixed to the number x, of its carrier."
  [[tag facts body outputs :as program] input x]
  (ir/validate! program)
  (let [{:keys [shape dtype]} (get-in facts [:values input])]
    (decline! (and (some #{input} (:inputs facts)) (= [] shape)) :input {:input input})
    (let [id (get (fresh (used program) '[fixed]) 'fixed)
          equation (list '= id [input] (list 'scalar {:index 'i :extent 1} [] []
                                             (list 'lambda [] (list 'region [] [(ir/literal dtype x)]))))]
      (ir/validate!
       (list tag (-> facts
                     (update :inputs (fn [inputs] (vec (remove #{input} inputs))))
                     (assoc-in [:equations id] {:effects #{} :aliases {}}))
             (into [equation] body) outputs)))))

(defn- root [same d] (if-let [d' (same d)] (recur same d') d))

(defn- joined
  "The dimensions made one by `pairs` of them, as a map from a size to what
  stands for it: a number where there is one, else that of the first program."
  [pairs]
  (reduce (fn [same [a b]]
            (let [a (root same a) b (root same b)]
              (cond (= a b) same
                    (symbol? b) (assoc same b a)
                    (symbol? a) (assoc same a b)
                    :else (decline! false :size {:sizes [a b]}))))
          {} pairs))

(defn chain
  "`p`, and then `q` with its inputs of the map `wiring`, {input-of-q value-of-p},
  taken from there. The rest are inputs after those of p, and the outputs of q
  come after `kept`, outputs of p (all by default). A name of q that p has too is
  another one here; `:renamed` of the metadata maps those of q. Neither has a
  declared write: place a row of the result."
  ([p q wiring] (chain p q wiring (peek (vec p))))
  ([[tag pf pbody pouts :as p] [_ qf qbody qouts :as q] wiring kept]
   (ir/validate! p) (ir/validate! q)
   (decline! (not-any? :destinations [pf qf]) :destination {})
   (doseq [[input value] wiring
           :let [[a b] [(get-in qf [:values input]) (get-in pf [:values value])]]]
     (decline! (and (some #{input} (:inputs qf)) b (= (:dtype a) (:dtype b))
                    (= (count (:shape a)) (count (:shape b))))
               :wiring {:input input :value value}))
   (decline! (every? (set pouts) kept) :output {:kept kept})
   (let [renamed (merge (fresh (used p) (remove wiring (sort (used q)))) wiring)
         rename #(get renamed % %)
         sizes (into (set (:sizes pf)) (map rename) (:sizes qf))
         same (joined (for [[input value] wiring
                            [a b] (map vector (get-in pf [:values value :shape]) (get-in qf [:values input :shape]))]
                        [a (rename b)]))
         dim #(if (contains? sizes %) (root same %) %)
         shaped (fn [values] (update-vals values #(update % :shape (partial mapv dim))))
         extents (fn [attrs] (reduce #(if (contains? %1 %2) (update %1 %2 dim) %1) attrs [:extent :groups]))
         resized (fn [[eq id results [kind attrs & more]]]
                   (list eq id results (list* kind (extents attrs) more)))
         ;; Parameters and locals of a lambda are names of its own scope.
         moved (fn [[eq id results [kind attrs arrays captures & lambda]]]
                 (list eq (rename id) (mapv rename results)
                       (list* kind (cond-> (reduce #(if (contains? %1 %2) (update %1 %2 rename) %1) attrs [:extent :groups])
                                     (:identities attrs) (update :identities (partial mapv rename)))
                              (mapv rename arrays) (mapv rename captures) lambda)))
         values (merge (update-keys (update-vals (:values qf) #(update % :shape (partial mapv rename))) rename)
                       (:values pf))
         body (mapv resized (into pbody (map moved) qbody))
         facts {:inputs (into (:inputs pf) (comp (remove wiring) (map rename)) (:inputs qf))
                :values (shaped values) :effects #{}
                :sizes (vec (distinct (filter symbol? (map dim (concat (:sizes pf) (map rename (:sizes qf)))))))
                :equations (zipmap (map second body) (repeat {:effects #{} :aliases {}}))}]
     (with-meta (ir/validate! (list tag facts body (into (vec kept) (map rename) qouts)))
       {:renamed renamed}))))
