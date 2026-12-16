(ns checked-linear
  "Unscheduled linear programs for the checked AD experiment.
  Tangent IDs and saved primal IDs are independent namespaces.")

(defn- check [ok reason]
  (when-not ok (throw (ex-info "Invalid linear program" {:declined reason}))))

(defn- tuple? [n x] (and (vector? x) (= n (count x))))
(defn- carrier? [c] (or (= c Double) (= c Float)))
(defn- define-slot [env id c]
  (check (and (nat-int? id) (carrier? c) (not (contains? env id))) :definition)
  (assoc env id c))

(defn validate [{:keys [inputs rows outputs residuals] :as program}]
  (check (and (vector? inputs) (vector? rows) (vector? outputs) (map? residuals)
              (every? #(tuple? 2 %) (concat inputs outputs))
              (every? #(tuple? 3 %) rows)
              (every? nat-int? (keys residuals)) (every? carrier? (vals residuals))) :shape)
  (let [env (reduce (fn [env [id c]] (define-slot env id c)) {} inputs)
        env (reduce
             (fn [env [id c terms]]
               (check (and (vector? terms) (seq terms) (every? #(tuple? 2 %) terms)) :terms)
               (doseq [[src k] terms]
                 (check (contains? env src) :source)
                 (check (or (nil? k) (carrier? (class k))
                            (and (tuple? 2 k) (= :read (first k))
                                 (contains? residuals (second k)))) :coefficient))
               (define-slot env id c))
             env rows)]
    (doseq [[id c] outputs]
      (check (and (carrier? c) (or (nil? id) (= c (env id)))) :output)))
  program)

(defn transpose-rows
  "Reverse data dependencies. Give each output occurrence a separate seed.
  Preserve operand order within a row and reverse execution order across rows."
  [checked-program adjoint]
  (let [{:keys [inputs rows outputs residuals]} checked-program
        seeds (mapv (fn [i [_ c]] [i c]) (range) outputs)
        pending (reduce-kv (fn [m i [id]]
                             (if (nil? id) m (update m id (fnil conj []) [i nil])))
                           {} outputs)]
    (loop [todo (concat (rseq rows) inputs) pending pending out [] results []]
      (if-let [[id c terms] (first todo)]
        (let [edges (pending id)
              dst (when edges (+ (count seeds) (count out)))
              remaining (dissoc pending id)]
          (recur (next todo)
                 (if edges
                   (reduce (fn [m [src k]] (update m src (fnil conj []) [dst (when k (adjoint k))]))
                           remaining terms)
                   remaining)
                 (if edges (conj out [dst c edges]) out)
                 (if terms results (conj results [dst c]))))
        {:inputs seeds :rows out :outputs results :residuals residuals}))))

(defn transpose [program]
  (validate (transpose-rows (validate program) identity)))

(defn- project [c x] (if (= c Float) (unchecked-float x) (double x)))

(defn evaluator
  "A missing seed skips its edge. A numeric zero participates in arithmetic.
  Round each contribution and each ordered addition in its destination."
  [program]
  (let [{:keys [inputs outputs residuals rows]} (validate program)]
    (fn evaluate [saved args]
      (check (and (map? saved) (= residuals (update-vals saved class))) :residuals)
      (check (and (= (count inputs) (count args))
                  (every? true? (map (fn [[_ c] x] (or (nil? x) (= c (class x)))) inputs args)))
             :arguments)
      (let [step (fn [env [id c terms]]
                   (assoc env id
                          (reduce
                           (fn [sum [src k]]
                             (if-some [x (env src)]
                               (let [v (project c (cond (nil? k) x
                                                        (vector? k) (* (saved (second k)) x)
                                                        :else (* k x)))]
                                 (if (nil? sum) v (project c (+ sum v))))
                               sum))
                           nil terms)))
            env (reduce step (zipmap (map first inputs) args) rows)]
        (mapv (fn [[id]] (env id)) outputs)))))

(defn run [program saved args]
  ((evaluator program) saved args))

(defn prepare [program]
  (let [transpose (delay (transpose program))
        back (delay (evaluator @transpose))]
    {:program program :transpose transpose :forward (evaluator program)
     :backward (fn [saved seeds] (@back saved seeds))}))
