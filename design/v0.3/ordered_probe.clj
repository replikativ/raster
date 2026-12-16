(ns ordered-probe
  "Map and fold loss, plus all-input JVP and VJP, through the schedule explorer."
  (:require [joint :as j] [joint-soac :as bridge] [joint-probe :as probe]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.reverse :as reverse-ad]
            [raster.compiler.passes.forward :as forward]))

(defn loss [n]
  (let [[tag facts body [v]]
        (bridge/export-maps
         (j/program [n n] (fn [emit [x y]]
                            (let [z (emit :add [x y] nil)] [(emit :multiply [z z] nil)]))))
        facts (-> facts
                  (assoc-in [:values 'loss] (assoc (get-in facts [:values v]) :shape []))
                  (assoc-in [:equations 'sum] {:effects #{} :aliases {}}))
        fold (list '= 'sum '[loss]
                   (list 'reduce {:order :left :index 'i :extent n :identities [0.0]
                                  :accumulators '[acc] :dtypes [:double]}
                         [v] [] '(lambda [acc x] (region [] [(raster.numeric/+ acc x)]))))]
    (ir/validate! (list tag facts (conj body fold) '[loss]))))

(defn prefix-loss [n]
  ;; Accumulate the squared prefix sums without exposing the prefixes.
  (let [[tag facts _ _] (bridge/export-maps (j/program [n] (fn [_ ids] ids)))
        v (get-in facts [:values 'v0])
        scalar (assoc v :shape [])
        facts (assoc facts :inputs '[x start]
                     :values {'x v 'start scalar 'total scalar 'row v 'squares v 'loss scalar}
                     :equations (zipmap '[prefix square sum] (repeat {:effects #{} :aliases {}})))
        attrs {:order :left :extent n :index 'i :identities '[start]
               :accumulators '[a] :dtypes [:double]}]
    (ir/validate!
     (list tag facts
           [(list '= 'prefix '[total row]
                  (list 'scan attrs '[x] []
                        '(lambda [a x] (region [(let-value next :double (raster.numeric/+ a x))]
                                               [next next]))))
            (list '= 'square '[squares]
                  (list 'map {:index 'i :extent n} '[row] []
                        '(lambda [x] (region [] [(raster.numeric/* x x)]))))
            (list '= 'sum '[loss]
                  (list 'reduce (assoc attrs :identities [0.0]) '[squares] []
                        '(lambda [a x] (region [] [(raster.numeric/+ a x)]))))]
           '[total loss]))))

(defn measure []
  (let [n 608
        p (forward/jvp (loss n))
        g (bridge/lower p)
        pull (reverse-ad/vjp (loss n))
        reverse-graph (bridge/lower pull)
        prefix (prefix-loss n)
        composed (bridge/lower prefix)
        separate (bridge/lower-unfused prefix)
        signal (mapv #(Math/sin (double %)) (range n))
        plane #(vec (repeat n %))
        lanes (mapv #(vector signal (plane (/ (double %) 128.0)) (plane 1.0) (plane -0.5))
                    (range 64))
        prefix-lanes (mapv #(vector signal [(double %)]) (range 64))
        reverse-lanes (mapv #(conj (subvec % 0 2) [0.5]) lanes)]
    (doseq [[xs [seed] :as args] prefix-lanes]
      (let [rows (rest (reductions + seed xs))
            expected [[(last rows)] [(reduce + 0.0 (map * rows rows))]]]
        (when-not (= expected (j/run composed args) (j/run separate args))
          (throw (ex-info "Prefix loss mismatch" {:seed seed})))))
    (doseq [args lanes]
      (let [z (mapv + (first args) (second args))
            oracle [(reduce + 0.0 (map * z z)) (reduce + 0.0 z)]]
        (when-not (= [(first oracle) z z] (ir/interpret pull [(first args) (second args) 0.5]))
          (throw (ex-info "Seeded loss mismatch" {})))
        (when-not (= oracle (ir/interpret p args) (mapv first (j/run g args)))
          (throw (ex-info "Directional loss mismatch" {})))))
    (doseq [[pass graph batch] [[:push g lanes] [:pull reverse-graph reverse-lanes]
                               [:prefix composed prefix-lanes]
                               [:separate separate prefix-lanes]]
            {:keys [plan mode failure cpu-us opencl-us]} (probe/explore! graph {} batch 1)]
      (prn pass mode (or failure {:scratch (:scratch plan) :cpu-us cpu-us :opencl-us opencl-us})))))
