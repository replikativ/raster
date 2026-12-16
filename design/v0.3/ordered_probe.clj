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

(defn measure []
  (let [n 608
        p (forward/jvp (loss n))
        g (bridge/lower p)
        pull (reverse-ad/vjp (loss n))
        reverse-graph (bridge/lower pull)
        signal (mapv #(Math/sin (double %)) (range n))
        plane #(vec (repeat n %))
        lanes (mapv #(vector signal (plane (/ (double %) 128.0)) (plane 1.0) (plane -0.5))
                    (range 64))
        reverse-lanes (mapv #(conj (subvec % 0 2) [0.5]) lanes)]
    (doseq [args lanes]
      (let [z (mapv + (first args) (second args))
            oracle [(reduce + 0.0 (map * z z)) (reduce + 0.0 z)]]
        (when-not (= [(first oracle) z z] (ir/interpret pull [(first args) (second args) 0.5]))
          (throw (ex-info "Seeded loss mismatch" {})))
        (when-not (= oracle (ir/interpret p args) (mapv first (j/run g args)))
          (throw (ex-info "Directional loss mismatch" {})))))
    (doseq [[pass graph batch] [[:push g lanes] [:pull reverse-graph reverse-lanes]]
            {:keys [plan mode failure cpu-us opencl-us]} (probe/explore! graph {} batch 1)]
      (prn pass mode (or failure {:scratch (:scratch plan) :cpu-us cpu-us :opencl-us opencl-us})))))
