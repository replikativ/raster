(ns joint-pass-cases
  (:require [clojure.test :refer [deftest is]]
            [joint :as j] [joint-cases :as cases] [joint-plan :as jp]
            [joint-passes :as passes] [joint-soac :as bridge] [joint-probe :as probe]
            [joint-examples :as ex] [joint-tower :as tower]))

(defn offset-square []
  (j/program [4 4] (fn [e [a b]] (let [x (e :add [a b] nil)] [(e :multiply [x x] nil)]))))

(deftest inspection
  (let [g (offset-square)
        {:keys [plan stages]} (passes/inspect g)
        failure (passes/inspect g {:parallel? true})]
    (is (= plan (jp/plan g)))
    (is (= :graph (get-in (passes/inspect {}) [:failure :declined])))
    (is (= (passes/pipeline) (mapv #(dissoc % :facts) stages)))
    (is (= [[3 0] [3 1]] (get-in plan [:users 2])))
    (is (= [:input :input :shared :visible] (:decisions plan)))
    (is (= {:decision :shared :lifetime [2 3] :consumers [[3 0] [3 1]]}
           (select-keys (passes/explain-value plan 2) [:decision :lifetime :consumers])))
    (is (= :value-id (cases/decline #(passes/explain-value plan 100))))
    (is (= :parallel-domain (get-in failure [:failure :declined])))
    (is (= :schedule (get-in failure [:failure :pass])))
    (is (= [:check :uses :fusion] (mapv :pass (:stages failure))))
    (is (= :check (get-in (passes/inspect (assoc-in g [:nodes 2 1 0] 2)) [:failure :pass])))
    (is (= :stale-plan (cases/decline #(jp/source (assoc plan :work-items 256) :opencl))))
    ;; A previous proposal may supply options, never old analysis facts.
    (is (= plan (jp/plan (assoc plan :live #{} :users []))))))

(deftest typed-map-boundary
  (let [g (offset-square)
        joint (:joint (j/derive g [0] :pull))
        events (atom [])
        {:keys [graph stats] :as result} (bridge/optimize joint #(swap! events conj %))
        xs [[1.0e20 1.0 2.0 -0.0] [-1.0e20 -1.0 0.25 -0.0] [0.5 0.25 -0.5 1.0]]
        wrong (assoc-in g [:nodes 2 0] :multiply)]
    (is (= [:export :propose :verify] (mapv :pass @events)))
    (is (= [:program :proposal] (:invalidates (last @events))))
    (is (= #{:before :after :stats :graph} (set (keys result))))
    (is (pos? (:vertical stats)))
    (is (= (j/run joint xs) (j/run graph xs)))
    (cases/devices (jp/plan graph) [xs] 1 [(j/run joint xs)])
    (is (= :changed-arithmetic (cases/decline #(bridge/verify-maps g (bridge/export-maps wrong)))))
    (is (= :changed-arithmetic
           (cases/decline #(bridge/verify-maps g (bridge/export-maps (assoc-in g [:nodes 2 1] [1 0]))))))
    (is (= :soac-domain (cases/decline #(bridge/export-maps (ex/irregular)))))))

(deftest reject-reassociation
  (let [left (j/program [1 1 1] (fn [e [a b c]] [(e :add [(e :add [a b] nil) c] nil)]))
        right (j/program [1 1 1] (fn [e [a b c]] [(e :add [a (e :add [b c] nil)] nil)]))
        xs [[1.0e20] [-1.0e20] [1.0]]]
    (is (not= (j/run left xs) (j/run right xs)))
    (is (= :changed-arithmetic
           (cases/decline #(bridge/verify-maps left (bridge/export-maps right)))))))

(deftest mixed-ad
  (let [g (ex/least-squares 3 2)
        pull (:joint (j/derive g [1] :pull))
        gradient (assoc pull :outs [(last (:outs pull))])
        hvp (:joint (j/derive gradient [1] :push))
        args (conj cases/x [1.0])
        dx [1.0 -2.0]
        tangents [(vec (repeat 6 0.0)) dx [0.0 0.0 0.0]]
        [val first-order second-order] (tower/directional g cases/x tangents :jet2)
        [_ [_ dual-hv]] (tower/directional pull args (conj tangents [0.0]) :dual)
        [grad hv :as expected] (j/run hvp (conj args dx))]
    (is (= val [[14.0]]))
    (is (= grad [-8.0 -10.0]))
    (is (= hv dual-hv [0.0 -6.0]))
    (is (= (ffirst first-order) (cases/dot [grad] [dx])))
    (is (= (ffirst second-order) (cases/dot [hv] [dx]) 12.0))
    (cases/devices (jp/plan hvp) [(conj args dx)] 1 [expected])))

(deftest group-schedules
  (doseq [[stride groups periods] [[1 1 7] [1 67 4] [3 13 7] [7 5 1]]
          :let [n (* stride groups periods)
                g (j/program [n] (fn [e [x]] [(e :scatter [x] (j/projection stride groups n))]))
                lanes (mapv (fn [x] [(vec (take n (cycle [1.0e20 x -1.0e20 -0.0])))]) [1.0 2.0])
                p (jp/plan g {:parallel? true})]]
    (is (= groups (:work-items p)))
    (is (zero? (:scratch p)))
    (is (= :direct (:write (passes/explain-value p (first (:outs p))))))
    (cases/devices p lanes 1 (mapv #(j/run g %) lanes)))
  (let [g (j/program [21 3] (fn [e [a x]] [(j/matvec e 7 3 a x)]))
        lanes (mapv (fn [x] [(mapv double (range 21)) [0.25 x 0.5]]) [1.0 0.0 -0.25])]
    (cases/devices (jp/plan g {:parallel? true}) lanes 1 (mapv #(j/run g %) lanes)))
  (let [partial (j/program [7] (fn [e [x]] [(e :scatter [x] (j/projection 2 3 7))]))]
    (is (= :parallel-domain (cases/decline #(jp/plan partial {:parallel? true})))))
  (let [results (probe/candidates (ex/irregular) {})]
    (is (= :schedule (get-in (last results) [:failure :pass])))
    (is (empty? (probe/rank results :opencl-us)))))
