(ns command-cases
  (:require [clojure.test :refer [deftest is run-tests]]
            [command-plan :as plan]
            [training-cpu :as cpu]
            [raster.runtime.owner :as memory]))

;; Scalar stand-ins for two layers' K/V projections. A single arena holds
;; an immutable prefill and two private append regions.
(def prefix [:k0 :v0 :k1 :v1])
(def suffix [:ka :va :kb :vb])
(def program
  {:values (zipmap (into prefix suffix) (repeat {:dtype :float :elements 1}))
   :inputs prefix :exports suffix
   :commands [{:op :project :reads [:k0 :v0] :write :ka}
              {:op :project :reads [:v0 :ka] :write :va}
              {:op :project :reads [:k1 :va] :write :kb}
              {:op :project :reads [:v1 :va] :write :vb}]})
(def schedule (plan/schedule program))
(defn views [offset]
  (zipmap (into prefix suffix) (map #(vector :pool %) (concat [0 4 8 12] (range offset 48 4)))))
(defn placement [v] (plan/bind program schedule {:pool [0 48]} v))

(deftest projection-step
  ;; Distinct rectangular axes and exact integer products expose port swaps.
  (is (= {:weight [1.0 2.0] :y [5.0 11.0 17.0] :seed [4.0 10.0 16.0]
          :dx [4.0 8.0 10.0 20.0 16.0 32.0] :dw [114.0 144.0] :next [-56.0 -70.0]}
         (cpu/step 1 2 3 0.5 [1 2 3 4 5 6] [1 1 1] [1 2]))))

(deftest portable-flow
  (is (= [[] [0] [1] [1]] (:waits schedule)))
  (is (= [2 3] (:sinks schedule)))
  (is (= {:ka 3 :va 5 :kb 8 :vb 9}
         (plan/interpret program schedule {:project +} (zipmap prefix [1 2 3 4]))))
  (is (thrown? Exception (plan/verify! program (assoc schedule :sinks [3]))))
  (doseq [bad [(assoc-in program [:commands 0 :reads] [:kb])
               (assoc-in program [:commands 0 :write] :v0)
               (assoc-in program [:values :ka :elements] Long/MAX_VALUE)
               (assoc-in program [:commands 0 :stream] 1)]]
    (is (thrown? clojure.lang.ExceptionInfo (plan/schedule bad))))
  (doseq [offset [0 17 20 48]]
    (is (thrown? clojure.lang.ExceptionInfo (placement (assoc (views 16) :ka [:pool offset])))))
  (is (placement (assoc (views 16) :k0 [:pool 4]))))

(deftest forked-append
  (let [o (memory/owner {:pool 48})
        a (placement (views 16)) b (placement (views 32))
        prefill (memory/invoke! o [] (:reads a) (constantly nil) identity (constantly :success))
        branch (mapv #(memory/fork! o %) prefill)
        reserve #(memory/reserve! o %1 (:writes %2) %2)]
    (is (nil? (reserve (vec (reverse branch)) a)))
    (let [left (reserve prefill a) right (reserve branch b)]
      (is (and left right))
      (is (nil? (reserve branch a)))
      (doseq [task [left right]] (is (memory/signal! o task :submit)))
      (is (nil? (memory/retain! o :pool [16 20])))
      (is (empty? (memory/signal! o right :failed)))
      (is (nil? (memory/retain! o :pool [32 36])))
      (let [published (memory/signal! o left :publish)]
        (is (= 4 (count published)))
        (is (nil? (reserve branch a)))
        (is (memory/signal! o (reserve branch b) :reject))
        (doseq [token (concat published prefill branch)] (is (memory/release! o token)))))
    (is (memory/close! o :pool))
    (is (memory/reopen! o :pool))
    (let [fresh (memory/invoke! o [] (:reads a) (constantly nil) identity (constantly :success))]
      (is (nil? (reserve fresh a)))
      (doseq [token fresh] (memory/release! o token))
      (is (memory/close! o :pool)))))

(def paged
  ;; Two layers of fixed append and causal attention over persistent pools.
  {:values {:qkv {:dtype :float :elements 30} :route {:dtype :int :elements 9}
            :y0 {:dtype :float :elements 5} :y1 {:dtype :float :elements 5}}
   :inputs [:qkv :route] :exports [:y0 :y1]
   :pools {:k0 {:dtype :float :elements 40} :v0 {:dtype :float :elements 40}
           :k1 {:dtype :float :elements 40} :v1 {:dtype :float :elements 40}}
   :access {:function :paged-causal-append :descriptor :route :pools [:k0 :v0 :k1 :v1]}
   :commands [{:op :append0 :reads [:qkv :route] :write nil :effects [[:k0 :write] [:v0 :write]]}
              {:op :attend0 :reads [:qkv :route] :write :y0 :effects [[:k0 :read] [:v0 :read]]}
              {:op :append1 :reads [:qkv :route] :write nil :effects [[:k1 :write] [:v1 :write]]}
              {:op :attend1 :reads [:qkv :route] :write :y1 :effects [[:k1 :read] [:v1 :read]]}]})

(deftest pool-effects
  (let [s (plan/schedule paged)
        roots (merge {:a [0 220]} (zipmap [:K0 :V0 :K1 :V1] (repeat [3 160])))
        views {:qkv [:a 0] :route [:a 120] :y0 [:a 160] :y1 [:a 180]
               :k0 [:K0 0] :v0 [:V0 0] :k1 [:K1 0] :v1 [:V1 0]}
        churn (assoc paged :commands
                     [{:op :w :reads [] :write nil :effects [[:k0 :write]]}
                      {:op :r :reads [] :write :y0 :effects [[:k0 :read]]}
                      {:op :w :reads [] :write nil :effects [[:k0 :write] [:v0 :write]]}
                      {:op :r :reads [:y0] :write :y1 :effects [[:k0 :read] [:v0 :read]]}
                      {:op :w :reads [] :write nil :effects [[:k1 :write] [:v1 :write]]}
                      {:op :r :reads [] :write :qkv :effects [[:k1 :read]]}]
                     :inputs [:route] :exports [:y1])]
    ;; Each attention waits on its own append only. Appends are not sinks.
    (is (= [[] [0] [] [2]] (:waits s)))
    (is (= [1 3] (:sinks s)))
    (is (= [:y0 :y1] (:writes s)))
    (is (= [[] [0] [1 0] [1 2] [] [4]] (:waits (plan/schedule churn))))
    (is (= [3 5] (:sinks (plan/schedule churn))))
    (is (= {:k0 :K0 :v0 :V0 :k1 :K1 :v1 :V1} (:pools (plan/bind paged s roots views))))
    (is (thrown? Exception (plan/interpret paged s {} {})))
    (doseq [bad [(assoc-in paged [:commands 0 :effects] [[:k9 :write]])
                 (assoc-in paged [:commands 0 :effects] [[:k0 :update]])
                 (assoc-in paged [:commands 0 :effects] [[:k0 :write] [:k0 :write]])
                 (dissoc paged :pools :access)
                 (assoc-in paged [:commands 0 :effects] [[:k0 :read] [:v0 :read]])
                 (update paged :commands (comp vec reverse))
                 (assoc-in paged [:pools :y0] {:dtype :float :elements 5})
                 (assoc-in paged [:values :route :dtype] :float)
                 (assoc-in paged [:access :descriptor] :y0)
                 (update-in paged [:access :pools] pop)
                 (update paged :access dissoc :function)
                 (dissoc paged :access)]]
      (is (thrown? clojure.lang.ExceptionInfo (plan/schedule bad))))
    (doseq [[roots views] [[roots (assoc views :k0 [:K0 4])]
                           [roots (assoc views :v0 [:K0 0])]
                           [roots (assoc views :y0 [:K1 0])]
                           [(assoc roots :K0 [0 164]) views]
                           [roots (dissoc views :v1)]]]
      (is (thrown? clojure.lang.ExceptionInfo (plan/bind paged s roots views))))))

(let [{:keys [fail error]} (run-tests 'command-cases)]
  (when (pos? (+ fail error)) (System/exit 1)))
