(ns joint-pass-cases
  (:require [clojure.test :refer [deftest is]]
            [raster.core :as r :refer [broadcast reduce!]] [raster.par] [raster.numeric :as num]
            [raster.compiler.passes.stage :as checked] [raster.gpu.ocl-runtime :as ocl]
            [raster.compiler.passes.reverse :as reverse-ad]
            [raster.compiler.passes.workgroup :as tree] [workgroup-probe :as wg] [joint-schedule :as schedule]
            [raster.compiler.passes.fusion :as scans]
            [raster.compiler.ir.ordered :as ordered] [raster.compiler.passes.forward :as forward]
            [joint :as j] [joint-resident :as resident] [joint-ordered :as backend]
            [joint-runner :as runner] [joint-cases :as cases] [joint-plan :as jp]
            [joint-passes :as passes] [joint-soac :as bridge] [joint-probe :as probe]
            [ordered-probe :as ordered-probe] [joint-examples :as ex] [joint-tower :as tower]))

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

(deftest ordered-forward-over-reverse
  (let [g (offset-square)
        pull (:joint (j/derive g [0 1] :pull))
        args [[-0.0 1.0 0.5 -3.0] [-0.0 0.25 1.0 2.0] [1.0 0.5 -1.0 3.0]]
        directions [[1.0 -1.0 0.25 2.0] [0.0 2.0 -1.0 1.0] [0.0 0.5 0.0 2.0]]
        inputs (into args directions)
        expected (vec (apply concat (tower/directional pull args directions :dual)))
        {:keys [before after]} (bridge/optimize pull)]
    (doseq [program [before after]]
      (let [derived (forward/jvp program)
            graph (bridge/lower derived)]
        (is (= expected (ordered/interpret derived inputs)))
        (is (= expected (j/run graph inputs)))
        (cases/devices (jp/plan graph) [inputs] 1 [(ordered/interpret derived inputs)])))))

(deftest ordered-fold-targets
  ;; A nonlinear recurrence with two simultaneous carries. The second
  ;; result reads the OLD first carry. Names intentionally collide with C.
  (let [source (bridge/export-maps (offset-square))
        [_ facts body [x]] source
        scalar (assoc (get-in facts [:values x]) :shape [])
        facts (-> facts (update :values assoc 'sum scalar 'prev scalar)
                  (assoc-in [:equations 'step] {:effects #{} :aliases {}}))
        eq (list '= 'step '[sum prev]
                 (list 'reduce {:index 'i :extent 4 :order :left :accumulators '[carry0 tmp0]
                                :dtypes [:double :double] :identities [1.0 -0.0]}
                       [x x] []
                       '(lambda [carry0 tmp0 a b]
                          (region [(let-value next0 :double (raster.numeric/* carry0 a))]
                                  [(raster.numeric/+ next0 b) carry0]))))
        program (list 'soac-program facts (conj body eq) '[sum prev sum])
        xs [[0.0 0.5 -2.0 1.0] [1.0 1.5 1.0 -0.5]]
        dx [[1.0 1.0 1.0 1.0] [-1.0 0.25 0.0 1.0]]]
    (let [pull (reverse-ad/vjp program)
          seeds [0.25 -1.0 2.0]
          planes (fn [vs] (mapv #(if (vector? %) % [%]) vs))]
      (doseq [[p args] [[program xs] [(forward/jvp program) (into xs dx)]
                        [pull (into xs seeds)]
                        [(forward/jvp pull) (vec (concat xs seeds dx [0.0 0.0 0.0]))]]]
        (let [expected (planes (ordered/interpret p args))
              args (planes args)
              graph (bridge/lower p)]
          (is (= expected (j/run graph args)))
          (is (= :differentiate-before-lowering (cases/decline #(j/derive graph [0] :pull))))
          (doseq [fuse? [true false]]
            (cases/devices (jp/plan graph {:fuse? fuse?}) [args] 1 [expected])))))))

(deftest shared-pointwise-values
  ;; V2 fusion composes these maps and the fold into one equation, so the
  ;; graph planner's sharing is exercised on the unfused lowering.
  (doseq [n [1 7 608]]
    (let [graph (bridge/lower-unfused (forward/jvp (ordered-probe/loss n)))
          plan (jp/plan graph)
          args (mapv #(vec (repeat n %)) [1.0 -0.25 0.25 0.5])
          expected [[(* n 0.5625)] [(* n 1.125)]]]
      (cases/devices (jp/plan (bridge/lower (forward/jvp (ordered-probe/loss n)))) [args] 1 [expected])
      (is (= 2 (:scratch plan)))
      (is (some #(> (count ((:users plan) %)) 1) (keys (:owners plan))))
      (is (empty? (:owners (jp/plan graph {:fuse? false}))))
      (is (= :stale-plan (cases/decline #(jp/source (assoc plan :owners {}) :opencl))))
      (cases/devices plan [args] 1 [expected]))))

(deftest ordered-reverse-loss
  (doseq [n [1 7 608]]
    (let [p (reverse-ad/vjp (ordered-probe/loss n))
          xs [(vec (repeat n 1.0)) (vec (repeat n -0.25)) 0.5]
          grad (vec (repeat n 0.75))
          expected [[(* n 0.5625)] grad grad]
          graph (bridge/lower p)
          args (assoc xs 2 [0.5])]
      (is (= (assoc expected 0 (* n 0.5625)) (ordered/interpret p xs)))
      (is (= expected (j/run graph args)))
      (is (= (+ 2 (* 2 n)) (:scratch (jp/plan graph))))
      (is (apply = (rest (:outs graph))))
      (cases/devices (jp/plan graph) [args] 1 [expected]))))

(deftest scalar-plane-contract
  (let [source (j/program [1] (fn [_ ids] ids))
        [tag facts body outputs] (bridge/export-maps source)
        candidate (list tag (assoc-in facts [:values 'v0 :shape] []) body outputs)]
    (is (= :soac-domain (cases/decline #(bridge/verify-maps source candidate)))))
  (is (= :slice (cases/decline #(j/program [3] (fn [e [x]]
                                                 [(e :slice [x] {:length 2 :offset 2})])))))
  (is (= :constant (cases/decline #(j/program [3] (fn [e _]
                                                    [(e :constant [] {:length 3 :value ##Inf})]))))))

(deftest prefix-loss-feedback
  (doseq [n [1 7 608]]
    (let [p (ordered-probe/prefix-loss n)
          xs (vec (take n (cycle [0.5 0.25 -0.25])))
          args [xs [1.0]]
          advance (fn [seed] (ordered/interpret p [xs seed]))
          [total loss] (advance (first (advance 1.0)))
          graph (bridge/lower p)
          feedback {(second (:inputs graph)) (first (:outs graph))}
          plan (jp/plan graph {:feedback feedback})]
      (is (= 2 (:scratch plan)))
      (is (= [:view :view] (mapv (:decisions plan) (:outs graph))))
      (is (= (j/run (bridge/lower-unfused p) args) (j/run graph args)))
      (cases/devices plan [args] 2 [[[total] [loss]]]))))

(deftest packed-row-identity
  (let [[tag facts [[eq id _ [kind attrs inputs captures]]] _] (ordered-probe/prefix-loss 2)
        array (get-in facts [:values 'x])
        facts (-> facts
                  (update :values select-keys '[x start total row])
                  (update :values assoc 'copy array 'neg array 'pos array)
                  (update :equations select-keys [id]))
        lambda '(lambda [a x] (region [] [(raster.numeric/+ a x) x x -0.0 0.0]))
        results '[total row copy neg pos]
        p (list tag facts [(list eq id results (list kind attrs inputs captures lambda))] results)
        graph (bridge/lower p)
        [_ row copy neg pos] (:outs graph)
        args [[1.0 -2.0] [0.5]]
        expected [[-0.5] [1.0 -2.0] [1.0 -2.0] [-0.0 -0.0] [0.0 0.0]]]
    (is (= row copy))
    (is (not= neg pos))
    (is (= (cases/bits [expected]) (cases/bits [(j/run graph args)])))
    (cases/devices (jp/plan graph) [args] 1 [expected])))

(defn- scan-program [n order]
  (let [[tag facts [[_ id _ [_ attrs arrays]]]] (ordered-probe/prefix-loss n)
        facts (-> facts
                  (update :values select-keys '[x start total row squares])
                  (update :equations select-keys [id]))
        lambda '(lambda [a x] (region [(let-value t :double (raster.numeric/+ a x))] [t a t]))]
    (list tag facts [(list '= id '[total row squares]
                           (list 'scan (assoc attrs :order order) arrays [] lambda))]
          '[total squares row total])))

(defn- check-tree [p width batch]
  (doseq [multi? [false true]]
   (let [expected (mapv #(tree/interpret p % :reassociate width) batch)
        actual (wg/execute! p :reassociate width batch multi?)
        bits #(mapv (fn [x] (Double/doubleToLongBits x)) (flatten %))]
    (is (= (mapv #(mapv vector? %) expected) (mapv #(mapv vector? %) actual)))
    (is (= (bits expected) (bits actual))))))

(deftest cooperative-loops
  (doseq [[width n order] [[3 1 :left] [7 6 :right] [32 32 :right] [64 65 :left]
                           [64 4097 :right]]]
    (let [xs (vec (take n (cycle [1e20 1.0 -1e20 1.0])))
          z (vec (repeat n -0.0))]
      (check-tree (scan-program n order) width [[xs 1.0] [z -0.0] [xs -0.5]])))
  (doseq [n [1 63 64 65 608]]
    (let [plane #(vec (repeat n %))
          p (forward/jvp (ordered-probe/loss n))]
      (check-tree p 64 [[(plane 0.5) (plane 0.25) (plane 0.25) (plane 0.5)]
                        [(mapv #(Math/sin (double %)) (range n)) (plane 0.0) (plane 1.0) (plane 0.0)]])))
  (is (= :dependent-carry
         (:reason (tree/plan (scans/fuse (ordered-probe/prefix-loss 4)) :reassociate 4))))
  (is (thrown? Exception (wg/execute! (scan-program 4 :left) :ordered 4 []))))

(deftest absent-seed-on-device
  ;; The final state overflows. Only the incoming states are observed.
  (let [[tag facts [[_ id _ [_ attrs arrays]]] _] (ordered-probe/prefix-loss 2)
        facts (-> facts
                  (update :values select-keys '[x start total row])
                  (update :equations select-keys [id]))
        f '(lambda [a x] (region [] [(raster.numeric/* a (raster.numeric/* x x)) a]))
        p (list tag facts [(list '= id '[total row] (list 'scan attrs arrays [] f))] '[row])
        graph (bridge/lower (reverse-ad/vjp p))
        args [[2.0 1e200] [1.0] [1.0 1.0]]
        expected [[1.0 4.0] [4.0 0.0] [5.0]]]
    (is (= expected (j/run graph args)))
    (cases/devices (jp/plan graph) [args] 1 [expected])))

(deftest scalar-capture-targets
  ;; Scale and offset before reduction, with scale used a second time
  ;; inside the loop. Only model parameters are active.
  (let [n 65
        [tag facts [[_ _ _ [_ attrs]]]] (ordered-probe/prefix-loss n)
        facts (-> facts
                  (assoc :inputs '[x start offset])
                  (assoc-in [:values 'offset] (get-in facts [:values 'start]))
                  (update :values select-keys '[x start offset row total])
                  (update :equations select-keys '[square sum]))
        p (list tag facts
                [(list '= 'square '[row]
                       (list 'map {:index 'i :extent n} '[x] '[start offset]
                             '(lambda [x s b] (region [] [(raster.numeric/+ (raster.numeric/* x s) b)]))))
                 (list '= 'sum '[total]
                       (list 'reduce attrs '[row] '[start]
                             '(lambda [a y s] (region [] [(raster.numeric/+ a (raster.numeric/* y s))]))))]
                '[total])
        args [(vec (repeat n 2.0)) 0.5 0.25]
        planes (fn [vs] (mapv #(if (vector? %) % [%]) vs))
        d (reverse-ad/vjp p {:wrt '[offset start]})
        joint (conj args 1.0)]
    (is (= [(+ 0.5 (* n 0.625)) (* n 0.5) (+ 1.0 (* n 2.25))]
           (ordered/interpret d joint)))
    (check-tree p 32 [args (assoc args 1 -0.5)])
    (doseq [[program xs] [[p args] [d joint] [(forward/jvp p) (into args args)]]
            fuse? [true false]]
      (let [plan (jp/plan (bridge/lower program) {:fuse? fuse?})]
        (cases/devices plan [(planes xs)] 1 [(planes (ordered/interpret program xs))])))))

(deftest catalogue-hints-are-advisory
  (let [p (ordered-probe/loss 65)
        candidates (fn [name limit policy]
                     (schedule/cooperative p policy {:name name :max-work-group-size limit} 1 0))]
    (is (= [32 64 96] (:widths (candidates "NVIDIA H100" 96 :reassociate))))
    (is (= [16] (:widths (candidates "NVIDIA H100" 16 :reassociate))))
    (is (= [32 128] (:widths (candidates "uncatalogued" 256 :reassociate))))
    (is (empty? (:widths (candidates "NVIDIA H100" nil :reassociate))))
    (is (empty? (:widths (candidates "NVIDIA H100" 128 :ordered))))))

(defn- grouped-loss [n]
  (let [[tag facts [[_ _ _ [_ attrs]]]] (ordered-probe/prefix-loss n)
        row (get-in facts [:values 'x])
        facts (assoc facts :inputs '[alpha group obs beta]
                     :values {'alpha (assoc row :shape [4]) 'group (assoc row :dtype :long)
                              'obs row 'beta (assoc row :shape []) 'picked row
                              'total (assoc row :shape []) 'history row}
                     :equations (zipmap '[pick step] (repeat {:effects #{} :aliases {}})))]
    (list tag facts
          ['(= pick [picked] (gather {:groups 4} [alpha group] []))
           (list '= 'step '[total history]
                 (list 'scan (assoc attrs :identities [0.0] :accumulators '[s]) '[picked obs] '[beta]
                       '(lambda [s a y b]
                          (region [(let-value r :double (raster.numeric/+ a (raster.numeric/* y b)))
                                   (let-value t :double (raster.numeric/+ s (raster.numeric/* r r)))]
                                  [t t]))))]
          '[total])))

(deftest grouped-runtime-indices
  (let [p (grouped-loss 5)
        d (reverse-ad/vjp p {:wrt '[alpha beta]})
        groups [[2 1 2 1 0] [3 3 3 3 3]]
        args (mapv #(vector [1.0 2.0 3.0 4.0] % [1.0 2.0 3.0 4.0 5.0] 0.5 1.0) groups)
        pack (fn [vs] (mapv #(if (vector? %) (mapv double %) [%]) vs))
        expected (mapv (fn [[alpha group obs beta]]
                         (let [r (mapv #(+ (alpha %1) (* beta %2)) group obs)]
                           [(reduce + (map * r r))
                            (reduce-kv (fn [v i g] (update v g + (* 2.0 (r i))))
                                       [0.0 0.0 0.0 0.0] group)
                            (* 2.0 (reduce + (map * r obs)))])) args)
        graph (bridge/lower d)
        plan (jp/plan graph)]
    (is (= expected (mapv #(ordered/interpret d %) args)))
    (is (= (mapv pack expected) (mapv #(j/run graph (pack %)) args)))
    (is (some #{:indexed-add} (map first (:nodes graph))))
    (doseq [fuse? [true false]]
      (cases/devices (jp/plan graph {:fuse? fuse?}) (mapv pack args) 1 (mapv pack expected)))
    (doseq [bad [-1.0 4.0 0.25 ##NaN ##Inf]]
      (is (= :index (cases/decline #(runner/batch plan [(assoc-in (pack (first args)) [1 2] bad)] 1)))))))

(defn- product-history [n order init]
  (let [[tag facts [[_ id _ [_ attrs arrays]]]] (ordered-probe/prefix-loss n)
        facts (-> facts
                  (update :values select-keys '[x start total row])
                  (update :equations select-keys [id]))
        f '(lambda [a x] (region [(let-value next :double (raster.numeric/* a x))] [next next]))]
    (list tag facts
          [(list '= id '[total row]
                 (list 'scan (assoc attrs :order order :identities [init]) arrays [] f))]
          '[total row])))

(deftest inclusive-history-as-checkpoint
  (doseq [order [:left :right] [n init] [[1 -0.0] [7 'start] [7 -0.25]]]
    (let [d (reverse-ad/vjp (product-history n order init))
          graph (bridge/lower d)
          plan (jp/plan graph)
          args [(vec (take n (cycle [2.0 -1.0 0.0 0.5]))) 0.75 1.0 (mapv double (range n))]
          planes (fn [vs] (mapv #(if (vector? %) % [%]) vs))
          expected (planes (ordered/interpret d args))
          shift (.indexOf (mapv first (:nodes graph)) :shift)]
      (is (= :view (get (:decisions plan) shift)))
      ;; With a literal boundary, the unused start input gets a
      ;; separate scalar zero cotangent at export.
      (is (= (+ (* 2 (inc n)) (if (symbol? init) 0 1)) (:scratch plan)))
      (is (= (cases/bits [expected]) (cases/bits [(j/run graph (planes args))])))
      (cases/devices plan [(planes args)] 1 [expected])))
  ;; The third full plane would exceed the experimental codegen budget.
  (let [plan (jp/plan (bridge/lower (reverse-ad/vjp (product-history 3000 :right 'start))))]
    (is (= 6002 (:scratch plan)))
    (is (string? (jp/source plan :opencl)))))

(deftest bounded-private-arrays
  (let [g (offset-square)
        args [[1.0 2.0 3.0 4.0] [2.0 -1.0 0.5 -0.5]]
        trials (probe/candidates g {:array-budget-bytes 32})
        accepted (keep :plan trials)
        rejected (:failure (first (filter #(= :reused (:mode %)) trials)))
        plan (first accepted)]
    (is (= {:pass :allocate :declined :array-budget :required 64 :available 32}
           (select-keys rejected [:pass :declined :required :available])))
    (is (= [32] (mapv :array-bytes accepted)))
    (is (= :recompute (get (:decisions plan) 2)))
    (is (empty? (keep :plan (probe/candidates g {:array-budget-bytes 31}))))
    (cases/devices plan [args] 1 [(j/run g args)])
    ;; State counts even when no intermediate arrays survive.
    (is (= :array-budget (cases/decline #(jp/plan g {:feedback {0 3} :array-budget-bytes 64}))))))

(deftest simultaneous-shift-feedback
  (let [[tag facts body] (scan-program 3 :left)
        p (list tag (assoc facts :inputs '[start x]) body '[total row])
        g (bridge/lower p)
        plan (jp/plan g {:feedback (zipmap (:inputs g) (:outs g))})]
    (is (= :visible ((:decisions plan) (second (:outs g)))))
    (cases/devices plan [[[1.0] [2.0 3.0 4.0]]] 2 [[[20.0] [10.0 11.0 14.0]]])))

(deftest segmented-product
  (doseq [order [:left :right] n [1 13 4097]]
    (let [[tag facts body] (product-history n order 'start)
          d (reverse-ad/vjp (list tag facts body '[total]))
          budget (min 1024 (* 8 n))
          plan (get-in (schedule/inspect d {:array-budget-bytes budget}) [:ordered :plan])
          xs (vec (take n (cycle [1.25 -0.8 -1.0 1.0])))
          lanes [[xs 1.25 -0.5] [(assoc xs (quot n 2) 0.0) -0.75 1.0]]
          pack #(mapv (fn [x] (if (vector? x) x [x])) %)]
      (is (= :direct (:write (passes/explain-value plan (:direct plan)))))
      (is (<= (:array-bytes plan) budget))
      (is (= :stale-plan (cases/decline #(jp/source (update-in plan [:segments (:direct plan) :block] inc) :c))))
      (cases/devices plan (mapv pack lanes) 1 (mapv #(pack (ordered/interpret d %)) lanes)))))

(deftest shared-shift-source-size
  (let [g (j/program [1] (fn [emit [x]] [(nth (iterate #(emit :shift [% %] :left) x) 16)]))
        plan (jp/plan g)]
    (is (pos? (:scratch plan)))
    (is (< (count (jp/source plan :c)) 5000))))

(deftest scheduled-workspace-and-mixed-carries
  (let [n 50
        [tag facts [[_ id _ [_ attrs]]]] (scan-program n :right)
        facts (assoc-in facts [:values 'product] (get-in facts [:values 'total]))
        attr (assoc attrs :identities '[start 0.5] :accumulators '[a b] :dtypes [:double :double])
        f '(lambda [a b x] (region [(let-value s :double (raster.numeric/+ a x))
                                    (let-value p :double (raster.numeric/* b x))]
                                   [s p a p]))
        p (list tag facts [(list '= id '[total product row squares] (list 'scan attr '[x] [] f))]
                '[squares total product row])
        device {:max-work-group-size 7}
        trials (:candidates (schedule/cooperative p :reassociate device 2 1887))]
    (is (= [0 1888] (mapv :workspace-bytes trials)))
    (is (= [nil :workspace] (mapv :declined trials)))
    (is (empty? (:candidates (schedule/cooperative p :ordered device 2 1888))))
    (check-tree p 7 [[(vec (take n (cycle [1.5 0.5 -1.0]))) 3.0]
                     [(vec (repeat n -0.0)) -0.0]])))

(deftest wide-tuples-get-a-legal-trial
  (let [[tag facts [[_ id _ [_ attrs]]]] (scan-program 10 :left)
        names (mapv #(symbol (str "a" %)) (range 33))
        attr (assoc attrs :accumulators names :identities (vec (repeat 33 0.0))
                    :dtypes (vec (repeat 33 :double)))
        f (list 'lambda (conj names 'x)
                (list 'region [] (mapv #(list 'raster.numeric/+ % 'x) names)))
        facts (assoc facts :values (merge (select-keys (:values facts) '[x start])
                                          (zipmap names (repeat (get-in facts [:values 'total])))))
        p (list tag facts [(list '= id names (list 'scan attr '[x] [] f))] names)]
    (is (= [31] (:widths (schedule/cooperative p :reassociate {:name "NVIDIA H100" :max-work-group-size 128} 1 0))))))

(defn- composed-scans [n]
  (let [[tag facts [[_ _ _ [_ attrs]]]] (product-history n :left 'start)
        scalar (get-in facts [:values 'start])
        array (get-in facts [:values 'x])
        pair (fn [id back init terminal tape sum]
               [(list '= id [terminal tape]
                      (list 'scan (assoc attrs :identities [init]) '[x] []
                            '(lambda [a x] (region [] [(raster.numeric/* a x) a]))))
                (list '= back [sum]
                      (list 'scan (assoc attrs :order :right :identities [terminal]) [tape] '[start]
                            '(lambda [a y s] (region [] [(raster.numeric/+ a (raster.numeric/* y s))]))))])
        body (vec (concat (pair 'f 'b 'start 'first 't1 'sum1)
                          ['(= mid [seed] (scalar {:extent 1 :index i} [first sum1] []
                                                  (lambda [a b] (region [] [(raster.numeric/+ a b)]))))]
                          (pair 'g 'h 'seed 'second 't2 'sum2)
                          ['(= end [score] (scalar {:extent 1 :index i} [sum1 sum2] []
                                                   (lambda [a b] (region [] [(raster.numeric/* a b)]))))]))]
    (list tag (assoc facts
                     :values (merge (zipmap '[start first sum1 seed second sum2 score] (repeat scalar))
                                    (zipmap '[x t1 t2] (repeat array)))
                     :equations (zipmap (map second body) (repeat {:effects #{} :aliases {}})))
          body '[score second score])))

(deftest replay-in-a-larger-graph
  (let [p (composed-scans 65)
        {:keys [plan regions attempts]} (bridge/inspect-storage p 256)
        lanes [[(vec (take 65 (cycle [0.5 1.25 0.0]))) 0.75] [(vec (repeat 65 1.0)) -0.25]]
        pack #(mapv (fn [v] (if (vector? v) v [v])) %)
        expected (mapv #(pack (ordered/interpret p %)) lanes)]
    (is (= [:retain :replay] (mapv :mode attempts)))
    (is (= '[[f b] [g h]] regions))
    (is (= 2 (count (:segments plan))))
    (is (nil? (:direct plan)))
    (is (= 128 (:checkpoint-bytes plan)))
    (is (= (+ 128 (* 8 (:scratch plan))) (:array-bytes plan)))
    (is (= :array-budget (get-in (bridge/inspect-storage p (dec (:array-bytes plan))) [:failure :declined])))
    (is (= :retain (:mode (bridge/inspect-storage p 65536))))
    (is (= expected (mapv #(j/run plan (pack %)) lanes)))
    (cases/devices plan (mapv pack lanes) 1 expected)))

(deftest inspect-schedules-without-driver
  (let [p (ordered-probe/loss 65)
        opts {:device {:max-work-group-size 64 :local-mem-bytes 128}
              :batch-size 2 :workspace-bytes 79}
        strict (schedule/inspect p opts)
        relaxed (schedule/inspect p (assoc opts :policy :reassociate))]
    (is (= :ordered (get-in strict [:cooperative :declined])))
    (is (= :retain (get-in strict [:ordered :mode])))
    (is (= (:ordered strict) (:ordered relaxed)))
    (is (= [16] (get-in relaxed [:cooperative :widths])))
    (is (= [nil :workspace] (mapv :declined (get-in relaxed [:cooperative :candidates]))))))

(deftest inspect-recomputation-and-target-limits
  (let [p (bridge/export-maps (offset-square))
        result (:ordered (schedule/inspect p {:array-budget-bytes 32}))
        args [[1.0 2.0 3.0 4.0] [2.0 -1.0 0.5 -0.5]]]
    (is (= 2 (count (:attempts result))))
    (is (= :array-budget (get-in result [:attempts 0 :failure :declined])))
    (is (= 32 (get-in result [:plan :array-bytes])))
    (is (:rematerialize? result))
    (cases/devices (:plan result) [args] 1 [(ordered/interpret p args)]))
  (let [g (j/program [1] (fn [emit [x]]
                           [(nth (iterate #(emit :add [% x] nil) x) 256)]))
        report (schedule/inspect (bridge/export-maps g))]
    (is (= :budget (get-in report [:ordered :failure :declined])))
    (is (= :emit (get-in report [:ordered :failure :pass]))))
  (let [[tag facts [[_ id ids [op attr xs captures]]] outs] (product-history 3 :left 'start)
        f '(lambda [a x] (region [(let-value v :double (raster.numeric/+ a ##Inf))] [v v]))
        p (list tag facts [(list '= id ids (list op attr xs captures f))] outs)
        report (schedule/inspect p {:device {:max-work-group-size 64} :policy :reassociate})]
    (is (= ##Inf (first (ordered/interpret p [[1.0 2.0 3.0] 1.0]))))
    (is (= :constant (get-in report [:ordered :failure :declined])))
    (is (= :constant (get-in report [:cooperative :declined]))))
  (let [search (schedule/cooperative (ordered-probe/loss 65) :reassociate
                                     {:preferred-width 8 :max-work-group-size 128} 1 0)]
    (is (= 8 (first (:widths search))))))

(deftest delayed-device-replay
  (let [n 65
        [tag facts [eq]] (product-history n :left 'start)
        p (list tag facts [eq] '[total])
        xs (vec (take n (cycle [1.25 -0.8 -1.0 1.0])))
        lanes [[xs [0.75]] [(assoc xs 17 0.0) [-0.5]]]
        seeds [(double-array [0.5 -2.0]) (double-array [-1.0 3.0])]
        options {:resident-budget-bytes (* 8 (inc n)) :array-budget-bytes 256}
        full (resident/evaluate-ordered! p {} lanes seeds)
        small (resident/evaluate-ordered! p options lanes seeds)
        combined (reverse-ad/vjp p)
        expect (mapv (fn [seed]
                       (mapv (fn [[x [start]] s]
                               (let [[_ dx ds] (ordered/interpret combined [x start s])]
                                 [dx [ds]])) lanes seed)) seeds)]
    (is (= [:retain :replay] (mapv :mode [full small])))
    (is (= (* 2 8 (inc n)) (:resident-bytes small)))
    (is (< (:resident-bytes small) (:resident-bytes full)))
    (is (= (:forward full) (:forward small)
           (mapv (fn [[x [s]]] [(ordered/interpret p [x s])]) lanes)))
    (is (= (mapv cases/bits expect) (mapv cases/bits (:gradients full))
           (mapv cases/bits (:gradients small))))
    (is (pos? (get-in (backend/delayed p options) [:backward :checkpoint-bytes])))
    (is (= :resident-budget
           (cases/decline #(backend/delayed p {:resident-budget-bytes 1}))))))

(r/deftm device-loss [xs :- (Array double) ys :- (Array double)] :- Double
  (let [zs (broadcast [xs ys] (num/+ xs ys))]
    (reduce! [a 0.0] [zs] (num/+ a (num/* zs zs)))))

(deftest delayed-device-intermediate
  (let [{program :program guard! :guard!} (checked/stage (r/resolve-deftm-var #'device-loss))
        _ (guard!)
        p (ordered/bind-sizes program (zipmap (ordered/sizes program) (repeat 3)))
        lanes [[[1.0 2.0 3.0] [1.0 1.0 1.0]]]
        seeds [(double-array [1.0]) (double-array [-0.5])]
        result (resident/evaluate-ordered! p {} lanes seeds)]
    (is (= 32 (:resident-bytes result)))
    (is (= 24 (:leased-bytes result)))
    (is (= [[[29.0]]] (:forward result)))
    (is (= [[[[4.0 6.0 8.0] [4.0 6.0 8.0]]]
            [[[-2.0 -3.0 -4.0] [-2.0 -3.0 -4.0]]]] (:gradients result)))
    (is (= :physical-layout
           (cases/decline #(resident/evaluate-ordered! p {} lanes [(double-array 2)]))))))

(deftest delayed-failure-cleanup
  ;; Inject a failure after a possible pullback launch. The dead primal
  ;; input can be freed early. Only a confirmed drain retires the others.
  (doseq [drain? [true false]]
    (let [events (atom [])
          launches (atom 0)
          alloc (atom 0)]
      (with-redefs [ocl/make-buffer (fn [_ _] (swap! alloc inc))
                    ocl/free-buffer! #(swap! events conj [:free %])
                    ocl/array->buffer! (constantly nil)
                    ocl/download-range! (constantly nil)
                    runner/with-kernel
                    (fn [_ run]
                      (run (fn [& _]
                             (when (= 2 (swap! launches inc))
                               (throw (Exception. "ambiguous submission"))))))
                    ocl/synchronize-async! (fn []
                                             (swap! events conj :drain)
                                             (when-not drain? (throw (Exception. "no evidence"))))]
        (is (thrown-with-msg? clojure.lang.ExceptionInfo #"Completion unknown"
                              (resident/evaluate-ordered!
                               (ordered-probe/loss 3) {} [[[1.0 2.0 3.0] [0.0 1.0 0.5]]]
                               [(double-array [1.0])])))
        (is (= 2 @launches))
        (is (= [[:free 1] :drain] (take 2 @events)))
        (is (= (if drain? #{[:free 2] [:free 3] [:free 4]} #{})
               (set (drop 2 @events))))))))

(deftest shared-device-planes
  (let [g (j/extend-graph {:dtype :float :nodes []}
                          (fn [emit]
                            (let [x (emit :input [] 32)
                                  w (emit :input [] 64)]
                              [(j/matvec emit 2 32 w x)])))
        opts {:streams [[[0 32]] [[1 64]]] :shared-streams #{1} :parallel? true}
        x (float-array (take 64 (cycle [1 -2])))
        out (float-array 4)]
    (is (= :shared-streams (cases/decline #(jp/plan g (assoc opts :shared-streams #{2})))))
    (doseq [[fmt planes] [[:q8-signed-32 [(byte-array (repeat 64 -2)) (float-array [0.25 -1])]]
                          [:f16 [(byte-array (concat (take 64 (cycle [0 -72])) (take 64 (cycle [0 64]))))]]
                          [:bf16 [(byte-array (concat (take 64 (cycle [0 -65])) (take 64 (cycle [0 64]))))]]]
            :let [p (jp/plan g (assoc opts :stream-encodings [:plain fmt]))]]
      (java.util.Arrays/fill out Float/NaN)
      (runner/with-kernel p
        (fn [launch]
          (is (= :buffers (cases/decline #(launch [x] out 1 2))))
          (launch (into [x] planes) out 1 2)))
      (is (= [-16.0 32.0 64.0 -128.0] (vec out))))))

(defn- q8-projection []
  (let [g (j/extend-graph {:dtype :float :nodes []}
                          (fn [emit]
                            (let [x (emit :input [] 32)
                                  w (emit :input [] 64)]
                              [(j/matvec emit 2 32 w x)])))]
    (jp/plan g {:streams [[[0 32]] [[1 64]]] :shared-streams #{1}
                :stream-encodings [:plain :q8-signed-32] :parallel? true})))

(deftest immutable-shared-planes
  (let [p (q8-projection)
        codes (byte-array (repeat 64 -2))
        scales (float-array [0.25 -1])
        x (float-array (repeat 32 1))
        out (float-array 2)
        upload ocl/upload-range!
        transfers (atom [])
        escaped (atom nil)]
    (is (= :buffers (cases/decline #(resident/with-shared! p [codes (float-array 1)] identity))))
    (with-redefs [ocl/upload-range! (fn [buf src spec]
                                      (swap! transfers conj (:byte-size buf))
                                      (upload buf src spec))]
      (resident/with-shared! p [codes scales]
        (fn [run!]
          (reset! escaped run!)
          (is (= :closed @(future (cases/decline #(run! [x] out 1 1)))))
          (is (= [-16.0 64.0] (vec (run! [x] out 1 1))))
          (java.util.Arrays/fill codes (byte 1))
          (java.util.Arrays/fill scales (float 2))
          (java.util.Arrays/fill x (float -2))
          (is (= [32.0 -128.0] (vec (run! [x] out 1 1))))))
      (is (= [64 8] @transfers))
      (is (= :closed (cases/decline #(@escaped [x] out 1 1))))
      (resident/with-shared! p [codes scales]
        (fn [run!] (is (= [-128.0 -128.0] (vec (run! [x] out 1 1))))))
      (is (= [64 8 64 8] @transfers)))))

(deftest shared-failure-cleanup
  (doseq [phase [:allocate :upload :submit :callback] drained? [true false]]
    (let [events (atom [])
          p (q8-projection)
          fail #(throw (ex-info "injected failure" {}))]
      (with-redefs [runner/with-kernel (fn [_ f] (f (fn [& _] (fail))))
                    ocl/make-buffer (fn [_ dtype] (when (and (= phase :allocate) (= dtype :float)) (fail)) dtype)
                    ocl/upload-range! (fn [id _ _] (when (and (= phase :upload) (= id :float)) (fail)))
                    ocl/synchronize-async! (fn [] (swap! events conj :drain) (when-not drained? (fail)))
                    ocl/free-buffer! #(swap! events conj %)]
        (is (thrown? Exception
                     (resident/with-shared! p [(byte-array 64) (float-array 2)]
                       (fn [run!] (if (= phase :callback) (fail) (run! [nil] nil 1 1))))))
        (is (= (case phase
                 :allocate [:byte]
                 :upload (if drained? [:drain :float :byte] [:drain :byte])
                 :submit (if drained? [:drain :float :byte] [:drain])
                 :callback [:float :byte])
               @events))))))

(deftest parallel-reduction-policy
  ;; A non-matrix scatter with two periods and a tail in every group.
  (let [g (j/extend-graph {:dtype :float :nodes []}
                          (fn [emit]
                            [(emit :scatter [(emit :input [] 210)] (j/projection 35 3 210))]))
        opts {:parallel? true :sum-policy :unordered
              :reduction {:width 32 :lanes 2} :transposes {0 [210 2]}}
        p (jp/plan g opts)
        x (float-array (concat (range 210) (range 210 420)))
        out (float-array 6)
        expected (for [g (range 3) lane (range 2)]
                   (float (reduce + (for [i (range 210) :when (= g (mod (quot i 35) 3))]
                                      (+ i (* 210 lane))))))]
    (is (= :reduction (cases/decline #(jp/plan g (dissoc opts :sum-policy)))))
    (is (= :reduction (cases/decline #(jp/plan g (assoc-in opts [:reduction :width] 31)))))
    (is (= :reduction-target (cases/decline #(jp/source p :c))))
    (is (= :transpose (cases/decline #(jp/plan g (assoc opts :transposes {0 [17 2]})))))
    (is (= :transpose (cases/decline #(jp/plan g (dissoc opts :reduction)))))
    (runner/with-kernel p
      (fn [launch]
        (is (= :batch (cases/decline #(launch [x] out 1 1))))
        (launch [x] out 1 2)))
    (is (= expected (vec out)))))

(deftest shared-tile-layout
  (let [g (j/extend-graph {:dtype :float :nodes []}
                          (fn [emit]
                            (let [x (emit :input [] 3)
                                  w (emit :input [] 12)]
                              [(j/matvec emit 4 3 w x)])))
        opts {:streams [[[0 3]] [[1 12]]] :shared-streams #{1}
              :parallel? true :transposes {1 [2 3]}}
        x (float-array [1 2 3])
        weights (float-array [1 4 2 5 3 6 7 10 8 11 9 12])
        p (jp/plan g opts)]
    (is (= :transpose (cases/decline #(jp/plan g (assoc opts :transposes {1 [3 3]})))))
    (resident/with-shared! p [weights]
      (fn [run!] (is (= [14.0 32.0 50.0 68.0] (vec (run! [x] (float-array 4) 1 1))))))))

(deftest rectangular-projection-tiles
  ;; Three groups, three lanes, two periods. The inner gather sees a
  ;; different coordinate, even though its modulus equals the stripe length.
  (let [domain (j/projection 5 3 30)
        g (j/extend-graph {:dtype :float :nodes []}
                          (fn [emit]
                            (let [x (emit :input [] 5)
                                  y (emit :input [] 3)
                                  slow (emit :gather [x] (j/projection 1 5 10))
                                  a (emit :gather [slow] (j/projection 3 10 30))
                                  b (emit :gather [y] domain)]
                              [(emit :scatter [(emit :add [a b] nil)] domain)])))
        opts {:parallel? true :sum-policy :unordered :reduction {:width 32 :lanes 3 :tile [2 2]}}
        p (jp/plan g opts)
        data (float-array (range 24))
        out (float-array 9)
        expected (for [group (range 3) lane (range 3)]
                   (float (reduce + (for [i (range 30) :when (= group (mod (quot i 5) 3))]
                                      (+ (* 3 (mod (quot i 3) 5)) 15 (* 3 group) (* 2 lane))))))]
    (is (= 4 (:work-items p)))
    (doseq [tile [nil 2 [2] [0 1] [1 4] [4 1] [1 1 1] [2 1.5]]]
      (is (= :reduction (cases/decline #(jp/plan g (assoc-in opts [:reduction :tile] tile))))))
    (with-redefs [ocl/selected-device-info (constantly {:max-work-group-size 32 :local-mem-bytes 511})]
      (is (= :launch (cases/decline #(runner/with-kernel p identity)))))
    (runner/with-kernel p (fn [launch] (launch [data] out 1 3)))
    (is (= expected (vec out)))))
