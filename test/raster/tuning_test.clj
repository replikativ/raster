(ns raster.tuning-test
  "Choices of loops that are measured and kept. No test depends on which one is the fastest."
  (:require [clojure.test :refer [deftest is testing]]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.native :as native]
            [raster.compiler.target :as target]
            [raster.gpu.tuning-cache :as cache]
            [raster.numeric]
            [raster.tuning :as tuning])
  (:import [java.nio.file Files]
           [java.nio.file.attribute FileAttribute]))

(def ^:private options {:target {:vector-bytes 32 :vector-registers 16 :fused? true :l1 1024 :l2 4096}})

(defn- program [sizes inputs shapes id result operation]
  (ir/validate! (list 'soac-program {:inputs inputs :sizes sizes :effects #{} :values (update-vals shapes #(hash-map :kind :tensor :dtype :double :shape % :effects #{} :representation {:kind :plain})) :equations {id {:effects #{} :aliases {}}}}
                      [(list '= id [result] operation)] [result])))

(defn- product [start]
  (program '[n m k] '[a b] '{a [n k] b [k m] c [n m]} 'e 'c
           (list 'reduce {:axes '[[i n] [j m]] :over '[[l k]] :order :left :identities [start] :dtypes [:double]} '[[a [i l]] [b [l j]]]
                 '(lambda [r x y] (region [(let-value p :double (raster.numeric/* x y))] [(raster.numeric/+ r p)])))))

(def ^:private twice (ir/place (program '[n] '[x] '{x [n] y [n]} 'e 'y '(map {:axes [[i n]]} [[x [i]]] (lambda [v] (region [] [(raster.numeric/+ v v)])))) 'y 'x))

(defn- arguments [n m k] [(double-array (map #(* 0.1 %) (range (* n k)))) (double-array (map #(- 1.0 (* 0.3 %)) (range (* k m)))) n m k])

(def ^:private compiler? (delay (fn? (native/compile-program twice options))))

(defn- reason [f] (try (f) nil (catch clojure.lang.ExceptionInfo e (:reason (ex-data e)))))

(deftest different-bits-prevent-measurement
  (let [nan1 (Double/longBitsToDouble 0x7ff8000000000001)
        nan2 (Double/longBitsToDouble 0x7ff8000000000002)]
    (doseq [[a b] [[(long-array [0 31]) (long-array [1 0])] ; identical array hashes
                   [(double-array [nan1]) (double-array [nan2])]
                   [(float-array [0.0]) (float-array [-0.0])]
                   [[1 nan1] [1 nan2]]
                   [(float 0) (float -0.0)]]]
      (with-redefs [native/compile-program (fn [_ {:keys [choice]}] (constantly (if (empty? choice) a b)))]
        (is (= :numbers (reason #(tuning/measure twice [(double-array 1)] options '[{} {:apart #{e}}]))))))))

(deftest unreturned-writes-are-compared
  (let [p (program '[n] '[x z] '{x [n] z [n] y [n]} 'e 'y
                   '(map {:axes [[i n]]} [[x [i]] [z [i]]] (lambda [v w] (region [] [(raster.numeric/+ v w)]))))
        p (ir/place (apply list (concat (take 3 p) ['[z]])) 'y 'x)
        x (double-array [1.0])]
    (with-redefs [native/compile-program (fn [_ {:keys [choice]}]
                                          (fn [a z] (aset-double a 0 (if (empty? choice) 3.0 4.0)) z))]
      (is (= :numbers (reason #(tuning/measure p [x (double-array [2.0])] options '[{} {:apart #{e}}]))))
      (is (= [1.0] (vec x))))))

(deftest one-step-from-a-choice
  (let [p (product 0.0) found (tuning/candidates p options)]
    (testing "Each has another C text, and a change says what is different"
      (is (= #{:loops :rows :shape :depth :height :pack} (set (map (comp second :change) found))))
      (is (apply distinct? (map #(get-in (native/lower p (assoc options :choice (:choice %))) [:module :source]) (cons {} found)))))
    (testing "From rows there is a way back to tiles"
      (is (some #(map? (get-in % [:choice :folds 'e])) (tuning/candidates p (assoc options :choice '{:folds {e :rows}})))))
    (is (= [] (tuning/candidates twice options)))
    (is (= :choice (reason #(tuning/candidates p (assoc options :choice '{:folds {x :rows}})))))))

(deftest times-of-choices
  (when @compiler?
    (let [p (product 0.0) args (arguments 9 11 7) choices '[{} {:folds {e :points}} {:folds {e :rows}}] found (tuning/measure p args options choices {:rounds 3})]
      (is (= (set choices) (set (map :choice found))))
      (is (= 1.0 (:ratio (first (filter (comp empty? :choice) found)))))
      (is (apply <= (map :ratio found)))
      (is (every? #(< 0 (:min-ns %)) found)))
    (testing "An array that is written is the caller's afterwards"
      (let [x (double-array [1.0 2.0])]
        (tuning/measure twice [x] options [{} {}] {:rounds 2})
        (is (= [1.0 2.0] (vec x)))))
    (testing "A destination cannot alias another input even during measurement"
      (let [p (ir/place (program '[n] '[x z] '{x [n] z [n] y [n]} 'e 'y
                                 '(map {:axes [[i n]]} [[x [i]] [z [i]]] (lambda [v w] (region [] [(raster.numeric/+ v w)]))))
                        'y 'x)
            x (double-array [1.0 2.0])]
        (is (= :alias (reason #(tuning/measure p [x x] options [{}]))))))))

(deftest steps-to-better-choices
  (let [p (product 0.0) args (arguments 9 11 7)
        rows (fn [choice] (get-in choice [:folds 'e :rows] 6))
        faster #(/ 6.0 (rows %))
        search (fn [limits & costs]
                 ;; Give each measurement round a cost function, regardless of how
                 ;; many candidates that round yielded.
                 (let [pending (atom costs)]
                   (with-redefs [tuning/measure
                                 (fn [_ _ _ choices _]
                                   (let [cost (first (first (swap-vals! pending next)))
                                         base (cost (first choices))]
                                     (sort-by :ratio (map #(hash-map :choice % :ratio (/ (cost %) base) :min-ns (cost %)) choices))))]
                     (tuning/search p args options limits))))]
    (is (= [8 [:rows :rows] 0.75] ((juxt (comp rows :choice) #(map (comp second :change) (:steps %)) :ratio)
                                  (search {:steps 2} faster faster faster))))
    (testing "A gain that is too small is none"
      (is (= {:choice {} :steps []} (select-keys (search {:gain 0.5} faster faster) [:choice :steps]))))
    (testing "What was only luck is not kept"
      (is (= {} (:choice (search {:steps 1} faster (constantly 1.0))))))))

(deftest identifying-the-machine
  (testing "Without a processor model there is no reusable tuning identity"
    (with-redefs-fn {#'target/lines (constantly ["processor : 0"])}
      #(is (nil? (native/toolchain)))))
  (testing "Replacing a compiler under the same name is visible inside the REPL"
    (let [file (java.io.File/createTempFile "raster-test-cc" ".sh")]
      (try
        (when (and (.exists (java.io.File. "/bin/sh")) (.setExecutable file true) (.canExecute file))
          (let [probe (fn [v] (spit file (str "#!/bin/sh\necho compiler " v "\n")) (#'native/version (str file)))]
            (is (= "compiler 1\n" (probe 1)))
            (is (= "compiler 2\n" (probe 2)))))
        (finally (.delete file))))))

(deftest what-is-kept
  (binding [cache/*cache-root* (.toFile (Files/createTempDirectory "raster-tuning" (make-array FileAttribute 0)))]
    (with-redefs [native/toolchain (constantly {:compiler "test" :cpu "test"})]
      (let [p (product 0.0) args (arguments 9 11 7) found '{:choice {:folds {e :rows}} :ratio 0.5 :min-ns 10.0}]
        (is (nil? (tuning/kept p args options)))
        (with-redefs [native/toolchain (constantly nil)]
          (is (= :toolchain (reason #(tuning/keep! p args options found))))
          (is (nil? (tuning/kept p args options))))
        (tuning/keep! p args options found)
        (is (= (:choice found) (tuning/kept p args options)))
        (testing "It holds for this program, these sizes, permissions and facts, this compiler, and what it makes of the choice"
          (is (nil? (tuning/kept (product 1.0) args options)))
          (is (nil? (tuning/kept (product -0.0) args options)))
          (is (nil? (tuning/kept p (arguments 9 11 8) options)))
          (is (nil? (tuning/kept p args (assoc options :permissions #{:contract}))))
          (is (nil? (tuning/kept p args (assoc-in options [:target :l1] 2048))))
          (is (nil? (tuning/kept p args (assoc-in options [:target :fused?] false))))
          (is (nil? (with-redefs [native/toolchain (constantly {:compiler "other"})] (tuning/kept p args options))))
          (let [lower native/lower]
            (is (nil? (with-redefs [native/lower (fn [p {:keys [choice] :as options}] (cond-> (lower p options) choice (update-in [:module :source] str " ")))] (tuning/kept p args options))))))
        (testing "A choice that cannot be followed is not stored"
          (is (= :choice (reason #(tuning/keep! p args options '{:choice {:folds {x :rows}}})))))))))
