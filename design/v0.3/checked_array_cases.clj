(ns checked-array-cases
  (:require [clojure.test :refer [deftest is run-tests]]
            [clojure.java.shell :refer [sh]] [clojure.string :as str]
            [raster.core :as r :refer [broadcast reduce! scan]]
            [raster.numeric :as n :refer [+] :rename {+ combine}] [raster.par]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.forward :as fw] [raster.compiler.passes.reverse :as rev]
            [raster.compiler.core.checked-jvm :as frontend] [checked-array :as bridge]
            [joint-ordered :as backend] [joint-plan :as plan]))

(r/deftm squares [xs :- (Array double) ys :- (Array double)] :- (Array double)
  (broadcast [ys xs] (let [z (n/+ xs ys)] (n/* z z))))
(r/deftm loss [xs :- (Array double) ys :- (Array double)] :- Double
  (reduce! [a 0.0] [xs ys] (let [z (n/+ xs ys)] (n/+ a (n/* z z)))))
(r/deftm history [xs :- (Array double)] :- (Array double)
  (scan [a 0.5] [xs] (n/+ (n/* a a) xs)))
(r/deftm terminal [xs :- (Array double)] :- Double
  (reduce! [a 0.5] [xs] (n/+ (n/* a a) xs)))
(r/deftm renamed [x :- Double y :- Double] :- Double (combine x y))
(r/deftm repeated [xs :- (Array double)] :- Double
  (let [other xs
        xs (broadcast [xs other] (n/* xs other))]
    (reduce! [a 0.0] [xs] (n/+ a xs))))
(r/deftm captured [xs :- (Array double) seed :- Double] :- Double
  (let [ys (scan [a seed] [xs] (n/+ a (n/* xs seed)))]
    (reduce! [b seed] [ys] (n/+ b ys))))
(r/deftm discarded [xs :- (Array double)] :- Double
  (let [unused (broadcast [xs] (n/- xs xs))]
    (reduce! [a 0.0] [xs] (n/+ a xs))))
(r/deftm chain [xs :- (Array double) ys :- (Array double)] :- Double
  (let [zs (broadcast [xs ys] (n/+ xs ys))]
    (reduce! [a 0.0] [zs] (n/+ a (n/* zs zs)))))
(r/deftm forked [xs :- (Array double)] :- (Array double)
  (let [ys (broadcast [xs] (n/* xs xs))
        zs (scan [a 0.0] [ys] (n/+ a ys))]
    (broadcast [ys zs] (n/* ys zs))))
(r/deftm scaled [xs :- (Array double) seed :- Double] :- (Array double)
  (let [total (reduce! [a seed] [xs] (n/+ a xs))]
    (broadcast [xs] (n/* total xs))))
(r/deftm unsupported [xs :- (Array double)] :- (Array double)
  (broadcast [xs] (n/- xs xs)))

(defn stage [v n] (bridge/stage (r/resolve-deftm-var v) n))
(defn decline [f] (try (f) nil (catch clojure.lang.ExceptionInfo e (:declined (ex-data e)))))
(defn command [& args]
  (let [{:keys [exit out err]} (apply sh args)]
    (when-not (zero? exit) (throw (ex-info err {:exit exit})))
    out))

(defn run-c [source]
  (let [file (java.io.File/createTempFile "raster-array" ".out")
        path (.getAbsolutePath file)]
    (try
      (command (or (System/getenv "RASTER_CC") "cc") "-O2" "-ffp-contract=off"
               "-x" "c" "-" "-o" path :in source)
      (command path)
      (finally (.delete file)))))

(defn native-streams [p streams]
  ;; Plane buffers in physical ABI order, one lane.
  (let [planes (vec (mapcat identity (:stream-planes p)))
        _ (is (= (mapv :elements planes) (mapv count streams)))
        ctype (name (:dtype p))
        variables (mapv #(str "x" %) (range (count streams)))
        declarations (map (fn [id {:keys [ctype]} xs]
                            (str ctype " " id "[]={"
                                 (str/join "," (if (#{"float" "double"} ctype)
                                                 (map #(Double/toHexString %) xs) xs))
                                 "};"))
                          variables planes streams)
        source (str "#include <stdio.h>\n" (plan/source p :c)
                    "int main(void){" (apply str declarations)
                    ctype " y[" (:out-size p) "]; joint_step(" (str/join "," variables) ",y,1,1);"
                    "for(int i=0;i<" (:out-size p) ";++i) printf(\"%a\\n\",y[i]);}")]
    (mapv (fn [s]
            (let [x (case s "inf" ##Inf "-inf" ##-Inf (Double/parseDouble s))]
              (ir/literal (:dtype p) x)))
          (str/split-lines (run-c source)))))

(defn native [p xs] (native-streams p [(vec (flatten xs))]))

(defn check! [{:keys [program guard!]} args expected]
  (guard!)
  (is (= expected (ir/interpret program args)))
  (let [p (:plan (backend/inspect-storage program 65536))]
    (is (= (mapv #(Double/doubleToLongBits %) (flatten expected))
           (mapv #(Double/doubleToLongBits %) (native p args))))))

(r/deftm projection [x :- (Array float) w :- (Array float) seed :- Float] :- Float
  (reduce! [a seed] [x w] (n/+ a (n/* x w))))

(r/deftm prefix-squares [xs :- (Array float) seed :- Float] :- (Array float)
  (let [ys (broadcast [xs] (n/* xs xs))]
    (scan [a seed] [ys] (n/+ a ys))))

(r/deftm recurrent [xs :- (Array float) seed :- Float] :- Float
  (reduce! [a seed] [xs] (n/+ (n/* a a) xs)))

(defn fp-bits [xs] (mapv #(Float/floatToIntBits %) (flatten xs)))

(deftest frozen-projection
  ;; Decode a frozen F16 row on the host. Only x is active in the pullback.
  (let [p (:program (stage #'projection 3))
        x (mapv float [1 2 3])
        w (mapv #(Float/float16ToFloat (unchecked-short %)) [0x3800 0xbc00 0x4000])
        z (float 0) one (float 1)
        args [x w z]
        pull (rev/vjp p {:wrt ['a0]})
        expected (projection (float-array x) (float-array w) z)]
    (is (= (float 4.5) expected))
    (doseq [[program inputs result]
            [[p args [expected]]
             [(fw/jvp p) (into args [[one one one] [z z z] z]) [expected (float 1.5)]]
             [pull (conj args one) [expected w]]]]
      (let [values (ir/interpret program inputs)
            plan (:plan (backend/inspect-storage program 65536))]
        (is (every? #(instance? Float %) (flatten values)))
        (is (= result values))
        (is (= :float (:dtype plan)))
        (is (= (fp-bits result) (fp-bits (native plan inputs))))
        (is (str/includes? (plan/source plan :opencl) "__global float *out"))))
    (is (= :arguments (decline #(ir/interpret p [x w 0.0]))))
    (is (= :precision (decline #(ir/validate! (list 'soac-program
                                                   (assoc-in (second p) [:values 'a1 :dtype] :double)
                                                   (nth p 2) (last p))))))
    (let [layout (backend/delayed p {:wrt ['a0]})]
      (is (= 12 (:leased-bytes layout)))
      (is (= ['a1] (:borrowed layout))))))

(deftest encoded-projection
  (let [p (:program (stage #'projection 3))
        x [1 2 3] plain (conj x 0)
        pull (rev/vjp p {:wrt ['a0]})]
    (doseq [[fmt words] [[:f16 [0x3800 0xbc00 0x4000]]
                         [:bf16 [0x3f00 0xbf80 0x4000]]]
            :let [opts {:input-encodings {'a1 fmt} :wrt ['a0]}
                  {:keys [forward backward resident-bytes leased-bytes roots]}
                  (backend/delayed p (assoc opts :resident-budget-bytes 6))
                  dense (backend/placed p 65536 {})
                  joint (backend/placed pull 65536 {'a1 fmt})]]
      (is (= [:plain fmt] (:stream-encodings forward)))
      (is (= [16 6] (:stream-bytes forward)))
      (is (= (:array-bytes dense) (:array-bytes forward)))
      (is (= [[:input 1] :seed] roots))
      (is (= [6 4] (:stream-bytes backward)))
      (is (= 6 resident-bytes leased-bytes))
      (is (= [4.5] (native-streams forward [plain words])))
      (is (= [1.0 -2.0 4.0] (native-streams backward [words [2]])))
      (is (= [4.5 1.0 -2.0 4.0] (native-streams joint [(conj plain 2) words])))
      (is (= :resident-budget (decline #(backend/delayed p (assoc opts :resident-budget-bytes 5)))))
      (is (= :stale-plan (decline #(plan/source (assoc forward :stream-bytes [16 12]) :c)))))
    (doseq [invalid [{'unknown :f16} {'a1 :q8}]]
      (is (= :input-encoding (decline #(backend/placed p 65536 invalid)))))
    (is (= :input-encoding (decline #(backend/placed (:program (stage #'chain 3)) 65536 {'a0 :f16}))))
    ;; Independent encodings of the same raw word, with no plain stream.
    (let [all (backend/placed p 65536 {'a0 :f16 'a1 :bf16 'a2 :f16})]
      (is (= [0.0234375] (native-streams all [(repeat 3 0x3c00) (repeat 3 0x3c00) [0]]))))))

(deftest signed-weight-planes
  (let [p (:program (stage #'projection 64))
        enc {'a1 :q8-signed-32}
        opts {:input-encodings enc :wrt ['a0] :resident-budget-bytes 72}
        {:keys [forward backward resident-bytes leased-bytes]} (backend/delayed p opts)
        x (mapv float (range 64))
        codes (vec (take 64 (cycle [-127 -1 0 2 127])))
        scales (mapv float [0.125 0.03125])
        w (mapv #(float (* %1 (scales (quot %2 32)))) codes (range))
        z (float 0)
        expected (ir/interpret p [x w z])]
    (is (= 72 resident-bytes leased-bytes))
    (is (= [260 72] (:stream-bytes forward)))
    (is (= [72 4] (:stream-bytes backward)))
    (is (= [:codes :scales] (mapv :role (first (:stream-planes backward)))))
    (is (= (:array-bytes (backend/placed p 65536 {})) (:array-bytes forward)))
    (is (= expected (native-streams forward [(conj x z) codes scales])))
    (is (= w (native-streams backward [codes scales [1]])))
    (is (= :resident-budget (decline #(backend/delayed p (assoc opts :resident-budget-bytes 71)))))
    (doseq [n [31 33]]
      (is (= :block-alignment (decline #(backend/placed (:program (stage #'projection n)) 65536 enc)))))
    ;; The scale index is per block within a lane. Adjacent lanes have
    ;; different codes, scales and seeds even when they read the same row.
    (let [src (str "#include <stdio.h>\n" (plan/source backward :c)
                   "int main(void){
                    int8_t codes[128]; float scales[]={2,3,5,7}, seed[]={11,13}, dx[128];
                    for(int i=0;i<128;++i) codes[i]=(i%2 ? 1 : -1);
                    joint_step(codes,scales,seed,dx,1,2);
                    for(int i=0;i<128;++i)
                      if(dx[i]!=(i%2 ? 13 : -11)*scales[2*(i/64)+i%2]) return 1;
                    puts(\"ok\");}")]
      (is (= "ok\n" (run-c src))))))

(deftest all-storage-words
  (let [p (:program (stage #'projection 1))
        plan (backend/placed p 65536 {'a0 :f16 'a1 :bf16})
        src (str "#include <stdio.h>\n" (plan/source plan :c)
                 "int main(void){for(int i=0;i<65536;i++){
                    float x=raster_f16(i), y=raster_bf16(i);
                    uint32_t a,b; memcpy(&a,&x,4); memcpy(&b,&y,4);
                    printf(\"%u %u\\n\",a,b);
                  }}")
        words (str/split-lines (run-c src))
        match? (fn [x bits]
                 (let [y (Float/intBitsToFloat (unchecked-int bits))]
                   (= (Float/floatToIntBits x) (Float/floatToIntBits y))))]
    (is (= 65536 (count words)))
    (is (empty? (take 4 (keep-indexed
                         (fn [i line]
                           (let [[a b] (map parse-long (str/split line #" "))]
                             (when-not (and (match? (Float/float16ToFloat (unchecked-short i)) a)
                                            (match? (Float/intBitsToFloat (unchecked-int (bit-shift-left i 16))) b))
                               i)))
                         words))))))

(deftest fp32-rounding
  (let [p (:program (stage #'projection 3))
        plan (:plan (backend/inspect-storage p 65536))]
    (doseq [[x w] [[[16777216 1 -16777216] [1 1 1]]
                   [[Float/MAX_VALUE 0 0] [2 1 1]]
                   [[Float/MIN_VALUE 0 0] [1 1 1]]
                   [[-0.0 -0.0 -0.0] [1 1 1]]
                   [[-1 1.0000001192092896 0] [1 0.9999999403953552 1]]]
            :let [args [(mapv float x) (mapv float w) (float -0.0)]
                  expected (projection (float-array x) (float-array w) (float -0.0))]]
      (is (= (fp-bits [expected]) (fp-bits (ir/interpret p args))
             (fp-bits (native plan args)))))))

(deftest fp32-fused-array
  (let [x (mapv float [1 2 3])
        seed (float 0)
        args [x seed]
        p (:program (stage #'prefix-squares 3))
        weights (mapv float [1 1 1])
        expected (vec (prefix-squares (float-array x) seed))]
    (is (= (mapv float [1 5 14]) expected))
    (doseq [[program inputs result]
            [[p args [expected]]
             [(rev/vjp p) (conj args weights) [expected (mapv float [6 8 6]) (float 3)]]]]
      (is (= result (ir/interpret program inputs)))
      (is (= (fp-bits result)
             (fp-bits (native (:plan (backend/inspect-storage program 65536)) inputs)))))))

(deftest fp32-replay
  (let [p (rev/vjp (:program (stage #'recurrent 128)) {:wrt ['a0]})
        args [(vec (repeat 128 (float 0.125))) (float 0.25) (float 1)]
        full (:plan (backend/inspect-storage p 65536))
        replay (:plan (backend/inspect-storage p (dec (:array-bytes full))))]
    (is (pos? (:checkpoint-bytes replay)))
    (is (< (:array-bytes replay) (:array-bytes full)))
    (is (= (fp-bits (ir/interpret p args))
           (fp-bits (native full args))
           (fp-bits (native replay args))))))

(deftest public-jvm-agreement
  ;; Non-symmetric values expose input permutations and wrong scope links.
  (doseq [n [1 7]
          :let [x (mapv #(- (* 0.25 %) 0.75) (range n))
                y (mapv #(- 0.5 (* 0.125 %)) (range n))]
          [v args] [[#'chain [x y]] [#'forked [x]] [#'repeated [x]]
                    [#'scaled [x -0.25]] [#'captured [x -0.25]]]]
    (let [value (apply v (map #(if (vector? %) (double-array %) %) args))]
      (check! (stage v n) args [(if (double? value) value (vec value))]))))

(deftest lexical-composition
  (let [r (stage #'repeated 3) c (stage #'captured 3)
        x [1.0 2.0 3.0] ones [1.0 1.0 1.0]]
    (check! (update r :program rev/vjp) [x 1.0] [14.0 [2.0 4.0 6.0]])
    ;; seed * (4 + 3*x0 + 2*x1 + x2), used as two initializers
    ;; and captured in the transition.
    (check! c [x 2.0] [28.0])
    (check! (update c :program fw/jvp) [x 2.0 ones 1.0] [28.0 26.0])
    (check! (update c :program rev/vjp) [x 2.0 1.0] [28.0 [6.0 4.0 2.0] 14.0])
    (is (= [2.0 [] 1.0]
           (ir/interpret (rev/vjp (:program (stage #'captured 0))) [[] 2.0 1.0])))
    (is (= :missing-rule (decline #(stage #'discarded 3))))))

(deftest composition
  (let [x [1.0 2.0 3.0] ones [1.0 1.0 1.0]
        c (stage #'chain 3) f (stage #'forked 3) s (stage #'scaled 3)]
    (is (= 2 (count (:regions c))))
    (check! c [x ones] [29.0])
    (check! (update c :program fw/jvp) [x ones ones ones] [29.0 36.0])
    (check! (update c :program rev/vjp) [x ones 1.0] [29.0 [4.0 6.0 8.0] [4.0 6.0 8.0]])
    (is (= 3 (count (:regions f))))
    (check! f [x] [[1.0 20.0 126.0]])
    (check! (update f :program rev/vjp) [x ones] [[1.0 20.0 126.0] [30.0 72.0 138.0]])
    (check! s [x 2.0] [[8.0 16.0 24.0]])
    (check! (update s :program rev/vjp) [x 2.0 ones] [[8.0 16.0 24.0] [14.0 14.0 14.0] 6.0])))

(deftest cpu
  (let [x [1.0 -2.0 0.5] y [0.0 1.0 0.5] ones [1.0 1.0 1.0]
        g [2.0 -2.0 2.0]
        m (stage #'squares 3) l (stage #'loss 3) h (stage #'history 3)]
    (check! m [x y] [ones])
    (check! m [x x] [[4.0 16.0 1.0]])
    (check! l [x y] [3.0])
    (check! (update l :program fw/jvp) [x y ones ones] [3.0 4.0])
    (check! (update l :program rev/vjp) [x y 1.0] [3.0 g g])
    (let [xs [0.25 0.75 0.0] rows [0.5 1.0 1.0]]
      (check! h [xs] [rows])
      (check! (update h :program fw/jvp) [xs ones] [rows [1.0 2.0 5.0]])
      (check! (update h :program rev/vjp) [xs ones] [rows [4.0 3.0 1.0]]))
    (is (= :stale (with-redefs [n/* identity] (decline (:guard! l)))))
    (let [v (r/resolve-deftm-var #'loss)]
      (is (= :stale-source (with-redefs-fn {v identity} #(decline (:guard! l)))))
      (is (= :stale-source (with-redefs-fn {v identity}
                             (fn [] (decline #(bridge/stage v 3))))))))
  (is (= [0.0] (ir/interpret (:program (stage #'loss 0)) [[] []])))
  (is (= [[]] (ir/interpret (:program (stage #'history 0)) [[]])))
  (is (= :missing-rule (decline #(stage #'unsupported 3)))))

(deftest delayed-native
  (let [{:keys [guard! program]} (stage #'chain 3)
        {:keys [borrowed retained saved forward backward]} (rev/linearize program)
        emit #(-> % (backend/inspect-storage 65536) :plan)]
    (guard!)
    (is (empty? borrowed))
    (is (empty? retained))
    (is (= 1 (count saved)))
    (let [[loss & zs] (native (emit forward) [[1.0 2.0 3.0] [1.0 1.0 1.0]])
          pull (emit backward)]
      (is (= 29.0 loss))
      (is (= [2.0 3.0 4.0] zs))
      (doseq [seed [1.0 -0.5]]
        (let [g (mapv #(* seed 2.0 %) zs)]
          (is (= (into g g) (native pull [(vec zs) seed]))))))))

(deftest checkpoint-transition
  ;; 0.5 is a fixed point of a*a + 0.25 with carry derivative 1.
  (let [n 65
        xs (vec (repeat n 0.25))
        {:keys [program guard!]} (stage #'terminal n)
        d (rev/vjp program)
        full (backend/inspect-storage d 65536)
        small (backend/inspect-storage d 256)
        expected (into [0.5] (repeat n 1.0))]
    (guard!)
    (is (= :retain (:mode full)))
    (is (= :replay (:mode small)))
    (is (<= (get-in small [:plan :array-bytes]) 256))
    (is (= expected (native (:plan full) [xs 1.0])))
    (is (= expected (native (:plan small) [xs 1.0])))))

(deftest checked-carries
  ;; Execute the actual checker expansion, independently of the IR importer.
  (let [expand (requiring-resolve 'raster.compiler.core.tc-extensions/array-expansion)]
    (doseq [[op expected empty-value] [[:reduce 13.0 1.0] [:scan [4.0 8.0 13.0] []]
                                      [:map [3.0 4.0 5.0] []]]]
      (let [body (if (= :map op) '(+ xs __tc_i __tc_out) '(+ a xs __tc_i __tc_out))
            form (expand op (when-not (= :map op) '[a 1.0]) '[xs] body)
            run (eval (list 'fn '[xs __tc_i __tc_out] form))
            call #(let [v (run (double-array %) 1.0 1.0)] (if (= :reduce op) v (vec v)))]
        (is (= expected (call [1 2 3])))
        (is (= empty-value (call [])))))))

(deftest lookup-change
  (binding [*ns* (the-ns 'checked-array-cases)]
    (try
      (ns-unmap *ns* 'combine)
      (refer 'raster.numeric :only '[*] :rename '{* combine})
      (is (= :stale-lookup (:declined (frontend/prepare (r/resolve-deftm-var #'renamed)))))
      (finally
        (ns-unmap *ns* 'combine)
        (refer 'raster.numeric :only '[+] :rename '{+ combine})))))

(deftest selected-identity
  (doseq [dtype [:double :float]
          :let [tag (symbol (name dtype))
                entry (first (filter #(= [tag tag] (:tags %))
                                     (get @(::r/dispatch-table (meta #'n/+)) 2)))]]
    (is (= :add (n/floating-operation dtype #'n/+ entry)))
    (doseq [k [:target-fn :typed-target-fn]]
      (is (nil? (n/floating-operation dtype #'n/+ (assoc entry k -)))))))

(let [{:keys [fail error]} (run-tests 'checked-array-cases)]
  (shutdown-agents)
  (when (pos? (+ fail error)) (System/exit 1)))
