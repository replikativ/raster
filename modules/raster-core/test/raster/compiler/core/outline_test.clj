(ns raster.compiler.core.outline-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.core.outline :as outline]
            [raster.compiler.core.value-completion :as completion]
            [raster.compiler.backend.jvm.bytecode :as bc]))

(defn- tagged [sym tag] (with-meta sym {:tag tag}))

(defn- split [producer]
  (let [x (tagged 'x 'float)
        y (tagged 'y 'float)
        program (list 'loop* [(tagged 'i 'long) 0]
                      (list 'let* [x producer y x] y))]
    (outline/outline program {:size-of (constantly 1) :block-threshold 0 :chunk-budget 1
                              :new-name #(gensym "chunk_") :env '{xs floats}})))

(defn- compile-outlined [{:keys [helpers form]}]
  (let [spec (fn [name params body ret]
               {:name name :params params :walked-body [body] :return-tag ret
                :element-type :float :source-ns *ns*})
        specs (into [(spec 'run [(tagged 'xs 'floats)] form 'float)]
                    (map (fn [{:keys [name params body return-tag]}]
                           (spec name params body return-tag))) helpers)]
    (:methods (bc/compile-specialized-class! "raster.compiled.FloatFrame" specs))))

(deftest direct-float-frames
  (let [{:keys [helpers form] :as plan} (split '(clojure.core/aget xs i))
        methods (compile-outlined plan)
        ^java.lang.reflect.Method run (methods 'run)]
    (is (= 1 (count helpers)))
    (is (= '(clojure.core/float-array 1) (second (second form))))
    (is (= 2 (count (second form))))
    (is (= (class (float-array 0))
           (first (.getParameterTypes ^java.lang.reflect.Method (methods (:name (first helpers)))))))
    (doseq [value [(float 0.0) (float -0.0) Float/MIN_VALUE Float/MAX_VALUE
                   Float/POSITIVE_INFINITY (Float/intBitsToFloat 0x7fc00037)]]
      (let [result (.invoke run nil (object-array [(float-array [value])]))]
        (is (= (Float/floatToRawIntBits value) (Float/floatToRawIntBits result)))))))

(deftest result-tags-alone-do-not-allow-float-storage
  (doseq [expr [nil 1.0000000001 '(if flag nil (clojure.core/float x))
                '(other/float 1) '(aget xs i) '(clojure.core/aget ys i)
                (list 'clojure.core/aget (with-meta 'xs {:raster.type/tag 'doubles}) 'i)
                (with-meta '(unknown) {:raster.type/tag 'float})]]
    (is (empty? (:helpers (split expr))) (pr-str expr)))
  (is (= 1 (count (:helpers (split '(clojure.core/float 1.0000000001)))))))

(deftest no-live-outs-need-no-frames
  (let [frames (outline/new-frames)
        plan (outline/outline-bindings [['x 1] ['y 2]] '[y] {}
                                       {:size-of (constantly 1) :chunk-budget 1
                                        :new-name #(gensym "chunk_") :frames frames})]
    (is (= 1 (count (:helpers plan))))
    (is (empty? (outline/frame-bindings frames (:frame plan))))
    (is (empty? (:params (first (:helpers plan)))))))

(deftest shared-capacity-and-per-helper-parameters
  (let [frames (outline/new-frames)
        ;; The two cuts need two floats, then one float and one double.
        ;; A local named count must survive even though clojure.core defines it.
        plan (outline/outline-bindings
              [[(tagged 'count 'float) (float 1)] [(tagged 'b 'float) (float 2)]
               [(tagged 'c 'float) '(clojure.core/float count)] [(tagged 'd 'double) 4.0]
               ['last-value '[b c d]]]
              '[last-value] {}
              {:size-of (constantly 1) :chunk-budget 2
               :new-name #(gensym "chunk_") :frames frames})]
    (is (= {:double 1 :float 2} (:frame plan)))
    (is (= '[[floats] [doubles floats float]]
           (mapv (fn [h] (mapv (comp :tag meta) (:params h))) (:helpers plan))))
    (is (= '[(clojure.core/double-array 1) (clojure.core/float-array 2)]
           (mapv second (outline/frame-bindings frames (:frame plan)))))))

(deftest reuse-float-frame-across-cuts-and-iterations
  (let [program (list 'loop* [(tagged 'i 'long) 0 (tagged 'acc 'float) (float 0)]
                      (list 'if '(clojure.core/< i (clojure.core/alength xs))
                            (list 'let* [(tagged 'x 'float) '(clojure.core/aget xs i)
                                         (tagged 'next-value 'float)
                                         '(clojure.core/float (clojure.core/+ acc x))
                                         (tagged 'j 'long) '(clojure.core/inc i)]
                                  '(recur j next-value))
                            'acc))
        plan (outline/outline program {:size-of (constantly 1) :block-threshold 0 :chunk-budget 1
                                       :new-name #(gensym "chunk_") :env '{xs floats}})
        ^java.lang.reflect.Method run (get (compile-outlined plan) 'run)]
    (is (= 2 (count (:helpers plan))))
    (is (= '[(clojure.core/float-array 1)] (vec (take-nth 2 (rest (second (:form plan)))))))
    (doseq [[input expected] [[[] 0.0] [[16777216 1 -16777216] 0.0] [[2 3 4] 9.0]]]
      (is (= (float expected) (.invoke run nil (object-array [(float-array input)])))))))

(defn- cuts [pairs]
  (outline/outline-bindings (conj pairs ['out (first (peek pairs))]) '[out] '{xs floats}
                            {:size-of (constantly 1) :chunk-budget 1 :lenient? true
                             :new-name #(gensym "chunk_") :frames (outline/new-frames)}))

(deftest primitive-frames-require-matching-producers
  (doseq [[tag value wrong frame] [['float (float 1) 1.0 :float]
                                   ['double 1.0 (float 1) :double]
                                   ['int (int 1) 4294967297 :long]
                                   ['long 1 (int 1) :long]]]
    (let [x (tagged 'x tag)]
      (is (= {frame 1} (:frame (cuts [[x value]]))))
      (doseq [expr [nil wrong 1/3 (with-meta '(unknown) {:raster.type/tag tag})
                    (list (symbol "other" (name tag)) 1)
                    (list (symbol "clojure.core" (name tag)) 1 2)]]
        (is (nil? (cuts [[x expr]])) (pr-str [tag expr]))))))

(deftest evidence-follows-the-value-through-cuts
  (let [x (tagged 'x 'float) y (tagged 'y 'float)
        read-x '(clojure.core/aget xs 0)]
    (is (= {:float 1} (:frame (cuts [[x read-x] [y 'x]]))))
    (is (nil? (cuts [[(tagged 'x 'Object) read-x] [y 'x]])))
    (is (nil? (cuts [[x read-x] [x nil] [y 'x]])))
    (is (nil? (cuts [[x read-x] [y '(clojure.core/+ x 1.0)]])))
    (is (= {:float 1 :double 1}
           (:frame (cuts [[x read-x] [(tagged 'y 'double) '(clojure.core/+ x 1.0)]]))))
    (is (= {:float 1}
           (:frame (cuts [[x (completion/complete-value
                              (completion/bytecode-floating-input-contract
                               Float/TYPE (completion/bytecode-operand-context {})) 1.0)]]))))))

(deftest emitted-float-fold-and-alias
  (let [program (list 'loop* [(tagged 'i 'long) 0]
                      (list 'let* [(tagged 'a 'float) '(clojure.core/aget xs i)
                                   (tagged 'b 'float) 'a
                                   (tagged 'c 'float) (list 'clojure.core/+ 'b (float 1) (float -16777216))
                                   (tagged 'd 'float) 'c] 'd))
        plan (outline/outline program {:size-of (constantly 1) :block-threshold 0 :chunk-budget 1
                                       :new-name #(gensym "chunk_") :env '{xs floats}})
        ^java.lang.reflect.Method run (get (compile-outlined plan) 'run)]
    (is (= 3 (count (:helpers plan))))
    (is (= 0.0 (.invoke run nil (object-array [(float-array [16777216])]))))))

(deftest occurrence-hints-cannot-change-a-frame-parameter
  (let [x (tagged 'x 'float)
        y (tagged 'y 'float)
        plan (cuts [[x (float 1)] [y (tagged 'x 'double)]])]
    (is (= '[floats float] (mapv (comp :tag meta) (:params (second (:helpers plan))))))))
