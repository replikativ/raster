(ns raster.compiler.backend.jvm.carrier-test
  (:require [clojure.test :refer [deftest is]]
            [raster.compiler.backend.jvm.carrier :as carrier]
            [raster.compiler.core.types :as types]))

(deftest physical-signatures-follow-the-existing-tag-definitions
  (doseq [[tag ^Class cls] types/tag->java-class
          :let [layout (carrier/specialized-info tag)]]
    (is (= cls (:class layout)) (str tag))
    (is (= (.descriptorString cls) (.descriptorString (:class-desc layout))) (str tag))
    (is (= (carrier/class-type->stack cls) (:stack-type layout)) (str tag)))
  (doseq [tag '[byte short char Byte Short Character]]
    (is (= :int (:stack-type (carrier/specialized-info tag)))))
  (is (= :float (:stack-type (carrier/deftm-info 'Float *ns*))))
  (is (= :ref (:stack-type (carrier/specialized-info 'Float))))
  (is (= Number (:class (carrier/deftm-info 'Number *ns*))))
  (is (= Object (:class (carrier/specialized-info 'Number))))
  (is (= String (:class (carrier/deftm-info 'String *ns*))))
  (is (= Object (:class (carrier/deftm-info 'raster.fn.IFn__float *ns*))))
  (is (= Float (:class (carrier/specialized-info Float))))
  (is (= Float/TYPE (:class (carrier/specialized-info Float/TYPE)))))
