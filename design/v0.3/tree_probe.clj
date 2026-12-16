(ns tree-probe
  (:require [raster.compiler.core.params-flatten :as tree]
            [raster.params :as rp]))

(def form
  '(rp/defmodel difference
     [w :- (Params (HMap :mandatory {:k/w (Param (Array double))
                                     :q/w (Param (Array double))}))]
     :- Double
     (clojure.core/- (clojure.core/aget (:k/w w) 0) (clojure.core/aget (:q/w w) 0))))

;; Compare two expansions in a fresh JVM. Both go through defmodel and the JIT.
;; Production needs fresh lexical IDs and a stable ABI independent of display symbols.
(defn run [definition]
  (eval definition)
  (let [values {:k/w (double-array [5.0]) :q/w (double-array [2.0])}]
    ((resolve (second definition)) values)))

(let [baseline (run form)
      slots {['w [:k/w]] (gensym "slot") ['w [:q/w]] (gensym "slot")}
      distinct-slots (fn [root path]
                       (or (get slots [root path])
                           (throw (ex-info "Unknown slot" {:root root :path path}))))
      prototype (with-redefs [tree/path->sym distinct-slots]
                  (run (list* (first form) 'difference2 (drop 2 form))))]
  (prn {:expected 3.0 :ordinary baseline :distinct-slots prototype})
  (assert (= 3.0 prototype)))
