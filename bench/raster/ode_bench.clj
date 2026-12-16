;; Standalone entry point, including when bench is outside the classpath.
(load-file (str (clojure.java.io/file (.getParent (clojure.java.io/file *file*)) "dp5_fixture.clj")))
(raster.dp5-fixture/-main)
