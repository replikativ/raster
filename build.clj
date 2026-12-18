(ns build
  "Build tasks for raster.

  Usage:
    clj -T:build clean
    clj -T:build jar
    clj -T:build deploy
    clj -T:build release
    clj -T:build install"
  (:refer-clojure :exclude [test])
  (:require [clojure.java.io :as io]
            [clojure.tools.build.api :as b]
            [borkdude.gh-release-artifact :as gh]
            [deps-deploy.deps-deploy :as dd])
  (:import [clojure.lang ExceptionInfo]))

(def org "replikativ")
(def lib 'org.replikativ/raster)
(def current-commit (b/git-process {:git-args "rev-parse HEAD"}))
(def version (format "0.2.%s" (b/git-count-revs nil)))
(def class-dir "target/classes")
(def basis (b/create-basis {:project "deps.edn"}))
(def jar-file (format "target/%s-%s.jar" (name lib) version))

(defn- dependency-coordinate [[library coordinate]]
  [library
   (cond
     (:mvn/version coordinate) {:mvn/version (:mvn/version coordinate)}
     (:git/sha coordinate) {:git/sha (:git/sha coordinate)}
     :else {:unversioned true})])

(defn- source-namespace [file]
  (with-open [reader (java.io.PushbackReader. (io/reader file))]
    (binding [*read-eval* false]
      (let [form (read {:eof nil :read-cond :allow :features #{:clj}} reader)]
        (when (and (seq? form) (= 'ns (first form)) (symbol? (second form)))
          (second form))))))

(def source-dirs ["src" "modules/raster-core/src" "modules/raster-compiler/src"])

(defn- packaged-source-namespaces []
  (->> (mapcat #(file-seq (io/file %)) source-dirs)
       (filter #(and (.isFile %) (re-find #"\.clj[cs]?$" (.getName %))))
       (keep source-namespace)
       distinct
       (sort-by str)
       vec))

(defn- compiler-build-manifest []
  {:schema-version 2
   :library lib
   :version version
   :revision current-commit
   :runtime {:java-version (System/getProperty "java.version")
             :clojure-version (clojure-version)}
   :source-namespaces (packaged-source-namespaces)
   :dependencies (into (sorted-map) (map dependency-coordinate) (:libs basis))})

(defn- write-compiler-build-manifest! []
  (let [file (io/file class-dir "raster" "compiler-build.edn")]
    (io/make-parents file)
    (spit file (str (pr-str (compiler-build-manifest)) "\n"))))

(defn clean
  [_]
  (b/delete {:path "target"}))

(defn jar
  [_]
  (b/write-pom {:class-dir class-dir
                :src-pom "./template/pom.xml"
                :lib lib
                :version version
                :basis basis
                :src-dirs ["src"]})
  (b/copy-dir {:src-dirs source-dirs
               :target-dir class-dir})
  (write-compiler-build-manifest!)
  (b/jar {:class-dir class-dir
          :jar-file jar-file}))

(defn deploy
  "Don't forget to set CLOJARS_USERNAME and CLOJARS_PASSWORD env vars."
  [_]
  (dd/deploy {:installer :remote :artifact jar-file
              :pom-file (b/pom-path {:lib lib :class-dir class-dir})}))

(defn fib [a b]
  (lazy-seq (cons a (fib b (+ a b)))))

(defn retry-with-fib-backoff [retries exec-fn test-fn]
  (loop [idle-times (take retries (fib 1 2))]
    (let [result (exec-fn)]
      (if (test-fn result)
        (do (println "Returned: " result)
            (if-let [sleep-ms (first idle-times)]
              (do (println "Retrying with remaining back-off times (in s): " idle-times)
                  (Thread/sleep (* 1000 sleep-ms))
                  (recur (rest idle-times)))
              result))
        result))))

(defn try-release []
  (try (gh/overwrite-asset {:org org
                            :repo (name lib)
                            :tag version
                            :commit current-commit
                            :file jar-file
                            :content-type "application/java-archive"
                            :draft false})
       (catch ExceptionInfo e
         (assoc (ex-data e) :failure? true))))

(defn release
  [_]
  (println "Trying to release artifact...")
  (let [ret (retry-with-fib-backoff 10 try-release :failure?)]
    (if (:failure? ret)
      (do (println "GitHub release failed!")
          (System/exit 1))
      (println (:url ret)))))

(defn install
  [_]
  (clean nil)
  (jar nil)
  (b/install {:basis (b/create-basis {})
              :lib lib
              :version version
              :jar-file jar-file
              :class-dir class-dir}))
