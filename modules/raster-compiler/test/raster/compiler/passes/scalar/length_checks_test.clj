(ns raster.compiler.passes.scalar.length-checks-test
  (:require [clojure.test :refer [are deftest is]]
            [raster.compiler.core.op-descriptor :as descriptor]
            [raster.compiler.core.typed-macros :as typed-macros]
            [raster.compiler.passes.scalar.length-checks :as checks]
            [raster.par]))

(descriptor/register-buffer-write! `add-into! :accumulate 1)

(defn- marked [check] (with-meta check {typed-macros/length-check-mark true}))

(defn- check
  "The check that `a` and `b` have one length, as the typed macros write it."
  [a b]
  (marked
   (list 'if (list 'clojure.core/== (list 'clojure.core/alength a) (list 'clojure.core/alength b))
         (list 'clojure.core/alength a)
         (list 'throw (list 'clojure.core/ex-info "different lengths" {:lengths [(list 'clojure.core/alength a) (list 'clojure.core/alength b)]})))))

(defn- total [a] (list 'raster.par/reduce 's 0.0 'i (list 'clojure.core/alength a) (list 'clojure.core/+ 's (list 'clojure.core/aget a 'i))))
(defn- doubled [a] (list 'raster.par/pmap 'i (list 'clojure.core/alength a) 'double (list 'clojure.core/* 2.0 (list 'clojure.core/aget a 'i))))

(deftest a-check-that-holds-is-gone
  (is (= (list 'let* ['ys (doubled 'xs) 's (total 'ys)] 's)
         (checks/settle (list 'let* ['ys (doubled 'xs) 'n (check 'xs 'ys) 's (total 'ys)] 's)))
      "a map has the length of its extent")
  (is (= (list 'let* ['ys '(clojure.core/aclone xs) 'n '(clojure.core/alength xs)] 'n)
         (checks/settle (list 'let* ['ys '(clojure.core/aclone xs) 'n (check 'xs 'ys)] 'n)))
      "its value stays where it is read")
  (let [size (with-meta 'n {:raster.type/tag 'long}) made (list 'clojure.core/double-array size)]
    (is (= '(let* [xs (clojure.core/double-array n) ys (clojure.core/double-array n)] [xs ys])
           (checks/settle (list 'let* ['xs made 'ys made 'm (check 'xs 'ys)] '[xs ys]))))))

(def ^:private integers "What is known of two `long` and two `int` names."
  (assoc checks/nothing :tags '{n long m long i int j int}))

(defn- settled?
  "Whether a check that arrays of the sizes `a` and `b` have one length is gone."
  [a b]
  (nil? (some #(and (seq? %) (= 'throw (first %)))
              (tree-seq coll? seq (checks/settle integers (list 'let* ['xs (list 'clojure.core/double-array a) 'ys (list 'clojure.core/float-array b)
                                                                       'k (check 'xs 'ys)] '[xs ys]))))))

(deftest equal-terms-are-equal-numbers
  (are [a b] (settled? a b)
    'n 'n
    '(clojure.core/* (long n) m) '(raster.numeric/* n m)
    '(clojure.core/int n) 'n
    '(long i) 'i
    '(clojure.core/long (clojure.core/int n)) 'n)
  (are [a b] (not (settled? a b))
    'n 'm
    '(clojure.core/long (clojure.core/quot (clojure.core/unchecked-int n) 2)) '(clojure.core/long (clojure.core/quot n 2))
    ;; The carriers of the operands select the multiplication, and that of two `int` wraps.
    '(clojure.core/* i j) '(clojure.core/* (long i) (long j))
    '(clojure.core/long x) 'x
    ;; A Var may hold another number the next time.
    'user/n 'user/n
    '(clojure.core/long (f n)) '(clojure.core/long (f n)))
  (let [narrowed (list 'let* ['k (marked '(if (clojure.core/== (clojure.core/int n) n) n (throw (clojure.core/ex-info "x" {}))))] 'k)]
    (is (= narrowed (checks/settle integers narrowed)) "a conversion that may fail when the check is made"))
  (let [kept (list 'let* ['a '(clojure.core/double-array n) 'k (marked '(if (clojure.core/== (.invk f-impl n) (.invk g-impl n)) 1 (throw (clojure.core/ex-info "x" {}))))] 'k)]
    (is (= kept (checks/settle integers kept)) "two methods of the same operands")))

(deftest a-size-that-is-computed-is-not-written-again
  (doseq [size '[(clojure.core/long (next-size log)) x (clojure.core/* x 2.0)]]
    (let [kept (list 'let* ['xs (list 'clojure.core/double-array size) 'k (check 'xs 'ys)] '[xs k])]
      (is (= kept (checks/settle kept)))))
  (let [kept '(let* [ys (clojure.core/double-array n 1.0)] ys)] (is (= kept (checks/settle integers kept)))))

(deftest a-check-is-made-once
  (is (= (list 'let* ['n (check 'xs 'ys) 's (total 'xs) 'r (total 'ys)] '[s r])
         (checks/settle (list 'let* ['n (check 'xs 'ys) 's (total 'xs) 'm (check 'xs 'ys) 'r (total 'ys)] '[s r]))))
  (is (= (list 'let* ['n (check 'xs 'ys) 'xs '(f) 'm (check 'xs 'ys)] '[n m])
         (checks/settle (list 'let* ['n (check 'xs 'ys) 'xs '(f) 'm (check 'xs 'ys)] '[n m])))
      "a name that is bound anew is another array"))

(deftest a-check-moves-before-work-that-nobody-sees
  (is (= (list 'let* ['n (check 'xs 'zs) 's (total 'xs) 'ys (doubled 'xs) 'r (total 'ys)] '[s r])
         (checks/settle (list 'let* ['s (total 'xs) 'ys (doubled 'xs) 'n (check 'ys 'zs) 'r (total 'ys)] '[s r])))
      "over the length that the array is made with")
  (is (= (list 'let* ['n (check 'xs 'ys) 's (list 'clojure.core// (total 'xs) 2.0)] 's)
         (let [[_ [n check* s sum] body] (checks/settle (list 'let* ['s (list 'clojure.core// (list 'let* ['m (check 'xs 'ys)] (total 'xs)) 2.0)] 's))]
           (list 'let* ['n check* s sum] body)))
      "out of the expression that it is written in")
  (let [made ['ms '(clojure.core/aclone xs)]
        filled '(dotimes [i 3] (clojure.core/aset ms i 0.0))]
    (is (= (list 'let* ['n (check 'xs 'ys) 'ms '(clojure.core/aclone xs) '_ filled] '[n ms])
           (checks/settle (list 'let* (conj made '_ filled 'n (check 'ms 'ys)) '[n ms])))
        "a loop that fills an array made here")
    (let [stores '(raster.par/map-void! i 3 (clojure.core/aset ms i 0.0))]
      (is (= (list 'let* ['n (check 'xs 'ys) 'ms '(clojure.core/aclone xs) '_ stores] '[n ms])
             (checks/settle (list 'let* (conj made '_ stores 'n (check 'ms 'ys)) '[n ms])))
          "parallel stores to an array made here"))
    (let [call (list `add-into! 'xs 'ms)]
      (is (= (list 'let* ['n (check 'xs 'ys) 'ms '(clojure.core/aclone xs) '_ call] '[n ms])
             (checks/settle (list 'let* (conj made '_ call 'n (check 'ms 'ys)) '[n ms])))
          "a call that writes only an array made here")
      (let [kept (list 'let* ['_ (list `add-into! 'xs 'out) 'n (check 'xs 'ys)] 'n)]
        (is (= kept (checks/settle kept)) "a call that writes an array of the caller"))
      (let [kept (list 'let* (conj made 'r call 'k '(keep! r) '_ filled 'n (check 'xs 'ys)) '[n ms])]
        (is (= kept (checks/settle kept)) "an array that another may hold by the result of the call")))
    (let [kept (list 'let* (conj made 'k '(keep! ms) '_ filled 'n (check 'xs 'ys)) '[n ms])]
      (is (= kept (checks/settle kept)) "an array that another may hold is seen")))
  (let [kept (list 'let* ['_ '(clojure.core/aset out 0 1.0) 'n (check 'xs 'ys) 's (total 'xs)] 's)]
    (is (= kept (checks/settle kept)) "a write to an array of the caller stays before it"))
  (let [kept (list 'let* ['zs '(f xs) 'n (check 'zs 'ys)] 'n)]
    (is (= kept (checks/settle kept)) "an unknown call stays before it")))

(deftest a-check-moves-into-and-across-no-try
  (doseq [kept [(list 'let* ['v '(try (clojure.core/aget xs i) (catch Exception _ 0.0)) 'n (check 'xs 'ys)] '[v n])
                (list 'let* ['v (list 'clojure.core/+ '(try (clojure.core/aget xs i) (catch Exception _ 0.0))
                                      (list 'let* ['n (check 'xs 'ys)] (total 'xs)))] 'v)
                (list 'let* ['s (total 'xs) 'v (list 'try (list 'let* ['n (check 'xs 'ys)] (total 'ys)) '(catch Exception _ 0.0))] '[s v])
                (list 'let* ['ms '(clojure.core/double-array (clojure.core/long (next-size log))) 'n (check 'xs 'ys)] '[ms n])]]
    (is (= kept (checks/settle kept)))))

(deftest a-check-over-a-converted-size-moves-too
  (let [made ['ms '(clojure.core/double-array (clojure.core/* (long n) 2))]
        size (second made)]
    (is (= (list 'let* ['k (list 'if '(clojure.core/== (clojure.core/* (long n) 2) (clojure.core/alength ys))
                                 '(clojure.core/* (long n) 2)
                                 '(throw (clojure.core/ex-info "different lengths"
                                                               {:lengths [(clojure.core/* (long n) 2) (clojure.core/alength ys)]})))
                        'ms size '_ '(dotimes [i 3] (clojure.core/aset ms i 0.0)) 'r (total 'ms) 's (total 'ys)]
                 '[r s])
           (checks/settle integers
                          (list 'let* (conj made '_ '(dotimes [i 3] (clojure.core/aset ms i 0.0))
                                            'k (check 'ms 'ys) 'r (total 'ms) 'm (check 'ms 'ys) 's (total 'ys))
                                '[r s]))))))

(deftest a-check-stays-in-its-loop-and-branch
  (doseq [kept [(list 'dotimes ['k 3] (list 'let* ['n (check 'xs 'ys)] (list 'f 'n)))
                (list 'let* ['r (list 'if 'c (list 'let* ['n (check 'xs 'ys)] (total 'xs)) 0.0)] 'r)
                (list 'loop* ['k 0] (list 'if '(clojure.core/< k 3) (list 'let* ['n (check 'xs 'ys)] (list 'recur '(clojure.core/inc k))) 'k))]]
    (is (= kept (checks/settle kept)))))

(deftest another-condition-is-left-alone
  (doseq [kept ['(let* [n (if (clojure.core/== (clojure.core/aget xs 0) 1.0) 1 (throw (clojure.core/ex-info "x" {})))] n)
                '(let* [v (if (clojure.core/== x x) x (throw (clojure.core/ex-info "not a number" {})))] v)
                (list 'let* ['s (total 'xs) 'n (with-meta (check 'xs 'ys) nil)] '[s n])
                '(let* [s (g) n (if (clojure.core/== a b) a (h))] n)]]
    (is (= kept (checks/settle kept)))))
