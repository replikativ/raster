(ns raster.compiler.dp5-fixture
  "Adaptive Dormand–Prince 5(4) on Lorenz with raster-core only: records made with
   defvalue, broadcast stages, a reduce! error norm and an Fn argument. Follows
   raster.ode.core/dp5-step! and bench/raster/dp5_fixture.clj."
  (:refer-clojure :exclude [alength aclone])
  (:require [raster.arrays :refer [alength aclone acopy!]]
            [raster.core :refer [deftm defvalue broadcast reduce! muladd]]
            [raster.numeric :as n]))

(defvalue Tolerance [atol :- Double, rtol :- Double])

(defvalue StageCache [k1 :- (Array double), k2 :- (Array double), k3 :- (Array double),
                      k4 :- (Array double), k5 :- (Array double), k6 :- (Array double),
                      k7 :- (Array double), utilde :- (Array double),
                      atol :- Double, rtol :- Double])

(deftm make-cache [tolerance :- Tolerance, u0 :- (Array double)] :- StageCache
  (->StageCache (n/similar u0) (n/similar u0) (n/similar u0) (n/similar u0)
                (n/similar u0) (n/similar u0) (n/similar u0) (n/similar u0)
                (:atol tolerance) (:rtol tolerance)))

(def ^:private ^:const a21 (/ 1.0 5.0))
(def ^:private ^:const a31 (/ 3.0 40.0)) (def ^:private ^:const a32 (/ 9.0 40.0))
(def ^:private ^:const a41 (/ 44.0 45.0)) (def ^:private ^:const a42 (/ -56.0 15.0))
(def ^:private ^:const a43 (/ 32.0 9.0))
(def ^:private ^:const a51 (/ 19372.0 6561.0)) (def ^:private ^:const a52 (/ -25360.0 2187.0))
(def ^:private ^:const a53 (/ 64448.0 6561.0)) (def ^:private ^:const a54 (/ -212.0 729.0))
(def ^:private ^:const a61 (/ 9017.0 3168.0)) (def ^:private ^:const a62 (/ -355.0 33.0))
(def ^:private ^:const a63 (/ 46732.0 5247.0)) (def ^:private ^:const a64 (/ 49.0 176.0))
(def ^:private ^:const a65 (/ -5103.0 18656.0))
(def ^:private ^:const b1 (/ 35.0 384.0)) (def ^:private ^:const b3 (/ 500.0 1113.0))
(def ^:private ^:const b4 (/ 125.0 192.0)) (def ^:private ^:const b5 (/ -2187.0 6784.0))
(def ^:private ^:const b6 (/ 11.0 84.0))
(def ^:private ^:const e1 (- (/ 35.0 384.0) (/ 5179.0 57600.0)))
(def ^:private ^:const e3 (- (/ 500.0 1113.0) (/ 7571.0 16695.0)))
(def ^:private ^:const e4 (- (/ 125.0 192.0) (/ 393.0 640.0)))
(def ^:private ^:const e5 (- (/ -2187.0 6784.0) (/ -92097.0 339200.0)))
(def ^:private ^:const e6 (- (/ 11.0 84.0) (/ 187.0 2100.0)))
(def ^:private ^:const e7 (/ -1.0 40.0))

(deftm dp5-step!
  "One Dormand–Prince step into the cache. Returns the scaled error norm."
  [cache :- StageCache, f :- (Fn [(Array double) (Array double) Double]),
   u :- (Array double), t :- Double, dt :- Double] :- Double
  (let [k1 (:k1 cache) k2 (:k2 cache) k3 (:k3 cache) k4 (:k4 cache)
        k5 (:k5 cache) k6 (:k6 cache) k7 (:k7 cache) utilde (:utilde cache)
        n (alength u)]
    (f k1 u t)
    (f k2 (muladd (broadcast [u k1] (+ u (* dt a21 k1)))) (+ t (* 0.2 dt)))
    (f k3 (muladd (broadcast [u k1 k2] (+ u (* dt (+ (* a31 k1) (* a32 k2)))))) (+ t (* 0.3 dt)))
    (f k4 (muladd (broadcast [u k1 k2 k3]
                             (+ u (* dt (+ (* a41 k1) (* a42 k2) (* a43 k3))))))
       (+ t (* 0.8 dt)))
    (f k5 (muladd (broadcast [u k1 k2 k3 k4]
                             (+ u (* dt (+ (* a51 k1) (* a52 k2) (* a53 k3) (* a54 k4))))))
       (+ t (* (/ 8.0 9.0) dt)))
    (f k6 (muladd (broadcast [u k1 k2 k3 k4 k5]
                             (+ u (* dt (+ (* a61 k1) (* a62 k2) (* a63 k3) (* a64 k4)
                                           (* a65 k5))))))
       (+ t dt))
    (acopy! (muladd (broadcast [u k1 k3 k4 k5 k6]
                               (+ u (* dt (+ (* b1 k1) (* b3 k3) (* b4 k4) (* b5 k5) (* b6 k6))))))
            0 utilde 0 n)
    (f k7 utilde (+ t dt))
    (let [atol (:atol cache) rtol (:rtol cache)
          err (muladd (reduce! [acc 0.0] [k1 k3 k4 k5 k6 k7 u utilde]
                               (let [ei (* dt (+ (* e1 k1) (* e3 k3) (* e4 k4)
                                                 (* e5 k5) (* e6 k6) (* e7 k7)))
                                     sc (+ atol (* rtol (n/max (n/abs u) (n/abs utilde))))
                                     r (/ ei sc)]
                                 (+ acc (* r r)))))]
      (n/sqrt (/ err n)))))

(deftm solve
  "Integrate du/dt = f(u, t) from t0 to tf with adaptive steps. Returns u(tf)."
  [f :- (Fn [(Array double) (Array double) Double]), u0 :- (Array double),
   t0 :- Double, tf :- Double, dt0 :- Double, atol :- Double, rtol :- Double]
  (let [n-dim (alength u0)
        cache (make-cache (->Tolerance atol rtol) u0)
        u (n/similar u0)
        u-save (n/similar u0)
        utilde (:utilde cache)]
    (acopy! u0 0 u 0 n-dim)
    (loop [t t0, dt dt0]
      (if (>= t tf)
        (aclone u)
        (let [step (n/min dt (- tf t))
              _ (acopy! u 0 u-save 0 n-dim)
              err (double (dp5-step! cache f u t step))]
          (if (<= err 1.0)
            (let [_ (acopy! utilde 0 u 0 n-dim)
                  factor (n/min 5.0 (n/max 0.2 (* 0.9 (n/pow err -0.2))))]
              (recur (+ t step) (* step factor)))
            (let [factor (n/max 0.2 (* 0.9 (n/pow err -0.2)))
                  _ (acopy! u-save 0 u 0 n-dim)]
              (recur t (* step factor)))))))))

(deftm lorenz! [du :- (Array double), u :- (Array double), t :- Double]
  (let [x (aget u 0) y (aget u 1) z (aget u 2)]
    (aset du 0 (* 10.0 (- y x)))
    (aset du 1 (- (* x (- 28.0 z)) y))
    (aset du 2 (- (* x y) (* (/ 8.0 3.0) z)))))

(def u0 (double-array [1.0 0.0 0.0]))
