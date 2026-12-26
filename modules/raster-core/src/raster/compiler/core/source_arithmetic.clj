(ns raster.compiler.core.source-arithmetic
  "Source core-inline arithmetic decisions over actual JVM operand carriers.
   These are emission plans, not type inference or proofs of operand completion.
   In particular :ref does not imply a present, numeric, or nonthrowing value.
   Do not apply these recipes to arbitrary generic calls or typed implementations.")

(def carriers
  "The number carriers, each promoting to every later one."
  [:int :long :float :double])

(def ^:private rank (zipmap carriers (range)))

(defn constant-at
  "The number v at a carrier, rounded to nearest, as `:value`. `:refused` is
   `:constant-range` where a finite v would become infinite or a nonzero one
   zero, and `:constant-inexact` where the carrier cannot hold an integer v."
  [v carrier]
  (let [x (case carrier
            :double (double v)
            :float (unchecked-float v)
            :long (when (instance? Long v) v)
            :int (when (and (instance? Long v) (<= Integer/MIN_VALUE v Integer/MAX_VALUE)) (int v))
            nil)
        finite? #(Double/isFinite (double %))]
    (cond
      (nil? x) {:refused :constant-inexact}
      (and (finite? v) (or (not (finite? x)) (not= (zero? v) (zero? x)))) {:refused :constant-range}
      (and (integer? v) (#{:float :double} carrier) (not (== (bigdec v) (BigDecimal. (double x)))))
      {:value x :refused :constant-inexact}
      :else {:value x})))

(def host-methods
  "The methods of `clojure.lang.Numbers` that the inline arithmetic of
   `clojure.core` calls (`equiv` also of `clojure.lang.Util`): the `:operator`
   the compiler knows one by, and the rule of its `:result`. `:promoted` is
   that of `binary-plan`, `:common` the comparison carrier, `:operand` the one
   carrier of all operands."
  {"add" {:operator "+" :result :promoted} "minus" {:operator "-" :result :promoted}
   "multiply" {:operator "*" :result :promoted} "divide" {:operator "/" :result :promoted}
   "quotient" {:operator "quot" :result :common} "remainder" {:operator "rem" :result :common}
   "inc" {:result :operand} "dec" {:result :operand} "abs" {:result :operand}
   "max" {:result :operand} "min" {:result :operand}
   "lt" {:operator "<" :result :bool} "lte" {:operator "<=" :result :bool}
   "gt" {:operator ">" :result :bool} "gte" {:operator ">=" :result :bool}
   "equiv" {:operator "==" :result :bool}
   "isZero" {:result :bool} "isPos" {:result :bool} "isNeg" {:result :bool}})

(def host-method
  "The method an operator of `clojure.core` calls."
  (into {"not=" "equiv"} (keep (fn [[method {:keys [operator]}]] (when operator [operator method])))
        host-methods))

(def chained-comparisons
  "The predicates that compare each two neighbours of more than two operands."
  '#{clojure.core/< clojure.core/<= clojure.core/> clojure.core/>= clojure.core/== clojure.core/=})

(defn comparison-carrier
  "Select the common comparison carrier from independently known operand carriers.
   Unlike arithmetic promotion, mixed Float/integer comparisons widen to Double.
   References and booleans require the original generic comparison semantics."
  [left right]
  (cond
    (or (#{:ref :bool} left) (#{:ref :bool} right)) :ref
    (= [:int :int] [left right]) :int
    (and (#{:int :long} left) (#{:int :long} right)) :long
    (= [:float :float] [left right]) :float
    :else :double))

(defn loop-carrier-join
  "The JVM loop-slot join over actual initializer and recurrence carriers.
   Unknown/reference carries do not become primitive from a declaration. This
   plans representation, not operand completion or source numeric equivalence."
  [initializer recurrence]
  (cond
    (or (nil? recurrence) (= initializer recurrence)) initializer
    (not (and (rank initializer) (rank recurrence))) initializer
    (or (= initializer :double) (= recurrence :double)) :double
    (or (= [initializer recurrence] [:long :float])
        (= [initializer recurrence] [:float :long])) :double
    (> (rank recurrence) (rank initializer)) recurrence
    :else initializer))

(defn loop-initializer-plan
  "Plan the existing contextual Float-literal checkpoint before the slot join.
   `input` is the actually emitted initializer carrier; `recurrence` must come
   from the loop's recurrence plan. A retained Float binder can contextualize a
   bare Double literal only when the recurrence is Float. Explicit expressions,
   reference initializers and wider recurrences are never narrowed from a tag.
   This does not prove a loop's normal-return carrier or reassociation legality."
  [binder initializer input recurrence]
  (let [contextual? (and (= input :double) (= recurrence :float)
                         (= 'float (:raster.type/tag (meta binder)))
                         (instance? Double initializer))
        completed (if contextual? :float input)]
    {:input-carrier input :completed-carrier completed
     :slot-carrier (loop-carrier-join completed recurrence)
     :contextual-float-literal? (boolean contextual?)}))

(defn binary-plan
  "Plan one step of the source inline left fold for +, -, *, or /.
   Inputs are actual stack carriers, never logical dtype annotations. Callers
   retain operand evaluation order and handle unary/zero-argument source calls
   separately. A :numbers plan can still throw during numeric conversion, even
   when its selected overload uses IEEE division."
  [operator left right]
  (when-not (and (contains? #{"+" "-" "*" "/"} operator)
                 (every? #{:int :long :float :double :ref :bool} [left right]))
    (throw (ex-info "Unsupported source arithmetic invocation"
                    {:reason :unsupported-source-arithmetic-invocation
                     :operator operator :operand-carriers [left right]})))
  (if (or (contains? #{:ref :bool} left) (contains? #{:ref :bool} right))
    (let [normalize #(case % :int :long :float :double :bool :ref %)
          inputs [(normalize left) (normalize right)]
          result (if (some #{:double} inputs) :double :ref)]
      {:kind :numbers :input-carriers inputs :result-carrier result
       :method-name (host-method operator)})
    (let [target (if (= operator "/")
                   (if (= [:float :float] [left right]) :float :double)
                   (case left
                     :int (case right :int :int :long :long :float :float :double)
                     :long (case right (:int :long) :long :double)
                     :float (if (= right :float) :float :double)
                     :double :double))]
      {:kind :primitive :input-carriers [target target] :result-carrier target})))

(defn host-result
  "The carrier of what a method of `host-methods` returns for operands of
   these carriers, nil for one that is no number. nil when it is not known."
  [method carriers]
  (let [{:keys [operator result]} (host-methods method)
        [left right] carriers]
    (cond
      (= :bool result) :bool
      (not (every? rank carriers)) nil
      (= :operand result) (when (apply = carriers) left)
      (= :common result) (comparison-carrier left right)
      (nil? right) left
      :else (:result-carrier (binary-plan operator left right)))))
