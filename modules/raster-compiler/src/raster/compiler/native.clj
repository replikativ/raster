(ns raster.compiler.native
  "Ordered programs compiled for the CPU by the C compiler of the machine.

    (native/compile-program program {:permissions #{:reassociate :target-functions}})

  gives a function that takes and returns what that of `jvm/compile-program`
  does, with its rules for sizes, for indices from a table and for arrays that are written. An array of
  another class is refused, and a number is converted to the carrier of its
  input, as a primitive parameter would be. It computes
  the schedule of the devices (`raster.compiler.backend.c`). Nothing loads this
  namespace by itself, and without a C compiler a program is declined.

  C works on the Java arrays themselves. The garbage collector waits meanwhile,
  so a long computation is cut into calls of about `step-elements`. A group is
  not cut further, and neither is the combination of all groups."
  (:require [clojure.string :as str]
            [raster.compiler.backend.c :as c]
            [raster.compiler.backend.kernel :as kernel]
            [raster.compiler.ir.ordered :as ir]
            [raster.compiler.passes.fusion :as fusion]
            [raster.compiler.passes.schedule :as schedule]
            [raster.compiler.passes.simplify :as simplify]
            [raster.compiler.passes.workspace :as workspace]
            [raster.compiler.target :as target])
  (:import [java.lang.foreign Arena FunctionDescriptor Linker Linker$Option MemoryLayout MemorySegment SymbolLookup ValueLayout]
           [java.lang.invoke MethodHandle MethodHandleProxies MethodType]
           [java.nio.file Files Path]
           [java.nio.file.attribute FileAttribute]
           [java.util.concurrent ConcurrentLinkedDeque]
           [java.util.function Function]))

(set! *warn-on-reflection* true)

(def ^:private flags
  "Each operation is that of the program: nothing is contracted and nothing
  reordered. Only the traps and `errno`, which nobody reads, are given up."
  (into ["-O3" "-march=native" "-ffp-contract=off" "-fno-math-errno" "-fno-trapping-math" "-shared" "-fPIC"]
        (map #(str "-fno-builtin-" %)) c/library-functions))

(def ^:private step-elements
  "The elements of one call: at a few nanoseconds each, about a millisecond."
  262144)

(def ^:private argument-slots
  "What a call from Java may take: a method has 255 slots, of which an array on
  the heap needs three, a number two, and the machinery of the call some."
  240)

(defn- compiler [] (or (System/getenv "RASTER_CC") "cc"))

(defn- version [command]
  ;; The executable behind cc can change while a REPL is running.
  (try
    (let [^java.util.List argv [command "--version"]
          process (.start (.redirectErrorStream (ProcessBuilder. argv) true))
          output (slurp (.getInputStream process))]
      (when (and (zero? (.waitFor process)) (not (str/blank? output))) output))
    (catch java.io.IOException _ nil)))

(defn toolchain
  "The identity for persistent tuning, or nil if the processor or compiler is unknown."
  []
  (when-let [processor (target/processor)]
    (let [command (compiler)]
      (when-let [v (version command)]
        (assoc processor :compiler command :version v :flags flags)))))

(defn- build
  "The path of the library of a C text in the directory `dir`, or a decline."
  [^Path dir ^String source]
  (let [file (.resolve dir "program.c") library (.resolve dir "program.so")
        _ (Files/writeString file source (make-array java.nio.file.OpenOption 0))
        command (-> [(compiler)] (into flags) (conj (str file) "-o" (str library) "-lm"))
        process (try (.start (.redirectErrorStream (ProcessBuilder. ^java.util.List command) true))
                     (catch java.io.IOException e {:declined :compiler :command (compiler) :message (ex-message e)}))]
    (if (map? process)
      process
      (let [output (slurp (.getInputStream ^Process process))]
        (when-not (zero? (.waitFor ^Process process))
          (throw (ex-info "The C compiler refused the program" {:reason :compiler :command command :output output :source source})))
        library))))

(def ^:private layouts {:float ValueLayout/JAVA_FLOAT :double ValueLayout/JAVA_DOUBLE :long ValueLayout/JAVA_LONG})

(defn- entry
  "The function `run` of a module, on an array of its arguments."
  [{:keys [source arrays numbers]} values]
  (let [dir (Files/createTempDirectory "raster" (make-array FileAttribute 0))]
    (try
      (let [library (build dir source)]
        (if (map? library)
          library
          (let [address ValueLayout/ADDRESS long ValueLayout/JAVA_LONG
                arguments (-> (vec (repeat (count arrays) address)) (into (map (comp layouts :dtype values)) numbers)
                              (into [address address long long long]))
                ;; The library is there as long as the function is.
                handle (.downcallHandle (Linker/nativeLinker)
                                        (.orElseThrow (.find (SymbolLookup/libraryLookup ^Path library (Arena/ofAuto)) "run"))
                                        (FunctionDescriptor/of long (into-array MemoryLayout arguments))
                                        (into-array Linker$Option [(Linker$Option/critical true)]))]
            (MethodHandleProxies/asInterfaceInstance
             Function (-> ^MethodHandle handle
                          (.asSpreader (Class/forName "[Ljava.lang.Object;") (int (count arguments)))
                          (.asType (MethodType/methodType Object Object)))))))
      (finally
        ;; What is loaded stays loaded.
        (doseq [name ["program.c" "program.so"]] (Files/deleteIfExists (.resolve dir ^String name)))
        (Files/delete dir)))))

(defn- refuse! [message data] (throw (ex-info message data)))

(defn- new-array [dtype n]
  (let [n (int n)] (case dtype :float (float-array n) :double (double-array n) :long (long-array n))))

(defn- on-heap ^MemorySegment [xs]
  (condp instance? xs
    float/1 (MemorySegment/ofArray ^float/1 xs)
    double/1 (MemorySegment/ofArray ^double/1 xs)
    (MemorySegment/ofArray ^long/1 xs)))

(defn- array-of? [dtype x]
  (case dtype :float (instance? float/1 x) :double (instance? double/1 x) :long (instance? long/1 x)))

(defn- argument [id {:keys [dtype shape]} x]
  (let [fits? (cond (seq shape) (array-of? dtype x) (= :long dtype) (int? x) :else (number? x))]
    (when-not fits? (refuse! "Not an argument of the program" {:reason :argument :input id :class (class x)}))
    (if (seq shape) x (ir/literal dtype x))))

(defn- sizes-of
  "The sizes of a program from the lengths of its arrays and those that are `given`. Every length is checked."
  [facts where arrays lengths given]
  (doseq [[d n] given]
    (when-not (< -1 n ir/most-elements) (refuse! "Not a size" {:reason :size :size d :given n})))
  (let [wide? #(next (:shape (facts %)))
        check! (fn [size expected n inputs]
                 (when-not (= expected n)
                   (refuse! "Array length differs from the program size" {:reason :size :size size :lengths [expected n] :inputs inputs})))
        [sizes] (reduce (fn [[sizes from] [id n]]
                          (let [[d] (:shape (facts id))]
                            (check! d (if (symbol? d) (get sizes d n) d) n (filterv some? [(from d) id]))
                            [(cond-> sizes (symbol? d) (assoc d n)) (cond-> from (symbol? d) (update d #(or % id)))]))
                        [given {}] (remove (comp wide? first) (map vector arrays lengths)))
        elements (fn [shape] (ir/elements (map #(get sizes % %) shape)))]
    (doseq [shape (distinct (map :shape (vals facts)))]
      (when-not (< (elements shape) ir/most-elements) (refuse! "More elements than an array may have" {:reason :size :size shape})))
    (doseq [[id n] (map vector arrays lengths) :when (wide? id) :let [{:keys [shape]} (facts id)]]
      (check! shape (elements shape) n [id]))
    (when-let [relation (ir/broken-relation where sizes)]
      (refuse! "The sizes are not as the program needs them" {:reason :size :size relation}))
    sizes))

(defrecord ^:private Frame [^long/1 lengths ^long/1 given ^objects new ^long workspace table offsets ^objects calls])

(defn- frame
  "What a call needs to know of the lengths of its arrays and the given sizes: the lengths of the
  arrays that it makes, the bytes of the workspace, the table that `run` reads,
  the places of the outputs that are numbers, and the calls of `run`, each [only from to]."
  [{:keys [kernels inside] :as module} {:keys [program] :as schedule} {:keys [width] :as cut} sizes lengths given]
  (let [[_ {facts :values} _ outputs] program
        {:keys [offsets workspace] own :outputs} (workspace/plan schedule module sizes cut)
        size #(get sizes % %)
        numbers (mapv (fn [{:keys [extent] :as k}] (:numbers (kernel/sizes k (schedule/units size extent) cut))) kernels)
        ;; The points that one unit of a kernel takes, and all.
        inner (fn [{:keys [points]}] (transduce (map #(ir/elements (map size %))) + points))
        work (reduce + (map (fn [k {:keys [n]}] (* n (inner k))) kernels numbers))
        parts (fn [only {:keys [kind] :as k} {:keys [n chunk blocks]}]
                (let [[units step] (case kind
                                     (:map :sequential :nest) [n (max 1 (quot step-elements (max 1 (inner k))))]
                                     :combine [blocks (max 1 blocks)]
                                     [blocks (max 1 (quot step-elements (* width chunk)))])]
                  ;; A loop without elements still gives its initial values.
                  (for [from (range 0 (max 1 units) step)] [only from (min units (+ from step))])))]
    (->Frame (long-array lengths) (long-array given)
             (object-array (map #(ir/elements (map size (:shape (facts %)))) own))
             workspace
             (on-heap (long-array (concat (map #(get offsets % 0) inside) (mapcat (juxt :n :chunk :blocks) numbers) (map size (ir/sizes program)))))
             (mapv offsets outputs)
             (object-array (map #(mapv long %)
                                (if (<= work step-elements)
                                  [[-1 0 0]]
                                  (mapcat parts (range) kernels numbers)))))))

(defn- function
  "The Clojure function of a compiled module. `run` takes the arrays, the
  numbers, the workspace, the table and what to compute, so a call is an array of these."
  [{:keys [program] :as schedule} {:keys [arrays numbers checked] :as module} ^Function run cut]
  (let [[_ {:keys [inputs destinations where] facts :values} _ outputs] program
        place (zipmap (concat arrays numbers) (range))
        asked (ir/given-sizes program) asked# (count asked) inputs# (count inputs)
        arity (+ inputs# asked#)
        places (int-array (map place inputs))
        checks (object-array (map (fn [id] #(argument id (facts id) %)) inputs))
        given (filterv #(seq (:shape (facts %))) inputs)
        given# (count given) arrays# (count arrays) all# (count place)
        makers (object-array (map (fn [x] #(new-array (:dtype (facts x)) %)) (subvec arrays given#)))
        guarded (vec (for [d (distinct (vals destinations)) x given :when (not= x d)] [(place d) (place x) d x]))
        results (mapv (fn [x] (or (place (get destinations x x)) (:dtype (facts x)))) outputs)
        frames (atom {})
        latest (volatile! nil)
        same? (fn [^Frame f ^objects values ^long/1 numbers]
                (let [^long/1 lengths (.-lengths f)]
                  (and (loop [i 0] (cond (= i given#) true
                                         (= (aget lengths i) (java.lang.reflect.Array/getLength (aget values i))) (recur (inc i))
                                         :else false))
                       (java.util.Arrays/equals ^long/1 (.-given f) numbers))))
        frame-of (fn [^objects values ^long/1 numbers]
                   (let [f @latest]
                     (if (and f (same? f values numbers))
                       f
                       (let [lengths (mapv #(java.lang.reflect.Array/getLength %) (take given# values))
                             sizes (sizes-of facts where given lengths (zipmap asked numbers))]
                         (vreset! latest (or (@frames sizes)
                                             (get (swap! frames assoc sizes (frame module schedule cut sizes lengths numbers)) sizes)))))))
        ;; Workspaces that no call uses: one for each call that ran beside others.
        rooms (ConcurrentLinkedDeque.)
        room (fn [^long bytes]
               (let [^MemorySegment r (.pollFirst rooms)]
                 (if (and r (<= bytes (.byteSize r))) r (.allocate (Arena/ofAuto) (max 64 bytes) 64))))]
    (fn [& args]
      (let [xs (object-array args)
            _ (when-not (= arity (alength xs))
                (refuse! "Wrong number of arguments" {:reason :arity :inputs (into inputs asked) :arguments (alength xs)}))
            values (object-array all#)
            _ (dotimes [i inputs#] (aset values (aget places i) ((aget checks i) (aget xs i))))
            numbers (long-array asked#)
            _ (dotimes [i asked#]
                (let [x (aget xs (+ i inputs#))]
                  (when-not (int? x) (refuse! "Not a size" {:reason :argument :input (nth asked i) :class (class x)}))
                  (aset numbers i (long x))))
            ^Frame f (frame-of values numbers)
            _ (doseq [[d x destination input] guarded :when (identical? (aget values d) (aget values x))]
                (refuse! "A destination is the same array as another input" {:reason :alias :destination destination :input input}))
            _ (dotimes [i (alength makers)]
                (aset values (+ given# i) ((aget makers i) (aget ^objects (.-new f) i))))
            ^MemorySegment w (room (.-workspace f))]
        (try
          (let [^objects calls (.-calls f)]
            (dotimes [i (alength calls)]
              (let [call (object-array (+ all# 5)) [only from to] (aget calls i)]
                (System/arraycopy values 0 call 0 all#)
                (dotimes [j arrays#] (aset call j (on-heap (aget values j))))
                (aset call all# w)
                (aset call (+ all# 1) (.-table f))
                (aset call (+ all# 2) only)
                (aset call (+ all# 3) from)
                (aset call (+ all# 4) to)
                (let [wrong (long (.apply run call))]
                  (when-not (zero? wrong) (refuse! "An index is out of range" {:reason :index :value (nth checked (dec wrong))})))))
            (let [offsets (.-offsets f)
                  result (fn [i]
                           (let [r (nth results i)]
                             (if (keyword? r)
                               (let [at (long (nth offsets i))]
                                 (case r
                                   :float (.get w ValueLayout/JAVA_FLOAT at)
                                   :double (.get w ValueLayout/JAVA_DOUBLE at)
                                   :long (.get w ValueLayout/JAVA_LONG at)))
                               (aget values (int r)))))]
              (if (= 1 (count results)) (result 0) (mapv result (range (count results))))))
          (finally (.addFirst rooms w)))))))

(defn sizes
  "{size n} of a call with these arguments."
  [program args]
  (let [[_ {:keys [inputs where] facts :values}] program given (filterv #(seq (:shape (facts %))) inputs)]
    (sizes-of facts where given (mapv #(java.lang.reflect.Array/getLength (nth args (.indexOf ^java.util.List inputs %))) given)
              (zipmap (ir/given-sizes program) (drop (count inputs) args)))))

(defn lower
  "What `compile-program` gives to the C compiler, {:schedule :module :cut}, or the decline of a pass."
  [program {:keys [permissions cut target choice loops] :or {permissions schedule/default-permissions cut schedule/default-cut target (target/host)}}]
  (let [{:keys [width] :as cut} (schedule/check-cut cut)
        schedule (or (ir/declined-extent (ir/validate! program))
                     (schedule/schedule (fusion/fuse (simplify/simplify program)) permissions {:target target :choice choice :loops loops}))
        module (if (:declined schedule) schedule (c/module schedule width))]
    (if (:declined module) module {:schedule schedule :module module :cut cut})))

(defn compile-program
  "The function of a valid ordered program, compiled for every size, or the
  decline of a pass as data, or `:compiler` when the machine has no C compiler
  (`cc`, or the one that RASTER_CC names). `permissions` is that of
  `schedule/schedule`, and `cut` is that of `schedule/blocks`, on which
  the numbers depend when a fold was grouped by permission. `target` has the facts by which loops are put in tiles, by default those of this
  machine, whose instructions the C compiler uses. `choice` and `loops` are those of `schedule/schedule`, with which a caller can change these loops or write others. The numbers
  depend on none of the three. The metadata has the
  :schedule with its :decisions, the :functions that are called
  (`kernel/with-functions`), and the :source."
  [program options]
  (let [{:keys [schedule module cut] :as lowered} (lower program options)
        slots (+ (* 3 (+ 2 (count (:arrays module)))) (* 2 (+ 3 (count (:numbers module)))))
        run (cond (:declined lowered) lowered
                  (< argument-slots slots) {:declined :arguments :arrays (count (:arrays module)) :numbers (count (:numbers module))}
                  :else (entry module (:values schedule)))]
    (if (:declined run)
      run
      (with-meta (function schedule module run cut) {:schedule schedule :functions (:functions module) :source (:source module)}))))
