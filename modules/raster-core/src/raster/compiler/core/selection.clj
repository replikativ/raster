(ns raster.compiler.core.selection
  "What a generic function remembers for one call shape.

  The class is alone in this namespace because dispatchers keep instances of
  it: reloading `dispatch` must not define it again.")

(deftype Selection [methods subtypes c0 c1 c2 target])
