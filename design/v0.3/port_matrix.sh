#!/usr/bin/env bash
# Run at the repository root. Set JULIA to a local executable if needed.
set -euo pipefail
dir=design/v0.3
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
"${JULIA:-julia}" --startup-file=no "$dir/port_oracle.jl" > "$tmp/port.edn"
"${JULIA:-julia}" --startup-file=no "$dir/division_oracle.jl" > "$tmp/division.edn"
cp=$(clojure -Srepro -Spath)
java --add-modules=jdk.incubator.vector --enable-native-access=ALL-UNNAMED \
  -Xss8m -Xmx3g -cp "$cp" clojure.main "$dir/port_probe.clj" "$tmp/port.edn"
(cd modules/raster-core && clojure -Srepro -M "../../$dir/division_probe.clj" "$tmp/division.edn")
