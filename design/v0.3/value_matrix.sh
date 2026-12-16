#!/usr/bin/env bash
# Run from the Raster root. The experimental VM annotation is confined to
# one single-threaded probe in an isolated JVM. Never use it for user code.
set -euo pipefail
stock=${STOCK_JDK:-$HOME/opt/jdk-25}
preview=${VALHALLA_JDK:-$HOME/Development/valhalla/build/linux-x86_64-server-release/images/jdk}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
file=raster/compiler/backend/jvm/valhalla.clj
mkdir -p "$tmp/$(dirname "$file")"
cd modules/raster-core
sed '/;; Interfaces: user-specified/i\                      (.accept ^java.util.function.Consumer cb (java.lang.classfile.attribute.RuntimeVisibleAnnotationsAttribute/of [(java.lang.classfile.Annotation/of (ClassDesc/of "jdk.internal.vm.annotation.LooselyConsistentValue") [])]))' "src/$file" >"$tmp/$file"
cp_base=$(JAVA_HOME="$stock" PATH="$stock/bin:$PATH" clojure -Srepro -Spath)
probe=../../design/v0.3/value_probe.clj
flags=(--enable-preview --add-exports=java.base/jdk.internal.value=ALL-UNNAMED -Dprobe.layout=true)
for mode in "${@:-all}"; do
  if [[ "$mode" == all ]]; then
    modes=(stock fallback preview restricted loose)
  else
    modes=("$mode")
  fi
  for variant in "${modes[@]}"; do
    echo "variant $variant"
    jdk=$preview
    cp=$cp_base
    opts=()
    case $variant in
      stock) jdk=$stock ;;
      fallback) ;;
      preview) opts=("${flags[@]}") ;;
      restricted|loose)
        opts=("${flags[@]}" -Dprobe.restricted=true)
        if [[ $variant == loose ]]; then cp="$tmp:$cp_base"; fi ;;
      *) exit 2 ;;
    esac
    "$jdk/bin/java" "${opts[@]}" -cp "$cp" clojure.main "$probe"
  done
done
