#!/usr/bin/env bash
# Run with bash dev/probes/toutgin90.sh [length ...] on Hopper.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT

# Keep production TMA descriptors, shared helpers and output contracts.
# Omit the full attention and transition kernel families.
{
  sed -n '/^inline int trianglePlaneSize(/,/^}/p' af3/src/pairtrack.cuh
  echo 'namespace tc5a { inline auto encoder(){return cuTensorMapEncodeTiled;}'
  sed -n '/^inline CUtensorMap map3(/,/^}/p' af3/src/flash_tc5.cuh
  echo '} namespace fl90 {'
  sed -n '/^struct GateOut {/,/^inline LF_TLS GateOut/p' af3/src/flash90.cuh
  echo '}'
  sed '/^\/\/ W8: the up-projections/,$d' af3/src/trans90.cuh
  echo '}'
} >"$d/helpers.cuh"
nvcc -arch=sm_90a -O3 -std=c++17 --use_fast_math -I"$d" -Iaf3/src \
  dev/probes/toutgin90.cu -lcuda -o "$d/probe"
if (( $# == 0 )); then set -- 261 390 522 600; fi
for n in "$@"; do
  for bits in 8 16; do "$d/probe" "$n" "$bits"; done
done
