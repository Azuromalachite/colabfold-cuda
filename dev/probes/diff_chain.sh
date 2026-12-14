#!/usr/bin/env bash
# One short AF3 diffusion chain, with the production launch and wait sites.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
{
  sed -n '/^__device__ .* float sigm(/p; /^__device__ .* float sigmH(/,/^}/p' af3/src/common.cuh
  grep '^#define ADA_EPS ' af3/src/atom.cuh
  python3 - <<'PY'
from pathlib import Path
src = Path("af3/src/diffusion.cuh").read_text()
i = src.index("\ngatedAddAdaLnSamplesK(")
print(src[src.rindex("template <", 0, i):src.index("\n}", i) + 2])
PY
} >"$d/norm.cuh"
nvcc -arch=sm_90a -O2 -std=c++17 --use_fast_math -I"$d" -Iaf3/src dev/probes/diff_chain.cu -o "$d/probe" -lcuda -lcublas
if (( !$# )); then set -- 7; fi
if [[ ${CHAIN_WAVE:-0} == 1 ]]; then
  for mask in "$@"; do
    for mode in 0 3 1 2 3 0; do
      AF3_DIFF_PDL="$mask" "$d/probe" "$mode" "$d/result"
      if [[ -f $d/ref ]]; then cmp "$d/ref" "$d/result"; else mv "$d/result" "$d/ref"; fi
    done
  done
  exit 0
fi
for bits in 8 16; do
  compare() {
    CHAIN_CT="$1" AF3_DIFF_PDL="$2" "$d/probe" "$bits" "$d/result"
    if [[ -f $d/ref ]]; then cmp "$d/ref" "$d/result"; else mv "$d/result" "$d/ref"; fi
  }
  if [[ ${CHAIN_COMPARE:-0} == 1 ]]; then
    for mask in "$@"; do
      for layout in 0 1 1 0; do compare "$layout" "$mask"; done
    done
  else
    for mask in 0 "$@" 0; do compare 0 "$mask"; done
  fi
  rm "$d/ref"
done
