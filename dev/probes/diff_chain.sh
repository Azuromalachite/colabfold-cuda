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
sed -n '/^inline void fp8GemmTN(/,/^}/p' af3/src/tricontract.cuh >"$d/lt.cuh"
build_probe() {
  nvcc -arch=sm_90a -O2 -std=c++17 --use_fast_math -I"$2" -I"$d" -Iaf3/src \
    dev/probes/diff_chain.cu -o "$d/$1" -lcuda -lcublas -lcublasLt
}
if [[ ${1:-} == check-up ]]; then
  build_probe probe "${CHAIN_VARIANT:-af3/src}"
  "$d/probe" check-up
  exit 0
fi
if [[ ${1:-} == quad ]]; then
  build_probe probe "${CHAIN_VARIANT:-af3/src}"
  export CHAIN_CT=0 CHAIN_UP_ONLY=1
  for n in 522 783 1305; do
    for quad in 0 1 1 0; do
      CHAIN_N="$n" CHAIN_QUAD="$quad" "$d/probe" 8 "$d/result"
      if [[ -f $d/ref ]]; then cmp "$d/ref" "$d/result"; else mv "$d/result" "$d/ref"; fi
    done
    rm "$d/ref"
  done
  exit 0
fi
if [[ -n ${CHAIN_VARIANT:-} ]]; then
  # Compare one scratch implementation to the checkout with identical launches.
  [[ -f $CHAIN_VARIANT/upswiglu90.cuh || -f $CHAIN_VARIANT/denoisegemm90.cuh || -f $CHAIN_VARIANT/norm.cuh ]] ||
    { echo "CHAIN_VARIANT needs upswiglu90.cuh, denoisegemm90.cuh or norm.cuh" >&2; exit 2; }
  build_probe A af3/src &
  pid=$!
  status=0
  build_probe B "$CHAIN_VARIANT" || status=$?
  wait "$pid" || status=$?
  if (( status )); then exit "$status"; fi
  export CHAIN_CT=${CHAIN_CT:-1}
  cases=(8 16)
  if [[ ${CHAIN_WAVE:-0} =~ ^(1|8)$ ]]; then cases=(3); fi
  if (( !$# )); then set -- 15; fi
  for bits in "${cases[@]}"; do
    for mask in "$@"; do
      for arm in A B B A; do
        printf '%s ' "$arm"
        AF3_DIFF_PDL="$mask" "$d/$arm" "$bits" "$d/result"
        if [[ -f $d/ref ]]; then cmp "$d/ref" "$d/result"; else mv "$d/result" "$d/ref"; fi
      done
      rm "$d/ref"
    done
  done
  exit 0
fi
build_probe probe af3/src
if (( !$# )); then set -- 7; fi
if [[ ${CHAIN_WAVE:-0} =~ ^(1|8)$ ]]; then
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
