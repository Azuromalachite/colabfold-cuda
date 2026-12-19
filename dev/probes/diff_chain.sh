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
i = src.index("struct RetainedTokenState {")
print(src[i:src.index("\n};", i) + 3])
PY
} >"$d/norm.cuh"
sed -n '/^inline void fp8GemmTN(/,/^}/p' af3/src/tricontract.cuh >"$d/lt.cuh"
build_probe() {
  nvcc -arch=sm_90a -O2 -std=c++17 --use_fast_math -I"$2" -I"$d" -Iaf3/src \
    "${@:3}" dev/probes/diff_chain.cu -o "$d/$1" -lcuda -lcublas -lcublasLt
}
if [[ ${1:-} == short-ffn ]]; then
  build_probe probe af3/src -DCHECK_SHORT_FFN
  if [[ -n ${CHAIN_LOCK:-} ]]; then exec 8>"$CHAIN_LOCK"; flock 8; fi
  "$d/probe" short-ffn
  exit 0
fi
if [[ ${1:-} == residual-l2 ]]; then
  shift
  build_probe probe af3/src -DCHECK_RESIDUAL_L2
  if (( !$# )); then set -- 400 600 1000 1400; fi
  export CHAIN_WAVE=0 CHAIN_UP_ONLY=0 CHAIN_CT=0 AF3_DIFF_PDL=15
  for n in "$@"; do
    for bits in 8 16; do
      if [[ -n ${CHAIN_LOCK:-} ]]; then exec 8>"$CHAIN_LOCK"; flock 8; fi
      for arm in 0 1 1 0; do
        printf 'retain=%s ' "$arm"
        CHAIN_N="$n" CHAIN_RETAIN="$arm" "$d/probe" "$bits" "$d/result"
        if [[ -f $d/ref ]]; then cmp "$d/ref" "$d/result"; else mv "$d/result" "$d/ref"; fi
      done
      rm "$d/ref" "$d/result"
      if [[ -n ${CHAIN_LOCK:-} ]]; then exec 8>&-; fi
    done
  done
  exit 0
fi
if [[ ${1:-} == stream-up ]]; then
  shift
  build_probe probe af3/src -DCHECK_STREAM_UP
  if (( !$# )); then set -- 1008 1984 2000 2016 5008 6000 7008; fi
  for rows in "$@"; do
    if [[ -n ${CHAIN_LOCK:-} ]]; then
      flock "$CHAIN_LOCK" "$d/probe" stream-up "$rows"
    else
      "$d/probe" stream-up "$rows"
    fi
  done
  exit 0
fi
if [[ ${1:-} == wide-qkv || ${1:-} == wide-qkv-128 ]]; then
  mode=$1
  shift
  if [[ $mode == wide-qkv-128 ]]; then
    build_probe probe "${CHAIN_VARIANT:-af3/src}" -DCHECK_WIDE_QKV -DCHECK_WIDE_TWO
    if (( !$# )); then set -- 4048 4864 5392 6000 6016 6032 10240 10880; fi
  else
    build_probe probe "${CHAIN_VARIANT:-af3/src}" -DCHECK_WIDE_QKV
    if (( !$# )); then set -- 4896 5008 5376 5392 6784 7008 7168 10240 20480; fi
  fi
  for rows in "$@"; do
    if [[ -n ${CHAIN_LOCK:-} ]]; then
      flock "$CHAIN_LOCK" "$d/probe" wide-qkv "$rows"
    else
      "$d/probe" wide-qkv "$rows"
    fi
  done
  exit 0
fi
if [[ ${1:-} == check-up ]]; then
  build_probe probe "${CHAIN_VARIANT:-af3/src}"
  "$d/probe" check-up
  exit 0
fi
if [[ ${1:-} == persistent ]]; then
  build_probe probe "${CHAIN_VARIANT:-af3/src}"
  export CHAIN_CT=0 CHAIN_UP_ONLY=1 CHAIN_WAVE=0
  for n in 522 783 1305; do
    for layout in 0 1 1 0; do
      CHAIN_N="$n" CHAIN_PERSISTENT="$layout" "$d/probe" 16 "$d/result"
      # Each precision has its own arithmetic. The persistent arm also
      # checks all 24 outputs against a separate warp-level reference.
      ref="$d/ref-$layout"
      if [[ -f $ref ]]; then cmp "$ref" "$d/result"; else mv "$d/result" "$ref"; fi
    done
    rm "$d/ref-0" "$d/ref-1"
  done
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
if [[ ${1:-} == batch || -n ${CHAIN_VARIANT:-} ]]; then
  variants=()
  if [[ ${1:-} == batch ]]; then
    shift
    (( $# )) || { echo "usage: diff_chain.sh batch DIR [DIR ...]" >&2; exit 2; }
    variants=("$@")
    set -- "${AF3_DIFF_PDL:-15}"
  else
    variants=("$CHAIN_VARIANT")
  fi
  for path in "${variants[@]}"; do
    [[ -f $path/upswiglu90.cuh || -f $path/denoisegemm90.cuh || -f $path/norm.cuh ]] ||
      { echo "$path needs upswiglu90.cuh, denoisegemm90.cuh or norm.cuh" >&2; exit 2; }
  done
  # Only completed indices go down the pipe. Keep nvcc output on stderr.
  build_variants() {
    local i pid status=0
    local -a pids=()
    for i in "${!variants[@]}"; do
      (build_probe "B$i" "${variants[i]}" >&2 && echo "$i") &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || status=$?; done
    return "$status"
  }
  export CHAIN_CT=${CHAIN_CT:-1}
  cases=(8 16)
  if [[ ${CHAIN_WAVE:-0} =~ ^(1|8)$ ]]; then cases=(3); fi
  if (( !$# )); then set -- 15; fi
  # Compile the shared control concurrently. Run each ready arm in ABBA
  # order while slower builds finish. pipefail propagates compiler failures.
  build_variants | (
    build_probe A af3/src </dev/null
    while read -r i; do
      if [[ -n ${CHAIN_LOCK:-} ]]; then exec 8>"$CHAIN_LOCK"; flock 8; fi
      printf 'B = %s\n' "${variants[i]}"
      for bits in "${cases[@]}"; do
        for mask in "$@"; do
          for arm in A "B$i" "B$i" A; do
            printf '%s ' "${arm:0:1}"
            AF3_DIFF_PDL="$mask" "$d/$arm" "$bits" "$d/result" </dev/null
            if [[ -f $d/ref ]]; then cmp "$d/ref" "$d/result"; else mv "$d/result" "$d/ref"; fi
          done
          rm "$d/ref"
        done
      done
      if [[ -n ${CHAIN_LOCK:-} ]]; then exec 8>&-; fi
    done
  )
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
