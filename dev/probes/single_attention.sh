#!/usr/bin/env bash
# Build the production D=24 attention alone and compare the key layouts.
set -eu
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
sed -n '/^__device__ __forceinline__ float sigmH(/,/^}/p' af3/src/common.cuh >"$work/attention.cuh"
sed -n '/^__device__ __forceinline__ void stMma(/,/^\/\/ OpenDDE.s refiner/p' af3/src/trunk.cuh | sed '$d' >>"$work/attention.cuh"
grep -q 'singleAttnFusedK' "$work/attention.cuh"
nvcc -arch=sm_90a -O1 -std=c++17 --use_fast_math -I"$work" dev/probes/single_attention.cu -o "$work/check"
if [[ -n ${CHAIN_LOCK:-} ]]; then
  flock "$CHAIN_LOCK" "$work/check" "$@"
else
  "$work/check" "$@"
fi
