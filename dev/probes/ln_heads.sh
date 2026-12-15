#!/usr/bin/env bash
# Test the BF16 single-track fallback, including sizes that normally take lnh90.
# Use HEAD while editing, or LN_HEADS_REF=<old revision> after committing.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
ref=$(git rev-parse --verify --end-of-options "${LN_HEADS_REF:-HEAD}^{commit}")
git show "$ref:af3/src/fusedtriangle.cuh" >"$d/control"
cat >"$d/test.cu" <<'CU'
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <type_traits>
#include <vector>
#define CK(call) do { auto err = (call); if (err != cudaSuccess) { \
  fprintf(stderr,"%s: %s\n", #call, cudaGetErrorString(err)); exit(1); } } while (0)
CU
# Only compile the device helpers and the two kernels.
awk '
  /^constexpr float LOG2E/ { print }
  /^\/\/ Turing \(sm_75/ { helpers=1 }
  helpers { print }
  /^__device__ .*void ldsm4t\(/ { last=1 }
  last && /^}/ { exit }
' af3/src/flash.cuh >>"$d/test.cu"
sed -n '/^template .*float2 ld2f(/,/^}/p' af3/src/common.cuh >>"$d/test.cu"
git show "$ref:af3/src/af3.cu" >"$d/driver"
for arm in control candidate; do
  src=af3/src/fusedtriangle.cuh
  driver=af3/src/af3.cu
  if [[ $arm == control ]]; then src=$d/control; driver=$d/driver; fi
  # The AF3 driver overrides the generic header threshold on Hopper.
  # Reset macros so each revision selects its own reduction tree.
  printf '#undef LN_VEC_MIN_K\n#undef LN_VEC16\n#undef LN_ROWS_IN_FLIGHT\n' >>"$d/test.cu"
  sed -n '/^#define LN_/p' "$driver" >>"$d/test.cu"
  echo "namespace $arm {" >>"$d/test.cu"
  sed -n '/^#ifndef LN_VEC16/,/^}/p; /^\/\/ the single track.s pair logits, the pair read once/,/^}/p' "$src" >>"$d/test.cu"
  echo '}' >>"$d/test.cu"
done
cat dev/probes/ln_heads.cu >>"$d/test.cu"
nvcc -arch=sm_90a -O1 --default-stream per-thread --use_fast_math -std=c++17 -diag-suppress=550 "$d/test.cu" -o "$d/probe"
if [[ -n ${LN_HEADS_BINARY:-} ]]; then
  name="8lnHeadsKILi128ELi16ELi8E13__nv_bfloat16"
  python3 dev/probes/compare_kernel.py "$LN_HEADS_BINARY" "$d/probe" "^_Z$name" "^_ZN7control$name"
fi
if (( !$# )); then set -- 261 522 783; fi
for n; do "$d/probe" "$n"; done
