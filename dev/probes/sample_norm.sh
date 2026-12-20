#!/usr/bin/env bash
# Compile just the 768-channel, single-output diffusion residual and adaptive LayerNorm.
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
def kernel(name):
    pos = src.index("\n" + name + "(")
    return src[src.rindex("template <", 0, pos):src.index("\n}", pos) + 2]
# Strip the unused generic fallback so this test doesn't pull in load4/store4.
vec = kernel("gatedAddAdaLnVecK").split("  __shared__ float2 red[NW")[0] + "}"
print(vec)
old = "unsigned r = blockIdx.x, pr = r < (unsigned)period ? r : r % (unsigned)period;"
assert vec.count(old) == 1
print(vec.replace("gatedAddAdaLnVecK", "groupOnly").replace(old,
      "unsigned r = blockIdx.x * period + blockIdx.y, pr = blockIdx.y;"))
print(kernel("gatedAddAdaLnSamplesK"))
start = src.index("template <bool Retain>\nstruct CompactTokenState {")
print(src[start:src.index("\n};", start) + 3])
print("using TokenResidual = CompactTokenState<false>;")
start = src.index("struct FixedVGOutput {")
print(src[start:src.index("\n};", start) + 3])
start = src.index("struct VGOutput {")
print(src[start:src.index("\n};", start) + 3])
print(kernel("compactNorm8K"))
start = src.index("__global__ void __launch_bounds__(96) compactNorm3K(")
print(src[start:src.index("\n}", start) + 2])
PY
} >"$d/norm.cuh"
nvcc -arch=sm_90a -O1 -std=c++17 --use_fast_math -I"$d" dev/probes/sample_norm.cu -o "$d/probe"
if [[ ${1:-} == --three ]]; then
  shift
  export PROBE_THREE=1
  if (( !$# )); then set -- 576 600 640 641 800 1000 1200 1400; fi
elif [[ ${1:-} == --mixed ]]; then
  shift
  export PROBE_MIXED=1
  if (( !$# )); then set -- 400 600 800 1000 1200 1400; fi
elif [[ ${1:-} == --compact ]]; then
  shift
  export PROBE_COMPACT=1
  if (( !$# )); then set -- 384 400 417 522 600 640; fi
elif (( !$# )); then set -- 195 261 390 522 783 1044; fi
for n in "$@"; do "$d/probe" "$n"; done
