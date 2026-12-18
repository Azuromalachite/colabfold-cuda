#!/usr/bin/env bash
# Compare the original projection and the persistent Hopper path with synthetic data.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
{
  echo 'namespace tc5a { inline auto encoder(){return cuTensorMapEncodeTiled;}'
  sed -n '/^inline CUtensorMap map3(/,/^}/p' af3/src/flash_tc5.cuh
  echo '} namespace fl90 {'
  sed -n '/^struct GateOut {/,/^inline LF_TLS GateOut/p' af3/src/flash90.cuh
  echo '}'
} >"$d/helpers.cuh"
sed '/^int main(/,$d' dev/probes/toutgin90.cu >"$d/setup.cuh"
{
  sed -n '/^__global__ void opmPermuteHK(/,/^}/p' af3/src/elementwise.cuh
  sed -n '/^__global__ void scaleK(/,/^}/p' af3/src/trunk.cuh
  echo 'template<class PT>'
  sed -n '/^__global__ void opmAddK(/,/^}/p' af3/src/elementwise.cuh
} >"$d/control.cuh"
if [[ ${1:-} == --fused16 ]]; then
  shift
  sed -n -E '/void (mma16816|cpAsync16|cpCommit|cpWait|ldsm4|ldsm4t)\(/,/^}/p' af3/src/flash.cuh >"$d/mma.cuh"
  nvcc -DCHECK_COLUMN -arch=sm_90a -O3 --use_fast_math -std=c++17 -I"$d" -Iaf3/src \
    dev/probes/opm16.cu -lcuda -lcublas -o "$d/probe"
  if (( !$# )); then set -- 600 601 607 608 783 1000 1305; fi
  for n in "$@"; do
    if [[ -n ${OPM_LOCK:-} ]]; then
      flock "$OPM_LOCK" "$d/probe" "$n"
    else
      "$d/probe" "$n"
    fi
  done
  exit
fi
flags=()
if [[ ${1:-} == --wide ]]; then
  shift
  flags=(-DCHECK_WIDE)
elif [[ ${1:-} == --chunks ]]; then
  shift
  flags=(-DCHECK_CHUNKS)
  sed -n '/^inline void fp8GemmTN(/,/^}/p' af3/src/tricontract.cuh >"$d/fp8.cuh"
  sed -e 's/namespace opmOut90/namespace rev90/g;s/opmOut90::/rev90::/g' \
      -e 's/first + it \* stride/p.pairs - 1 - (first + it * stride)/g' af3/src/opmout90.cuh >"$d/reverse.cuh"
  test "$(grep -c 'p.pairs - 1 -' "$d/reverse.cuh")" -eq 3
  if (( !$# )); then set -- 261 390 522 600 783; fi
fi
nvcc -DCHECK_COLUMN "${flags[@]}" -arch=sm_90a -O3 --use_fast_math -std=c++17 -I"$d" -Iaf3/src \
  dev/probes/opmout90.cu -lcuda -lcublas -lcublasLt -o "$d/probe"
if (( !$# )); then set -- 64 65 261 390 522 600 783 1400; fi
for n in "$@"; do
  if [[ ${flags[0]:-} == -DCHECK_CHUNKS ]]; then
    for b in 8 16; do "$d/probe" "$n" "$b"; done
  else
    "$d/probe" "$n"
  fi
done
