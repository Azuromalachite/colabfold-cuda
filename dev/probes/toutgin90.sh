#!/usr/bin/env bash
# Run with bash dev/probes/toutgin90.sh [--column|--bridge|--input] [length ...] on Hopper.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT

# Keep production TMA descriptors, shared helpers and output contracts.
# Column mode compares newly fused grids against the standalone transition.
# Use tri90.py transition-gated for grids that already used the quad reduction.
flags=()
bits=(8 16)
if [[ ${1:-} == --input ]]; then
  shift
  flags=(-DCHECK_INPUT)
  # Compile a second copy with its own weight cache so the two
  # layouts can alternate without changing the model or the driver.
  if [[ -n ${TIN_REF:-} ]]; then
    git show "$TIN_REF:af3/src/tin90.cuh" | sed 's/tin90/tinbase/g' >"$d/control.cuh"
  else
    sed -e 's/tin90/tinbase/g' -e '/^inline bool threeGroups()/,/^}/s/return on;/return false;/' \
      af3/src/tin90.cuh >"$d/control.cuh"
    grep -q 'inline bool threeGroups()' "$d/control.cuh"
  fi
elif [[ ${1:-} == --bridge ]]; then
  shift
  flags=(-DCHECK_BRIDGE)
  # Compare two fused kernels in the same process, sharing current helpers.
  if [[ -n ${GG_REF:-} ]]; then
    ref=$(git rev-parse --verify --end-of-options "$GG_REF^{commit}")
    git show "$ref:af3/src/goutggin90.cuh" >"$d/bridge_ref.cuh"
    flags+=(-DBRIDGE_REF)
  fi
elif [[ ${1:-} == --column ]]; then
  shift
  flags=(-DCHECK_COLUMN)
  bits=(16)
  if (( $# == 0 )); then set -- 202 261 280 394 458 522 645; fi
fi
{
  sed -n '/^inline int trianglePlaneSize(/,/^}/p' af3/src/pairtrack.cuh
  echo 'namespace tc5a { inline auto encoder(){return cuTensorMapEncodeTiled;}'
  sed -n '/^inline CUtensorMap map3(/,/^}/p' af3/src/flash_tc5.cuh
  echo '} namespace fl90 {'
  sed -n '/^struct GateOut {/,/^inline LF_TLS GateOut/p' af3/src/flash90.cuh
  echo '}'
  if (( ${#flags[@]} == 0 )); then
    sed '/^\/\/ W8: the up-projections/,$d' af3/src/trans90.cuh
    echo '}'
  fi
} >"$d/helpers.cuh"
nvcc "${flags[@]}" -arch=sm_90a -O3 -std=c++17 --use_fast_math -I"$d" -Iaf3/src \
  dev/probes/toutgin90.cu -lcuda -o "$d/probe"
if (( $# == 0 )); then set -- 261 390 522 600; fi
for n in "$@"; do
  for b in "${bits[@]}"; do "$d/probe" "$n" "$b"; done
done
