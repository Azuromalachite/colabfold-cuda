#!/usr/bin/env bash
# Run with bash dev/probes/toutgin90.sh [--column|--ring|--bridge|--bridge-quad|--input|--pack|--chain|--row-fold|--row-layout|--row-default|--row-half|--mixed-row|--mixed-column] [length ...] on Hopper.
# TOUT_REF=HEAD bash dev/probes/toutgin90.sh --row-layout 200 400 600 800 1000 1200 1400
# PROBE_GATHER8=1 with --bridge-quad checks E4M3 loads against pre-rounded half values.
# --bridge-quad times the packed eight-bit bridge with both LayerNorm weight layouts.
# --mixed-row and --mixed-column compare packed FP8 keys and FP16 values to the strided layout.
# --row-half checks compact FP16 Q and packed K/V in both modes on a 114-SM H100.
# --row-layout checks the 114-SM 8-bit approximate projection against a compatible revision.
# Use --row-default for the same check in default 8-bit mode.
# PROBE_REPEAT=32768 bash dev/probes/toutgin90.sh [--bridge] 522
# checks every fused output against the reference instead of timing it.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT

# Keep production TMA descriptors, shared helpers and output contracts.
# Column mode compares newly fused grids against the standalone transition.
# Use tri90.py transition-gated for grids that already used the quad reduction.
if [[ -n ${PROBE_REPEAT:-} && ${1:-} == --* && $1 != --bridge ]]; then
  echo 'PROBE_REPEAT supports default and --bridge modes only' >&2
  exit 2
fi
flags=()
mode=
bits=(8 16)
opt=-O3
if [[ ${1:-} == --mixed-row || ${1:-} == --mixed-column ]]; then
  mode=$1
  shift
  if (( $# == 0 )); then set -- 580 600 644 800 1000 1200 1348 1400; fi
  opt=-O1
  bits=(8)
  flags=(-DCHECK_MIXED)
  sed -n '/^template<bool Perm32 = false>/,/^}/p' af3/src/pair_tc5.cuh >"$d/bridge_weights.cuh"
  if [[ $mode == --mixed-row ]]; then
    flags+=(-DTOUT_REF -DLF_AF3_RING)
    sed -e 's/tout90/toutbase/g' -e 's/const bool mixed = .*/const bool mixed = false;/' \
      af3/src/tout90.cuh >"$d/tout_ref.cuh"
    grep -q 'const bool mixed = false;' "$d/tout_ref.cuh"
  else
    flags+=(-DCHECK_BRIDGE -DBRIDGE_REF)
    cp af3/src/goutggin90.cuh "$d/bridge_ref.cuh"
  fi
elif [[ ${1:-} == --row-half ]]; then
  mode=$1
  shift
  if (( $# == 0 )); then set -- 580 600 800 1000 1200 1400; fi
  flags=(-DCHECK_HALF_KV -DTOUT_REF -DLF_AF3_RING)
  opt=-O1
  bits=(16)
  # Compile a control with the standard strided projection.
  sed -e 's/tout90/toutbase/g' -e 's/const bool halfKV = .*/const bool halfKV = false;/' \
    af3/src/tout90.cuh >"$d/tout_ref.cuh"
  grep -q 'const bool halfKV = false;' "$d/tout_ref.cuh"
elif [[ ${1:-} == --row-layout || ${1:-} == --row-default ]]; then
  mode=$1
  shift
  if (( $# == 0 )); then set -- 200 400 600 800 1000 1200 1400; fi
  flags=(-DCHECK_ROW_LAYOUT -DTOUT_REF)
  if [[ $mode == --row-layout ]]; then flags+=(-DLF_AF3_RING); fi
  opt=-O1
  bits=(8)
  ref=$(git rev-parse --verify --end-of-options "${TOUT_REF:-HEAD}^{commit}")
  git show "$ref:af3/src/tout90.cuh" | sed 's/tout90/toutbase/g' >"$d/tout_ref.cuh"
  # Both arms use the working tree's tensor maps. An older dispatcher
  # can launch a strided store against the new packed short-grid map.
  if [[ $mode == --row-layout && ! -v AF3_DISABLE_PACK400 && ! -v AF3_DISABLE_PACKED_KV ]] &&
      grep -Fq 'look && L > 576 && gin.k8' "$d/tout_ref.cuh"; then
    for n in "$@"; do
      if (( n > 384 && n <= 448 && n % 4 == 0 )); then
        echo "Reference lacks packed short grids at $n. Use a compatible TOUT_REF or set AF3_DISABLE_PACK400=1." >&2
        exit 2
      fi
    done
  fi
  sed -n '/^template<bool Perm32 = false>/,/^}/p' af3/src/pair_tc5.cuh >"$d/bridge_weights.cuh"
elif [[ ${1:-} == --row-fold ]]; then
  shift
  flags=(-DCHECK_ROW_FOLD)
  sed -n '/^template<bool Perm32 = false>/,/^}/p' af3/src/pair_tc5.cuh >"$d/bridge_weights.cuh"
elif [[ ${1:-} == --input || ${1:-} == --pack ]]; then
  mode=$1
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
elif [[ ${1:-} == --bridge-quad ]]; then
  mode=$1
  shift
  if (( $# == 0 )); then set -- 600 800 1000 1200 1400; fi
  flags=(-DCHECK_BRIDGE -DCHECK_QUAD -DLF_AF3_RING)
  opt=-O1
  bits=(8)
  sed -n '/^template<bool Perm32 = false>/,/^}/p' af3/src/pair_tc5.cuh >"$d/bridge_weights.cuh"
  sed -n '/^inline bool capturingNow()/,/^}/p' af3/src/common.cuh >"$d/capture.cuh"
elif [[ ${1:-} == --bridge ]]; then
  shift
  flags=(-DCHECK_BRIDGE)
  sed -n '/^template<bool Perm32 = false>/,/^}/p' af3/src/pair_tc5.cuh >"$d/bridge_weights.cuh"
  # Compare two fused kernels in the same process, sharing current helpers.
  if [[ -n ${GG_REF:-} ]]; then
    ref=$(git rev-parse --verify --end-of-options "$GG_REF^{commit}")
    git show "$ref:af3/src/goutggin90.cuh" >"$d/bridge_ref.cuh"
    flags+=(-DBRIDGE_REF)
  fi
elif [[ ${1:-} == --chain || ${1:-} == --ring ]]; then
  flags=(-DCHECK_COLUMN)
  if [[ $1 == --ring ]]; then
    flags+=(-DCHECK_RING -DLF_AF3_RING)
    opt=-O1
  else
    flags+=(-DCHECK_CHAIN)
  fi
  shift
  # Compile the reference producer against the same helper functions.
  # Only runGateTrans and its dependencies are needed.
  ref=$(git rev-parse --verify --end-of-options "${GOUT_REF:-HEAD}^{commit}")
  git show "$ref:af3/src/gout90.cuh" |
    sed '/^#include "goutggin90.cuh"/,$d;s/gout90/baseout/g' >"$d/baseout.cuh"
  echo '}' >>"$d/baseout.cuh"
  if [[ ${flags[1]} == -DCHECK_RING ]]; then
    # Keep both weight packers paired with their own consumers.
    git show "$ref:af3/src/goutring90.cuh" | sed 's/gout90/baseout/g' >"$d/ring_ref.cuh"
    sed -i 's/"goutring90.cuh"/"ring_ref.cuh"/' "$d/baseout.cuh"
    sed -n '/^inline bool capturingNow()/,/^}/p' af3/src/common.cuh >"$d/capture.cuh"
    if (( $# == 0 )); then set -- 200 400 600 800 1000 1200 1400; fi
  fi
  if (( $# == 0 )); then set -- 261 522 783; fi
elif [[ ${1:-} == --column ]]; then
  shift
  flags=(-DCHECK_COLUMN)
  bits=(16)
  if (( $# == 0 )); then set -- 202 261 280 394 458 522 645; fi
fi
{
  # Reproduce the 272-plane dispatch without compiling its contraction.
  echo 'namespace tc272 {'
  sed -n '/^template <int N, bool BF> struct Shape/,/^};/p' af3/src/tc272.cuh
  cat <<'CPP'
inline bool enabled() {
  int sms, limit;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  CK(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
  return fp8TriHopper() && sms == 114 && limit >= Shape<272, false>::SMEM;
}
}
CPP
  sed -n '/^inline int trianglePlaneSize(/,/^}/p' af3/src/pairtrack.cuh
  echo 'namespace tc5a { inline auto encoder(){return cuTensorMapEncodeTiled;}'
  sed -n '/^inline CUtensorMap map3(/,/^}/p' af3/src/flash_tc5.cuh
  echo '} namespace fl90 {'
  sed -n '/^inline bool shortPackedGrid(/,/^}/p; /^inline bool packedKV(/,/^}/p' af3/src/flash90.cuh
  sed -n '/^struct GateOut {/,/^inline LF_TLS GateOut/p' af3/src/flash90.cuh
  echo '}'
  if (( ${#flags[@]} == 0 )) || [[ $mode == --mixed-row || $mode == --row-half || ${flags[0]:-} == -DCHECK_ROW_FOLD || ${flags[0]:-} == -DCHECK_ROW_LAYOUT ]]; then
    sed '/^\/\/ W8: the up-projections/,$d' af3/src/trans90.cuh
    echo '}'
  fi
} >"$d/helpers.cuh"
# Default mode normally compares against separate product and grid
# launches. TOUT_REF measures two fused schedules with shared helpers.
if (( ${#flags[@]} == 0 )) && [[ -n ${TOUT_REF:-} ]]; then
  ref=$(git rev-parse --verify --end-of-options "${TOUT_REF}^{commit}")
  git show "$ref:af3/src/tout90.cuh" | sed 's/tout90/toutbase/g' >"$d/tout_ref.cuh"
  flags+=(-DTOUT_REF)
fi
nvcc "${flags[@]}" -arch=sm_90a "$opt" -std=c++17 --use_fast_math -I"$d" -I"${GOUT_SRC:-af3/src}" -Iaf3/src \
  dev/probes/toutgin90.cu -lcuda -o "$d/probe"
if [[ ${mode:-} == --pack ]]; then
  "$d/probe" --pack
  exit 0
fi
if (( $# == 0 )); then set -- 261 390 522 600; fi
for n in "$@"; do
  if [[ $mode == --bridge-quad ]]; then
    for fold in 0 1; do PROBE_FOLD=$fold "$d/probe" "$n" 8; done
    continue
  fi
  if [[ $mode == --row-half ]]; then
    env -u PROBE_APPROX "$d/probe" "$n" 16
    PROBE_APPROX=1 "$d/probe" "$n" 16
    continue
  fi
  for b in "${bits[@]}"; do "$d/probe" "$n" "$b"; done
done
