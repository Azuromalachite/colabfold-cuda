#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
unset PROBE_TOK6 PROBE_TOK_PAIR PROBE_SPLIT
if [[ ${1:-} == --six ]]; then
  export PROBE_TOK6=1
  shift
elif [[ ${1:-} == --paired ]]; then
  export PROBE_TOK_PAIR=1
  shift
fi
if (( $# )); then echo 'Usage: tok112.sh [--six|--paired]' >&2; exit 2; fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
compile_probe() {
  nvcc -O1 -std=c++17 -arch=sm_90a --use_fast_math --default-stream per-thread \
    -Iaf3/src "$1" -o "$2" -lcublas -lcublasLt -ldl
}
if [[ -n ${PROBE_TOK_PAIR:-} ]]; then
  # Compile the prior 32+16 transfers using the same launch and arithmetic.
  cp af3/src/flash.cuh "$work/"
  sed 's/static constexpr bool wide = SINGLE .*/static constexpr bool wide = false;/' \
    af3/src/tok90.cuh >"$work/tok90.cuh"
  grep -q 'static constexpr bool wide = false;' "$work/tok90.cuh"
  sed 's|../../af3/src/||g' dev/probes/tok112.cu >"$work/control.cu"
  compile_probe "$work/control.cu" "$work/split" &
  control=$!
  compile_probe dev/probes/tok112.cu "$work/check"
  wait "$control"
  (
    flock 9
    PROBE_SPLIT=1 "$work/split" "$work/original"
    "$work/check" "$work/grouped"
  ) 9>/tmp/cf-lock
  test -s "$work/original"
  cmp "$work/original" "$work/grouped"
  echo 'Paired K/V layouts matched in all four modes.'
  exit 0
fi
compile_probe dev/probes/tok112.cu "$work/check"
if [[ -n ${PROBE_TOK6:-} ]]; then
  flag=AF3_DISABLE_TOK6
  first=385 last=448
else
  flag=AF3_DISABLE_TOK112
  first=193 last=208
fi
(
  flock 9
  env "$flag=1" "$work/check" "$work/original"
  env -u "$flag" "$work/check" "$work/grouped"
) 9>/tmp/cf-lock
test "$(stat -c %s "$work/original")" -eq "$(( (first + last) * (last - first + 1) / 2 * 5 * 768 * 6 ))"
cmp "$work/original" "$work/grouped"
echo "Schedules matched at $first–$last tokens in all four modes."
