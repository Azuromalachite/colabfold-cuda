#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
unset PROBE_TOK_DUAL PROBE_TOK5 PROBE_TOK6 PROBE_TOK_PAIR PROBE_SPLIT
unset AF3_DISABLE_TOK_DUAL AF3_DISABLE_TOK5 AF3_DISABLE_TOK6
if [[ ${1:-} == --dual ]]; then
  export PROBE_TOK_DUAL=1
  shift
elif [[ ${1:-} == --five ]]; then
  export PROBE_TOK5=1
  shift
elif [[ ${1:-} == --six ]]; then
  export AF3_DISABLE_TOK5=1
  export PROBE_TOK6=1
  shift
elif [[ ${1:-} == --paired ]]; then
  export PROBE_TOK_PAIR=1
  shift
fi
if (( $# )); then echo 'Usage: tok112.sh [--dual|--five|--six|--paired]' >&2; exit 2; fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
compile_probe() {
  nvcc -O1 -std=c++17 -arch=sm_90a --use_fast_math --default-stream per-thread \
    -Iaf3/src "$1" -o "$2" -lcublas -lcublasLt -ldl
}
if [[ -n ${PROBE_TOK_PAIR:-} ]]; then
  # Exercise the two-query path even at lengths now using six groups.
  export AF3_DISABLE_TOK5=1 AF3_DISABLE_TOK6=1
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
if [[ -n ${PROBE_TOK_DUAL:-} ]]; then
  flock /tmp/cf-lock "$work/check" /dev/null
  echo "Dual-query checks passed at 592–609 and 784–801 tokens in all four modes."
  exit 0
fi
if [[ -n ${PROBE_TOK5:-} ]]; then
  flag=AF3_DISABLE_TOK5
  spans="385–448 and 769–832"
  tokens=$(( (385+448)*32 + (769+832)*32 ))
elif [[ -n ${PROBE_TOK6:-} ]]; then
  flag=AF3_DISABLE_TOK6
  spans="385–448, 961–1024 and 1345–1400"
  tokens=$(( (385+448)*32 + (961+1024)*32 + (1345+1400)*28 ))
else
  flag=AF3_DISABLE_TOK112
  spans=193–208
  tokens=$(( (193+208)*8 ))
fi
# Stream the long cases to avoid writing multiple GiB per arm.
digest() {
  python3 -c '
import hashlib, sys
h = hashlib.sha256()
size = 0
while block := sys.stdin.buffer.read(1 << 20):
    size += len(block)
    h.update(block)
if size != int(sys.argv[1]):
    sys.exit(f"Expected {sys.argv[1]} bytes, received {size}")
print(h.hexdigest())
' "$(( tokens * 5 * 768 * 6 ))"
}
(
  flock 9
  env "$flag=1" "$work/check" /dev/stdout | digest >"$work/original"
  env -u "$flag" "$work/check" /dev/stdout | digest >"$work/grouped"
) 9>/tmp/cf-lock
cmp "$work/original" "$work/grouped"
echo "Schedules matched at $spans tokens in all four modes."
