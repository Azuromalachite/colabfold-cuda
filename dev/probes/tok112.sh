#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
unset PROBE_TOK6
if [[ ${1:-} == --six ]]; then
  export PROBE_TOK6=1
  shift
fi
if (( $# )); then echo 'Usage: tok112.sh [--six]' >&2; exit 2; fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
nvcc -O1 -std=c++17 -arch=sm_90a --use_fast_math --default-stream per-thread \
  dev/probes/tok112.cu -o "$work/check" -lcublas -lcublasLt -ldl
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
