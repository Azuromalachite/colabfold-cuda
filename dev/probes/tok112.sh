#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
nvcc -O1 -std=c++17 -arch=sm_90a --use_fast_math --default-stream per-thread \
  dev/probes/tok112.cu -o "$work/check" -lcublas -lcublasLt -ldl
(
  flock 9
  AF3_DISABLE_TOK112=1 "$work/check" "$work/original"
  env -u AF3_DISABLE_TOK112 "$work/check" "$work/grouped"
) 9>/tmp/cf-lock
test "$(stat -c %s "$work/original")" -eq "$(( (193 + 208) * 8 * 5 * 768 * 6 ))"
cmp "$work/original" "$work/grouped"
echo '80 and 112 blocks matched at 193–208 tokens in all four modes.'
