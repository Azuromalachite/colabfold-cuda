#!/bin/bash
# Joules a call for a one-kernel harness (OPUS's power.sh idea, per kernel): the harness soaks its call for KB_SECONDS while
# nvidia-smi samples power and the SM clock every 20 ms; busy samples only.
#   LF_DUMP_DIR=<dir> bash dev/kbench-power.sh <built harness binary> [env assignments for the harness...]
bin="$1"; shift
log=$(mktemp); out=$(mktemp)
nvidia-smi --query-gpu=power.draw.instant,clocks.sm,utilization.gpu --format=csv,noheader,nounits -lms 20 > "$log" &
p=$!
env KB_SECONDS=${KB_SECONDS:-4} "$@" "$bin" > "$out" 2>&1
kill $p; wait $p 2>/dev/null
grep SOAK "$out" | while read -r line; do
  us=$(echo "$line" | grep -oE '\(([0-9.]+) us a call\)' | grep -oE '[0-9.]+')
  awk -F', ' -v us="$us" -v what="$line" '$3+0 > 90 {n++; w += $1; c += $2} END {if (n) printf "%s | %.0f W, SM %.0f MHz, %.1f mJ a call (%d busy samples)\n", what, w/n, c/n, w/n*us*1e-3, n}' "$log"
done
rm -f "$log" "$out"
