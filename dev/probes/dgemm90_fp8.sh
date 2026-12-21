#!/usr/bin/env bash
# Synthetic five-sample diffusion GEMMs. Arguments are token counts.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
sed -n '/^inline void fp8GemmTN(/,/^}/p' af3/src/tricontract.cuh >"$d/lt.cuh"
nvcc -arch=sm_90a -O2 --use_fast_math -std=c++17 -I"$d" dev/probes/dgemm90_fp8.cu -lcuda -lcublasLt -o "$d/probe"
if (( !$# )) && [[ -v PROJ_WAVE ]]; then set -- 584 592 600 784 792 800 984 992 1000 1008 1076 1080 1082 1088 1184 1192 1200 1208; fi
if (( !$# )); then set -- 200 400 310 330 364 365 390 450 480 486 487 522 576; fi
for n in "$@"; do "$d/probe" "$n"; done
