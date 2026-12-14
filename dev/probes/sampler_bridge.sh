#!/usr/bin/env bash
# Compare the six original inter-step launches with the paired sampler kernels.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=$(mktemp -d)
trap 'rm -rf "$d"' EXIT
{
  sed -n '/^struct Gather {/p; /^__global__ void convertK(/,/^}/p' af3/src/atom.cuh
  sed -n '/^__device__ inline void scalings(/,/^}/p; /^__global__ void scalePositionsK(/,/^}/p; /^__global__ void denoiseOutK(/,/^}/p' af3/src/diffusion.cuh
  sed -n '/^__device__ .* uint64_t mix64(/,/^}/p; /^__device__ .* float gaussian(/,/^}/p; /) centroidStepK(/,/^}/p; /) augmentNoiseK(/,/^}/p; /^__global__ void eulerK(/,/^}/p' af3/src/sampler.cuh
} >"$d/original.cuh"
nvcc -arch=sm_90a -O1 -std=c++17 --use_fast_math -I"$d" -Iaf3/src dev/probes/sampler_bridge.cu -o "$d/probe"
if (( !$# )); then set -- 1536 1537 6264 12528 16383 16384 16385 31320 65536; fi
for atoms in "$@"; do "$d/probe" "$atoms"; done
