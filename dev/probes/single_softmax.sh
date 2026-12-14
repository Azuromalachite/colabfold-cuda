#!/usr/bin/env bash
# Compare the checked-out single-track softmax to a git revision, including
# dispatch, column padding, masks and graph replay. Run on a free Hopper.
set -eu
cd "$(dirname "$0")/../.."
ref=$(git rev-parse --verify --end-of-options "${SOFTMAX_REF:-HEAD}^{commit}")
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git show "$ref:af3/src/trunk.cuh" > "$tmp/control"
for arm in control candidate; do
  src=af3/src/trunk.cuh
  if [[ $arm == control ]]; then src=$tmp/control; fi
  sed -n '/^template <class T, int MAX_K = 8>$/,/^__global__ void addQBiasK(/p' "$src" |
    sed '$d' | sed '$d' > "$tmp/$arm.cuh"
  grep -q '^inline void launchSingleSoftmax' "$tmp/$arm.cuh"
done
nvcc -arch=sm_90a -O1 -std=c++17 --use_fast_math -I"$tmp" dev/probes/single_softmax.cu -o "$tmp/bench"
"$tmp/bench" "$@"
