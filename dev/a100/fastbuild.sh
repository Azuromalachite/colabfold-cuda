#!/bin/bash
# DEV-ONLY fast build of ./cf-af3-dev for the A100 (sm_80), after the opus agent's dev/opus/fastbuild.sh: every kernel the
# AlphaFold 3 protocol fold never launches (dev/a100/keep_kernels.txt is the list that does: both columns at 261 / 522 /
# 783 tokens, from --profile with its row limit lifted) has its body replaced by a trap in a COPY of the tree, so nvcc
# spends its time on the 92 kernels that run. Host code at -O0 (OPT=-O1 to compare totals). Gates and pushed numbers still
# come from build.sh. A run that traps ("unspecified launch failure") reached a stubbed kernel: add its name to the list.
set -e
here="$(cd "$(dirname "$0")/../.." && pwd)"
B=${FASTBUILD_DIR:-/dev/shm/a100-scratch/fb}
mkdir -p $B/tree
rsync -a --delete --exclude .git --exclude 'cf-*' --exclude '*.o' --exclude fixtures --exclude docs --exclude bench "$here/" $B/tree/
python3 "$here/dev/a100/stub.py" "$here/dev/a100/keep_kernels.txt" $(find $B/tree/af3/src $B/tree/ef2/src $B/tree/cpp/af3 $B/tree/plm \( -name '*.cu*' -o -name '*.h' \) 2>/dev/null | sort)
cd $B/tree/af3
F="${OPT:--O0} -std=c++17 -arch=sm_80 --split-compile 0 --default-stream per-thread --use_fast_math -I$(dirname "$(dirname "$(command -v nvcc)")")/extras/CUPTI/include $NVFLAGS"
nvcc $F -c src/fp8pair.cu -o $B/dev.fp8pair.o 2>$B/dev.fp8pair.log &
nvcc $F -c src/af3.cu -o $B/dev.af3.o 2>$B/dev.af3.log || { grep -B2 -A3 " error" $B/dev.af3.log | head -40; exit 1; }
wait
nvcc -arch=sm_80 $B/dev.af3.o $B/dev.fp8pair.o "$here/cpp/featurise/standalone.o" -lcublas -lcublasLt -ldl -o "$here/cf-af3-dev" 2>&1 | grep -v "Skipping incompatible" || true
echo "built $here/cf-af3-dev"
