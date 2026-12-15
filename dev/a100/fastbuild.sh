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
# ptxas and fatbinary from a CUDA 13 toolkit when there is one (PTXAS13=<its bin dir>, default ~/md-bench/cuda13/bin;
# PTXAS13= to switch off): CUDA 12.2's ptxas has no --split-compile and is 38 of this build's 147 s, CUDA 13's takes
# 7.9 s on the same PTX across 30 cores (118 s a build). Its fatbinary comes too, because 12.2's cannot read a CUDA 13
# cubin. Measured 2026-12-15: the fold's PDBs are byte-identical to the 12.2 dev build's and build.sh's at 261 and 522
# tokens, and the protocol fold is level (1,708.5 / 1,710.9 ms at 261). The SASS is not 12.2's (registers differ in 10
# kernels), so a dev binary is still compared only with a dev binary built the same way.
PTXAS13="${PTXAS13-$HOME/md-bench/cuda13/bin}"
if [ -n "$PTXAS13" ] && [ -x "$PTXAS13/ptxas" ] && [ -x "$PTXAS13/fatbinary" ]; then
  mkdir -p $B/ptxas13
  printf '#!/bin/sh\nexec %s/ptxas --split-compile 0 "$@"\n' "$PTXAS13" > $B/ptxas13/ptxas
  printf '#!/bin/sh\nexec %s/fatbinary "$@"\n' "$PTXAS13" > $B/ptxas13/fatbinary
  chmod +x $B/ptxas13/ptxas $B/ptxas13/fatbinary
  export PATH="$B/ptxas13:$PATH"
  echo "fastbuild: ptxas and fatbinary from $PTXAS13 (split across cores)"
fi
F="${OPT:--O0} -std=c++17 -arch=sm_80 --split-compile 0 --default-stream per-thread --use_fast_math -I$(dirname "$(dirname "$(command -v nvcc)")")/extras/CUPTI/include $NVFLAGS"
nvcc $F -c src/fp8pair.cu -o $B/dev.fp8pair.o 2>$B/dev.fp8pair.log &
nvcc $F -c src/af3.cu -o $B/dev.af3.o 2>$B/dev.af3.log || { grep -B2 -A3 " error" $B/dev.af3.log | head -40; exit 1; }
wait
nvcc -arch=sm_80 $B/dev.af3.o $B/dev.fp8pair.o "$here/cpp/featurise/standalone.o" -lcublas -lcublasLt -ldl -o "$here/cf-af3-dev" 2>&1 | grep -v "Skipping incompatible" || true
echo "built $here/cf-af3-dev"
