#!/bin/bash
# One-kernel harness: bash dev/kbench.sh <harness.cu> [args...]   (LF_DUMP_DIR=<dir of dumped operands>)
# Compiles the harness alone with a port's flags for this card - seconds, where `bash build.sh <port>` is minutes - and
# runs it. A harness includes dev/kbench.h and the ONE header its kernel lives in (af3/src/common.cuh first). To get
# operands: add lfDump("<site>.<operand>", ptr, bytes) at the kernel's launch, build once, fold with LF_DUMP_DIR set.
# KBENCH_FLAGS=-DKB_ABL=1 and the like reach the compiler (a kernel's #if defined(KB_ABL) ablations: off in every port's build).
# Speed first here; accuracy is the seed-spread test's (dev/seedspread.py), run once a form is worth keeping.
set -e
here="$(cd "$(dirname "$0")/.." && pwd)"
src="$1"; shift
cc=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
arch=sm_80; case "$cc" in *H100*|*H200*|*GH200*) arch=sm_90a;; *T4*) arch=sm_75;; *B200*) arch=sm_100a;; *RTX*PRO*6000*|*50[0-9]0*) arch=sm_120;; esac
[ -n "$KBENCH_ARCH" ] && arch="$KBENCH_ARCH"
out="${TMPDIR:-/tmp}/kbench-$(basename "$src" .cu)"
nvcc -O1 -std=c++17 -arch=$arch --split-compile 0 --default-stream per-thread -I"$here/dev" -I"$here/af3/src" -I"$here/ef2/src" -I"$here" $KBENCH_FLAGS "$src" -lcublas -lcublasLt -ldl -o "$out"
"$out" "$@"
