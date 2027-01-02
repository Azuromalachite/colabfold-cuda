// glu256_80.h - Single-kernel exact FP32-accum C=256 SwiGLU pair transition for non-Hopper
// GPUs (sm_80 / sm_86 / sm_87 / sm_89 / sm_120 / sm_121):
//   dst[r] += (SiLU(LN(x[r]) W1a) * (LN(x[r]) W1b)) W2
//
// Uses a shifted 2-stage 48 KB unified-sw16 weight layout ([W1a(0), W1b(0)] + (I/16 - 1) shifted
// stages [W1a(j), W1b(j), W2(j-1)] + tail [W2(I/16 - 1)]) to software-pipeline W1(j), W2(j-1),
// SiLU(j), and cp.async.ca(j+1) in a single 0-spill 250-reg kernel, eliminating the [rows, I]
// HBM gated buffer completely (-703 MiB at L=600, -1,953 MiB at L=1,000 for I=1024).
// Supports both dst == x (in-place) and dst != x (Chai-1 parallel residual) and both
// LF_PAIR_FP16=0 (BF16 pair, FP16 W1 + BF16 W2) and LF_PAIR_FP16=1 (FP16 pair, FP16 W1 + FP16 W2).
//
// Opt-out with --define=LF_GLU256_80=0.
#pragma once
#include "omitted_unit.h"
#include "pair16.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>

#ifndef LF_GLU256_80
#define LF_GLU256_80 1
#endif

#if LF_GLU256_80
namespace glu256_80 {

// (the output weights in the pair's own type)
#if LF_PAIR_FP16
using OutW = half;
#else
using OutW = __nv_bfloat16;
#endif

#if !defined(LF_BUILD_NO_SM8X_120)
bool ready();
size_t packedBytes(int I);
void pack(const half* W1, const OutW* W2, uint16_t* out, int I, cudaStream_t stream);
bool launch(const float* x, float* dst, const float* lnScale, const float* lnOffset,
            const uint16_t* Wpk, size_t rows, int I, cudaStream_t stream);
#else
inline bool ready() { return false; }
inline size_t packedBytes(int) { return 0; }
inline void pack(const half*, const OutW*, uint16_t*, int, cudaStream_t) { lfOmittedUnit("pack"); }
inline bool launch(const float*, float*, const float*, const float*,
                   const uint16_t*, size_t, int, cudaStream_t) {
  return false;
}
#endif

}  // namespace glu256_80
#endif
