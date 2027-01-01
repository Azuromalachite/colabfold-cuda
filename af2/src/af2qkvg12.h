// af2qkvg12.h - Opt-in Blackwell (sm_120a/sm_121a) MSA QKV+G projection launcher for cf-af2.
// Replaces cuBLASLt NN FP16 (above cuBLASLt's 64x64 tile fallback cliff) and half-rate sm89_xmma
// FP8 GEMMs on the [rows, 256] x [256, 1024] MSA QKV+G projections with 48 KiB 2-CTA/SM kernels:
//   - FP8:  persistent weight-resident 128x128 unity-scale kind::mxf8f6f4 (0x7F7Fu), FP32 accum
//   - FP16: 3-stage streaming 128x128x32 m16n8k16 FP16->FP32 accum
// Default-OFF (LF_AF2_QKVG12=0) per CLAUDE.md single-card policy (0-instruction SASS diff when off).
// When built with -DLF_AF2_QKVG12=1 -DLF_AF2_QKVG12_TEST_ENV=1, runtime env LF_AF2_QKVG12=0 restores cuBLASLt.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

#ifndef LF_AF2_QKVG12
#define LF_AF2_QKVG12 0
#endif
#if LF_AF2_QKVG12 != 0 && LF_AF2_QKVG12 != 1
#error "LF_AF2_QKVG12 must be 0 or 1"
#endif
// 1: read the LF_AF2_QKVG12 environment kill-switch (A/B testing); 0: no getenv() at all.
#ifndef LF_AF2_QKVG12_TEST_ENV
#define LF_AF2_QKVG12_TEST_ENV 0
#endif
#if LF_AF2_QKVG12_TEST_ENV != 0 && LF_AF2_QKVG12_TEST_ENV != 1
#error "LF_AF2_QKVG12_TEST_ENV must be 0 or 1"
#endif

// Untimed small-SM Blackwell gate (70-SM RTX PRO 4000 / 48-SM GB10 keep cuBLASLt unless opted in).
#ifndef LF_AF2_QKVG12_MIN_SMS
#define LF_AF2_QKVG12_MIN_SMS 150
#endif
#if LF_AF2_QKVG12_MIN_SMS < 0
#error "LF_AF2_QKVG12_MIN_SMS must be >= 0"
#endif

// Below ~151k rows cuBLASLt picks its fast 128x256_32x3_nn FP16 tile; above it falls back to 64x64_32x6_nn.
// Measured, not derived: heuristic crossover for [rows,256]x[256,1024] NN FP16 on an RTX PRO 6000 Blackwell
// Server (sm_120a, 188 SMs), CUDA 12.9.86 / cuBLASLt 120901: algo/tile/stages/splitK 21/23/9/1 at 150,000 rows,
// 21/15/12/1 from 151,551 rows. 151,552 (= 1,184 * 128) is the first 128-row multiple past it.
#ifndef LF_AF2_QKVG12_F16_MIN_ROWS
#define LF_AF2_QKVG12_F16_MIN_ROWS 151552
#endif
#if LF_AF2_QKVG12_F16_MIN_ROWS < 64
#error "LF_AF2_QKVG12_F16_MIN_ROWS must be >= 64"
#endif

namespace af2qkvg12 {

#if (defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120) || !LF_AF2_QKVG12
inline bool available(size_t, int, int, bool, cudaStream_t) { return false; }
inline void prepareWeight(const half*, half*, cudaStream_t) {}
inline bool run(const void*, const void*, const half*, half*,
                size_t, int, int, bool, float, cudaStream_t) { return false; }
#else
bool available(size_t rows, int in, int out, bool fp8, cudaStream_t stream);
void prepareWeight(const half* w, half* wk, cudaStream_t stream);
bool run(const void* x, const void* wk, const half* bias, half* y,
         size_t rows, int in, int out, bool fp8, float alpha, cudaStream_t stream);
#endif

}  // namespace af2qkvg12
