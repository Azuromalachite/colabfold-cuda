// dtf16_12.h - Blackwell (sm_120a / sm_121a) exact FP16-input / FP32-accum TMA GEMM suite
// for diffusion token transformer projections (Q+K, QKVg, Out, W1, Down).
// Standalone translation unit (dtf16_12_tu.cu): -DLF_DT_F16_SM12=0 compiles out completely
// with zero SASS diff vs stock.
#pragma once
#ifndef LF_DT_F16_SM12
#define LF_DT_F16_SM12 1
#endif
#ifndef LF_DT_F16_WAVE12
#define LF_DT_F16_WAVE12 1   // 1: recalibrated ST=2 vs ST=3 sm_120a waveCost weights; 0: stock weights
#endif
// R measured both wider Q+K tiles on the 170-SM RTX 5090 (#2273).
// An explicit 1 keeps the wider trial on other large cards. Set 0 to disable.
#ifndef LF_DT_F16_WIDE192_SM12
#define LF_DT_F16_WIDE192_SM12 1
namespace dtf16_12 { inline constexpr bool wide192Auto = true; }
#else
namespace dtf16_12 { inline constexpr bool wide192Auto = false; }
#endif
#if LF_DT_F16_WIDE192_SM12 != 0 && LF_DT_F16_WIDE192_SM12 != 1
#error "LF_DT_F16_WIDE192_SM12 must be 0 or 1"
#endif
#ifndef LF_DT_F16_UP_SM12
#define LF_DT_F16_UP_SM12 0  // 1: native sm_120a TMA FP16-F32 fused 2-way & 3-way SwiGLU; 0: off (single-card opt-in)
#endif
#if LF_DT_F16_UP_SM12 != 0 && LF_DT_F16_UP_SM12 != 1
#error "LF_DT_F16_UP_SM12 must be 0 or 1"
#endif
#ifndef LF_DT_F16_UP_SM12_TEST_ENV
#define LF_DT_F16_UP_SM12_TEST_ENV 0  // 1: allow LF_DT_F16_UP_SM12 env kill-switch; 0: zero getenv()
#endif
#if LF_DT_F16_UP_SM12_TEST_ENV != 0 && LF_DT_F16_UP_SM12_TEST_ENV != 1
#error "LF_DT_F16_UP_SM12_TEST_ENV must be 0 or 1"
#endif
#ifndef LF_DT_F16_BN192_SM12
#define LF_DT_F16_BN192_SM12 0  // 1: 64x192 2-CTA ST=3 TMA tile on >=170 SMs; 0: off (single-card opt-in)
#endif
#if LF_DT_F16_BN192_SM12 != 0 && LF_DT_F16_BN192_SM12 != 1
#error "LF_DT_F16_BN192_SM12 must be 0 or 1"
#endif
#ifndef LF_DT_F16_BN192_SM12_TEST_ENV
#define LF_DT_F16_BN192_SM12_TEST_ENV 0  // 1: allow LF_DT_F16_BN192_SM12 env kill-switch; 0: zero getenv()
#endif
#if LF_DT_F16_BN192_SM12_TEST_ENV != 0 && LF_DT_F16_BN192_SM12_TEST_ENV != 1
#error "LF_DT_F16_BN192_SM12_TEST_ENV must be 0 or 1"
#endif
#if LF_DT_F16_SM12
#if (LF_DT_F16_UP_SM12 && LF_DT_F16_UP_SM12_TEST_ENV) || (LF_DT_F16_BN192_SM12 && LF_DT_F16_BN192_SM12_TEST_ENV)
#include <cstdlib>
#endif
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "h90_api.h"

namespace dtf16_12 {

#if LF_DT_F16_UP_SM12
inline bool upRuntimeOn() {
#if LF_DT_F16_UP_SM12_TEST_ENV
  static const bool on = [] {
    const char* s = std::getenv("LF_DT_F16_UP_SM12");
    return !s || std::atoi(s) != 0;
  }();
  return on;
#else
  return true;
#endif
}
#endif
#if LF_DT_F16_BN192_SM12
inline bool bn192RuntimeOn() {
#if LF_DT_F16_BN192_SM12_TEST_ENV
  static const bool on = [] {
    const char* s = std::getenv("LF_DT_F16_BN192_SM12");
    return !s || std::atoi(s) != 0;
  }();
  return on;
#else
  return true;
#endif
}
// Returns true iff 64x192 BN192 tile is runtime-enabled and prepared on the current device.
LF_SM120_FALSE(bool bn192Ready());
#endif

// Returns true iff native sm_120a/sm_121a device code is present, TMA encoding is available
// (zero -lcuda link dependency), and dynamic SMEM attributes succeed for all stock tiles.
// Call once outside CUDA graph capture.
LF_SM120_FALSE(bool ready());

#if LF_DT_F16_WIDE192_SM12
inline constexpr bool wide192Card(int sms) { return wide192Auto ? sms == 170 : sms >= 170; }
// For the measured slice only. A grid of 64x64 tiles must exceed eight
// waves, while the chosen 192-wide grid stays within twice the SM count.
inline int wide192Tile(int M, int N, int K, int ldy, int sms) {
  if (!wide192Card(sms) || M <= 3000 || M > 8192 || N != 1536 || K != 768 || ldy != 3072) return 0;
  if (((M + 63) / 64) * 24 <= 8LL * sms) return 0;
  if (((M + 95) / 96) * 8 <= 2LL * sms) return 96;
  if (((M + 127) / 128) * 8 <= 2LL * sms) return 128;
  return 0;
}
LF_SM120_FALSE(bool wide192Ready());
// Returns the launched tile height, or zero to leave Q+K to the caller.
LF_SM120_ZERO(int launchWide192(const half* X, const half* Wt, half* Y, int M, int N, int K,
                               int ldy, float alpha, cudaStream_t stream));
#endif

// One-time transpose of a column slice [0..K) x [colOff..colOff+N) from row-major W [K, ldw]
// into contiguous K-major Wt [N, K] for TMA loading.
LF_SM120_ACTION(void packWeightSlice(const half* wInOut, half* wtOut, int K, int N, int ldw, int colOff, cudaStream_t stream));

// Exact FP16-input / FP32-accum GEMM: Y[0..M, 0..N) = alpha * X[M, K] @ Wt[N, K]^T
// with row stride ldy on Y. Bit-exact to cublasGemmEx(CUBLAS_COMPUTE_32F).
LF_SM120_FALSE(bool launchGemm(const half* X, const half* Wt, half* Y, int M, int N, int K, int ldy, float alpha, cudaStream_t stream));

#if LF_DT_F16_UP_SM12
// Returns true iff fused SwiGLU tiles are runtime-enabled and prepared on the current device.
// Isolated from stock ready() so a failure never disables stock dtf16_12 projections.
LF_SM120_FALSE(bool readyUp());
// One-time weight packers for TMA fused SwiGLU up-projections:
//   2-way: W1 [K, 2*I] -> Wt [2*I, K] grouped as [16 Wa, 16 Wb] per 16 output columns.
//   3-way: W1 [K, 3*I] -> Wt [3*I, K] grouped as [16 Wa, 16 Wb, 16 Wu] per 16 output columns.
LF_SM120_ACTION(void packUpSwiglu2(const half* wInOut, half* wtOut, int K, int I, cudaStream_t stream));
LF_SM120_ACTION(void packUpSwiglu3(const half* wInOut, half* wtOut, int K, int I, cudaStream_t stream));

// Exact FP16-input / FP32-accum TMA fused SwiGLU up-projections:
//   2-way: Y[m, h] = f16(siluH(f16(X @ Wa)) * f16(X @ Wb)) (0-ULP vs glu80::upExact12)
//   3-way: Y[m, h] = f16(siluH(f16(X @ Wa)) * f16(X @ Wb) * f16(X @ Wu)) (0-ULP vs dtF16Gemm12K + swigluK)
LF_SM120_FALSE(bool launchUpSwiglu2(const half* X, const half* Wt, half* Y, int M, int I, int K, cudaStream_t stream));
LF_SM120_FALSE(bool launchUpSwiglu3(const half* X, const half* Wt, half* Y, int M, int I, int K, cudaStream_t stream));
#endif

}  // namespace dtf16_12
#endif
