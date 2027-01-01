// dtf8_12.h - Blackwell (sm_120a / sm_121a) full-rate kind::mxf8f6f4 unity-scale (0x7F7Fu)
// TMA E4M3->FP32->FP16 GEMM and fused 2-way/3-way Up+SwiGLU->E4M3 suite for AF3 diffusion.
// Replaces cuBLASLt sm89_xmma_gemm_e4m3f16 (0.5x MMA rate on GeForce sm_120) and unfused
// swigluK<__half, UP, 1536, true> with 0-ULP bit-exact full-rate TMA kernels.
// Standalone translation unit (dtf8_12_tu.cu): default -DLF_DT_F8_SM12=0 compiles out completely
// with zero getenv(), zero symbols, and zero SASS diff vs stock.
// Runtime env toggling requires explicit -DLF_DT_F8_SM12_TEST_ENV=1 (default 0: zero getenv()).
#pragma once
#ifndef LF_DT_F8_SM12
#define LF_DT_F8_SM12 0
#endif
#if LF_DT_F8_SM12 != 0 && LF_DT_F8_SM12 != 1
#error "LF_DT_F8_SM12 must be 0 or 1"
#endif
#ifndef LF_DT_F8_SM12_TEST_ENV
#define LF_DT_F8_SM12_TEST_ENV 0
#endif
#if LF_DT_F8_SM12_TEST_ENV != 0 && LF_DT_F8_SM12_TEST_ENV != 1
#error "LF_DT_F8_SM12_TEST_ENV must be 0 or 1"
#endif

#if LF_DT_F8_SM12
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "h90_api.h"

namespace dtf8_12 {

// Returns true iff native sm_120a/sm_121a device code is present, runtime env != 0 (when
// LF_DT_F8_SM12_TEST_ENV=1), TMA encoding is available (zero -lcuda link dependency),
// and dynamic SMEM attributes succeed for plain GEMM tiles. Call once outside capture.
LF_SM120_FALSE(bool ready());

// Returns true iff fused 2-way/3-way Up+SwiGLU->E4M3 tiles are also ready and enabled (env != 2).
// Call once outside capture.
LF_SM120_FALSE(bool readyUp());

// One-time direct half [K, (up3?3:2)*I] -> interleaved E4M3 [(up3?3:2)*I, K] packer at global scale.
// Bit-identical E4M3 values to transW1e4K without retaining an intermediate kMajor FP16 copy.
LF_SM120_ACTION(void packUpSwigluW8(const half* wInOut, uint8_t* w8Out, int K, int I, bool up3, float scale, cudaStream_t stream));

// Exact E4M3 x E4M3 -> FP32 -> FP16 GEMM: Y[0..M, 0..N) = half(alpha * X[M, K] @ W[N, K]^T)
// with row stride ldy on Y. Bit-exact to cublasLt fp8GemmTN(..., CUDA_R_16F).
LF_SM120_FALSE(bool launchGemm(const uint8_t* X, const uint8_t* W, half* Y, int M, int N, int K, int ldy, float alpha, cudaStream_t stream));

// Fused 2-way Up + FP16-rounded SwiGLU -> E4M3:
//   G8[M, I] = e4m3((a_f16 * sigmH(a_f16) * b_f16) * downScale)
// where [a, b] = half(upAlpha * X[M, K] @ W_perm[2*I, K]^T).
// Bit-exact to fp8GemmTN(wide) + swigluK<__half, false, 1536, true>(wide -> G8).
LF_SM120_FALSE(bool launchUpSwiglu2(const uint8_t* X, const uint8_t* W, uint8_t* G8, int M, int I, int K, float upAlpha, float downScale, cudaStream_t stream));

// Fused 3-way Boltz-2 Up + FP16-rounded SwiGLU -> E4M3:
//   G8[M, I] = e4m3(((a_f16 * sigmH(a_f16) * b_f16) * u_f16) * downScale)
// where [a, b, u] = half(upAlpha * X[M, K] @ W_perm[3*I, K]^T).
// Bit-exact to fp8GemmTN(wide) + swigluK<__half, true, 1536, true>(wide -> G8).
LF_SM120_FALSE(bool launchUpSwiglu3(const uint8_t* X, const uint8_t* W, uint8_t* G8, int M, int I, int K, float upAlpha, float downScale, cudaStream_t stream));

}  // namespace dtf8_12
#endif
