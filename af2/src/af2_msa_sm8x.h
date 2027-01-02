// af2_msa_sm8x.h - Main MSA (N=508, C=256, H=8, D=32) Attention Projections & Zero-Cost Transpose:
//   1. outLnColTK (sm_80 & sm_89, LF_AF2_MSA_SM8X, default ON via LF_AF2_SM8X):
//      BF16 outLn with zero-cost warp-coalesced [N,L]<->[L,N] transpose so MSA Column Attention runs
//      100% CONTIGUOUS (eliminates 2 MB-strided HBM reads & 512 KB writes on A100 and L40S fallback).
//   2. msaQkvg8K & outLn8K (sm_89 --approx only, strictly gated behind LF_AF2_ATTN89, default OFF=0):
//      exact FP32-accum mma8f fused LN + QKVG emitting Q8, K8, coalesced uint4 Vt8, compact uint8_t G8,
//      and outLn8K reading O8 + residual + LN + [N,L]<->[L,N] transpose.
// Compile-time switches:
//   - LF_AF2_SM8X=0     : disables all default-mode sm_80/sm_89 AF2 paths
//   - LF_AF2_MSA_SM8X=0 : disables outLnColTK alone
//   - LF_AF2_ATTN89=0   : disables msaQkvg8K & outLn8K (default OFF)
// Adapted from af2/src/outln.cuh and af2/src/fp8msa.cuh (THE BEER-WARE LICENSE, Revision 42).
#pragma once
#include "../../af3/src/omitted_unit.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstddef>

#ifndef LF_AF2_SM8X
#define LF_AF2_SM8X 1
#endif
// Bits 0/1/2 add 86+87 (both), 89 (Flash), 120+121 (BF16 transpose).
#ifndef LF_AF2_SM8X_EXT
#define LF_AF2_SM8X_EXT 0
#endif
#if LF_AF2_SM8X_EXT < 0 || LF_AF2_SM8X_EXT > 7
#error "LF_AF2_SM8X_EXT must be in 0..7"
#endif
#if LF_AF2_SM8X_EXT && !LF_AF2_SM8X
#undef LF_AF2_MSA_SM8X
#define LF_AF2_MSA_SM8X 0
#elif !defined(LF_AF2_MSA_SM8X)
#define LF_AF2_MSA_SM8X LF_AF2_SM8X
#endif
#ifndef LF_AF2_ATTN89
#define LF_AF2_ATTN89 0
#endif

#if LF_AF2_SM8X_EXT
#include "af2_flash80.h"  // af2sm8x device and loaded-image checks
#elif (LF_AF2_MSA_SM8X || LF_AF2_ATTN89) && !defined(LF_MSA8X_TU)
#include <atomic>
#endif
namespace msa8x {

#if LF_AF2_MSA_SM8X && !defined(LF_BUILD_NO_SM8X_120)
#if LF_AF2_SM8X_EXT
bool tu_ready(int dev, int cc);
bool tu_readyF8(int dev, int cc);
#else
bool tu_ready();
bool tu_readyF8();
#endif

void tu_outLnColT16(int transMode, bool toHalf,
                    const __nv_bfloat16* O, const __nv_bfloat16* W, const float* bias,
                    __nv_bfloat16* msa, const float* lnS, const float* lnO,
                    void* xn, int N, int L, size_t live, cudaStream_t stream);

void tu_outLnColT16F8(int transMode,
                      const __nv_bfloat16* O, const __nv_bfloat16* W, const float* bias,
                      __nv_bfloat16* msa, const float* lnS, const float* lnO,
                      __nv_fp8_e4m3* xn8, float xnScale, int N, int L, size_t live, cudaStream_t stream);
#elif LF_AF2_MSA_SM8X
#if LF_AF2_SM8X_EXT
inline bool tu_ready(int, int) { return false; }
inline bool tu_readyF8(int, int) { return false; }
#else
inline bool tu_ready() { return false; }
inline bool tu_readyF8() { return false; }
#endif
inline void tu_outLnColT16(int, bool, const __nv_bfloat16*, const __nv_bfloat16*, const float*,
                           __nv_bfloat16*, const float*, const float*,
                           void*, int, int, size_t, cudaStream_t) { lfOmittedUnit("tu_outLnColT16"); }
inline void tu_outLnColT16F8(int, const __nv_bfloat16*, const __nv_bfloat16*, const float*,
                             __nv_bfloat16*, const float*, const float*,
                             __nv_fp8_e4m3*, float, int, int, size_t, cudaStream_t) { lfOmittedUnit("tu_outLnColT16F8"); }
#endif

#if LF_AF2_ATTN89 && !defined(LF_BUILD_NO_SM8X_120)
#if LF_AF2_SM8X_EXT
bool tu_ready8(int dev, int cc);
#else
bool tu_ready8();
#endif

void tu_outLn8(int transMode,
               const uint8_t* O8, const __nv_fp8_e4m3* Wout8, float alpha,
               const float* bias, __nv_bfloat16* msa,
               const float* lnS, const float* lnO, __nv_fp8_e4m3* xn8, float xnScale,
               int N, int L, size_t live, cudaStream_t stream);

void tu_msaQkvg8(bool fuseLn,
                 const __nv_bfloat16* msa, const __nv_fp8_e4m3* xn8,
                 const float* lnS, const float* lnO, float xnScale,
                 const __nv_fp8_e4m3* W8, const float* qkvgBias,
                 float alphaQ, float alphaK, float alphaV, float alphaG,
                 uint8_t* Q8, uint8_t* K8, uint8_t* Vt8, uint8_t* G8,
                 int batch, int n, int NK, cudaStream_t stream);
#elif LF_AF2_ATTN89
#if LF_AF2_SM8X_EXT
inline bool tu_ready8(int, int) { return false; }
#else
inline bool tu_ready8() { return false; }
#endif
inline void tu_outLn8(int, const uint8_t*, const __nv_fp8_e4m3*, float,
                      const float*, __nv_bfloat16*,
                      const float*, const float*, __nv_fp8_e4m3*, float,
                      int, int, size_t, cudaStream_t) { lfOmittedUnit("tu_outLn8"); }
inline void tu_msaQkvg8(bool, const __nv_bfloat16*, const __nv_fp8_e4m3*,
                        const float*, const float*, float,
                        const __nv_fp8_e4m3*, const float*,
                        float, float, float, float,
                        uint8_t*, uint8_t*, uint8_t*, uint8_t*,
                        int, int, int, cudaStream_t) { lfOmittedUnit("tu_msaQkvg8"); }
#endif

#if !defined(LF_MSA8X_TU)
inline bool on() {
#if LF_AF2_MSA_SM8X && !defined(LF_BUILD_NO_SM8X_120)
#if LF_AF2_SM8X_EXT
  return af2sm8x::cachedReady<tu_ready>(STREAM);
#else
  const int cc = ccOf();
  if (cc != 80 && cc != 89) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev < 0 || dev >= 64) return tu_ready();
  static std::atomic<int> cache[64]{};
  int v = cache[dev].load(std::memory_order_acquire);
  if (v == 0) {
    v = tu_ready() ? 2 : 1;
    cache[dev].store(v, std::memory_order_release);
  }
  return v == 2;
#endif
#else
  return false;
#endif
}

inline bool onF8() {
#if LF_AF2_MSA_SM8X && !defined(LF_BUILD_NO_SM8X_120) && (!defined(LF_FP8_EMULATE) || !LF_FP8_EMULATE)
#if LF_AF2_SM8X_EXT
  return af2sm8x::cachedReady<tu_readyF8>(STREAM);
#else
  if (ccOf() != 89) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev < 0 || dev >= 64) return tu_readyF8();
  static std::atomic<int> cache[64]{};
  int v = cache[dev].load(std::memory_order_acquire);
  if (v == 0) {
    v = tu_readyF8() ? 2 : 1;
    cache[dev].store(v, std::memory_order_release);
  }
  return v == 2;
#endif
#else
  return false;
#endif
}

inline bool on8() {
#if LF_AF2_ATTN89 && !defined(LF_BUILD_NO_SM8X_120) && (!defined(LF_FP8_EMULATE) || !LF_FP8_EMULATE)
#if LF_AF2_SM8X_EXT
  return af2sm8x::cachedReady<tu_ready8>(STREAM) && lfmath::allowApprox();
#else
  if (ccOf() != 89) return false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (dev < 0 || dev >= 64) return tu_ready8() && lfmath::allowApprox();
  static std::atomic<int> cache[64]{};
  int v = cache[dev].load(std::memory_order_acquire);
  if (v == 0) {
    v = tu_ready8() ? 2 : 1;
    cache[dev].store(v, std::memory_order_release);
  }
  return v == 2 && lfmath::allowApprox();
#endif
#else
  return false;
#endif
}
#endif

}  // namespace msa8x
