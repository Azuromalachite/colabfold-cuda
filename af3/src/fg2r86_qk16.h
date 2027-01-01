// #2220, CUBEANS. A sampled joint Q/K basis with 16 channels and a 32-channel value.
// OpenBind-0 on sm_86, dense approximation level 2 only. Changes outputs.
#pragma once
#ifndef LF_FG2R_QK16
#define LF_FG2R_QK16 0
#endif

#if LF_FG2R_QK16 != 0 && LF_FG2R_QK16 != 1
#error "LF_FG2R_QK16 must be 0 or 1"
#endif
#if LF_FG2R_QK16 && !defined(LF_BUILD_NO_SM86)
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace fg2r86_qk16 {
constexpr const char* workKey = "keep.fg2r86.qk16";
struct Work {
  half* base = nullptr;
  int n = 0, heads = 0;
  cudaStream_t stream = nullptr;
  // n rows of padded K, then one [32,16] basis per head. Both are 256-byte aligned.
  static size_t elements(int n, int heads) {
    return ((size_t)n * ((n + 63) & ~63) * 16 + 512) * heads;
  }
};
inline thread_local Work work;
bool nativeImage();

bool tryLaunchHalf(const half* qkvg, const half* bias, int biasStride, half* out,
                   int n, int heads, float scale, const float* qBias, size_t rows,
                   size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                   int sw, unsigned* ovf, cudaStream_t stream, const Work& ws);

bool tryLaunchBf16(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                   int n, int heads, float scale, const float* qBias, size_t rows,
                   size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                   int sw, unsigned* ovf, cudaStream_t stream, const Work& ws);

}  // namespace fg2r86_qk16
#endif
