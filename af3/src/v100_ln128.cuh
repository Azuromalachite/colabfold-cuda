// Common C=128 LayerNorm for the two optional Volta kernels. Follow the scalar
// lnRowsToShared path in fusedtriangle.cuh. One full warp reduces each row.
// Each warp loads four rows before reducing them.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>
#include <cstddef>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
namespace v100_ln128 {
template <int Rows, int Warps, int LD, class PT, class RowOf>
__device__ __forceinline__ void stage(const PT* x, RowOf rowOf, const float* scale,
                                      const float* offset, half* y, int warp, int lane) {
  constexpr int C = 128, B = 4, K = C / 32;
  static_assert(Rows % (B * Warps) == 0 && LD >= C, "whole warp groups");
  float sc[K], of[K];
#pragma unroll
  for (int k = 0; k < K; ++k) {
    sc[k] = scale[lane + 32 * k];
    of[k] = offset[lane + 32 * k];
  }
  for (int base = 0; base < Rows / Warps; base += B) {
    PT w[B][K];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      const size_t row = rowOf(warp + (base + b) * Warps);
#pragma unroll
      for (int k = 0; k < K; ++k)
        w[b][k] = row == SIZE_MAX ? PT(0.f) : x[row * C + lane + 32 * k];
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
      float v[K], s = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { v[k] = (float)w[b][k]; s += v[k]; }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s / C;
      float q = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { const float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      const float inv = rsqrtf(q / C + 1e-5f);
      half* dst = y + (warp + (base + b) * Warps) * LD + lane;
#pragma unroll
      for (int k = 0; k < K; ++k) dst[32 * k] = __float2half((v[k] - mean) * inv * sc[k] + of[k]);
    }
  }
}
}  // namespace v100_ln128
#endif
