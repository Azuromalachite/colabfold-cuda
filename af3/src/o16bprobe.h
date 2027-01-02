#pragma once
#include <cuda_fp16.h>
// TEST ONLY (LF_O16_BYTES=2, never shipped): the attention's f16 output packed to e4m3 in the order goutgGin90K's X_E8 load wants.
// Launched from the pair driver, which holds no device code: flash90_d32_tu.cu compiles it.
namespace fl90 {
void o16bPack(const half* in, uint8_t* out, size_t groups, cudaStream_t stream);      // a group: 16 channels
#ifdef LF_O16B_TU
static __global__ void o16bPackK(const half* in, uint8_t* out, size_t groups) {
  static constexpr int P[8] = { 0, 8, 2, 10, 4, 12, 6, 14 };
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < groups; i += (size_t)gridDim.x * blockDim.x) {
    uint32_t w[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint32_t v = *reinterpret_cast<const uint32_t*>(in + i * 16 + P[k]);
      uint16_t e; asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(e) : "r"(v)); w[k] = e;
    }
    reinterpret_cast<uint4*>(out)[i] = make_uint4(w[0] | (w[1] << 16), w[2] | (w[3] << 16), w[4] | (w[5] << 16), w[6] | (w[7] << 16));
  }
}
void o16bPack(const half* in, uint8_t* out, size_t groups, cudaStream_t stream) {
  o16bPackK<<<8192, 256, 0, stream>>>(in, out, groups); CK(cudaGetLastError());
}
#endif
}  // namespace fl90
