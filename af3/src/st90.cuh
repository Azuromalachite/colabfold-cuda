// st90.cuh - Hopper (sm_90a) single-track attention (D=24, H=16) with half pair logits (pre-scaled by log2e).
// 1 WG/CTA (128 threads), 64 query rows, 3 stages by TMA: the bias {64,64,1} SW128, K and V {24,64} into SW64 [64][32],
// K[:,24..31]=0, V[:,24..31]=1.0h so m64n32k16 computes O[24] and softmax denominator l in one WGMMA.
#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace st90 {

void tu_run(const half* qkvg, const float* qBias, const half* pl, size_t plHead, half* out,
            int n, int heads, float scale, float gateBias, cudaStream_t stream, bool usePdl);

#if !defined(LF_ST90_TU)
inline bool run(const half* qkvg, const float* qBias, const half* pl, size_t plHead, half* out,
                int n, int heads, float scale, float gateBias) {
  if (heads != 16 || (n & 7) != 0 || (plHead & 7) != 0 || n < 64 || n > 4096) return false;
  const bool usePdl = ((trunkPdlMask() & (1 << 6)) != 0) && pdlUse();
  tu_run(qkvg, qBias, pl, plHead, out, n, heads, scale, gateBias, STREAM, usePdl);
  return true;
}
#endif

}  // namespace st90
