// tc5wide.h - Datacenter Blackwell B200 (sm_100a, tcgen05) wide-pair (C in {256, 320, 384, 448, 512})
// exact-FP16 triangle multiplication kernels (both E4M3 and --no-fp8 BF16, full K=C and LIVE K<C):
//   - triOutWideResK / triOutWideStrK: cta_group::2 CenterNorm + output projection + gate + residual
//     (resident Wout for C=256/320 with double-buffered sA[2] on 256; zero-sProd prefetched sW on 384..512)
//   - triInWideTcK: activation-stationary cta_group::2 fused in-place LayerNorm + Wp/Wgate/Wl projections
//     (zero rowStatsK/lnPlaneK, coalesced 16B streaming a/b plane stores, SW64 TMA store for t2, LIVE K<=C)
// Compiled in separate TU tc5wide_tu.cu; -DLF_TC5_WIDE=0 leaves the TU empty and keeps af3.cu SASS bit-exact.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef LF_TC5_WIDE
#define LF_TC5_WIDE 1
#endif

namespace tc5wide {

bool ready();

void kMajorExactLaunch(const half* w, half* t, int K, int N, cudaStream_t stream);

void triOutWideLaunch(int C, bool useR64,
                      const CUtensorMap& mapProd, const CUtensorMap& mapW0, const CUtensorMap& mapW1,
                      const CUtensorMap& mapP, const CUtensorMap& mapT2,
                      const float* cnScale, const float* cnOffset, const float* ob,
                      int L, int K, int sms, cudaStream_t stream);

void triInWideLaunch(int C, bool outF8, bool useR64,
                     const CUtensorMap& mapP, const CUtensorMap& mapWp, const CUtensorMap& mapWg,
                     const CUtensorMap& mapWl0, const CUtensorMap& mapWl1, const CUtensorMap& mapT2,
                     const float* mask, const float* lnScale, const float* lnOffset,
                     void* aOut, void* bOut, size_t cs, int n, int np, int K, bool T,
                     int sms, cudaStream_t stream);

}  // namespace tc5wide
