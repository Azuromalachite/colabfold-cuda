// tc5glu.h - Datacenter Blackwell B200 (sm_100a, tcgen05) exact-16-bit wide SwiGLU pair transition
// (C in {256, 320, 384, 448, 512}, arbitrary I % 128 == 0, supports dst == x and dst != x):
//   - tc5GluUpAct2CtaK<C>: activation-stationary cta_group::2 fused in-place exact FP16 LayerNorm
//     (__fdiv_rn mean -> bit-exact const-1e20, 0 NaN/0 Inf spike-1e20) + UTMALDG.3D.2CTA FP16 W1
//     up-projection (zero wBoth, zero rank-1 MMA warp, zero MEMBAR.ALL.GPU in K-loop) + tanh-based
//     SwiGLU + double-buffered SW64 TMA BF16 store, paired with existing cuBLAS BF16 W2 residual GEMM.
// Compiled in separate TU tc5glu_tu.cu; -DLF_TC5_GLU_WIDE=0 leaves the TU empty and keeps af3.o SASS bit-exact.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef LF_TC5_GLU_WIDE
#define LF_TC5_GLU_WIDE 1
#endif

namespace tc5glu {

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr bool supportedC(int C) {
  return C == 256 || C == 320 || C == 384 || C == 448 || C == 512;
}

bool ready();

void packW1UpLaunch(const half* w1, half* out, int C, int I, cudaStream_t stream);

bool upLaunch(int C, const CUtensorMap& mapX, const CUtensorMap& mapW1, const CUtensorMap& mapOut,
              const float* lnScale, const float* lnOffset, int rows, int I, int sms, cudaStream_t stream);

}  // namespace tc5glu
