// s2q70.h - Volta (sm_70) fused s2qAtomSwigluK kernel for BioEmu-2:
//   s2qFusedK: mma.m8n8k4 atom-side GEMM (sqhAtom [r,128] x w12Atom [2I,128]^T) + SwiGLU epilogue into g [r,I] f16.
//   Bit-exact to the stock V100 factored path (gemmTN f16 out + swigluS2QInterleaved8K): same K order (k=4 steps,
//   single f32 accumulator), same f16 RN rounding of h12Atom before the epilogue, same epilogue expressions.
// Default-OFF; enable with --define=LF_BE2_S2Q_SM70=1.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifndef LF_BE2_S2Q_SM70
#define LF_BE2_S2Q_SM70 0
#endif

#if LF_BE2_S2Q_SM70 != 0 && LF_BE2_S2Q_SM70 != 1
#error "LF_BE2_S2Q_SM70 must be 0 or 1"
#endif
#if LF_BE2_S2Q_SM70
namespace be2_s2q70 {

struct Ready {
  bool fused = false;
};

Ready ready();
size_t packedBytes(int I);
void packFromF32(const float* w1, const float* w2, half* out, int I, cudaStream_t stream);
cudaError_t launchChecked(const half* xa, const half* slab, const half* h12U, const half* h12Vb,
                          const float2* atomScale, const int* atomTok, const int* atomPad, half* g,
                          size_t rBase, int rCount, int sBase, int N, int T, int I, cudaStream_t stream);

}  // namespace be2_s2q70
#endif
