// tc5ef2tr.h - Datacenter Blackwell B200 (sm_100a, tcgen05) exact-16-bit C=256 SwiGLU pair transition
// for ESMFold2 (arbitrary I % 128 == 0, in-place BF16 pair residual):
//   - ef2UpSw128_2CtaK: 2-pass cta_group::2 fused in-place exact FP16 LayerNorm (CZ #8089048835 overflow-safe
//     two-lane mean/variance) + UTMALDG.3D.2CTA W1 up-projection + SwiGLU + SW128 64-col TMA BF16 store,
//     paired with cuBLAS BF16 W2 residual GEMM (2.37x-2.68x over stock cf-ef2 on B200).
//   - ef2Fused1PN128_2CtaK: 1-pass 0-scratch cta_group::2 fallback (double-buffered D1[2] N=128 + D2 N=256 +
//     in-place BF16 residual TMA add, 2.17x-2.40x over stock cf-ef2 with zero intermediate scratch).
// Compiled in separate TU tc5ef2tr_tu.cu; -DLF_TC5_EF2_TRANS=0 leaves the TU empty and keeps ef2.o SASS bit-exact.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef LF_TC5_EF2_TRANS
#define LF_TC5_EF2_TRANS 1
#endif

namespace tc5ef2tr {

bool ready();

void packW1UpLaunch(const half* w1, half* out, int I, cudaStream_t stream);
void packW1Fused128Launch(const half* w1, half* out, int I, cudaStream_t stream);
void packW2Fused256Launch(const float* w2, __nv_bfloat16* out, int I, cudaStream_t stream);

bool upSw128Launch(const CUtensorMap& mapX, const CUtensorMap& mapW1, const CUtensorMap& mapOut,
                   const float* lnScale, const float* lnOffset, int rows, int I, int sms, cudaStream_t stream);

bool fused1PN128Launch(const CUtensorMap& mapX, const CUtensorMap& mapDst,
                       const CUtensorMap& mapW1, const CUtensorMap& mapW2,
                       const float* lnScale, const float* lnOffset, int rows, int I, int sms, cudaStream_t stream);

}  // namespace tc5ef2tr
