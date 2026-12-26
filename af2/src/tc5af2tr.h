// tc5af2tr.h - B200 (sm_100a) exact-16-bit tcgen05 cta_group::2 AlphaFold 2 transitions (LF_TC5_AF2_TRANS).
//   - MSA Transition  (C=256, I=1024, ReLU+bias): af2MsaUp256Tc2K (BF16 H -> L2) + cuBLASLt W2 + b2 + X
//   - Pair Transition (C=128, I=512,  ReLU+bias): af2Pair1PBothResK (1-pass 0-scratch, W1 & W2 100%-resident)
// Compiled as a dedicated TU (af2/src/tc5af2tr_tu.cu); opt-out via -DLF_TC5_AF2_TRANS=0.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef LF_TC5_AF2_TRANS
#define LF_TC5_AF2_TRANS 1
#endif

namespace tc5af2tr {

bool ready();

void packW1Msa256Launch(const half* w1, half* out, cudaStream_t stream);
void packW1Pair128Launch(const half* w1, half* out, cudaStream_t stream);
void packW2Pair128Launch(const half* w2, half* out, cudaStream_t stream);

bool launchMsaUp(const CUtensorMap& mapX, const CUtensorMap& mapW1, const CUtensorMap& mapH,
                 const float* lnScale, const float* lnOffset, const float* b1,
                 int rows, bool doLn, int sms, cudaStream_t stream);

bool launchPair1P(const CUtensorMap& mapX, const CUtensorMap& mapW1, const CUtensorMap& mapW2,
                  __nv_bfloat16* x, const float* lnScale, const float* lnOffset,
                  const float* b1, const float* b2, int rows, int sms, cudaStream_t stream);

}  // namespace tc5af2tr
