// v100_triin.h - Exact Volta (sm_70) Zero-Shuffle MT=2 K=64 Fused triInK Kernel.
// Replaces REG:212 / 1 CTA/SM / 640-shuffle triInK with W4_MT2_K64_sW (0 shuffles, 4x B reuse,
// 2 CTAs/SM, vectorized BF16 uint4 LayerNorm loads, exact stock Volta sigmH, 0 extra memory).
// Default OFF (LF_V100_TRIIN=0 -> 0-byte diff).
// Formal spec: af3/src/bean/v100_triin.bean
#pragma once

#ifndef LF_V100_TRIIN
#define LF_V100_TRIIN 0
#endif

#if LF_V100_TRIIN
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace v100_triin {

bool ready();

template <class PT>
bool launch(const float* pair, const float* mask,
            const float* lnScale, const float* lnOffset,
            const half* WpgT,
            half* a, half* b, half* t2,
            int n, int np, size_t cs,
            cudaStream_t stream);

}  // namespace v100_triin
#endif
