// v100_ftrans.h - Exact Volta (sm_70) Zero-Shuffle 8-Warp 2-CTA/SM Fused SwiGLU Transition Kernel.
// Replaces REG:241 / 4-warp / 2,304-shuffle fusedTransitionK8 with W8_MT1_m2_NC16
// (128 regs, 0 B stack/spills, 47,104 B SMEM, 2 CTAs/SM = 16 warps/SM, 0 shuffles, 0 extra memory).
// Default OFF (LF_V100_FTRANS=0 -> 0-byte diff).
// Formal spec: af3/src/bean/v100_ftrans.bean
#pragma once

#ifndef LF_V100_FTRANS
#define LF_V100_FTRANS 0
#endif

#if LF_V100_FTRANS
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace v100_ftrans {

bool ready();

template <class PT>
bool launch(float* x, const float* lnScale, const float* lnOffset,
            const half* W1aT, const half* W1bT, const half* W2T,
            size_t rows, int I, const float* b2,
            cudaStream_t stream);

}  // namespace v100_ftrans
#endif
