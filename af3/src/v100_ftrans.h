// Optional Volta SwiGLU transition (CUBEANS2). Compiled out by default.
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
            size_t rows, int I,
            cudaStream_t stream);

}  // namespace v100_ftrans
#endif
