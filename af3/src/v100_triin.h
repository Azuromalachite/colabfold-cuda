// Optional Volta triangle input (CUBEANS2). Compiled out by default.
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
