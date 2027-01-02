#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#ifndef LF_CHAI_DUAL_TRI_SM12
#define LF_CHAI_DUAL_TRI_SM12 1
#endif
#if LF_CHAI_DUAL_TRI_SM12 != 0 && LF_CHAI_DUAL_TRI_SM12 != 1
#error "LF_CHAI_DUAL_TRI_SM12 must be 0 or 1"
#endif
#if defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120
#undef LF_CHAI_DUAL_TRI_SM12
#define LF_CHAI_DUAL_TRI_SM12 0
#endif

#if LF_CHAI_DUAL_TRI_SM12
namespace chai_dt12 {

bool ready();

void verifySharedDeviceWeights(
    const float* lnInScale1, const float* lnInScale2,
    const float* lnInOffset1, const float* lnInOffset2,
    const float* cnScale1, const float* cnScale2,
    const float* cnOffset1, const float* cnOffset2,
    const half* Wgl1, const half* Wgl2,
    const half* Wout1, const half* Wout2,
    uint32_t* diffOut, cudaStream_t stream);

bool launchDual256(
    const __nv_bfloat16* pb1, const __nv_bfloat16* pb2,
    const float* cnScale, const float* cnOffset,
    const half* Woutt, const half* t2,
    const __nv_bfloat16* src, __nv_bfloat16* dst,
    int L, int Lp, cudaStream_t stream);

}  // namespace chai_dt12
#endif
