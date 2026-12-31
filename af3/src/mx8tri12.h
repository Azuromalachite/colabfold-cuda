// mx8tri12.h — GeForce RTX 5090 (sm_120a, 170 SMs) unit-scale MXFP8 (kind::mxf8f6f4,
// 0x7F7F7F7Fu -> 1,009 TF) replacement for 506 TF triContractTN (fp8GemmTN / triProd8K).
// 0-ULP bit-exact (33,554,432/33,554,432 0-diff). Opt-out: --define=LF_MX8TRI12=0
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include "h90_api.h"

#ifndef LF_MX8TRI_LIVE_SM12
#define LF_MX8TRI_LIVE_SM12 1
#endif
#ifndef LF_MX8TRI12
#define LF_MX8TRI12 1
#endif
#ifndef LF_MX8TRI12_TAIL
#define LF_MX8TRI12_TAIL 1
#endif
#ifndef LF_MX8TRI12_BK128
#define LF_MX8TRI12_BK128 1
#endif
#if LF_MX8TRI12_BK128 != 0 && LF_MX8TRI12_BK128 != 1
#error "LF_MX8TRI12_BK128 must be 0 or 1"
#endif
#ifndef LF_MX8TRI12_ODD128_SM12
#define LF_MX8TRI12_ODD128_SM12 1  // 1: route odd-m small-tail BK=64 shapes (640 < np <= 1536, (ldA & 31) == 0) to 128x128x64 (2 CTAs/SM); opt-out: 0
#endif
#if LF_MX8TRI12_ODD128_SM12 != 0 && LF_MX8TRI12_ODD128_SM12 != 1
#error "LF_MX8TRI12_ODD128_SM12 must be 0 or 1"
#endif

namespace mx8tri12 {

constexpr int READY_48K = 1 << 0;  // 128x128x64 (2 CTAs/SM) & 64x128x64 (2 CTAs/SM)
constexpr int READY_72K = 1 << 1;  // 128x256x64 (1 CTA/SM)
#if LF_MX8TRI12_BK128
constexpr int READY_96K = 1 << 2;  // 128x256x128 (2 stages, 1 CTA/SM)
#endif

// Strict GeForce RTX 5090 SKU gate (cc == 120 && sms == 170 && "GeForce" in name).
// Never called inside CUDA graph capture; cached per process outside capture.
LF_SM120_FALSE(bool geforce12());

// Probes linked sm_120a/sm_121a device code and sets dynamic SMEM attributes.
// Must be called outside CUDA graph capture.
LF_SM120_ZERO(int initMask());

// Row-major P[b][np, np] = alpha * A[b][np, np] @ B[b][np, np]^T (BF16 output, FP32 accum).
// Matches col-major fp8GemmTN(np, np, np, alpha, b, ldA, csA, a, ldA, csA, p, ldC, csC, C).
LF_SM120_FALSE(bool launch(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha,
            const void* a, const void* b, __nv_bfloat16* p, cudaStream_t stream));

}  // namespace mx8tri12
