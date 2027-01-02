// fg2r64_sm12.h - Blackwell (sm_120a / sm_121a: RTX 5090, RTX PRO 6000, DGX Spark GB10) 0-ULP bit-exact
// 64-wide pair grid attention (Chai-1 C=256 H=4 D=64, IntelliFold-2 C=512 H=8 D=64, RoseTTAFold-3 D=64).
//
// Separate translation unit (fg2r64_sm12_tu.cu) so af3.o SASS is untouched when compiled off
// (LF_FG2R64_SM12=0 -> 0 symbols emitted, 0-byte af3.o SASS diff).
//
// Structural upgrades over stock flashGrid2R<64, 4, 48, 1, 1> / <64, 4, 32, 2, 1> (both 8 warps/SM on 100 KB SMs):
//   1) BK=48 (n < 768 in flashGrid2RDirect, or all n in flashGridHalfLaunch<64>):
//      WARPS=8, MT=1, RR=1, BQ=128, zero-pad XOR-swizzled K/V/Bias -> 48 KB SMEM (2 CTAs/SM = 16 warps/SM =
//      2.0x stock occupancy, 2.0x K/V reuse vs BQ=64, <= 128 regs, 0 B spills), coalesced uint4 Q prologue,
//      peeled running-pointer cp.async, overlapped cp.async Gate prefetch, 100% 0-ULP bit-exact ("Same bytes").
//   2) BK=32 (n >= 768 in flashGrid2RDirect):
//      WARPS=4, MT=2, RR=1, BQ=128, zero-pad XOR-swizzled K/V/Bias -> 32 KB SMEM (3 CTAs/SM = 12 warps/SM =
//      1.5x stock occupancy, <= 168 regs, 0 B spills), coalesced uint4 Q prologue, peeled running-pointer
//      cp.async, overlapped cp.async Gate prefetch, 100% 0-ULP bit-exact ("Same bytes").
//
// Compile-time control:
//   --define=LF_FG2R64_SM12=1    : (default) on sm_120 / sm_121 across all precision modes (0-ULP bit-exact)
//   --define=LF_FG2R64_SM12=0    : compiled out completely
//   LF_FG2R64_RR_SM12 unset     : automatic on the 188-SM RTX PRO 6000 Workstation only
//   --define=LF_FG2R64_RR_SM12=0 : no row reuse
//   --define=LF_FG2R64_RR_SM12=1 : allow row reuse on every eligible card after the kernel checks:
//                                    - BK=32 (n >= 768): RR=3, MT=2, WARPS=12, ST=3 (96 KB, 12w/SM, 3x less Bias,
//                                      3-stage cp.async pipeline + overlapped Gate prefetch)
//                                    - BK=48 (512 <= n < 768): RR=2, MT=2, WARPS=8, ST=2 (72 KB, 8w/SM, 2x less Bias,
//                                      2x K/V ldmatrix reuse over stock MT=1 + overlapped Gate prefetch)
#pragma once
#include "fg2r64_sm12_flags.h"
#ifndef LF_FG2R64_RR_SM12
#define LF_FG2R64_RR_SM12 1
#define LF_FG2R64_RR_SM12_AUTO 1
#else
#define LF_FG2R64_RR_SM12_AUTO 0
#endif
#if LF_FG2R64_RR_SM12 != 0 && LF_FG2R64_RR_SM12 != 1
#error "LF_FG2R64_RR_SM12 must be 0 or 1"
#endif

#if LF_FG2R64_SM12
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include "h90_api.h"

namespace fg2r64_sm12 {
constexpr int D = 64;

// BK=48 tier: WARPS=8, MT=1, RR=1 -> BQ=128, STAGE=24,576 B, SMEM=49,152 B (48 KB -> 2 CTAs/SM = 16 warps/SM)
constexpr int BK48 = 48;
constexpr int BK48_WARPS = 8;
constexpr int BK48_MT = 1;
constexpr int BK48_BQ = 16 * BK48_MT * BK48_WARPS;                                   // 128
constexpr size_t BK48_KV_BYTES = (size_t)BK48 * D * 2;                               // 6,144 B
constexpr size_t BK48_STAGE = 2 * BK48_KV_BYTES + (size_t)BK48_BQ * BK48 * 2;        // 24,576 B
constexpr size_t BK48_SMEM = 2 * BK48_STAGE;                                         // 49,152 B (48 KB)

// BK=32 tier (n >= 768 direct): WARPS=4, MT=2, RR=1 -> BQ=128, STAGE=16,384 B, SMEM=32,768 B (32 KB -> 3 CTAs/SM = 12 warps/SM)
constexpr int BK32 = 32;
constexpr int BK32_WARPS = 4;
constexpr int BK32_MT = 2;
constexpr int BK32_BQ = 16 * BK32_MT * BK32_WARPS;                                   // 128
constexpr size_t BK32_KV_BYTES = (size_t)BK32 * D * 2;                               // 4,096 B
constexpr size_t BK32_STAGE = 2 * BK32_KV_BYTES + (size_t)BK32_BQ * BK32 * 2;        // 16,384 B
constexpr size_t BK32_SMEM = 2 * BK32_STAGE;                                         // 32,768 B (32 KB)
constexpr int BK32_MIN_N = 768;

#if LF_FG2R64_RR_SM12
// Opt-in BK=32 RR=3 3-stage tier (n >= 768): WARPS=12 (4w/row x 3 rows), MT=2, BQ=128, ST=3 -> 98,304 B (96 KB)
constexpr int BK32_RR3 = 3;
constexpr int BK32_RR3_WARPS = 12;
constexpr int BK32_RR3_BQ = 128;
constexpr size_t BK32_RR3_STAGE = (size_t)BK32_RR3 * 2 * BK32_KV_BYTES + (size_t)BK32_RR3_BQ * BK32 * 2;  // 32,768 B
constexpr size_t BK32_RR3_SMEM = 3 * BK32_RR3_STAGE;                                                       // 98,304 B

// Opt-in BK=48 RR=2 MT=2 tier (512 <= n < 768): WARPS=8 (4w/row x 2 rows), MT=2, BQ=128, ST=2 -> 73,728 B (72 KB)
constexpr int BK48_RR2 = 2;
constexpr int BK48_RR2_WARPS = 8;
constexpr int BK48_RR2_MT = 2;
constexpr int BK48_RR2_BQ = 128;
constexpr size_t BK48_RR2_STAGE = (size_t)BK48_RR2 * 2 * BK48_KV_BYTES + (size_t)BK48_RR2_BQ * BK48 * 2;  // 36,864 B
constexpr size_t BK48_RR2_SMEM = 2 * BK48_RR2_STAGE;                                                       // 73,728 B
constexpr int BK48_RR2_MIN_N = 512;
#endif

// Load-time probe + dynamic SMEM configuration outside CUDA Graph capture.
// Verifies cc in {120, 121}, per-SM SMEM >= 100 KB, and native sm_120/sm_121 device code.
LF_SM120_NOOP(void warm());

// Fast cached readiness query. Safe inside CUDA Graph capture once warm() has run at load time.
LF_SM120_FALSE(bool ready(bool capturing));

LF_SM120_ACTION(void launchHalf(bool spec, bool allowBk32,
                const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, cudaStream_t stream));

#if LF_CHAI_QK32_SM12
LF_SM120_ACTION(void launchBf16Qk32(bool allowBk32,
                const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, cudaStream_t stream));

LF_SM120_ACTION(void launchBf16Qk32Compact(bool allowBk32,
                const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, cudaStream_t stream));
#endif

LF_SM120_ACTION(void launchBf16(bool allowBk32,
                const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, cudaStream_t stream));
}  // namespace fg2r64_sm12
#endif
