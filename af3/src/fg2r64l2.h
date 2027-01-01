// fg2r64l2.h - GeForce/Workstation Blackwell (sm_120 / sm_121, Ada sm_89-ready) 2-CTA/SM <= 48 KB
// 64-wide pair grid attention (Chai-1 C=256 H=4 D=64, IntelliFold-2 C=512 H=8 D=64).
// Separate translation unit (fg2r64l2_tu.cu) so af3.cu's unit stays minimal and -DLF_FG2R64_L2_SM12=0
// restores stock SASS 100% bit-exact. Pure sm_80+/sm_89+ mma.sync + cp.async + ldmatrix (ZERO TMA).
//
// 0 omits both kernels. 1 selects Chai-1 (four heads) on the card and in the
// mode OSYDEN scored in #2210. 2 selects only IntelliFold-2 (eight heads) for
// a separate comparison under the same conditions. 3 restores the earlier
// experiment on both sm_120 and sm_121, including the A16 path.
#pragma once
#ifndef LF_FG2R64_L2_SM12
#define LF_FG2R64_L2_SM12 0
#endif
#if LF_FG2R64_L2_SM12 < 0 || LF_FG2R64_L2_SM12 > 3
#error "LF_FG2R64_L2_SM12 must be 0, 1, 2 or 3"
#endif
#if defined(LF_BUILD_NO_SM120) && LF_BUILD_NO_SM120
#undef LF_FG2R64_L2_SM12
#define LF_FG2R64_L2_SM12 0
#endif
#if LF_FG2R64_L2_SM12
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace fg2r64l2 {
// Mode 1 only. The warm Chai-1 trunk first got faster here on an RTX PRO 6000.
constexpr int CHAI_MIN_TOKENS = 961;
constexpr int D = 64;
constexpr int MT = 2;
constexpr int RR = 2;
constexpr int BK = 32;
constexpr int MINB = 2;
constexpr size_t KV_BYTES = (size_t)BK * D * 2;                      // 4,096 B per matrix (K or V)

// A16 (pure 16-bit FP16 Q/K/V + FP16 PV accum, 3 warps/rg -> BQ=96, 44 KB, 2 CTAs/SM = 12w/SM, 168-reg budget)
constexpr int A16_WARPS = 3;
constexpr int A16_BQ = 16 * MT * A16_WARPS;                          // 96 queries/CTA
constexpr size_t A16_STAGE = (size_t)RR * 2 * KV_BYTES + (size_t)A16_BQ * BK * 2;  // 22,528 B
constexpr size_t A16_SMEM = 2 * A16_STAGE;                           // 45,056 B (44 KB)

// E8h (on-the-fly E4M3 + FP16 PV accum, 4 warps/rg -> BQ=128, 48 KB, 2 CTAs/SM = 16w/SM, 128-reg budget)
constexpr int E8_WARPS = 4;
constexpr int E8_BQ = 16 * MT * E8_WARPS;                            // 128 queries/CTA
constexpr size_t E8_STAGE = (size_t)RR * 2 * KV_BYTES + (size_t)E8_BQ * BK * 2;    // 24,576 B
constexpr size_t E8_SMEM = 2 * E8_STAGE;                             // 49,152 B (48 KB)

constexpr size_t MAX_SMEM = E8_SMEM;                                 // 49,152 B (48 KB)

// Returns true iff native sm_120/sm_121 device code is present (ptxVersion 120 or 121) and dynamic SMEM is
// configured for all 4 instantiations (A16/E8h x half/bf16). Called once outside capture.
bool ready();

void launchHalf(bool useE8, const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* pvOvf, cudaStream_t stream);

void launchBf16(bool useE8, const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, unsigned* pvOvf, cudaStream_t stream);
}  // namespace fg2r64l2
#endif
