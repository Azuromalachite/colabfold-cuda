// af2flash8_12.h - Blackwell and opt-in Ada 2-CTA/SM RR=4 FP32-accum FP8 pair attention for AlphaFold 2 (cf-af2).
// Separate translation unit (af2flash8_12_tu.cu) so af2.cu's unit is untouched and -DLF_AF2_FLASH8_12=0 restores stock SASS bit-exact.
//   - WARPS=2, MT=2, RR=4 (BQ=64, BK=64, D=32, 256 threads/CTA, 49,152 B SMEM -> 2 CTAs/SM = 16 warps/SM).
//   - Hoisted unpredicated cp.async loads, swizzled bank-conflict-free Bs[64][64], single-pass HMAX2 SPEC check,
//     on-the-fly E4M3 P packing (<=128 regs, 0 B stack/spills), and swizzled half epilogue.
//   - 0-ULP bit-exact to stock flash8<2, 64, 2, 3, SPEC=true, NOGATE=true> (Q8=true, vtDone=true).
// Set -DLF_AF2_FLASH8_12=0 for 0-diff opt-out.
#pragma once
#if defined(LF_BUILD_NO_SM89_120) && LF_BUILD_NO_SM89_120
#include <cstdio>
#include <cstdlib>
#endif
#ifndef LF_AF2_FLASH8_12
#define LF_AF2_FLASH8_12 1
#endif
#ifndef LF_AF2_FLASH8_128_SM12
#define LF_AF2_FLASH8_128_SM12 0
#endif
#if LF_AF2_FLASH8_128_SM12 < 0 || LF_AF2_FLASH8_128_SM12 > 1
#error "LF_AF2_FLASH8_128_SM12 must be 0 or 1"
#endif
#ifndef LF_AF2_FLASH8_RR6_SM12
#define LF_AF2_FLASH8_RR6_SM12 0
#endif
#if LF_AF2_FLASH8_RR6_SM12 != 0 && LF_AF2_FLASH8_RR6_SM12 != 1
#error "LF_AF2_FLASH8_RR6_SM12 must be 0 or 1"
#endif
#include "af2grid12.h"  // shared Ada switch and kernel attribute checks
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

namespace af2flash8 {
constexpr int D_HEAD  = 32;
constexpr int BQ      = 64;
constexpr int BK      = 64;
constexpr int RR      = 4;
constexpr size_t SMEM = (size_t)2 * (BQ * BK * 2 + RR * (BK * D_HEAD + D_HEAD * BK));  // 49,152 B (2 CTAs/SM in 100 KB)
#if LF_AF2_FLASH8_128_SM12
constexpr int BQ_128      = 128;
constexpr int MIN_N_128   = 800;
constexpr size_t SMEM_128 = (size_t)2 * (BQ_128 * BK * 2 + RR * (BK * D_HEAD + D_HEAD * BK));  // 65,536 B (1 CTA/SM = 16 warps/SM)
#endif
#if LF_AF2_FLASH8_RR6_SM12
constexpr int BQ_RR6      = 128;
constexpr int RR_RR6      = 6;
constexpr int WARPS_RR6   = 2;
constexpr int MT_RR6      = 4;
constexpr int MIN_N_RR6   = 800;
constexpr size_t SMEM_RR6 = (size_t)2 * (BQ_RR6 * BK * 2 + RR_RR6 * (BK * D_HEAD + D_HEAD * BK));  // 81,920 B (1 CTA/SM = 12 warps/SM)
#endif

#if LF_AF2_FLASH8_12
#if defined(LF_BUILD_NO_SM89_120) && LF_BUILD_NO_SM89_120
inline bool ready(int cc) { return false; }
inline void launch(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
            const half* bias, int biasStride, half* out,
            int n, int NK, int heads, size_t rows, int sw, bool spec, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_89 or sm_120a/sm_121a image\n", __func__); std::exit(1); }
#if LF_AF2_FLASH8_128_SM12
inline bool ready128(int cc) { (void)cc; return false; }
inline void launch128(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
            const half* bias, int biasStride, half* out,
            int n, int NK, int heads, size_t rows, int sw, bool spec, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_120a/sm_121a image\n", __func__); std::exit(1); }
#endif
#if LF_AF2_FLASH8_RR6_SM12
inline bool readyRR6(int cc) { (void)cc; return false; }
inline void launchRR6(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
            const half* bias, int biasStride, half* out,
            int n, int NK, int heads, size_t rows, int sw, bool spec, cudaStream_t stream) { std::fprintf(stderr, "%s requires an sm_120a/sm_121a image\n", __func__); std::exit(1); }
#endif
#else
bool ready(int cc);
void launch(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
            const half* bias, int biasStride, half* out,
            int n, int NK, int heads, size_t rows, int sw, bool spec, cudaStream_t stream);
#if LF_AF2_FLASH8_128_SM12
bool ready128(int cc);
void launch128(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
            const half* bias, int biasStride, half* out,
            int n, int NK, int heads, size_t rows, int sw, bool spec, cudaStream_t stream);
#endif
#if LF_AF2_FLASH8_RR6_SM12
bool readyRR6(int cc);
void launchRR6(const half* qkvg, const uint8_t* K8, const uint8_t* Vt8,
            const half* bias, int biasStride, half* out,
            int n, int NK, int heads, size_t rows, int sw, bool spec, cudaStream_t stream);
#endif
#endif
#endif
}  // namespace af2flash8
