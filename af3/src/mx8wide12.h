// mx8wide12.h - GeForce/Spark Blackwell (sm_120a / sm_121a) MXFP8 (kind::mxf8f6f4, e4m3 + ue8m0/32, native f32 accum)
// wide-model pair transitions (C in {320, 384, 448, 512}, plus optional C == 256 via LF_MXFP8_WIDE256_SM12;
// I > 0 && I % 64 == 0: Mol-1, OpenDDE, IntelliFold-2, Protenix-2, Chai-1).
// Separate translation unit (mx8wide12_tu.cu) so af3.cu's unit is untouched and --define=LF_MXFP8_WIDE_SM12=0 restores
// stock origin/faster SASS 100% bit-exact.
//
// Scope control (-DLF_MXFP8_WIDE_SM12=<mode>, -DLF_MXFP8_WIDE256_SM12=<mode>):
//   0 : compiled out (LF_MXFP8_WIDE256_SM12: on for Protenix-2)
//   1 : active in BOTH `default` (--fp8) AND `--fp8 --approx` on sm_120a / sm_121a
//   2 : active ONLY in `--fp8 --approx` (keeps `default` bit-exact)
#pragma once
#ifndef LF_MXFP8_WIDE_SM12
#define LF_MXFP8_WIDE_SM12 1      // (FoldBench, RTX PRO 6000, default mode, two seeds: on for the four models that passed, MXFP8_WIDE_MODEL)
#endif
#ifndef LF_MXFP8_WIDE_2P16W_SM12
#define LF_MXFP8_WIDE_2P16W_SM12 0  // 1: 0-ULP 16w/SM (8w x 2 CTA) DownRes + dead-warp skip + uint4 RMW & coalesced uint4 lnQuant on 2P_L2
#endif
#ifndef LF_MXFP8_WIDE256_SM12
#define LF_MXFP8_WIDE256_SM12 1   // (1-pass zero-scratch C=256 wide tiles on sm_120a/121a. FoldBench, Protenix-2 --fp8, PRO 6000, six seeds, VBIO: DockQ +0.0039 [-0.0096, +0.0161], ligands +3.2 points [0.0, +7.0])
#endif
#ifndef LF_MXFP8_WIDE320_1P_SM12
#define LF_MXFP8_WIDE320_1P_SM12 1  // 1: 2-CTA/SM single-pass zero-scratch C=320 (Mol-1, 0-ULP bit-exact to 2P_L2)
#endif
#ifndef LF_MXFP8_WIDE256_PROTENIX
#define LF_MXFP8_WIDE256_PROTENIX 1  // (per-model sub-gates under LF_MXFP8_WIDE256_SM12 so Protenix-2 and Chai-1 toggle independently)
#endif
#ifndef LF_MXFP8_WIDE256_CHAI
#define LF_MXFP8_WIDE256_CHAI 0      // (not scored)
#endif
#ifndef LF_MX8_UP_NV4_DN_SM12
#define LF_MX8_UP_NV4_DN_SM12 1      // 1: opt-in --approx=2 MXFP8 Up + NVFP4 DownRes for C=512 on sm_120a
#endif
#if LF_MX8_UP_NV4_DN_SM12 < 0 || LF_MX8_UP_NV4_DN_SM12 > 1
#error "LF_MX8_UP_NV4_DN_SM12 must be 0 or 1"
#endif
#ifndef LF_UP_NV4_ST2_SM12
#define LF_UP_NV4_ST2_SM12 0         // 1: ST=2, nopad, tail-fence skip (32,832 B, 0-BYTE) for mx8WideUpSwigluOutNv4K
#endif
#if LF_UP_NV4_ST2_SM12 != 0 && LF_UP_NV4_ST2_SM12 != 1
#error "LF_UP_NV4_ST2_SM12 must be 0 or 1"
#endif
#ifndef LF_DN_NV4_16W_SM12
#define LF_DN_NV4_16W_SM12 0         // 1: 2x4 ST=2 nopad uint4-RMW (16 w/SM, 0-BYTE) for nvfp4WideDownResK
#endif
#if LF_DN_NV4_16W_SM12 != 0 && LF_DN_NV4_16W_SM12 != 1
#error "LF_DN_NV4_16W_SM12 must be 0 or 1"
#endif
#if LF_DN_NV4_16W_SM12 == 1 && (!LF_MXFP8_WIDE_SM12 || !LF_MX8_UP_NV4_DN_SM12)
#warning "LF_DN_NV4_16W_SM12=1 has no effect unless LF_MXFP8_WIDE_SM12!=0 and LF_MX8_UP_NV4_DN_SM12=1"
#endif
#ifndef LF_MXFP8_WIDE_BM96_SM12
#define LF_MXFP8_WIDE_BM96_SM12 1    // 1: 0-ULP 1-CTA/SM BM=96 NW=12 standalone 1P for C in {256, 320} on sm_120 (>= 4 waves)
#endif
#ifndef LF_GOUT_MX8WIDE_SM12
#define LF_GOUT_MX8WIDE_SM12 1       // 1: 0-ULP L2-resident BM=96 NW=12 fused GridCol Out (mx8go12) + 1P pairTransition (mx8w12) for C in {256, 320} on sm_120
#endif
#ifndef LF_GOUT_MX8WIDE_HEADS_SM12
#define LF_GOUT_MX8WIDE_HEADS_SM12 1 // 1: also fuse NH=16 lnNormHeadsK<256,4> epilogue off L2-hot pair (0-ULP)
#endif
#ifndef LF_MXFP8_WIDE_BM96_384_SM12
#define LF_MXFP8_WIDE_BM96_384_SM12 1 // 1: extend 0-ULP BM=96 NW=12 1P + GoutWide fusion to C=384 (OpenDDE trunk & refiner)
#endif
#if LF_MXFP8_WIDE_SM12
#include "h90_api.h"
#if (LF_MXFP8_WIDE256_SM12 || LF_MXFP8_WIDE320_1P_SM12 || LF_MXFP8_WIDE_BM96_384_SM12) && LF_GOUT_MX8WIDE_SM12
#include <cuda.h>
#endif
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace mx8w12 {
// Dynamic shared-memory budgets (including 512 B runtime base-alignment slack for TMA SWIZZLE_64B):
//   1P_256 (BM=64,  8w, NST=3): 46,256 B (<= 48 KB -> 2 CTAs/SM, 0 scratch VRAM; Protenix-2 I=1024, Chai-1 I=512)
//   1P_384 (BM=64,  8w, NST=3): 54,704 B (1 CTA/SM, 0 scratch VRAM; OpenDDE refiner I <= 768)
//   2P_L2  (128x128, 4w, ST=3): 49,712 B (<= 50,176 B -> 2 CTAs/SM; Mol-1 320/448, OpenDDE trunk 384, IntelliFold-2 512)
#if LF_MXFP8_WIDE256_SM12
inline constexpr size_t SMEM_1P_256 = 46256;
#if LF_MXFP8_WIDE_BM96_SM12 || LF_GOUT_MX8WIDE_SM12
inline constexpr size_t SMEM_BM96_256       = 56864; // BM=96, 6x2=12w, NST=3 (1 CTA/SM, 0 B spills)
inline constexpr size_t SMEM_BM96_256_HEADS = 71456; // + Phase 4 NH=16 lnNormHeadsK<256,4> (disjoint from bars1/bars2)
#endif
#endif
#if LF_MXFP8_WIDE320_1P_SM12
inline constexpr size_t SMEM_1P_320 = 44144;  // BM=48, 3x2=6w (192 th), NST=3 -> <= 50,176 B (2 CTAs/SM, 0 spills, 0 scratch)
#if LF_MXFP8_WIDE_BM96_SM12 || LF_GOUT_MX8WIDE_SM12
inline constexpr size_t SMEM_BM96_320       = 63200; // BM=96, 6x2=12w, NST=3 (1 CTA/SM, 0 B spills)
#endif
#endif
#if LF_MXFP8_WIDE_BM96_384_SM12 && (LF_MXFP8_WIDE_BM96_SM12 || LF_GOUT_MX8WIDE_SM12)
inline constexpr size_t SMEM_BM96_384          = 81824;  // BM=96, 6x2=12w, NST=3, 2-tile bank-free sAcc stash (1 CTA/SM, 0 B spills)
inline constexpr size_t SMEM_BM96_384_GOUT     = 94112;  // FUSE_GOUT=true: 4-tile sAcc stash (-8 regs headroom for CUDA 12.9/13.5 0 B spills)
inline constexpr size_t MIN_ROWS_BM96_384_WIDE = 144000; // n >= 380 for C=384 I > 768 (avoids flat L=300 vs 2P; wins 9-10/10 at L>=400)
#endif
#if (LF_MXFP8_WIDE256_SM12 || LF_MXFP8_WIDE320_1P_SM12 || LF_MXFP8_WIDE_BM96_384_SM12) && (LF_MXFP8_WIDE_BM96_SM12 || LF_GOUT_MX8WIDE_SM12)
inline constexpr size_t MIN_ROWS_BM96       = 90000; // n >= 300: ~5 waves on 188 SMs, clears L=269 short-L crossover
#endif
#if (LF_MXFP8_WIDE256_SM12 || LF_MXFP8_WIDE320_1P_SM12 || LF_MXFP8_WIDE_BM96_384_SM12) && LF_GOUT_MX8WIDE_SM12
inline constexpr size_t MIN_ROWS_GOUT_WIDE  = 90000; // n >= 300: ~5 waves on 188 SMs, safely above L2 crossover
#endif
inline constexpr size_t SMEM_1P_384 = 54704;
inline constexpr size_t SMEM_2P     = 49712;

inline constexpr bool use1P(int C, int I) {
#if LF_MXFP8_WIDE256_SM12
  if (C == 256) return true;
#endif
#if LF_MXFP8_WIDE320_1P_SM12
  if (C == 320) return true;
#endif
  return C == 384 && I <= 768;
}
// C=320's one pass against its two, by the pair rows a call covers. PRO 6000 (188 SMs): two passes win to 250 tokens (62,500 rows), one pass
// from 300 on (90,000 rows -10.1%, 400 tokens -11.8%, 600 -17.0%, 800 to 1,000 -8 to -10%). Not measured below 170 SMs: two passes there.
inline constexpr size_t MIN_ROWS_1P_320 = 72000;
inline constexpr int MIN_SMS_1P_320 = 170;
inline constexpr bool supportedC(int C) {
#if LF_MXFP8_WIDE256_SM12
  if (C == 256) return true;
#endif
  return C == 320 || C == 384 || C == 448 || C == 512;
}
inline constexpr size_t smemFor(int C, int I) {
#if LF_MXFP8_WIDE256_SM12
  if (C == 256) return SMEM_1P_256;
#endif
#if LF_MXFP8_WIDE320_1P_SM12
  if (C == 320) return SMEM_1P_320;
#endif
  return use1P(C, I) ? SMEM_1P_384 : SMEM_2P;
}

// Packed weight sizes (zero K-padding for C=320/448; 2P W2 scales padded to 128-col TMA tile boundary).
inline constexpr size_t w1Bytes1P(int C, int I)  { return (size_t)2 * (size_t)I * (size_t)C; }
inline constexpr size_t sf1Count1P(int C, int I) { return (size_t)(I / 64) * (size_t)(C / 64) * 16u; }
inline constexpr size_t w2Bytes1P(int C, int I)  { return (size_t)C * (size_t)I; }
inline constexpr size_t sf2Count1P(int C, int I) { return (size_t)(I / 64) * (size_t)((C + 127) / 128) * 64u; }

inline constexpr size_t w1Bytes2P(int C, int I)  { return (size_t)2 * (size_t)I * (size_t)C; }
inline constexpr size_t sf1Count2P(int C, int I) { return (size_t)(C / 64) * (size_t)(2 * I); }
inline constexpr size_t w2Bytes2P(int C, int I)  { return (size_t)C * (size_t)I; }
inline constexpr size_t sf2Count2P(int C, int I) { return (size_t)(I / 64) * (size_t)((C + 127) & ~127); }

// Runtime capability probe (never called during CUDA graph capture): verifies sm_120a / sm_121a SASS via
// 32-thread launch-bound probe, resolves cuTensorMapEncodeTiled, and raises dynamic SMEM for all kernels.
// One-pass preparation is per width. The two-pass pair is shared across widths.
inline constexpr int onePassBit(int C) { return 1 << (C / 64); }  // supportedC only
inline constexpr int TWO_PASS_BIT = 1;
LF_SM120_ZERO(int readyMask());
LF_SM120_FALSE(bool ready());  // all compiled variants, for the standalone check

// One-time weight packers with KITE pre-fmaxf !isfinite traps into *ovf.
LF_SM120_ACTION(void pack1P(const half* W1, const half* W2, uint8_t* w1_8, uint4* sf1, uint8_t* w2_8, uint32_t* sf2,
            int C, int I, unsigned* ovf, cudaStream_t stream));
LF_SM120_ACTION(void pack2P(const half* W1, const half* W2, uint8_t* w1_8, uint16_t* sf1, uint8_t* w2_8, uint16_t* sf2,
            int C, int I, unsigned* ovf, cudaStream_t stream));

// Single-pass fused transition (C=384, I<=768; 0 G8 HBM, 0 scratch VRAM; supports dst == x and dst != x).
LF_SM120_FALSE(bool launch1P(const float* x, float* dst, const float* lnScale, const float* lnOffset,
              const uint8_t* w1_8, const uint4* sf1, const uint8_t* w2_8, const uint32_t* sf2,
              size_t rows, int C, int I, unsigned* ovf, cudaStream_t stream));

// L2-chunked 2-pass fused transition (C in {320, 384, 448, 512}, supports dst == x and dst != x).
// Encodes weight TMA descriptors once and reuses scratch TMA descriptors across all full chunks.
LF_SM120_FALSE(bool launch2P(const float* x, float* dst, const float* lnScale, const float* lnOffset,
              const uint8_t* w1_8, const uint16_t* sf1, const uint8_t* w2_8, const uint16_t* sf2,
              uint8_t* X8, uint16_t* sfX, uint8_t* G8, uint16_t* sfG,
              size_t rows, size_t chunkRows, int C, int I, unsigned* ovf, cudaStream_t stream));

#if LF_MX8_UP_NV4_DN_SM12
LF_SM120_FALSE(bool up8dn4Ready());
LF_SM120_FALSE(bool packUp8Dn4(const half* W2, uint8_t* w2_4, uint32_t* sf2,
                float* dScale, unsigned* amaxBits, int C, int I,
                unsigned* ovf, cudaStream_t stream));
LF_SM120_FALSE(bool launchUp8Dn4(const float* x, float* dst, const float* lnScale, const float* lnOffset,
                  const uint8_t* w1_8, const uint16_t* sf1_8,
                  const uint8_t* w2_4, const uint32_t* sf2_4, const float* dScale,
                  uint8_t* X8, uint16_t* sfX8, uint8_t* G4, uint32_t* sfG4,
                  size_t rows, size_t chunkRows, int C, int I, unsigned* ovf, cudaStream_t stream,
                  cudaError_t* launchErr = nullptr));
#endif

#if (LF_MXFP8_WIDE256_SM12 || LF_MXFP8_WIDE320_1P_SM12 || LF_MXFP8_WIDE_BM96_384_SM12) && (LF_MXFP8_WIDE_BM96_SM12 || LF_GOUT_MX8WIDE_SM12)
// Per-device SMEM + SASS readiness bitmask for BM=96 NW=12 kernels on sm_120 (call outside CUDA Graph capture):
//   bit 0: C=256 standalone 1P, bit 1: C=256 fused Gout (+ heads if LF_GOUT_MX8WIDE_HEADS_SM12),
//   bit 2: C=320 standalone 1P, bit 3: C=320 fused Gout,
//   bit 4: C=384 standalone 1P, bit 5: C=384 fused Gout (when LF_MXFP8_WIDE_BM96_384_SM12=1).
inline constexpr int BM96_1P_256_BIT   = 1 << 0;
inline constexpr int BM96_GOUT_256_BIT = 1 << 1;
inline constexpr int BM96_1P_320_BIT   = 1 << 2;
inline constexpr int BM96_GOUT_320_BIT = 1 << 3;
#if LF_MXFP8_WIDE_BM96_384_SM12
inline constexpr int BM96_1P_384_BIT   = 1 << 4;
inline constexpr int BM96_GOUT_384_BIT = 1 << 5;
#endif
LF_SM120_ZERO(int readyBM96Mask());
#endif
#if (LF_MXFP8_WIDE256_SM12 || LF_MXFP8_WIDE320_1P_SM12 || LF_MXFP8_WIDE_BM96_384_SM12) && LF_MXFP8_WIDE_BM96_SM12
// 0-ULP 1-CTA/SM BM=96 NW=12 standalone 1P pairTransition for C in {256, 320} (+ C=384 under BM96_384; supports dst == x and dst != x).
LF_SM120_FALSE(bool launch1PBM96(const float* x, float* dst, const float* lnScale, const float* lnOffset,
                  const uint8_t* w1_8, const uint4* sf1, const uint8_t* w2_8, const uint32_t* sf2,
                  size_t rows, int C, int I, unsigned* ovf, cudaStream_t stream));
#endif
#if (LF_MXFP8_WIDE256_SM12 || LF_MXFP8_WIDE320_1P_SM12 || LF_MXFP8_WIDE_BM96_384_SM12) && LF_GOUT_MX8WIDE_SM12
// 0-ULP L2-resident BM=96 NW=12 fused contiguous GridCol Out (mx8go12) + 1P pairTransition (mx8w12)
// for C in {256, 320} (+ C=384 under BM96_384; + optional NH=16 lnNormHeadsK<256,4> epilogue when C == 256).
LF_SM120_FALSE(bool launchGoutWide(int C, const CUtensorMap* tmWout, const uint4* sfWout,
                    const uint8_t* w1_8, const uint4* sf1, const uint8_t* w2_8, const uint32_t* sf2,
                    const void* g16, void* pair, const float* lnScale, const float* lnOffset,
                    size_t rows, int I, unsigned* ovf, cudaStream_t stream,
                    const float* hScale = nullptr, const float* hOffset = nullptr,
                    const half* hW = nullptr, float* hOut = nullptr));
#endif
}  // namespace mx8w12
#endif
