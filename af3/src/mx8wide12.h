// mx8wide12.h - GeForce/Spark Blackwell (sm_120a / sm_121a) MXFP8 (kind::mxf8f6f4, e4m3 + ue8m0/32, native f32 accum)
// wide-model pair transitions (C in {320, 384, 448, 512}, I > 0 && I % 64 == 0: Mol-1, OpenDDE, IntelliFold-2).
// Separate translation unit (mx8wide12_tu.cu) so af3.cu's unit is untouched and --define=LF_MXFP8_WIDE_SM12=0 restores
// stock origin/faster SASS 100% bit-exact. C <= 256 (Chai-1, Protenix-2, OpenBind-0, Boltz-2, RF3) stays untouched.
//
// Scope control (-DLF_MXFP8_WIDE_SM12=<mode>):
//   0 : compiled out (default until it is scored on FoldBench: it changes the arithmetic of default runs)
//   1 : active in BOTH `default` (--fp8) AND `--fp8 --approx` on sm_120a / sm_121a
//   2 : active ONLY in `--fp8 --approx` (keeps `default` bit-exact)
#pragma once
#ifndef LF_MXFP8_WIDE_SM12
#define LF_MXFP8_WIDE_SM12 1      // (FoldBench, RTX PRO 6000, default mode, two seeds: on for the four models that passed, MXFP8_WIDE_MODEL)
#endif
#if LF_MXFP8_WIDE_SM12
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace mx8w12 {
// Dynamic shared-memory budgets (including 512 B runtime base-alignment slack for TMA SWIZZLE_64B):
//   1P_384 (BM=64,  8w, NST=3): 54,704 B (1 CTA/SM, 0 scratch VRAM; OpenDDE refiner I <= 768)
//   2P_L2  (128x128, 4w, ST=3): 49,712 B (<= 50,176 B -> 2 CTAs/SM; Mol-1 320/448, OpenDDE trunk 384, IntelliFold-2 512)
inline constexpr size_t SMEM_1P_384 = 54704;
inline constexpr size_t SMEM_2P     = 49712;

inline constexpr bool use1P(int C, int I) {
  return C == 384 && I <= 768;
}
inline constexpr bool supportedC(int C) {
  return C == 320 || C == 384 || C == 448 || C == 512;
}
inline constexpr size_t smemFor(int C, int I) {
  return use1P(C, I) ? SMEM_1P_384 : SMEM_2P;
}

// Packed weight sizes (zero K-padding for C=320/448; 2P W2 scales padded to 128-col TMA tile boundary).
inline constexpr size_t w1Bytes1P(int C, int I)  { return (size_t)2 * (size_t)I * (size_t)C; }
inline constexpr size_t sf1Count1P(int C, int I) { return (size_t)(I / 64) * (size_t)(C / 64) * 16u; }
inline constexpr size_t w2Bytes1P(int C, int I)  { return (size_t)C * (size_t)I; }
inline constexpr size_t sf2Count1P(int C, int I) { return (size_t)(I / 64) * (size_t)(C / 128) * 64u; }

inline constexpr size_t w1Bytes2P(int C, int I)  { return (size_t)2 * (size_t)I * (size_t)C; }
inline constexpr size_t sf1Count2P(int C, int I) { return (size_t)(C / 64) * (size_t)(2 * I); }
inline constexpr size_t w2Bytes2P(int C, int I)  { return (size_t)C * (size_t)I; }
inline constexpr size_t sf2Count2P(int C, int I) { return (size_t)(I / 64) * (size_t)((C + 127) & ~127); }

// Runtime capability probe (never called during CUDA graph capture): verifies sm_120a / sm_121a SASS via
// 32-thread launch-bound probe, resolves cuTensorMapEncodeTiled, and raises dynamic SMEM for all kernels.
bool ready();

// One-time weight packers with KITE pre-fmaxf !isfinite traps into *ovf.
void pack1P(const half* W1, const half* W2, uint8_t* w1_8, uint4* sf1, uint8_t* w2_8, uint32_t* sf2,
            int C, int I, unsigned* ovf, cudaStream_t stream);
void pack2P(const half* W1, const half* W2, uint8_t* w1_8, uint16_t* sf1, uint8_t* w2_8, uint16_t* sf2,
            int C, int I, unsigned* ovf, cudaStream_t stream);

// Single-pass fused transition (C=384, I<=768; 0 G8 HBM, 0 scratch VRAM; supports dst == x and dst != x).
bool launch1P(const float* x, float* dst, const float* lnScale, const float* lnOffset,
              const uint8_t* w1_8, const uint4* sf1, const uint8_t* w2_8, const uint32_t* sf2,
              size_t rows, int C, int I, unsigned* ovf, cudaStream_t stream);

// L2-chunked 2-pass fused transition (C in {320, 384, 448, 512}, supports dst == x and dst != x).
// Encodes weight TMA descriptors once and reuses scratch TMA descriptors across all full chunks.
bool launch2P(const float* x, float* dst, const float* lnScale, const float* lnOffset,
              const uint8_t* w1_8, const uint16_t* sf1, const uint8_t* w2_8, const uint16_t* sf2,
              uint8_t* X8, uint16_t* sfX, uint8_t* G8, uint16_t* sfG,
              size_t rows, size_t chunkRows, int C, int I, unsigned* ovf, cudaStream_t stream);
}  // namespace mx8w12
#endif
