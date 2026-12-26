// mx8hyb12.h - Blackwell (sm_120a / sm_121a) zero-scratch single-pass Hybrid Pair Transition:
//   x += SwiGLU(LN(x) * W1) * W2   (supports both in-place dst==x and parallel dst!=x)
//   - W1 (C -> 2*I, 2/3 FLOPs): native Blackwell MXFP8 (kind::mxf8f6f4, e4m3 + ue8m0/32, 4x rate, FP32 accum)
//   - W2 (I -> C,   1/3 FLOPs):
//       * default: exact BF16->FP32 HMMA (full FP32 exponent range; eliminates 10^6x SwiGLU W2 collapse)
//       * --approx on GeForce sm_120a (C=256): guarded 2x-rate FP16->FP16 HMMA (0.125x/8x + raw 0x7C00 trap)
// Separate translation unit (mx8hyb12_tu.cu) so af3.cu stays clean and -DLF_MX8_HYBTRANS12=0 gives 0-diff SASS.
//
// Scope control:
//   -DLF_MX8_HYBTRANS12=0 : compiled out (default until FoldBench passes; 0-diff pure-SASS revert)
//   -DLF_MX8_HYBTRANS12=1 : active in `default` (C=128, C=256 I>=1024) and `--approx` (C=256 I>=1024)
//   -DLF_MX8_HYBTRANS12=2 : active ONLY in `--approx` (C=256 I>=1024; keeps `default` 100% bit-exact)
#pragma once
#ifndef LF_MX8_HYBTRANS12
#define LF_MX8_HYBTRANS12 0
#endif
#if LF_MX8_HYBTRANS12
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace mx8hyb12 {

// C=128 single-pass hybrid (BM=128, 8w, NC=32, NST=3 -> 49,152 B <= 48 KB = 2 CTAs/SM = 16w/SM)
constexpr int C128 = 128;
constexpr int NC128 = 32;
constexpr size_t STG128_BYTES = 16384;     // W1a(4096) + W1b(4096) + W2_BF16(8192)
constexpr size_t SMEM128_BYTES = 49152;    // 3 * 16384 B

// C=256 single-pass hybrid V2 (BM=64, 4x2=8w, NC=16, NST=3 -> 43,520 B <= 48 KB = 2 CTAs/SM = 16w/SM)
constexpr int C256 = 256;
constexpr int NC256 = 16;
constexpr size_t SLOT256_BYTES = 8192;     // slot 2j: W1a(4096)+W1b(4096); slot 2j+1: W2(8192)
constexpr size_t SMEM256_BYTES = 43520;    // 3*8192 + 64*256 + 64*32 + 64*8

inline size_t imgBytes128(int I) { return (size_t)(I / NC128) * STG128_BYTES; }
inline size_t sfBytes128(int I)  { return (size_t)(I / NC128) * 64u * sizeof(uint32_t); }
inline size_t imgBytes256(int I) { return (size_t)(I / NC256) * 2u * SLOT256_BYTES; }
inline size_t sfBytes256(int I)  { return (size_t)(I / NC256) * 32u * sizeof(uint2); }

// Returns true iff this binary carries sm_120a / sm_121a SASS for mx8hyb12 kernels (probe launch_bounds==32)
// and dynamic SMEM attributes were raised cleanly. Called once outside graph capture.
bool ready();

// One-time weight packers (W2 packed directly from FP32 -> BF16/FP16 to avoid double-rounding; KITE pre-fmaxf !isfinite traps to *ovf).
void packWeights128(const half* W1, const float* W2, uint8_t* img, uint32_t* sfW1,
                    int I, unsigned* ovf, cudaStream_t stream);
void packWeights256(bool w2H16, const half* W1, const float* W2, uint8_t* img, uint2* sfW1,
                    int I, unsigned* ovf, cudaStream_t stream);

// Single-pass zero-scratch pair transitions (PAIR16 storage: P16 = BF16 or FP16 via pair16.h).
// Supports dst == x (in-place) and dst != x (out-of-place). Traps non-finite / H16 / FP16-pair overflow to *ovf.
void launch128(const void* x, void* dst, const float* lnScale, const float* lnOffset,
               const uint8_t* wimg, const uint32_t* sfW1,
               size_t rows, int I, unsigned* ovf, cudaStream_t stream);
void launch256(bool w2H16, const void* x, void* dst, const float* lnScale, const float* lnOffset,
               const uint8_t* wimg, const uint2* sfW1,
               size_t rows, int I, unsigned* ovf, cudaStream_t stream);

}  // namespace mx8hyb12
#endif
