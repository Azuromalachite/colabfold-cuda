// mx8grid12.h - GeForce/Spark Blackwell (sm_120a / sm_121a) MXFP8 (kind::mxf8f6f4, e4m3 + ue8m0/32, native f32 accum)
// L2-chunked 2-pass wide gridAttention input projection (gridIn: fused BF16 LN+quant or half act quant -> half qkvgOut
// with optional fused gateBias) and strided chunked column output projection (gridOut trOutChunk: BF16 g16 -> BF16 pair +=).
// Separate translation unit (mx8grid12_tu.cu) so af3.cu's unit is untouched and --define=LF_MXFP8_GRID_SM12=0 restores
// base pure-SASS 100% bit-exact.
//
// Scope control:
//   -DLF_MXFP8_GRID_SM12=0 : compiled out (pure-SASS SHA-256 bit-exact opt-out)
//   -DLF_MXFP8_GRID_SM12=1 : active on sm_120a / sm_121a in `default` and `--fp8 --approx` (fp8Tensor()) for wide
//                            C >= LF_MXFP8_GRID_MIN_C (default 256); excludes confidence.* / ddeConfidence.*,
//                            C=128, --no-fp8*, --f32, and non-sm_120a/121a cards 100% untouched.
#pragma once
#include "fg2r64_sm12_flags.h"
#include "wide_f8_sm12.h"
#include "mpfa12.h"  // LF_MXFP8_GRID_SM12 and its optional MPFA producer.
#ifndef LF_MXFP8_GRID_MIN_C
#define LF_MXFP8_GRID_MIN_C 256
#endif
#ifndef LF_MXFP8_GRID_BIAS_SM12
#define LF_MXFP8_GRID_BIAS_SM12 1
#endif
#ifndef LF_MXFP8_GRID_1P256_SM12
#define LF_MXFP8_GRID_1P256_SM12 1  // 1: single-pass zero-scratch C=256 gridIn (0-ULP bit-exact to 2-pass mx8g12<256>)
#endif
#ifndef LF_MXFP8_GRID_1PWIDE_SM12
#define LF_MXFP8_GRID_1PWIDE_SM12 0 // 1: single-pass zero-scratch C in {320, 384} gridIn (0-ULP bit-exact to 2-pass mx8g12)
#endif
#ifndef LF_MXFP8_GRID_1PBIG_SM12
#define LF_MXFP8_GRID_1PBIG_SM12 1  // 1: 1-CTA/SM BN=128 single-pass zero-scratch C in {320, 384, 512} gridIn (+ fused bias <=8h)
#endif
#ifndef LF_MXFP8_GRID_1PBIG_EXT_SM12
#define LF_MXFP8_GRID_1PBIG_EXT_SM12 0  // 1: extend 1PBIG to heads 9..16 (Mol-1 C=320 10h, C=384 <=12h, C=512 <=16h) & sm_121
#endif
#ifndef LF_MXFP8_GRID_1PBIG_448_SM12
#define LF_MXFP8_GRID_1PBIG_448_SM12 0  // 1: also route C=448 (BM=128/160) to 1PBIG under 1PBIG_EXT (off: 2-pass wins by 49 ms on PRO 6000 Mol-1 1000t)
#endif
#ifndef LF_MXFP8_GRID_1PBIG_H12_MIN_N
#define LF_MXFP8_GRID_1PBIG_H12_MIN_N 400  // BM=192 wave-tail guard for C in {320, 384} when heads > 8 (avoids 3.1-wave L=336 regression; wins 10/10 at L>=400)
#endif
#ifndef LF_GI4_NW8_ST2_SM12
#define LF_GI4_NW8_ST2_SM12 0  // 1: ST=2, NW=8 (16 w/SM, 32,832 B, REG:128, 0-BYTE) for mx8GridInMpfa512Nv4St3K
#endif
#if LF_GI4_NW8_ST2_SM12 != 0 && LF_GI4_NW8_ST2_SM12 != 1
#error "LF_GI4_NW8_ST2_SM12 must be 0 or 1"
#endif
#ifndef LF_MXFP8_GRID_1PBIG_448_BIG_MIN_N
#define LF_MXFP8_GRID_1PBIG_448_BIG_MIN_N 600  // BM=128 -> BM=160 crossover for C=448 (when LF_MXFP8_GRID_1PBIG_448_SM12=1)
#endif
#if LF_MXFP8_GRID_SM12
#include "h90_api.h"
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

// The attention path also needs LF_MOL1_F8L128_SM12, LF_FG2RL2_RR4_SM12
// and LF_MXFP8_GRID_1PBIG_EXT_SM12. Hold those fixed across comparisons.
// The two DDE widths also require their own LF_DDE_UNLOCK_SM12 bits.
#ifndef LF_WIDE_F8L128_SM12
#define LF_WIDE_F8L128_SM12 0  // bitmask: bit 0 = C=256, bit 1 = C=384, bit 2 = C=512 (7 = all three)
#endif
#if LF_WIDE_F8L128_SM12 < 0 || LF_WIDE_F8L128_SM12 > 7
#error "LF_WIDE_F8L128_SM12 must be in [0, 7]"
#endif
#ifndef LF_MOL1_F8L128_SM12
#define LF_MOL1_F8L128_SM12 0
#endif
#if LF_MOL1_F8L128_SM12 != 0 && LF_MOL1_F8L128_SM12 != 1
#error "LF_MOL1_F8L128_SM12 must be 0 or 1"
#endif
#ifndef LF_MOL1_F8L128_VT8_SM12
#define LF_MOL1_F8L128_VT8_SM12 0
#endif
#if LF_MOL1_F8L128_VT8_SM12 != 0 && LF_MOL1_F8L128_VT8_SM12 != 1
#error "LF_MOL1_F8L128_VT8_SM12 must be 0 or 1"
#endif
#ifndef LF_MOL1_F8L128_VT8_PAD16_SM12
#define LF_MOL1_F8L128_VT8_PAD16_SM12 0  // 1: virtual row stride n16=ceil_16(n) for (n&15)!=0 when vt8Out!=nullptr (0 split slots, 0-BYTE)
#endif
#if LF_MOL1_F8L128_VT8_PAD16_SM12 != 0 && LF_MOL1_F8L128_VT8_PAD16_SM12 != 1
#error "LF_MOL1_F8L128_VT8_PAD16_SM12 must be 0 or 1"
#endif
namespace mx8g12 {
#if LF_MOL1_F8L128_SM12
struct F8Out {
  uint8_t* q8 = nullptr;
  uint8_t* k8 = nullptr;
  uint8_t* v8 = nullptr;
#if LF_MOL1_F8L128_VT8_SM12
  uint8_t* vt8 = nullptr;
  int nk = 0;
#endif
  half* g16 = nullptr;
  float qScale8 = 1.f;
};
#endif
constexpr uint32_t A_BYTES = 128u * 64u;
constexpr uint32_t B_BYTES = 128u * 64u;
constexpr uint32_t STG_BYTES = A_BYTES + B_BYTES;
constexpr size_t SMEM = 512u + (size_t)3 * STG_BYTES + 6u * 8u;  // 49,712 B <= 50,176 B -> 2 CTAs/SM
#if LF_MXFP8_GRID_1P256_SM12
// Single-pass C=256 (BM=128, BN=64, 4-stage TMA ring + 32 KB SWIZZLE_64B sX + 8 mbarriers; register-shuffle epilogue).
// Prologue overlays sSfX (1 KB) + sB (<= 2 KB) onto stage 3 before stage 3 is issued.
constexpr size_t SMEM_1P256 = 512u + (size_t)4 * (64u * 64u) + (size_t)4 * (128u * 64u) + 8u * 8u;  // 49,728 B <= 50,176 B -> 2 CTAs/SM
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12
// Single-pass C=320 (BM=96, BN=64, 6w, 4-stage TMA ring + 30 KB SWIZZLE_64B sX + 8 mbarriers) and
// C=384 (BM=96, BN=64, 6w, 3-stage TMA ring + 36 KB SWIZZLE_64B sX + 6 mbarriers); both <= 50,176 B -> 2 CTAs/SM.
constexpr size_t SMEM_1P320 = 512u + (size_t)4 * (64u * 64u) + (size_t)5 * (96u * 64u) + 8u * 8u;   // 47,680 B <= 50,176 B -> 2 CTAs/SM
constexpr size_t SMEM_1P384 = 512u + (size_t)3 * (64u * 64u) + (size_t)6 * (96u * 64u) + 6u * 8u;   // 49,712 B <= 50,176 B -> 2 CTAs/SM
inline constexpr size_t smem1PWide(int C) { return C == 320 ? SMEM_1P320 : SMEM_1P384; }
#endif
#if LF_MXFP8_GRID_1PBIG_SM12
// 1-CTA/SM BN=128 single-pass wide gridIn (reuses 128-row tmW; 3-stage TMA ring; sSfX + sB <= 5.4 KB overlay stage 2):
//   C=320: BM=192, BN=128, 3x4=12w, ST=3 -> 86,576 B <= 101,376 B (0 B spills, 162 regs)
//   C=384: BM=192, BN=128, 3x4=12w, ST=3 -> 98,864 B <= 101,376 B (0 B spills, 162 regs)
//   C=512: BM=128, BN=128, 4x4=16w, ST=3 -> 90,672 B <= 101,376 B (0 B spills, 128 regs)
constexpr size_t SMEM_1PBIG_320 = 512u + (size_t)3 * (128u * 64u) + (size_t)5 * (192u * 64u) + 6u * 8u;
constexpr size_t SMEM_1PBIG_384 = 512u + (size_t)3 * (128u * 64u) + (size_t)6 * (192u * 64u) + 6u * 8u;
constexpr size_t SMEM_1PBIG_512 = 512u + (size_t)3 * (128u * 64u) + (size_t)8 * (128u * 64u) + 6u * 8u;
#if LF_MXFP8_GRID_1PBIG_EXT_SM12
static_assert(LF_MXFP8_GRID_1PBIG_H12_MIN_N >= 0, "LF_MXFP8_GRID_1PBIG_H12_MIN_N must be non-negative");
#if LF_MXFP8_GRID_1PBIG_448_SM12
static_assert(LF_MXFP8_GRID_1PBIG_448_BIG_MIN_N >= 0, "LF_MXFP8_GRID_1PBIG_448_BIG_MIN_N must be non-negative");
// C=448: BM=128 (4x4=16w, ST=3) -> 82,480 B SMEM; BM=160 (5x4=20w, ST=3) -> 96,816 B SMEM (both 0 B spills, <= 101,376 B)
constexpr size_t SMEM_1PBIG_448_128 = 512u + (size_t)3 * (128u * 64u) + (size_t)7 * (128u * 64u) + 6u * 8u;
constexpr size_t SMEM_1PBIG_448_160 = 512u + (size_t)3 * (128u * 64u) + (size_t)7 * (160u * 64u) + 6u * 8u;
inline constexpr size_t smem1PBig448(bool big160) { return big160 ? SMEM_1PBIG_448_160 : SMEM_1PBIG_448_128; }
#endif
#endif
inline constexpr size_t smem1PBig(int C) {
#if LF_WIDE_F8L128_SM12 & 1
  if (C == 256) return LF_MOL1_F8L128_VT8_SM12 ? 87296u : 74288u;
#endif
#if LF_MXFP8_GRID_1PBIG_EXT_SM12 && LF_MXFP8_GRID_1PBIG_448_SM12
  if (C == 448) return SMEM_1PBIG_448_128;
#endif
  return C == 320 ? SMEM_1PBIG_320 : (C == 384 ? SMEM_1PBIG_384 : SMEM_1PBIG_512);
}
#endif

// Returns true iff this binary carries sm_120a or sm_121a SASS (verified via runtime probe launch-bound == 32),
// resolves cuTensorMapEncodeTiled, and raises dynamic SMEM for all wide mx8GridInGemm2PK / mx8GridOutGemm2PK kernels.
LF_SM120_FALSE(bool ready());

// Encodes a 2D SWIZZLE_64B TMA descriptor for packed weight tensor w8 [((N+127)/128)*128, K].
LF_SM120_FALSE(bool encodeWeightMap(CUtensorMap* out, const uint8_t* w8, int K, int N));
#if LF_MXFP8_GRID_1P256_SM12 || LF_MXFP8_GRID_1PWIDE_SM12
// Encodes a 64-row-box 2D SWIZZLE_64B TMA descriptor for single-pass C in {256, 320, 384} gridIn over the same packed w8.
LF_SM120_FALSE(bool encodeWeightMap64(CUtensorMap* out, const uint8_t* w8, int K, int N));
#endif

// Packs row-major half W[K, N] -> MXFP8 w8[NT*128, K] + sfW[NT, K/64, 128] uint16.
// Zero-pads columns >= N when N is not a multiple of 128. Elementwise !isfinite check traps into *ovf.
LF_SM120_ACTION(void packWeights(const half* W, uint8_t* w8, uint16_t* sfW, int K, int N, unsigned* ovf, cudaStream_t stream));
#if LF_CHAI_QK32_SM12 && LF_FG2R64_SM12
// Chai-1: read a factored [256,1024] matrix, pack only the live 768 output columns.
LF_SM120_ACTION(void packWeightsQk32(const half* W, uint8_t* w8, uint16_t* sfW, unsigned* ovf, cudaStream_t stream));
#endif
#if LF_MPFA12_SM12
LF_SM120_FALSE(bool nv4GiReady(cudaStream_t stream));
LF_SM120_FALSE(bool encodeWeightMapNv4(CUtensorMap* out, const uint8_t* w4));
LF_SM120_FALSE(bool packWeightsNv4(const half* W, uint8_t* w4, uint32_t* sfW4, float* dScale, unsigned* amaxBits,
                    unsigned* ovf, cudaStream_t stream));
#endif

// Launches L2-chunked 2-pass MXFP8 wide gridIn from already-normed half act[prs, C] -> half qkvgOut[prs, N]
// (+ optional fused gateBias[Wd] on columns [3*Wd, 4*Wd)). Pre-encodes full+tail TMA maps before launching any chunk.
LF_SM120_FALSE(bool launchGridInAct(int C, const half* act, const CUtensorMap* tmW, const uint16_t* sfW,
                     const float* gateBias, half* qkvgOut, uint8_t* x8, uint16_t* sfX,
                     size_t prs, int N, int Wd, int rChunk, unsigned* ovf, cudaStream_t stream));

// Launches L2-chunked 2-pass MXFP8 wide gridIn directly from P16 (BF16) pair (fused FP32 LayerNorm + KITE check +
// per-32 UE8M0 quant -> TMA GEMM -> half qkvgOut[rows*n, N] + optional fused gateBias[Wd]).
// TR=false reads pair[(r0*n + q)*C]; TR=true reads transposed pair[((q%n)*n + r0 + q/n)*C].
LF_SM120_FALSE(bool launchGridInPair(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                      const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                      uint8_t* x8, uint16_t* sfX, int n, size_t r0, size_t rows, int N, int Wd, int rChunk,
                      unsigned* ovf, cudaStream_t stream));
#if LF_MXFP8_GRID_1P256_SM12
// Single-pass zero-scratch C=256 wide gridIn directly from P16 pair (0-ULP bit-exact to launchGridInPair<256>).
LF_SM120_FALSE(bool launchGridInPair1P256(bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                           const CUtensorMap* tmW64, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                           int n, size_t r0, size_t rows, int N, int Wd, unsigned* ovf, cudaStream_t stream));
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12
// Single-pass zero-scratch C in {320, 384} wide gridIn directly from P16 pair (0-ULP bit-exact to launchGridInPair<C>).
LF_SM120_FALSE(bool launchGridInPair1PWide(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                            const CUtensorMap* tmW64, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                            int n, size_t r0, size_t rows, int N, int Wd, unsigned* ovf, cudaStream_t stream));
#endif
#if LF_MXFP8_GRID_1PBIG_SM12
// 1-CTA/SM BN=128 single-pass zero-scratch C in {320, 384, 512} wide gridIn (0-ULP bit-exact to launchGridInPair<C>).
LF_SM120_FALSE(bool launchGridInPair1PBig(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                           const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                           int n, size_t r0, size_t rows, int N, int Wd, unsigned* ovf, cudaStream_t stream));
#endif

// Launches L2-chunked 2-pass MXFP8 wide gridOut for strided chunked column direction (trOutChunk):
// reads contiguous P16 g16[rows*n, Wd] and accumulates FP32 product + P16 residual into
// pairP16[((q/rows)*n + r0 + (q%rows))*C]. Replaces cuBLAS linearStrided wmma_bf16_32x32 fallback.
LF_SM120_FALSE(bool launchGridOutTrChunk(int Wd, const void* g16P16, const CUtensorMap* tmW, const uint16_t* sfW,
                          void* pairP16, uint8_t* x8, uint16_t* sfX, int C, int n, size_t r0, size_t rows,
                          int rChunk, unsigned* ovf, cudaStream_t stream));

#if LF_MXFP8_GRID_BIAS_SM12
// Packs row-major half Wb[C, heads] -> transposed half WbT[hPad, C] (rows >= heads zeroed, hPad in {4, 8, 12, 16}).
LF_SM120_ACTION(void packBiasWeights(const half* Wb, half* wbT, int C, int heads, int hPad, unsigned* ovf, cudaStream_t stream));

// Fused wide gridIn from BF16 pair (whole-pair R == n): computes exact FP32-accum bias alongside MXFP8 x8/sfX
// in a single pair read, then runs mx8GridInGemm2PK. Eliminates the separate lnNormHeadsK pass over pair.
LF_SM120_FALSE(bool launchGridInPairBias(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                          const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                          const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                          uint8_t* x8, uint16_t* sfX, int n, int N, int Wd, int rChunk,
                          unsigned* ovf, cudaStream_t stream));
#if LF_MXFP8_GRID_1P256_SM12
// Single-pass zero-scratch C=256 wide gridIn + fused exact FP32-accum pair bias (heads <= 8, 0-ULP bit-exact).
LF_SM120_FALSE(bool launchGridInPairBias1P256(bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                               const CUtensorMap* tmW64, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                               const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                               int n, int N, int Wd, unsigned* ovf, cudaStream_t stream));
#endif
#if LF_MXFP8_GRID_1PWIDE_SM12
// Single-pass zero-scratch C in {320, 384} wide gridIn + fused exact FP32-accum pair bias (heads <= 8, 0-ULP bit-exact).
LF_SM120_FALSE(bool launchGridInPairBias1PWide(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                                const CUtensorMap* tmW64, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                                const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                                int n, int N, int Wd, unsigned* ovf, cudaStream_t stream));
#endif
#if LF_MXFP8_GRID_1PBIG_SM12
// 1-CTA/SM BN=128 single-pass zero-scratch C in {320, 384, 512} wide gridIn + fused exact pair bias (heads <= 8, 0-ULP).
LF_SM120_FALSE(bool launchGridInPairBias1PBig(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                               const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, half* qkvgOut,
                               const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                               int n, int N, int Wd, unsigned* ovf, cudaStream_t stream));
#endif
#endif
#if LF_MOL1_F8L128_SM12 && LF_MXFP8_GRID_1PBIG_SM12 && LF_MXFP8_GRID_1PBIG_EXT_SM12
LF_SM120_FALSE(bool launchGridInPair1PBigF8(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                             const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, const F8Out& f8,
                             int n, size_t r0, size_t rows, int N, int Wd, unsigned* ovf, cudaStream_t stream));
#if LF_MXFP8_GRID_BIAS_SM12
LF_SM120_FALSE(bool launchGridInPairBias1PBigF8(int C, bool tr, const void* pairP16, const float* lnScale, const float* lnOffset,
                                 const CUtensorMap* tmW, const uint16_t* sfW, const float* gateBias, const F8Out& f8,
                                 const half* wbT, half* biasOut, int heads, int biasStride, bool biasSwap, float biasScale,
                                 int n, int N, int Wd, unsigned* ovf, cudaStream_t stream));
#endif
#endif
}  // namespace mx8g12
#endif
