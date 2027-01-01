// mx8diff2_12.h - Blackwell (sm_120a / sm_121a) Multi-CTA <= 49.7 KB MXFP8 Diffusion Suite.
// Replaces single-CTA 99.4 KB mx8diff12 kernels with 2-CTA/SM (<= 49.7 KB, 0 spills, 216/148 regs)
// TMA MXFP8 GEMMs (128x128 ST3 + 64x128 ST3 when tiles128 < SMs), 2-CTA Fused 2-way Up+SwiGLU+Quant
// (U2_128x128_ST3), and 128-bit vectorized quantizer across 6 non-up-gated diffusion models (OpenBind-0,
// RosettaFold-3 incl. noResidual, OpenDDE/OpenDDE-v2, Mol-1, Protenix-2, IntelliFold-2) on both
// sm_120a (RTX 5090 / PRO 6000 / PRO 4000) and sm_121a (Spark GB10).
//
// Strictly excludes Chai-1 (!DENOISER16), HelixFold-3 (!seqIndexRope && !confidence.hf3), Boltz-2
// (!anyUp — stays bit-exact on stock FoldBench-cleared mx8diff12 for affinity-head precision),
// --no-fp8, --no-fp8 --approx and --f32. Hybrid QKV keeps Q+K in FP16 with FP32 sums.
// --fp8 --approx: OpenBind-0 alone (LF_MX8DF2_APPROX_SM12).
//
// Compile-time scope bitmask (-DLF_MXFP8_DIFF2_SM12=<mask>):
//   0 : compiled out
//   Under 114 SMs only bit 1 runs: on an RTX PRO 4000 (70 SMs) bit 0 is level with #476's kernels and bit 2 slower (POKO).
//   bit 0 (1): 2-CTA Fused 2-way FFW (Up+SwiGLU+Quant + Down, !up, incl. RF3 noResidual)
//   bit 1 (2): 2-CTA Attention OutProj (Transition2)
//   bit 2 (4): 2-CTA Hybrid QKVg (exact FP16-F32 Q+K + MXFP8 V+G)
//   7 (1|2|4): full suite (SwiGLU2 FFW + OutProj + Hybrid QKVg)
#pragma once
#ifndef LF_MXFP8_DIFF2_SM12
#define LF_MXFP8_DIFF2_SM12 7      // (FoldBench, all six models: FASTER.md)
#endif
#ifndef LF_DT_TILES12
#define LF_DT_TILES12 1      // (mx8diff12.h) 0: launchGemm's 64 x 128 and 128 x 128 tiles alone
#endif
#ifndef LF_MX8DF2_DOWN96_SM12
#define LF_MX8DF2_DOWN96_SM12 1   // 1: use 128x96 on sms >= 170 Down (1536 -> 768) when tiles128 > sms && tiles96 < 2*sms
#endif
#ifndef LF_MX8DF2_UP160_SM12
#define LF_MX8DF2_UP160_SM12 1    // 1: 2-CTA BM=160 ST=2 UpSwiglu2 on sms >= 170 when it reduces 2-CTA/SM full waves
#endif
#ifndef LF_MX8DF2_WAVES_SM12
#define LF_MX8DF2_WAVES_SM12 1    // 1: 4-tile wave-cost selector (64x128, 128x128, 96x96, 128x96) on sms >= 170 Out/V+G/Down
#endif
#ifndef LF_MX8DF2_SHORT_SM12
#define LF_MX8DF2_SHORT_SM12 1    // 1: 80x64 K128 ST2 + 64x96/64x128 wave-cost GEMM, UpSwiglu2 BM=96/128/160 wave-cost, QKVg graph fork; 0: stock
#endif
#ifndef LF_MX8DF2_1P_SM12
// (off: alone it is a third faster, but in a fold's replayed steps it is not: RTX PRO 6000, five samples, the diffusion stage +2.2% at 400 tokens
//  and +0.8% at 1,000 for Protenix-2, +2.3% at 400 for Mol-1)
#define LF_MX8DF2_1P_SM12 0       // 1: 2-CTA single-pass zero-scratch half->MXFP8 GEMM on sms >= 170 when tiles64 <= 2*sms
#endif
#ifndef LF_MX8DF2_APPROX_SM12
#define LF_MX8DF2_APPROX_SM12 1  // 1: >=114 SMs, 2: also projections on smaller SM120/121 cards (OpenBind-0: FoldBench on an RTX 5090, FASTER.md)
#endif
#ifndef LF_MX8DF2_APPROX_ALL_SM12
#define LF_MX8DF2_APPROX_ALL_SM12 1  // the other models that take these projections in plain --fp8 keep them under --approx
#endif
#ifndef LF_BZ2_MX8_APPROX_SM12
#define LF_BZ2_MX8_APPROX_SM12 0
#endif
#if LF_BZ2_MX8_APPROX_SM12 != 0 && LF_BZ2_MX8_APPROX_SM12 != 1
#error "LF_BZ2_MX8_APPROX_SM12 must be 0 or 1"
#endif
#ifndef LF_BZ2_MX8DF2_SM12
#define LF_BZ2_MX8DF2_SM12 LF_BZ2_MX8_APPROX_SM12
#endif
#if LF_MXFP8_DIFF2_SM12
#include "h90_api.h"
#include <cstddef>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace mx8df2 {

// Set once per loaded model in af3.cu without modifying MXFP8_MODEL (opmfused12 stays untouched).
#if defined(LF_AF3_MAIN_TU)
inline LF_TLS bool MODEL_ON = false;
// Only Boltz-2 may bypass the ffwAToB exclusion for QKV and Out.
#if LF_BZ2_MX8DF2_SM12
inline LF_TLS bool BZ2_ON = false;
#else
inline constexpr bool BZ2_ON = false;
#endif
#if LF_MX8DF2_APPROX_SM12 && ((LF_MXFP8_DIFF2_SM12 & 7) == 7) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
inline bool approxMode();
#endif
#endif

// Returns true iff this binary carries sm_120a or sm_121a SASS (runtime probe launch-bound == 32),
// resolves cuTensorMapEncodeTiled via cudaGetDriverEntryPointByVersion (zero -lcuda), and raises
// dynamic shared memory for all TMA MXFP8 kernels (capture-safe via RelaxedCaptureGuard).
LF_SM120_FALSE(bool ready());

// Quantizes row-major f16 [rows, K] (K%128==0) -> e4m3 [rows, K] + sf [K/128][rows_pad] uint32
// (padding rows [rows, rows_pad) -> 0x7F7F7F7F). Uses 128-bit vectorized loads when K%256==0 and
// 16B/8B aligned. Bitwise non-finite trap (0x7C00) sets *ovf = 1 before FMNMX/SATFINITE.
LF_SM120_ACTION(void quantF16(const half* src, uint8_t* q8, uint32_t* sf, int rows, int rows_pad, int K,
              unsigned* ovf, cudaStream_t stream));

// One-time strided KITE-safe weight packer: W [inK][ldw] f16 cols [colOff .. colOff+outN) ->
// w8 [outN][inK] e4m3 + sfW [inK/128][Np]. Non-finite weights set *ovf = 1 AND encode 0x7Fu (E4M3
// NaN) + 0xFFu (UE8M0 NaN scale) so every cached reuse propagates NaN even with zero activations.
LF_SM120_ACTION(void quantWeightKM(const half* wInOut, uint8_t* w8, uint32_t* sfW, int inK, int outN, int Np,
                   int ldw, int colOff, unsigned* ovf, cudaStream_t stream));

// One-time KITE-safe paired 2-way Up weight packer: W1 [inK][2*I] -> 64-row paired blocks [32 a, 32 b].
LF_SM120_ACTION(void quantUpSwiglu2W(const half* w1, uint8_t* w8, uint32_t* sfW, int inK, int I, int Np,
                     unsigned* ovf, cudaStream_t stream));

// Multi-CTA <= 49.7 KB MXFP8 2D-TMA GEMM (128x128 ST3, or 64x128 ST3 when tiles128 < SMs):
//   Y[M, N] (stride ldy, f16) = alpha * X8[M, K] @ W8[N, K]^T (K%128==0, N%16==0, ldy%8==0, M>=1).
// Traps any non-finite post-cast f16 output (0x7C00, incl. 65520.f tie-to-Inf) into *ovf. side: mx8diff12.h's
LF_SM120_FALSE(bool launchGemm(const uint8_t* x8, const uint32_t* sfX, const uint8_t* w8, const uint32_t* sfW,
                half* Y, int M, int N, int K, int Mp, int Np, int ldy, float alpha,
                unsigned* ovf, cudaStream_t stream, bool side = false));

#if LF_MX8DF2_1P_SM12
// Single-pass zero-scratch 2-CTA TMA half->MXFP8 GEMM (32x192 / 64x192, ST=2, 0-ULP bit-exact to
// quantF16 + launchGemm). Active on sms >= 170 when !side, N % 192 == 0, K % 128 == 0, and
// tiles64 <= 2 * sms (one full 2-CTA/SM wave). Returns false to fall back to 2-pass quantF16 + launchGemm.
LF_SM120_FALSE(bool launchGemm1P(const half* X, const uint8_t* w8, const uint32_t* sfW,
                  half* Y, int M, int N, int K, int Np, int ldy, float alpha,
                  unsigned* ovf, cudaStream_t stream, bool side = false));
#endif

// Multi-CTA 49.7 KB Fused 2-way Up + FP32 SwiGLU + Per-32 UE8M0 MXFP8 Quantizer (U2_128x128_ST3):
//   X8[M, K] + sfX -> G8[M, I] e4m3 + sfG[I/128][Mp] uint32 (I%128==0, Mp=(M+127)&~127).
LF_SM120_FALSE(bool launchUpSwiglu2(const uint8_t* x8, const uint32_t* sfX, const uint8_t* w8, const uint32_t* sfW,
                     uint8_t* G8, uint32_t* sfG, int M, int I, int K, int Mp, int Np,
                     unsigned* ovf, cudaStream_t stream));

#if LF_MX8DF2_SHORT_SM12
// Returns true when launching exact FP16 Q+K and MXFP8 V+G concurrently on a forked
// CUDA-graph stream reduces total SM wave occupancy (general wave-count predicate in M, N, sms).
LF_SM120_FALSE(bool wantQkvFork(int M, int N, int K));
#endif

}  // namespace mx8df2
#endif
