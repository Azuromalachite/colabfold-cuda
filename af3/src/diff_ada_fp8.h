// diff_ada_fp8.h - Ada Lovelace (sm_89) exact FP32-accum E4M3 diffusion token-transformer GEMM & fused SwiGLU engine.
//
// Compile-time flags:
//   - LF_DIFF_ADA_FP8=0    : off (emits an empty TU)
//   - LF_DIFF_ADA_FP8=1    : default --fp8 mode (!allowApprox): Hybrid FP16 Q/K + exact FP32-accum E4M3 V/G, Out,
//                            and fused Up+SwiGLU (2-branch & Boltz-2 3-branch) -> block-32 E4M3 -> Down
//                            (--approx uses cuBLASLt fastAccum diffE8Lt, plus FFN-only diff_ada_fp8 for noResidual
//                             models when LF_DIFF_NORES_ADA_APPROX=1 [default ON; --define=LF_DIFF_NORES_ADA_APPROX=0 to disable])
//   - LF_DIFF_ADA_F16ACC=0 : default OFF; when =1 (on CUDA >= 12.8 and Consumer GeForce Ada sm_89 fmla32=1 only),
//                            routes row-scaled GEMMs (V+G, Out,
//                            Up+SwiGLU; never block-32 Down) through K_acc=64 FP8->FP16 two-level accumulation
//                            with exact power-of-2-of-448 caps (A <= 56.0, W <= 14.0; 64*56*14 = 50,176 <= 65,504).
//
// Precision & safety contract (matches FoldBench-passed Ampere #597 & Blackwell mx8df2):
//   - Q & K stay exact FP16 (CUBLAS_COMPUTE_32F); by default V/G, Out, Up+SwiGLU and Down use FP32-accum
//     mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (native on both CUDA 12.4 and CUDA 12.8).
//   - Exact FP32 per-row dynamic E4M3 activation scaling (V/G, Out, Up), exact FP32 block-32 dynamic E4M3
//     activation scaling between fused Up+SwiGLU and Down (eliminating wide[M,2I/3I], swigluK, gated[M,I] FP16,
//     and quantRow(gated)), and per-column static FP32 weight scaling.
//   - Pre-fmaxf bitwise !isfinite traps on weights/inputs/intermediates and post-pack FP16 finiteness checks
//     wired into pvOvf.
#pragma once

#ifndef LF_DIFF_ADA_FP8
#define LF_DIFF_ADA_FP8 1
#endif

#ifndef LF_DIFF_ADA_F16ACC
#define LF_DIFF_ADA_F16ACC 0
#endif

// Default-ON Ada (sm_89) --fp8 --approx FFN-only path for noResidual DIFF_E8_ADA_MODEL (RoseTTAFold3;
// --define=LF_DIFF_NORES_ADA_APPROX=0 rolls back to FP16 Up; promoted from #2276 after FoldBench):
// avoids dropping Up (768 -> 3072) to 165-TFLOPS FP16 diffLinear16F while leaving QKV/Out on diffE8Lt()
// and excluding Chai-1 (DENOISER16) and Protenix-2 (!noResidual).
#ifndef LF_DIFF_NORES_ADA_APPROX
#define LF_DIFF_NORES_ADA_APPROX 1
#endif
#if LF_DIFF_NORES_ADA_APPROX < 0 || LF_DIFF_NORES_ADA_APPROX > 1
#error "LF_DIFF_NORES_ADA_APPROX must be 0 or 1"
#endif

#include <cstring>

namespace diff_ada_fp8 {

// Consumer Ada (sm_89, fmla32=1) isolated row-scaled K_acc=64 FP8->FP16 accumulation contract.
// 56.0f = 448/8 and 14.0f = 448/32 are exact IEEE/OCP E4M3FN values with zero mantissa re-phasing vs 448.0f.
// Worst-case 64-term aligned-sign sum: 64 * 56.0 * 14.0 = 50,176.0 <= 65,504.0 (IEEE FP16 max finite).
inline constexpr int   kF16AccKAcc      = 64;
inline constexpr float kF16AccActMax    = 56.0f;
inline constexpr float kF16AccWeightMax = 14.0f;
inline constexpr float kFp16MaxFinite   = 65504.0f;
inline constexpr int   kF16AccMinCuda   = 1208;
static_assert(kF16AccKAcc == 2 * 32);
static_assert(kF16AccKAcc * kF16AccActMax * kF16AccWeightMax <= kFp16MaxFinite);

inline bool isGeForceAdaName(const char* name) {
  return name && name[0] != '\0' && std::strstr(name, "GeForce") != nullptr;
}

inline bool f16AccEligible(int compileFlag, int cudaVer, int cc, const char* devName) {
  return compileFlag != 0 && cudaVer >= kF16AccMinCuda && cc == 89 &&
         isGeForceAdaName(devName);
}

}  // namespace diff_ada_fp8

#if LF_DIFF_ADA_FP8
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include "h90_api.h"
#include <cuda_fp16.h>

namespace diff_ada_fp8 {

// Runtime capability probe (checks sm_89 ptxVersion == 89; never call during CUDA graph capture).
LF_SM89_FALSE(bool ready());

// One-time weight packers with pre-fmaxf bitwise !isfinite traps wired to *ovf.
// packLinear:      W [K, N] -> w8 [N, K] + wSc [N]
// packLinearSlice: W [K, ldW] cols [colOff .. colOff + N) -> w8 [N, K] + wSc [N]
// packUp2:         W1 [C, 2*I] -> w8 [2*I, C] + wSc [2*I] (128-row [32a,32b,32a,32b] tiles)
// packUp3:         W1 [C, 3*I] -> w8 [3*I, C] + wSc [3*I] (96-row [32a,32b,32u] tiles for Boltz-2)
LF_SM89_ACTION(void packLinear(const half* W, uint8_t* w8, float* wSc, int K, int N, unsigned* ovf, cudaStream_t stream));
LF_SM89_ACTION(void packLinearSlice(const half* W, uint8_t* w8, float* wSc, int K, int ldW, int colOff, int N,
                     unsigned* ovf, cudaStream_t stream));
LF_SM89_ACTION(void packUp2(const half* W1, uint8_t* w8, float* wSc, int C, int I, unsigned* ovf, cudaStream_t stream));
LF_SM89_ACTION(void packUp3(const half* W1, uint8_t* w8, float* wSc, int C, int I, unsigned* ovf, cudaStream_t stream));

// Vectorized 1-warp/row FP16 -> per-row dynamic E4M3 quantizer with pre-fmaxf !isfinite trap.
LF_SM89_ACTION(void quantRow(const half* x, uint8_t* x8, float* xSc, int rows, int K, unsigned* ovf, cudaStream_t stream));

// Exact FP32-accum E4M3 GEMM: out [rows, N] (row stride ldy) = alpha * (a8 * aSc) @ (w8 * wSc)^T.
// block32A == false: aSc is per-row [rows].
// block32A == true : aSc is block-32 [K/32][rows] (produced directly by launchUpSwiglu2/3).
LF_SM89_FALSE(bool launchGemm(const uint8_t* a8, const float* aSc, const uint8_t* w8, const float* wSc,
                half* out, int rows, int K, int N, int ldy, float alpha, bool block32A,
                int sms, unsigned* ovf, cudaStream_t stream));

// Fused 2-branch SwiGLU Up: g8 [rows, I] + gSc [I/32][rows] = quant_blk32(silu(X W1a) * (X W1b)).
LF_SM89_FALSE(bool launchUpSwiglu2(const uint8_t* x8, const float* xSc, const uint8_t* w8, const float* wSc,
                     uint8_t* g8, float* gSc, int rows, int C, int I,
                     int sms, unsigned* ovf, cudaStream_t stream));

// Fused 3-branch SwiGLU Up (Boltz-2): g8 [rows, I] + gSc [I/32][rows] = quant_blk32(silu(X Wa) * (X Wb) * (X Wu)).
LF_SM89_FALSE(bool launchUpSwiglu3(const uint8_t* x8, const float* xSc, const uint8_t* w8, const float* wSc,
                     uint8_t* g8, float* gSc, int rows, int C, int I,
                     int sms, unsigned* ovf, cudaStream_t stream));

#if LF_DIFF_ADA_F16ACC
// Consumer Ada (sm_89, GeForce, CUDA >= 12.8) opt-in K_acc=64 FP8->FP16 probe (never call during graph capture).
LF_SM89_FALSE(bool readyF16Acc());

// Row-scaled weight packers capped at 14.0f (NEVER used for block-32 Down weights).
LF_SM89_ACTION(void packLinearF16Acc(const half* W, uint8_t* w8, float* wSc, int K, int N, unsigned* ovf, cudaStream_t stream));
LF_SM89_ACTION(void packLinearSliceF16Acc(const half* W, uint8_t* w8, float* wSc, int K, int ldW, int colOff, int N,
                           unsigned* ovf, cudaStream_t stream));
LF_SM89_ACTION(void packUp2F16Acc(const half* W1, uint8_t* w8, float* wSc, int C, int I, unsigned* ovf, cudaStream_t stream));
LF_SM89_ACTION(void packUp3F16Acc(const half* W1, uint8_t* w8, float* wSc, int C, int I, unsigned* ovf, cudaStream_t stream));

// Row-scaled activation quantizer capped at 56.0f.
LF_SM89_ACTION(void quantRowF16Acc(const half* x, uint8_t* x8, float* xSc, int rows, int K, unsigned* ovf, cudaStream_t stream));

// Row-scaled (block32A == false ONLY) K_acc=64 FP8->FP16->FP32 GEMM and fused SwiGLU Up.
LF_SM89_FALSE(bool launchGemmRowF16Acc(const uint8_t* a8, const float* aSc, const uint8_t* w8, const float* wSc,
                         half* out, int rows, int K, int N, int ldy, float alpha,
                         int sms, unsigned* ovf, cudaStream_t stream));
LF_SM89_FALSE(bool launchUpSwiglu2F16Acc(const uint8_t* x8, const float* xSc, const uint8_t* w8, const float* wSc,
                           uint8_t* g8, float* gSc, int rows, int C, int I,
                           int sms, unsigned* ovf, cudaStream_t stream));
LF_SM89_FALSE(bool launchUpSwiglu3F16Acc(const uint8_t* x8, const float* xSc, const uint8_t* w8, const float* wSc,
                           uint8_t* g8, float* gSc, int rows, int C, int I,
                           int sms, unsigned* ovf, cudaStream_t stream));
#endif

}  // namespace diff_ada_fp8
#endif
