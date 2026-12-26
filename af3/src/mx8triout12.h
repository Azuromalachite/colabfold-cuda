// mx8triout12.h - GeForce/Workstation/Spark Blackwell (sm_120a / sm_121a) zero-scratch single-pass MXFP8
// (kind::mxf8f6f4, e4m3 + ue8m0/32, native FP32 accum) wide Triangle Output (C in {256, 320, 384, 448, 512},
// 0 < K <= C live planes with K % 64 == 0, T2=half, RectMap).
// Separate translation unit (mx8triout12_tu.cu) so af3.cu stays untouched and -DLF_MXFP8_TRIOUT_SM12=0
// restores base SASS 100% bit-exact.
//
// Scope control:
//   -DLF_MXFP8_TRIOUT_SM12=0 : compiled out (0-diff pure-SASS opt-out)
//   -DLF_MXFP8_TRIOUT_SM12=1 : active on sm_120a / sm_121a in `default` (--fp8) and `--fp8 --approx`
//                              for C in {320, 384, 448, 512} (all K) and C == 256 live-pruned (K < 256);
//                              excludes confidence., ddeConfidence., C == 256 full (K == 256), --no-fp8*, --f32.
//   -DLF_MXFP8_TRIOUT_SM12=2 : active ONLY in `--fp8 --approx` (keeps `default` bit-exact)
#pragma once
#ifndef LF_MXFP8_TRIOUT_SM12
#define LF_MXFP8_TRIOUT_SM12 1      // (FoldBench, RTX PRO 6000, default mode, two seeds: on for the four models that passed, MXFP8_WIDE_MODEL)
#endif
#if LF_MXFP8_TRIOUT_SM12
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace mx8to12 {

struct RectDesc {
  int i0 = 0;
  int J = 0;
  int j0 = 0;
  size_t size = 0;
  size_t stride = 0;
};

constexpr size_t smemBytes(int C) {
  return (size_t)C * 64u * 2u + 2u * 3u * 8u + 512u;
}

// Returns true iff this binary carries sm_120a or sm_121a SASS (verified via 32-thread probe launch bound),
// resolves cuTensorMapEncodeTiled, and configures dynamic shared memory for all wide 1P instantiations.
bool ready();

// Encodes a 2D SWIZZLE_64B TMA descriptor (box 64x64) for packed weight matrix w8 [C][C] (e4m3).
bool encodeWeightMap(CUtensorMap* out, const uint8_t* w8, int C);

// Packs Wout [C][C] half -> MXFP8 w8 [C][C] (kperm on K, nperm32 on N) + sfW [(C/64)*(C/64)*8] uint4.
// Checks elementwise !isfinite strictly before fmaxf reduction and traps into *ovf.
void packWeights(const half* Wout, uint8_t* w8, uint4* sfW, int C, unsigned* ovf, cudaStream_t stream);

// Launches zero-scratch single-pass MXFP8 triangleOut:
//   pair[pe] += (centerNorm(prod) @ Wout) * sigmoid(t2)
// where pair has compile-time P16 storage (BF16 default, FP16 when -DLF_PAIR_FP16=1).
// use8W selects 8-warp R=128 (2-round Ps) on C in {448, 512}; otherwise 4-warp R=64.
void launch(int C, bool use8W,
            const CUtensorMap* tmW, const uint4* sfW,
            const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
            const half* t2, void* pair,
            int L, int Lp, RectDesc rm, int K, unsigned* ovf, cudaStream_t stream);

}  // namespace mx8to12
#endif
