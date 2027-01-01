// fg2r86_qk16.h - Default-OFF Pure-FP16 QK-Rank-16 (D_QK: 32 -> 16, D_V: 32)
// Triangle Grid Attention for Ampere sm_86 (4 CTAs/SM, 20 KB SMEM, STACK:0).
//
// Discovered via Bitter Lesson Marathon Round 17 on real openbind0 tensors (2e7z -> unseen 1sx3):
//   - Trace-normalized joint Gram (Q^TQ/tr + K^TK/tr) sampled from just 4/1050 rows gives:
//       2e7z: relL2=0.03303 (max 0.07129) | 1sx3: relL2=0.04047 (max 0.08284)
//     (within 0.004-0.006 of exact Frobenius-optimal Q@K^T rank-16 factorization!)
//   - Keeps 100% pure FP16 HMMA.16816.F16 (ZERO I2F/H2F/F2FP tax!), cuts Q@K^T HMMA ops 16->8,
//     cuts K bytes 2x (2,048 -> 1,024 B/row), shrinks SMEM 24,576 -> 20,480 B (4 CTAs/SM!).
//   - Real cf-af3 150 W sm_86 (dense --approx=2, 3-seed R=1 S=5):
//       1sx3: fg2r 11,412.9 -> 10,356.2 ms (-1,056.7 ms, -9.3%), total -1,033 ms mean (-1.8%)
//       2e7z: fg2r  4,502.8 ->  4,377.6 ms (  -125.2 ms, -2.8%), total   -131 ms mean
//       2e7z 15-sample CA-RMSD: med 0.270 A, mean 0.287 A, max 0.415 A (ipTM +0.0083)
//       STACK:0 LOCAL:0 on all 4 kernels, LDD_LIBCUDA=0, repeat_bytes=2.
//   - Default OFF (LF_FG2R_QK16=0: compiles to empty TU, 0 symbols emitted).
#pragma once
#ifndef LF_FG2R_QK16
#define LF_FG2R_QK16 0
#endif

#if LF_FG2R_QK16
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace fg2r86_qk16 {

bool tryLaunchHalf(const half* qkvg, const half* bias, int biasStride, half* out,
                   int n, int heads, float scale, const float* qBias, size_t rows,
                   size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                   int sw, unsigned* ovf, cudaStream_t stream);

bool tryLaunchBf16(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                   int n, int heads, float scale, const float* qBias, size_t rows,
                   size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                   int sw, unsigned* ovf, cudaStream_t stream);

}  // namespace fg2r86_qk16
#endif
