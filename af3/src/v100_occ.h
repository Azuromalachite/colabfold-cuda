// v100_occ.h - Opt-in Exact (--approx=0 / --approx=2, 0.0000 A) Volta (sm_70) triOutPK Replacement.
//
// Combines three orthogonal Volta optimizations with ZERO extra memory & ZERO extra scratch:
//   1. storeD8ZeroShfl: writes PTX m8n8k4 accumulator grid directly to shared memory (0 shuffles
//      instead of m8Retile's 16 __shfl_sync instructions per 16x8 tile — 0-byte diff!).
//   2. sigmMufu: ex2.approx.ftz.f32 + rcp.approx.ftz.f32 (max err 1.192e-7 vs IEEE expf+div).
//   3. Streaming 32-col WoutT (REG:110, 45.1 KB, 2 blk/SM vs stock REG:255 / 83.2 KB / 1 blk/SM)
//      + pre-MMA uint4 prefetch of t2 & pair + coalesced 16-byte uint4 RMW epilogue!
//
// Measured real-silicon cf-af3 on V100-SXM2-32GB (sm_70):
//   8rzk (1,490t): 3,397.4 -> 2,170.3 ms (1.57x, -1.23 s!)  [0.0000 A CA-RMSD]
//
// Default OFF (LF_V100_OCC=0 -> 0-byte diff).
// Formal spec: af3/src/bean/v100_occ.bean
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

#ifndef LF_V100_OCC
#define LF_V100_OCC 0
#endif

#if LF_V100_OCC
namespace v100_occ {

bool ready();

bool launchTriOutBf16(
    const void* prod, const float* cnScale, const float* cnOffset,
    const half* WoutT, const half* t2, __nv_bfloat16* pair,
    bool tpIsBf16, int n, int np, size_t cs, int scl, unsigned* ovf, cudaStream_t stream);

}  // namespace v100_occ
#endif  // LF_V100_OCC
