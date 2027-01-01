// be2fusedout90.h - Hopper (sm_90a) fused post-attention atom-stream WGMMA kernel for BioEmu-2.
// Default-OFF compile-time opt-in: --define=LF_BE2_FUSED_OUT_SM90=1.
// Pure compile-time control by default (zero getenv, zero exit printers, zero mutexes).
// Optional diagnostic env/trace ablation requires --define=LF_BE2_FUSED_OUT_SM90_ENV=1 (default 0).
#pragma once

#ifndef LF_BE2_FUSED_OUT_SM90
#define LF_BE2_FUSED_OUT_SM90 0
#endif

#if LF_BE2_FUSED_OUT_SM90 != 0 && LF_BE2_FUSED_OUT_SM90 != 1
#error "LF_BE2_FUSED_OUT_SM90 must be 0 or 1"
#endif

#if LF_BE2_FUSED_OUT_SM90
#ifndef LF_BE2_FUSED_OUT_SM90_ENV
#define LF_BE2_FUSED_OUT_SM90_ENV 0
#endif
#if LF_BE2_FUSED_OUT_SM90_ENV != 0 && LF_BE2_FUSED_OUT_SM90_ENV != 1
#error "LF_BE2_FUSED_OUT_SM90_ENV must be 0 or 1"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include "be2fusedout90_policy.h"

namespace be2_fused_out90 {

bool canDispatchPost(size_t rows, int D, int I, int Co);
bool ready(bool capturing = false);

// Post-attention 4-op fused Hopper WGMMA mega-kernel for D == 128 atom stream (rows >= MIN_ROWS):
//   1) h     = hhIn @ wO^T                               (FP16 x FP16 -> FP32)
//   2) x    += cond[map(r), 2D..3D) * h                  (FP32 in-place residual update)
//   3) hhMid = adaLN(x, cond[3D..4D), cond[4D..5D))      (FP32 LN -> FP16 in SMEM)
//   4) g     = fastSiluF(hhMid @ w1^T) * ((hhMid @ w2^T) / 64.f)  (ping-pong G0/G1 in SMEM)
//   5) t     = 64.f * (g @ w3^T)                         (overlapped with next fc1|fc2 + W prefetch)
//   If tOut != nullptr: writes tOut = t.
//   If tOut == nullptr: updates x += cond[map(r), 5D..6D) * t in place.
// Reuses BioEmu-2's existing wO, interleaved-4 w12, and w3 half mirrors (zero extra weight VRAM).
// stepIdxBatch optionally points to {stepIdx, stepBatch} in device memory (LF_BE2_SAMPLER_GRAPH).
// Returns true iff launched on Hopper sm_90a; false falls back cleanly to stock path.
bool launchPostMega(const half* hhIn, const half* wO, float* x, const float* cond, const int* map,
                    const half* w12, const half* w3, float* tOut,
                    size_t rows, int D, int I, int Co,
                    const int* stepIdxBatch, int stepLayer, size_t condStride,
                    bool capturing, cudaStream_t stream);

#if LF_BE2_FUSED_OUT_SM90_ENV
struct TraceStats {
  uint64_t post64 = 0;
  uint64_t fallbacks = 0;
  size_t lastRows = 0;
  int lastI = 0;
};

bool enabled();
bool traceEnabled();
TraceStats traceStats();
void resetTraceStats();
#endif

}  // namespace be2_fused_out90
#endif
