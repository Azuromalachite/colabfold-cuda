// glu90.h - Hopper (sm_90a) fused WGMMA SwiGLU transition accelerator for BioEmu-2.
// Default-OFF compile-time opt-in: --define=LF_BE2_GLU_SM90=1.
// Pure compile-time control by default (zero getenv, zero exit printers, zero per-launch locks).
// Optional diagnostic env/trace ablation requires --define=LF_BE2_GLU_SM90_ENV=1 (default 0).
#pragma once

#ifndef LF_BE2_GLU_SM90
#define LF_BE2_GLU_SM90 0
#endif

#if LF_BE2_GLU_SM90 != 0 && LF_BE2_GLU_SM90 != 1
#error "LF_BE2_GLU_SM90 must be 0 or 1"
#endif
#if defined(LF_BUILD_NO_H90_ATTN) && LF_BE2_GLU_SM90
#undef LF_BE2_GLU_SM90
#define LF_BE2_GLU_SM90 0
#endif

#if LF_BE2_GLU_SM90
#ifndef LF_BE2_GLU_SM90_ENV
#define LF_BE2_GLU_SM90_ENV 0
#endif
#if LF_BE2_GLU_SM90_ENV != 0 && LF_BE2_GLU_SM90_ENV != 1
#error "LF_BE2_GLU_SM90_ENV must be 0 or 1"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include "glu90_policy.h"

namespace be2_glu90 {

bool canDispatch(size_t rows, int C, int I);
bool ready(bool capturing = false);

// Fused Hopper WGMMA SwiGLU:
//   g[r, i] = half_rn(fastSiluF(x[r] . w1[i]) * ((x[r] . w2[i]) / 64.f))
// where w12 is BioEmu-2's interleaved-4 weight mirror ([I/4, 2, 4, C] half).
// Returns true iff launched on Hopper sm_90a; false falls back cleanly to stock cuBLAS + SwiGLU.
bool launch(const half* x, const half* w12, half* g,
            size_t rows, int C, int I,
            bool capturing, cudaStream_t stream);

#if LF_BE2_GLU_SM90_ENV
struct TraceStats {
  uint64_t k128_64x64 = 0;
  uint64_t k128_128x64 = 0;
  uint64_t k128_128x128 = 0;
  uint64_t gen_64x64 = 0;
  uint64_t gen_128x64 = 0;
  uint64_t gen_128x128 = 0;
  uint64_t fallbacks = 0;
  size_t lastRows = 0;
  int lastC = 0;
  int lastI = 0;
};

bool enabled();
bool traceEnabled();
uint32_t siteMask();
TraceStats traceStats();
void resetTraceStats();
#endif

}  // namespace be2_glu90
#endif
