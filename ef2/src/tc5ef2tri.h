// tc5ef2tri.h - Public API for B200 (sm_100a, tcgen05) cf-ef2 exact-16-bit C=256 triangleIn
// and triangleOut kernels (UTMALDG.3D.2CTA, F8 & BF16/Half paths).
// Compiled in separate TU ef2/src/tc5ef2tri_tu.cu (auto-globbed by build.sh for cf-ef2).
// Set -DLF_TC5_EF2_TRI=0 to compile out completely (bit-exact stock opt-out).
#pragma once

#ifndef LF_TC5_EF2_TRI
#define LF_TC5_EF2_TRI 1
#endif

#if LF_TC5_EF2_TRI
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace tc5ef2tri {

// Returns true iff running on sm_100a (B200, cc 10.0, sms>=2, optin smem >= 231936 B) with
// sm_100a cubin present and dynamic shared memory configured. Capture-safe & multi-GPU safe.
bool ready();

// Lossless exact-FP16 weight packers:
// - packTriInWLaunch: Wp [256][512], Wgate [256][512], Wl [256][256] -> out [5][256][256] FP16
// - packWoutLaunch:   Wout [256][256] -> out [256][256] FP16 (K-major transpose)
void packTriInWLaunch(const half* wp, const half* wgate, const half* wl, half* out, cudaStream_t stream);
void packWoutLaunch(const half* wout, half* out, cudaStream_t stream);

// Launchers: return false cleanly (with cudaSuccess) on invalid dimensions/alignment/args.
bool triInLaunch(bool outF8, bool useR64,
                 const CUtensorMap& mapP, const CUtensorMap& mapW, const CUtensorMap& mapT2,
                 const float* mask, const float* lnScale, const float* lnOffset,
                 void* aOut, void* bOut, size_t cs, int n, int np, int T, int sms, cudaStream_t stream);

bool triOutLaunch(bool t2F8, bool useR64,
                  const CUtensorMap& mapProd, const CUtensorMap& mapW,
                  const CUtensorMap& mapP, const CUtensorMap& mapT2,
                  const float* cnScale, const float* cnOffset,
                  int L, int sms, cudaStream_t stream);

}  // namespace tc5ef2tri
#endif  // LF_TC5_EF2_TRI
