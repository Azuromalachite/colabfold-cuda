// triprod16_sm12host.cuh - Thin host glue for tricontract.cuh (0-ULP sm_120a 3D TMA BF16 contraction).
// Included inside tricontract.cuh ONLY when LF_TRIPROD16_SM12 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "triprod16_sm12.h"
#if LF_TRIPROD16_SM12 && defined(LF_AF3_MAIN_TU)
#if LF_TRIPROD16_SM12_ENV
#include <cstdlib>
#endif

namespace triprod16sm12 {

inline bool runtimeEnabled() {
#if LF_TRIPROD16_SM12_ENV
  static const bool on = [] {
    const char* v = std::getenv("LF_TRIPROD16_SM12");
    return (!v || !*v) ? true : (std::atoi(v) != 0);
  }();
  return on;
#else
  return true;
#endif
}

inline void warmIfNeeded() {
  if (!runtimeEnabled() || capturingNow()) return;
  const int cc = ccOf();
  if (cc != 120 && cc != 121) return;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void)cudaGetLastError(); return; }
  static LF_TLS int8_t done[64] = {};
  if (!done[dev]) { done[dev] = 1; warm(); }
}

inline bool tryContractTN(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha,
                          const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* p, cudaStream_t stream) {
  if (!runtimeEnabled() || (np & 15) != 0 || alpha == 0.f) return false;
  const int cc = ccOf();
  if (cc != 120 && cc != 121) return false;
  warmIfNeeded();
  return launchTN(np, ldA, csA, ldC, csC, C, alpha, a, b, p, stream);
}

inline bool tryContractBf16(bool outgoing, int np, size_t cs, int C, float alpha,
                            const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* p, cudaStream_t stream) {
  if (!runtimeEnabled() || (np & 15) != 0 || alpha == 0.f) return false;
  const int cc = ccOf();
  if (cc != 120 && cc != 121) return false;
  warmIfNeeded();
  if (outgoing) return launchTN(np, np, cs, np, cs, C, alpha, a, b, p, stream);
  return launchNT(np, np, cs, np, cs, C, alpha, a, b, p, stream);
}

}  // namespace triprod16sm12
#endif
