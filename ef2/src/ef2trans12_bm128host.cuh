// ef2trans12_bm128host.cuh - Host dispatch & TMA descriptor cache for ef2trans12_bm128_tu.cu.
// Included inside ef2/src/trunk.cuh ONLY when LF_EF2_TRANS12_BM128 && defined(LF_EF2_MAIN_TU).
#pragma once
#include "ef2trans12_bm128.h"
#if LF_EF2_TRANS12_BM128 && defined(LF_EF2_MAIN_TU)
#include <map>
#include <string>

namespace ef2tr12bm128 {

struct TmaEntry {
  const __nv_fp8_e4m3* w1 = nullptr;
  const __nv_fp8_e4m3* w2 = nullptr;
  int I = 0;
  bool ok = false;
  CUtensorMap tmW1{};
  CUtensorMap tmW2{};
};

inline const TmaEntry* cachedTma(const std::string& Tn,
                                 const __nv_fp8_e4m3* w1, const __nv_fp8_e4m3* w2, int I) {
  static LF_TLS std::map<std::string, TmaEntry> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    if (capturingNow()) return nullptr;
    FORGET_HOOKS.push_back([] { cache.clear(); });
    hooked = true;
  }
  auto it = cache.find(Tn);
  if (it != cache.end()) {
    const TmaEntry& e = it->second;
    if (e.w1 == w1 && e.w2 == w2 && e.I == I) return e.ok ? &e : nullptr;
    if (capturingNow()) return nullptr;
    cache.erase(it);
  }
  if (capturingNow()) return nullptr;
  TmaEntry e{};
  e.w1 = w1;
  e.w2 = w2;
  e.I = I;
  e.ok = encodeTmaPair(w1, w2, I, e.tmW1, e.tmW2);
  auto placed = cache.emplace(Tn, e);
  return (placed.second && placed.first->second.ok) ? &placed.first->second : nullptr;
}

inline bool runExact(float* pair, size_t P, int C, int I, const std::string& Tn,
                     const __nv_fp8_e4m3* w1, float invS1,
                     const __nv_fp8_e4m3* w2, float invS2) {
  if (ccMajor() != 12 || !PAIR16 || !fp8Tensor()) return false;
  if (C != C_WIDTH || I < 64 || (I & 63) != 0 || P < (size_t)LF_EF2_TRANS12_BM128_MIN_ROWS) return false;
  if (!pair || !w1 || !w2) return false;
  const float* lnS = F(Tn + "inputLayerNormScale");
  const float* lnO = F(Tn + "inputLayerNormOffset");
  if (!lnS || !lnO) return false;
  if ((((uintptr_t)pair | (uintptr_t)lnS | (uintptr_t)lnO | (uintptr_t)w1 | (uintptr_t)w2) & 15u) != 0) return false;
  if (!fitsSmem(SMEM) || !ready(STREAM)) return false;
  const TmaEntry* te = cachedTma(Tn, w1, w2, I);
  if (!te) return false;
  const bool ok = launchExact(te->tmW1, te->tmW2, invS1, invS2,
                              reinterpret_cast<__nv_bfloat16*>(pair), lnS, lnO, P, I, STREAM);
  if (ok) CK(cudaGetLastError());
  return ok;
}

inline bool runFast(const CUtensorMap& tmW1, const CUtensorMap& tmW2,
                    float invS1, float invS2,
                    __nv_bfloat16* pair, const float* lnS, const float* lnO,
                    size_t P, int I, unsigned* ovf) {
  if (ccMajor() != 12 || !PAIR16 || !fp8Tensor()) return false;
  if (I < 64 || (I & 63) != 0 || P < (size_t)LF_EF2_TRANS12_BM128_MIN_ROWS) return false;
  if (!pair || !lnS || !lnO) return false;
  if ((((uintptr_t)pair | (uintptr_t)lnS | (uintptr_t)lnO) & 15u) != 0) return false;
  if (!fitsSmem(SMEM) || !ready(STREAM)) return false;
  const bool ok = launchFast(tmW1, tmW2, invS1, invS2, pair, lnS, lnO, P, I, ovf, STREAM);
  if (ok) CK(cudaGetLastError());
  return ok;
}

}  // namespace ef2tr12bm128
#endif
