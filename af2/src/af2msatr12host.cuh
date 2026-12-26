// af2msatr12host.cuh - Host dispatcher & LF_TLS TMA map cache for Blackwell cf-af2 C=256 ReLU+bias MSA transition.
// Included inside af2/src/evoformer.cuh when LF_AF2_MSATR12 && defined(LF_FLASH90_LINKED).
#pragma once
#include "af2msatr12.h"
#if LF_AF2_MSATR12 && defined(LF_FLASH90_LINKED)

namespace af2tr12 {

inline bool ensureReady() {
  static LF_TLS int st = -1;
  if (st < 0) {
    if (capturingNow()) return false;
    st = ready() ? 1 : 0;
  }
  return st == 1;
}

inline const Maps* cachedMaps(const uint8_t* w1, const uint8_t* w2, int I) {
  struct Key { const void* a; const void* b; int I; bool operator<(const Key& o) const {
    return a != o.a ? a < o.a : (b != o.b ? b < o.b : I < o.I);
  }};
  struct Entry { Maps m; bool ok = false; };
  static LF_TLS std::map<Key, Entry> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { cache.clear(); });
    hooked = true;
  }
  const Key key{w1, w2, I};
  auto it = cache.find(key);
  if (it != cache.end()) return it->second.ok ? &it->second.m : nullptr;
  Maps m{};
  const bool ok = encodeMaps(w1, w2, I, m);
  cache[key] = Entry{m, ok};
  return ok ? &cache[key].m : nullptr;
}

inline bool run(const std::string& key, float* x, const f8m::F8* xn8, size_t rows, int I,
                const float* lnS, const float* lnO,
                const half* W1, const half* W2,
                const float* b1, const float* b2) {
  if (!LF_FP8_ATTN || !f8m::on() || LF_FP8_EMULATE || !fp8Tensor() || fl90::PV_HACC_OFF) return false;
  if (ccMajor() != 12 || I < 64 || (I & 63) != 0 || rows == 0 || !x || !b1 || !b2) return false;
  if ((((uintptr_t)x | (uintptr_t)b1 | (uintptr_t)b2) & 15) != 0) return false;
  if (xn8) {
    if (((uintptr_t)xn8 & 7) != 0) return false;
  } else {
    if (!lnS || !lnO || (((uintptr_t)lnS | (uintptr_t)lnO) & 15) != 0) return false;
  }
  if (!fitsSmem(SMEM) || !ensureReady()) return false;
  const f8m::W& w1 = f8m::weight(key + "/w1", W1, C_WIDTH, I);
  const f8m::W& w2 = f8m::weight(key + "/w2", W2, I, C_WIDTH);
  if (!w1.wt || !w2.wt) return false;
  const Maps* m = cachedMaps(reinterpret_cast<const uint8_t*>(w1.wt), reinterpret_cast<const uint8_t*>(w2.wt), I);
  if (!m) return false;
  unsigned* ovf = fl90::PV_HACC_HOLD ? nullptr : fl90::pvOvfDev();
  if (ovf) fl90::PV_HACC_USED = true;
  launch(*m, xn8, reinterpret_cast<__nv_bfloat16*>(x), lnS, lnO, b1, b2,
         w1.inv / f8m::XN_SCALE, w2.inv / f8m::MID_SCALE, rows, ovf, STREAM);
  return true;
}

}  // namespace af2tr12
#endif
