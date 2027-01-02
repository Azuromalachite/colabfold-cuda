// af2gouttr12host.cuh - Host dispatcher & LF_TLS TMA descriptor cache for Blackwell cf-af2
// 0-ULP fused Ending GridOutG + Pair Transition (LF_AF2_GOUT_PAIRTR_SM12).
// Included inside af2/src/evoformer.cuh after af2grid12host.cuh.
#pragma once
#include "af2gouttr12.h"
#if LF_AF2_GOUT_PAIRTR_SM12 && LF_AF2_GRID12 && LF_GATE_OUT_SM12 && LF_AF2_PAIRTR12
#include <map>
#include <string>

namespace af2gouttr12 {

struct FuseTrans {
  bool want = false;
  size_t doneRows = 0;
  std::string key;
  const float* lnS = nullptr;
  const float* lnO = nullptr;
  const half* W1 = nullptr;
  const float* b1 = nullptr;
  const half* W2 = nullptr;
  const float* b2 = nullptr;
  int I = 0;
};
inline LF_TLS FuseTrans FUSE_TRANS;

inline bool ensureReady() {
  static LF_TLS std::map<int, int> cache;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  auto it = cache.find(dev);
  if (it != cache.end()) return it->second == 1;
  if (capturingNow()) return false;
  static LF_TLS const bool hooked = (FORGET_HOOKS.push_back([] {
    cache.clear();
    FUSE_TRANS = FuseTrans{};
  }), true);
  (void)hooked;
  const int r = ready() ? 1 : 0;
  cache[dev] = r;
  return r == 1;
}

inline const Maps* cachedMaps(const uint8_t* w1, const uint8_t* w2, int I) {
  struct Key {
    const void* a;
    const void* b;
    int I;
    bool operator<(const Key& o) const {
      return a != o.a ? a < o.a : (b != o.b ? b < o.b : I < o.I);
    }
  };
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

inline bool canArm(int L, bool pair16, bool hasKeep, int I) {
  if (!pair16 || LF_PAIR_FP16 || hasKeep || L <= 0 || I < NC || (I & (NC - 1)) != 0) return false;
  if (!f8m::on() || LF_FP8_EMULATE || !fp8Tensor()) return false;
  const int cc = ccOf();
  if (cc != 120 && cc != 121) return false;
  static LF_TLS int l2MB = -1;
  if (l2MB < 0) { int d = 0, l2 = 0; CK(cudaGetDevice(&d)); CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, d)); l2MB = l2 >> 20; }
  if (l2MB < LF_AF2_GOUT_PAIRTR_L2MB) return false;
  if (!go12::on() || !fitsSmem(SMEM) || !ensureReady()) return false;
  return true;
}

inline bool runOutTrans(const half* gathered, const half* Wout, const float* ob, float* pair,
                        int n, size_t q0, size_t rows, bool tr) {
  if (!FUSE_TRANS.want || !tr || !af2grid12::STATE.active) return false;
  if (!go12::GATE_OUT12.att || !gathered || !Wout || !pair || !af2grid12::STATE.wg8 ||
      !af2grid12::STATE.lnS || !af2grid12::STATE.lnO ||
      !FUSE_TRANS.lnS || !FUSE_TRANS.lnO || !FUSE_TRANS.W1 || !FUSE_TRANS.W2 ||
      !FUSE_TRANS.b1 || !FUSE_TRANS.b2 || n <= 0 || rows == 0)
    return false;
  const size_t nSz = (size_t)n;
  if ((q0 % nSz) != 0 || (rows % nSz) != 0) return false;
  const size_t j0Sz = q0 / nSz, jCountSz = rows / nSz;
  if (j0Sz > (size_t)n || jCountSz > (size_t)n - j0Sz) return false;
  if ((((uintptr_t)gathered | (uintptr_t)Wout | (uintptr_t)pair |
        (uintptr_t)af2grid12::STATE.lnS | (uintptr_t)af2grid12::STATE.lnO |
        (uintptr_t)FUSE_TRANS.lnS | (uintptr_t)FUSE_TRANS.lnO |
        (uintptr_t)FUSE_TRANS.b1 | (uintptr_t)FUSE_TRANS.b2) & 15u) != 0)
    return false;
  if ((af2grid12::STATE.qb && (((uintptr_t)af2grid12::STATE.qb) & 7u) != 0) ||
      (ob && (((uintptr_t)ob) & 15u) != 0))
    return false;
  const f8m::W& w1 = f8m::weight(FUSE_TRANS.key + "/w1", FUSE_TRANS.W1, C_WIDTH, FUSE_TRANS.I);
  const f8m::W& w2 = f8m::weight(FUSE_TRANS.key + "/w2", FUSE_TRANS.W2, FUSE_TRANS.I, C_WIDTH);
  if (!w1.wt || !w2.wt) return false;
  const Maps* m = cachedMaps(reinterpret_cast<const uint8_t*>(w1.wt), reinterpret_cast<const uint8_t*>(w2.wt), FUSE_TRANS.I);
  if (!m) return false;

  launch(*m, gathered, Wout, af2grid12::STATE.wg8, af2grid12::STATE.alphaG,
         af2grid12::STATE.lnS, af2grid12::STATE.lnO, af2grid12::STATE.qb, ob,
         reinterpret_cast<__nv_bfloat16*>(pair),
         FUSE_TRANS.lnS, FUSE_TRANS.lnO, FUSE_TRANS.b1, FUSE_TRANS.b2,
         w1.inv / f8m::XN_SCALE, w2.inv / f8m::MID_SCALE,
         n, (int)j0Sz, (int)jCountSz, FUSE_TRANS.I, STREAM);
  go12::GATE_OUT12.out = true;
  af2grid12::STATE = af2grid12::GateState{};
  FUSE_TRANS.doneRows += rows;
  return true;
}

}  // namespace af2gouttr12
#endif
