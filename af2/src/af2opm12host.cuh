// af2opm12host.cuh - Host dispatcher & LF_TLS MXFP8 weight cache for Blackwell cf-af2 deep OPM (O=32, C=128).
// Included inside af2/src/evoformer.cuh when LF_AF2_OPM12 && defined(LF_FLASH90_LINKED).
#pragma once
#include "af2opm12.h"
#if LF_AF2_OPM12 && defined(LF_FLASH90_LINKED)

namespace af2opm12 {

inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int st = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (st < 0) {
    if (capturingNow()) return false;
    st = ready() ? 1 : 0;
    if (st && !ovf) { ovf = fl90::pvOvfDev(); if (!ovf) st = 0; }
  }
  if (st != 1 || !ovf) return false;
  ovfOut = ovf;
  return true;
}

// Keyed by weight NAME (Op + "#" + blk), not raw pointer: served mode rebuilds PH() weights per job.
inline const PackedW* cachedWOut(const std::string& key, const half* wOut, unsigned* ovf) {
  static LF_TLS std::map<std::string, PackedW> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.w8) CK(lfFree(kv.second.w8));
        if (kv.second.sfW) CK(lfFree(kv.second.sfW));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end()) return &it->second;
  if (capturingNow()) return nullptr;
  uint8_t* w8 = nullptr;
  uint32_t* sfW = nullptr;
  if (keptMalloc(&w8, (size_t)128 * 1024) != cudaSuccess) { cudaGetLastError(); return nullptr; }
  if (keptMalloc(&sfW, (size_t)8 * 128 * sizeof(uint32_t)) != cudaSuccess) {
    cudaGetLastError();
    CK(lfFree(w8));
    return nullptr;
  }
  PackedW pw{};
  if (!packWOut(wOut, w8, sfW, pw, ovf, STREAM)) {
    CK(lfFree(w8));
    CK(lfFree(sfW));
    return nullptr;
  }
  cache[key] = pw;
  return &cache[key];
}

inline bool runHost(const std::string& key, const half* L, const half* R,
                    const half* wOut, const float* bias, const float* norm,
                    float* pair, int n, int S, int O) {
  // Active strictly on Blackwell (sm_120a / sm_121a) for deep OPM with L >= 512 and 128 < S <= 1024
  // (small L < 512 and Extra-MSA S=5120 stay on stock cuBLASLt).
  if (ccMajor() != 12 || O != 32 || n < 512 || S <= OPM_SHALLOW || S > 1024) return false;
  if (!(fp8Tensor() || fp8TriHopper()) || LF_FP8_EMULATE || !f8m::on()) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (!L || !R || !wOut || !bias || !pair) return false;
  if ((((uintptr_t)L | (uintptr_t)R | (uintptr_t)bias) & 15) != 0) return false;
  if (((uintptr_t)pair & (PAIR16 ? 7 : 15)) != 0) return false;
  if (!fitsSmem(MX_SMEM)) return false;

  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;

  const int nI = (n + 15) / 16, nJ = (n + 3) / 4;
  const int Sp = (S + 127) & ~127;
  const size_t nRows = (size_t)nI * 512 + (size_t)nJ * 128;
  const size_t lrBytes = nRows * (size_t)Sp;
  const size_t sfElems = (size_t)(Sp >> 7) * nRows;
  const size_t needBytes = lrBytes + sfElems * sizeof(uint32_t);
  // Count only our own reuse slots (Invariant: every block of a fold makes the identical dispatch decision).
  if (!roomFor(needBytes, {"fopm.lr12", "fopm.sf12"})) return false;

  const PackedW* pw = cachedWOut(key, wOut, ovf);
  if (!pw) return false;

  uint8_t* lrBuf = scratch<uint8_t>("fopm.lr12", lrBytes);
  uint32_t* sfBuf = scratch<uint32_t>("fopm.sf12", sfElems);
  fl90::PV_HACC_USED = true;
  return run(PAIR16, L, R, lrBuf, sfBuf, *pw, bias, norm, pair, n, S, ovf, STREAM);
}

}  // namespace af2opm12
#endif
