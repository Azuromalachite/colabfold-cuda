// ef2trans12host.cuh - Host dispatcher & weight cache for Blackwell/Ada cf-ef2 single-pass C=256 SwiGLU pair transition.
// Included inside ef2/src/trunk.cuh when LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU).
#pragma once
#include "ef2trans12.h"
#include "ef2mx8.h"
#if LF_EF2_TRANS12 && defined(LF_EF2_MAIN_TU)

namespace ef2tr12 {

inline cudaStream_t packSideStream() {
  static LF_TLS cudaStream_t s = nullptr;
  if (!s) {
    CaptureRelaxed scope;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  }
  return s;
}

inline cudaEvent_t packSyncEvent() {
  static LF_TLS cudaEvent_t ev = nullptr;
  if (!ev) {
    CaptureRelaxed scope;
    CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
  }
  return ev;
}

inline bool ensureReady(bool sm89) {
  static LF_TLS int stDev = -1;
  static LF_TLS int st = -1;
  static LF_TLS bool stSm89 = false;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
  if (st < 0 || stDev != dev || stSm89 != sm89) {
    if (capturingNow()) return false;
    st = ready(sm89) ? 1 : 0;
    stDev = dev;
    stSm89 = sm89;
  }
  return st == 1;
}

inline LF_TLS bool OVF_OFF = false;
inline LF_TLS bool OVF_HOLD = false;
inline LF_TLS bool OVF_USED = false;

inline unsigned*& ovfSlot() {
  static LF_TLS unsigned* d = nullptr;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      if (d) { CK(lfFree(d)); d = nullptr; }
    });
    hooked = true;
  }
  return d;
}

inline unsigned* ovfDev() {
  unsigned*& d = ovfSlot();
  if (!d) {
    if (capturingNow()) return nullptr;
    if (keptMalloc(&d, sizeof(unsigned)) != cudaSuccess) { cudaGetLastError(); return nullptr; }
    CK(cudaMemsetAsync(d, 0, sizeof(unsigned), STREAM));
  }
  return d;
}

// Exclude L4 (58 SMs, 16F/32F~1.035x) and datacenter L40/L40S/RTX 6000 Ada (142 SMs, fmla32=0).
inline bool mma8hSm89Ok() {
#if LF_EF2_MMA8H_SM89 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
  if (!LF_EF2_TRANS89 || ccOf() != 89) return false;
  static LF_TLS int stDev = -1;
  static LF_TLS int stOk = -1;
  int dev = -1;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) { (void)cudaGetLastError(); return false; }
  if (stDev != dev || stOk < 0) {
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    stOk = (sms >= 60 && sms != 142) ? 1 : 0;
    stDev = dev;
  }
  return stOk == 1;
#else
  return false;
#endif
}

// OVF_HOLD excludes the fused transition on the full model. The older E4M3
// kernels can still report to the same rerun. OVF_OFF disables all three.
inline unsigned* halfSumsOvf() {
  if (OVF_OFF || !lfmath::allowApprox()) return nullptr;
  if (ccOf() != 120 && !mma8hSm89Ok()) return nullptr;
  unsigned* d = ovfDev();
  if (d) OVF_USED = true;
  return d;
}

inline void resetJobOvf() {
  OVF_OFF = false;
  OVF_HOLD = false;
  OVF_USED = false;
  if (unsigned* d = ovfSlot()) {
    if (!capturingNow()) CK(cudaMemsetAsync(d, 0, sizeof(unsigned), STREAM));
  }
}

inline bool overflowed() {
  if (!OVF_USED || OVF_OFF || capturingNow()) return false;
  unsigned v = 0u;
  if (unsigned* d = ovfSlot()) {
    CK(cudaMemcpyAsync(&v, d, sizeof(v), cudaMemcpyDeviceToHost, STREAM));
    CK(cudaStreamSynchronize(STREAM));
    if (v) CK(cudaMemsetAsync(d, 0, sizeof(unsigned), STREAM));
  }
  OVF_USED = false;
  return v != 0u;
}

inline const PackedW* cachedWeights(const std::string& Tn, int I, unsigned* ovf, bool sm89
#if LF_EF2_TRANS_W2H_SM89 && LF_EF2_MMA8H_SM89
                                   , bool w2Safe = false
#endif
                                   ) {
  struct CacheEntry { PackedW pw; bool ok = false; bool nonFinite = false; };
  static LF_TLS std::map<std::string, CacheEntry> cache;
  static LF_TLS uint32_t* dTmp3 = nullptr;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.pw.w1) CK(lfFree(kv.second.pw.w1));
        if (kv.second.pw.w2) CK(lfFree(kv.second.pw.w2));
      }
      cache.clear();
      if (dTmp3) { CK(lfFree(dTmp3)); dTmp3 = nullptr; }
    });
    hooked = true;
  }
#if LF_EF2_TRANS_W2H_SM89 && LF_EF2_MMA8H_SM89
  const std::string cacheKey = w2Safe ? (Tn + "#w2h") : Tn;
#else
  const std::string& cacheKey = Tn;
#endif
  auto it = cache.find(cacheKey);
  if (it != cache.end()) {
    const CacheEntry& ce = it->second;
#if LF_EF2_TRANS_W2H_SM89 && LF_EF2_MMA8H_SM89
    const bool safeMatch = (ce.pw.w2Safe == w2Safe);
#else
    const bool safeMatch = true;
#endif
    if (ce.pw.I == I && ce.pw.sm89 == sm89 && safeMatch) {
      if (ce.ok) return &ce.pw;
      if (ce.nonFinite) {
        if (capturingNow()) return nullptr;
        OVF_USED = true;
        if (ovf) {
          static const unsigned one = 1u;
          CK(cudaMemcpyAsync(ovf, &one, sizeof(one), cudaMemcpyHostToDevice, STREAM));
        }
      }
    }
    return nullptr;
  }
  if (capturingNow()) return nullptr;

  const half* dW1 = Fh(Tn + "transition1");
  const half* dW2 = Fh(Tn + "transition2");
  if (!dW1 || !dW2) return nullptr;

#if LF_EF2_TRANS_W2H_SM89 && LF_EF2_MMA8H_SM89
  constexpr size_t tmpCap = 4 * sizeof(uint32_t);
#else
  constexpr size_t tmpCap = 3 * sizeof(uint32_t);
#endif
  if (!dTmp3 && keptMalloc(&dTmp3, tmpCap) != cudaSuccess) { cudaGetLastError(); return nullptr; }
  const size_t nch = (size_t)(I / 64);
  const size_t b1 = nch * 128 * C_WIDTH;
  const size_t b2 = (size_t)C_WIDTH * I;
  uint8_t *w1Dst = nullptr, *w2Dst = nullptr;
  if (keptMalloc(&w1Dst, b1) != cudaSuccess) { cudaGetLastError(); return nullptr; }
  if (keptMalloc(&w2Dst, b2) != cudaSuccess) { cudaGetLastError(); CK(lfFree(w1Dst)); return nullptr; }

  // Ensure lazy Fh() conversions on STREAM finish before packSide reads dW1/dW2.
  cudaStream_t pStream = packSideStream();
  cudaEvent_t ev = packSyncEvent();
  CK(cudaEventRecord(ev, STREAM));
  CK(cudaStreamWaitEvent(pStream, ev, 0));

  PackedW pw{};
  bool ok = false;
  bool nonFinite = false;
  {
    CaptureRelaxed scope;
#if LF_EF2_TRANS_W2H_SM89 && LF_EF2_MMA8H_SM89
    ok = packWeights(dW1, dW2, I, w1Dst, w2Dst, pw, ovf, pStream, dTmp3, sm89, &nonFinite, w2Safe);
#else
    ok = packWeights(dW1, dW2, I, w1Dst, w2Dst, pw, ovf, pStream, dTmp3, sm89, &nonFinite);
#endif
  }
  if (!ok) {
    CK(lfFree(w1Dst));
    CK(lfFree(w2Dst));
    if (nonFinite) {
      OVF_USED = true;  // preserve sticky overflow report when packWeights flagged non-finite weights
      PackedW key{};
      key.I = I;
      key.sm89 = sm89;
#if LF_EF2_TRANS_W2H_SM89 && LF_EF2_MMA8H_SM89
      key.w2Safe = w2Safe;
#endif
      cache[cacheKey] = CacheEntry{key, false, true};
    }
    return nullptr;
  }
  cache[cacheKey] = CacheEntry{pw, true, false};
  return &cache[cacheKey].pw;
}

inline bool run(float* pair, size_t P, int C, int I, const std::string& Tn) {
  const bool sm89 = (LF_EF2_TRANS89 && ccOf() == 89);
  if (OVF_OFF || OVF_HOLD || (!sm89 && ccMajor() != 12) || !PAIR16 || !fp8Tensor()) return false;
  if (C != C_WIDTH || I < 64 || (I & 63) != 0 || P == 0 || !pair) return false;
  const float* lnS = F(Tn + "inputLayerNormScale");
  const float* lnO = F(Tn + "inputLayerNormOffset");
  if (!lnS || !lnO) return false;
  if ((((uintptr_t)pair | (uintptr_t)lnS | (uintptr_t)lnO) & 15) != 0) return false;
  const size_t needSmem = sm89 ? SMEM_89 : SMEM;
  if (!fitsSmem(needSmem) || !ensureReady(sm89)) return false;
  unsigned* ovf = ovfDev();
  if (!ovf) return false;
#if LF_EF2_MMA8H_SM89 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
  const bool recycles89 = (!Tn.compare(0, 7, "blocks/") || !Tn.compare(0, 17, "lmEncoder/blocks/"));
  const bool useH16Sm89 = sm89 && !OVF_OFF && !OVF_HOLD && recycles89 && mma8hSm89Ok() && approxAllowed(2);
#endif
#if LF_EF2_TRANS_W2H_SM89 && LF_EF2_MMA8H_SM89 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
  const PackedW* pw = cachedWeights(Tn, I, ovf, sm89, useH16Sm89);
#else
  const PackedW* pw = cachedWeights(Tn, I, ovf, sm89);
#endif
  if (!pw) return false;
  OVF_USED = true;
#if LF_EF2_TRANS12_H16W1 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
  const bool recycles = (!Tn.compare(0, 7, "blocks/") || !Tn.compare(0, 17, "lmEncoder/blocks/"));
  if (!OVF_OFF && !OVF_HOLD && recycles && ccOf() == 120 && approxAllowed(2)) {
    launchH16W1(*pw, reinterpret_cast<__nv_bfloat16*>(pair), lnS, lnO, P, ovf, STREAM);
    return true;
  }
#endif
#if LF_EF2_MMA8H_SM89 && defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__ >= 1208)
  if (useH16Sm89) {
    launchH16W1Sm89(*pw, reinterpret_cast<__nv_bfloat16*>(pair), lnS, lnO, P, ovf, STREAM);
    return true;
  }
#endif
#if LF_EF2_TRANS12_BM128 && defined(LF_EF2_MAIN_TU)
  if (!sm89 && ef2tr12bm128::runFast(pw->tmW1, pw->tmW2, pw->invS1, pw->invS2,
                                     reinterpret_cast<__nv_bfloat16*>(pair), lnS, lnO, P, pw->I, ovf)) {
    return true;
  }
#endif
#if LF_EF2_MX8_SM12 && defined(LF_EF2_MAIN_TU)
  if (sm89 || !ef2mx8::launchEf2Trans1P(pw->tmW1, pw->tmW2, pw->invS1, pw->invS2,
                                reinterpret_cast<__nv_bfloat16*>(pair), lnS, lnO, P, pw->I, ovf, STREAM))
#endif
    launch(*pw, reinterpret_cast<__nv_bfloat16*>(pair), lnS, lnO, P, ovf, STREAM);
  return true;
}

}  // namespace ef2tr12
#endif
