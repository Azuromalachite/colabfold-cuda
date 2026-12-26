// mx8hyb12host.cuh - host dispatcher and capture-safe weight cache for mx8hyb12_tu.cu.
// Included inside pairtrack.cuh when LF_MX8_HYBTRANS12 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "mx8hyb12.h"
#if LF_MX8_HYBTRANS12 && defined(LF_AF3_MAIN_TU)
namespace mx8hyb12 {

struct Packed {
  uint8_t* img = nullptr;
  void* sf = nullptr;
  const half* w1 = nullptr;
  const float* w2 = nullptr;
  int C = 0;
  int I = 0;
  bool w2H16 = false;
};

inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    if (capturingNow()) return false;
    state = ready() ? 1 : 0;
    if (state) {
      ovf = fl90::pvOvfDev();
      if (!ovf) state = 0;
    }
  }
  if (!state || !ovf) return false;
  ovfOut = ovf;
  return true;
}

inline int smCountOf() {
  static LF_TLS int sms = 0;
  if (!sms) {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  }
  return sms;
}

inline const Packed* packedWeights(const std::string& key, int C, int I, bool w2H16,
                                   const half* W1, const float* W2, unsigned* ovf) {
  static LF_TLS std::map<std::string, Packed> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, p] : cache) {
        if (p.img) CK(lfFree(p.img));
        if (p.sf)  CK(lfFree(p.sf));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.w1 == W1 && it->second.w2 == W2 &&
      it->second.C == C && it->second.I == I && it->second.w2H16 == w2H16) {
    return &it->second;
  }
  // Never allocate/free or pack weights on a cold miss while stream-capturing (avoids Wh() side-stream race & CAPTURE_MU conflict).
  if (capturingNow()) return nullptr;
  if (it != cache.end()) {
    if (it->second.img) CK(lfFree(it->second.img));
    if (it->second.sf)  CK(lfFree(it->second.sf));
    cache.erase(it);
  }
  Packed p{};
  p.w1 = W1; p.w2 = W2; p.C = C; p.I = I; p.w2H16 = w2H16;
  const size_t imgB = (C == C128) ? imgBytes128(I) : imgBytes256(I);
  const size_t sfB  = (C == C128) ? sfBytes128(I)  : sfBytes256(I);
  CK(keptMalloc(&p.img, imgB));
  CK(keptMalloc(&p.sf,  sfB));
  if (C == C128) packWeights128(W1, W2, p.img, reinterpret_cast<uint32_t*>(p.sf), I, ovf, STREAM);
  else           packWeights256(w2H16, W1, W2, p.img, reinterpret_cast<uint2*>(p.sf), I, ovf, STREAM);
  pdlMarkPack();
  return &(cache[key] = p);
}

inline bool run(const float* x, float* dst, size_t rows, int C, int I, const std::string& pre) {
  if (!fp8Tensor() || !PAIR16 || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (rows < 16384 || !x || !dst) return false;
  if (pre.compare(0, 11, "confidence.") == 0 ||
      pre.compare(0, 14, "ddeConfidence.") == 0 ||
      pre.compare(0, 9,  "affinity.") == 0)
    return false;
#if LF_MX8_HYBTRANS12 == 2
  if (!lfmath::allowApprox()) return false;
#endif
  if ((((uintptr_t)x | (uintptr_t)dst) & 15) != 0) return false;

  bool w2H16 = false;
  if (C == C128) {
    // C=128 default only (under --approx, f8a::transition8 runs ahead of us in pairtrack.cuh).
    if (lfmath::allowApprox() || x != dst || I <= 0 || (I % NC128) != 0 || !fitsSmem(SMEM128_BYTES))
      return false;
  } else if (C == C256) {
    // C=256 I>=1024 (Protenix-2); exclude Chai-1 (Job 6944 W1 sensitivity -> stays 100% SHA-256 bit-exact).
    if (M.flag("trunk.dialect.chaiMsaFeatures") || I < 1024 || (I % NC256) != 0 || !fitsSmem(SMEM256_BYTES))
      return false;
    // On GeForce sm_120 (RTX 5090, <=176 SMs), HMMA.F16 is 2x HMMA.F32 -> use guarded H16 W2 under --approx.
    // On Workstation PRO 6000 (>176 SMs) & Spark GB10 (cc==121), HMMA.F32 == HMMA.F16 -> keep exact BF16 W2!
    w2H16 = lfmath::allowApprox() && haccAllowed() && !LF_PAIR_FP16 &&
            (ccOf() == 120 && smCountOf() <= 176);
  } else {
    return false;
  }

  const std::string w1Key = pre + ".transition1";
  const std::string w2Key = pre + ".transition2";
  const std::string scKey = pre + ".inputLayerNormScale";
  const std::string ofKey = pre + ".inputLayerNormOffset";
  if (lenW(w1Key) != (size_t)2 * C * I || lenW(w2Key) != (size_t)I * C ||
      lenW(scKey) != (size_t)C || lenW(ofKey) != (size_t)C)
    return false;

  const float* sc = W(scKey);
  const float* of = W(ofKey);
  if (!sc || !of || (((uintptr_t)sc | (uintptr_t)of) & 15) != 0) return false;

  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;

  const half* W1 = Wh(w1Key);
  const float* W2 = W(w2Key);
  if (!W1 || !W2) return false;
  const std::string pKey = pre + (w2H16 ? ".mx8hyb12.h16" : ".mx8hyb12.bf16");
  const Packed* p = packedWeights(pKey, C, I, w2H16, W1, W2, ovf);
  if (!p) return false;

  fl90::PV_HACC_USED = true;
  if (C == C128)
    launch128(x, dst, sc, of, p->img, reinterpret_cast<const uint32_t*>(p->sf), rows, I, ovf, STREAM);
  else
    launch256(w2H16, x, dst, sc, of, p->img, reinterpret_cast<const uint2*>(p->sf), rows, I, ovf, STREAM);
  return true;
}

}  // namespace mx8hyb12
#endif
