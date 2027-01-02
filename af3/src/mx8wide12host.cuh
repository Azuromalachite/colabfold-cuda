// mx8wide12host.cuh - host dispatcher, weight caches, and wave-aware L2 scratch management for mx8wide12_tu.cu.
// Included inside pairtrack.cuh ONLY when LF_MXFP8_WIDE_SM12 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "mx8hyb12.h"
#include "nv4wide12.h"
#include "mx8wide12.h"
#if LF_MXFP8_WIDE_SM12 && defined(LF_AF3_MAIN_TU)
namespace mx8w12 {

struct Packed1P {
  uint8_t* w1_8 = nullptr; uint4* sf1 = nullptr;
  uint8_t* w2_8 = nullptr; uint32_t* sf2 = nullptr;
  const half* w1 = nullptr; const half* w2 = nullptr;
  int C = 0, I = 0;
};

struct Packed2P {
  uint8_t* w1_8 = nullptr; uint16_t* sf1 = nullptr;
  uint8_t* w2_8 = nullptr; uint16_t* sf2 = nullptr;
  const half* w1 = nullptr; const half* w2 = nullptr;
  int C = 0, I = 0;
};

inline bool ensureReady(int C, bool& onePass, unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    if (capturingNow()) return false;
    state = readyMask();
    if (state) { ovf = fl90::pvOvfDev(); if (!ovf) state = 0; }
  }
  if (!state) return false;
  if (onePass && !(state & onePassBit(C))) {
    if (C != 320 || !fitsSmem(SMEM_2P)) return false;
    onePass = false;   // Use the original C=320 packing and scratch path.
  }
  if (!onePass && !(state & TWO_PASS_BIT)) return false;
  ovfOut = ovf;
  return true;
}

inline const Packed1P* weights1P(const std::string& key, const half* W1, const half* W2, int C, int I, unsigned* ovf) {
  static LF_TLS std::map<std::string, Packed1P> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, p] : cache) {
        if (p.w1_8) CK(lfFree(p.w1_8));
        if (p.sf1)  CK(lfFree(p.sf1));
        if (p.w2_8) CK(lfFree(p.w2_8));
        if (p.sf2)  CK(lfFree(p.sf2));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.w1 == W1 && it->second.w2 == W2 && it->second.C == C && it->second.I == I)
    return &it->second;
  CaptureRelaxed scope;  // PLUMB law: packing first met inside CUDA Graph capture relaxes thread capture mode safely
  if (it != cache.end()) {
    if (it->second.w1_8) CK(lfFree(it->second.w1_8));
    if (it->second.sf1)  CK(lfFree(it->second.sf1));
    if (it->second.w2_8) CK(lfFree(it->second.w2_8));
    if (it->second.sf2)  CK(lfFree(it->second.sf2));
    cache.erase(it);
  }
  Packed1P e;
  e.w1 = W1; e.w2 = W2; e.C = C; e.I = I;
  CK(keptMalloc(&e.w1_8, w1Bytes1P(C, I)));
  CK(keptMalloc(&e.sf1,  sf1Count1P(C, I) * sizeof(uint4)));
  CK(keptMalloc(&e.w2_8, w2Bytes1P(C, I)));
  CK(keptMalloc(&e.sf2,  sf2Count1P(C, I) * sizeof(uint32_t)));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    pack1P(W1, W2, e.w1_8, e.sf1, e.w2_8, e.sf2, C, I, ovf, STREAM);
    pdlMarkPack();
  } else {
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    pack1P(W1, W2, e.w1_8, e.sf1, e.w2_8, e.sf2, C, I, ovf, side);
    CK(cudaStreamSynchronize(side));
  }
  return &(cache[key] = e);
}

inline const Packed2P* weights2P(const std::string& key, const half* W1, const half* W2, int C, int I, unsigned* ovf,
                                 bool needW2 = true) {
  static LF_TLS std::map<std::string, Packed2P> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, p] : cache) {
        if (p.w1_8) CK(lfFree(p.w1_8));
        if (p.sf1)  CK(lfFree(p.sf1));
        if (p.w2_8) CK(lfFree(p.w2_8));
        if (p.sf2)  CK(lfFree(p.sf2));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.w1 == W1 && it->second.w2 == W2 && it->second.C == C && it->second.I == I) {
    if (!needW2 || (it->second.w2_8 && it->second.sf2)) return &it->second;
    CaptureRelaxed scope;
    CK(keptMalloc(&it->second.w2_8, w2Bytes2P(C, I)));
    CK(keptMalloc(&it->second.sf2,  sf2Count2P(C, I) * sizeof(uint16_t)));
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    CK(cudaStreamIsCapturing(STREAM, &cap));
    if (cap == cudaStreamCaptureStatusNone) {
      pack2P(nullptr, W2, nullptr, nullptr, it->second.w2_8, it->second.sf2, C, I, ovf, STREAM);
      pdlMarkPack();
    } else {
      static LF_TLS cudaStream_t side = nullptr;
      if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
      pack2P(nullptr, W2, nullptr, nullptr, it->second.w2_8, it->second.sf2, C, I, ovf, side);
      CK(cudaStreamSynchronize(side));
    }
    return &it->second;
  }
  CaptureRelaxed scope;
  if (it != cache.end()) {
    if (it->second.w1_8) CK(lfFree(it->second.w1_8));
    if (it->second.sf1)  CK(lfFree(it->second.sf1));
    if (it->second.w2_8) CK(lfFree(it->second.w2_8));
    if (it->second.sf2)  CK(lfFree(it->second.sf2));
    cache.erase(it);
  }
  Packed2P e;
  e.w1 = W1; e.w2 = W2; e.C = C; e.I = I;
  CK(keptMalloc(&e.w1_8, w1Bytes2P(C, I)));
  CK(keptMalloc(&e.sf1,  sf1Count2P(C, I) * sizeof(uint16_t)));
  if (needW2) {
    CK(keptMalloc(&e.w2_8, w2Bytes2P(C, I)));
    CK(keptMalloc(&e.sf2,  sf2Count2P(C, I) * sizeof(uint16_t)));
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    pack2P(W1, needW2 ? W2 : nullptr, e.w1_8, e.sf1, e.w2_8, e.sf2, C, I, ovf, STREAM);
    pdlMarkPack();
  } else {
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    pack2P(W1, needW2 ? W2 : nullptr, e.w1_8, e.sf1, e.w2_8, e.sf2, C, I, ovf, side);
    CK(cudaStreamSynchronize(side));
  }
  return &(cache[key] = e);
}

inline size_t chunkRows2P(size_t rows, int C, int I) {
  static LF_TLS int sms = 0;
  static LF_TLS size_t l2Bytes = 0;
  if (!sms) {
    int dev = 0, s = 0, l2 = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev));
    CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
    sms = s > 0 ? s : 64;
    l2Bytes = l2 > 0 ? (size_t)l2 : (size_t)(24u * 1024u * 1024u);
  }
  // Keep X8 + G8 <= 50% of L2 cache (48 MB on RTX 5090 96 MB L2, 64 MB on PRO 6000, 12 MB on GB10)
  // and snap to exact full waves of DownRes (2 CTAs/SM) so every SM stays saturated on every chunk.
  const size_t budget = std::max<size_t>(8ull * 1024 * 1024, l2Bytes / 2u);
  const size_t rowBytes = (size_t)(C + I);
  const size_t gridN = (size_t)((C + 127) / 128);
  const size_t waveTiles = ((size_t)2 * (size_t)sms + gridN - 1) / gridN;
  const size_t maxTiles = std::max<size_t>(1, (budget / rowBytes) / 128);
  const size_t chunkTiles = (maxTiles >= waveTiles) ? (maxTiles / waveTiles) * waveTiles : maxTiles;
  const size_t chunk = std::min<size_t>(chunkTiles * 128, 65536);
  return std::min(rows, std::max<size_t>(128, chunk));
}

#if (LF_MXFP8_WIDE256_SM12 || LF_MXFP8_WIDE320_1P_SM12 || LF_MXFP8_WIDE_BM96_384_SM12) && (LF_MXFP8_WIDE_BM96_SM12 || LF_GOUT_MX8WIDE_SM12)
inline bool ensureReadyBM96(int bit, unsigned*& ovfOut) {
  static LF_TLS int devCached = -1;
  static LF_TLS int mask = 0;
  static LF_TLS unsigned* ovf = nullptr;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (dev != devCached) {
    if (capturingNow()) return false;
    mask = readyBM96Mask();
    if (mask) {
      ovf = fl90::pvOvfDev();
      if (!ovf) mask = 0;
    }
    devCached = dev;
  }
  if (!(mask & bit) || !ovf) return false;
  ovfOut = ovf;
  return true;
}

inline size_t smemBM96For(int C, bool withHeads, bool fuseGout = false) {
#if LF_MXFP8_WIDE256_SM12
  if (C == 256) return withHeads ? SMEM_BM96_256_HEADS : SMEM_BM96_256;
#endif
#if LF_MXFP8_WIDE320_1P_SM12
  if (C == 320) return SMEM_BM96_320;
#endif
#if LF_MXFP8_WIDE_BM96_384_SM12
  if (C == 384) return fuseGout ? SMEM_BM96_384_GOUT : SMEM_BM96_384;
#endif
  (void)withHeads; (void)fuseGout;
  return SIZE_MAX;
}

inline bool canBM96(size_t rows, int C) {
#if LF_MXFP8_WIDE_BM96_384_SM12
  const bool ccOk = (C == 384) ? (ccOf() == 120 || ccOf() == 121) : (ccOf() == 120);
#else
  const bool ccOk = (ccOf() == 120);
#endif
  if (!ccOk || rows < MIN_ROWS_BM96 || rows > (size_t)UINT32_MAX) return false;
  bool okC = false;
#if LF_MXFP8_WIDE256_SM12
  if (C == 256) okC = true;
#endif
#if LF_MXFP8_WIDE320_1P_SM12
  if (C == 320) okC = true;
#endif
#if LF_MXFP8_WIDE_BM96_384_SM12
  if (C == 384) okC = true;
#endif
  if (!okC || !fitsSmem(smemBM96For(C, false))) return false;
  const int sms = gemm16Sms();
  return sms > 0 && ((rows + 95u) / 96u) >= (size_t)sms * 4u;
}
#endif

#if LF_MX8_UP_NV4_DN_SM12
struct PackedUp8Dn4 {
  uint8_t* w2_4 = nullptr;
  uint32_t* sf2 = nullptr;
  float* dScale = nullptr;
  unsigned* amaxBits = nullptr;
  const half* w2 = nullptr;
  int C = 0, I = 0;
};
inline bool ensureUp8Dn4Ready(unsigned*& ovfOut) {
  static LF_TLS int devCached = -1;
  static LF_TLS int ok = 0;
  static LF_TLS unsigned* ovf = nullptr;
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  if (dev != devCached) {
    if (capturingNow()) return false;
    ok = up8dn4Ready() ? 1 : 0;
    if (ok) {
      ovf = fl90::pvOvfDev();
      if (!ovf) ok = 0;
    }
    devCached = dev;
  }
  if (!ok || !ovf) return false;
  ovfOut = ovf;
  return true;
}
inline const PackedUp8Dn4* weightsUp8Dn4(const std::string& key, const half* W2, int C, int I, unsigned* ovf) {
  auto freeE = [](PackedUp8Dn4& p) {
    if (p.w2_4) CK(lfFree(p.w2_4));
    if (p.sf2) CK(lfFree(p.sf2));
    if (p.dScale) CK(lfFree(p.dScale));
    if (p.amaxBits) CK(lfFree(p.amaxBits));
    p = {};
  };
  static LF_TLS std::map<std::string, PackedUp8Dn4> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([freeE] {
      for (auto& [k, v] : cache) freeE(v);
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.w2 == W2 && it->second.C == C && it->second.I == I)
    return &it->second;
  if (it != cache.end()) {
    CaptureRelaxed scope;
    freeE(it->second);
    cache.erase(it);
  }
  PackedUp8Dn4 e;
  e.w2 = W2; e.C = C; e.I = I;
  const int Np2 = (C + 127) & ~127;
  CK(keptMalloc(&e.w2_4, (size_t)Np2 * (size_t)(I / 2)));
  CK(keptMalloc(&e.sf2, (size_t)(I / 64) * (size_t)Np2 * sizeof(uint32_t)));
  CK(keptMalloc(&e.dScale, 2 * sizeof(float)));
  CK(keptMalloc(&e.amaxBits, sizeof(unsigned)));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  bool ok = false;
  if (cap == cudaStreamCaptureStatusNone) {
    ok = packUp8Dn4(W2, e.w2_4, e.sf2, e.dScale, e.amaxBits, C, I, ovf, STREAM);
    if (ok) pdlMarkPack();
  } else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    ok = packUp8Dn4(W2, e.w2_4, e.sf2, e.dScale, e.amaxBits, C, I, ovf, side);
    if (ok) CK(cudaStreamSynchronize(side));
  }
  if (!ok) {
    CaptureRelaxed scope;
    freeE(e);
    return nullptr;
  }
  return &(cache[key] = e);
}
#endif

inline bool covers256(const std::string& pre, int I, const std::string& model = "") {
#if LF_MXFP8_WIDE256_SM12
  const bool wideModel = MXFP8_WIDE_MODEL || model == "protenix2" || model == "chai1";
  if (!wideModel || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
#if LF_MXFP8_WIDE_SM12 == 2 || LF_MXFP8_WIDE256_SM12 == 2
  if (!lfmath::allowApprox()) return false;
#endif
  const bool isChai = M.flag("trunk.dialect.chaiMsaFeatures");
  if (isChai && !LF_MXFP8_WIDE256_CHAI) return false;
  if (!isChai && !LF_MXFP8_WIDE256_PROTENIX) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0 ||
      pre.compare(0, 9, "affinity.") == 0) return false;
  if (!supportedC(256) || I <= 0 || (I % 64) != 0) return false;
  bool onePass = use1P(256, I);
  if (!fitsSmem(onePass ? smemFor(256, I) : SMEM_2P)) return false;
  unsigned* ovf = nullptr;
  return ensureReady(256, onePass, ovf);
#else
  (void)pre; (void)I; (void)model;
  return false;
#endif
}

LF_ONCE_P bool run(const float* x, float* dst, size_t rows, int C, int I, const std::string& pre)
#if LF_BODY_P
{
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
#if LF_MXFP8_WIDE_SM12 == 2
  if (!lfmath::allowApprox()) return false;
#endif
#if LF_MXFP8_WIDE256_SM12 == 2
  if (C == 256 && !lfmath::allowApprox()) return false;
#endif
#if LF_MXFP8_WIDE256_SM12
  if (C == 256) {
    const bool isChai = M.flag("trunk.dialect.chaiMsaFeatures");
    if (isChai && !LF_MXFP8_WIDE256_CHAI) return false;
    if (!isChai && !LF_MXFP8_WIDE256_PROTENIX) return false;
  }
#endif
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  // Keep confidence heads exact 16-bit (PLUMB #8074969811: 8-bit confidence shifts Chai-1/Protenix-2/OpenDDE pTM/pLDDT).
  if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0) return false;
#if LF_MXFP8_WIDE256_SM12
  if (C == 256 && pre.compare(0, 9, "affinity.") == 0) return false;
#endif
  if (!supportedC(C) || I <= 0 || (I % 64) != 0) return false;
  if (rows < (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS || !x || !dst) return false;
  if ((((uintptr_t)x | (uintptr_t)dst) & 15) != 0) return false;
  bool onePass = use1P(C, I);
  if (C == 320 && onePass) {
    static LF_TLS int sms = 0;
    if (!sms) {
      int dev = 0, s = 0;
      CK(cudaGetDevice(&dev));
      CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev));
      sms = s > 0 ? s : 64;
    }
    onePass = sms >= MIN_SMS_1P_320 && rows >= MIN_ROWS_1P_320;
  }
  if (!fitsSmem(onePass ? smemFor(C, I) : SMEM_2P)) return false;
  if (lenW(pre + ".transition1") != (size_t)C * 2 * (size_t)I ||
      lenW(pre + ".transition2") != (size_t)I * (size_t)C)
    return false;

  unsigned* ovf = nullptr;
  if (!ensureReady(C, onePass, ovf)) return false;

  const half* W1 = Wh(pre + ".transition1");
  const half* W2 = Wh(pre + ".transition2");
  const float* sc = W(pre + ".inputLayerNormScale");
  const float* of = W(pre + ".inputLayerNormOffset");

#if LF_MXFP8_WIDE_BM96_384_SM12 && LF_MXFP8_WIDE_BM96_SM12
  if (C == 384 && (I <= 768 || rows >= MIN_ROWS_BM96_384_WIDE) && canBM96(rows, 384) &&
      sc && of && (((uintptr_t)sc | (uintptr_t)of) & 15u) == 0 &&
      rows <= SIZE_MAX / ((size_t)C * sizeof(P16))) {
    bool overlapOk = true;
    if (x != dst) {
      const size_t bytes = rows * (size_t)C * sizeof(P16);
      const uintptr_t x0 = reinterpret_cast<uintptr_t>(x), x1 = x0 + bytes;
      const uintptr_t d0 = reinterpret_cast<uintptr_t>(dst), d1 = d0 + bytes;
      overlapOk = !(x1 < x0 || d1 < d0 || (x0 < d1 && d0 < x1));
    }
    unsigned* ovfB = nullptr;
    if (overlapOk && ensureReadyBM96(BM96_1P_384_BIT, ovfB)) {
      const Packed1P* p = weights1P(pre + ".mx8w12.1p", W1, W2, C, I, ovfB);
      if (p && launch1PBM96(x, dst, sc, of, p->w1_8, p->sf1, p->w2_8, p->sf2, rows, C, I, ovfB, STREAM)) {
        CK(cudaGetLastError());
        fl90::PV_HACC_USED = true;
        return true;
      }
    }
  }
#endif

  if (onePass) {
    const Packed1P* p = weights1P(pre + ".mx8w12.1p", W1, W2, C, I, ovf);
    if (!p) return false;
    fl90::PV_HACC_USED = true;
#if (LF_MXFP8_WIDE256_SM12 || LF_MXFP8_WIDE320_1P_SM12) && LF_MXFP8_WIDE_BM96_SM12
    if ((C == 256 || C == 320) && canBM96(rows, C)) {
      unsigned* ovfB = nullptr;
      const int bmBit = (C == 256) ? BM96_1P_256_BIT : BM96_1P_320_BIT;
      if (ensureReadyBM96(bmBit, ovfB) &&
          launch1PBM96(x, dst, sc, of, p->w1_8, p->sf1, p->w2_8, p->sf2, rows, C, I, ovfB, STREAM)) {
        CK(cudaGetLastError());
        return true;
      }
    }
#endif
    return launch1P(x, dst, sc, of, p->w1_8, p->sf1, p->w2_8, p->sf2, rows, C, I, ovf, STREAM);
  }

#if LF_MX8_UP_NV4_DN_SM12
  const bool wantUp8Dn4 = NV4_C512_MODEL && C == 512 && I >= 128 && (I % 128) == 0 && approxAllowed(2) && lfmath::allowApprox() && ccOf() == 120;
#else
  const bool wantUp8Dn4 = false;
#endif
  const Packed2P* p = weights2P(pre + ".mx8w12.2p", W1, W2, C, I, ovf, !wantUp8Dn4);
  if (!p) return false;
  const size_t chunk = chunkRows2P(rows, C, I);
  const size_t chunkP = (chunk + 127) & ~size_t(127);
  uint8_t*  X8  = scratch<uint8_t>("tr.mx8wx",   chunk * (size_t)C);
  uint16_t* sfX = scratch<uint16_t>("tr.mx8wsfx", (size_t)(C / 64) * chunkP);
#if LF_MX8_UP_NV4_DN_SM12
  if (wantUp8Dn4) {
    unsigned* ovf4 = nullptr;
    if (ensureUp8Dn4Ready(ovf4)) {
      const PackedUp8Dn4* p4 = weightsUp8Dn4(pre + ".up8dn4", W2, C, I, ovf4);
      if (p4) {
        uint8_t*  G4  = scratch<uint8_t>("tr.nv4g",   chunk * (size_t)(I / 2));
        uint32_t* sfG4 = scratch<uint32_t>("tr.nv4sfg", (size_t)(I / 64) * chunkP);
        cudaError_t lerr = cudaSuccess;
        if (launchUp8Dn4(x, dst, sc, of, p->w1_8, p->sf1, p4->w2_4, p4->sf2, p4->dScale,
                         X8, sfX, G4, sfG4, rows, chunk, C, I, ovf4, STREAM, &lerr)) {
          fl90::PV_HACC_USED = true;
          return true;
        }
        if (lerr != cudaSuccess) CK(lerr);
      }
    }
  }
#endif
  if (!p->w2_8 || !p->sf2) {
    p = weights2P(pre + ".mx8w12.2p", W1, W2, C, I, ovf, true);
    if (!p) return false;
  }
  uint8_t*  G8  = scratch<uint8_t>("tr.mx8wg",   chunk * (size_t)I);
  uint16_t* sfG = scratch<uint16_t>("tr.mx8wsfg", (size_t)(I / 64) * chunkP);
  fl90::PV_HACC_USED = true;
  return launch2P(x, dst, sc, of, p->w1_8, p->sf1, p->w2_8, p->sf2, X8, sfX, G8, sfG, rows, chunk, C, I, ovf, STREAM);
}
#else
;
#endif

#if LF_MXFP8_GOUT_SM12 && (LF_MXFP8_WIDE256_SM12 || LF_MXFP8_WIDE320_1P_SM12 || LF_MXFP8_WIDE_BM96_384_SM12) && LF_GOUT_MX8WIDE_SM12
struct FuseGout {
  bool want = false;
  bool done = false;
  P16* pair = nullptr;
  size_t rows = 0;
  int C = 0;
  int I = 0;
  std::string trPre;
};
inline LF_TLS FuseGout FUSE_GOUT;

inline bool canArmGout(const std::string& attPre, const std::string& trPre,
                       const void* pair, size_t rows, int C, int I) {
#if LF_MXFP8_WIDE_BM96_384_SM12
  const bool ccOk = (C == 384) ? (ccOf() == 120 || ccOf() == 121) : (ccOf() == 120);
#else
  const bool ccOk = (ccOf() == 120);
#endif
  if (!PAIR16 || !MXFP8_GOUT_MODEL || !MXFP8_WIDE_MODEL || !fp8Tensor() || !ccOk)
    return false;
#if LF_MXFP8_GOUT_SM12 == 2 || LF_MXFP8_WIDE_SM12 == 2
  if (!lfmath::allowApprox()) return false;
#endif
#if LF_MXFP8_WIDE256_SM12 == 2
  if (C == 256 && !lfmath::allowApprox()) return false;
#endif
#if LF_MX8_HYBTRANS12 == 1
  return false;
#elif LF_MX8_HYBTRANS12 == 2
  if (lfmath::allowApprox()) return false;
#endif
#if LF_WIDE_NVFP4_SM12
  if (approxAllowed(2) && C >= ((ccOf() == 121) ? 320 : 384) &&
      nv4w12::eligiblePrefix(trPre) && fitsSmem(nv4w12::SMEM_2P)) {
    int nvMask = 0;
    unsigned* nvOvf = nullptr;
    if (nv4w12::ensureReady(nvMask, nvOvf) && (nvMask & nv4w12::TWO_PASS_BIT)) return false;
  }
#endif
  bool okC = false;
#if LF_MXFP8_WIDE256_SM12
  if (C == 256) {
    const bool isChai = M.flag("trunk.dialect.chaiMsaFeatures");
    if (isChai && !LF_MXFP8_WIDE256_CHAI) return false;
    if (!isChai && !LF_MXFP8_WIDE256_PROTENIX) return false;
    okC = true;
  }
#endif
#if LF_MXFP8_WIDE320_1P_SM12
  if (C == 320) {
    if (gemm16Sms() < MIN_SMS_1P_320) return false;
    okC = true;
  }
#endif
#if LF_MXFP8_WIDE_BM96_384_SM12
  if (C == 384) {
    if (I > 768 && rows < MIN_ROWS_BM96_384_WIDE) return false;
    okC = true;
  }
#endif
  if (!okC || C < LF_MXFP8_GOUT_MIN_C || I <= 0 || (I % 64) != 0 || !pair) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (mx8go12::isExcludedPrefix(attPre) || mx8go12::isExcludedPrefix(trPre)) return false;
  if (rows < MIN_ROWS_GOUT_WIDE || rows < (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS ||
      rows > (size_t)UINT32_MAX) return false;
  if (!canBM96(rows, C)) return false;
  const bool needHeadsSmem = (C == 256) && (LF_GOUT_MX8WIDE_HEADS_SM12 != 0);
  if (((uintptr_t)pair & 15u) != 0 || !fitsSmem(smemBM96For(C, needHeadsSmem, true))) return false;
  if (lenW(attPre + ".outputProjection") != (size_t)C * (size_t)C) return false;
  if (lenW(trPre + ".transition1") != (size_t)C * 2 * (size_t)I ||
      lenW(trPre + ".transition2") != (size_t)I * (size_t)C ||
      lenW(trPre + ".inputLayerNormScale") != (size_t)C ||
      lenW(trPre + ".inputLayerNormOffset") != (size_t)C)
    return false;
  unsigned* ovf = nullptr;
#if LF_MXFP8_WIDE_BM96_384_SM12
  const int gBit = (C == 256) ? BM96_GOUT_256_BIT : ((C == 320) ? BM96_GOUT_320_BIT : BM96_GOUT_384_BIT);
#else
  const int gBit = (C == 256) ? BM96_GOUT_256_BIT : BM96_GOUT_320_BIT;
#endif
  return ensureReadyBM96(gBit, ovf);
}

inline bool tryRunGout(const std::string& attPre, const P16* g16, P16* pairDst,
                       size_t prs, int Wd, int C) {
  if (!FUSE_GOUT.want || FUSE_GOUT.done) return false;
  if (Wd != C || C != FUSE_GOUT.C || prs != FUSE_GOUT.rows || pairDst != FUSE_GOUT.pair) return false;
  if (!g16 || !pairDst || (((uintptr_t)g16 | (uintptr_t)pairDst) & 15u) != 0) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  unsigned* ovf = nullptr;
#if LF_MXFP8_WIDE_BM96_384_SM12
  const int gBit = (C == 256) ? BM96_GOUT_256_BIT : ((C == 320) ? BM96_GOUT_320_BIT : BM96_GOUT_384_BIT);
#else
  const int gBit = (C == 256) ? BM96_GOUT_256_BIT : BM96_GOUT_320_BIT;
#endif
  if (!ensureReadyBM96(gBit, ovf)) return false;

  const float* WoutF32 = W(attPre + ".outputProjection");
  if (!WoutF32) return false;
  const mx8go12::Packed* po = mx8go12::packedWeights(attPre + ".mx8go12", WoutF32, C, C, ovf);
  if (!po) return false;

  const std::string& trPre = FUSE_GOUT.trPre;
  const int I = FUSE_GOUT.I;
  const half* W1 = Wh(trPre + ".transition1");
  const half* W2 = Wh(trPre + ".transition2");
  const float* sc = W(trPre + ".inputLayerNormScale");
  const float* of = W(trPre + ".inputLayerNormOffset");
  if (!W1 || !W2 || !sc || !of || (((uintptr_t)sc | (uintptr_t)of) & 15u) != 0) return false;
  const Packed1P* pw = weights1P(trPre + ".mx8w12.1p", W1, W2, C, I, ovf);
  if (!pw) return false;

  const float* hSc = nullptr;
  const float* hOf = nullptr;
  const half*  hW  = nullptr;
  float*       hOut = nullptr;
#if LF_TRANS_HEADS && LF_GOUT_MX8WIDE_HEADS_SM12
  if (C == 256 && PAIR16 && TRANS_HEADS.arm && prs == TRANS_HEADS.rows && !TRANS_HEADS.made) {
    TRANS_HEADS.arm();
    if (TRANS_HEADS.scale && TRANS_HEADS.offset && TRANS_HEADS.w && TRANS_HEADS.out &&
        (((uintptr_t)TRANS_HEADS.scale | (uintptr_t)TRANS_HEADS.offset | (uintptr_t)TRANS_HEADS.w) & 15u) == 0 &&
        (((uintptr_t)TRANS_HEADS.out) & 3u) == 0) {
      hSc = TRANS_HEADS.scale;
      hOf = TRANS_HEADS.offset;
      hW  = TRANS_HEADS.w;
      hOut = TRANS_HEADS.out;
    }
  }
#endif
  const bool ok = launchGoutWide(C, &po->tmW, reinterpret_cast<const uint4*>(po->sfW),
                                 pw->w1_8, pw->sf1, pw->w2_8, pw->sf2,
                                 g16, pairDst, sc, of, prs, I, ovf, STREAM,
                                 hSc, hOf, hW, hOut);
  if (ok) {
    CK(cudaGetLastError());
    fl90::PV_HACC_USED = true;
    FUSE_GOUT.done = true;
    if (hOut) TRANS_HEADS.made = true;
  }
  return ok;
}
#endif

}  // namespace mx8w12
#endif
