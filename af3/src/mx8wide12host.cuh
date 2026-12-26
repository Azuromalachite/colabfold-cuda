// mx8wide12host.cuh - host dispatcher, weight caches, and wave-aware L2 scratch management for mx8wide12_tu.cu.
// Included inside pairtrack.cuh ONLY when LF_MXFP8_WIDE_SM12 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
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

inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    if (capturingNow()) return false;
    state = ready() ? 1 : 0;
    if (state) { ovf = fl90::pvOvfDev(); if (!ovf) state = 0; }
  }
  if (!state) return false;
  ovfOut = ovf;
  return true;
}

inline const Packed1P* weights1P(const std::string& key, const half* W1, const half* W2, int C, int I, unsigned* ovf) {
  static LF_TLS std::map<std::string, Packed1P> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, p] : cache) {
        if (p.w1_8) CK(cudaFree(p.w1_8));
        if (p.sf1)  CK(cudaFree(p.sf1));
        if (p.w2_8) CK(cudaFree(p.w2_8));
        if (p.sf2)  CK(cudaFree(p.sf2));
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
    if (it->second.w1_8) CK(cudaFree(it->second.w1_8));
    if (it->second.sf1)  CK(cudaFree(it->second.sf1));
    if (it->second.w2_8) CK(cudaFree(it->second.w2_8));
    if (it->second.sf2)  CK(cudaFree(it->second.sf2));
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

inline const Packed2P* weights2P(const std::string& key, const half* W1, const half* W2, int C, int I, unsigned* ovf) {
  static LF_TLS std::map<std::string, Packed2P> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, p] : cache) {
        if (p.w1_8) CK(cudaFree(p.w1_8));
        if (p.sf1)  CK(cudaFree(p.sf1));
        if (p.w2_8) CK(cudaFree(p.w2_8));
        if (p.sf2)  CK(cudaFree(p.sf2));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.w1 == W1 && it->second.w2 == W2 && it->second.C == C && it->second.I == I)
    return &it->second;
  CaptureRelaxed scope;
  if (it != cache.end()) {
    if (it->second.w1_8) CK(cudaFree(it->second.w1_8));
    if (it->second.sf1)  CK(cudaFree(it->second.sf1));
    if (it->second.w2_8) CK(cudaFree(it->second.w2_8));
    if (it->second.sf2)  CK(cudaFree(it->second.sf2));
    cache.erase(it);
  }
  Packed2P e;
  e.w1 = W1; e.w2 = W2; e.C = C; e.I = I;
  CK(keptMalloc(&e.w1_8, w1Bytes2P(C, I)));
  CK(keptMalloc(&e.sf1,  sf1Count2P(C, I) * sizeof(uint16_t)));
  CK(keptMalloc(&e.w2_8, w2Bytes2P(C, I)));
  CK(keptMalloc(&e.sf2,  sf2Count2P(C, I) * sizeof(uint16_t)));
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    pack2P(W1, W2, e.w1_8, e.sf1, e.w2_8, e.sf2, C, I, ovf, STREAM);
    pdlMarkPack();
  } else {
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    pack2P(W1, W2, e.w1_8, e.sf1, e.w2_8, e.sf2, C, I, ovf, side);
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

inline bool run(const float* x, float* dst, size_t rows, int C, int I, const std::string& pre) {
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
#if LF_MXFP8_WIDE_SM12 == 2
  if (!lfmath::allowApprox()) return false;
#endif
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  // Keep confidence heads exact 16-bit (PLUMB #8074969811: 8-bit confidence shifts Chai-1/Protenix-2/OpenDDE pTM/pLDDT).
  if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0) return false;
  if (!supportedC(C) || I <= 0 || (I % 64) != 0) return false;
  if (rows < (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS || !x || !dst) return false;
  if ((((uintptr_t)x | (uintptr_t)dst) & 15) != 0) return false;
  if (!fitsSmem(smemFor(C, I))) return false;
  if (lenW(pre + ".transition1") != (size_t)C * 2 * (size_t)I ||
      lenW(pre + ".transition2") != (size_t)I * (size_t)C)
    return false;

  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;

  const half* W1 = Wh(pre + ".transition1");
  const half* W2 = Wh(pre + ".transition2");
  const float* sc = W(pre + ".inputLayerNormScale");
  const float* of = W(pre + ".inputLayerNormOffset");

  if (use1P(C, I)) {
    const Packed1P* p = weights1P(pre + ".mx8w12.1p", W1, W2, C, I, ovf);
    if (!p) return false;
    fl90::PV_HACC_USED = true;
    return launch1P(x, dst, sc, of, p->w1_8, p->sf1, p->w2_8, p->sf2, rows, C, I, ovf, STREAM);
  }

  const Packed2P* p = weights2P(pre + ".mx8w12.2p", W1, W2, C, I, ovf);
  if (!p) return false;
  const size_t chunk = chunkRows2P(rows, C, I);
  const size_t chunkP = (chunk + 127) & ~size_t(127);
  uint8_t*  X8  = scratch<uint8_t>("tr.mx8wx",   chunk * (size_t)C);
  uint16_t* sfX = scratch<uint16_t>("tr.mx8wsfx", (size_t)(C / 64) * chunkP);
  uint8_t*  G8  = scratch<uint8_t>("tr.mx8wg",   chunk * (size_t)I);
  uint16_t* sfG = scratch<uint16_t>("tr.mx8wsfg", (size_t)(I / 64) * chunkP);
  fl90::PV_HACC_USED = true;
  return launch2P(x, dst, sc, of, p->w1_8, p->sf1, p->w2_8, p->sf2, X8, sfX, G8, sfG, rows, chunk, C, I, ovf, STREAM);
}

}  // namespace mx8w12
#endif
