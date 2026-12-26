// mx8grid12host.cuh - host dispatcher, capture-safe per-weight cache, and L2-aware scratch management for mx8grid12_tu.cu.
// Included inside pairtrack.cuh ONLY when LF_MXFP8_GRID_SM12 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "mx8grid12.h"
#if LF_MXFP8_GRID_SM12 && defined(LF_AF3_MAIN_TU)
namespace mx8g12 {

struct Packed {
  uint8_t* w8 = nullptr;
  uint16_t* sfW = nullptr;
  CUtensorMap tmW{};
  const half* wSrc = nullptr;
  int K = 0, N = 0;
};

inline bool supportedK(int K) {
  return K == 256 || K == 320 || K == 384 || K == 448 || K == 512;
}

inline bool isConfPrefix(const std::string& pre) {
  return pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0;
}

inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    if (capturingNow()) return false;
    state = ready() ? 1 : 0;
    if (state) { ovf = fl90::pvOvfDev(); if (!ovf) state = 0; }
  }
  if (!state || !ovf) return false;
  ovfOut = ovf;
  return true;
}

inline const Packed* packedWeights(const std::string& key, const half* W, int K, int N, unsigned* ovf) {
  static LF_TLS std::map<std::string, Packed> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) {
        if (v.w8) CK(cudaFree(v.w8));
        if (v.sfW) CK(cudaFree(v.sfW));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.wSrc == W && it->second.K == K && it->second.N == N)
    return &it->second;
  if (it != cache.end()) {
    CaptureRelaxed scope;
    if (it->second.w8) CK(cudaFree(it->second.w8));
    if (it->second.sfW) CK(cudaFree(it->second.sfW));
    cache.erase(it);
  }
  const int nT = (N + 127) >> 7;
  const int nk64 = K >> 6;
  Packed p{};
  p.wSrc = W; p.K = K; p.N = N;
  CK(keptMalloc(&p.w8, (size_t)nT * 128 * (size_t)K));
  CK(keptMalloc(&p.sfW, (size_t)nT * (size_t)nk64 * 128 * sizeof(uint16_t)));
  if (!encodeWeightMap(&p.tmW, p.w8, K, N)) {
    CaptureRelaxed scope;
    CK(cudaFree(p.w8));
    CK(cudaFree(p.sfW));
    return nullptr;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    packWeights(W, p.w8, p.sfW, K, N, ovf, STREAM);
    pdlMarkPack();
  } else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    packWeights(W, p.w8, p.sfW, K, N, ovf, side);
    CK(cudaStreamSynchronize(side));
  }
  return &(cache[key] = p);
}

inline int chunkRows(size_t prs, int K, int N, bool isOut) {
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
  const size_t budget = std::max<size_t>(4ull * 1024 * 1024, isOut ? l2Bytes / 6u : l2Bytes / 3u);
  const size_t nT = (size_t)((N + 127) / 128);
  const size_t waveTiles = std::max<size_t>(1, ((size_t)2 * (size_t)sms + nT - 1) / nT);
  const size_t maxTiles = std::max<size_t>(1, (budget / (size_t)K) / 128u);
  const size_t chunkTiles = (maxTiles >= waveTiles) ? (maxTiles / waveTiles) * waveTiles : maxTiles;
  const size_t ch = std::min<size_t>(std::max<size_t>(128, chunkTiles * 128u), 65536u);
  return (int)std::min<size_t>(prs, ch);
}

inline bool canPairIn(const std::string& pre, const float* pair, int n, int C, int Wd, int heads, size_t pairs) {
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isConfPrefix(pre)) return false;
  if (C < LF_MXFP8_GRID_MIN_C || !supportedK(C) || Wd <= 0 || (4 * Wd) % 64 != 0) return false;
  if (heads <= 0 || heads > 16 || n <= 0 || pairs < 16384 || pairs > (size_t)UINT32_MAX) return false;
  if (!pair || (((uintptr_t)pair) & 15u) != 0 || !fitsSmem(SMEM)) return false;
  if ((((uintptr_t)W(pre + ".actNormScale") | (uintptr_t)W(pre + ".actNormOffset")) & 7u) != 0) return false;
  if (hasW(pre + ".gatingQueryBias") && (((uintptr_t)W(pre + ".gatingQueryBias")) & 7u) != 0) return false;
  const std::string qk = qkvgWeight(pre, C, Wd, true);
  if (lenW(qk) != (size_t)C * (size_t)(4 * Wd)) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  return packedWeights(pre + ".mx8gi12", Wh(qk), C, 4 * Wd, ovf) != nullptr;
}

inline bool runGridInPair(const std::string& pre, const float* pair,
                          const float* lnScale, const float* lnOffset,
                          const half* Wqkvg, const float* gateBias, half* qkvgOut,
                          int n, size_t r0, size_t rows, int C, int Wd, bool tr) {
  const size_t prs = rows * (size_t)n;
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isConfPrefix(pre)) return false;
  if (C < LF_MXFP8_GRID_MIN_C || !supportedK(C) || Wd <= 0 || (4 * Wd) % 64 != 0) return false;
  if (!pair || !lnScale || !lnOffset || !Wqkvg || !qkvgOut || prs == 0 || prs > (size_t)UINT32_MAX) return false;
  if ((((uintptr_t)pair | (uintptr_t)qkvgOut) & 15u) != 0) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 7u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const Packed* p = packedWeights(pre + ".mx8gi12", Wqkvg, C, 4 * Wd, ovf);
  if (!p) return false;

  const int N = 4 * Wd;
  const int rChunk = chunkRows(prs, C, N, false);
  const int allocPad = (rChunk + 127) & ~127;
  uint8_t* x8 = scratch<uint8_t>("grid.mx8x", (size_t)allocPad * (size_t)C);
  uint16_t* sfX = scratch<uint16_t>("grid.mx8sfx", (size_t)(C >> 6) * (size_t)allocPad);
  if ((((uintptr_t)x8) & 15u) != 0) return false;

  const bool ok = launchGridInPair(C, tr, pair, lnScale, lnOffset, &p->tmW, p->sfW, gateBias, qkvgOut,
                                   x8, sfX, n, r0, rows, N, Wd, rChunk, ovf, STREAM);
  if (ok) fl90::PV_HACC_USED = true;
  return ok;
}

inline bool runGridInAct(const std::string& pre, const half* act, const half* Wqkvg,
                         const float* gateBias, half* qkvgOut, size_t prs, int C, int Wd) {
  if (!MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (ccOf() == 121 && C < 320) return false;  // Gate-0 GB10: ACT C=256 is 0.93x (PairIn still wins 1.5x!)
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isConfPrefix(pre)) return false;
  if (C < LF_MXFP8_GRID_MIN_C || !supportedK(C) || Wd <= 0 || (4 * Wd) % 64 != 0) return false;
  if (!act || !Wqkvg || !qkvgOut || prs < 16384 || !fitsSmem(SMEM)) return false;
  if ((((uintptr_t)act | (uintptr_t)qkvgOut) & 15u) != 0) return false;
  if (gateBias && (((uintptr_t)gateBias) & 7u) != 0) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const Packed* p = packedWeights(pre + ".mx8gi12", Wqkvg, C, 4 * Wd, ovf);
  if (!p) return false;

  const int N = 4 * Wd;
  const int rChunk = chunkRows(prs, C, N, false);
  const int allocPad = (rChunk + 127) & ~127;
  uint8_t* x8 = scratch<uint8_t>("grid.mx8x", (size_t)allocPad * (size_t)C);
  uint16_t* sfX = scratch<uint16_t>("grid.mx8sfx", (size_t)(C >> 6) * (size_t)allocPad);
  if ((((uintptr_t)x8) & 15u) != 0) return false;

  const bool ok = launchGridInAct(C, act, &p->tmW, p->sfW, gateBias, qkvgOut,
                                  x8, sfX, prs, N, Wd, rChunk, ovf, STREAM);
  if (ok) fl90::PV_HACC_USED = true;
  return ok;
}

inline bool runGridOutTrChunk(const std::string& pre, const P16* g16, const half* Wout,
                              float* pairRaw, int C, int Wd, int n, size_t r0, size_t rows) {
  const size_t prs = rows * (size_t)n;
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isConfPrefix(pre)) return false;
  if (C < LF_MXFP8_GRID_MIN_C || C <= 0 || (C % 64) != 0 || !supportedK(Wd)) return false;
  if (!g16 || !Wout || !pairRaw || n <= 0 || rows == 0 || rows >= (size_t)n) return false;
  if (prs < 16384 || prs > (size_t)INT32_MAX || !fitsSmem(SMEM)) return false;
  if (lenW(pre + ".outputProjection") != (size_t)Wd * (size_t)C) return false;
  if ((((uintptr_t)g16 | (uintptr_t)pairRaw) & 15u) != 0) return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const Packed* p = packedWeights(pre + ".mx8go12", Wout, Wd, C, ovf);
  if (!p) return false;

  const int rChunk = chunkRows(prs, Wd, C, true);
  const int allocPad = (rChunk + 127) & ~127;
  uint8_t* x8 = scratch<uint8_t>("grid.mx8x", (size_t)allocPad * (size_t)Wd);
  uint16_t* sfX = scratch<uint16_t>("grid.mx8sfx", (size_t)(Wd >> 6) * (size_t)allocPad);
  if ((((uintptr_t)x8) & 15u) != 0) return false;

  const bool ok = launchGridOutTrChunk(Wd, g16, &p->tmW, p->sfW, pairRaw, x8, sfX,
                                       C, n, r0, rows, rChunk, ovf, STREAM);
  if (ok) fl90::PV_HACC_USED = true;
  return ok;
}

}  // namespace mx8g12
#endif
