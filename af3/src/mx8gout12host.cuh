// mx8gout12host.cuh - host dispatcher and capture-safe per-weight cache for mx8gout12_tu.cu.
// Included inside pairtrack.cuh ONLY when LF_MXFP8_GOUT_SM12 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "mx8gout12.h"
#if LF_MXFP8_GOUT_SM12 && defined(LF_AF3_MAIN_TU)
#include <map>
#include <string>

namespace mx8go12 {

struct RelaxedCaptureGuard {
  cudaStreamCaptureMode prev = cudaStreamCaptureModeGlobal;
  bool active = false;
  RelaxedCaptureGuard() {
    cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
    if (cudaThreadExchangeStreamCaptureMode(&mode) == cudaSuccess) {
      prev = mode;
      active = true;
    } else {
      (void)cudaGetLastError();
    }
  }
  ~RelaxedCaptureGuard() {
    if (active) {
      cudaStreamCaptureMode restore = prev;
      (void)cudaThreadExchangeStreamCaptureMode(&restore);
    }
  }
  RelaxedCaptureGuard(const RelaxedCaptureGuard&) = delete;
  RelaxedCaptureGuard& operator=(const RelaxedCaptureGuard&) = delete;
};

struct Packed {
  uint8_t* w8 = nullptr;
  uint16_t* sfW = nullptr;
  CUtensorMap tmW{};
  const float* wSrc = nullptr;
  int K = 0;
  int N = 0;
};

inline bool supportedK(int K) {
  return K == 256 || K == 320 || K == 384 || K == 448 || K == 512;
}

inline bool isExcludedPrefix(const std::string& pre) {
  return pre.compare(0, 11, "confidence.") == 0 ||
         pre.compare(0, 14, "ddeConfidence.") == 0 ||
         pre.compare(0, 9,  "affinity.") == 0;
}

inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    RelaxedCaptureGuard guard;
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

inline const Packed* packedWeights(const std::string& key, const float* Wsrc, int K, int N, unsigned* ovf) {
  static LF_TLS std::map<std::string, Packed> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) {
        if (kv.second.w8)  CK(lfFree(kv.second.w8));
        if (kv.second.sfW) CK(lfFree(kv.second.sfW));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.wSrc == Wsrc && it->second.K == K && it->second.N == N)
    return &it->second;
  // Never allocate/free or launch cold weight packing during CUDA Graph capture.
  if (capturingNow()) return nullptr;
  if (it != cache.end()) {
    if (it->second.w8)  CK(lfFree(it->second.w8));
    if (it->second.sfW) CK(lfFree(it->second.sfW));
    cache.erase(it);
  }
  const size_t w8Bytes = (size_t)N * (size_t)K;
  const size_t sfBytes = (size_t)(N >> 6) * (size_t)(K >> 6) * 64u * sizeof(uint16_t);
  Packed p{};
  p.wSrc = Wsrc; p.K = K; p.N = N;
  CK(keptMalloc(&p.w8, w8Bytes));
  CK(keptMalloc(&p.sfW, sfBytes));
  if (!encodeWeightMap(&p.tmW, p.w8, K, N)) {
    CK(lfFree(p.w8));
    CK(lfFree(p.sfW));
    return nullptr;
  }
  packWeightsF32(Wsrc, p.w8, p.sfW, K, N, ovf, STREAM);
  pdlMarkPack();
  return &(cache[key] = p);
}

#if LF_GOUT_IF2_SM12
struct RowColInArm {
  bool want = false, done = false;
  const void* pair = nullptr;
  int n = 0, nPad = 0, rChunk = 0, allocPad = 0, biasStride = 0;
  bool biasSwap = false;
  float biasScale = 1.f;
  const float* lnScale = nullptr;
  const float* lnOffset = nullptr;
  const half* wbT = nullptr;
  half* preBias = nullptr;
  uint8_t* preX8 = nullptr;
  uint16_t* preSfX8 = nullptr;
  uint32_t* preSfX4 = nullptr;
  float* preInvAX = nullptr;
};
inline LF_TLS RowColInArm ROW_COL_IN{};

inline bool allocRowColInBufs(int n, int nPad, int rChunk, int allocPad, int biasStride,
                              bool wantPreX4,
                              uint8_t*& x8, uint16_t*& sf8, half*& bias,
                              uint32_t** sf4Out = nullptr, float** inv4Out = nullptr,
                              bool keepExistingOnFail = false) {
  const size_t prsPad = (size_t)n * (size_t)nPad;
  const size_t nCh = (prsPad + (size_t)rChunk - 1u) / (size_t)rChunk;
  const size_t needX = prsPad * 512u;
  const size_t needS = nCh * 8u * (size_t)allocPad;
  const size_t needB = 8u * (size_t)n * (size_t)biasStride;
  const bool want4 = (sf4Out && inv4Out && wantPreX4);
  const size_t totalNeed = needX + needS * sizeof(uint16_t) + needB * sizeof(half) +
                           (want4 ? (needS * sizeof(uint32_t) + prsPad * sizeof(float)) : 0u);
  if (!roomFor(totalNeed, { "ri.x8", "ri.sf8", "ri.bias", "ri.sf4", "ri.inv4" })) return false;
  uint8_t* px = scratch<uint8_t>("ri.x8", needX, false);
  uint16_t* ps = scratch<uint16_t>("ri.sf8", needS, false);
  half* pb = scratch<half>("ri.bias", needB, false);
  uint32_t* ps4 = want4 ? scratch<uint32_t>("ri.sf4", needS, false) : nullptr;
  float* pi4 = want4 ? scratch<float>("ri.inv4", prsPad, false) : nullptr;
  if (!px || !ps || !pb || (want4 && (!ps4 || !pi4))) {
    if (!keepExistingOnFail) releaseScratchStream({ "ri." });
    return false;
  }
  x8 = px; sf8 = ps; bias = pb;
  if (sf4Out) *sf4Out = want4 ? ps4 : nullptr;
  if (inv4Out) *inv4Out = want4 ? pi4 : nullptr;
  return true;
}
#endif

struct PreparedContig {
  const Packed* p = nullptr;
  unsigned* ovf = nullptr;
  bool useRowColIn = false;
};

#if LF_CHAI_JOIN_GOUT_SM12
struct ChaiJoinArm {
  bool want = false;
  bool rowDone = false;
  const void* pairDst = nullptr;
  int n = 0;
  std::string rowPre;
  std::string colPre;
  P16* rowG16 = nullptr;
  PreparedContig rowPrep{};
};
inline LF_TLS ChaiJoinArm CHAI_JOIN{};

inline bool ensureReadyJoined256() {
  static LF_TLS int state = -1;
  static LF_TLS int lastDev = -1;
  int dev = 0;
  CK(cudaGetDevice(&dev));
  if (state >= 0 && dev == lastDev) return state > 0;
  if (capturingNow()) return false;
  RelaxedCaptureGuard guard;
  const bool ok = (ccOf() == 120 || ccOf() == 121) && readyJoined256() && (fl90::pvOvfDev() != nullptr);
  lastDev = dev;
  state = ok ? 1 : 0;
  return ok;
}

inline void warmJoined256() {
  if (!capturingNow()) (void)ensureReadyJoined256();
}

inline void flushChaiJoinRow() {
  if (!CHAI_JOIN.rowDone) return;
  const size_t prs = (size_t)CHAI_JOIN.n * (size_t)CHAI_JOIN.n;
  if (!launchContig(256, &CHAI_JOIN.rowPrep.p->tmW, reinterpret_cast<const uint4*>(CHAI_JOIN.rowPrep.p->sfW),
                    CHAI_JOIN.rowG16, const_cast<void*>(CHAI_JOIN.pairDst), prs, 256,
                    CHAI_JOIN.rowPrep.ovf, STREAM)) {
    fprintf(stderr, "mx8go12: failed to flush deferred Chai-1 GridRow output\n");
    lfExit(1);
  }
  fl90::PV_HACC_USED = true;
  CHAI_JOIN.rowDone = false;
}

struct ChaiJoinGuard {
  bool active = false;
  ChaiJoinGuard() = default;
  void arm(const void* dst, int n, int C, const std::string& rowPre, const std::string& colPre) {
    if (!PAIR16 || !MXFP8_GOUT_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return;
#if LF_MXFP8_GOUT_SM12 == 2
    if (!lfmath::allowApprox()) return;
#endif
    if (C != 256 || n < 128 || (size_t)n * (size_t)n > (size_t)UINT32_MAX) return;
    if (TIGHT_STACK || !MASK_ALL_ONES || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return;
    if (isExcludedPrefix(rowPre) || isExcludedPrefix(colPre)) return;
    if (isDeadGridAttention(rowPre) || isDeadGridAttention(colPre)) return;
    if (hasW(rowPre + ".outputProjectionBias") || hasW(colPre + ".outputProjectionBias")) return;
    if (!fitsSmem(smemBytes(512)) || !ensureReadyJoined256()) return;
    const size_t prs = (size_t)n * (size_t)n;
    const size_t rowBytes = prs * 256u * sizeof(P16);
    if (!roomFor(rowBytes, { "grid.row16" })) return;
    P16* buf = scratch<P16>("grid.row16", prs * 256u, false);
    if (!buf || (((uintptr_t)buf) & 15u) != 0) return;
    CHAI_JOIN = ChaiJoinArm{ true, false, dst, n, rowPre, colPre, buf, {} };
    active = true;
  }
  ~ChaiJoinGuard() {
    if (active) {
      flushChaiJoinRow();
      CHAI_JOIN = ChaiJoinArm{};
    }
  }
  ChaiJoinGuard(const ChaiJoinGuard&) = delete;
  ChaiJoinGuard& operator=(const ChaiJoinGuard&) = delete;
};
#endif

#if LF_GOUT_IF2_SM12
inline bool rowColInCanLaunch(const std::string& pre, const void* pairDst, size_t prs, int Wd, int C) {
  return ROW_COL_IN.want && !ROW_COL_IN.done && Wd == 512 && C == 512 &&
         prs == (size_t)ROW_COL_IN.n * (size_t)ROW_COL_IN.n &&
         (const void*)pairDst == ROW_COL_IN.pair && !isExcludedPrefix(pre) &&
         ROW_COL_IN.n > 0 && ROW_COL_IN.nPad >= ROW_COL_IN.n &&
         ROW_COL_IN.rChunk > 0 && ROW_COL_IN.allocPad > 0 &&
         ROW_COL_IN.biasStride >= ROW_COL_IN.n &&
         ((ROW_COL_IN.preSfX4 != nullptr) == (ROW_COL_IN.preInvAX != nullptr)) &&
         ROW_COL_IN.lnScale && ROW_COL_IN.lnOffset && ROW_COL_IN.wbT &&
         ROW_COL_IN.preBias && ROW_COL_IN.preX8 && ROW_COL_IN.preSfX8;
}
#endif

// Verify all consumer gates (incl. LF_MXFP8_GOUT_MIN_C, capture-safe weight packing, tensor-map encoding)
// before committing an upstream MPFA producer to emit packed MXFP8 bytes+scales into g16.
inline PreparedContig prepareContig(const std::string& pre, const P16* g16,
                                    const P16* pairDst, size_t prs, int Wd, int C) {
  if (!PAIR16 || !MXFP8_GOUT_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return {};
#if LF_MXFP8_GOUT_SM12 == 2
  if (!lfmath::allowApprox()) return {};
#endif
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD || isExcludedPrefix(pre)) return {};
  if (C < LF_MXFP8_GOUT_MIN_C || C <= 0 || (C % 64) != 0 || !supportedK(Wd)) return {};
  if (!g16 || !pairDst || prs < 16384 || prs > (size_t)UINT32_MAX) return {};
  const std::string wkey = pre + ".outputProjection";
  if (lenW(wkey) != (size_t)Wd * (size_t)C) return {};
  if ((((uintptr_t)g16 | (uintptr_t)pairDst) & 15u) != 0) return {};
  if (!fitsSmem(smemBytes(Wd))) return {};

  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return {};
  const float* WoutF32 = W(wkey);
  if (!WoutF32) return {};
  const Packed* p = packedWeights(pre + ".mx8go12", WoutF32, Wd, C, ovf);
  if (!p) return {};
#if LF_GOUT_IF2_SM12
  return { p, ovf, rowColInCanLaunch(pre, pairDst, prs, Wd, C) };
#else
  return { p, ovf, false };
#endif
}

inline bool runContig(const std::string& pre, const P16* g16,
                      P16* pairDst, size_t prs, int Wd, int C
#if LF_GOUT_IF2_SM12
                      , const uint8_t* sfG8 = nullptr, const PreparedContig* prepped = nullptr
#endif
                      ) {
#if LF_GOUT_IF2_SM12
  const PreparedContig prep = (prepped && prepped->p) ? *prepped : prepareContig(pre, g16, pairDst, prs, Wd, C);
#else
  const PreparedContig prep = prepareContig(pre, g16, pairDst, prs, Wd, C);
#endif
  const Packed* p = prep.p;
  unsigned* ovf = prep.ovf;
  if (!p) {
#if LF_CHAI_JOIN_GOUT_SM12
    if (CHAI_JOIN.rowDone && pre == CHAI_JOIN.colPre) flushChaiJoinRow();
#endif
#if LF_GOUT_IF2_SM12
    if (sfG8) { fprintf(stderr, "mx8go12: consumer declined packed MPFA output\n"); lfExit(1); }
#endif
    return false;
  }
  bool ok = false;
#if LF_GOUT_IF2_SM12
  if (prep.useRowColIn && rowColInCanLaunch(pre, pairDst, prs, Wd, C)) {
    cudaError_t lerr = cudaSuccess;
    ok = launchContigRowColIn(&p->tmW, reinterpret_cast<const uint4*>(p->sfW),
                              g16, pairDst, ROW_COL_IN.n, ROW_COL_IN.nPad, ROW_COL_IN.rChunk, ROW_COL_IN.allocPad,
                              ovf, ROW_COL_IN.lnScale, ROW_COL_IN.lnOffset,
                              ROW_COL_IN.wbT, ROW_COL_IN.preBias, ROW_COL_IN.biasStride,
                              ROW_COL_IN.biasSwap, ROW_COL_IN.biasScale,
                              ROW_COL_IN.preX8, ROW_COL_IN.preSfX8, STREAM,
                              ROW_COL_IN.preSfX4, ROW_COL_IN.preInvAX, sfG8, &lerr);
    if (!ok && lerr != cudaSuccess) CK(lerr);
    if (ok) ROW_COL_IN.done = true;
  }
#endif
#if LF_CHAI_JOIN_GOUT_SM12
#if LF_GOUT_IF2_SM12
  const bool hasSfG8 = sfG8 != nullptr;
#else
  constexpr bool hasSfG8 = false;
#endif
  if (!ok && !hasSfG8 && CHAI_JOIN.want && Wd == 256 && C == 256 &&
      pairDst == CHAI_JOIN.pairDst && prs == (size_t)CHAI_JOIN.n * (size_t)CHAI_JOIN.n) {
    if (!CHAI_JOIN.rowDone && pre == CHAI_JOIN.rowPre && g16 == CHAI_JOIN.rowG16) {
      CHAI_JOIN.rowPrep = prep;
      CHAI_JOIN.rowDone = true;
      return true;
    }
    if (CHAI_JOIN.rowDone && pre == CHAI_JOIN.colPre) {
      ok = launchJoined256(&CHAI_JOIN.rowPrep.p->tmW, reinterpret_cast<const uint4*>(CHAI_JOIN.rowPrep.p->sfW),
                           CHAI_JOIN.rowG16, &p->tmW, reinterpret_cast<const uint4*>(p->sfW),
                           g16, pairDst, prs, ovf, STREAM);
      if (ok) {
        CHAI_JOIN.rowDone = false;
      } else {
        flushChaiJoinRow();
      }
    }
  }
#endif
  if (!ok) {
#if LF_CHAI_JOIN_GOUT_SM12
    if (CHAI_JOIN.rowDone && pre == CHAI_JOIN.colPre) flushChaiJoinRow();
#endif
#if LF_GOUT_IF2_SM12
    ok = launchContig(Wd, &p->tmW, reinterpret_cast<const uint4*>(p->sfW),
                      g16, pairDst, prs, C, ovf, STREAM, sfG8);
    if (ok && sfG8) CK(cudaGetLastError());
#else
    ok = launchContig(Wd, &p->tmW, reinterpret_cast<const uint4*>(p->sfW),
                      g16, pairDst, prs, C, ovf, STREAM);
#endif
  }
#if LF_GOUT_IF2_SM12
  if (sfG8 && !ok) { fprintf(stderr, "mx8go12: failed to consume packed MPFA output\n"); lfExit(1); }
#endif
  if (ok) fl90::PV_HACC_USED = true;
  return ok;
}

}  // namespace mx8go12
#endif
