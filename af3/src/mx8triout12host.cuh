// mx8triout12host.cuh - host dispatcher, CaptureRelaxed per-weight cache, and Conf16Scope for mx8triout12_tu.cu.
// Included inside fused256.cuh ONLY when LF_MXFP8_TRIOUT_SM12 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "mx8triout12.h"
#if LF_MXFP8_TRIOUT_SM12 && defined(LF_AF3_MAIN_TU)
#include <map>
#include <utility>

namespace mx8to12 {

inline LF_TLS bool IN_CONF_HEAD = false;

struct Conf16Scope {
  bool prev;
  Conf16Scope() : prev(IN_CONF_HEAD) { IN_CONF_HEAD = true; }
  ~Conf16Scope() { IN_CONF_HEAD = prev; }
  Conf16Scope(const Conf16Scope&) = delete;
  Conf16Scope& operator=(const Conf16Scope&) = delete;
};

#if LF_TRIOUT_ROWIN_SM12
struct TriRowInArm {
  bool want = false, done = false;
  const void* pair = nullptr;
  int n = 0;
  RowInDesc ri{};
};
inline LF_TLS TriRowInArm TRI_ROW_IN{};

inline bool allocTriRowInBufs(int n, int nPad, int rChunk, int allocPad, int biasStride,
                              bool wantPreX4,
                              uint8_t*& x8, uint16_t*& sf8, half*& bias,
                              uint32_t** sf4Out = nullptr, float** inv4Out = nullptr) {
  const size_t prsPad = (size_t)n * (size_t)nPad;
  const size_t nCh = (prsPad + (size_t)rChunk - 1u) / (size_t)rChunk;
  const size_t needX = prsPad * 512u, needS = nCh * 8u * (size_t)allocPad, needB = 8u * (size_t)n * (size_t)biasStride;
  const bool want4 = (sf4Out && inv4Out && wantPreX4);
  const size_t totalNeed = needX + needS * sizeof(uint16_t) + needB * sizeof(half) +
                           (want4 ? (needS * sizeof(uint32_t) + prsPad * sizeof(float)) : 0u);
  if (!roomFor(totalNeed, { "triri.x8", "triri.sf8", "triri.bias", "triri.sf4", "triri.inv4" })) return false;
  uint8_t* px = scratch<uint8_t>("triri.x8", needX, false);
  uint16_t* ps = scratch<uint16_t>("triri.sf8", needS, false);
  half* pb = scratch<half>("triri.bias", needB, false);
  uint32_t* ps4 = want4 ? scratch<uint32_t>("triri.sf4", needS, false) : nullptr;
  float* pi4 = want4 ? scratch<float>("triri.inv4", prsPad, false) : nullptr;
  if (!px || !ps || !pb || (want4 && (!ps4 || !pi4))) {
    releaseScratchStream({ "triri." });
    return false;
  }
  x8 = px; sf8 = ps; bias = pb;
  if (sf4Out) *sf4Out = want4 ? ps4 : nullptr;
  if (inv4Out) *inv4Out = want4 ? pi4 : nullptr;
  return true;
}
#endif

struct Packed {
  uint8_t* w8 = nullptr;
  uint4* sfW = nullptr;
  CUtensorMap tmW{};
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

inline const Packed* packedWeights(const half* Wout, int C, unsigned* ovf) {
  static LF_TLS std::map<std::pair<const half*, int>, Packed> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      CaptureRelaxed scope;
      for (auto& [k, v] : cache) {
        if (v.w8) CK(lfFree(v.w8));
        if (v.sfW) CK(lfFree(v.sfW));
      }
      cache.clear();
    });
    hooked = true;
  }
  const std::pair<const half*, int> key{Wout, C};
  auto it = cache.find(key);
  if (it != cache.end()) return &it->second;

  const size_t w8Bytes = (size_t)C * (size_t)C;
  const size_t n64 = (size_t)(C >> 6);
  const size_t sfBytes = n64 * n64 * 8u * sizeof(uint4);
  Packed p{};
  CK(keptMalloc(&p.w8, w8Bytes));
  CK(keptMalloc(&p.sfW, sfBytes));
  if (!encodeWeightMap(&p.tmW, p.w8, C)) {
    CaptureRelaxed scope;
    CK(lfFree(p.w8));
    CK(lfFree(p.sfW));
    return nullptr;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    packWeights(Wout, p.w8, p.sfW, C, ovf, STREAM);
    pdlMarkPack();
  } else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    packWeights(Wout, p.w8, p.sfW, C, ovf, side);
    CK(cudaStreamSynchronize(side));
  }
  return &(cache[key] = p);
}

template <int C>
inline bool run(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                const half* Wout, const half* t2, float* pair,
                int L, int Lp, RectMap rm, int K, int prodLim = -1) {
  static_assert(C == 256 || C == 320 || C == 384 || C == 448 || C == 512, "wide C");
  if (!PAIR16 || !MXFP8_WIDE_MODEL || !fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
#if LF_MXFP8_TRIOUT_SM12 == 2
  if (!lfmath::allowApprox()) return false;
#endif
  if (IN_CONF_HEAD || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  // 3-card Gate-0 consensus: skip C==256 full (K==256) where stock FP16 already saturates HBM (1.00-1.02x),
  // keeping Chai-1 100% SHA-256 bit-exact while accelerating Protenix-2 live-pruned (K<256, 1.25-1.51x) and all C>=320.
  if (C == 256 && K == 256) return false;
  if (!prod || !cnScale || !cnOffset || !Wout || !t2 || !pair) return false;
  if (L <= 0 || Lp <= 0 || K <= 0 || K > C || (K & 63) != 0) return false;
  if (rm.T || rm.J < 0 || rm.i0 < 0 || rm.j0 < 0) return false;
  const size_t plane = rm.J ? rm.size : (size_t)Lp * (size_t)Lp;
  const size_t stride = (rm.J && rm.stride) ? rm.stride : plane;
  if (plane == 0 || plane > 0xFFFFFFFFull || (plane & 7u) != 0 || (stride & 7u) != 0) return false;
  if ((((uintptr_t)prod | (uintptr_t)t2 | (uintptr_t)pair) & 15u) != 0) return false;
  if ((((uintptr_t)cnScale | (uintptr_t)cnOffset) & 7u) != 0) return false;
  if (!fitsSmem(smemBytes(C))) return false;

  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const Packed* p = packedWeights(Wout, C, ovf);
  if (!p) return false;

#if LF_MX8TRI_LIVE_SM12
  const int pLim = (prodLim >= 0 && prodLim < K) ? prodLim : K;
#else
  (void)prodLim;
  const int pLim = K;
#endif
  // 3-card Gate-0 consensus: 8-warp R=128 on sm_120 for C >= 448; 4-warp R=64 on sm_120 C <= 384 and all sm_121.
  const bool use8W = (ccOf() == 120 && C >= 448);
  const RectDesc rd{rm.i0, rm.J, rm.j0, rm.size, rm.stride};
  fl90::PV_HACC_USED = true;
#if LF_TRIOUT_ROWIN_SM12
  const bool wantTriRi = (TRI_ROW_IN.want && !TRI_ROW_IN.done && C == 512 && K == 512 && use8W && !rm.J &&
                          pLim == K && L == TRI_ROW_IN.n && (const void*)pair == TRI_ROW_IN.pair);
  if (wantTriRi) {
    cudaError_t lerr = cudaSuccess;
    if (launchRowIn(&p->tmW, p->sfW, prod, cnScale, cnOffset, t2, pair, L, Lp, rd, K,
                    TRI_ROW_IN.ri, ovf, STREAM, &lerr)) {
      TRI_ROW_IN.done = true;
      return true;
    }
    if (lerr != cudaSuccess) CK(lerr);
  }
#endif
  launch(C, use8W, &p->tmW, p->sfW, prod, cnScale, cnOffset, t2, pair, L, Lp, rd, K, pLim, ovf, STREAM);
  return true;
}

}  // namespace mx8to12
#endif
