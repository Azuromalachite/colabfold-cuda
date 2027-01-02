// mx8triin12host.cuh - host dispatcher, capture-safe per-weight cache, and scratch management for mx8triin12_tu.cu.
// Included inside pairtrack.cuh when LF_MXFP8_TRIIN_SM12 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "mx8triin12.h"
#include "chai_triout12.h"
#if LF_MXFP8_TRIIN_SM12 && defined(LF_AF3_MAIN_TU)
namespace mx8ti12 {
struct Packed {
  uint8_t* w8 = nullptr;
  uint16_t* sfW = nullptr;
  CUtensorMap tmW{};
#if LF_MXFP8_TRIIN_1PWIDE_SM12 && !LF_MXFP8_TRIIN_1PBIG_SM12
  CUtensorMap tmW2{};  // C=384 only: same packed weights, 128-row box instead of 64
#endif
  const half *wp = nullptr, *wgate = nullptr, *wgl = nullptr;
  int C = 0;
};

inline bool ensureReady(int C, bool& shortWide, unsigned*& ovfOut, bool& useDeep
#if LF_MXFP8_TRIIN_1P448_SM12
                        , bool* big448Ready = nullptr
#endif
#if LF_TRIIN_NV4_SM12 && LF_MXFP8_TRIIN_1PWIDE_SM12
                        , bool* nv4ReadyOut = nullptr
#endif
) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
#if LF_TRIIN_NV4_SM12 && LF_MXFP8_TRIIN_1PWIDE_SM12
  static LF_TLS int nv4State = -1;
#endif
  if (state < 0) {
    if (capturingNow()) return false;
    state = readyMask();
    if (state) { ovf = fl90::pvOvfDev(); if (!ovf) state = 0; }
#if LF_TRIIN_NV4_SM12 && LF_MXFP8_TRIIN_1PWIDE_SM12
    nv4State = (state && ccOf() == 120 && nv4Ready(STREAM)) ? 1 : 0;
#endif
  }
#if LF_TRIIN_NV4_SM12 && LF_MXFP8_TRIIN_1PWIDE_SM12
  if (nv4ReadyOut) *nv4ReadyOut = nv4State == 1 && NV4_C512_MODEL;
#endif
  useDeep = false;
#if LF_MXFP8_TRIIN_1PWIDE_SM12 && LF_MXFP8_TRIIN_1PBIG_SM12 && LF_MXFP8_TRIIN_1PDEEP_SM12
  // Deep and ordinary one-pass C=512 share a map but prep independently.
  useDeep = C == 512 && !shortWide && (state & WIDTH_BIT_512_DEEP) && fitsSmem(SMEM_1P512D);
#endif
#if LF_MXFP8_TRIIN_1PWIDE_SM12
  // Fall back to the two-pass path whenever a wide 1P kernel did not pass prep/occupancy.
  if ((C == 320 || C == 384 || C == 512) && !useDeep && !(state & widthBit(C))) shortWide = true;
#endif
#if LF_MXFP8_TRIIN_1P448_SM12
  if (C == 448 && !(state & widthBit(448))) shortWide = true;
  if (big448Ready) *big448Ready = ((state & WIDTH_BIT_448_160) != 0);
#endif
  if ((!useDeep && !(state & widthBit(C, shortWide))) || !ovf) return false;
  ovfOut = ovf;
  return true;
}

inline const Packed* packedWeights(const std::string& key, const half* Wp, const half* Wgate, const half* Wgl,
                                   int C, unsigned* ovf) {
  static LF_TLS std::map<std::string, Packed> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) {
        if (v.w8) CK(lfFree(v.w8));
        if (v.sfW) CK(lfFree(v.sfW));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.wp == Wp && it->second.wgate == Wgate &&
      it->second.wgl == Wgl && it->second.C == C)
    return &it->second;
  if (it != cache.end()) {
    CaptureRelaxed scope;
    if (it->second.w8) CK(lfFree(it->second.w8));
    if (it->second.sfW) CK(lfFree(it->second.sfW));
    cache.erase(it);
  }
  const int ntot = (C >> 5) + ((C + 127) >> 7);
  const int nk64 = C >> 6;
  Packed p{};
  p.wp = Wp; p.wgate = Wgate; p.wgl = Wgl; p.C = C;
  CK(keptMalloc(&p.w8, (size_t)ntot * 128 * (size_t)C));
  CK(keptMalloc(&p.sfW, (size_t)ntot * (size_t)nk64 * 128 * sizeof(uint16_t)));
  bool encoded = encodeWeightMap(&p.tmW, p.w8, C);
#if LF_MXFP8_TRIIN_1PWIDE_SM12 && !LF_MXFP8_TRIIN_1PBIG_SM12
  if (encoded && C == 384) encoded = encodeWeightMap2P(&p.tmW2, p.w8, C);
#endif
  if (!encoded) {
    CaptureRelaxed scope;
    CK(lfFree(p.w8));
    CK(lfFree(p.sfW));
    return nullptr;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    packWeights(Wp, Wgate, Wgl, p.w8, p.sfW, C, ovf, STREAM);
    CK(cudaGetLastError());
    pdlMarkPack();
  } else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    packWeights(Wp, Wgate, Wgl, p.w8, p.sfW, C, ovf, side);
    CK(cudaGetLastError());
    CK(cudaStreamSynchronize(side));
  }
  return &(cache[key] = p);
}

LF_ONCE_P bool run(const std::string& pre, const float* pair, const float* mask,
                const float* lnScale, const float* lnOffset,
                const half* Wp, const half* Wgate, const half* Wgl,
                __nv_fp8_e4m3* a8, __nv_fp8_e4m3* b8, half* t2,
                int n, int np, size_t cs, int C, int K, bool tr, int prodLim = -1)
#if LF_BODY_P
{
  if (!fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0) return false;
  if (C != 256 && C != 320 && C != 384 && C != 448 && C != 512) return false;
#if LF_CHAI_DUAL_TRI_SM12 && LF_MXFP8_TRIIN_1P256_SM12
  if (!pair || !lnScale || !lnOffset || !Wp || !Wgate || !Wgl || !a8 || !b8 || (!t2 && !(C == 256 && tr))) return false;
#else
  if (!pair || !lnScale || !lnOffset || !Wp || !Wgate || !Wgl || !a8 || !b8 || !t2) return false;
#endif
  if (n <= 0 || np <= 0 || np > 65535 || (np & 15) != 0 || cs != (size_t)np * (size_t)np) return false;
  if (K <= 0 || K > C) return false;
  if (!fitsSmem(SMEM)) return false;
  if (((uintptr_t)pair & (PAIR16 ? 7 : 15)) != 0 || (((uintptr_t)a8 | (uintptr_t)b8 | (uintptr_t)t2) & 15) != 0)
    return false;
  if (lenW(pre + ".projection") != (size_t)2 * C * C ||
      lenW(pre + ".gate") != (size_t)2 * C * C ||
      lenW(pre + ".gatingLinear") != (size_t)C * C)
    return false;
  unsigned* ovf = nullptr;
  const int minWide =
#if LF_MXFP8_TRIIN_1P448_SM12
      C == 448 ? LF_MXFP8_TRIIN_1P448_MIN_N :
#endif
      (C == 384 ? LF_MXFP8_TRIIN_1PWIDE_384_MIN_N : LF_MXFP8_TRIIN_1PWIDE_MIN_N);
  const bool bigSmemOk =
#if LF_MXFP8_TRIIN_1P448_SM12
      (C == 448) ? fitsSmem(SMEM_1P448_128) :
#endif
#if LF_MXFP8_TRIIN_1PWIDE_SM12 && LF_MXFP8_TRIIN_1PBIG_SM12
      (C == 384 ? fitsSmem(SMEM_1P384) : (C == 512 ? fitsSmem(SMEM_1P512) : true));
#else
      true;
#endif
  bool useDeep = false;
  bool shortWide = (LF_MXFP8_TRIIN_1PWIDE_SM12 && (n < minWide || !bigSmemOk) &&
                    (C == 320 || C == 384 || C == 512))
#if LF_MXFP8_TRIIN_1P448_SM12
                   || ((n < minWide || !bigSmemOk) && C == 448)
#endif
      ;
#if LF_MXFP8_TRIIN_1P448_SM12
  bool big448Ready = false;
#if LF_TRIIN_NV4_SM12 && LF_MXFP8_TRIIN_1PWIDE_SM12
  bool nv4Ok = false;
  if (!ensureReady(C, shortWide, ovf, useDeep, &big448Ready, &nv4Ok)) return false;
#else
  if (!ensureReady(C, shortWide, ovf, useDeep, &big448Ready)) return false;
#endif
#elif LF_TRIIN_NV4_SM12 && LF_MXFP8_TRIIN_1PWIDE_SM12
  bool nv4Ok = false;
  if (!ensureReady(C, shortWide, ovf, useDeep, &nv4Ok)) return false;
#else
  if (!ensureReady(C, shortWide, ovf, useDeep)) return false;
#endif
  const Packed* p = nullptr;
#if LF_MXFP8_TRIIN_1P256_SM12 || LF_MXFP8_TRIIN_1PWIDE_SM12 || LF_MXFP8_TRIIN_1P448_SM12
  const bool use1P =
#if LF_MXFP8_TRIIN_1P256_SM12
      (C == 256) ||
#endif
#if LF_MXFP8_TRIIN_1PWIDE_SM12
      (!shortWide && (C == 320 || C == 384 || C == 512)) ||
#endif
#if LF_MXFP8_TRIIN_1P448_SM12
      (!shortWide && C == 448) ||
#endif
      false;
  if (use1P) {
#if LF_MX8TRI_LIVE_SM12
    const int abPlanes = (K < C && prodLim >= 0 && prodLim < K) ? prodLim : K;
    const int liveAb = (C == 256) ? (abPlanes + 15) / 16 : (abPlanes + 31) / 32;
#else
    const int liveAb = (K + 31) / 32;
#endif
    int rChunk1P = 0;
#if LF_MXFP8_TRIIN_1P448_SM12
    if (C == 448) {
      const bool use160 = (n >= LF_MXFP8_TRIIN_1P448_BIG_MIN_N) && fitsSmem(SMEM_1P448_160) && big448Ready;
      rChunk1P = use160 ? 160 : 128;
      CK(cudaGetLastError());
    }
#endif
    fl90::PV_HACC_USED = true;
#if LF_TRIIN_NV4_SM12 && LF_MXFP8_TRIIN_1PWIDE_SM12
    if (C == 512 && approxAllowed(2) && lfmath::allowApprox() && ccOf() == 120 && nv4Ok && fitsSmem(SMEM_1P512_NV4)) {
      struct PackedNv4 {
        uint8_t* w4 = nullptr; uint32_t* sfW4 = nullptr; float* dScale = nullptr; unsigned* amax = nullptr;
        CUtensorMap tmW4{}; const half *Wp = nullptr, *Wg = nullptr, *Wgl = nullptr;
      };
      auto freeN4 = [](PackedNv4& e) {
        if (e.w4) CK(lfFree(e.w4));
        if (e.sfW4) CK(lfFree(e.sfW4));
        if (e.dScale) CK(lfFree(e.dScale));
        if (e.amax) CK(lfFree(e.amax));
        e = {};
      };
      static LF_TLS std::map<std::string, PackedNv4> n4Cache;
      static LF_TLS bool n4Hook = false;
      if (!n4Hook) {
        FORGET_HOOKS.push_back([freeN4] {
          for (auto& [k, v] : n4Cache) freeN4(v);
          n4Cache.clear();
        });
        n4Hook = true;
      }
      const std::string n4Key = pre + ".mx8ti12.nv4";
      auto it = n4Cache.find(n4Key);
      const PackedNv4* pn = (it != n4Cache.end() && it->second.Wp == Wp && it->second.Wg == Wgate && it->second.Wgl == Wgl)
                                ? &it->second : nullptr;
      if (!pn && it != n4Cache.end()) {
        CaptureRelaxed scope;
        freeN4(it->second);
        n4Cache.erase(it);
      }
      if (!pn) {
        PackedNv4 e; e.Wp = Wp; e.Wg = Wgate; e.Wgl = Wgl;
        CK(keptMalloc(&e.w4, 2560u * 256u));
        CK(keptMalloc(&e.sfW4, 20u * 8u * 128u * sizeof(uint32_t)));
        CK(keptMalloc(&e.dScale, 3u * sizeof(float)));
        CK(keptMalloc(&e.amax, 3u * sizeof(unsigned)));
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        CK(cudaStreamIsCapturing(STREAM, &cap));
        bool ok = false;
        if (cap == cudaStreamCaptureStatusNone) {
          ok = packWeightsNv4(Wp, Wgate, Wgl, e.w4, e.sfW4, e.dScale, e.amax, ovf, STREAM) &&
               makeWeightMapNv4(&e.tmW4, e.w4);
          if (ok) pdlMarkPack();
        } else {
          CaptureRelaxed scope;
          static LF_TLS cudaStream_t side = nullptr;
          if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
          ok = packWeightsNv4(Wp, Wgate, Wgl, e.w4, e.sfW4, e.dScale, e.amax, ovf, side) &&
               makeWeightMapNv4(&e.tmW4, e.w4);
          if (ok) CK(cudaStreamSynchronize(side));
        }
        if (ok) {
          pn = &(n4Cache[n4Key] = e);
        } else {
          CaptureRelaxed scope;
          freeN4(e);
        }
      }
      if (pn && launchNv4(PAIR16, tr, pair, mask, lnScale, lnOffset, &pn->tmW4, pn->sfW4, pn->dScale, a8, b8, t2, n, np, cs, liveAb, ovf, STREAM))
        return true;
    }
#endif
    p = packedWeights(pre + ".mx8ti12", Wp, Wgate, Wgl, C, ovf);
    if (!p) return false;
    const bool launched = launch(PAIR16, tr, C, pair, mask, lnScale, lnOffset, &p->tmW, p->sfW,
                                 nullptr, nullptr, rChunk1P, a8, b8, t2, n, np, cs, liveAb, ovf, STREAM, useDeep);
#if LF_MXFP8_TRIIN_1PWIDE_SM12 || LF_MXFP8_TRIIN_1P448_SM12
    if (launched && (C == 320 || C == 384 || C == 448 || C == 512)) CK(cudaGetLastError());
#endif
    return launched;
  }
#endif
  const int rChunk = std::max(128, (int)((CHUNK_X8_BYTES / (size_t)C) / 128 * 128));
  const int allocRows = (int)std::min<size_t>((size_t)rChunk, cs);
  const int allocPad = (allocRows + 127) & ~127;
  uint8_t* x8 = scratch<uint8_t>("tri.mx8x", (size_t)allocPad * (size_t)C);
  uint16_t* sfX = scratch<uint16_t>("tri.mx8sfx", (size_t)(C >> 6) * (size_t)allocPad);
  if (!x8 || !sfX || (((uintptr_t)x8) & 15) != 0) return false;

#if LF_MX8TRI_LIVE_SM12
  const int abPlanes = (K < C && prodLim >= 0 && prodLim < K) ? prodLim : K;
  const int liveAb = (abPlanes + 31) / 32;
#else
  (void)prodLim;
  const int liveAb = (K + 31) / 32;
#endif
  p = packedWeights(pre + ".mx8ti12", Wp, Wgate, Wgl, C, ovf);
  if (!p) return false;
  fl90::PV_HACC_USED = true;
  const CUtensorMap* tmW = &p->tmW;
#if LF_MXFP8_TRIIN_1PWIDE_SM12 && !LF_MXFP8_TRIIN_1PBIG_SM12
  if (C == 384) tmW = &p->tmW2;
#endif
  return launch(PAIR16, tr, C, pair, mask, lnScale, lnOffset, tmW, p->sfW,
                x8, sfX, rChunk, a8, b8, t2, n, np, cs, liveAb, ovf, STREAM);
}
#else
;
#endif
}  // namespace mx8ti12
#endif
