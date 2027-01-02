// triwide_ada_host.cuh - Load-time weight preparation, host dispatch, and Conf16Scope for triwide_ada_tu.cu.
// Included inside fused256.cuh ONLY when LF_TRI_WIDE_ADA && defined(LF_AF3_MAIN_TU).
//
// Load-time-only invariant (lone == --serve == capture == replay == eager):
//   - prepareModel() probes ready(), resolves fl90::pvOvfDev(), and pre-packs ALL eligible wide non-confidence
//     triangle input & output weights ONCE at model load (outside capture), and repeats automatically before
//     a fold if FORGET_HOOKS clears the cache.
//   - runIn() and runOut() NEVER call capturingNow(), roomFor(), keptMalloc(), or lazy weight packers.
#pragma once
#include "triwide_ada.h"
#if LF_TRI_WIDE_ADA && defined(LF_AF3_MAIN_TU)
#include <algorithm>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace triwa {

inline LF_TLS bool IN_CONF_HEAD = false;

struct Conf16Scope {
  bool prev;
  Conf16Scope() : prev(IN_CONF_HEAD) { IN_CONF_HEAD = true; }
  ~Conf16Scope() { IN_CONF_HEAD = prev; }
  Conf16Scope(const Conf16Scope&) = delete;
  Conf16Scope& operator=(const Conf16Scope&) = delete;
};

struct PackedIn {
  wide_ada_slab::HeldSlab slab{};
  uint8_t* w8 = nullptr;
  float* colInv = nullptr;
  const half *wp = nullptr, *wgate = nullptr, *wgl = nullptr;
  int C = 0;
};

struct PackedOut {
  wide_ada_slab::HeldSlab slab{};
  uint8_t* w8 = nullptr;
  float* colInv = nullptr;
};

struct State {
  int readySt = -1;       // -1 unprobed, 0 unavailable, 1 ready
  bool declined = false;  // no room at the first ask: kept until the weights are forgotten, so that a later job does not change arithmetic
  bool prepared = false;  // true iff all eligible model triangle weights are pre-packed
  unsigned* ovf = nullptr;
  bool hooked = false;
  std::map<std::string, PackedIn> inCache;
  std::map<std::pair<const half*, int>, PackedOut> outCache;
};

inline State& state() {
  static LF_TLS State s;
  return s;
}

inline void clearCache(bool trimPoolAfter = false) {
  State& s = state();
  s.prepared = s.declined = false;
  wide_ada_slab::freeHeldSlabs([&](auto&& fn) {
    for (auto& [k, v] : s.inCache) fn(v.slab);
    for (auto& [k, v] : s.outCache) fn(v.slab);
  }, trimPoolAfter);
  s.inCache.clear();
  s.outCache.clear();
}
inline void decline() { clearCache(/*trimPoolAfter=*/true); state().declined = true; }

inline bool isWideC(int C) {
  return C == 256 || C == 320 || C == 384 || C == 448 || C == 512;
}

// Probe readiness & pre-pack ALL eligible wide non-confidence triangle input & output weights once at load
// (and again after any FORGET_HOOKS clear). Must be called outside CUDA graph capture.
LF_ONCE_T void prepareModel()
#if LF_BODY_T
{
  State& s = state();
  if (!s.hooked) {
    FORGET_HOOKS.push_back([] { clearCache(); });
    s.hooked = true;
  }
  if (s.prepared || s.declined) return;
  if (capturingNow()) return;
  if (ccOf() != 89 || !fp8Tensor() || !lfmath::allowApprox()) return;
  if (s.readySt < 0) {
    s.readySt = ready() ? 1 : 0;
    if (s.readySt && !s.ovf) {
      s.ovf = fl90::pvOvfDev();
      if (!s.ovf) s.readySt = 0;
    }
  }
  if (s.readySt != 1 || !s.ovf) return;

  struct Target {
    std::string pre;
    int C;
  };
  std::vector<Target> targets;
  const std::string projSuffix = ".projection";
  for (const auto& [name, e] : M.index) {
    if (!weightOnDevice(name, e)) continue;
    if (name.size() <= projSuffix.size() ||
        name.compare(name.size() - projSuffix.size(), projSuffix.size(), projSuffix) != 0)
      continue;
    const std::string pre = name.substr(0, name.size() - projSuffix.size());
    if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0) continue;
    if (!hasW(pre + ".gate") || !hasW(pre + ".gatingLinear") || !hasW(pre + ".outputProjection")) continue;
    const size_t glLen = lenW(pre + ".gatingLinear");
    int C = 0;
    for (int cand : {256, 320, 384, 448, 512}) {
      if (glLen == (size_t)cand * (size_t)cand) { C = cand; break; }
    }
    if (!C) continue;
    if (lenW(pre + ".projection") != (size_t)2 * C * C ||
        lenW(pre + ".gate") != (size_t)2 * C * C ||
        lenW(pre + ".outputProjection") != (size_t)C * C)
      continue;
    targets.push_back({pre, C});
  }

  const bool smemInOk = !LF_TRIWA_OUT_ONLY_SM89 && fitsSmem(TRIIN_SMEM);
  // Upfront memory preflight: total packed E4M3 + scale bytes PLUS any cold FP16 weight bytes (!WH && !WH_AT)
  // before calling Wh() or allocHeldSlab(), so tight cards fall back cleanly to stock 16-bit kernels without OOM.
  size_t needBytes = 0;
  std::vector<std::string> cold;
  for (const Target& t : targets) {
    const int C = t.C;
    if (smemInOk && s.inCache.find(t.pre + ".triwa") == s.inCache.end()) {
      const int ntot = (C >> 5) + ((C + 127) >> 7);
      needBytes += wide_ada_slab::alignUp256((size_t)ntot * 128u * (size_t)C)
                 + wide_ada_slab::alignUp256((size_t)ntot * 128u * sizeof(float));
      cold.push_back(t.pre + ".projection");
      cold.push_back(t.pre + ".gate");
      cold.push_back(t.pre + ".gatingLinear");
    }
    if (fitsSmem(triOutSmem(C))) {
      needBytes += wide_ada_slab::alignUp256((size_t)C * (size_t)C)
                 + wide_ada_slab::alignUp256((size_t)C * sizeof(float));
      cold.push_back(t.pre + ".outputProjection");
    }
  }
  needBytes += coldHalfBytes(cold);
  if (needBytes > 0 && !roomFor(needBytes)) { decline(); return; }

  struct Rollback {
    bool committed = false;
    ~Rollback() { if (!committed) clearCache(/*trimPoolAfter=*/true); }
  } rb;

  bool packedAny = false;
  for (const Target& t : targets) {
    const int C = t.C;
    if (smemInOk) {
      const half* Wp = Wh(t.pre + ".projection");
      const half* Wgate = Wh(t.pre + ".gate");
      const half* Wgl = Wh(t.pre + ".gatingLinear");
      if (!Wp || !Wgate || !Wgl) { rb.committed = true; decline(); return; }
      const std::string key = t.pre + ".triwa";
      auto it = s.inCache.find(key);
      if (it == s.inCache.end() || it->second.wp != Wp || it->second.wgate != Wgate ||
          it->second.wgl != Wgl || it->second.C != C) {
        if (it != s.inCache.end()) {
          wide_ada_slab::HeldSlab old = it->second.slab;
          s.inCache.erase(it);
          wide_ada_slab::freeHeldSlabOne(old, false);
        }
        const int ntot = (C >> 5) + ((C + 127) >> 7);
        const size_t wBytes = wide_ada_slab::alignUp256((size_t)ntot * 128u * (size_t)C);
        const size_t scBytes = wide_ada_slab::alignUp256((size_t)ntot * 128u * sizeof(float));
        wide_ada_slab::HeldSlabGuard guard;
        if (!wide_ada_slab::allocHeldSlab(guard.slab, wBytes + scBytes)) { rb.committed = true; decline(); return; }
        PackedIn p{};
        p.wp = Wp; p.wgate = Wgate; p.wgl = Wgl; p.C = C;
        p.w8 = guard.slab.ptr;
        p.colInv = reinterpret_cast<float*>(guard.slab.ptr + wBytes);
        // Pass nullptr for ovf at load time: nonfinite weights still poison colInv=NaN & w8=0x7F
        // so any fold actually reading that block trips ovf, without poisoning unrelated jobs at load.
        packTriIn(Wp, Wgate, Wgl, p.w8, p.colInv, C, nullptr, STREAM);
        CK(cudaGetLastError());      // (a launch that failed is a fault, not a full card)
        // Keep the slab guarded until emplace succeeds (the RHS of assignment runs first).
        auto inserted = s.inCache.emplace(key, p);
        if (inserted.second) inserted.first->second.slab = guard.release();
        packedAny = true;
      }
    }
    if (fitsSmem(triOutSmem(C))) {
      const half* Wout = Wh(t.pre + ".outputProjection");
      if (!Wout) { rb.committed = true; decline(); return; }
      const std::pair<const half*, int> outKey{Wout, C};
      if (s.outCache.find(outKey) == s.outCache.end()) {
        const size_t wBytes = wide_ada_slab::alignUp256((size_t)C * (size_t)C);
        const size_t scBytes = wide_ada_slab::alignUp256((size_t)C * sizeof(float));
        wide_ada_slab::HeldSlabGuard guard;
        if (!wide_ada_slab::allocHeldSlab(guard.slab, wBytes + scBytes)) { rb.committed = true; decline(); return; }
        PackedOut p{};
        p.w8 = guard.slab.ptr;
        p.colInv = reinterpret_cast<float*>(guard.slab.ptr + wBytes);
        packTriOut(Wout, p.w8, p.colInv, C, nullptr, STREAM);
        CK(cudaGetLastError());      // (a launch that failed is a fault, not a full card)
        // Keep the slab guarded until emplace succeeds (the RHS of assignment runs first).
        auto inserted = s.outCache.emplace(outKey, p);
        if (inserted.second) inserted.first->second.slab = guard.release();
        packedAny = true;
      }
    }
  }
  if (packedAny) pdlMarkPack();
  rb.committed = true;
  s.prepared = true;
}
#else
;
#endif

// Everything runIn() tests that does not need the call's pointers or its shape: the card, the
// flags, the head, the width, and whether this prefix's weights are packed and ready. The scratch
// lever asks this before it counts tri.adax / tri.adari, so a call the launch will decline is not
// charged for buffers it will never take. Pure: allocates nothing, packs nothing, launches nothing.
inline bool readyIn(const std::string& pre, int C, int K) {
  if constexpr (LF_TRIWA_OUT_ONLY_SM89) return false;
  if (ccOf() != 89 || !fp8Tensor() || !lfmath::allowApprox()) return false;
  if (IN_CONF_HEAD || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0) return false;
  if (!isWideC(C)) return false;
  if (K <= 0 || K > C) return false;
  if (!fitsSmem(TRIIN_SMEM)) return false;
  if (lenW(pre + ".projection") != (size_t)2 * C * C ||
      lenW(pre + ".gate") != (size_t)2 * C * C ||
      lenW(pre + ".gatingLinear") != (size_t)C * C)
    return false;
  const State& s = state();
  if (!s.prepared || s.readySt != 1 || !s.ovf) return false;
  auto it = s.inCache.find(pre + ".triwa");
  return it != s.inCache.end() && it->second.C == C;
}

inline bool runIn(const std::string& pre, const float* pair, const float* mask,
                  const float* lnScale, const float* lnOffset,
                  const half* Wp, const half* Wgate, const half* Wgl,
                  __nv_fp8_e4m3* a8, __nv_fp8_e4m3* b8, half* t2,
                  int n, int np, size_t cs, int C, int K, bool tr) {
  // Pure deterministic load/job constants: NEVER consults capturingNow() or roomFor(), NEVER lazily packs weights.
  if (!readyIn(pre, C, K)) return false;
  if (!pair || !lnScale || !lnOffset || !Wp || !Wgate || !Wgl || !a8 || !b8 || !t2) return false;
  if (n <= 0 || np <= 0 || np > 65535 || (np & 15) != 0 || cs != (size_t)np * (size_t)np) return false;
  if (((uintptr_t)pair & (PAIR16 ? 7 : 15)) != 0 || (((uintptr_t)a8 | (uintptr_t)b8 | (uintptr_t)t2) & 15) != 0)
    return false;

  const State& s = state();
  auto it = s.inCache.find(pre + ".triwa");
  if (it == s.inCache.end() || it->second.wp != Wp || it->second.wgate != Wgate ||
      it->second.wgl != Wgl || it->second.C != C)
    return false;
  const PackedIn* p = &it->second;

  const int rChunk = chunkRows(C);
  const int allocPad = (int)chunkPadRows(C, cs);
  uint8_t* x8 = scratch<uint8_t>("tri.adax", (size_t)allocPad * (size_t)C);
  float* rowInv = scratch<float>("tri.adari", (size_t)allocPad);
  if ((((uintptr_t)x8) & 15) != 0) return false;

  const int liveAb = (K + 31) / 32;
  fl90::PV_HACC_USED = true;
  return launchTriIn(PAIR16, tr, C, pair, mask, lnScale, lnOffset,
                     p->w8, p->colInv, x8, rowInv, rChunk,
                     a8, b8, reinterpret_cast<T2In*>(t2), n, np, cs, liveAb, s.ovf, STREAM);
}

template <int C, class T2>
inline bool runOut(const __nv_bfloat16* prod, const float* cnScale, const float* cnOffset,
                   const half* Wout, const T2* t2, float* pair,
                   int L, int Lp, RectMap rm, int K) {
  static_assert(C == 256 || C == 320 || C == 384 || C == 448 || C == 512, "wide C");
  static_assert(std::is_same_v<T2, half> || std::is_same_v<T2, __nv_fp8_e4m3>, "half or e4m3 gate");
  // Pure deterministic load/job constants: NEVER consults capturingNow() or roomFor(), NEVER lazily packs weights.
  if (!PAIR16 || ccOf() != 89 || !fp8Tensor() || !lfmath::allowApprox()) return false;
  if (IN_CONF_HEAD || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (!prod || !cnScale || !cnOffset || !Wout || !t2 || !pair) return false;
  if (L <= 0 || Lp <= 0 || K <= 0 || K > C || (K & 63) != 0) return false;
  if (rm.T || rm.J < 0 || rm.i0 < 0 || rm.j0 < 0) return false;
  const size_t plane = rm.J ? rm.size : (size_t)Lp * (size_t)Lp;
  const size_t stride = (rm.J && rm.stride) ? rm.stride : plane;
  if (plane == 0 || plane > 0xFFFFFFFFull || (plane & 7u) != 0 || (stride & 7u) != 0) return false;
  if ((((uintptr_t)prod | (uintptr_t)t2 | (uintptr_t)pair) & 15u) != 0) return false;
  if ((((uintptr_t)cnScale | (uintptr_t)cnOffset) & 7u) != 0) return false;
  if (!fitsSmem(triOutSmem(C))) return false;

  const State& s = state();
  if (!s.prepared || s.readySt != 1 || !s.ovf) return false;
  auto it = s.outCache.find({Wout, C});
  if (it == s.outCache.end()) return false;
  const PackedOut* p = &it->second;

  const RectDesc rd{rm.i0, rm.J, rm.j0, rm.size, rm.stride};
  fl90::PV_HACC_USED = true;
  return launchTriOut(std::is_same_v<T2, __nv_fp8_e4m3>, C,
                      p->w8, p->colInv, prod, cnScale, cnOffset, t2, pair, L, Lp, rd, K, s.ovf, STREAM);
}

}  // namespace triwa
#endif
