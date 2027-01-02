// gridin_wide_ada_host.cuh - Load-time weight preparation, host dispatch, and Conf16Scope
// for gridin_wide_ada_tu.cu. Included inside pairtrack.cuh ONLY when
// LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU).
//
// Load-time-only invariant (lone == --serve == capture == replay == eager):
//   - prepareModel() probes ready(), resolves fl90::pvOvfDev(), runs upfront coldHalfBytes +
//     packed E4M3 roomFor() preflight, and pre-packs ALL eligible wide non-confidence pair-attention
//     Q/K/V/G weights ONCE at model load (and again after FORGET_HOOKS clears the cache).
//   - runCompact() and runFull() NEVER call capturingNow(), roomFor(), allocHeldSlab()/keptMalloc(), or lazy packers.
#pragma once
#include "gridin_wide_ada.h"

#if LF_GRIDIN_WIDE_ADA && !LF_PAIR_FP16 && defined(LF_AF3_MAIN_TU)
#include <algorithm>
#include <map>
#include <string>
#include <vector>

namespace gridwa {

inline LF_TLS bool IN_CONF_HEAD = false;

struct Conf16Scope {
  bool prev;
  Conf16Scope() : prev(IN_CONF_HEAD) { IN_CONF_HEAD = true; }
  ~Conf16Scope() { IN_CONF_HEAD = prev; }
  Conf16Scope(const Conf16Scope&) = delete;
  Conf16Scope& operator=(const Conf16Scope&) = delete;
};

struct PackedQkvg {
  wide_ada_slab::HeldSlab slab{};
  uint8_t* w8 = nullptr;
  float* colInv = nullptr;
  const half *wq = nullptr, *wk = nullptr, *wv = nullptr, *wg = nullptr;
  int C = 0;
};

struct State {
  int readySt = -1;       // -1 unprobed, 0 unavailable, 1 ready
  bool declined = false;  // sticky until FORGET_HOOKS clear so tight cards never flip arithmetic mid-job
  bool prepared = false;
  unsigned* ovf = nullptr;
  bool hooked = false;
  // On a cold load all layers can share one allocation. Per-layer owners
  // are used only if that single allocation is unavailable.
  wide_ada_slab::HeldSlab packed{};
  std::map<std::string, PackedQkvg> cache;
};

inline State& state() {
  static LF_TLS State s;
  return s;
}

inline void clearCache(bool trimPoolAfter = false) {
  State& s = state();
  s.prepared = s.declined = false;
  wide_ada_slab::freeHeldSlabs([&](auto&& fn) {
    fn(s.packed);
    for (auto& kv : s.cache) fn(kv.second.slab);
  }, trimPoolAfter);
  s.cache.clear();
}

inline void decline() {
  clearCache(/*trimPoolAfter=*/true);
  state().declined = true;
}

inline bool isWideC(int C) {
  return C == 320 || C == 384 || C == 448 ||
         ((LF_GRIDIN_WIDE_ADA >= 2 || LF_GRIDIN_WIDE_ADA_I8 >= 2) && (C == 256 || C == 512));
}

// Probe readiness & pre-pack ALL eligible wide non-confidence pair-attention Q/K/V/G weights
// directly from (qProjection, kProjection, vProjection, gatingQuery) once at load time.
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

  struct Target {
    std::string pre;
    int C;
    size_t wBytes() const { return wide_ada_slab::alignUp256((size_t)4 * C * C); }
    size_t bytes() const { return wBytes() + wide_ada_slab::alignUp256((size_t)4 * C * sizeof(float)); }
  };
  std::vector<Target> targets;
  const std::string suffix = ".pairBiasProjection";
  for (const auto& [name, e] : M.index) {
    if (!weightOnDevice(name, e)) continue;
    if (name.size() <= suffix.size() ||
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0)
      continue;
    const std::string pre = name.substr(0, name.size() - suffix.size());
    if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0) continue;
    if (!hasW(pre + ".actNormScale") || !hasW(pre + ".actNormOffset") ||
        !hasW(pre + ".qProjection") || !hasW(pre + ".kProjection") ||
        !hasW(pre + ".vProjection") || !hasW(pre + ".gatingQuery"))
      continue;
    const size_t cLen = lenW(pre + ".actNormScale");
    int C = 0;
    for (int cand : {256, 320, 384, 448, 512}) {
      if (cLen == (size_t)cand && isWideC(cand)) { C = cand; break; }
    }
    if (!C) continue;
    const size_t cc = (size_t)C * (size_t)C;
    if (lenW(pre + ".qProjection") != cc || lenW(pre + ".kProjection") != cc ||
        lenW(pre + ".vProjection") != cc || lenW(pre + ".gatingQuery") != cc)
      continue;
    const size_t wbLen = lenW(name);
    if (wbLen == 0 || wbLen % (size_t)C != 0 || wbLen / (size_t)C > 16u) continue;
    targets.push_back({pre, C});
  }
  // (after the search: a build for narrow models has no such kernel, and its ready() stops)
  if (targets.empty()) { s.prepared = true; return; }
  if (s.readySt < 0) {
    s.readySt = ready() ? 1 : 0;
    if (s.readySt && !s.ovf) {
      s.ovf = fl90::pvOvfDev();
      if (!s.ovf) s.readySt = 0;
    }
  }
  if (s.readySt != 1 || !s.ovf) return;

  size_t packedBytes = 0;
  std::vector<std::string> cold;
  for (const Target& t : targets) {
    if (s.cache.find(t.pre) == s.cache.end()) {
      packedBytes += t.bytes();
      cold.push_back(t.pre + ".qProjection");
      cold.push_back(t.pre + ".kProjection");
      cold.push_back(t.pre + ".vProjection");
      cold.push_back(t.pre + ".gatingQuery");
      cold.push_back(t.pre + ".pairBiasProjection");
    }
  }
  const size_t needBytes = packedBytes + coldHalfBytes(cold);
  if (needBytes > 0 && !roomFor(needBytes)) {
    decline();
    return;
  }

  struct Rollback {
    bool committed = false;
    ~Rollback() { if (!committed) clearCache(/*trimPoolAfter=*/true); }
  } rb;

  // allocHeldSlab synchronizes STREAM to measure held-pool growth. Do
  // that once before queuing the packs, retaining the small allocations
  // as a fallback on fragmented cards. Rollback covers either owner.
  const bool together = s.cache.empty() && targets.size() > 1 &&
                        wide_ada_slab::allocHeldSlab(s.packed, packedBytes);
  size_t offset = 0;
  bool packedAny = false;
  for (const Target& t : targets) {
    const int C = t.C;
    const half* Wq = Wh(t.pre + ".qProjection");
    const half* Wk = Wh(t.pre + ".kProjection");
    const half* Wv = Wh(t.pre + ".vProjection");
    const half* Wg = Wh(t.pre + ".gatingQuery");
    const half* Wb = Wh(t.pre + ".pairBiasProjection");
    if (!Wq || !Wk || !Wv || !Wg || !Wb) {
      rb.committed = true;
      decline();
      return;
    }
    auto it = s.cache.find(t.pre);
    if (it == s.cache.end() || it->second.wq != Wq || it->second.wk != Wk ||
        it->second.wv != Wv || it->second.wg != Wg || it->second.C != C) {
      if (it != s.cache.end()) {
        wide_ada_slab::HeldSlab old = it->second.slab;
        s.cache.erase(it);
        wide_ada_slab::freeHeldSlabOne(old, false);
      }
      wide_ada_slab::HeldSlabGuard guard;
      if (!together && !wide_ada_slab::allocHeldSlab(guard.slab, t.bytes())) {
        rb.committed = true;
        decline();
        return;
      }
      PackedQkvg p{};
      p.wq = Wq; p.wk = Wk; p.wv = Wv; p.wg = Wg; p.C = C;
      p.w8 = together ? s.packed.ptr + offset : guard.slab.ptr;
      p.colInv = reinterpret_cast<float*>(p.w8 + t.wBytes());
      if (together) offset += t.bytes();
      // ovf=nullptr at load time: nonfinite weights poison colInv=NaN & w8=0x7F so any fold reading
      // this block trips ovf via badH2/NaN propagation without poisoning unrelated jobs at load.
      packQkvgDirect(C, Wq, Wk, Wv, Wg, p.w8, p.colInv, nullptr, STREAM);
      CK(cudaGetLastError());
      auto inserted = s.cache.emplace(t.pre, p);
      if (inserted.second && !together) inserted.first->second.slab = guard.release();
      packedAny = true;
    }
  }
  if (packedAny) pdlMarkPack();
  rb.committed = true;
  s.prepared = true;
}
#else
;
#endif

inline unsigned* ovfDev() {
  return state().ovf;
}

inline const PackedQkvg* lookup(const std::string& pre, int C) {
  const State& s = state();
  if (!s.prepared || s.readySt != 1 || !s.ovf) return nullptr;
  auto it = s.cache.find(pre);
  if (it == s.cache.end() || it->second.C != C) return nullptr;
  return &it->second;
}

// Mode A: Single-kernel fused compact gridIn replacing ada::launchGridInWide16Ada (OpenDDE / Protenix-2).
inline bool runCompact(const std::string& pre, int C,
                       const float* pair, const float* lnScale, const float* lnOffset,
                       const half* Wb, const float* qb,
                       half* qgOut, uint8_t* k8, uint8_t* vt8, half* bias,
                       int n, int heads, int stride, bool tr, bool swap, unsigned* pvOvf) {
  if (!PAIR16 || ccOf() != 89 || !fp8Tensor() || !lfmath::allowApprox()) return false;
  if (IN_CONF_HEAD || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0) return false;
  if (C != 256 && C != 384) return false;
#if LF_GRIDIN_WIDE_ADA_I8
  if (C == 256 && LF_GRIDIN_WIDE_ADA < 2) return false;
#endif
  if (!pair || !lnScale || !lnOffset || !Wb || !qgOut || !k8 || !vt8 || !bias || !pvOvf) return false;
  if (n <= 0 || heads <= 0 || heads > 16 || stride < n) return false;
  if (!fitsSmem(compactSmem(C))) return false;
  if ((((uintptr_t)pair | (uintptr_t)qgOut | (uintptr_t)vt8) & 15u) != 0) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 15u) != 0) return false;
  if (((uintptr_t)k8 & 7u) != 0) return false;

  const PackedQkvg* p = lookup(pre, C);
  if (!p) return false;

  fl90::PV_HACC_USED = true;
  return launchCompact(C, reinterpret_cast<const __nv_bfloat16*>(pair), lnScale, lnOffset,
                       p->w8, p->colInv, Wb, qb, qgOut, k8, vt8, bias,
                       n, heads, stride, tr, swap, pvOvf, STREAM);
}

// Mode B eligibility check (pure deterministic load/job constants; never touches capturingNow()/roomFor()).
inline bool canFull(const std::string& pre, const float* pair, int n, int C, int Wd, int heads, size_t pairs) {
  if (!PAIR16 || ccOf() != 89 || !fp8Tensor() || !lfmath::allowApprox()) return false;
  if (IN_CONF_HEAD || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0) return false;
  if (!isWideC(C) || Wd != C || heads <= 0 || heads > 16) return false;
  if (n < 128 || pairs > (size_t)UINT32_MAX || !pair) return false;
  if (((uintptr_t)pair & 15u) != 0) return false;
  const float *ls = W(pre + ".actNormScale"), *lo = W(pre + ".actNormOffset");
  if (!ls || !lo || (((uintptr_t)ls | (uintptr_t)lo) & 15u) != 0) return false;
  if (!fitsSmem(lnBiasFullSmem(C)) || !fitsSmem(fullGemmSmem())) return false;
  return lookup(pre, C) != nullptr;
}

// Mode B execution: L2-hot 2-kernel full-FP16 QKVG gridIn (Mol-1 / Chai-1 / 16-bit attention).
inline bool runFull(const std::string& pre, int C,
                    const float* pair, const float* lnScale, const float* lnOffset,
                    const half* Wb, const float* qb, half* qkvgOut, half* bias,
                    int n, int heads, int stride, int r0, int rows, bool tr, bool swap) {
  const State& s = state();
  const PackedQkvg* p = lookup(pre, C);
  if (!p || !s.ovf) return false;
  if (!qkvgOut || (((uintptr_t)qkvgOut & 15u) != 0)) return false;
  if ((((uintptr_t)lnScale | (uintptr_t)lnOffset) & 15u) != 0) return false;

  const size_t maxChunkRows = std::max<size_t>((size_t)n, (CHUNK_X8_BYTES / (size_t)C));
  const size_t allocRows = std::min<size_t>((size_t)rows * (size_t)n, maxChunkRows);
  uint8_t* x8 = scratch<uint8_t>("grid.waX8", allocRows * (size_t)C);
  float* rowInv = scratch<float>("grid.waRi", allocRows);
  if (((uintptr_t)x8 & 15u) != 0) return false;

  fl90::PV_HACC_USED = true;
  return launchFull(C, reinterpret_cast<const __nv_bfloat16*>(pair), lnScale, lnOffset,
                    p->w8, p->colInv, Wb, qb, x8, rowInv, allocRows,
                    qkvgOut, bias, n, heads, stride, r0, rows, tr, swap, s.ovf, STREAM);
}

}  // namespace gridwa
#endif
