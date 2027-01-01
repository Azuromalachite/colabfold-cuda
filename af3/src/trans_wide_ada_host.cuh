// trans_wide_ada_host.cuh - Load-time weight preparation & host dispatcher for trans_wide_ada_tu.cu.
// Included inside pairtrack.cuh ONLY when LF_TRANS_WIDE_ADA && defined(LF_AF3_MAIN_TU).
//
// Load-time-only invariant (lone == --serve == capture == replay == eager):
//   - prepareModel() probes ready(), resolves fl90::pvOvfDev(), and pre-packs ALL eligible wide non-confidence
//     pairTransition (W1 + W2) weights ONCE at model load (outside capture), and repeats automatically before
//     a fold if FORGET_HOOKS clears the cache.
//   - run() NEVER calls capturingNow(), roomFor(), keptMalloc(), or lazy weight packers.
#pragma once
#include "trans_wide_ada.h"
#if LF_TRANS_WIDE_ADA && defined(LF_AF3_MAIN_TU)
#include <map>
#include <string>
#include <vector>

namespace trans_wide_ada {

struct Packed {
  wide_ada_slab::HeldSlab slab{};
  uint8_t* w1_8 = nullptr;
  float*   w1Inv = nullptr;
  uint8_t* w2_8 = nullptr;
  float*   w2Inv = nullptr;
  const half* w1 = nullptr;
  const half* w2 = nullptr;
  int C = 0, I = 0;
};

struct State {
  int readySt = -1;       // -1 unprobed, 0 unavailable, 1 ready
  bool declined = false;  // no room at the first ask: kept until the weights are forgotten, so that a later job does not change arithmetic
  bool prepared = false;  // true iff all eligible wide pairTransition weights are pre-packed
  unsigned* ovf = nullptr;
  bool hooked = false;
  std::map<std::string, Packed> cache;
};

inline State& state() {
  static LF_TLS State s;
  return s;
}

inline void clearCache(bool trimPoolAfter = false) {
  State& s = state();
  s.prepared = s.declined = false;
  wide_ada_slab::freeHeldSlabs([&](auto&& fn) {
    for (auto& kv : s.cache) fn(kv.second.slab);
  }, trimPoolAfter);
  s.cache.clear();
}
inline void decline() { clearCache(/*trimPoolAfter=*/true); state().declined = true; }

// Empty for a model that does not participate. A cache clear within the
// same model keeps its selection, a model switch drops any previous refusal.
inline LF_TLS std::string selectedName;
inline void setModel(const std::string& name) {
  if (name == selectedName) return;
  if (!selectedName.empty()) {
    clearCache();
    selectedName.clear();
  }
  const int bit = name == "protenix2" ? 1 : name == "opendde" ? 2 : 4;
  const bool wantMol1 = name == "mol1" && (LF_TRANS_WIDE_ADA_MODELS & 8);
  if (!name.empty() && ((LF_TRANS_WIDE_ADA_MODELS & bit) || wantMol1)) selectedName = name;
}
inline bool enabled() {
  return !selectedName.empty() && ccOf() == 89 && lfmath::allowApprox() && fp8Tensor();
}

// Probe readiness & pre-pack ALL eligible wide non-confidence pairTransition (W1 + W2) weights once at load
// (and again after any FORGET_HOOKS clear). Must be called outside CUDA graph capture.
inline void prepareModel() {
  if (!enabled()) return;
  State& s = state();
  if (!s.hooked) {
    FORGET_HOOKS.push_back([] { clearCache(); });
    s.hooked = true;
  }
  if (s.prepared || s.declined) return;
  if (capturingNow()) return;

  struct Target {
    std::string pre;
    int C, I;
  };
  std::vector<Target> targets;
  const std::string t1Suffix = ".pairTransition.transition1";
  const size_t cutSuffix = sizeof(".transition1") - 1;
  for (const auto& [name, e] : M.index) {
    if (!weightOnDevice(name, e)) continue;
    if (name.size() <= t1Suffix.size() ||
        name.compare(name.size() - t1Suffix.size(), t1Suffix.size(), t1Suffix) != 0)
      continue;
    const std::string pre = name.substr(0, name.size() - cutSuffix);
    if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0) continue;
    if (!hasW(pre + ".transition2") || !hasW(pre + ".inputLayerNormScale")) continue;
    const int C = (int)lenW(pre + ".inputLayerNormScale");
    // Same exclusion as eligible(): do not spend packed bytes on a head the kernel will decline.
    if (C == 256 && pre.compare(0, 9, "affinity.") == 0) continue;
    if (!supportedC(C) || !fitsSmem(smemFor(C))) continue;
    const size_t w1Len = lenW(pre + ".transition1");
    if (w1Len == 0 || (w1Len % (2 * (size_t)C)) != 0) continue;
    const int I = (int)(w1Len / (2 * (size_t)C));
    if (I <= 0 || (I & 31) != 0 || lenW(pre + ".transition2") != (size_t)I * (size_t)C) continue;
#if LF_TI8F_PREFER_SM89 && LF_TI8F_SM89 && defined(LF_AF3_MAIN_TU)
    // Skip C=256 transitions already claimed by ti8f_sm89 so both slabs are not allocated at load time.
    if (C == ti8::C && (I % ti8f::NC) == 0 && adaInt8Eligible(pre) &&
        smHolds(2, ti8f::smem()) && ti8f_sm89::lookup(pre, I) != nullptr)
      continue;
#endif
    targets.push_back({pre, C, I});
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

  // Upfront memory preflight: total packed E4M3 + scale bytes PLUS any cold FP16 weight bytes (!WH && !WH_AT)
  // before calling Wh() or allocHeldSlab(), so tight cards fall back cleanly to stock 16-bit kernels without OOM.
  size_t needBytes = 0;
  std::vector<std::string> cold;
  for (const Target& t : targets) {
    if (s.cache.find(t.pre + ".twa32") == s.cache.end()) {
      needBytes += wide_ada_slab::alignUp256(w1Bytes(t.C, t.I))
                 + wide_ada_slab::alignUp256(w1InvCount(t.I) * sizeof(float))
                 + wide_ada_slab::alignUp256(w2Bytes(t.C, t.I))
                 + wide_ada_slab::alignUp256(w2InvCount(t.C, t.I) * sizeof(float));
      cold.push_back(t.pre + ".transition1");
      cold.push_back(t.pre + ".transition2");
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
    const half* W1 = Wh(t.pre + ".transition1");
    const half* W2 = Wh(t.pre + ".transition2");
    if (!W1 || !W2) { rb.committed = true; decline(); return; }
    const std::string key = t.pre + ".twa32";
    auto it = s.cache.find(key);
    if (it != s.cache.end() && it->second.w1 == W1 && it->second.w2 == W2 &&
        it->second.C == t.C && it->second.I == t.I)
      continue;
    if (it != s.cache.end()) {
      wide_ada_slab::HeldSlab old = it->second.slab;
      s.cache.erase(it);
      wide_ada_slab::freeHeldSlabOne(old, false);
    }
    const size_t o1 = 0;
    const size_t o2 = wide_ada_slab::alignUp256(w1Bytes(t.C, t.I));
    const size_t o3 = o2 + wide_ada_slab::alignUp256(w1InvCount(t.I) * sizeof(float));
    const size_t o4 = o3 + wide_ada_slab::alignUp256(w2Bytes(t.C, t.I));
    const size_t total = o4 + wide_ada_slab::alignUp256(w2InvCount(t.C, t.I) * sizeof(float));
    wide_ada_slab::HeldSlabGuard guard;
    if (!wide_ada_slab::allocHeldSlab(guard.slab, total)) { rb.committed = true; decline(); return; }
    Packed e{};
    e.w1 = W1; e.w2 = W2; e.C = t.C; e.I = t.I;
    e.w1_8  = guard.slab.ptr + o1;
    e.w1Inv = reinterpret_cast<float*>(guard.slab.ptr + o2);
    e.w2_8  = guard.slab.ptr + o3;
    e.w2Inv = reinterpret_cast<float*>(guard.slab.ptr + o4);
    // Pass nullptr for ovf at load time: nonfinite weights still poison w1Inv/w2Inv=NaN & w1_8/w2_8=0x7F
    // so any fold actually reading that block trips ovf, without poisoning unrelated jobs at load.
    packWeights(W1, W2, e.w1_8, e.w1Inv, e.w2_8, e.w2Inv, t.C, t.I, nullptr, STREAM);
    CK(cudaGetLastError());      // (a launch that failed is a fault, not a full card)
    // Keep the slab guarded until emplace succeeds (the RHS of assignment runs first).
    auto inserted = s.cache.emplace(key, e);
    if (inserted.second) inserted.first->second.slab = guard.release();
    packedAny = true;
  }
  if (packedAny) pdlMarkPack();
  rb.committed = true;
  s.prepared = true;
}

// Pure host eligibility check (unit-testable without GPU allocations).
inline bool eligible(bool pair16, int cc, bool fp8Ok, bool approx,
                     bool pvOff, bool pvHold, const std::string& pre,
                     int C, int I, size_t rows, size_t minRows,
                     const void* x, const void* dst, bool smemOk) {
  if (!pair16 || cc != 89 || !fp8Ok || !approx) return false;
  if (pvOff || pvHold) return false;
  // Keep confidence heads exact 16-bit.
  if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0) return false;
  // ...and the affinity head, as the sm_120 sibling does (mx8wide12host.cuh, LF_MXFP8_WIDE256_SM12):
  // it is a separate head at C = 256 and was never meant to take an 8-bit transition here either.
  if (C == 256 && pre.compare(0, 9, "affinity.") == 0) return false;
  if (!supportedC(C) || I <= 0 || (I & 31) != 0) return false;
  if (rows < minRows || !x || !dst) return false;
  if ((((uintptr_t)x | (uintptr_t)dst) & 15u) != 0) return false;
  return smemOk;
}

inline bool run(const float* x, float* dst, size_t rows, int C, int I, const std::string& pre) {
  // Pure deterministic load/job constants: NEVER consults capturingNow() or roomFor(), NEVER lazily packs weights.
  const size_t minRows = (size_t)FUSED_WIDE_MIN_TOKENS * FUSED_WIDE_MIN_TOKENS;
  if (selectedName.empty()) return false;
  if (!eligible(PAIR16, ccOf(), fp8Tensor(), lfmath::allowApprox(),
                fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD, pre, C, I, rows, minRows, x, dst,
                fitsSmem(smemFor(C))))
    return false;
  if (lenW(pre + ".transition1") != (size_t)C * 2 * (size_t)I ||
      lenW(pre + ".transition2") != (size_t)I * (size_t)C)
    return false;

  const State& s = state();
  if (!s.prepared || s.readySt != 1 || !s.ovf) return false;

  const half* W1 = Wh(pre + ".transition1");
  const half* W2 = Wh(pre + ".transition2");
  auto it = s.cache.find(pre + ".twa32");
  if (it == s.cache.end() || it->second.w1 != W1 || it->second.w2 != W2 ||
      it->second.C != C || it->second.I != I)
    return false;
  const Packed* p = &it->second;

  const float* sc = W(pre + ".inputLayerNormScale");
  const float* of = W(pre + ".inputLayerNormOffset");
  fl90::PV_HACC_USED = true;
  return launch(x, dst, sc, of, p->w1_8, p->w1Inv, p->w2_8, p->w2Inv, rows, C, I, s.ovf, STREAM);
}

}  // namespace trans_wide_ada
#endif
