// diff_ada_fp8_host.cuh - Host dispatcher, load-time packed-weight cache, and scratch management for diff_ada_fp8_tu.cu.
// Included inside diffusion.cuh ONLY when LF_DIFF_ADA_FP8 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD).
#pragma once
#include "diff_ada_fp8.h"
#if LF_DIFF_ADA_FP8 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
#include <climits>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace diff_ada_fp8 {

struct WEntry {
  uint8_t* w8 = nullptr;
  float*   wSc = nullptr;
  int K = 0, N = 0;
#if LF_DIFF_ADA_F16ACC
  bool f16Acc = false;  // The activation scale must match the pack that is actually in this entry.
#endif
};

// Disambiguate row-scaled Out and block-32 Down when their weight formats
// can differ. Preserve the original cache keys in a default build.
inline constexpr int kOutPackArg = LF_DIFF_ADA_F16ACC ? 1 : 0;

using WKey = std::tuple<const half*, int, int, int, int, int>;

struct PackSpec {
  const half* wPtr = nullptr;
  int K = 0, N = 0, mode = 0, arg = 0, ldW = 0;
  WKey key() const { return WKey{wPtr, K, N, mode, arg, mode == 1 ? ldW : 0}; }
  size_t bytes() const { return (size_t)N * (size_t)K + (size_t)N * sizeof(float); }
};

enum class PrepState : int { Unprepared = 0, Ready = 1, Failed = 2 };

// Pure C++ load-time prepared-weight state machine (directly unit-testable without GPU):
//   - Load-time-only packing: runtime lookup() is strictly read-only (zero capturingNow()/roomFor() fallbacks).
//   - Single up-front roomFor(totalBytes) gate across the entire deduplicated model weight set.
//   - Atomic OOM rollback: any mid-pack allocation failure frees every staged entry and sets state = Failed.
//   - FORGET_HOOKS clear() frees every entry and resets state = Unprepared for the 1-bool pre-fold guard.
template <class Key, class Entry>
struct PreparedCache {
  std::map<Key, Entry> entries;
  PrepState state = PrepState::Unprepared;

  template <class FreeFn>
  void clear(FreeFn&& freeFn) {
    for (auto& kv : entries) freeFn(kv.second);
    entries.clear();
    state = PrepState::Unprepared;
  }

  template <class Spec, class RoomFn, class AllocPackFn, class FreeFn>
  bool prepare(const std::vector<Spec>& rawSpecs, RoomFn&& roomFn,
               AllocPackFn&& allocPackFn, FreeFn&& freeFn) {
    if (state != PrepState::Unprepared) return state == PrepState::Ready;
    std::vector<Spec> specs;
    specs.reserve(rawSpecs.size());
    std::set<Key> seen;
    size_t totalBytes = 0;
    for (const auto& sp : rawSpecs) {
      if (seen.insert(sp.key()).second) {
        specs.push_back(sp);
        totalBytes += sp.bytes();
      }
    }
    if (specs.empty() || !roomFn(totalBytes)) {
      state = PrepState::Failed;
      return false;
    }
    std::map<Key, Entry> staged;
    for (const auto& sp : specs) {
      Entry e{};
      if (!allocPackFn(sp, e)) {
        for (auto& kv : staged) freeFn(kv.second);
        staged.clear();
        state = PrepState::Failed;
        return false;
      }
      staged.emplace(sp.key(), e);
    }
    entries = std::move(staged);
    state = PrepState::Ready;
    return true;
  }

  const Entry* lookup(const Key& k) const {
    if (state != PrepState::Ready) return nullptr;
    auto it = entries.find(k);
    return it == entries.end() ? nullptr : &it->second;
  }
};

// Pure host eligibility checks (unit-testable without GPU allocations).
// Active ONLY on Ada (sm_89) in default --fp8 mode (!approx); excludes Chai-1 (DENOISER16),
// HelixFold-3 (seqIndexRope / confidence.hf3), --no-fp8 (!fp8Ok), --approx, and pvOvf redo (pvOff/pvHold).
inline bool eligibleModel(int cc, bool fp8Ok, bool approx, bool denoiser16,
                          bool rope, bool hf3Conf, bool smemOk) {
  return cc == 89 && fp8Ok && !approx && !denoiser16 && !rope && !hf3Conf && smemOk;
}

inline bool eligibleBase(int cc, bool fp8Ok, bool approx, bool denoiser16,
                         bool pvOff, bool pvHold, bool rope, bool hf3Conf, bool smemOk) {
  return eligibleModel(cc, fp8Ok, approx, denoiser16, rope, hf3Conf, smemOk) && !pvOff && !pvHold;
}

#if LF_DIFF_NORES_ADA_APPROX
// #2325: prepare once for a compatible server, even if the first job is small.
// The requested sample count belongs to the job and never enters the model cache.
inline LF_TLS bool NORES_JOB = false;
inline bool approxFfwOnly(bool approx) {
  return LF_DIFF_E8 && approx && proc().fp8Asked && proc().approx == 2 && !sparseAllowed() &&
         DIFF_E8_ADA_MODEL && ccOf() == 89 && M.flag("diffusion.transformer.noResidual");
}
#endif

inline PreparedCache<WKey, WEntry>& modelCache() {
  static LF_TLS PreparedCache<WKey, WEntry> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      cache.clear([](WEntry& e) {
        if (e.w8)  CK(lfFree(e.w8));
        if (e.wSc) CK(lfFree(e.wSc));
      });
    });
    hooked = true;
  }
  return cache;
}

// Primed once eagerly inside prepareModel() (outside capture); never gates on capturingNow().
inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    state = ready() ? 1 : 0;
    if (state && !ovf) {
      ovf = fl90::pvOvfDev();
      if (!ovf) state = 0;
    }
  }
  if (!state || !ovf) return false;
  ovfOut = ovf;
  return true;
}

// Load-time (and post-FORGET_HOOKS pre-fold) all-or-nothing weight preparation.
// Pre-packs V+G, Out, and BOTH W1 + W2 for every diffusion.transformer block outside capture.
inline void prepareModel() {
  auto& cache = modelCache();
  if (cache.state != PrepState::Unprepared) return;
  if (capturingNow()) return;   // defensive: never pack or poison state inside capture

  const bool isChai = DENOISER16 || M.flag("trunk.dialect.chaiAtomStack");
#if LF_DIFF_NORES_ADA_APPROX
  const bool ffwOnly = approxFfwOnly(lfmath::allowApprox());
  const bool effApprox = lfmath::allowApprox() && !ffwOnly;
#else
  const bool effApprox = lfmath::allowApprox();
#endif
  if (!DIFF_E8_ADA_MODEL || !eligibleModel(ccOf(), fp8Tensor(), effApprox, isChai,
                     M.flag("trunk.dialect.seqIndexRope"), M.flag("confidence.hf3"),
                     fitsSmem(49152u))) {
    cache.state = PrepState::Failed;
    return;
  }
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) {
    cache.state = PrepState::Failed;
    return;
  }

  const std::string Tn = "diffusion.transformer";
  if (!M.has(Tn + ".channels") || !M.has(Tn + ".heads") || !M.has(Tn + ".dimension") ||
      !M.has(Tn + ".blocksPerSuperBlock") || !M.has(Tn + ".transitionFactor")) {
    cache.state = PrepState::Failed;
    return;
  }
  const int C = (int)M.meta(Tn + ".channels");
  const int heads = (int)M.meta(Tn + ".heads");
  const int D = (int)M.meta(Tn + ".dimension");
  const int Wd = heads * D;
  const int perSuper = (int)M.meta(Tn + ".blocksPerSuperBlock");
  const int factor = (int)M.meta(Tn + ".transitionFactor");
  const int I = C * factor;
  if (C <= 0 || (C & 63) != 0 || Wd <= 0 || (Wd & 31) != 0 || ((2 * Wd) & 63) != 0 ||
      I < 64 || (I & 63) != 0 || perSuper <= 0) {
    cache.state = PrepState::Failed;
    return;
  }

  struct NamedSpec {
    std::string name;
    int K = 0, N = 0, mode = 0, arg = 0, ldW = 0;
    size_t bytes() const { return (size_t)N * (size_t)K + (size_t)N * sizeof(float); }
  };
  std::vector<NamedSpec> named;
  std::set<std::tuple<std::string, int, int, int, int, int>> seenNames;
  size_t estBytes = 0;
  auto addNamed = [&](const std::string& name, int K, int N, int mode, int arg, int ldW) {
    auto nk = std::make_tuple(name, K, N, mode, arg, mode == 1 ? ldW : 0);
    if (seenNames.insert(nk).second) {
      NamedSpec ns{name, K, N, mode, arg, ldW};
      estBytes += ns.bytes();
      named.push_back(std::move(ns));
    }
  };

  for (int sb = 0; hasW(Tn + ".superBlocks." + std::to_string(sb) + ".pairLogitsProjection"); ++sb) {
    for (int k = 0; k < perSuper; ++k) {
      const std::string B = Tn + ".superBlocks." + std::to_string(sb) + ".blocks." + std::to_string(k);
#if LF_DIFF_NORES_ADA_APPROX
      if (!ffwOnly) {
#endif
      // 1) Hybrid QKVg V+G slice (mode=1)
      if (hasW(B + ".qProjection") && hasW(B + ".kProjection") &&
          hasW(B + ".vProjection") && hasW(B + ".gatingQuery")) {
        const std::string wq = qkvgWeight(B, C, Wd, false);
        if (lenW(wq) == (size_t)C * (size_t)(4 * Wd))
          addNamed(wq, C, 2 * Wd, 1, 2 * Wd, 4 * Wd);
      }
      // 2) Attention Out (row-scaled)
      const std::string wOut = B + ".Transition2";
      if (hasW(wOut) && lenW(wOut) == (size_t)Wd * (size_t)C)
        addNamed(wOut, Wd, C, 0, kOutPackArg, C);
#if LF_DIFF_NORES_ADA_APPROX
      }
#endif
      // 3) Fused SwiGLU FFN: ALWAYS pack BOTH W1 (mode=2/3) and W2 (mode=0) together atomically.
      if (hasW(B + ".ffwTransition1") && hasW(B + ".ffwTransition2")) {
        bool up = false;
        const std::string w1 = upGatedTransition1(B, C, I, up);
        const int upCols = (up ? 3 : 2) * I;
        const std::string w2 = B + ".ffwTransition2";
        if (lenW(w1) == (size_t)C * (size_t)upCols && lenW(w2) == (size_t)I * (size_t)C) {
          addNamed(w1, C, upCols, up ? 3 : 2, I, upCols);
          addNamed(w2, I, C, 0, 0, C);
        }
      }
    }
  }
  // (joined weights not built yet are made on the way, in f16: counted too, for that allocation has no way back)
  std::set<std::string> joined;
  for (const auto& ns : named)
    if (CONCAT.count(ns.name) && !WH.count(ns.name) && joined.insert(ns.name).second) estBytes += lenW(ns.name) * sizeof(half);
  if (named.empty() || !roomFor(estBytes)) {
    cache.state = PrepState::Failed;
    return;
  }

  std::vector<PackSpec> specs;
  specs.reserve(named.size());
  for (const auto& ns : named)
    specs.push_back(PackSpec{Wh(ns.name), ns.K, ns.N, ns.mode, ns.arg, ns.ldW});

  auto freeEntry = [](WEntry& e) {
    if (e.w8)  CK(lfFree(e.w8));
    if (e.wSc) CK(lfFree(e.wSc));
    e.w8 = nullptr; e.wSc = nullptr;
  };
#if LF_DIFF_ADA_F16ACC
#if LF_DIFF_NORES_ADA_APPROX
  const bool useF16Acc = !ffwOnly && readyF16Acc();
#else
  const bool useF16Acc = readyF16Acc();
#endif
#endif
  // (no overflow flag: a weight that is not finite is stored as NaN and raises it where a fold uses it)
  const bool ok = cache.prepare(
      specs,
      [](size_t totalBytes) { return roomFor(totalBytes); },
      [&](const PackSpec& sp, WEntry& e) {
        e.K = sp.K; e.N = sp.N;
        const size_t wBytes = (size_t)sp.N * (size_t)sp.K;
        const size_t sBytes = (size_t)sp.N * sizeof(float);
        if (keptMalloc(&e.w8, wBytes) != cudaSuccess) {
          (void)cudaGetLastError();
          return false;
        }
        if (keptMalloc(&e.wSc, sBytes) != cudaSuccess) {
          (void)cudaGetLastError();
          CK(lfFree(e.w8));
          e.w8 = nullptr;
          return false;
        }
        // Only row-scaled weights (V+G mode=1, Out mode=0/arg=1, Up2/3 mode=2/3) use 14.0f caps under F16Acc;
        // block-32 Down (mode=0, arg=0) always stays on stock 448.0f + mma8f.
#if LF_DIFF_ADA_F16ACC
        e.f16Acc = useF16Acc && (sp.mode != 0 || sp.arg != 0);
        if (e.f16Acc) {
          if      (sp.mode == 1) packLinearSliceF16Acc(sp.wPtr, e.w8, e.wSc, sp.K, sp.ldW, sp.arg, sp.N, nullptr, STREAM);
          else if (sp.mode == 2) packUp2F16Acc(sp.wPtr, e.w8, e.wSc, sp.K, sp.arg, nullptr, STREAM);
          else if (sp.mode == 3) packUp3F16Acc(sp.wPtr, e.w8, e.wSc, sp.K, sp.arg, nullptr, STREAM);
          else                   packLinearF16Acc(sp.wPtr, e.w8, e.wSc, sp.K, sp.N, nullptr, STREAM);
        } else
#endif
        {
          if      (sp.mode == 1) packLinearSlice(sp.wPtr, e.w8, e.wSc, sp.K, sp.ldW, sp.arg, sp.N, nullptr, STREAM);
          else if (sp.mode == 2) packUp2(sp.wPtr, e.w8, e.wSc, sp.K, sp.arg, nullptr, STREAM);
          else if (sp.mode == 3) packUp3(sp.wPtr, e.w8, e.wSc, sp.K, sp.arg, nullptr, STREAM);
          else                   packLinear(sp.wPtr, e.w8, e.wSc, sp.K, sp.N, nullptr, STREAM);
        }
        return true;
      },
      freeEntry);
  if (ok) pdlMarkPack();
}

// 1-bool pre-fold guard (no-op when already prepared at load; re-prepares eagerly after FORGET_HOOKS clear).
inline void ensurePrepared() {
  if (modelCache().state == PrepState::Unprepared) prepareModel();
}

// Strict read-only runtime lookup (zero lazy packing, zero capturingNow()/roomFor() fallbacks).
inline const WEntry* lookupPacked(const half* wPtr, int K, int N, int mode, int arg, int ldW) {
  return modelCache().lookup(WKey{wPtr, K, N, mode, arg, mode == 1 ? ldW : 0});
}

inline bool active() {
#if LF_DIFF_NORES_ADA_APPROX
  const bool approx = lfmath::allowApprox();
  const bool ffwOnly = approxFfwOnly(approx);
  if (ffwOnly && (!NORES_JOB || diffStep16())) return false;
  const bool effApprox = approx && !ffwOnly;
#else
  const bool effApprox = lfmath::allowApprox();
#endif
  return modelCache().state == PrepState::Ready &&
         eligibleBase(ccOf(), fp8Tensor(), effApprox, DENOISER16,
                      fl90::PV_HACC_OFF, fl90::PV_HACC_HOLD,
                      M.flag("trunk.dialect.seqIndexRope"), M.flag("confidence.hf3"),
                      fitsSmem(49152u));
}

// Hybrid QKVg (C -> 4*Wd): exact FP16-F32 Q+K via cublasGemmEx + exact FP32-accum E4M3 V+G (strided ldy = 4*Wd).
inline bool runQkvHybrid(const half* X, half* qkvg, size_t rows, int C, int Wd, const std::string& wqName) {
  if (!active() || rows < 64 || C <= 0 || (C & 63) != 0 || Wd <= 0 || (Wd & 31) != 0 ||
      !X || !qkvg || X == qkvg || (((uintptr_t)X | (uintptr_t)qkvg) & 15u) != 0)
    return false;
  const int nHalf = 2 * Wd, ldy = 4 * Wd;
  if ((nHalf & 63) != 0 || (ldy & 7) != 0 || (((uintptr_t)(qkvg + nHalf)) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)std::max(C, ldy) ||
      lenW(wqName) != (size_t)C * (size_t)ldy)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const half* wPtr = Wh(wqName);
  const WEntry* weVG = lookupPacked(wPtr, C, nHalf, 1, nHalf, ldy);
  if (!weVG) return false;
  const int nRows = (int)rows;
  const bool isSide = (DT_FORK && STREAM == sideStream().s);
  uint8_t* x8 = scratch<uint8_t>(isSide ? "dt.ada8x.s" : "dt.ada8x", (size_t)nRows * (size_t)C);
  float*  xSc = scratch<float>(isSide ? "dt.ada8xsc.s" : "dt.ada8xsc", (size_t)nRows + 16u);
  const float one = 1.f, zero = 0.f;
  // 1) Exact FP16-F32 Q+K directly into qkvg[:, 0..2*Wd)
  CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, nHalf, nRows, C, &one, wPtr, CUDA_R_16F, ldy,
                  X, CUDA_R_16F, C, &zero, qkvg, CUDA_R_16F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  // 2) Per-row/per-col E4M3 V+G directly into qkvg[:, 2*Wd..4*Wd)
  fl90::PV_HACC_USED = true;
#if LF_DIFF_ADA_F16ACC
  if (weVG->f16Acc) {
    quantRowF16Acc(X, x8, xSc, nRows, C, ovf, STREAM);
    return launchGemmRowF16Acc(x8, xSc, weVG->w8, weVG->wSc, qkvg + nHalf, nRows, C, nHalf, ldy, 1.f,
                               gemm16Sms(), ovf, STREAM);
  }
#endif
  quantRow(X, x8, xSc, nRows, C, ovf, STREAM);
  return launchGemm(x8, xSc, weVG->w8, weVG->wSc, qkvg + nHalf, nRows, C, nHalf, ldy, 1.f, false,
                    gemm16Sms(), ovf, STREAM);
}

// Attention output projection (Wd -> C) in default --fp8 mode.
inline bool runOut(const half* X, half* Y, size_t rows, int inK, int outN, const std::string& wName, float alpha = 1.f) {
  if (!active() || rows < 64 || inK <= 0 || (inK & 63) != 0 || outN <= 0 || (outN & 63) != 0 ||
      !X || !Y || X == Y || (((uintptr_t)X | (uintptr_t)Y) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)std::max(inK, outN) || lenW(wName) != (size_t)inK * (size_t)outN)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const half* wPtr = Wh(wName);
  const WEntry* we = lookupPacked(wPtr, inK, outN, 0, kOutPackArg, outN);
  if (!we) return false;
  const int nRows = (int)rows;
  const bool isSide = (DT_FORK && STREAM == sideStream().s);
  uint8_t* x8 = scratch<uint8_t>(isSide ? "dt.ada8x.s" : "dt.ada8x", (size_t)nRows * (size_t)inK);
  float*  xSc = scratch<float>(isSide ? "dt.ada8xsc.s" : "dt.ada8xsc", (size_t)nRows + 16u);
  fl90::PV_HACC_USED = true;
#if LF_DIFF_ADA_F16ACC
  if (we->f16Acc) {
    quantRowF16Acc(X, x8, xSc, nRows, inK, ovf, STREAM);
    return launchGemmRowF16Acc(x8, xSc, we->w8, we->wSc, Y, nRows, inK, outN, outN, alpha,
                               gemm16Sms(), ovf, STREAM);
  }
#endif
  quantRow(X, x8, xSc, nRows, inK, ovf, STREAM);
  return launchGemm(x8, xSc, we->w8, we->wSc, Y, nRows, inK, outN, outN, alpha, false,
                    gemm16Sms(), ovf, STREAM);
}

// Fused SwiGLU FFN (both 2-branch !up and Boltz-2 3-branch up, plus RF3 noResidual & DT_FORK side stream):
//   quantRow(tn) -> launchUpSwiglu2/3 -> (g8 [M, I], gSc [I/32, M]) -> launchGemm(Down, block32A=true) -> proj [M, C].
inline bool runFusedFfw(const half* tn, half* proj, size_t rows, int C, int I, bool up3,
                        const std::string& w1Name, const std::string& w2Name) {
  const int upCols = (up3 ? 3 : 2) * I;
  if (!active() || rows < 64 || C <= 0 || (C & 63) != 0 || I < 64 || (I & 63) != 0 ||
      !tn || !proj || tn == proj || (((uintptr_t)tn | (uintptr_t)proj) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)upCols ||
      lenW(w1Name) != (size_t)C * (size_t)upCols || lenW(w2Name) != (size_t)I * (size_t)C)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const half* w1Ptr = Wh(w1Name);
  const half* w2Ptr = Wh(w2Name);
  const WEntry* we1 = lookupPacked(w1Ptr, C, upCols, up3 ? 3 : 2, I, upCols);
  const WEntry* we2 = lookupPacked(w2Ptr, I, C, 0, 0, C);
  if (!we1 || !we2) return false;
  const int nRows = (int)rows;
  const bool isSide = (DT_FORK && STREAM == sideStream().s);
  const size_t gScLen = (size_t)(I >> 5) * (size_t)nRows;
  uint8_t* x8  = scratch<uint8_t>(isSide ? "dt.ada8x.s" : "dt.ada8x", (size_t)nRows * (size_t)C);
  float*   xSc = scratch<float>(isSide ? "dt.ada8xsc.s" : "dt.ada8xsc", (size_t)nRows + 16u);
  uint8_t* g8  = scratch<uint8_t>(isSide ? "dt.ada8g.s" : "dt.ada8g", (size_t)nRows * (size_t)I);
  float*   gSc = scratch<float>(isSide ? "dt.ada8gsc.s" : "dt.ada8gsc", gScLen);
  if (M.flag("diffusion.transformer.noResidual") && !isSide) {
    scratch<uint8_t>("dt.ada8x.s", (size_t)nRows * (size_t)C);
    scratch<float>("dt.ada8xsc.s", (size_t)nRows + 16u);
    scratch<uint8_t>("dt.ada8g.s", (size_t)nRows * (size_t)I);
    scratch<float>("dt.ada8gsc.s", gScLen);
  }
  const int sms = gemm16Sms();
  fl90::PV_HACC_USED = true;
  bool upOk = false;
#if LF_DIFF_ADA_F16ACC
  if (we1->f16Acc) {
    quantRowF16Acc(tn, x8, xSc, nRows, C, ovf, STREAM);
    upOk = up3
        ? launchUpSwiglu3F16Acc(x8, xSc, we1->w8, we1->wSc, g8, gSc, nRows, C, I, sms, ovf, STREAM)
        : launchUpSwiglu2F16Acc(x8, xSc, we1->w8, we1->wSc, g8, gSc, nRows, C, I, sms, ovf, STREAM);
  } else
#endif
  {
    quantRow(tn, x8, xSc, nRows, C, ovf, STREAM);
    upOk = up3
        ? launchUpSwiglu3(x8, xSc, we1->w8, we1->wSc, g8, gSc, nRows, C, I, sms, ovf, STREAM)
        : launchUpSwiglu2(x8, xSc, we1->w8, we1->wSc, g8, gSc, nRows, C, I, sms, ovf, STREAM);
  }
  if (!upOk) return false;
  return launchGemm(g8, gSc, we2->w8, we2->wSc, proj, nRows, I, C, C, 1.f, true, sms, ovf, STREAM);
}

}  // namespace diff_ada_fp8
#endif
