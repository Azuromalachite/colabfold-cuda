// mx8glu3_12host.cuh - host dispatcher and weight cache for 0-ULP bit-exact fused 3-way
// MXFP8 FFN (Boltz-2) on Blackwell (sm_120a / sm_121a, >= 114 SMs).
// Reuses mx8df2::{quantF16, quantWeightKM, launchGemm} alongside mx8glu3_12::launchUpSwiglu3.
#pragma once
#include "mx8glu3_12.h"
#if LF_MX8_GLU3_SM12 && LF_MXFP8_DIFF2_SM12 && (LF_MXFP8_DIFF_SM12 & 1) && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
#include <climits>
#include <map>
#include <tuple>

namespace mx8glu3_12 {

struct WEntry {
  uint8_t* w8 = nullptr;
  uint32_t* sf = nullptr;
  int K = 0, N = 0, Np = 0;
};

inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    if (capturingNow()) return false;
    state = (ready() && mx8df2::ready()) ? 1 : 0;
    if (state) {
      ovf = fl90::pvOvfDev();
      if (!ovf) state = 0;
    }
  }
  if (state != 1) return false;
  ovfOut = ovf;
  return true;
}

inline bool active() {
  // Match mx8df12::active() on sm_120 (>= 114 SMs); when LF_BZ2_MX8_APPROX_SM12=1, explicitly extend
  // --approx to Boltz-2 only (mx8df2::BZ2_ON) while leaving other models, --no-fp8, --f32, and <114 SM / cc 121 untouched.
  return MXFP8_MODEL && fp8Tensor() && (!lfmath::allowApprox() || (LF_BZ2_MX8_APPROX_SM12 && mx8df2::BZ2_ON && NS >= 2)) && !DENOISER16 && !SCRATCH_DIRECT &&
#if LF_DIFF_NVFP4_SM12 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
         !nv4df12::mode() &&
#endif
         ccOf() == 120 && gemm16Sms() >= 114 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD &&
         fitsSmem(49712u);
}

inline const WEntry* packedWeight(const half* wPtr, int inK, int outN, int tag, unsigned* ovf) {
  using Key = std::tuple<const half*, int, int, int>;
  static LF_TLS std::map<Key, WEntry> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) {
        if (v.w8) CK(cudaFreeAsync(v.w8, STREAM));
        if (v.sf) CK(cudaFreeAsync(v.sf, STREAM));
      }
      cache.clear();
    });
    hooked = true;
  }
  const Key key{wPtr, inK, outN, tag};
  auto it = cache.find(key);
  if (it != cache.end()) return &it->second;
  if (capturingNow()) return nullptr;
  const int Np = (outN + 255) & ~255;
  const size_t wBytes = (size_t)outN * (size_t)inK;
  const size_t sfBytes = (size_t)(inK >> 7) * (size_t)Np * sizeof(uint32_t);
  if (!roomFor(wBytes + sfBytes)) return nullptr;
  WEntry e;
  e.K = inK; e.N = outN; e.Np = Np;
  e.w8 = poolAllocT<uint8_t>(wBytes);
  e.sf = poolAllocT<uint32_t>((size_t)(inK >> 7) * (size_t)Np);
  if (tag == 1) quantUpSwiglu3W(wPtr, e.w8, e.sf, inK, outN / 3, Np, ovf, STREAM);
  else          mx8df2::quantWeightKM(wPtr, e.w8, e.sf, inK, outN, Np, outN, 0, ovf, STREAM);
  pdlMarkPack();
  return &(cache[key] = e);
}

struct Ffw3Plan {
  const WEntry *we1 = nullptr, *we2 = nullptr;
  uint8_t* x8 = nullptr;
  uint32_t* sfX = nullptr;
  unsigned* ovf = nullptr;
};

inline bool planFfw3(Ffw3Plan& p, const half* tn, const half* proj, size_t rows, int C, int I,
                     const std::string& w1Name, const std::string& w2Name) {
  const int upCols = 3 * I;
  if (!active() || (DT_FORK && STREAM == sideStream().s) || rows < 64 ||
      C <= 0 || (C & 127) != 0 || I < 128 || (I & 127) != 0 ||
      !tn || !proj || tn == proj || (((uintptr_t)tn | (uintptr_t)proj) & 15u) != 0 ||
      rows > (size_t)INT_MAX / (size_t)upCols ||
      lenW(w1Name) != (size_t)C * (size_t)upCols || lenW(w2Name) != (size_t)I * (size_t)C)
    return false;
  if (!ensureReady(p.ovf)) return false;
  const half* w1Ptr = Wh(w1Name);
  const half* w2Ptr = Wh(w2Name);
  p.we1 = packedWeight(w1Ptr, C, upCols, 1, p.ovf);
  p.we2 = p.we1 ? packedWeight(w2Ptr, I, C, 0, p.ovf) : nullptr;     // (both or neither: a lone copy would only take room)
  if (!p.we1 || !p.we2) return false;
  const int M = (int)rows;
  const int Mp = (M + 127) & ~127;
  p.x8 = scratch<uint8_t>("dt.mx8x3", (size_t)M * (size_t)C);
  p.sfX = scratch<uint32_t>("dt.mx8sfx3", (size_t)(C >> 7) * (size_t)Mp);
  return true;
}

// 0-ULP bit-exact fused 3-way SwiGLU FFW for Boltz-2:
//   tn[M, C] -> (adamx2_12 or quantF16) -> mx8UpSwiglu3K -> mx8df2::launchGemm(Down) -> proj[M, C].
inline bool runFusedFfw3(const Ffw3Plan& p, const half* tn, half* proj, size_t rows, int C, int I, bool quantized) {
  const int M = (int)rows;
  const int Mp = (M + 127) & ~127;
  uint8_t* g8 = scratch<uint8_t>("dt.mx8g3", (size_t)M * (size_t)I);
  uint32_t* sfG = scratch<uint32_t>("dt.mx8sfg3", (size_t)(I >> 7) * (size_t)Mp);
  fl90::PV_HACC_USED = true;
  if (!quantized) mx8df2::quantF16(tn, p.x8, p.sfX, M, Mp, C, p.ovf, STREAM);
  const bool ok =
      launchUpSwiglu3(p.x8, p.sfX, p.we1->w8, p.we1->sf, g8, sfG, M, I, C, Mp, p.we1->Np, p.ovf, STREAM) &&
      mx8df2::launchGemm(g8, sfG, p.we2->w8, p.we2->sf, proj, M, C, I, Mp, p.we2->Np, C, 1.f, p.ovf, STREAM);
  if (!ok && quantized) lfFailJob("the denoiser's 3-way transition could not start on its 8-bit input (mx8glu3_12)");
  return ok;
}

}  // namespace mx8glu3_12
#endif
