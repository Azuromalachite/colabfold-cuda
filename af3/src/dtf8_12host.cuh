// dtf8_12host.cuh - Host dispatcher and interleaved E4M3 weight cache for Blackwell
// full-rate kind::mxf8f6f4 unity-scale diffusion FP8 GEMM + fused Up+SwiGLU->E4M3 (dtf8_12_tu.cu).
// Included inside diffusion.cuh ONLY when LF_DT_F8_SM12 != 0 && LF_AF3_MAIN_TU && LF_FL90 && !LF_EF2_BUILD.
#pragma once
#include "dtf8_12.h"
#if LF_DT_F8_SM12 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
#include <climits>
#include <cmath>
#include <map>
#include <utility>

namespace dtf8_12 {

inline int ensureMask() {
  static LF_TLS int devCached = -1;
  static LF_TLS int state = -1;  // -1 = unprobed, >= 0 = bitmask (bit 0: GEMM, bit 1: fused Up)
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return 0;
  }
  if (dev != devCached) {
    devCached = dev;
    state = -1;
  }
  if (state < 0) {
    if (capturingNow()) return 0;
    if ((ccOf() != 120 && ccOf() != 121) || !fitsSmem(49712u)) {
      state = 0;
    } else {
      state = (ready() ? 1 : 0) | (readyUp() ? 2 : 0);
    }
  }
  return state;
}

// Replaces contiguous fp8GemmTN(outN, rows, inK, alpha, W, inK, 0, X, inK, 0, Y, outN, 0, 1, CUDA_R_16F).
inline bool runGemm(const uint8_t* X, const uint8_t* W, half* Y, size_t rows, int inK, int outN, float alpha) {
  if ((ensureMask() & 1) == 0) return false;
  if (!X || !W || !Y || rows == 0 || inK < 64 || (inK & 63) != 0 || outN <= 0 || (outN & 15) != 0 ||
      rows > (size_t)INT_MAX || ((((uintptr_t)X | (uintptr_t)W | (uintptr_t)Y) & 15u) != 0))
    return false;
  return launchGemm(X, W, Y, (int)rows, outN, inK, outN, alpha, STREAM);
}

inline const half* tryWh(const std::string& wName) {
  auto it = WH.find(wName);
  if (it != WH.end()) return it->second;
  if (capturingNow()) return nullptr;
  return Wh(wName);
}

// Replaces fp8GemmTN(N, grows, C, 1/(inScale*wScale), w8, C, 0, tn8, C, 0, wide, N, 0, 1, CUDA_R_16F)
//        + swigluK<__half, up3, 1536, true>(wide, gated, krows, 1536, 0, downScale).
inline bool runUpSwiglu(const uint8_t* X, const std::string& w1Name, uint8_t* G8, size_t rows, int C, int I,
                        bool up3, float inScale, float downScale) {
  if ((ensureMask() & 2) == 0) return false;
  if (!X || !G8 || rows == 0 || C < 64 || (C & 63) != 0 || I < 64 || (I & 63) != 0 ||
      rows > (size_t)INT_MAX || ((((uintptr_t)X | (uintptr_t)G8) & 15u) != 0))
    return false;
  const int N = up3 ? (3 * I) : (2 * I);
  if (lenW(w1Name) != (size_t)C * (size_t)N) return false;
  const half* w1 = tryWh(w1Name);
  if (!w1) return false;
  using Key = std::pair<const half*, bool>;
  static LF_TLS std::map<Key, std::pair<uint8_t*, float>> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { cache.clear(); });
    hooked = true;
  }
  const Key key{w1, up3};
  auto it = cache.find(key);
  if (it == cache.end()) {
    if (capturingNow()) return false;
    const size_t e = (size_t)C * (size_t)N;
    const float mx = tri90::absMaxH(w1, e);
    const float wScale = mx > 0.f ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
    uint8_t* w8 = tri90_wpool8(e);
    if (!w8) return false;
    packUpSwigluW8(w1, w8, C, I, up3, wScale, STREAM);
    pdlMarkPack();
    it = cache.emplace(key, std::make_pair(w8, wScale)).first;
  }
  const float upAlpha = 1.f / (inScale * it->second.second);
  return up3 ? launchUpSwiglu3(X, it->second.first, G8, (int)rows, I, C, upAlpha, downScale, STREAM)
             : launchUpSwiglu2(X, it->second.first, G8, (int)rows, I, C, upAlpha, downScale, STREAM);
}

}  // namespace dtf8_12
#endif
