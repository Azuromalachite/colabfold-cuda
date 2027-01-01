// gridin16_sm12host.cuh - Host dispatch & per-device packed weight cache for gridin16_sm12.
// Included ONLY from af3/src/pairtrack.cuh when LF_GRIDIN16_TMA_SM12 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "gridin16_sm12.h"
#include <map>
#include <tuple>

namespace gridin16sm12 {

#if LF_GRIDIN16_TMA_SM12 && defined(LF_AF3_MAIN_TU) && !defined(LF_BUILD_NO_SM120) && !LF_PAIR_FP16

struct PackedPair {
  half* wt = nullptr;
  half* wb = nullptr;
};

struct PackCache {
  std::map<int, std::map<std::tuple<const half*, const half*, int, int, int>, PackedPair>> byDevice;
  bool hooked = false;

  void ensureHook() {
    if (hooked) return;
    FORGET_HOOKS.push_back([this] {
      for (auto& dkv : byDevice) {
        for (auto& kv : dkv.second) {
          if (kv.second.wt) CK(lfFree(kv.second.wt));
          if (kv.second.wb) CK(lfFree(kv.second.wb));
        }
      }
      byDevice.clear();
    });
    hooked = true;
  }
};
inline LF_TLS PackCache PACK_CACHE;

inline void warmIfNeeded() {
  if (!capturingNow()) warm();
}

inline PackedPair getOrPack(const half* wQkvg, const half* wBias, int C, int Wd, int heads) {
  PACK_CACHE.ensureHook();
  if (cudaPeekAtLastError() != cudaSuccess) return {};
  int dev = -1;
  const cudaError_t ge = cudaGetDevice(&dev);
  if (ge != cudaSuccess || dev < 0) {
    if (ge != cudaSuccess && cudaPeekAtLastError() == ge) (void)cudaGetLastError();
    return {};
  }
  auto& m = PACK_CACHE.byDevice[dev];
  const auto key = std::make_tuple(wQkvg, wBias, C, Wd, heads);
  auto it = m.find(key);
  if (it != m.end()) return it->second;
  if (capturingNow()) return {};
  const size_t nQkv = (size_t)C * (size_t)(4 * Wd);
  const size_t nWb  = (size_t)16 * (size_t)C;
  const size_t bytes = (nQkv + nWb) * sizeof(half);
  if (!roomFor(bytes)) return {};
  half *wt = nullptr, *wb = nullptr;
  cudaError_t me = keptMalloc(&wt, nQkv * sizeof(half));
  if (me != cudaSuccess) {
    if (cudaPeekAtLastError() == me) (void)cudaGetLastError();
    return {};
  }
  me = keptMalloc(&wb, nWb * sizeof(half));
  if (me != cudaSuccess) {
    if (cudaPeekAtLastError() == me) (void)cudaGetLastError();
    (void)lfFree(wt);
    return {};
  }
  if (!packWeights(wQkvg, C, 4 * Wd, wt, wBias, heads, wb, STREAM)) {
    (void)lfFree(wt);
    (void)lfFree(wb);
    return {};
  }
  PackedPair pp{wt, wb};
  m.emplace(key, pp);
  return pp;
}

inline bool prepare(const std::string& pre, const float* pair, int n, int C, int Wd, int heads,
                    const float* gateBias, PackedPair& outPack) {
  outPack = {};
  if (!pair || !PAIR16 || n <= 0 || n > 65535 || Wd <= 0 || Wd > 16384 || (Wd & 63) != 0 || heads <= 0 || heads > 16) return false;
  if (C != 256 && C != 320 && C != 384 && C != 448 && C != 512) return false;
  if (!readyFor(C)) return false;
  if (!hasW(pre + ".actNormScale") || !hasW(pre + ".actNormOffset") || !hasW(pre + ".pairBiasProjection")) return false;
  const float* sc = W(pre + ".actNormScale");
  const float* of = W(pre + ".actNormOffset");
  if ((((uintptr_t)pair | (uintptr_t)sc | (uintptr_t)of) & 15u) != 0u) return false;
  if (gateBias && (((uintptr_t)gateBias & 15u) != 0u)) return false;
  const std::string qk = qkvgWeight(pre, C, Wd, true);
  if (lenW(qk) != (size_t)C * (size_t)(4 * Wd)) return false;
  if (lenW(pre + ".pairBiasProjection") != (size_t)C * (size_t)heads) return false;
  const half* wQ = Wh(qk);
  const half* wB = Wh(pre + ".pairBiasProjection");
  if (!wQ || !wB) return false;
  outPack = getOrPack(wQ, wB, C, Wd, heads);
  return outPack.wt != nullptr && outPack.wb != nullptr;
}

inline bool runChunk(int C, bool tr, const float* pair, const std::string& pre,
                     const PackedPair& pack, const float* gateBias,
                     half* qkvgOut, half* biasOut,
                     int n, int Wd, int heads, int stride, bool biasSwap, float biasScale,
                     size_t q0, size_t count) {
  return launch(C, tr, reinterpret_cast<const __nv_bfloat16*>(pair),
                W(pre + ".actNormScale"), W(pre + ".actNormOffset"),
                pack.wt, pack.wb, gateBias, qkvgOut, biasOut,
                n, Wd, heads, stride, biasSwap, biasScale, q0, count, STREAM);
}

#else
struct PackedPair { half* wt = nullptr; half* wb = nullptr; };
inline void warmIfNeeded() {}
inline bool prepare(const std::string&, const float*, int, int, int, int, const float*, PackedPair&) { return false; }
inline bool runChunk(int, bool, const float*, const std::string&, const PackedPair&, const float*,
                     half*, half*, int, int, int, int, bool, float, size_t, size_t) { return false; }
#endif

}  // namespace gridin16sm12
