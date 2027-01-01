// af2qkvg12host.cuh - Host dispatcher & LF_TLS transposed-weight cache for Blackwell cf-af2 MSA QKV+G.
// Included inside af2/src/evoformer.cuh when LF_AF2_QKVG12 is enabled.
#pragma once
#include "af2qkvg12.h"
#if LF_AF2_QKVG12
#include <map>
#include <tuple>

namespace af2qkvg12 {

inline bool runHost(const void* x, const void* w, const float* bias, half* y,
                    size_t rows, int C, int out, bool fp8, float alpha) {
  if (ccOf() != 120 && ccOf() != 121) return false;
  if (!x || !w || !y) return false;
  if ((((uintptr_t)x | (uintptr_t)w | (uintptr_t)y) & 15) != 0) return false;
  if (!available(rows, C, out, fp8, STREAM)) return false;

  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) { (void)cudaGetLastError(); return false; }

  struct Prepared { const void* wk; const half* bias; };
  static LF_TLS std::map<std::tuple<int, bool, const void*, const float*, cudaStream_t>, Prepared> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { cache.clear(); });
    hooked = true;
  }
  const auto key = std::make_tuple(dev, fp8, w, bias, STREAM);
  auto it = cache.find(key);
  if (it == cache.end()) {
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(STREAM, &cs) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    if (cs != cudaStreamCaptureStatusNone) return false;
    Prepared p{w, bias ? reinterpret_cast<const half*>(biasFor(bias, out, true)) : nullptr};
    if (!fp8) {
      half* wk = wpool<half>((size_t)C * (size_t)out);
      prepareWeight(static_cast<const half*>(w), wk, STREAM);
      CK(cudaGetLastError());
      p.wk = wk;
    }
    it = cache.emplace(key, p).first;
  }
  if (!run(x, it->second.wk, it->second.bias, y, rows, C, out, fp8, alpha, STREAM)) return false;
  CK(cudaGetLastError());
  return true;
}

}  // namespace af2qkvg12
#endif
