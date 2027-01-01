#pragma once
#include "chai_triout12.h"
#if LF_CHAI_DUAL_TRI_SM12 && defined(LF_AF3_MAIN_TU)

namespace chai_dt12 {

inline bool readyCached() {
  static LF_TLS int state = 0;  // 0 = unprobed, 1 = ok, -1 = not ok
  static LF_TLS int lastDev = -1;
  int dev = 0;
  CK(cudaGetDevice(&dev));
  if (state != 0 && dev == lastDev) return state > 0;
  if (capturingNow()) return false;
  const bool ok = (ccOf() == 120 || ccOf() == 121) && ready();
  lastDev = dev;
  state = ok ? 1 : -1;
  return ok;
}

inline bool sharedWeightsOk(const std::string& preOut, const std::string& preIn) {
  static LF_TLS std::map<std::tuple<int, std::string, std::string>, bool> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] { cache.clear(); });
    hooked = true;
  }
  int dev = 0;
  CK(cudaGetDevice(&dev));
  const auto key = std::make_tuple(dev, preOut, preIn);
  const auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  if (capturingNow()) return false;
  if (lenW(preOut + ".leftNormInputScale") != 256 || lenW(preIn + ".leftNormInputScale") != 256 ||
      lenW(preOut + ".leftNormInputOffset") != 256 || lenW(preIn + ".leftNormInputOffset") != 256 ||
      lenW(preOut + ".centerNormScale") != 256 || lenW(preIn + ".centerNormScale") != 256 ||
      lenW(preOut + ".centerNormOffset") != 256 || lenW(preIn + ".centerNormOffset") != 256 ||
      lenW(preOut + ".gatingLinear") != 256 * 256 || lenW(preIn + ".gatingLinear") != 256 * 256 ||
      lenW(preOut + ".outputProjection") != 256 * 256 || lenW(preIn + ".outputProjection") != 256 * 256) {
    cache[key] = false;
    return false;
  }
  auto* diff = scratch<uint32_t>("chai.dt12.diff." + std::to_string(dev), 1, false);
  if (!diff) return false;
  verifySharedDeviceWeights(
      W(preOut + ".leftNormInputScale"),  W(preIn + ".leftNormInputScale"),
      W(preOut + ".leftNormInputOffset"), W(preIn + ".leftNormInputOffset"),
      W(preOut + ".centerNormScale"),     W(preIn + ".centerNormScale"),
      W(preOut + ".centerNormOffset"),    W(preIn + ".centerNormOffset"),
      Wh(preOut + ".gatingLinear"),       Wh(preIn + ".gatingLinear"),
      Wh(preOut + ".outputProjection"),   Wh(preIn + ".outputProjection"),
      diff, STREAM);
  CK(cudaGetLastError());
  uint32_t hDiff = 1u;
  CK(cudaMemcpyAsync(&hDiff, diff, sizeof(hDiff), cudaMemcpyDeviceToHost, STREAM));
  CK(cudaStreamSynchronize(STREAM));
  const bool ok = (hDiff == 0u);
  cache[key] = ok;
  return ok;
}

}  // namespace chai_dt12
#endif
